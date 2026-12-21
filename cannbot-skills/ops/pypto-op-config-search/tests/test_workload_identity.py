# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Saved measurements belong to one test and golden; helper modules follow every candidate; seed configs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest

from fake_search import counting_evaluator, run_fake_optuna, store_prior_result
from helpers import RICH_IMPL, parse_tune_args, toy_tc, write_toy_triple
from config_search.ledger import LedgerError, fingerprint, load_or_create
from config_search.search_space import build_search_seeds, load_seed_config, seed_config_on_grid
from config_search.tune_task import TuneConfig
from config_search.tune_task.space.resolved import _get_resolved_space
from config_search.tune_task.util import _impl_src_for
from config_search.tune_task.ledger_io.ledger import _ledger_identity
from config_search.tune_task.ledger_io.reuse import _reuse_identity_skip
from config_search.tune_task.bookkeeping import _space_provenance
from config_search.tune_task.space.resolved import _external_seeds
from config_search.tune_task.worker.run import materialize_candidate

WARMUP = [{"kind": "baseline", "config": {"unroll_list": None}}]


def _resolved(tc):
    """The resolved space of ``tc``."""
    return _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)


# --------------------------------------------------------------------------- resume identity
def test_the_ledger_identity_holds_the_test_and_golden_hashes(tmp_path):
    """The fingerprint carries SHA-256 digests of all three input files."""
    tc = toy_tc(tmp_path)
    ident = _ledger_identity(tc, _resolved(tc), method="optuna")
    assert all(len(ident[k]) == 64 for k in ("impl_sha256", "test_sha256", "golden_sha256"))
    assert len({ident["impl_sha256"], ident["test_sha256"], ident["golden_sha256"]}) == 3
    assert ident["helper_sha256"] == {}


@pytest.mark.parametrize("changed", ["test", "golden"])
def test_a_checkpoint_of_another_test_or_golden_is_refused(tmp_path, changed):
    """The reviewer's case: same impl and grid, another input shape or golden: no resume."""
    tc = toy_tc(tmp_path)
    path = tmp_path / "ledger.json"
    _ledger, source = load_or_create(
        path, identity=_ledger_identity(tc, _resolved(tc), method="optuna"), warmup=WARMUP, budget=4
    )
    assert source == "new"
    target = tc.spec.test_path if changed == "test" else tc.spec.golden_path
    target.write_text(target.read_text(encoding="utf-8").replace("4, 4", "8, 8") + "\n# changed\n", encoding="utf-8")
    ident = _ledger_identity(tc, _resolved(tc), method="optuna")
    with pytest.raises(LedgerError, match=f"{changed}_sha256 mismatch"):
        load_or_create(path, identity=ident, warmup=WARMUP, budget=4)


@pytest.mark.parametrize("key", ["impl_sha256", "test_sha256", "golden_sha256", "helper_sha256"])
def test_an_unchanged_triple_resumes_but_each_workload_hash_is_required(tmp_path, key):
    """The same files resume, while missing hashes block both reuse paths."""
    tc = toy_tc(tmp_path)
    resolved = _resolved(tc)
    ident = _ledger_identity(tc, resolved, method="optuna")
    path = tmp_path / "ledger.json"
    load_or_create(path, identity=ident, warmup=WARMUP, budget=4)
    assert load_or_create(path, identity=ident, warmup=WARMUP, budget=4)[1] == "resume"
    old = json.loads(path.read_text(encoding="utf-8"))
    del old[key]
    path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(LedgerError, match=f"{key} missing"):
        load_or_create(path, identity=ident, warmup=WARMUP, budget=4)
    payload = _space_provenance(tc.spec, resolved, [], tc=tc)
    payload.pop(key)
    assert _reuse_identity_skip(payload, resolved, tc) == f"{key} missing"


def test_fingerprint_without_a_workload_keeps_the_fields_empty():
    """An omitted workload leaves the hash fields unset."""
    ident = fingerprint(
        task="t",
        hardware={},
        option_level=1,
        heuristic_tiles=False,
        resolve_identifiers=True,
        impl_sha256="abc",
        search_space_keys=["k"],
        search_space_shape=[2],
    )
    assert all(ident[key] is None for key in ("test_sha256", "golden_sha256", "helper_sha256"))


def test_result_json_of_another_test_or_golden_is_not_reused(tmp_path):
    """Result-JSON reuse checks the same three hashes."""
    tc = toy_tc(tmp_path)
    resolved = _resolved(tc)
    payload = _space_provenance(tc.spec, resolved, [], tc=tc)
    assert len(payload["test_sha256"]) == 64 and len(payload["golden_sha256"]) == 64
    assert _reuse_identity_skip(payload, resolved, tc) is None
    assert _reuse_identity_skip({**payload, "test_sha256": "0" * 64}, resolved, tc) == "test_sha256 mismatch"
    assert _reuse_identity_skip({**payload, "golden_sha256": "0" * 64}, resolved, tc) == "golden_sha256 mismatch"
    assert _reuse_identity_skip({**payload, "impl_sha256": "0" * 64}, resolved, tc) == "impl_sha256 mismatch"


@pytest.mark.parametrize("cache", ["ledger", "result"])
@pytest.mark.parametrize("change", ["test_helper", "golden_helper", "legacy"])
def test_changed_or_unverified_workloads_require_new_measurements(tmp_path, cache, change):
    """A changed helper or legacy cache cannot supply measured rows to a new search."""
    tc = toy_tc(tmp_path, RICH_IMPL, budget=2)
    source = tc.spec.golden_path if change == "golden_helper" else tc.spec.test_path
    helper = source.with_name("shape_helper.py")
    helper.write_text("SIZE = 4\n", encoding="utf-8")
    source.write_text("from shape_helper import SIZE\n" + source.read_text(encoding="utf-8"), encoding="utf-8")
    evaluator, state = counting_evaluator()
    first = run_fake_optuna(tc, evaluator, tmp_path, "first.log")
    assert state["n"] == 2 and first["valid_measurements"] == 2
    if change == "legacy":
        path = tc.checkpoint_path
        old = json.loads(path.read_text(encoding="utf-8"))
        for key in ("test_sha256", "golden_sha256"):
            del old[key], first[key]
        path.write_text(json.dumps(old), encoding="utf-8")
        test, golden = tc.spec.test_path, tc.spec.golden_path
        test.write_text(test.read_text(encoding="utf-8").replace("4, 4", "8, 8"), encoding="utf-8")
        golden.write_text(golden.read_text(encoding="utf-8").replace("return x", "return x + 1"), encoding="utf-8")
        reason = "test_sha256 missing"
    else:
        helper.write_text("SIZE = 8\n", encoding="utf-8")
        reason = "helper_sha256 mismatch"

    state["n"] = 0
    if cache == "ledger":
        with pytest.raises(LedgerError, match=reason):
            run_fake_optuna(tc, evaluator, tmp_path, "reject.log")
        assert state["n"] == 0
        tc.reuse = False
    else:
        store_prior_result(tc, first)
        if change == "legacy":
            tc.seed_config = tc.out_dir / "optuna_result.json"
    second = run_fake_optuna(tc, evaluator, tmp_path, "second.log")
    assert state["n"] == 2 and second["reused_trials"] == 0
    if cache == "result":
        assert reason in (tmp_path / "second.log").read_text(encoding="utf-8")
        if change == "legacy":
            assert any(row["seed_kind"] == "external" for row in second["trials"])


# --------------------------------------------------------------------------- sibling helpers
def test_every_candidate_gets_the_helpers_the_test_and_golden_import(tmp_path):
    """The reviewer's case: ``from helper import VALUE`` in the test; the helper is copied to the work dir."""
    impl, golden, test = write_toy_triple(tmp_path / "src")
    (impl.parent / "helper.py").write_text("VALUE = 4\n", encoding="utf-8")
    (impl.parent / "golden_helper.py").write_text("SCALE = 1.0\n", encoding="utf-8")
    (impl.parent / "unused.py").write_text("X = 1\n", encoding="utf-8")
    test.write_text("from helper import VALUE\n" + test.read_text(encoding="utf-8"), encoding="utf-8")
    golden.write_text("from golden_helper import SCALE\n" + golden.read_text(encoding="utf-8"), encoding="utf-8")
    tc = TuneConfig.from_env(impl=impl, golden=golden, test=test, output_dir=tmp_path / "out", heuristic_tiles=False)
    hashes = _ledger_identity(tc, _resolved(tc), method="optuna")["helper_sha256"]
    for patch in (False, True):
        work = tmp_path / f"work_{patch}"
        materialize_candidate(work, {}, tc, patch=patch)
        names = sorted(p.name for p in work.iterdir())
        assert "helper.py" in names and "golden_helper.py" in names and "unused.py" not in names
        assert hashes == {
            name: hashlib.sha256((work / name).read_bytes()).hexdigest()
            for name in ("helper.py", "golden_helper.py")
        }
        # the impl in the work dir is the candidate's, not a copy of a sibling
        assert (work / "toy_impl.py").is_file() and (work / "test_toy.py").read_text().startswith("from helper")


@pytest.mark.parametrize("entry", ["test", "golden"])
def test_indirect_helpers_are_importable_and_required_for_reuse(tmp_path, entry):
    """The candidate needs both levels of a sibling import chain, including with a cycle."""
    tc = toy_tc(tmp_path)
    source = tc.spec.test_path if entry == "test" else tc.spec.golden_path
    source.write_text("from helper import SIZE\n" + source.read_text(encoding="utf-8"), encoding="utf-8")
    source.with_name("helper.py").write_text("from dims import SIZE\n", encoding="utf-8")
    dims = source.with_name("dims.py")
    dims.write_text("import helper\nSIZE = 4\n", encoding="utf-8")

    work = tmp_path / "candidate"
    materialize_candidate(work, {}, tc)
    probe = "import sys\nsys.path.insert(0, '.')\nfrom helper import SIZE\nprint(SIZE)\n"
    proc = subprocess.run([sys.executable, "-I", "-c", probe], cwd=work, capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "4"

    resolved = _resolved(tc)
    ident = _ledger_identity(tc, resolved, method="optuna")
    assert ident["helper_sha256"] == {
        name: hashlib.sha256((work / name).read_bytes()).hexdigest() for name in ("helper.py", "dims.py")
    }
    result = _space_provenance(tc.spec, resolved, tc=tc)
    checkpoint = tmp_path / "ledger.json"
    load_or_create(checkpoint, identity=ident, warmup=WARMUP, budget=2)
    dims.write_text("import helper\nSIZE = 8\n", encoding="utf-8")

    current = _ledger_identity(tc, resolved, method="optuna")
    with pytest.raises(LedgerError, match="helper_sha256 mismatch"):
        load_or_create(checkpoint, identity=current, warmup=WARMUP, budget=2)
    assert _reuse_identity_skip(result, resolved, tc) == "helper_sha256 mismatch"


# --------------------------------------------------------------------------- seed config
def test_load_seed_config_reads_plain_and_result_files(tmp_path):
    """A plain config object, a result file with a delivered finalist, and one that kept the original."""
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"vec_m": 32}), encoding="utf-8")
    assert load_seed_config(plain) == {"vec_m": 32}
    finalist = {"delivered_label": "t3", "delivered_config": {"vec_m": 16}}
    result = {"best": {"config": {"vec_m": 8}}, "finalist": finalist}
    delivered = tmp_path / "delivered.json"
    delivered.write_text(json.dumps(result), encoding="utf-8")
    assert load_seed_config(delivered) == {"vec_m": 16}
    result["finalist"]["delivered_label"] = "original"
    kept = tmp_path / "kept.json"
    kept.write_text(json.dumps(result), encoding="utf-8")
    assert load_seed_config(kept) == {"vec_m": 8}
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_seed_config(bad)


def test_a_seed_config_is_fitted_to_the_space_and_joins_the_warmup(tmp_path):
    """Knobs on the grid are kept, the rest keep the impl's value; the seed is the second warmup config."""
    tc = toy_tc(tmp_path, RICH_IMPL, option_level="full")
    resolved = _resolved(tc)
    knob = next(k for k in resolved.keys if len(resolved.knobs[k]) > 1)
    other = next(v for v in resolved.knobs[knob] if v != resolved.baseline_config.get(knob))
    seed = {knob: other, "no_such_knob@9": 1}
    fitted, dropped = seed_config_on_grid(resolved, seed)
    assert fitted[knob] == other and dropped == ["no_such_knob@9"]
    assert all(fitted[k] == resolved.baseline_config[k] for k in resolved.keys if k != knob)
    off_grid, dropped = seed_config_on_grid(resolved, {knob: "not-a-grid-value"})
    assert off_grid[knob] == resolved.baseline_config[knob] and dropped == [knob]
    seeds = build_search_seeds(resolved, external=[fitted])
    assert seeds[1]["kind"] == "external" and seeds[1]["config"][knob] == other
    assert [s["kind"] for s in build_search_seeds(resolved)].count("external") == 0


def test_the_seed_config_option_reaches_the_search(tmp_path):
    """``--seed-config`` is parsed, stored on the config and turned into one fitted seed."""
    assert parse_tune_args("--seed-config", "x.json").seed_config == "x.json"
    assert parse_tune_args().seed_config is None
    plain = toy_tc(tmp_path / "a", RICH_IMPL, option_level="full")
    assert plain.seed_config is None and _external_seeds(plain, _resolved(plain)) == []
    resolved = _resolved(plain)
    knob = next(k for k in resolved.keys if len(resolved.knobs[k]) > 1)
    other = next(v for v in resolved.knobs[knob] if v != resolved.baseline_config.get(knob))
    path = tmp_path / "seed.json"
    path.write_text(json.dumps({"best": {"config": {knob: other}}}), encoding="utf-8")
    tc = toy_tc(tmp_path / "b", RICH_IMPL, option_level="full", seed_config=str(path))
    assert tc.seed_config == path
    seeds = _external_seeds(tc, _resolved(tc))
    assert len(seeds) == 1 and seeds[0][knob] == other


def test_a_missing_seed_config_file_fails_before_the_search(tmp_path):
    """The seed file is checked when the config is built, not after the baseline was measured."""
    with pytest.raises(FileNotFoundError, match="--seed-config file not found"):
        toy_tc(tmp_path, RICH_IMPL, option_level="full", seed_config=str(tmp_path / "missing.json"))
