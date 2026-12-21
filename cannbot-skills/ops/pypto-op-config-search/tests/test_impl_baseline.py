# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Impl-anchored baseline: the search space's baseline IS the impl.

Every callsite knob's baseline is the value the impl wrote there, that value
is a grid point, and patching the baseline config reproduces the impl
program (AST-equal once materialized ``pass`` lines are dropped).
"""

from __future__ import annotations

import json

import pytest

from fake_search import run_fake_optuna
from helpers import make_kernel, write_toy_triple
from config_search import cli
from config_search.search_space import build_search_seeds, configs_equivalent, IMPL_VALUE
from config_search.tune_task import TuneConfig
from config_search.tune_task.patching.callsites import _MATERIALIZED_MARK
from config_search.tune_task.patching.materialize import materialize_implicit_options
from config_search.tune_task.patching.patch import patch_impl_source
from config_search.tune_task.space.resolved import _get_resolved_space
from config_search.validation import baseline_patch_is_faithful


# flash_attention_mha-shaped impl: module constant + function locals in tile
# calls, one shared Cube setter for two matmuls, reshape/view boundaries with
# and without a preceding Vector setter.
FA_IMPL = """\
import pypto
TILE_M = 64


@pypto.frontend.jit(runtime_options={"run_mode": 1})
def fa_kernel(q, k, v, out):
    seq_len_k = k.shape[0]
    head_dim = q.shape[1]
    qi = pypto.view(q, [TILE_M, head_dim], [0, 0])
    pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])
    s = pypto.matmul(qi, k, pypto.DT_FP32, b_trans=True)
    pypto.set_vec_tile_shapes(TILE_M, seq_len_k)
    p = pypto.softmax(s, -1)
    pb = pypto.reshape(p, [TILE_M, seq_len_k])
    o = pypto.matmul(pb, v, pypto.DT_FP32)
    pypto.set_vec_tile_shapes(TILE_M, head_dim)
    pypto.assemble(o, [0, 0], out)
"""


def _fa_tc(tmp_path, **kw):
    """Toy TuneConfig over the flash-attention kernel (option level 1 by default)."""
    impl, golden, test = write_toy_triple(tmp_path, impl_src=FA_IMPL)
    return TuneConfig.from_env(
        impl=impl, golden=golden, test=test, output_dir=tmp_path / "out", option_level=kw.pop("option_level", 1), **kw
    )


def test_baseline_is_read_from_impl_callsites(tmp_path):
    """Baseline is read from impl callsites."""
    tc = _fa_tc(tmp_path)
    resolved = _get_resolved_space(tc.spec, impl_src=FA_IMPL, tc=tc)
    base = resolved.baseline_config
    mat = materialize_implicit_options(FA_IMPL, tc.spec)
    # The impl's own Cube setter (literal 64s) -- not the grid minimum 128.
    real_cube = [
        i for i in range(resolved.provenance["callsite_counts"]["cube"]) if base[f"cube_kL0@{i}"] != IMPL_VALUE
    ]
    assert real_cube, base
    for i in real_cube:
        for axis in ("mL0", "mL1", "kL0", "kL1", "nL0", "nL1"):
            assert base[f"cube_{axis}@{i}"] == 64
            assert 64 in resolved.knobs[f"cube_{axis}@{i}"]
    # The Cube setter materialization cloned for the 2nd matmul is "no call".
    assert mat.count(_MATERIALIZED_MARK) >= 1
    assert any(base[f"cube_kL0@{i}"] == IMPL_VALUE for i in range(resolved.provenance["callsite_counts"]["cube"]))
    # set_vec_tile_shapes(TILE_M, seq_len_k): module const resolves, local stays.
    vec_vals = [(base[k], k) for k in resolved.keys if k.startswith("vec_m@")]
    assert any(v == 64 for v, _ in vec_vals)
    assert any(base[k.replace("vec_m", "vec_n")] == IMPL_VALUE and base[k] == 64 for _, k in vec_vals)
    assert resolved.baseline_in_space()


def test_two_arg_vec_calls_drop_dead_batch_axis(tmp_path):
    """Two arg vec calls drop dead batch axis."""
    tc = _fa_tc(tmp_path)
    resolved = _get_resolved_space(tc.spec, impl_src=FA_IMPL, tc=tc)
    dead = resolved.provenance["pinned_not_applicable"]
    assert dead and all(k.startswith("vec_batch") for k in dead)
    assert not any(k in resolved.knobs for k in dead)


def test_patched_baseline_reproduces_impl(tmp_path):
    """Patched baseline reproduces impl."""
    tc = _fa_tc(tmp_path)
    resolved = _get_resolved_space(tc.spec, impl_src=FA_IMPL, tc=tc)
    ok, detail = baseline_patch_is_faithful(FA_IMPL, dict(resolved.baseline_config), tc.spec)
    assert ok, detail
    patched = patch_impl_source(FA_IMPL, dict(resolved.baseline_config), tc.spec)
    compile(patched, "<baseline>", "exec")
    # The impl's calls are untouched; inserted ones became ``pass``.
    assert "pypto.set_vec_tile_shapes(TILE_M, seq_len_k)" in patched
    assert "pypto.set_cube_tile_shapes([64, 64], [64, 64], [64, 64])" in patched
    assert f"pass  {_MATERIALIZED_MARK}" in patched
    assert "(1, 1, 64)" not in patched


def test_faithfulness_check_is_not_vacuous(tmp_path):
    """Faithfulness check is not vacuous."""
    tc = _fa_tc(tmp_path)
    resolved = _get_resolved_space(tc.spec, impl_src=FA_IMPL, tc=tc)
    cfg = dict(resolved.baseline_config)
    key = next(k for k in resolved.keys if k.startswith("cube_kL0") and cfg[k] == 64)
    cfg[key] = 128
    ok, detail = baseline_patch_is_faithful(FA_IMPL, cfg, tc.spec)
    assert not ok
    assert "128" in detail


def test_baseline_seed_is_the_impl(tmp_path):
    """Baseline seed is the impl."""
    tc = _fa_tc(tmp_path)
    resolved = _get_resolved_space(tc.spec, impl_src=FA_IMPL, tc=tc)
    seeds = build_search_seeds(resolved)
    rows = [s for s in seeds if s["kind"] == "baseline"]
    assert len(rows) == 1
    assert configs_equivalent(
        {k: rows[0]["config"][k] for k in resolved.keys}, {k: resolved.baseline_config[k] for k in resolved.keys}
    )


def test_vec_patch_keeps_arity_for_local_tokens():
    """Vec patch keeps arity for local tokens."""
    spec = make_kernel(name="fa", patch_sites={"vec": True})
    spec.materialize_vec = False
    src = (
        "TILE_M = 64\n"
        "@pypto.frontend.jit()\n"
        "def f(k):\n"
        "    seq_len_k = k.shape[0]\n"
        "    pypto.set_vec_tile_shapes(TILE_M, seq_len_k)\n"
    )
    out = patch_impl_source(src, {"vec_m": 32, "vec_n": IMPL_VALUE}, spec)
    assert "pypto.set_vec_tile_shapes(32, seq_len_k)" in out
    out = patch_impl_source(src, {"vec_m": 64, "vec_n": 128, "vec_batch": 1}, spec)
    assert "pypto.set_vec_tile_shapes(TILE_M, 128)" in out
    for line in out.splitlines():
        if "set_vec_tile_shapes" in line:
            assert line.count(",") == 1, line  # never a phantom 3rd dim


def test_materialized_site_emits_pass_or_explicit_setter():
    """Materialized site emits pass or explicit setter."""
    spec = make_kernel(name="r", patch_sites={"vec": True})
    spec.materialize_vec = True
    src = (
        "@pypto.frontend.jit()\n"
        "def f(x):\n"
        "    pypto.set_vec_tile_shapes(1, 16, 512)\n"
        "    a = pypto.reshape(x, [8, 128])\n"
        "    return a\n"
    )
    mat = materialize_implicit_options(src, spec)
    inserted = [ln for ln in mat.splitlines() if _MATERIALIZED_MARK in ln]
    assert len(inserted) == 1
    # Clone of the 3-arg setter, re-ranked to the 2-D reshape result.
    assert "pypto.set_vec_tile_shapes(16, 512)" in inserted[0]
    keep = patch_impl_source(src, {"vec_m@0": 16, "vec_n@0": 512}, spec)
    assert f"pass  {_MATERIALIZED_MARK}" in keep
    explicit = patch_impl_source(src, {"vec_m@1": 8, "vec_n@1": IMPL_VALUE}, spec)
    assert f"pypto.set_vec_tile_shapes(8, 512)  {_MATERIALIZED_MARK}" in explicit


def test_cube_patch_keeps_unchanged_tokens_and_third_k_element():
    """Cube patch keeps unchanged tokens and third k element."""
    spec = make_kernel(name="c", patch_sites={"cube": True})
    src = (
        "ML0 = 32\n"
        "@pypto.frontend.jit()\n"
        "def f(a, b, kk):\n"
        "    pypto.set_cube_tile_shapes([ML0, 64], [128, 256, kk], [64, 64])\n"
        "    return pypto.matmul(a, b)\n"
    )
    out = patch_impl_source(src, {"cube_nL0": 128}, spec)
    assert "pypto.set_cube_tile_shapes([ML0, 64], [128, 256, kk], [128, 64])" in out


def test_loop_and_runtime_literals_anchor_level3_baseline(tmp_path):
    """Loop and runtime literals anchor level3 baseline."""
    src = (
        "import pypto\n"
        '@pypto.frontend.jit(runtime_options={"run_mode": 1, "device_sched_mode": 1})\n'
        "def k(x, out):\n"
        "    pypto.set_vec_tile_shapes(16, 64)\n"
        "    for i in pypto.loop(8, name='b', unroll_list=[1]):\n"
        "        y = pypto.add(x, x)\n"
        "    pypto.assemble(y, [0, 0], out)\n"
    )
    impl, golden, test = write_toy_triple(tmp_path, impl_src=src)
    tc = TuneConfig.from_env(
        impl=impl, golden=golden, test=test, output_dir=tmp_path / "o", option_level=3, heuristic_tiles=False
    )
    resolved = _get_resolved_space(tc.spec, impl_src=src, tc=tc)
    base = resolved.baseline_config
    assert base["unroll_list"] == [1] and [1] in resolved.knobs["unroll_list"]
    assert base["device_sched_mode"] == 1
    assert base["stitch_function_max_num"] is None
    if "vec_nbuffer" in resolved.knobs:
        assert base["vec_nbuffer"] is None  # impl had no literal
    ok, detail = baseline_patch_is_faithful(src, dict(base), tc.spec)
    assert ok, detail


def test_validate_space_reports_faithful_baseline(tmp_path, capsys):
    """Validate space reports faithful baseline."""
    impl, golden, test = write_toy_triple(tmp_path, impl_src=FA_IMPL)
    rc = cli.main(
        [
            "validate-space",
            "--impl",
            str(impl),
            "--golden",
            str(golden),
            "--test",
            str(test),
            "--option-level",
            "1",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert rc == 0, report["errors"]
    assert report["baseline_patch_faithful"] is True
    assert report["baseline_in_space"] is True


def _invalid_for(kind_cfg):
    """Evaluator that fails configs matching ``kind_cfg``, returned with its call log."""
    calls = []

    def ev(cfg, label, timeout):
        """Fake evaluator returning a synthetic measurement row for ``cfg``."""
        calls.append(dict(cfg))
        bad = configs_equivalent({k: cfg.get(k) for k in kind_cfg}, kind_cfg)
        return {
            "config": cfg,
            "label": label,
            "valid": not bad,
            "device_span_us": float("inf") if bad else 900.0,
            "aic_span_us": 1.0,
            "aiv_span_us": 2.0,
            "max_abs_error": 0.0,
            "correctness": not bad,
            "error": "boom" if bad else None,
            "stage": "measure",
            "status": "error" if bad else "ok",
        }

    return ev, calls


def test_invalid_heuristic_seed_does_not_abort_search(tmp_path):
    """Invalid heuristic seed does not abort search."""
    tc = _fa_tc(tmp_path, budget=1, heuristic_tiles=False)
    resolved = _get_resolved_space(tc.spec, impl_src=FA_IMPL, tc=tc)
    seeds = build_search_seeds(resolved)
    assert seeds[0]["kind"] == "heuristic"
    heur = {k: seeds[0]["config"][k] for k in resolved.keys}
    ev, calls = _invalid_for(heur)
    result = run_fake_optuna(tc, ev, tmp_path, "opt.log", baseline_span=1000.0)
    kinds = [t.get("seed_kind") for t in result["trials"]]
    assert kinds[0] == "heuristic" and "baseline" in kinds
    assert result["best"] is not None


def test_invalid_baseline_seed_is_still_fatal(tmp_path):
    """Invalid baseline seed is still fatal."""
    tc = _fa_tc(tmp_path, budget=2, heuristic_tiles=False)
    resolved = _get_resolved_space(tc.spec, impl_src=FA_IMPL, tc=tc)
    base = {k: resolved.baseline_config[k] for k in resolved.keys}
    ev, _calls = _invalid_for(base)
    with pytest.raises(RuntimeError, match="baseline search seed failed"):
        run_fake_optuna(tc, ev, tmp_path, "opt.log", baseline_span=1000.0)
