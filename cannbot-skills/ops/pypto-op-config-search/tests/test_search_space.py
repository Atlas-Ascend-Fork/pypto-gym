# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only tests for the search-space model (no YAML profiles, no NPU)."""

from __future__ import annotations



from helpers import write_toy_triple
from config_search.cli import main as cli_main
from config_search.search_space import DEFAULT_KNOB_GRIDS, resolve_space, ResolvedSpace, validate_space
from config_search.budget import UniqueBudgetAccount


def test_default_grids_fill_enabled_sites():
    """Default grids fill enabled sites."""
    resolved = resolve_space(
        patch_sites={"loop_unroll": True, "stitch": True, "device_sched": True},
        baseline_config={
            "unroll_list": None,
            "stitch_function_max_num": None,
            "device_sched_mode": None,
        },
    )
    assert resolved.knobs["unroll_list"] == DEFAULT_KNOB_GRIDS["unroll_list"]
    assert resolved.knobs["stitch_function_max_num"] == DEFAULT_KNOB_GRIDS["stitch_function_max_num"]
    assert resolved.knobs["device_sched_mode"] == DEFAULT_KNOB_GRIDS["device_sched_mode"]
    assert resolved.size == 4 * 2 * 5
    assert "cube_kL1" not in resolved.knobs


def test_fixed_knobs_are_not_searched():
    """Fixed knobs are not searched."""
    resolved = resolve_space(
        patch_sites={"cube": True, "stitch": True},
        baseline_config={"cube_kL1": 128, "enable_split_k": False, "stitch_function_max_num": None},
        fixed_knobs=["cube_mL0", "cube_mL1"],
        axis_defaults={"cube_mL0": 128, "cube_mL1": 128},
    )
    assert "cube_mL0" not in resolved.knobs
    assert "cube_mL1" not in resolved.knobs
    assert "cube_kL1" in resolved.knobs


def test_unique_budget_account_cache_hit():
    """Unique budget account cache hit."""
    acct = UniqueBudgetAccount(budget=4, space_size=10)
    assert acct.record_request((0, 0)) is True
    assert acct.record_request((0, 0)) is False
    assert acct.unique_evaluated == 1
    assert acct.cache_hits == 1


def test_unique_budget_account_budget_reached():
    """Unique budget account budget reached."""
    acct = UniqueBudgetAccount(budget=2, space_size=10)
    acct.record_request((0, 0))
    acct.record_evaluation(valid=True)
    acct.record_request((1, 0))
    acct.record_evaluation(valid=True)
    assert acct.budget_reached()
    assert acct.should_stop()


def test_unique_budget_account_invalids_do_not_consume_budget():
    """Unique budget account invalids do not consume budget."""
    acct = UniqueBudgetAccount(budget=2, space_size=10)
    acct.record_request((0, 0))
    acct.record_evaluation(valid=False)
    acct.record_request((1, 0))
    acct.record_evaluation(valid=False)
    assert not acct.budget_reached()
    acct.record_request((2, 0))
    acct.record_evaluation(valid=True)
    acct.record_request((3, 0))
    acct.record_evaluation(valid=True)
    assert acct.budget_reached()


def test_unique_budget_account_adopt_reused_counts_valids_not_npu():
    """Unique budget account adopt reused counts valids not NPU."""
    acct = UniqueBudgetAccount(budget=2, space_size=10)
    assert acct.adopt_reused((0, 0), valid=True) is True
    assert acct.adopt_reused((0, 0), valid=True) is False
    assert acct.adopt_reused((1, 0), valid=False) is True
    assert acct.unique_evaluated == 2
    assert acct.valid_measurements == 1
    assert acct.npu_executed == 0
    assert not acct.budget_reached()
    acct.adopt_reused((2, 0), valid=True)
    assert acct.budget_reached()
    assert acct.record_request((0, 0)) is False
    assert acct.cache_hits == 1


def test_validate_space_rejects_empty_dimensions():
    """Validate space rejects empty dimensions."""
    rs = ResolvedSpace(knobs={"a": []})
    report = validate_space(rs)
    assert not report.valid


def run_triple_cli(command, impl, golden, test, *extra):
    """Run a config_search CLI command on a kernel triple and return its exit code."""
    return cli_main([command, "--impl", str(impl), "--golden", str(golden), "--test", str(test), *extra])


def test_inspect_space_cli_json(tmp_path, capsys):
    """Inspect space CLI JSON."""
    impl, golden, test = write_toy_triple(tmp_path)
    rc = run_triple_cli("inspect-space", impl, golden, test, "--json", "--option-level", "3")
    assert rc == 0
    out = capsys.readouterr().out
    assert '"name": "toy"' in out
    assert '"valid": true' in out.lower() or '"valid": true' in out
