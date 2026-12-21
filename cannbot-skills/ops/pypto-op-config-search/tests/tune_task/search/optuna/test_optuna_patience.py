# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Optuna patience and no-early-stop behaviour with a fake evaluator."""

from __future__ import annotations

from helpers import swi_glu_tc
from fake_search import fake_evaluator_factory, run_fake_optuna


BASELINE = 1410.88


def run_case(tmp_path, **overrides):
    """Run Optuna on swi_glu (decreasing spans from 1000 us) and return the result and its config."""
    tc = swi_glu_tc(tmp_path, **overrides)
    result = run_fake_optuna(tc, fake_evaluator_factory(start=1000.0, step=100.0), tmp_path, baseline_span=BASELINE)
    return result, tc


def test_optuna_default_patience_threshold_met_first(tmp_path):
    """Default patience=3: threshold met at candidate 1 -> 4 total candidates."""
    result, _tc = run_case(tmp_path)  # budget=8, early_stop_pct=8.0, patience=3 (default)
    # baseline=1410.88, first span=1000 -> 29% improvement -> threshold met at candidate 1
    assert result["candidates_evaluated"] == 4  # 1 + patience 3
    assert result["early_stop_enabled"] is True
    assert result["patience_after_threshold"] == 3
    assert result["threshold_met_at_iteration"] == 1
    assert result["stopped_after_threshold_patience"] is True
    assert result["budget_exhausted"] is False
    assert result["early_stopped"] is True
    # per-trial history has new fields
    for t in result["trials"]:
        assert "speedup_vs_generated" in t
        assert "best_speedup_so_far_vs_generated" in t
        assert "candidate_code_path" in t
        assert "metrics_path" in t
        assert t["speedup_vs_generated"] is not None  # finite spans


def test_optuna_patience_zero_immediate_stop(tmp_path):
    """patience_after_threshold=0 keeps old immediate-stop behavior."""
    result, _tc = run_case(tmp_path, patience_after_threshold=0)
    assert result["candidates_evaluated"] == 1  # threshold met -> immediate stop
    assert result["threshold_met_at_iteration"] == 1
    assert result["stopped_after_threshold_patience"] is True
    assert result["patience_after_threshold"] == 0


def test_optuna_no_early_stop_full_budget(tmp_path):
    """--no-early-stop: ignore threshold + consecutive; run full budget."""
    result, tc = run_case(tmp_path, early_stop_enabled=False, optuna_n_startup_trials=8)
    assert result["valid_measurements"] == tc.budget
    assert result["candidates_evaluated"] >= tc.budget or result["full_space_exhausted"]
    assert result["early_stop_enabled"] is False
    assert result["early_stopped"] is False
    assert result["budget_exhausted"] is True
    assert result["stopped_after_threshold_patience"] is False
    assert result["early_stop_reason"] == ""
