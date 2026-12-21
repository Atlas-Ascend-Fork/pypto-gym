# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reuse of prior result JSON and option-level promotion."""

from __future__ import annotations

from helpers import RICH_IMPL, toy_tc
from fake_search import counting_evaluator, run_fake_optuna, store_prior_result


def test_optuna_reuses_prior_result_json(tmp_path, capsys):
    """Optuna reuses prior result JSON."""
    tc = toy_tc(tmp_path, RICH_IMPL, budget=4)
    ev, state = counting_evaluator()
    first = run_fake_optuna(tc, ev, tmp_path, "opt1.log")
    first_calls = state["n"]
    assert first_calls == tc.budget

    state["n"] = 0
    second = run_fake_optuna(tc, ev, tmp_path, "opt2.log")
    assert state["n"] == 0
    assert second["reused_trials"] == first["unique_candidates_evaluated"]
    assert second["reused_valid"] == first["valid_measurements"]
    assert second["npu_executed"] == 0
    assert second["budget_exhausted"] is True
    assert second["checkpoint_source"] == "resume"
    assert second["reused_files"] == ["search_ledger.json"]
    assert all(t.get("reused") for t in second["trials"])
    err = capsys.readouterr().err
    assert "instead of generated warmup" in err


def test_optuna_ignores_incompatible_result_json(tmp_path):
    """Optuna ignores incompatible result JSON."""
    tc = toy_tc(tmp_path, RICH_IMPL, budget=4)
    ev, state = counting_evaluator()
    first = run_fake_optuna(tc, ev, tmp_path, "opt1.log")
    first["search_space_keys"] = ["not_a_real_knob"]
    store_prior_result(tc, first)
    first_calls = state["n"]

    state["n"] = 0
    second = run_fake_optuna(tc, ev, tmp_path, "opt2.log")
    assert state["n"] == first_calls
    assert second["reused_trials"] == 0
    assert "reuse skipped:" in (tmp_path / "opt2.log").read_text()


def test_optuna_reuse_only_evaluates_budget_delta(tmp_path):
    """Optuna reuse only evaluates budget delta."""
    tc = toy_tc(tmp_path, RICH_IMPL, budget=2)
    ev, state = counting_evaluator()
    first = run_fake_optuna(tc, ev, tmp_path, "opt1.log")
    assert state["n"] == 2

    tc.budget = 4
    state["n"] = 0
    second = run_fake_optuna(tc, ev, tmp_path, "opt2.log")
    assert state["n"] == 2
    assert second["reused_trials"] == 2
    assert second["npu_executed"] == 2
    assert second["valid_measurements"] == 4
    assert second["budget_exhausted"] is True
