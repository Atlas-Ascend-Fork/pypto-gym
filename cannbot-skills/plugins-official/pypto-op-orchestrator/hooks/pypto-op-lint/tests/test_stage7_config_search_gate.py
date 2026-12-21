# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""OL64 — Stage 7 completion gate on the config-search path."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from .helpers import build_stateless_op_dir, load_lint_module, run_rule


def _write_orchestrator_state(op_dir: Path, tuning_mode=None):
    state = {
        "operator_name": op_dir.name,
        "schema_version": "2.0",
        "max_stage": 7,
        "current_stage": 7,
        "stage_status": {str(i): "completed" for i in range(1, 7)},
        "stage_retry_count": {str(i): 0 for i in range(1, 8)},
    }
    state["stage_status"]["7"] = "in_progress"
    if tuning_mode is not None:
        state["stage7_tuning_mode"] = tuning_mode
    (op_dir / ".orchestrator_state.json").write_text(
        json.dumps(state, ensure_ascii=False), encoding="utf-8"
    )


def _write_config_search_result(op_dir: Path, delivery_status):
    out_dir = op_dir / "config_search_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    finalist = {}
    if delivery_status is not None:
        finalist["delivery_status"] = delivery_status
    payload = {"valid_measurements": 200, "finalist": finalist}
    (out_dir / "optuna_result.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def test_ol64_skips_stepwise_and_panko_stage7(tmp_path: Path):
    """Default stepwise, PANKO, and unset modes do not trigger OL64."""
    mod = load_lint_module()
    for mode in ("stepwise", "panko", None):
        op_dir = build_stateless_op_dir(tmp_path / f"case_{mode}", "demo")
        _write_orchestrator_state(op_dir, mode)
        finding = run_rule(mod, op_dir, "OL64", stage=7)
        assert finding.status == "SKIP"


def test_ol64_fails_when_config_search_ran_undeclared(tmp_path: Path):
    """optuna_result.json exists while stage7_tuning_mode is not config-search -> FAIL."""
    mod = load_lint_module()
    op_dir = build_stateless_op_dir(tmp_path, "demo")
    _write_orchestrator_state(op_dir, "stepwise")
    _write_config_search_result(op_dir, "passed")
    finding = run_rule(mod, op_dir, "OL64", stage=7)
    assert finding.status == "FAIL"


def test_ol64_fails_when_result_absent(tmp_path: Path):
    """config-search declared but config_search_out/optuna_result.json missing -> FAIL."""
    mod = load_lint_module()
    op_dir = build_stateless_op_dir(tmp_path, "demo")
    _write_orchestrator_state(op_dir, "config-search")
    finding = run_rule(mod, op_dir, "OL64", stage=7)
    assert finding.status == "FAIL"


@pytest.mark.parametrize("status", [None, "not_tested", "unknown"])
def test_ol64_fails_when_delivery_status_missing(tmp_path: Path, status):
    """optuna_result.json exists without a valid finalist delivery_status -> FAIL."""
    mod = load_lint_module()
    op_dir = build_stateless_op_dir(tmp_path, "demo")
    _write_orchestrator_state(op_dir, "config-search")
    _write_config_search_result(op_dir, status)
    finding = run_rule(mod, op_dir, "OL64", stage=7)
    assert finding.status == "FAIL"


def test_ol64_passes_when_delivery_recorded(tmp_path: Path):
    """Completed optuna_result.json with passed or original -> PASS."""
    mod = load_lint_module()
    for status in ("passed", "original"):
        op_dir = build_stateless_op_dir(tmp_path / status, "demo")
        _write_orchestrator_state(op_dir, "config-search")
        _write_config_search_result(op_dir, status)
        finding = run_rule(mod, op_dir, "OL64", stage=7)
        assert finding.status == "PASS"


@pytest.mark.parametrize(
    ("candidate_us", "passed", "expected"),
    [(10, True, "PASS"), (30, True, "PASS"), (10, None, "FAIL"), (10, False, "FAIL")],
)
def test_ol64_checks_tuner_outcomes(tmp_path, monkeypatch, candidate_us, passed, expected):
    """Write the real finalist record from a CPU-only run and check it with OL64."""
    skills = Path(__file__).resolve().parents[5]
    monkeypatch.syspath_prepend(str(skills / "ops" / "pypto-op-config-search" / "scripts"))
    from config_search.tune_task.search.finalist import _remeasure_finalists

    def evaluate(cfg, label, timeout_s):
        return {"valid": True, "device_span_us": candidate_us if cfg else 20}

    def check(cfg, label, patch):
        return {"passed": passed}

    space = SimpleNamespace(baseline_config={})
    tc = SimpleNamespace(spec=space, finalist_top_k=1, finalist_remeasures=1, worker_timeout_s=5, device_id=0)
    trial = {"label": "trial", "valid": True, "device_span_us": candidate_us, "config": {"k": 1}}
    result = {"trials": [trial]}
    result["finalist"] = _remeasure_finalists(tc, evaluate, space, result, 20, delivery_test_fn=check)
    assert not result["finalist"]["errors"]
    op_dir = build_stateless_op_dir(tmp_path, "demo")
    _write_orchestrator_state(op_dir, "config-search")
    out = op_dir / "config_search_out"
    out.mkdir()
    (out / "optuna_result.json").write_text(json.dumps(result), encoding="utf-8")
    assert run_rule(load_lint_module(), op_dir, "OL64", stage=7).status == expected


def test_ol64_skips_before_stage7(tmp_path: Path):
    """OL64 applies to Stage 7 only: it must not fire on Stage 1-6 gates."""
    mod = load_lint_module()
    op_dir = build_stateless_op_dir(tmp_path, "demo")
    _write_orchestrator_state(op_dir, "config-search")
    finding = run_rule(mod, op_dir, "OL64", stage=6)
    assert finding.status == "SKIP"
