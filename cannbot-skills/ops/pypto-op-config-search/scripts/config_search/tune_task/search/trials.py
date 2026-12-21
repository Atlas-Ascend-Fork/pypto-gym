# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-trial accounting and result-dict fields of the Optuna driver."""

from __future__ import annotations

from typing import Any
from ...budget import UniqueBudgetAccount
from ...early_stop import EarlyStopState
from ...ledger import classify_attempt
from ..settings.tune_config import TuneConfig
from ..space.history import _trial_is_valid_measurement, enrich_history


def record_trial(
    run: Any,
    res: dict[str, Any],
    *,
    method: str,
    seed_kind: str,
    label: str,
    idx_key: tuple,
    device_id: int | None,
) -> dict[str, Any]:
    """Account one measurement on ``run`` and append its history record to ``run.trials``.

    ``run`` carries ``acct``, ``state``, ``trials``, ``tc`` and ``baseline_span``.
    Returns the new history record.
    """
    acct: UniqueBudgetAccount = run.acct
    state: EarlyStopState = run.state
    acct.record_evaluation(_trial_is_valid_measurement(res))
    best_so_far = state.best
    best_label = state.best_label
    state.update(res["device_span_us"], label)
    if res["device_span_us"] < best_so_far:
        best_so_far = res["device_span_us"]
        best_label = label
    rec = enrich_history(
        res,
        iteration=len(run.trials),
        method=method,
        task=run.tc.task,
        base_span=run.baseline_span,
        best_so_far_us=best_so_far,
        best_so_far_label=best_label,
        seed_kind=seed_kind,
    )
    rec["candidate_multidim_index"] = list(idx_key)
    rec["search_space_index"] = list(idx_key)
    rec["status"] = res.get("status") or classify_attempt(res)
    if device_id is not None:
        rec["npu_device_id"] = int(device_id)
    run.trials.append(rec)
    return rec


def trial_log_tail(run: Any, res: dict[str, Any], rec: dict[str, Any], device_id: int | None, seed_kind: str) -> str:
    """The device, span, status and counter part of a trial's log line (shared by both drivers)."""
    tc: TuneConfig = run.tc
    return (
        f"npu={device_id if device_id is not None else tc.device_id} "
        f"span={res['device_span_us']:.2f} valid={res['valid']} "
        f"status={rec['status']} seed_kind={seed_kind} "
        f"best={run.state.best:.2f} stop={run.state.should_stop()} "
        f"unique={run.acct.unique_evaluated} reqs={run.acct.requests_total}"
    )


def account_fields(acct: UniqueBudgetAccount, request_cap: int | None) -> dict[str, Any]:
    """The candidate-count entries of a driver's result dict, in file order."""
    return {
        "candidates_evaluated": acct.unique_evaluated,
        "requests_total": acct.requests_total,
        "cache_hits": acct.cache_hits,
        "unique_candidates_evaluated": acct.unique_evaluated,
        "npu_executed": acct.npu_executed,
        "valid_measurements": acct.valid_measurements,
        "request_cap": request_cap,
        "full_space_exhausted": acct.full_space_exhausted,
    }


def stop_and_budget_fields(
    tc: TuneConfig, state: EarlyStopState, acct: UniqueBudgetAccount, baseline_span: float
) -> dict[str, Any]:
    """The early-stop and budget entries of a driver's result dict, in file order."""
    return {
        "early_stopped": state.should_stop(),
        "early_stop_reason": state.stop_reason,
        "early_stop_threshold_met": state.threshold_met,
        "early_stop_threshold_met_at": state.threshold_met_at,
        "baseline_device_span_us": baseline_span,
        "early_stop_enabled": tc.early_stop_enabled,
        "early_stop_pct": tc.early_stop_pct,
        "patience_after_threshold": tc.patience_after_threshold,
        "threshold_met_at_iteration": state.threshold_met_at,
        "stopped_after_threshold_patience": state.stopped_after_threshold_patience,
        "max_consecutive_non_improving": tc.max_consecutive_non_improving,
        "budget_exhausted": acct.budget_reached(),
    }
