# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Evaluation jobs, device helpers and evaluator resolution shared by the drivers."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from ...budget import UniqueBudgetAccount
from ...ledger import classify_attempt
from ..settings.tune_config import TuneConfig
from ..worker.evaluate import evaluate_candidate


@dataclass
class _EvalJob:
    """One claimed warmup or Optuna trial, bound to an NPU by the pool."""

    source: str
    cfg: dict[str, Any]
    full_cfg: dict[str, Any]
    label: str
    idx_key: tuple
    ledger_id: int
    kind: str
    trial: Any = None
    trial_no: int = 0
    # Set when an on-chip-memory reject is compiled anyway (precheck audit).
    audit: str | None = None
    # Worker timeout for this job instead of --worker-timeout-s; still bounded by the search deadline.
    timeout_s: float | None = None


def _device_label(tc: TuneConfig) -> str:
    """The device ids of ``tc`` as a comma-separated string."""
    return ",".join(str(i) for i in tc.devices)


def _budget_slots_full(acct: UniqueBudgetAccount, in_flight: int) -> bool:
    """Whether valid measurements plus in-flight jobs already fill the budget."""
    if acct.budget <= 0:
        return True
    return acct.valid_measurements + int(in_flight) >= acct.budget


def _eval_error_result(
    cfg: dict[str, Any],
    label: str,
    exc: BaseException,
) -> dict[str, Any]:
    """An invalid result dict for a job whose evaluation raised ``exc``."""
    res = {
        "config": cfg,
        "label": label,
        "valid": False,
        "device_span_us": math.inf,
        "aic_span_us": 0.0,
        "aiv_span_us": 0.0,
        "max_abs_error": None,
        "correctness": False,
        "error": f"{type(exc).__name__}: {exc}",
        "stage": "evaluate",
    }
    res["status"] = classify_attempt(res)
    return res


# --------------------------------------------------------------------------- #
# Optimizer drivers.
# --------------------------------------------------------------------------- #
Evaluator = Callable[..., dict[str, Any]]


WorkerFn = Callable[[Path, float, "TuneConfig"], dict[str, Any]]


MeasurementFn = Callable[[Path, float, "TuneConfig", WorkerFn], dict[str, Any]]


def _invoke_evaluator(
    ev: Evaluator,
    cfg: dict[str, Any],
    label: str,
    timeout_s: float,
    device_id: int,
    *,
    original_source: bool = False,
) -> dict[str, Any]:
    """Pass source identity to the worker while supporting legacy three- and four-argument callbacks."""
    signature = inspect.signature(ev)
    kwargs = {"original_source": original_source} if "original_source" in signature.parameters else {}
    try:
        signature.bind(cfg, label, timeout_s, device_id, **kwargs)
    except TypeError:
        return ev(cfg, label, timeout_s, **kwargs)
    return ev(cfg, label, timeout_s, device_id, **kwargs)


def _resolve_evaluator(
    custom: Evaluator | None,
    tc: TuneConfig,
    *,
    worker_fn: WorkerFn | None = None,
    measurement_fn: MeasurementFn | None = None,
) -> Evaluator:
    """The evaluator to use: ``custom`` or the worker-based one built from ``tc``."""
    if custom is not None:
        return custom

    def _ev(
        cfg: dict[str, Any],
        label: str,
        timeout_s: float,
        device_id: int | None = None,
        *,
        original_source: bool = False,
    ) -> dict[str, Any]:
        """Measure ``cfg`` with the worker-based evaluator."""
        return evaluate_candidate(
            cfg, label, timeout_s, tc, worker_fn=worker_fn, measurement_fn=measurement_fn,
            device_id=device_id, original_source=original_source,
        )

    return _ev
