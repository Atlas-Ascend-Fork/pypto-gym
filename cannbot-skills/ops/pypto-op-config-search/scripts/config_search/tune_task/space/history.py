# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Trial history enrichment and value/string codecs."""

from __future__ import annotations

import itertools
import math
from typing import Any


# --------------------------------------------------------------------------- #
# History enrichment + early-stop state.
# --------------------------------------------------------------------------- #
HISTORY_FIELDS = (
    "iteration",
    "method",
    "task",
    "base",
    "label",
    "config",
    "device_span_us",
    "correctness",
    "status",
    "error",
    "best_so_far_us",
    "best_so_far_label",
    "speedup_vs_generated",
    "best_speedup_so_far_vs_generated",
    "candidate_code_path",
    "metrics_path",
    "seed_kind",
    "reused",
    "reused_from",
)


def _positive_finite(value: Any) -> bool:
    """Whether ``value`` is a truthy, finite number above zero."""
    return bool(value and math.isfinite(value) and value > 0)


def _safe_speedup(base: float, span: float) -> float | None:
    """``base / span`` rounded, or None when either is not a positive finite number."""
    if _positive_finite(span) and _positive_finite(base):
        return round(base / span, 6)
    return None


def enrich_history(
    trial: dict[str, Any],
    *,
    iteration: int,
    method: str,
    task: str,
    base_span: float,
    best_so_far_us: float,
    best_so_far_label: str | None,
    seed_kind: str = "sampled",
) -> dict[str, Any]:
    """A copy of ``trial`` with the history fields (iteration, best so far, speedups, seed kind) filled in."""
    status = "ok" if trial.get("correctness") else ("error" if trial.get("error") else "invalid")
    span = trial.get("device_span_us")
    record = dict(trial)
    record.update(
        {
            "iteration": iteration,
            "method": method,
            "task": task,
            "base": base_span,
            "label": trial.get("label"),
            "config": trial.get("config"),
            "device_span_us": span,
            "correctness": bool(trial.get("correctness", False)),
            "status": status,
            "error": trial.get("error"),
            "best_so_far_us": best_so_far_us,
            "best_so_far_label": best_so_far_label,
            "speedup_vs_generated": _safe_speedup(base_span, span),
            "best_speedup_so_far_vs_generated": _safe_speedup(base_span, best_so_far_us),
            "candidate_code_path": trial.get("candidate_code_path"),
            "seed_kind": trial.get("seed_kind") or seed_kind,
            "metrics_path": trial.get("metrics_path"),
            "reused": bool(trial.get("reused", False)),
            "reused_from": trial.get("reused_from"),
        }
    )
    return record


# EarlyStopState / UniqueBudgetAccount live in early_stop.py / budget.py.


def enumerate_space(space: dict[str, list[Any]], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    """Every config of the Cartesian ``space``."""
    keys = list(space.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*[space[k] for k in keys])]


def _to_str(v: Any) -> str:
    """A knob value as the string Optuna and the ledger use for it."""
    if v is None:
        return "none"
    if isinstance(v, list):
        return "list_" + "_".join(str(x) for x in v)
    return str(v)


def _from_str(s: str, knob: str, space: dict[str, list[Any]]) -> Any:
    """The value of knob ``knob`` that ``_to_str`` turns into ``s`` (``s`` itself when none does)."""
    for v in space[knob]:
        if _to_str(v) == s:
            return v
    return s


def _trial_is_valid_measurement(res: dict[str, Any]) -> bool:
    """Whether ``res`` is a valid measurement with a finite span."""
    span = res.get("device_span_us", math.inf)
    try:
        span_f = float(span)
    except (TypeError, ValueError):
        return False
    return bool(res.get("valid")) and math.isfinite(span_f)
