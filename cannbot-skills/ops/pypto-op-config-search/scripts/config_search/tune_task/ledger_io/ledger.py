# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Open, resume and finish entries of ``search_ledger.json``."""

from __future__ import annotations

import math
from typing import Any
from ...console_out import echo
from ...ledger import SearchLedger, classify_attempt, fingerprint, load_or_create
from ...heuristic_tiles import heuristic_tiles_active
from ...search_space import ResolvedSpace, configs_equivalent
from ..settings.tune_config import TuneConfig
from ..util import _impl_sha256, _workload_sha256
from ..space.history import _trial_is_valid_measurement
from ..bookkeeping import _budget_key, _tile_delta
from .reuse import ReuseBundle, _ReusedPoint


def _ledger_identity(
    tc: TuneConfig,
    resolved: ResolvedSpace,
    *,
    method: str,
) -> dict[str, Any]:
    """The ledger fingerprint of this task, space and method; a checkpoint resumes only on a match."""
    return fingerprint(
        task=tc.task,
        option_level=tc.option_level,
        heuristic_tiles=heuristic_tiles_active(tc, resolved),
        resolve_identifiers=bool(tc.resolve_identifiers),
        hardware=resolved.provenance["hardware"],
        impl_sha256=_impl_sha256(tc),
        search_space_keys=list(resolved.keys),
        search_space_shape=list(resolved.shape),
        method=method,
        workload_sha256=_workload_sha256(tc),
    )


def _open_search_ledger(
    tc: TuneConfig,
    resolved: ResolvedSpace,
    seeds: list[dict[str, Any]],
    *,
    method: str,
) -> tuple[SearchLedger, str]:
    """Open or resume the method's ledger; returns it and how it was opened (resume or new)."""
    path = tc.checkpoint_path
    ledger, source = load_or_create(
        path,
        identity=_ledger_identity(tc, resolved, method=method),
        warmup=seeds,
        budget=tc.budget,
        force_new=not bool(getattr(tc, "reuse", True)),
    )
    n_done = len(ledger.done())
    n_pend = len(ledger.pending())
    n_ok = sum(1 for e in ledger.entries if e.get("status") == "ok")
    if source == "resume":
        echo(
            f"config-search: using checkpoint {path} instead of generated "
            f"warmup configs ({n_ok} ok, {n_done} finished, {n_pend} pending)",
            err=True,
        )
    else:
        echo(f"config-search: planned {n_pend} warmup configs as pending in {path}", err=True)
    return ledger, source


def _bundle_from_ledger(
    ledger: SearchLedger,
    resolved: ResolvedSpace,
) -> ReuseBundle:
    """The finished ledger rows as a reuse bundle, so a resumed search adopts them."""
    bundle = ReuseBundle()
    bundle.files = [ledger.path.name]
    for entry in ledger.done():
        cfg = dict(entry.get("config") or {})
        key = _budget_key(resolved, cfg)
        raw_span = entry.get("device_span_us")
        try:
            span = float(raw_span) if raw_span is not None else math.inf
        except (TypeError, ValueError):
            span = math.inf
        valid = bool(entry.get("valid")) and math.isfinite(span)
        raw = {
            "config": cfg,
            "valid": valid,
            "device_span_us": span,
            "label": entry.get("label"),
            "seed_kind": entry.get("kind"),
            "error": entry.get("error"),
            "status": entry.get("status"),
        }
        bundle.points.append(
            _ReusedPoint(
                index=key,
                config=cfg,
                span=span if valid else math.inf,
                valid=valid,
                source=ledger.path.name,
                raw=raw,
            )
        )
    return bundle


def _row_matches(row: dict[str, Any], point: _ReusedPoint, resolved: ResolvedSpace) -> bool:
    """Whether the pending ledger ``row`` is the candidate behind the reused ``point``."""
    cfg = row.get("config") or {}
    if configs_equivalent(cfg, point.config):
        return True
    try:
        return _budget_key(resolved, cfg) == point.index
    except Exception:
        return False


def _mark_ledger_from_bundle(
    ledger: SearchLedger,
    bundle: ReuseBundle,
    resolved: ResolvedSpace,
) -> None:
    """Close the pending ledger rows whose candidates the reused points already measured."""
    if not bundle.points:
        return
    pending = list(ledger.pending())
    for point in bundle.points:
        row = next((r for r in pending if _row_matches(r, point, resolved)), None)
        if row is None:
            continue
        span = point.span if math.isfinite(point.span) else None
        _finish_ledger_entry(
            ledger,
            int(row["id"]),
            {"valid": bool(point.valid) and span is not None, "device_span_us": span, "error": None},
            label=(point.raw.get("label") if isinstance(point.raw, dict) else None),
        )


def _extra_tile_slots(
    ledger: SearchLedger,
    resolved: ResolvedSpace,
) -> int:
    """Number of ledger rows that carry a one-axis tile change outside the grid (extra budget slots)."""
    centers = (resolved.provenance or {}).get("heuristic_centers") or {}
    return sum(1 for e in ledger.entries if _tile_delta(e.get("config") or {}, centers))


def _span_for_ledger(res: dict[str, Any]) -> float | None:
    """The finite device span of ``res`` for the ledger, or None."""
    span = res.get("device_span_us")
    try:
        value = float(span)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _finish_ledger_entry(
    ledger: SearchLedger,
    entry_id: int,
    res: dict[str, Any] | None,
    *,
    label: str | None,
    error: str | None = None,
    status: str | None = None,
) -> None:
    """Mark ledger row ``entry_id`` done from measurement ``res`` (or from ``error``/``status`` alone)."""
    payload = dict(res or {})
    if error is not None:
        payload["error"] = error
    resolved_status = status or classify_attempt(payload)
    valid = _trial_is_valid_measurement(payload) if res else False
    ledger.mark_done(
        entry_id,
        status=resolved_status,
        valid=valid,
        device_span_us=_span_for_ledger(payload) if res else None,
        label=label,
        error=payload.get("error"),
    )


def _best_dict(best_trial: dict | None) -> dict | None:
    """The summary of the best trial for the result JSON (None without one)."""
    if not best_trial:
        return None
    return {
        "label": best_trial["label"],
        "config": best_trial["config"],
        "device_span_us": best_trial["device_span_us"],
        "aic_span_us": best_trial.get("aic_span_us"),
        "aiv_span_us": best_trial.get("aiv_span_us"),
        "max_abs_error": best_trial.get("max_abs_error"),
    }


def _strip(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``trials`` without the bulky worker stdout/stderr tails."""
    drop = {"worker_stderr_tail", "worker_stdout_tail"}
    return [{k: v for k, v in t.items() if k not in drop} for t in trials]
