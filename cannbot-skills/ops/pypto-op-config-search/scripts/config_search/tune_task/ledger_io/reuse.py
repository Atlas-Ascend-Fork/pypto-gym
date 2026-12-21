# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Load reusable trials from earlier result files of the same task."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from ...budget import UniqueBudgetAccount
from ...early_stop import EarlyStopState
from ...heuristic_tiles import heuristic_tiles_active
from ...ledger import workload_mismatch
from ...search_space import ResolvedSpace, seed_kind_for
from ..settings.tune_config import TuneConfig
from ..util import _impl_sha256, _workload_sha256
from ..space.history import enrich_history


REUSE_RESULT_FILES: tuple[str, ...] = (
    "optuna_result.json",
)


@dataclass
class _ReusedPoint:
    """One measured point taken from an earlier result file or ledger."""
    index: tuple[int, ...]
    config: dict[str, Any]
    span: float
    valid: bool
    source: str
    raw: dict[str, Any]


@dataclass
class ReuseBundle:
    """The reusable points of earlier runs, with the files used and the reasons others were skipped."""
    points: list[_ReusedPoint] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    promoted: list[str] = field(default_factory=list)

    @property
    def valid_count(self) -> int:
        """Number of valid points."""
        return sum(1 for p in self.points if p.valid)


def _as_index(value: Any) -> tuple[int, ...] | None:
    """``value`` as a tuple of ints, or None when it is not an index."""
    if not isinstance(value, (list, tuple)):
        return None
    try:
        return tuple(int(x) for x in value)
    except (TypeError, ValueError):
        return None


def _span_from_trial(trial: dict[str, Any]) -> float:
    """The device span of ``trial`` as a float (inf when missing or malformed)."""
    span = trial.get("device_span_us", math.inf)
    try:
        return float(span)
    except (TypeError, ValueError):
        return math.inf


def _values_lists_match(
    saved: Any,
    current: dict[str, list[Any]],
    keys: list[str] | None = None,
) -> bool:
    """Whether the saved knob value lists equal the current ones (for ``keys``, default all)."""
    if not isinstance(saved, dict):
        return True
    check = list(keys) if keys is not None else list(current.keys())
    if keys is None and set(saved.keys()) != set(current.keys()):
        return False
    for key in check:
        cur_vals = current.get(key)
        old_vals = saved.get(key)
        if cur_vals is None:
            return False
        if not isinstance(old_vals, list) or len(old_vals) != len(cur_vals):
            return False
        if json.dumps(old_vals, default=str) != json.dumps(list(cur_vals), default=str):
            return False
    return True


def _reuse_identity_skip(
    payload: dict[str, Any],
    resolved: ResolvedSpace,
    tc: TuneConfig,
) -> str | None:
    """Why a result file cannot be reused for this workload and search mode."""
    if "resolve_identifiers" in payload and bool(payload["resolve_identifiers"]) != bool(tc.resolve_identifiers):
        return "resolve_identifiers mismatch"
    pins = payload.get("pinned_by_identifier")
    current_pins = list((resolved.provenance or {}).get("pinned_by_identifier") or [])
    if pins is not None and list(pins) != current_pins:
        return "pinned_by_identifier mismatch"
    saved_task = payload.get("task")
    if saved_task is not None and saved_task != tc.task:
        return "task mismatch"
    current = {"impl_sha256": _impl_sha256(tc), **_workload_sha256(tc)}
    workload_reason = workload_mismatch(payload, current)
    if workload_reason is not None:
        return workload_reason
    saved_heur = payload.get("heuristic_tiles")
    if saved_heur is not None and bool(saved_heur) != heuristic_tiles_active(tc, resolved):
        return "heuristic_tiles mismatch"
    hardware = resolved.provenance.get("hardware")
    if not hardware or payload.get("hardware") != hardware:
        return "hardware mismatch"
    return None


def _exact_rest(
    payload: dict[str, Any], resolved: ResolvedSpace, tc: TuneConfig
) -> tuple[str | None, str, tuple[str, ...]]:
    """Check an exact-key result file's shape, values and enabled/disabled sites."""
    shape = payload.get("search_space_shape")
    if shape is not None and list(shape) != list(resolved.shape):
        return "search_space_shape mismatch", "exact", ()
    if not _values_lists_match(payload.get("search_space_values"), resolved.knobs):
        return "search_space_values mismatch", "exact", ()
    if "enable_sites" in payload and list(payload.get("enable_sites") or []) != list(tc.enable_sites):
        return "enable_sites mismatch", "exact", ()
    if "disable_sites" in payload and list(payload.get("disable_sites") or []) != list(tc.disable_sites):
        return "disable_sites mismatch", "exact", ()
    return None, "exact", ()


def _level_demoted(saved_level: Any, current_level: Any) -> bool:
    """Whether the saved option level is above the current one (or not comparable)."""
    if saved_level is None or current_level is None:
        return False
    try:
        return int(saved_level) > int(current_level)
    except (TypeError, ValueError):
        return True


def _reuse_space_mode(
    payload: dict[str, Any],
    resolved: ResolvedSpace,
    tc: TuneConfig,
) -> tuple[str | None, str, tuple[str, ...]]:
    """Classify a result JSON against the current grid.

    Returns ``(skip_reason, mode, padded_keys)``. ``mode`` is ``exact``
    (same keys) or ``promote`` (saved keys are a nested subset: option-level
    1→2, 2→3, or 1→3). Demoting a larger space onto a smaller one is skipped.
    """
    keys = payload.get("search_space_keys")
    current_keys = list(resolved.keys)
    saved_level = payload.get("option_level")
    current_level = tc.option_level

    if keys is None:
        if saved_level is not None and current_level is not None and saved_level != current_level:
            return "option_level mismatch", "exact", ()
        return _exact_rest(payload, resolved, tc)

    saved_keys = list(keys)
    saved_set = set(saved_keys)
    current_set = set(current_keys)

    if saved_keys == current_keys:
        return _exact_rest(payload, resolved, tc)

    if saved_keys and saved_set < current_set:
        if not _values_lists_match(payload.get("search_space_values"), resolved.knobs, saved_keys):
            return "search_space_values mismatch", "promote", ()
        if _level_demoted(saved_level, current_level):
            return "option_level mismatch", "promote", ()
        extra = tuple(k for k in current_keys if k not in saved_set)
        return None, "promote", extra

    if saved_set - current_set:
        return "search_space_keys mismatch (cannot demote option_level)", "exact", ()
    return "search_space_keys mismatch", "exact", ()


def _reuse_skip_reason(
    payload: dict[str, Any],
    resolved: ResolvedSpace,
    tc: TuneConfig,
) -> str | None:
    """Why a result file cannot be reused for this run (None when it can)."""
    identity = _reuse_identity_skip(payload, resolved, tc)
    if identity:
        return identity
    reason, _mode, _extra = _reuse_space_mode(payload, resolved, tc)
    return reason


def _point_from_trial(
    trial: dict[str, Any],
    resolved: ResolvedSpace,
    source: str,
) -> _ReusedPoint | None:
    """The reusable point of a saved ``trial`` in the current space, or None when it does not fit."""
    cfg = trial.get("config")
    if not isinstance(cfg, dict):
        cfg = {}
    cfg = {k: cfg[k] for k in resolved.keys if k in cfg}
    idx = _as_index(trial.get("candidate_multidim_index") or trial.get("search_space_index"))
    if idx is None or len(idx) != len(resolved.keys):
        try:
            idx = resolved.encode({**resolved.baseline_config, **cfg})
        except (KeyError, ValueError, IndexError):
            return None
    try:
        cfg = resolved.decode(idx)
    except (IndexError, KeyError, ValueError):
        return None
    span = _span_from_trial(trial)
    valid = bool(trial.get("valid")) and math.isfinite(span)
    return _ReusedPoint(
        index=idx,
        config=cfg,
        span=span,
        valid=valid,
        source=source,
        raw=dict(trial),
    )


def _keep_newer_finite(existing: _ReusedPoint | None, incoming: _ReusedPoint) -> _ReusedPoint:
    """The point to keep for one index: the incoming one unless only the existing one is finite."""
    if existing is None:
        return incoming
    old_finite = math.isfinite(existing.span)
    new_finite = math.isfinite(incoming.span)
    if new_finite:
        return incoming
    if old_finite and not new_finite:
        return existing
    return incoming


def _read_reuse_payload(path: Path, name: str, bundle: ReuseBundle) -> dict[str, Any] | None:
    """Parse one result file; a malformed file is noted on ``bundle.skipped`` and yields None."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        bundle.skipped.append(f"{name}: malformed ({exc})")
        return None
    if not isinstance(payload, dict):
        bundle.skipped.append(f"{name}: not a JSON object")
        return None
    return payload


def _collect_points(
    payload: dict[str, Any],
    name: str,
    resolved: ResolvedSpace,
    by_index: dict[tuple[int, ...], _ReusedPoint],
) -> int:
    """Add the usable trials of ``payload`` to ``by_index``; returns how many were loaded."""
    loaded = 0
    for trial in payload.get("trials") or []:
        if not isinstance(trial, dict):
            continue
        point = _point_from_trial(trial, resolved, name)
        if point is None:
            continue
        by_index[point.index] = _keep_newer_finite(by_index.get(point.index), point)
        loaded += 1
    return loaded


def load_reused_trials(
    tc: TuneConfig,
    resolved: ResolvedSpace,
) -> ReuseBundle:
    """Load compatible result JSON from ``tc.out_dir``. Never raises."""
    bundle = ReuseBundle()
    if not getattr(tc, "reuse", True):
        return bundle
    try:
        out_dir = tc.out_dir
    except Exception:
        return bundle
    by_index: dict[tuple[int, ...], _ReusedPoint] = {}
    for name in REUSE_RESULT_FILES:
        path = out_dir / name
        if not path.is_file():
            continue
        payload = _read_reuse_payload(path, name, bundle)
        if payload is None:
            continue
        identity = _reuse_identity_skip(payload, resolved, tc)
        if identity:
            bundle.skipped.append(f"{name}: {identity}")
            continue
        reason, mode, extra = _reuse_space_mode(payload, resolved, tc)
        if reason:
            bundle.skipped.append(f"{name}: {reason}")
            continue
        if mode == "promote":
            saved_level = payload.get("option_level")
            extra_s = ", ".join(extra)
            bundle.promoted.append(
                f"{name}: option_level {saved_level} -> {tc.option_level}"
                + (f"; padded knobs: {extra_s}" if extra_s else "")
            )
        if _collect_points(payload, name, resolved, by_index):
            bundle.files.append(name)
    bundle.points = list(by_index.values())
    return bundle


def _log_reuse(log_path: Path, bundle: ReuseBundle) -> None:
    """Write what was skipped, promoted and loaded from earlier results to the search log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as lf:
        for reason in bundle.skipped:
            lf.write(f"reuse skipped: {reason}\n")
        for note in bundle.promoted:
            lf.write(f"reuse: promoted {note}\n")
        if bundle.files:
            lf.write(
                f"reuse: loaded {len(bundle.points)} trials "
                f"({bundle.valid_count} valid) from {', '.join(bundle.files)}\n"
            )


def _reuse_stats(bundle: ReuseBundle) -> dict[str, Any]:
    """The reuse counters of the result JSON."""
    return {
        "reused_trials": len(bundle.points),
        "reused_valid": bundle.valid_count,
        "reused_files": list(bundle.files),
        "reused_promoted": bool(bundle.promoted),
        "reused_promote_notes": list(bundle.promoted),
    }


def _ingest_reused_points(
    bundle: ReuseBundle,
    *,
    acct: UniqueBudgetAccount,
    cache: dict[tuple[int, ...], float] | None,
    trials: list[dict[str, Any]],
    state: EarlyStopState,
    baseline_span: float,
    method: str,
    task: str,
    seeds: list[dict[str, Any]],
) -> set[tuple[int, ...]]:
    """Fill budget/cache/history from reused points. Returns their indices."""
    seen: set[tuple[int, ...]] = set()
    for point in bundle.points:
        if not acct.adopt_reused(point.index, point.valid):
            continue
        seen.add(point.index)
        if cache is not None:
            cache[point.index] = point.span
        raw = dict(point.raw)
        raw["config"] = point.config
        raw["device_span_us"] = point.span
        raw["valid"] = point.valid
        raw["reused"] = True
        raw["reused_from"] = point.source
        label = raw.get("label") or (f"{method}_reused_{'_'.join(str(x) for x in point.index)}")
        raw["label"] = label
        iteration = len(trials)
        best_so_far = state.best
        best_label = state.best_label
        state.update(point.span, label)
        if point.span < best_so_far:
            best_so_far = point.span
            best_label = label
        res = enrich_history(
            raw,
            iteration=iteration,
            method=method,
            task=task,
            base_span=baseline_span,
            best_so_far_us=best_so_far,
            best_so_far_label=best_label,
            seed_kind=raw.get("seed_kind") or seed_kind_for(point.config, seeds),
        )
        res["candidate_multidim_index"] = list(point.index)
        res["search_space_index"] = list(point.index)
        res["reused"] = True
        res["reused_from"] = point.source
        trials.append(res)
    return seen
