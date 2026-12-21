# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Budget keys, request caps, attempt timeouts and space provenance for result files."""

from __future__ import annotations

import hashlib
from typing import Any
from ..kernel import KernelInputs
from ..heuristic_tiles import TILE_SHAPE_KNOBS, heuristic_tiles_active
from ..search_space import ResolvedSpace, canonical_knob
from .settings.constants import OPTUNA_N_TRIALS_CAP
from .util import _impl_sha256, _workload_sha256


def _worker_timeout(tc: "TuneConfig", remaining: float) -> float:
    """Seconds one worker may run: the per-worker cap, bounded by the remaining budget time."""
    cap = max(float(tc.worker_timeout_s), 1.0)
    if remaining <= 0:
        return 1.0
    return min(cap, float(remaining))


def _tile_delta(cfg: dict[str, Any], centers: dict[str, Any] | None) -> dict[str, Any]:
    """The tile-shape entries of ``cfg`` that differ from the heuristic centers."""
    mid = {canonical_knob(k): v for k, v in dict(centers or {}).items()}
    out: dict[str, Any] = {}
    for key, val in dict(cfg or {}).items():
        base = canonical_knob(key)
        if base not in TILE_SHAPE_KNOBS:
            continue
        if mid.get(base) != val:
            out[key] = val
    return out


def _budget_key(resolved: ResolvedSpace, cfg: dict[str, Any]) -> tuple:
    """Unique-candidate key: search-space index plus any one-axis tile delta."""
    proj: dict[str, Any] = {}
    for key in resolved.keys:
        if key in cfg:
            proj[key] = cfg[key]
        elif key in resolved.baseline_config:
            proj[key] = resolved.baseline_config[key]
    try:
        base = resolved.encode(proj) if proj else ()
    except (KeyError, ValueError):
        base = ()
    delta = _tile_delta(cfg, (resolved.provenance or {}).get("heuristic_centers") or {})
    if not delta:
        return tuple(base)
    blob = "|".join(f"{k}={delta[k]}" for k in sorted(delta)).encode()
    extra = int.from_bytes(hashlib.md5(blob).digest()[:8], "big") % (2**31)
    return tuple(base) + (-1, extra)


def _optuna_n_trials(tc: "TuneConfig", space_size: int) -> int:
    """Optuna ``n_trials``: enough retries for invalids, never space_size * 8."""
    if space_size <= 0:
        return max(tc.budget, 1)
    retry_allowance = min(max(space_size, 1) * 8, OPTUNA_N_TRIALS_CAP)
    return max(tc.budget * 16, retry_allowance, 128)


def _space_provenance(
    spec: KernelInputs,
    resolved: ResolvedSpace,
    seeds: list[dict[str, Any]] | None = None,
    tc: "TuneConfig | None" = None,
) -> dict[str, Any]:
    """Provenance record of a resolved search space (and, with ``tc``, of the task) for the ledger."""
    out = {
        "search_space_profile": resolved.profile,
        "search_space_keys": resolved.keys,
        "search_space_shape": resolved.shape,
        "search_space_size": resolved.size,
        "search_space_overrides": resolved.overrides,
        "search_space_values": {k: list(v) for k, v in resolved.knobs.items()},
        "callsite_counts": (resolved.provenance or {}).get("callsite_counts"),
        "option_level": (resolved.provenance or {}).get("option_level"),
        "pinned_by_identifier": (resolved.provenance or {}).get("pinned_by_identifier") or [],
        "pinned_by_heuristic": (resolved.provenance or {}).get("pinned_by_heuristic") or [],
        "heuristic_tiles": bool((resolved.provenance or {}).get("heuristic_tiles")),
        "hardware": (resolved.provenance or {}).get("hardware"),
        "discovered_patch_sites": (resolved.provenance or {}).get("discovered_patch_sites") or {},
        "searched_patch_sites": (resolved.provenance or {}).get("searched_patch_sites") or {},
    }
    if tc is not None:
        out["task"] = tc.task
        out["resolve_identifiers"] = bool(tc.resolve_identifiers)
        out["enable_sites"] = list(tc.enable_sites)
        out["disable_sites"] = list(tc.disable_sites)
        out["heuristic_tiles"] = heuristic_tiles_active(tc, resolved)
        out["impl_sha256"] = _impl_sha256(tc)
        out.update(_workload_sha256(tc))
    if seeds is not None:
        out["search_seeds"] = [{"kind": s["kind"], "config": dict(s["config"])} for s in seeds]
    return out
