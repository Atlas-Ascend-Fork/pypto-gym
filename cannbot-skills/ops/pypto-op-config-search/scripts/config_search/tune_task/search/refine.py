# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Refinement: one- and two-knob changes of the best valid candidates."""

from __future__ import annotations

import json
import math
import random
from typing import Any, Callable
from ...guided_search import split_proposals
from ...search_space import canonical_knob, site_knob
from ..patching.tokens import _VEC_SETTER_RE, _call_spans
from ..patching.regions import scope_regions
from ..settings.tune_config import TuneConfig
from .optuna.codec import _cube_sites_for, cube_joint_knobs


def _vec_site_regions(materialized: str) -> dict[int, int | None]:
    """Vector setter index -> index of the ``sg_set_scope`` region holding it."""
    regions = scope_regions(materialized)
    bounds: list[tuple[int, int]] = []
    for i, (op, cl) in enumerate(regions):
        if cl is not None:
            end = cl[0]
        else:
            end = regions[i + 1][0][0] if i + 1 < len(regions) else len(materialized)
        bounds.append((op[0], end))
    out: dict[int, int | None] = {}
    for i, (start, _end) in enumerate(_call_spans(materialized, _VEC_SETTER_RE)):
        out[i] = next((r for r, (a, b) in enumerate(bounds) if a <= start < b), None)
    return out


def _cube_axes_for(
    tc: TuneConfig,
    space: dict[str, list[Any]],
) -> list[tuple[str, str, list[tuple[Any, Any]], int | None, int | None]]:
    """(L0 knob, L1 knob, accepted pairs, impl L0, impl L1) per Cube callsite axis."""
    cube_axes: list[tuple[str, str, list[tuple[Any, Any]], int | None, int | None]] = []
    sites = _cube_sites_for(tc)
    joint = cube_joint_knobs(space, sites)
    for site in sites:
        for ax in ("n", "k", "m"):
            k0 = site_knob(f"cube_{ax}L0", site.index, site.n_sites)
            k1 = site_knob(f"cube_{ax}L1", site.index, site.n_sites)
            if k0 not in space or k1 not in space:
                continue
            jname = site_knob(f"cube_{ax}", site.index, site.n_sites)
            pairs = list(joint[jname][2]) if jname in joint else [(a, b) for a in space[k0] for b in space[k1]]
            cube_axes.append((k0, k1, pairs, site.impl.get(f"cube_{ax}L0"), site.impl.get(f"cube_{ax}L1")))
    return cube_axes


# Choose among the top three candidates with weights 3:2:1 and change
# one or two knobs. Structural knobs get triple weight. Prefer rarely
# measured values on some draws to revisit choices after early failures.
REFINE_TOP = 3


REFINE_TWO_KNOBS = 0.3


REFINE_PREFER_RARE = 0.5


REFINE_ATTEMPTS = 40


# The refinement's first proposals undo the Vector group steps of the best
# candidate site by site (guided_search.GroupSplitCoord), at most this many.
REFINE_SPLITS_MAX = 6


# Before the splits, the guided search's late moves (near misses and
# timeouts on tile moves, guided_search.LATE_NEAR_MISS) are re-applied
# to the best candidate one by one (--late-retry-max of them); a move that timed out
# gets this multiple of the worker timeout.
LATE_TIMEOUT_FACTOR = 2.0


REFINE_STRUCTURAL = (
    "unroll_list",
    "scope_region",
    "stitch_function_max_num",
    "device_sched_mode",
    "vec_nbuffer",
    "cache_policy",
    "valid_shape_optimize",
    "tile_const",
    "combine_axis",
    "cube_l1_reuse",
    "cube_nbuffer",
    "enable_split_k",
)


class _Refiner:
    """Proposes refinement candidates from the measured trials (search-space keys)."""

    def __init__(
        self,
        space: dict[str, list[Any]],
        cube_axes: list[tuple[str, str, list[tuple[Any, Any]], Any, Any]],
        seed: int,
        splits: list[Any] | None = None,
        late_fn: Callable[[], list[dict[str, Any]]] | None = None,
        late_max: int = 0,
    ) -> None:
        """Build the knob list, joint Cube pairs, weights and RNG from the space and the optional split/late sources."""
        self.space = space
        self.splits = list(splits or [])
        self._split_queue: list[dict[str, Any]] | None = None
        self.split_proposed = 0
        # The moves come from late_fn when the refinement
        # starts; each is applied to the best candidate at the time it is proposed.
        self.late_fn = late_fn
        self.late_max = max(0, int(late_max))
        self._late_queue: list[dict[str, Any]] | None = None
        self.late_proposed = 0
        self.last_late: dict[str, Any] | None = None  # the late move behind the last proposal
        self.joint: dict[str, tuple[str, str, list[tuple[Any, Any]]]] = {}
        in_joint: set[str] = set()
        for k0, k1, pairs, _i0, _i1 in cube_axes:
            if k0 in space and k1 in space and pairs:
                self.joint[f"{k0}/{k1}"] = (k0, k1, list(pairs))
                in_joint.update((k0, k1))
        self.names = [k for k in space if k not in in_joint and len(space[k]) > 1]
        self.names += list(self.joint)
        self.weights = [
            3.0 if (n in space and canonical_knob(n).startswith(REFINE_STRUCTURAL)) else 1.0 for n in self.names
        ]
        self.rng = random.Random(int(seed) + 7)

    @staticmethod
    def _vk(v: Any) -> str:
        """A canonical JSON string of value ``v``, to compare values of different types."""
        return json.dumps(v, sort_keys=True, default=str)

    @staticmethod
    def _top_valid(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The ``REFINE_TOP`` fastest valid trials, best first."""
        return sorted(
            (t for t in trials if t.get("valid") and math.isfinite(float(t.get("device_span_us", math.inf)))),
            key=lambda t: float(t.get("device_span_us")),
        )[:REFINE_TOP]

    def propose(self, trials: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The next refinement candidate (late move, group split, else a random change), or None."""
        top = self._top_valid(trials)
        self.last_late = None
        if not top or not self.names:
            return None
        best = top[0].get("config") or {}
        cand = self._next_late(best)
        if cand is not None:
            return cand
        cand = self._next_split(best)
        if cand is not None:
            return cand
        pick = self.rng.choices(range(len(top)), weights=[3, 2, 1][: len(top)])[0]
        src = top[pick].get("config") or {}
        cfg = {k: src.get(k) for k in self.space}
        for _ in range(2 if self.rng.random() < REFINE_TWO_KNOBS else 1):
            name = self.rng.choices(self.names, weights=self.weights)[0]
            if name in self.joint:
                self._change_joint(cfg, name)
            else:
                self._change_knob(cfg, name, trials)
        return cfg

    def _next_late(self, best: dict[str, Any]) -> dict[str, Any] | None:
        """The next queued late move applied to ``best``, or None when none is left or useful."""
        if self._late_queue is None:
            self._late_queue = list(self.late_fn() or []) if self.late_fn is not None and self.late_max else []
        while self._late_queue and self.late_proposed < self.late_max:
            move = self._late_queue.pop(0)
            cfg = {k: best.get(k) for k in self.space}
            cand = {**cfg, **{k: v for k, v in move.get("change").items() if k in self.space}}
            if all(self._vk(cand.get(k)) == self._vk(cfg.get(k)) for k in cand):
                continue  # the best candidate already has this move
            self.late_proposed += 1
            self.last_late = move
            return cand
        return None

    def _next_split(self, best: dict[str, Any]) -> dict[str, Any] | None:
        """The next Vector group split of ``best``, or None when the queue is empty."""
        if self._split_queue is None:
            self._split_queue = split_proposals(self.splits, {k: best.get(k) for k in self.space}, REFINE_SPLITS_MAX)
        if self._split_queue:
            self.split_proposed += 1
            return self._split_queue.pop(0)
        return None

    def _change_joint(self, cfg: dict[str, Any], name: str) -> None:
        """Move the Cube L0/L1 pair ``name`` of ``cfg`` to another accepted pair."""
        k0, k1, pairs = self.joint[name]
        here = (self._vk(cfg.get(k0)), self._vk(cfg.get(k1)))
        choices = [pq for pq in pairs if (self._vk(pq[0]), self._vk(pq[1])) != here]
        if choices:
            cfg[k0], cfg[k1] = self.rng.choice(choices)

    def _change_knob(self, cfg: dict[str, Any], name: str, trials: list[dict[str, Any]]) -> None:
        """Set knob ``name`` of ``cfg`` to another value, preferring rarely measured ones half the time."""
        vals = [v for v in self.space[name] if self._vk(v) != self._vk(cfg.get(name))]
        if not vals:
            return
        if self.rng.random() < REFINE_PREFER_RARE:
            seen_n = {self._vk(v): 0 for v in vals}
            for t in trials:
                tv = self._vk((t.get("config") or {}).get(name))
                if t.get("valid") and tv in seen_n:
                    seen_n[tv] += 1
            low = min(seen_n.values())
            vals = [v for v in vals if seen_n[self._vk(v)] == low]
        cfg[name] = self.rng.choice(vals)
