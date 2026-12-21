# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Guided search (full search): coordinate moves from the incumbent before TPE.

Changing many knobs at once makes it hard to tell which change helped.
Guided search tests individual settings or small groups of interacting
settings while holding the rest of the incumbent fixed.

The search visits coordinates in priority order (unroll per loop, scope
regions, nbuffer, Vector tile groups per scope region, Cube (L0, L1) pairs
per callsite axis, device schedule, stitch, ``*_TILE`` constants, valid
shape, split-K, cache policy).
Each coordinate proposes moves from the incumbent (one grid step, a preferred
jump, or one of a few alternatives) and keeps going in a direction while the
measured span improves by more than ``eps``. A move that fails (timeout, OOM,
error or pre-check reject) ends that direction. A move whose patched source
equals an already measured one is answered from that measurement, so no-op
moves cost nothing. The search stops when a full sweep finds nothing, or at
``share`` x budget valid measurements; TPE spends the rest, told every result.

Pairs of ``*_TILE`` constants are also stepped together
(:class:`JointTileCoord`): some pay off only jointly and are slower one at a time.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from .search_space import IMPL_VALUE, callsite_index, canonical_knob

SourceFn = Callable[[dict[str, Any]], "str | None"]


def _k(v: Any) -> str:
    """Canonical string of one knob value (for equality across lists, tuples and strings)."""
    return json.dumps(v, sort_keys=True, default=str)


def _cfg_key(cfg: dict[str, Any], keys: list[str]) -> str:
    """Canonical string of ``cfg`` restricted to ``keys``."""
    return _k({k: cfg.get(k) for k in keys})


def _num(v: Any) -> int | None:
    """``v`` as an int when it is one (or a digit string), else None; booleans are not numbers."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def _changed(cfg: dict[str, Any], moved: dict[str, Any], keys: Any) -> dict[str, Any] | None:
    """``moved`` unless it equals ``cfg`` on every one of ``keys`` (a move that changes nothing)."""
    return None if all(_k(moved.get(x)) == _k(cfg.get(x)) for x in keys) else moved


def unroll_rank(v: Any) -> float:
    """Aggressiveness of an ``unroll_list`` value; None and [1] both rank 0."""
    if v is None or (isinstance(v, str) and v == IMPL_VALUE):
        return 0.0
    if isinstance(v, (list, tuple)):
        vals = [int(x) for x in v if isinstance(x, int)]
        if not vals:
            return 0.0
        top = max(vals)
        # [2] and [2, 1] both unroll by 2; the list with the tail is a bit more code.
        return math.log2(top) + (0.25 if len(vals) > 1 else 0.0)
    return 0.0


# --------------------------------------------------------------------------- #
# Coordinates
# --------------------------------------------------------------------------- #
class Coordinate:
    """A group of knobs moved together. ``directions`` are tried in order."""

    name: str = ""
    # Keep moving in a direction while it improves.
    continues: bool = True
    # Try every direction even after one improved (unordered alternatives).
    exhaustive: bool = False
    # Non-improving (but valid) steps tolerated before a direction ends.
    patience: int = 0

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """The directions to try from ``cfg``, in order."""
        raise NotImplementedError

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """``cfg`` moved one step in direction ``d``, or None when the step does not exist."""
        raise NotImplementedError


@dataclass
class OrderedCoord(Coordinate):
    """One knob over an ordered value list; optional first ``jump`` value."""

    knob: str
    values: list[Any]
    jump: Any = None
    first_dir: int = +1
    name: str = ""
    exhaustive: bool = True
    continues: bool = True
    patience: int = 0

    def __post_init__(self) -> None:
        """Name the coordinate after its knob when no name was given."""
        if not self.name:
            self.name = self.knob

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """The optional jump first, then one grid step each way (``first_dir`` first)."""
        out: list[Any] = []
        cur = cfg.get(self.knob)
        if self.jump is not None and _k(cur) != _k(self.jump) and self._index(self.jump) is not None:
            out.append("jump")
        out += [self.first_dir, -self.first_dir]
        return out

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """One grid step (or the jump) of the knob from ``cfg``; None when it leaves the list."""
        cur = cfg.get(self.knob)
        if d == "jump":
            if _k(cur) == _k(self.jump):
                return None
            return {**cfg, self.knob: self.jump}
        i = self._index(cur)
        if i is None:
            return None
        j = i + int(d)
        if not 0 <= j < len(self.values):
            return None
        return {**cfg, self.knob: self.values[j]}

    def _index(self, v: Any) -> int | None:
        """Position of value ``v`` in the value list, or None."""
        for i, x in enumerate(self.values):
            if _k(x) == _k(v):
                return i
        return None


@dataclass
class ChoiceCoord(Coordinate):
    """One knob, unordered: try each alternative value once."""

    knob: str
    values: list[Any]
    name: str = ""
    exhaustive: bool = True
    continues: bool = False

    def __post_init__(self) -> None:
        """Name the coordinate after its knob when no name was given."""
        if not self.name:
            self.name = self.knob

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """Every value other than the current one."""
        cur = _k(cfg.get(self.knob))
        return [v for v in self.values if _k(v) != cur]

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """``cfg`` with the knob set to ``d``; None when it already is."""
        if _k(cfg.get(self.knob)) == _k(d):
            return None
        return {**cfg, self.knob: d}


@dataclass
class GroupStepCoord(Coordinate):
    """Several knobs (one Vector dim of a scope region) stepped together."""

    knobs: list[str]
    grids: dict[str, list[int]]
    name: str = ""
    first_dir: int = +1
    exhaustive: bool = False
    continues: bool = True

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """One grid step each way, ``first_dir`` first."""
        return [self.first_dir, -self.first_dir]

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """Every knob of the group moved one grid step in direction ``d``; None when none can move."""
        out = dict(cfg)
        changed = False
        for kn in self.knobs:
            v = _num(cfg.get(kn))
            grid = self.grids.get(kn) or []
            if v is None or v not in grid:
                continue
            j = grid.index(v) + int(d)
            if 0 <= j < len(grid):
                out[kn] = grid[j]
                changed = True
        return out if changed else None


# A group step changes all Vector sites in a scope together. After other
# settings change, a different tile may suit one site better. Refinement
# revisits individual sites, splitting large groups to bound the work.
SPLIT_MAX_SITES = 4


@dataclass
class GroupSplitCoord(Coordinate):
    """Part of a group step undone: each moved site alone, or each half of them.

    ``knobs`` / ``grids`` as in :class:`GroupStepCoord`; ``impl`` holds each knob's
    value before the search. A site has moved when its value differs from the impl's.
    With 2 .. :data:`SPLIT_MAX_SITES` moved sites, each one steps alone one grid value
    toward its impl value, and on while that improves (past the impl value too). With
    more, the first and the second half of the moved sites are each set back to their
    impl values, once.
    """

    knobs: list[str]
    grids: dict[str, list[int]]
    impl: dict[str, Any]
    name: str = ""
    exhaustive: bool = True
    continues: bool = True

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """Per moved site a one-step undo, or (many sites) setting each half back to the impl values."""
        moved = self._moved(cfg)
        if len(moved) < 2:
            return []  # one moved site: the group step itself covered it
        if len(moved) <= SPLIT_MAX_SITES:
            return [("one", kn, -1 if _num(self.impl[kn]) < _num(cfg[kn]) else +1) for kn in moved]
        half = len(moved) // 2
        return [("set", tuple(moved[:half]), 0), ("set", tuple(moved[half:]), 0)]

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """Apply a ``("one", knob, step)`` or ``("set", knobs, 0)`` direction; None when nothing changes."""
        kind, what, step = d
        if kind == "one":
            grid = self.grids.get(what) or []
            v = _num(cfg.get(what))
            if v is None or v not in grid:
                return None
            j = grid.index(v) + step
            return {**cfg, what: grid[j]} if 0 <= j < len(grid) else None
        moved = {**cfg, **{kn: self.impl.get(kn) for kn in what}}
        return _changed(cfg, moved, what)

    def _moved(self, cfg: dict[str, Any]) -> list[str]:
        """The knobs of the group whose value differs from the impl's."""
        out = []
        for kn in self.knobs:
            v, b = _num(cfg.get(kn)), _num(self.impl.get(kn))
            if v is None or b is None:
                continue
            if v != b and v in (self.grids.get(kn) or []):
                out.append(kn)
        return out


# (L0 step, L1 step) moves of a Cube axis, in the order they are tried: one
# grid step of L1 up (more reuse), both up, both down. Grid steps, not x2, so
# the kernel's real dimensions (e.g. 320) in the grid are reachable.
CUBE_MOVES: tuple[tuple[int, int], ...] = ((0, +1), (+1, +1), (-1, -1))


@dataclass
class CubeCoord(Coordinate):
    """One Cube axis of one callsite: moves between accepted (L0, L1) pairs."""

    k0: str
    k1: str
    pairs: list[tuple[Any, Any]]
    impl0: int | None = None
    impl1: int | None = None
    name: str = ""
    exhaustive: bool = False
    continues: bool = True

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """Indices into :data:`CUBE_MOVES`."""
        return list(range(len(CUBE_MOVES)))

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """Apply Cube move ``d`` to the (L0, L1) pair; None when no accepted pair matches."""
        a, b = self._numeric(cfg.get(self.k0), cfg.get(self.k1))
        if a is None or b is None:
            return None
        g0, g1 = self._grids()
        if a not in g0 or b not in g1:
            return None
        s0, s1 = CUBE_MOVES[int(d)]
        i0, i1 = g0.index(a) + s0, g1.index(b) + s1
        if not (0 <= i0 < len(g0) and 0 <= i1 < len(g1)):
            return None
        ta, tb = g0[i0], g1[i1]
        for pa, pb in self.pairs:
            if self._numeric(pa, pb) == (ta, tb):
                return {**cfg, self.k0: pa, self.k1: pb}
        return None

    def _numeric(self, a: Any, b: Any) -> tuple[int | None, int | None]:
        """The numeric values of a pair (an 'impl' value counts as the kernel's own tile)."""
        na = self.impl0 if (isinstance(a, str) and a == IMPL_VALUE) else _num(a)
        nb = self.impl1 if (isinstance(b, str) and b == IMPL_VALUE) else _num(b)
        return na, nb

    def _grids(self) -> tuple[list[int], list[int]]:
        """Sorted L0 and L1 values of the accepted pairs."""
        g0, g1 = set(), set()
        for pa, pb in self.pairs:
            na, nb = self._numeric(pa, pb)
            if na is not None:
                g0.add(na)
            if nb is not None:
                g1.add(nb)
        return sorted(g0), sorted(g1)


CubeAxis = tuple[str, str, list[tuple[Any, Any]], "int | None", "int | None"]

# A single-axis step can lose even when trading K for N helps. Reserve
# joint moves for L1 tiles with a long-to-short side ratio of at least 4:1.
# Rank less elongated shapes near the current area to limit the search.
# Equal area says nothing about traffic or speedup. Measure each proposal.
JOINT_CUBE_ALTS = 3
JOINT_CUBE_MAX_AREA = 2.0
JOINT_CUBE_MIN_ASPECT = 2.0  # log2(K1 / N1), absolute


@dataclass
class JointCubeCoord(Coordinate):
    """The K and N (L0, L1) pairs of one Cube callsite moved together.

    Only for an elongated L1 tile (``|log2(K1 / N1)| >=`` :data:`JOINT_CUBE_MIN_ASPECT`).
    Alternatives change both axes, make the tile less elongated and keep the L1
    tile area (K x N) within a factor :data:`JOINT_CUBE_MAX_AREA` of the
    incumbent's: equal-area changes first, then the smallest area change, the
    squarer tile first. Each axis takes the pair (v, v) when accepted, else
    (current L0, v), else the accepted pair with the largest L0 <= v.
    """

    k: CubeAxis
    n: CubeAxis
    name: str = ""
    exhaustive: bool = True
    continues: bool = False
    max_alts: int = JOINT_CUBE_ALTS

    @staticmethod
    def numeric_value(v: Any, impl: int | None) -> int | None:
        """Resolve a tile value through the existing numeric conversion."""
        return JointCubeCoord._numeric(v, impl)

    @staticmethod
    def _numeric(v: Any, impl: int | None) -> int | None:
        """Numeric tile value; the 'impl' value counts as ``impl``."""
        return impl if (isinstance(v, str) and v == IMPL_VALUE) else _num(v)

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """Up to ``max_alts`` joint (K pair, N pair) alternatives toward a squarer L1 tile."""
        k0, k1, kpairs, ki0, ki1 = self.k
        n0, n1, npairs, ni0, ni1 = self.n
        ck0, ck1 = self._numeric(cfg.get(k0), ki0), self._numeric(cfg.get(k1), ki1)
        cn0, cn1 = self._numeric(cfg.get(n0), ni0), self._numeric(cfg.get(n1), ni1)
        if not ck1 or not cn1:
            return []
        aspect = abs(math.log2(ck1 / cn1))
        if aspect < JOINT_CUBE_MIN_ASPECT - 1e-9:
            return []
        kgrid = sorted({x for x in (self._numeric(b, ki1) for _a, b in kpairs) if x})
        ngrid = sorted({x for x in (self._numeric(b, ni1) for _a, b in npairs) if x})
        cur = (ck0, ck1, cn0, cn1)
        ranked = []
        for kt in kgrid:
            for nt in ngrid:
                alt = self._alternative(kt, nt, cur, aspect)
                if alt is not None:
                    ranked.append(alt)
        ranked.sort(key=lambda x: x[0])
        return [alt for _r, alt in ranked[: self.max_alts]]

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """Apply the joint alternative ``d``; None when it changes nothing."""
        (ka, kb), (na, nb) = d
        k0, k1 = self.k[0], self.k[1]
        n0, n1 = self.n[0], self.n[1]
        moved = {**cfg, k0: ka, k1: kb, n0: na, n1: nb}
        return _changed(cfg, moved, (k0, k1, n0, n1))

    def _alternative(
        self, kt: int, nt: int, cur: tuple[int | None, int, int | None, int], aspect: float
    ) -> tuple[tuple[bool, float, float], tuple[tuple[Any, Any], tuple[Any, Any]]] | None:
        """The ranked joint move to L1 tiles (``kt``, ``nt``) from ``cur`` = (K L0, K L1, N L0, N L1), or None."""
        ck0, ck1, cn0, cn1 = cur
        if kt == ck1 or nt == cn1:
            return None
        r = math.log2(kt * nt / float(ck1 * cn1))
        if abs(r) > math.log2(JOINT_CUBE_MAX_AREA) + 1e-9:
            return None
        a2 = abs(math.log2(kt / nt))
        if a2 >= aspect - 1e-9:
            return None  # toward a square tile only
        kp, np_ = self._pick(self.k, kt, ck0), self._pick(self.n, nt, cn0)
        if kp is None or np_ is None:
            return None
        return (abs(r) > 1e-9, abs(r), a2), (kp, np_)

    def _pick(self, axis: CubeAxis, target: int, cur_l0: int | None) -> tuple[Any, Any] | None:
        """The accepted pair of ``axis`` for L1 tile ``target`` (see the class docstring), or None."""
        _k0, _k1, pairs, i0, i1 = axis
        num = [((self._numeric(a, i0), self._numeric(b, i1)), (a, b)) for a, b in pairs]
        for want in ((target, target), (cur_l0, target)):
            for nb, raw in num:
                if nb == want:
                    return raw
        fits = [(nb[0], raw) for nb, raw in num if nb[1] == target and nb[0] is not None and nb[0] <= target]
        return max(fits, key=lambda x: x[0])[1] if fits else None


# Try the traced extent directly when an intermediate grid step might
# end the search in that direction. Group eligible callsites so the number
# of proposals stays bounded. "l1" keeps L0, "both" sets L0 and L1.
WHOLE_AXIS_MOVES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("n",), "both"),
    (("n",), "l1"),
    (("k",), "both"),
    (("k",), "l1"),
    (("m", "k", "n"), "l1"),
    (("m", "k", "n"), "both"),
)
WHOLE_AXIS_MAX = 1024  # the Cube grid's largest kernel dimension


@dataclass
class CubeWholeAxisCoord(Coordinate):
    """Cube tiles of every callsite set to the whole traced extent of an axis.

    ``axes`` maps (callsite index, "m" / "k" / "n") to that axis's
    :data:`CubeAxis` and the largest matmul extent traced under the callsite's
    setter (half of it when the whole exceeds :data:`WHOLE_AXIS_MAX`). Only
    axes whose L1 is below that extent move; an alternative skips a callsite
    whose target pair the axis does not accept.
    """

    axes: dict[tuple[int, str], tuple[CubeAxis, int]]
    name: str = "cube whole axis"
    exhaustive: bool = True
    continues: bool = False

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """The distinct whole-axis alternatives of :data:`WHOLE_AXIS_MOVES` that change something."""
        alts: list[dict[str, Any]] = []
        seen: set[Any] = set()
        for which, form in WHOLE_AXIS_MOVES:
            d: dict[str, Any] = {}
            for (_site, ax), (axis, whole) in sorted(self.axes.items()):
                if ax not in which:
                    continue
                k0, k1, pairs, i0, i1 = axis
                c0 = JointCubeCoord.numeric_value(cfg.get(k0), i0)
                c1 = JointCubeCoord.numeric_value(cfg.get(k1), i1)
                if c1 is None or whole <= c1:
                    continue
                want = (c0, whole) if form == "l1" else (whole, whole)
                raw = next(
                    (
                        p
                        for p in pairs
                        if (JointCubeCoord.numeric_value(p[0], i0), JointCubeCoord.numeric_value(p[1], i1)) == want
                    ),
                    None,
                )
                if raw is not None:
                    d[k0], d[k1] = raw
            key = tuple(sorted((k, _k(v)) for k, v in d.items()))
            if d and key not in seen:
                seen.add(key)
                alts.append(d)
        return alts

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """Apply alternative ``d``; None when it changes nothing."""
        moved = {**cfg, **d}
        return _changed(cfg, moved, d)


# A pair of tile constants can improve together even if either step alone
# regresses. Limit the number of pairs in source order to bound the cost.
JOINT_TILE_PAIRS = 3
JOINT_TILE_DIRECTIONS: tuple[tuple[int, int], ...] = ((+1, +1), (-1, -1), (+1, -1), (-1, +1))


@dataclass
class JointTileCoord(Coordinate):
    """Two ``*_TILE`` constants stepped one grid value each, together.

    Directions from the incumbent: both up, both down, then one up and the other
    down; a direction that improves keeps going one diagonal step at a time.
    """

    a: str
    b: str
    grid_a: list[int]
    grid_b: list[int]
    name: str = ""
    exhaustive: bool = True
    continues: bool = True

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """The diagonal steps of :data:`JOINT_TILE_DIRECTIONS`."""
        return list(JOINT_TILE_DIRECTIONS)

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """Step both constants by the signs in ``d``; None when either leaves its grid."""
        va, vb = _num(cfg.get(self.a)), _num(cfg.get(self.b))
        if va not in self.grid_a or vb not in self.grid_b:
            return None
        ia, ib = self.grid_a.index(va) + d[0], self.grid_b.index(vb) + d[1]
        if not (0 <= ia < len(self.grid_a) and 0 <= ib < len(self.grid_b)):
            return None
        return {**cfg, self.a: self.grid_a[ia], self.b: self.grid_b[ib]}


def joint_tile_coords(space: dict[str, list[Any]], keys: list[str], limit: int) -> list[JointTileCoord]:
    """One :class:`JointTileCoord` per pair of searched tile constants, at most ``limit`` pairs."""
    tiles = [kn for kn in keys if len(_sorted_numeric(space[kn])) > 1]
    pairs = [(a, b) for i, a in enumerate(tiles) for b in tiles[i + 1:]][: max(0, int(limit))]
    return [
        JointTileCoord(a, b, _sorted_numeric(space[a]), _sorted_numeric(space[b]), name=f"tile pair {a}+{b}")
        for a, b in pairs
    ]


@dataclass
class VecSite:
    """One ``set_vec_tile_shapes`` call as the two-knob moves see it."""

    index: int
    knobs: dict[int, str]  # argument position -> axis knob in the space
    arity: int
    extents: list[int] = field(default_factory=list)  # per position, from the trace ([] = unknown)
    full_row: str | None = None  # vec_full_row@i knob, when the space has one
    row: int | None = None  # the row length full_row sets
    literals: dict[int, int] = field(default_factory=dict)  # position -> the call's own integer argument


# Values the two-knob move tries per axis, at most (memory-check rejects cost no NPU time).
TWO_KNOB_UP = 5


@dataclass
class TwoKnobVecCoord(Coordinate):
    """Full-row tile plus one other axis on a run of Vector setters.

    Extending the last axis can require a smaller tile on another axis
    to fit in local memory. Try a full row alone, then pair it with each grid
    value up to the other axis's traced extent (largest first), then with
    half its current value. The memory check can reject oversized tiles
    before compilation. A knob at 'impl' uses the call's own literal. If the
    next setter inherits its tile, restore the tile in force before the run.
    """

    run: list[VecSite]
    space: dict[str, list[Any]]
    restore: VecSite | None = None
    before: list[VecSite] = field(default_factory=list)  # earlier sites, nearest first
    name: str = ""
    exhaustive: bool = True
    continues: bool = False

    @staticmethod
    def _site_value(cfg: dict[str, Any], site: VecSite, pos: int) -> int | None:
        """The value in force at argument ``pos``: the knob's, or the call's literal at 'impl'."""
        raw = cfg.get(site.knobs[pos])
        if isinstance(raw, str) and raw == IMPL_VALUE:
            return site.literals.get(pos)
        return _num(raw)

    def directions(self, cfg: dict[str, Any]) -> list[Any]:
        """The full-row alternatives (with restore) for the run; empty when a full row is on already."""
        if not self.run or any(s.full_row is None or cfg.get(s.full_row) is True for s in self.run):
            return []
        restore = self._restore_changes(cfg)
        if restore is None:
            return []
        base = {s.full_row: True for s in self.run}
        base.update(restore)
        alts: list[dict[str, Any]] = [dict(base)]
        head = self.run[0]
        for pos, kn in sorted(head.knobs.items()):
            if pos == head.arity - 1:
                continue  # the full row owns the last argument
            alts.extend(self._axis_alternatives(cfg, base, pos, kn))
        return alts

    def move(self, cfg: dict[str, Any], d: Any) -> dict[str, Any] | None:
        """Apply alternative ``d``; None when it changes nothing."""
        moved = {**cfg, **d}
        return _changed(cfg, moved, d)

    def _axis_alternatives(self, cfg: dict[str, Any], base: dict[str, Any], pos: int, kn: str) -> list[dict[str, Any]]:
        """Full row plus another value of argument ``pos`` (knob ``kn``): the larger grid values, then half."""
        head = self.run[0]
        grid = _sorted_numeric(self.space.get(kn, []))
        cur = self._site_value(cfg, head, pos)
        ext = head.extents[pos] if pos < len(head.extents) else None
        lo = cur if cur is not None else 1
        alts: list[dict[str, Any]] = []
        if ext:
            ups = [v for v in grid if lo < v <= ext][::-1][:TWO_KNOB_UP]
            for v in ups:
                alts.append({**base, **{s.knobs[pos]: v for s in self.run if pos in s.knobs}})
        if cur is not None and cur // 2 in grid and cur // 2 >= 1:
            alts.append({**base, **{s.knobs[pos]: cur // 2 for s in self.run if pos in s.knobs}})
        return alts

    def _restore_changes(self, cfg: dict[str, Any]) -> dict[str, Any] | None:
        """Knob values restoring the tile in force before the run, ``{}`` when unknown, None when not applicable."""
        if self.restore is None:
            return {}
        r = self.restore
        if any(_k(cfg.get(kn)) != _k(IMPL_VALUE) for kn in r.knobs.values()):
            return {}  # the next setter is explicit already
        out: dict[str, Any] = {}
        for pos, kn in r.knobs.items():
            val = None
            for s in self.before:  # the tile in force before the run
                if s.arity != r.arity or pos not in s.knobs:
                    continue
                v = self._site_value(cfg, s, pos)
                if v is not None:
                    val = v
                    break
            if val is None or val not in (_num(x) for x in self.space.get(kn, [])):
                return {}  # unknown tile: move without a restore
            out[kn] = val
        return out


def _extends_run(site: VecSite, first: VecSite) -> bool:
    """True when ``site`` is a full-row site with the same row and arity as the run's ``first`` site."""
    if site.full_row is None:
        return False
    return site.row == first.row and site.arity == first.arity


def two_knob_runs(sites: list[VecSite]) -> list[tuple[list[VecSite], VecSite | None, list[VecSite]]]:
    """Runs of consecutive full-row sites with the same row and arity; the site after each run
    (restore target) and the sites before it (nearest first).
    """
    by_index = {s.index: s for s in sites}
    order = sorted(by_index)
    runs = []
    i = 0
    while i < len(order):
        s = by_index[order[i]]
        if s.full_row is None:
            i += 1
            continue
        run = [s]
        j = i + 1
        while j < len(order) and order[j] == run[-1].index + 1 and _extends_run(by_index[order[j]], s):
            run.append(by_index[order[j]])
            j += 1
        nxt = by_index.get(run[-1].index + 1)
        before = [by_index[x] for x in reversed(order) if x < s.index]
        runs.append((run, nxt, before))
        i = j
    return runs


# Near misses and timeouts on larger tile moves are retried during refinement.
LATE_NEAR_MISS = 0.05


def late_retry_coord(coord: Coordinate) -> bool:
    """Coordinates whose rejected near misses and timeouts are re-tried late."""
    if isinstance(coord, (TwoKnobVecCoord, CubeWholeAxisCoord, JointCubeCoord, JointTileCoord)):
        return True
    kn = getattr(coord, "knob", None)
    return isinstance(kn, str) and canonical_knob(kn) == "vec_full_row"


# --------------------------------------------------------------------------- #
# Coordinate construction
# --------------------------------------------------------------------------- #
def _sorted_numeric(vals: list[Any]) -> list[int]:
    """Sorted distinct integer values of ``vals`` (non-numeric entries dropped)."""
    return sorted({v for v in (_num(x) for x in vals) if v is not None})


def _vector_groups(
    space: dict[str, list[Any]], vec_regions: dict[int, int | None] | None
) -> list[tuple[tuple[Any, str], list[str]]]:
    """((scope region, vec_m / vec_batch / vec_n), knobs) in coordinate order."""
    by_base: dict[str, list[str]] = {}
    for key in space:
        by_base.setdefault(canonical_knob(key), []).append(key)
    groups: dict[tuple[Any, str], list[str]] = {}
    for base in ("vec_m", "vec_batch", "vec_n"):
        for kn in sorted(by_base.get(base, []), key=lambda k: (callsite_index(k) or 0)):
            site = callsite_index(kn) or 0
            region = (vec_regions or {}).get(site)
            groups.setdefault((region, base), []).append(kn)
    return sorted(groups.items(), key=lambda x: (str(x[0][0]), x[0][1]))


def group_splits(
    space: dict[str, list[Any]], baseline: dict[str, Any], vec_regions: dict[int, int | None] | None = None
) -> list[GroupSplitCoord]:
    """One :class:`GroupSplitCoord` per Vector group of two or more searched knobs."""
    out = []
    for (region, base), knobs in _vector_groups(space, vec_regions):
        grids = {kn: _sorted_numeric(space[kn]) for kn in knobs}
        if len(knobs) > 1 and any(len(g) > 1 for g in grids.values()):
            out.append(
                GroupSplitCoord(knobs=knobs, grids=grids, impl=dict(baseline), name=f"{base}[region {region}] (split)")
            )
    return out


def split_proposals(splits: list[GroupSplitCoord], cfg: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    """The first step of every split direction from ``cfg``, in coordinate order, at most ``limit``."""
    out: list[dict[str, Any]] = []
    for c in splits:
        for d in c.directions(cfg):
            moved = c.move(cfg, d)
            if moved is not None:
                out.append(moved)
    return out[: max(0, int(limit))]


class _CoordBuilder:
    """Appends coordinates to ``coords`` phase by phase, in the priority order of :func:`build_coordinates`."""

    def __init__(self, space: dict[str, list[Any]], baseline: dict[str, Any]) -> None:
        """Group the space's knobs by their base name (sorted by callsite)."""
        self.space = space
        self.baseline = baseline
        self.by_base: dict[str, list[str]] = {}
        for key in space:
            self.by_base.setdefault(canonical_knob(key), []).append(key)
        for keys in self.by_base.values():
            keys.sort(key=lambda k: (callsite_index(k) or 0))
        self.coords: list[Coordinate] = []

    def loop_and_buffer_moves(self) -> None:
        """Per-loop unroll, scope regions, and Vector buffering."""
        space, by_base, coords = self.space, self.by_base, self.coords
        self._unroll_ladders()
        for kn in by_base.get("scope_region", []):
            coords.append(ChoiceCoord(kn, [False, True]))
        # 4. nbuffer: 2 first, then neighbours.
        for kn in by_base.get("vec_nbuffer", []):
            coords.append(OrderedCoord(kn, list(space[kn]), jump=2 if 2 in space[kn] else None))

    def setting_moves(self, joint_tile_pairs: int) -> None:
        """Step 5: device schedule (unordered), stitch (128 first), tile constants, valid shape."""
        space, by_base, coords = self.space, self.by_base, self.coords
        self._choices("device_sched_mode")
        for kn in by_base.get("stitch_function_max_num", []):
            coords.append(OrderedCoord(kn, list(space[kn]), jump=128 if 128 in space[kn] else None))
        for kn in by_base.get("tile_const", []):
            coords.append(OrderedCoord(kn, _sorted_numeric(space[kn]), first_dir=-1))
        # 5'. Step pairs of tile constants together.
        coords.extend(joint_tile_coords(space, by_base.get("tile_const", []), joint_tile_pairs))
        self._choices("valid_shape_optimize")
        self._choices("combine_axis")

    def vector_tile_moves(self, vec_regions: dict[int, int | None] | None, vec_sites: list[VecSite] | None) -> None:
        """Step 6: Vector tiles per (scope region, dim), full-row tiles, and full row plus one other axis."""
        space, coords = self.space, self.coords
        # 6. one coordinate per (scope region, dim), all sites stepped together.
        for (region, base), knobs in _vector_groups(space, vec_regions):
            grids = {kn: _sorted_numeric(space[kn]) for kn in knobs}
            if not any(len(g) > 1 for g in grids.values()):
                continue
            coords.append(
                GroupStepCoord(
                    knobs=knobs, grids=grids, name=f"{base}[region {region}]", first_dir=+1 if base != "vec_m" else -1
                )
            )
        # 6a. Set the last axis of one Vector tile to the full traced row.
        self._choices("vec_full_row")
        # 6a'. full row plus one other axis, on runs of setters, with a restore.
        for run, nxt, before in two_knob_runs(vec_sites or []):
            if all(s.full_row in space for s in run):
                coords.append(
                    TwoKnobVecCoord(
                        run=run,
                        space=space,
                        restore=nxt,
                        before=before,
                        name="vec two-knob@" + ",".join(str(s.index) for s in run),
                    )
                )

    def cube_jump_moves(
        self,
        cube_whole: list[Coordinate] | None,
        joint_cube: list[tuple[CubeAxis, CubeAxis]] | None,
    ) -> None:
        """Try whole-axis and joint Cube moves before the per-axis steps."""
        coords = self.coords
        coords.extend(cube_whole or [])
        for kax, nax in joint_cube or []:
            if all(x in self.space for x in (kax[0], kax[1], nax[0], nax[1])):
                coords.append(JointCubeCoord(kax, nax, name=f"cube K+N@{callsite_index(kax[0]) or 0}"))

    def retry_after_tiles(self) -> None:
        """Retry loop unroll and Vector buffering after changing tiles."""
        coords = self.coords
        for c in [
            c
            for c in coords
            if isinstance(c, OrderedCoord) and canonical_knob(c.knob) == "unroll_list" and c.name == c.knob
        ]:
            coords.append(OrderedCoord(c.knob, list(c.values), first_dir=+1, patience=1, name=f"{c.knob} (re-try)"))
        for c in [
            c
            for c in coords
            if isinstance(c, OrderedCoord) and canonical_knob(c.knob) == "vec_nbuffer" and c.name == c.knob
        ]:
            coords.append(OrderedCoord(c.knob, list(c.values), jump=c.jump, name=f"{c.knob} (re-try)"))

    def cube_axis_moves(
        self,
        cube_axes: list[tuple[str, str, list[tuple[Any, Any]], int | None, int | None]] | None,
    ) -> None:
        """Search per-axis Cube tile pairs, then Cube pass options."""
        space, by_base, coords = self.space, self.by_base, self.coords
        for k0, k1, pairs, i0, i1 in cube_axes or []:
            coords.append(CubeCoord(k0, k1, pairs, i0, i1, name=f"{k0}/{k1}"))
        for base in ("cube_l1_reuse", "cube_nbuffer"):
            for kn in by_base.get(base, []):
                coords.append(OrderedCoord(kn, list(space[kn]), jump=8 if 8 in space[kn] else None))

    def final_flips(self) -> None:
        """Step 8: split-K and cache policy (one flip each; cheap, small gains)."""
        self._choices("enable_split_k")
        self._choices("cache_policy")

    def _choices(self, base: str) -> None:
        """One :class:`ChoiceCoord` per knob of ``base`` over all its values."""
        for kn in self.by_base.get(base, []):
            self.coords.append(ChoiceCoord(kn, list(self.space[kn])))

    def _unroll_ladders(self) -> None:
        """Unroll per loop: more aggressive first; one value per unroll factor."""
        for kn in self.by_base.get("unroll_list", []):
            vals = list(self.space[kn])
            cur = self.baseline.get(kn)
            ladder: list[Any] = []
            seen_rank: set[float] = set()
            for v in sorted(vals, key=lambda v: (unroll_rank(v), _k(v) != _k(cur))):
                r = unroll_rank(v)
                if r in seen_rank and _k(v) != _k(cur):
                    continue
                seen_rank.add(r)
                ladder.append(v)
            self.coords.append(OrderedCoord(kn, ladder, first_dir=+1, patience=1))


def build_coordinates(
    space: dict[str, list[Any]],
    baseline: dict[str, Any],
    *,
    cube_axes: list[tuple[str, str, list[tuple[Any, Any]], int | None, int | None]] | None = None,
    vec_regions: dict[int, int | None] | None = None,
    joint_cube: list[tuple[CubeAxis, CubeAxis]] | None = None,
    vec_sites: list[VecSite] | None = None,
    cube_whole: list[Coordinate] | None = None,
    joint_tile_pairs: int = 0,
) -> list[Coordinate]:
    """Coordinates over ``space`` in priority order.

    ``cube_axes``: (L0 knob, L1 knob, accepted pairs, impl L0, impl L1) per
    Cube callsite axis. ``vec_regions``: Vector callsite index -> scope
    region index (None = outside every region); sites are grouped by it.
    ``joint_cube`` = (K axis, N axis) per Cube callsite for
    :class:`JointCubeCoord`; ``vec_sites`` for :class:`TwoKnobVecCoord`;
    ``cube_whole`` = :class:`CubeWholeAxisCoord`, tried before the
    joint Cube moves. ``joint_tile_pairs`` = at most this many
    :class:`JointTileCoord` pairs of tile constants, right after the single ones.
    """
    b = _CoordBuilder(space, baseline)
    b.loop_and_buffer_moves()
    b.setting_moves(joint_tile_pairs)
    b.vector_tile_moves(vec_regions, vec_sites)
    b.cube_jump_moves(cube_whole, joint_cube)
    b.retry_after_tiles()
    b.cube_axis_moves(cube_axes)
    b.final_flips()
    return b.coords


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
@dataclass
class _Move:
    """One evaluated guided move: coordinate name, changed knobs, its span, the incumbent's and the verdict."""
    coord: str
    change: dict[str, Any]
    span: float
    ref: float
    accepted: bool


class GuidedSearch:
    """Event-driven coordinate search; the Optuna driver feeds it results.

    ``observe`` every finished search evaluation (warmup, guided or TPE) and
    ``observe_repeat`` every repeat measurement; ask ``next_request`` for the
    next request: ``("new", cfg)`` = a guided candidate (counts toward the
    budget like any candidate), ``("repeat", cfg)`` = measure an already
    measured setting once more (outside the ledger and the budget); None =
    nothing now. Call ``skip`` when a guided candidate was rejected before
    compiling. One request is in flight at a time.

    Noise: with ``noise_repeats > 0`` the search first measures the baseline
    (and the warmup's best, when different) that many more times and takes
    the coefficient of variation ``cv`` of those samples as the kernel's noise.
    A move is kept outright when it is faster than the incumbent by more than
    ``max(eps, 2 * cv)``; a smaller gain on a noisy kernel (``cv >= cv_min``)
    is confirmed by one more measurement of the candidate (and of the
    incumbent, when it has only one) and kept only when the median stays ahead.
    Settings are compared by the median of their samples.

    Late moves: a rejected move of a :func:`late_retry_coord`
    coordinate that came within :data:`LATE_NEAR_MISS` of the incumbent, or
    timed out (``observe(..., status="timeout")``), is kept in ``late``;
    :meth:`late_moves` hands them to the refinement.
    """

    def __init__(
        self,
        space: dict[str, list[Any]],
        baseline: dict[str, Any],
        coords: list[Coordinate],
        *,
        budget: int,
        share: float = 0.7,
        eps: float = 0.005,
        max_sweeps: int = 2,
        source_fn: SourceFn | None = None,
        log: Callable[[str], None] | None = None,
        probe_filter_pct: float = 2.0,
        noise_repeats: int = 0,
        cv_min: float = 0.01,
    ) -> None:
        """Set up the search over ``coords`` with ``budget`` valid measurements and the given thresholds."""
        self.keys = list(space)
        self.space = space
        self.baseline = {k: baseline.get(k) for k in self.keys}
        self.coords = coords
        self.limit = max(0, int(math.floor(float(share) * int(budget))))
        self.eps = float(eps)
        self.max_sweeps = int(max_sweeps)
        self.source_fn = source_fn
        self._log = log or (lambda _s: None)
        self.probe_filter_pct = float(probe_filter_pct)
        self.noise_repeats = max(0, int(noise_repeats))
        self.cv_min = float(cv_min)
        self.cv = 0.0
        self.best_cfg: dict[str, Any] | None = None
        self.best_span = math.inf
        self.base_span = math.inf
        self.seen: dict[str, float] = {}
        self.seen_src: dict[str, float] = {}
        self.samples: dict[str, list[float]] = {}
        self.status: dict[str, str] = {}
        self.moves: list[_Move] = []
        self.late: list[dict[str, Any]] = []
        self.proposed = 0
        self.repeats = 0
        self.confirmations = 0
        self.answered_from_cache = 0
        self.stop_reason: str | None = None
        self.sweeps_done = 0
        self._running = False
        self._co: Iterator[tuple[str, dict[str, Any]]] | None = None
        self._awaiting: tuple[str, str] | None = None
        self._reply: float | None = None

    @property
    def active(self) -> bool:
        """True until the search has stopped."""
        return self.stop_reason is None

    def value(self, cfg: dict[str, Any]) -> float:
        """Median of the setting's valid samples (inf when none)."""
        xs = self.samples.get(self._key(cfg)) or []
        return statistics.median(xs) if xs else math.inf

    def observe(
        self, cfg: dict[str, Any], span: float, *, full_cfg: dict[str, Any] | None = None, status: str | None = None
    ) -> None:
        """Record a finished search evaluation of ``cfg`` (span = inf when invalid).

        ``status`` is the ledger status (ok / timeout / oom / error) when known.
        """
        p = self._proj(cfg)
        key = _cfg_key(p, self.keys)
        s = float(span) if span is not None else math.inf
        if not math.isfinite(s):
            s = math.inf
        if status:
            self.status[key] = str(status)
        self.seen[key] = min(s, self.seen.get(key, math.inf))
        self._add_sample(key, s)
        skey = self._src_key(full_cfg or cfg)
        if skey is not None and math.isfinite(s):
            self.seen_src[skey] = min(s, self.seen_src.get(skey, math.inf))
        if key == _cfg_key(self.baseline, self.keys) and math.isfinite(s):
            self.base_span = min(self.base_span, s)
        # Before the guided search starts (warmup) and after it stops (TPE) the
        # incumbent follows the measurements; while it runs, its line search
        # decides what is kept.
        if not self._running or self.stop_reason is not None:
            if math.isfinite(s) and (self.best_cfg is None or s < self.best_span * (1.0 - self.eps)):
                self.best_cfg, self.best_span = p, s
        if self._awaiting == ("new", key):
            self._reply = s
            self._awaiting = None

    def observe_repeat(self, cfg: dict[str, Any], span: float) -> None:
        """Record a repeat measurement of an already measured setting."""
        key = self._key(cfg)
        s = float(span) if span is not None else math.inf
        self._add_sample(key, s)
        if self.best_cfg is not None and key == self._key(self.best_cfg):
            self.best_span = self.value(self.best_cfg)
        if self._awaiting == ("repeat", key):
            self._reply = s if math.isfinite(s) else math.inf
            self._awaiting = None

    def skip(self, cfg: dict[str, Any], reason: str = "") -> None:
        """A guided candidate was not compiled (pre-check reject, duplicate)."""
        key = self._key(cfg)
        self.seen.setdefault(key, math.inf)  # never propose it again
        if self._awaiting == ("new", key):
            self._reply = self.seen.get(key, math.inf)
            self._awaiting = None
            self._log(f"guided: skipped ({reason[:120]})")

    def next_request(self, valid_measurements: int) -> tuple[str, dict[str, Any]] | None:
        """``("new", cfg)``, ``("repeat", cfg)`` or None (search-space keys)."""
        if self.stop_reason is not None or self._awaiting is not None:
            return None
        if self.best_cfg is None:
            return None  # no valid measurement yet (baseline still running)
        if int(valid_measurements) >= self.limit:
            self._stop(f"share of the budget reached ({valid_measurements} valid)")
            return None
        if self._co is None:
            self._co = self._plan()
            self._running = True
            reply, first = None, True
        else:
            reply, first = self._reply, False
        self._reply = None
        try:
            req = next(self._co) if first else self._co.send(reply)
            while req[0] == "new":
                known = self._known(req[1])
                if known is None:
                    break
                self.answered_from_cache += 1
                req = self._co.send(known)
        except StopIteration:
            if self.sweeps_done >= self.max_sweeps:
                self._stop(f"{self.sweeps_done} sweep(s) done")
            else:
                self._stop("converged (a full sweep found no improvement)")
            return None
        kind, cfg = req
        if kind == "new":
            self.proposed += 1
        else:
            self.repeats += 1
        self._awaiting = (kind, self._key(cfg))
        return kind, dict(cfg)

    def next_config(self, valid_measurements: int) -> dict[str, Any] | None:
        """Next guided candidate (``noise_repeats == 0`` only: no repeats requested)."""
        req = self.next_request(valid_measurements)
        if req is None:
            return None
        kind, cfg = req
        if kind != "new":
            raise RuntimeError("next_config() cannot serve a repeat; use next_request()")
        return cfg

    def late_moves(self) -> list[dict[str, Any]]:
        """The late moves, timeouts first, then near misses closest first; one per change."""

        def rank(m: dict[str, Any]) -> tuple[bool, float]:
            """Sort key: timeouts first, then near misses by ratio to the incumbent."""
            ratio = (m["span"] / m["ref"]) if (m["span"] is not None and m["ref"]) else 1.0
            return (m["why"] != "timeout", ratio)

        out, seen = [], set()
        for m in sorted(self.late, key=rank):
            key = _k(m["change"])
            if key not in seen:
                seen.add(key)
                out.append(dict(m))
        return out

    def summary(self) -> dict[str, Any]:
        """Search statistics for the report (coordinates, counters, accepted moves, stop reason)."""
        return {
            "enabled": True,
            "share_limit_valid": self.limit,
            "coordinates": [c.name for c in self.coords],
            "proposed": self.proposed,
            "repeats": self.repeats,
            "confirmations": self.confirmations,
            "noise_cv": self.cv,
            "answered_from_cache": self.answered_from_cache,
            "accepted": [m.__dict__ for m in self.moves if m.accepted],
            "late_moves": self.late_moves(),
            "moves": len(self.moves),
            "stop_reason": self.stop_reason,
            "max_sweeps": self.max_sweeps,
            "incumbent_us": self.best_span if math.isfinite(self.best_span) else None,
        }

    # -- bookkeeping ------------------------------------------------------- #
    def _proj(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """``cfg`` over the search keys, missing ones taken from the baseline."""
        return {k: cfg.get(k, self.baseline.get(k)) for k in self.keys}

    def _key(self, cfg: dict[str, Any]) -> str:
        """Canonical key of ``cfg`` over the search keys."""
        return _cfg_key(self._proj(cfg), self.keys)

    def _src_key(self, cfg: dict[str, Any]) -> str | None:
        """Hash of the patched source for ``cfg`` (None when unknown), for dedup."""
        if self.source_fn is None:
            return None
        try:
            src = self.source_fn(cfg)
        except Exception:  # dedup is best effort
            return None
        if src is None:
            return None
        return hashlib.sha256(src.encode()).hexdigest()

    def _add_sample(self, key: str, s: float) -> None:
        """Store a finite measurement for ``key``."""
        if math.isfinite(s):
            self.samples.setdefault(key, []).append(s)

    def _known(self, cfg: dict[str, Any]) -> float | None:
        """The span a candidate would measure if already known (samples, seen, or same source), else None."""
        key = _cfg_key(cfg, self.keys)
        if self.samples.get(key):
            return self.value(cfg)  # median of every sample, not the luckiest
        if key in self.seen:
            return self.seen[key]
        skey = self._src_key(cfg)
        if skey is not None and skey in self.seen_src:
            return self.seen_src[skey]
        return None

    def _stop(self, why: str) -> None:
        """Stop the search once, logging why."""
        if self.stop_reason is None:
            self.stop_reason = why
            self._log(
                f"guided: stop -- {why}; best {self.best_span:.2f} us "
                f"after {self.proposed} proposals, {self.repeats} repeats, "
                f"{sum(m.accepted for m in self.moves)} accepted moves"
            )

    # -- the plan (a coroutine: yields a request, receives its span) ------- #
    def _probe_hurt(self, coord: Coordinate) -> bool:
        """A one-knob warmup probe of this cache-policy flip was clearly slower."""
        if not isinstance(coord, ChoiceCoord) or canonical_knob(coord.knob) != "cache_policy":
            return False
        if not math.isfinite(self.base_span):
            return False
        for v in coord.values:
            probe = {**self.baseline, coord.knob: v}
            if _k(v) == _k(self.baseline.get(coord.knob)):
                continue
            s = self.seen.get(_cfg_key(probe, self.keys))
            if s is not None and s > self.base_span * (1.0 + self.probe_filter_pct / 100.0):
                return True
        return False

    def _measure_noise(self):
        """Repeat the baseline (and the warmup's best) to estimate the noise."""
        targets = [dict(self.baseline)]
        if self.best_cfg is not None and self._key(self.best_cfg) != self._key(self.baseline):
            targets.append(dict(self.best_cfg))
        for cfg in targets:
            for _ in range(self.noise_repeats):
                yield ("repeat", cfg)
        cvs = []
        for cfg in targets:
            xs = self.samples.get(self._key(cfg)) or []
            if len(xs) >= 2:
                m = statistics.mean(xs)
                cvs.append(statistics.stdev(xs) / m if m > 0 else 0.0)
        self.cv = max(cvs) if cvs else 0.0
        # the incumbent is now judged by its median, not its first sample
        viable = [c for c in targets if math.isfinite(self.value(c))]
        if viable:
            best = min(viable, key=self.value)
            self.best_cfg, self.best_span = self._proj(best), self.value(best)
        self._log(
            f"guided: noise cv {self.cv * 100:.1f}% from "
            + "; ".join(
                f"{len(self.samples.get(self._key(c)) or [])} samples median " f"{self.value(c):.2f}" for c in targets
            )
            + f"; keep threshold {max(self.eps, 2 * self.cv) * 100:.1f}%"
        )

    def _judge(self, cfg: dict[str, Any], span: float, ref_cfg: dict[str, Any], ref: float):
        """True to keep ``cfg``; may request repeat measurements on noisy kernels."""
        if not math.isfinite(span):
            return False
        if span < ref * (1.0 - max(self.eps, 2.0 * self.cv)):
            return True
        if span >= ref * (1.0 - self.eps):
            return False
        if self.cv < self.cv_min:
            return True  # a quiet kernel: a small gain is real
        self.confirmations += 1
        yield ("repeat", cfg)
        if len(self.samples.get(self._key(ref_cfg)) or []) < 2:
            yield ("repeat", ref_cfg)
        vc, vr = self.value(cfg), self.value(ref_cfg)
        return math.isfinite(vc) and vc < vr * (1.0 - self.eps)

    def _step(self, coord: Coordinate, cur: dict[str, Any], d: Any):
        """Evaluate one move of ``coord`` from ``cur``; return ``(cfg, span, kept)``, or None when no move exists."""
        cfg = coord.move(cur, d)
        if cfg is None:
            return None
        ref_cfg, ref = self.best_cfg, self.best_span
        span = yield ("new", cfg)
        span = math.inf if span is None else float(span)
        ok = yield from self._judge(cfg, span, ref_cfg, ref)
        change = {k: cfg[k] for k in cfg if _k(cfg[k]) != _k(ref_cfg.get(k))}
        shown = self.value(cfg) if math.isfinite(self.value(cfg)) else span
        self.moves.append(_Move(coord.name, change, shown, ref, ok))
        self._log(
            f"guided: {coord.name} {json.dumps(change, default=str)[:160]} "
            f"-> {shown:.2f} us (incumbent {ref:.2f}) {'ACCEPT' if ok else 'reject'}"
        )
        if not ok and late_retry_coord(coord):
            self._note_late(coord, change, shown, ref, cfg)
        return cfg, span, ok

    def _walk(self, coord: Coordinate, d: Any):
        """Move in direction ``d`` from the incumbent while it keeps improving; return True when it improved."""
        cur = self.best_cfg
        misses = 0
        improved = False
        while True:
            res = yield from self._step(coord, cur, d)
            if res is None:
                break
            cfg, span, ok = res
            if ok:
                improved = True
                misses = 0
                self.best_cfg, self.best_span = self._proj(cfg), self.value(cfg)
                cur = self.best_cfg
                if coord.continues:
                    continue
                break
            # A valid but slower step: one more step in the same direction
            # (from that candidate) while patience lasts; a failure ends it.
            if math.isfinite(span) and coord.continues and misses < coord.patience:
                misses += 1
                cur = cfg
                continue
            break
        return improved

    def _line_search(self, coord: Coordinate):
        """Try the directions of ``coord`` from the incumbent; return True when any move was kept."""
        improved_any = False
        if self.best_cfg is None:
            return False
        for d in coord.directions(self.best_cfg):
            if (yield from self._walk(coord, d)):
                improved_any = True
            if improved_any and not coord.exhaustive:
                break
        return improved_any

    def _note_late(
        self, coord: Coordinate, change: dict[str, Any], shown: float, ref: float, cfg: dict[str, Any]
    ) -> None:
        """Remember a rejected move of a late-retry coordinate that timed out or came close to the incumbent."""
        timed_out = self.status.get(self._key(cfg)) == "timeout"
        near = math.isfinite(shown) and shown < ref * (1.0 + LATE_NEAR_MISS)
        if timed_out or near:
            self.late.append(
                {
                    "coord": coord.name,
                    "change": dict(change),
                    "span": shown if math.isfinite(shown) else None,
                    "ref": ref,
                    "why": "timeout" if timed_out else "near miss",
                }
            )

    def _plan(self):
        """The search as a coroutine: noise estimation, then sweeps of line searches over the coordinates."""
        if self.noise_repeats:
            yield from self._measure_noise()
        for sweep in range(self.max_sweeps):
            improved = False
            for coord in self.coords:
                if sweep == 0 and self._probe_hurt(coord):
                    self._log(f"guided: {coord.name} skipped (its warmup probe was slower)")
                    continue
                if (yield from self._line_search(coord)):
                    improved = True
            if not improved:
                return
            self.sweeps_done = sweep + 1
