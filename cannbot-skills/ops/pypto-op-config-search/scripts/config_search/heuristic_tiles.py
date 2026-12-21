# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Python port of PyPTO ``SetHeuristicTileShapes`` (cube score + vec fill).

The C++ pass writes only tile shapes. Cube scoring reads L1-reuse / cube
nbuffer as already-fixed options. This module does the same for the
config-search skill: Optuna samples non-tile knobs with exact heuristic
tiles. Warmup may additionally probe ``{h/2, h, 2h}`` on **one** tile
axis at a time (all other tiles stay at the heuristic).

The selected device supplies buffer sizes and Cube cores. The scoring weights
and tile defaults below follow PyPTO's SetHeuristicTileShapes.

Vector graph-walk (transpose / reduce propagation) needs IR and is not
ported. Vector tiles follow ``FillNoConsumersOperations``: pack
``default_tile_size`` from the last axis backward, using view shapes
parsed from the impl (the IR tensor shapes the C++ pass actually sees).
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any

from .hw_profile import HardwareProfile
from .onchip_memory.values import L0C_ELEMENT_BYTES
from .source_patterns import blank_inert
from .search_space import (
    KNOB_TO_PATCH_SITE,
    callsite_index,
    canonical_knob,
    site_knob,
)


# PyPTO tile-search policy
MIN_TILE = 16
FACTOR = 2
DOUBLE_BUFFER = 1
MIN_TILE_SIZE = 2048
DEFAULT_TILE_SIZE = 4096
UB_BUFFER_SLOTS = 4
BLOCK_SIZE = 32
BYTES_PER_REPEAT = 256
DEFAULT_MAX_PARALLELISM = 128
DEFAULT_LATENCY = 10
WHOLE_M_SCORE = 2
WHOLE_K_SCORE = 2
WHOLE_N_SCORE = 2
WEIGHT_L0 = 200
TASKS_CUBE_WEIGHT = 0.5
RESIDUAL_CUBE_TASKS_WEIGHT = 0.2
BALANCE_WEIGHT = 1
CYCLES_WEIGHT = 2
LATENCY = {"fp16": 200, "bf16": 200, "fp32": 200, "int32": 0, "int16": 0}
PARALLELISM = {"fp16": 64, "bf16": 64, "fp32": 32, "int32": 32, "int16": 64}
DTYPE_BYTES = {
    "fp16": 2, "float16": 2, "bf16": 2, "bfloat16": 2, "fp32": 4, "float32": 4,
    "int32": 4, "int16": 2, "int8": 1, "uint8": 1,
}

TILE_SHAPE_KNOBS: frozenset[str] = frozenset(
    {
        "cube_mL0",
        "cube_mL1",
        "cube_kL0",
        "cube_kL1",
        "cube_nL0",
        "cube_nL1",
        "vec_batch",
        "vec_m",
        "vec_n",
    }
)
NON_TILE_SITES: frozenset[str] = frozenset(
    {
        "loop_unroll",
        "stitch",
        "device_sched",
        "vec_nbuffer",
    }
)
# Cube L1 is copied from L0 (same as the C++ pass). Search L0 only.
L1_FOLLOWS_L0: dict[str, str] = {
    "cube_mL1": "cube_mL0",
    "cube_kL1": "cube_kL0",
    "cube_nL1": "cube_nL0",
}
HEURISTIC_NEIGHBORHOOD_STEPS = 1
HEURISTIC_NEIGHBORHOOD_FACTOR = 2

_CUBE_CALL_RE = re.compile(
    r"pypto\.set_cube_tile_shapes\s*\(\s*"
    r"\[(\d+|[A-Za-z_]\w*)\s*,\s*(\d+|[A-Za-z_]\w*)\]\s*,\s*"
    r"\[(\d+|[A-Za-z_]\w*)\s*,\s*(\d+|[A-Za-z_]\w*)(?:\s*,\s*(?:\d+|[A-Za-z_]\w*))?\]\s*,\s*"
    r"\[(\d+|[A-Za-z_]\w*)\s*,\s*(\d+|[A-Za-z_]\w*)\]"
)
_VEC_CALL_RE = re.compile(
    r"pypto\.set_vec_tile_shapes\s*\(\s*" r"(\d+|[A-Za-z_]\w*)" r"((?:\s*,\s*(?:\d+|[A-Za-z_]\w*))*)" r"\s*\)"
)
_VIEW_RE = re.compile(
    r"pypto\.view\s*\(\s*[^,]+,\s*\[([^\]]+)\]",
)
_MODULE_INT_RE = re.compile(r"^([A-Za-z_]\w*)\s*=\s*(\d+)\s*(?:#.*)?$", re.MULTILINE)
_DT_RE = re.compile(r"pypto\.DT_(BF16|FP16|FP32|INT8|INT16|INT32)\b")
_MATMUL_RE = re.compile(r"pypto\.(?:matmul|batch_matmul)\s*\(")


def _dtype_bytes(name: str | None) -> int:
    """Return the byte size of a dtype name (2 when unknown or empty)."""
    if not name:
        return 2
    return int(DTYPE_BYTES.get(str(name).lower(), 2))


def _pow2_floor(n: int) -> int:
    """Return the largest power of two not above ``n`` (at least 1)."""
    n = max(int(n), 1)
    return 1 << (n.bit_length() - 1)


def _pow2_ceil(n: int) -> int:
    """Return the smallest power of two not below ``n`` (at least 1)."""
    n = max(int(n), 1)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _geomean(values: list[float]) -> float:
    """Return the geometric mean of ``values`` (0.0 for an empty list)."""
    if not values:
        return 0.0
    product = 1.0
    for x in values:
        product *= float(x)
    return product ** (1.0 / len(values))


def _latency(dtype: str) -> int:
    """Return the estimated vector latency used by the scoring policy."""
    return int(LATENCY.get(dtype, DEFAULT_LATENCY))


def _parallelism(dtype: str) -> int:
    """Return the estimated vector parallelism used by the scoring policy."""
    return int(PARALLELISM.get(dtype, DEFAULT_MAX_PARALLELISM))


# --------------------------------------------------------------------------- #
# Cube: SetPossibleCubeTiles + FindScoreForCubeTiles + FindAndSetCubeTileShapes
# --------------------------------------------------------------------------- #
def _axis_values(cap: int, new: int) -> list[int]:
    """Candidate tile sizes of one Cube axis: min_tile, growing by ``factor`` up to ``new``, clipped to ``cap``."""
    vals: list[int] = []
    tile = MIN_TILE
    while tile <= new:
        vals.append(cap if tile > cap else tile)
        tile *= FACTOR
    return vals


def cube_tile_candidates(
    m: int,
    k: int,
    n: int,
    in_bytes: int,
    *,
    hw: HardwareProfile,
) -> list[tuple[int, int, int]]:
    """Power-of-two (m,k,n) that fit L0A/L0B/L0C. Same filter as C++."""
    cap_m = max(int(m), MIN_TILE)
    cap_k = max(int(k), MIN_TILE)
    cap_n = max(int(n), MIN_TILE)
    l0a = hw.l0a_max_size / DOUBLE_BUFFER
    l0b = hw.l0b_max_size / DOUBLE_BUFFER
    l0c = hw.l0c_max_size / DOUBLE_BUFFER
    out: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    axes = (
        _axis_values(cap_m, _pow2_ceil(cap_m)),
        _axis_values(cap_k, _pow2_ceil(cap_k)),
        _axis_values(cap_n, _pow2_ceil(cap_n)),
    )
    for mm, kk, nn in itertools.product(*axes):
        fits = (mm * kk * in_bytes) <= l0a and (kk * nn * in_bytes) <= l0b and (mm * nn * L0C_ELEMENT_BYTES) <= l0c
        if fits and (mm, kk, nn) not in seen:
            seen.add((mm, kk, nn))
            out.append((mm, kk, nn))
    return out


def _fit_score(
    hw: HardwareProfile, tile: tuple[int, int, int], cap: tuple[int, int, int], in_bytes: int
) -> float:
    """Whole-axis bonuses plus the L0 utilisation term of a Cube tile."""
    tm, tk, tn = tile
    score = 0.0
    if tm == cap[0]:
        score += WHOLE_M_SCORE
    if tk == cap[1]:
        score += WHOLE_K_SCORE
    if tn == cap[2]:
        score += WHOLE_N_SCORE
    util_a = (tm * tk * in_bytes) / (hw.l0a_max_size / DOUBLE_BUFFER)
    util_b = (tk * tn * in_bytes) / (hw.l0b_max_size / DOUBLE_BUFFER)
    util_c = (tm * tn * L0C_ELEMENT_BYTES) / (hw.l0c_max_size / DOUBLE_BUFFER)
    score += WEIGHT_L0 * _geomean([util_a, util_b, util_c])
    return score


def _task_score(score: float, tasks: float, cores: int) -> float:
    """Apply the core-count penalty and the residual-task bonus for ``tasks`` Cube tasks."""
    less = (cores / tasks - 1) if tasks < cores else 0.0
    more = (tasks / (2 * cores) - 1) if tasks > 2 * cores else 0.0
    score -= TASKS_CUBE_WEIGHT * (less + more)
    ceil_tasks = int(math.ceil(tasks))
    residual = cores if (ceil_tasks % cores == 0) else (ceil_tasks % cores)
    score += RESIDUAL_CUBE_TASKS_WEIGHT * residual
    return score


def _balance_score(score: float, tile: tuple[int, int, int]) -> float:
    """Subtract the penalty for unbalanced m/k/n tile ratios."""
    tm, tk, tn = tile
    ratio_mk = (tm / tk) if tm > tk else (tk / tm)
    ratio_kn = (tk / tn) if tk > tn else (tn / tk)
    ratio_mn = (tm / tn) if tm > tn else (tn / tm)
    score -= BALANCE_WEIGHT * _geomean([ratio_mk, ratio_kn, ratio_mn])
    return score


def _cycles_score(
    score: float,
    tile: tuple[int, int, int],
    cap: tuple[int, int, int],
    in_bytes: int,
    reuse_nbuf: tuple[int, int],
    dtype: str,
) -> float:
    """Subtract the log2 copy-cycle estimate of the A/B tile copies."""
    tm, tk, tn = tile
    reuse, nbuf = reuse_nbuf
    mkn = tm * tk * tn
    input_mkn = cap[0] * cap[1] * cap[2]
    copy_a = input_mkn / (mkn * reuse * nbuf) if mkn else 0
    copy_b = input_mkn / mkn if mkn else 0
    ele = BYTES_PER_REPEAT / max(in_bytes, 1)
    par = _parallelism(dtype) or 1
    cycle_per = ele / par
    lat = _latency(dtype)
    rep_a = (tm * tk * in_bytes - BYTES_PER_REPEAT) / BYTES_PER_REPEAT + 1
    rep_b = (tk * tn * in_bytes - BYTES_PER_REPEAT) / BYTES_PER_REPEAT + 1
    cycles = copy_a * (lat + cycle_per * rep_a - 1) + copy_b * (lat + cycle_per * rep_b - 1)
    cycles = max(float(cycles), 1.0)
    score -= CYCLES_WEIGHT * math.log2(cycles)
    return score


def score_cube_tile(
    tile: tuple[int, int, int],
    *,
    m: int,
    k: int,
    n: int,
    in_bytes: int,
    dtype: str = "fp16",
    l1_reuse: int = 1,
    nbuffer: int = 1,
    num_matmuls: int = 1,
    hw: HardwareProfile,
) -> float:
    """C++ ``FindScoreForCubeTiles`` for one (m,k,n) L0 tile."""
    tm, tk, tn = (int(tile[0]), int(tile[1]), int(tile[2]))
    cap = (max(int(m), MIN_TILE), max(int(k), MIN_TILE), max(int(n), MIN_TILE))
    reuse = max(int(l1_reuse), 1)
    nbuf = max(int(nbuffer), 1)
    nmm = max(int(num_matmuls), 1)
    score = _fit_score(hw, (tm, tk, tn), cap, in_bytes)
    tasks = nmm * (cap[0] / tm) * (cap[2] / tn) / (reuse * nbuf)
    score = _task_score(score, tasks, hw.cube_cores)
    score = _balance_score(score, (tm, tk, tn))
    score = _cycles_score(score, (tm, tk, tn), cap, in_bytes, (reuse, nbuf), dtype)
    return float(score)


def choose_cube_tiles(
    m: int,
    k: int,
    n: int,
    *,
    in_dtype: str = "fp16",
    l1_reuse: int = 1,
    nbuffer: int = 1,
    num_matmuls: int = 1,
    hw: HardwareProfile,
) -> tuple[int, int, int]:
    """Best L0 (m,k,n); L1 is copied from L0 by the caller (C++ does the same)."""
    in_b = _dtype_bytes(in_dtype)
    cands = cube_tile_candidates(m, k, n, in_b, hw=hw)
    if not cands:
        return (MIN_TILE, MIN_TILE, MIN_TILE)
    best: tuple[int, int, int] | None = None
    best_score = -math.inf
    for tile in sorted(cands):
        sc = score_cube_tile(
            tile,
            m=m,
            k=k,
            n=n,
            in_bytes=in_b,
            dtype=in_dtype,
            l1_reuse=l1_reuse,
            nbuffer=nbuffer,
            num_matmuls=num_matmuls,
            hw=hw,
        )
        if sc > best_score:
            best_score = sc
            best = tile
    if best is None:
        raise AssertionError("no cube tile candidate received a finite score")
    return best


# --------------------------------------------------------------------------- #
# Vector: FillNoConsumersOperations (last-axis first, then reverse)
# --------------------------------------------------------------------------- #
def choose_vec_tiles(
    shape: list[int] | tuple[int, ...],
    *,
    type_size: int = 2,
    nbuffer: int = 1,
    hw: HardwareProfile,
) -> list[int]:
    """UB-fitting vec tiles for one tensor shape. Last axis is packed first."""
    dims = [max(int(d), 1) for d in shape] or [1]
    ts = max(int(type_size), 1)
    budget = DEFAULT_TILE_SIZE
    if int(nbuffer) > 1:
        budget = max(MIN_TILE_SIZE, budget // int(nbuffer))
    max_elems = max(MIN_TILE, hw.ub_bytes // UB_BUFFER_SLOTS // ts)
    while budget > max_elems:
        budget //= 2
    while budget < MIN_TILE_SIZE and budget * 2 <= max_elems:
        budget *= 2
    tiles: list[int] = []
    remaining = budget
    last = dims[-1]
    block = max(BLOCK_SIZE // ts, 1)
    cur = min(remaining, _pow2_floor(max(last, block)))
    cur = cur if cur else 1
    tiles.append(cur)
    remaining = max(remaining // cur, 1)
    for j in range(1, len(dims)):
        dim = dims[-1 - j]
        cur = min(remaining, _pow2_floor(dim))
        cur = cur if cur else 1
        tiles.append(cur)
        remaining = max(remaining // cur, 1)
    tiles.reverse()
    prod = 1
    for t in tiles:
        prod *= t
    while prod > max_elems and len(tiles) >= 2:
        for i in range(len(tiles) - 1):
            if tiles[i] >= 2:
                tiles[i] //= 2
                prod //= 2
                break
        else:
            break
    return tiles


# --------------------------------------------------------------------------- #
# Impl source → problem shapes (views / cube L1 / dtype annotations)
# --------------------------------------------------------------------------- #
def _module_ints(src: str) -> dict[str, int]:
    """Return the module-level integer constants of ``src`` by name."""
    return {m.group(1): int(m.group(2)) for m in _MODULE_INT_RE.finditer(src)}


def _resolve_tok(tok: str, consts: dict[str, int]) -> int | None:
    """Return an integer literal or module constant named by ``tok``, else None."""
    tok = tok.strip()
    if tok.isdigit():
        return int(tok)
    return consts.get(tok)


def _infer_dtype(src: str) -> str:
    """Return the first ``pypto.DT_*`` dtype found in ``src`` as a lower-case name (fp16 when none)."""
    m = _DT_RE.search(src)
    if not m:
        return "fp16"
    tag = m.group(1)
    return {"BF16": "bf16", "FP16": "fp16", "FP32": "fp32", "INT8": "int8", "INT16": "int16", "INT32": "int32"}[tag]


def _parse_views(src: str, consts: dict[str, int]) -> list[list[int]]:
    """Return the dimension lists of every ``pypto.view`` whose sizes resolve to positive ints."""
    views: list[list[int]] = []
    for m in _VIEW_RE.finditer(src):
        parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
        dims: list[int] = []
        ok = True
        for p in parts:
            v = _resolve_tok(p, consts)
            if v is None or v <= 0:
                ok = False
                break
            dims.append(v)
        if ok and dims:
            views.append(dims)
    return views


def _largest_view(views: list[list[int]], rank: int | None = None) -> list[int] | None:
    """Return the view with the most elements (of rank ``rank`` when given), or None."""
    cand = [v for v in views if rank is None or len(v) == rank]
    if not cand:
        cand = list(views)
    if not cand:
        return None
    return max(cand, key=lambda v: math.prod(v) if v else 0)


def _nbuffer_from_cfg(cfg: dict[str, Any]) -> int:
    """Return the vec_nbuffer setting of ``cfg`` as an int of at least 1 (1 when unset)."""
    for key in ("vec_nbuffer",):
        if key in cfg and cfg[key] not in (None, "none"):
            try:
                return max(int(cfg[key]), 1)
            except (TypeError, ValueError):
                return 1
    for key, val in cfg.items():
        if canonical_knob(key) == "vec_nbuffer" and val not in (None, "none"):
            try:
                return max(int(val), 1)
            except (TypeError, ValueError):
                return 1
    return 1


def heuristic_tiles_active(tc: Any, resolved: Any | None = None) -> bool:
    """True when Cube/Vector tiles are filled from this heuristic.

    Optuna then searches non-tile knobs; warmup may probe one tile axis
    at ``{h/2, h, 2h}``. ``None`` (CLI default) means on iff the searched
    space includes a non-tile site (option-level 2/3). Direct
    ``TuneConfig`` in CPU tests keeps ``False``.
    """
    flag = getattr(tc, "heuristic_tiles", False)
    if flag is True:
        return True
    if flag is False:
        return False
    sites: dict[str, bool] = {}
    if resolved is not None:
        sites = dict((resolved.provenance or {}).get("searched_patch_sites") or {})
    if not sites and tc is not None:
        sites = dict(getattr(tc.spec, "patch_sites", None) or {})
    return any(bool(sites.get(s)) for s in NON_TILE_SITES)


def heuristic_pin_names(resolved_keys: list[str] | tuple[str, ...]) -> list[str]:
    """Search-space keys whose canonical name is a tile-shape knob."""
    return [k for k in resolved_keys if canonical_knob(k) in TILE_SHAPE_KNOBS]


def tile_neighborhood(
    center: int,
    *,
    factor: int = HEURISTIC_NEIGHBORHOOD_FACTOR,
    steps: int = HEURISTIC_NEIGHBORHOOD_STEPS,
    min_size: int = 1,
) -> list[int]:
    """``center`` and ±``steps`` power-of-``factor`` neighbors, clipped to ``min_size``."""
    fac = max(int(factor), 2)
    lo = hi = max(int(center), int(min_size))
    vals = {hi}
    for _ in range(max(int(steps), 0)):
        lo = max(int(min_size), lo // fac)
        hi = hi * fac
        vals.add(lo)
        vals.add(hi)
    return sorted(vals)


def heuristic_neighborhood_grids(centers: dict[str, Any]) -> dict[str, list[int]]:
    """Per-axis ±1 power-of-two grids around heuristic tiles.

    Cube L1 keys are omitted: they follow the matching L0 sample.
    """
    out: dict[str, list[int]] = {}
    for key, val in (centers or {}).items():
        base = canonical_knob(key)
        if base not in TILE_SHAPE_KNOBS or base in L1_FOLLOWS_L0:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        min_size = MIN_TILE if base.startswith("cube_") else 1
        out[key] = tile_neighborhood(int(val), min_size=min_size)
    return out


def collapse_neighborhood_grids(
    grids: dict[str, list[int]],
) -> dict[str, list[int]]:
    """Unsuffixed canonical grids (first callsite wins)."""
    out: dict[str, list[int]] = {}
    for key, vals in (grids or {}).items():
        out.setdefault(canonical_knob(key), list(vals))
    return out


def heuristic_tile_pins(
    *,
    dry_keys: list[str] | tuple[str, ...],
    neighborhood: dict[str, list[int]],
    counts: dict[str, int] | None = None,
) -> list[str]:
    """Pins for unused tile axes, Cube L1, and extra callsites of searched axes.

    One representative per canonical tile axis stays searchable; other
    callsites of that axis copy it at candidate-fill time.
    """
    pins: list[str] = []
    searched = set(neighborhood or {})
    seen_unused: set[str] = set()
    for key in dry_keys:
        base = canonical_knob(key)
        if base in TILE_SHAPE_KNOBS and base not in searched:
            if base not in seen_unused:
                pins.append(base)
                seen_unused.add(base)
    for l1 in L1_FOLLOWS_L0:
        if l1 not in seen_unused:
            pins.append(l1)
            seen_unused.add(l1)
    counts = dict(counts or {})
    for base in searched:
        site = KNOB_TO_PATCH_SITE.get(base)
        n = int(counts.get(site, 1) or 1) if site else 1
        if n > 1:
            pins.extend(site_knob(base, i, n) for i in range(1, n))
    return pins


def _sampled_axes(sampled: dict[str, Any] | None) -> dict[str, Any]:
    """Return the sampled tile values by canonical axis, with Cube L1 defaulting to its L0 sample."""
    chosen: dict[str, Any] = {}
    for key, val in dict(sampled or {}).items():
        base = canonical_knob(key)
        if base in TILE_SHAPE_KNOBS:
            chosen[base] = val
    for l1, l0 in L1_FOLLOWS_L0.items():
        if l0 in chosen:
            chosen.setdefault(l1, chosen[l0])
    return chosen


def _copy_l1_from_l0(out: dict[str, Any], sampled: dict[str, Any] | None) -> None:
    """Set, in place, every unsampled Cube L1 knob to the value of its L0 knob."""
    for key, val in list(out.items()):
        base = canonical_knob(key)
        for l1, l0 in L1_FOLLOWS_L0.items():
            if base != l0:
                continue
            idx = callsite_index(key)
            l1_key = l1 if idx is None else f"{l1}@{idx}"
            if l1_key not in (sampled or {}):
                out[l1_key] = val


def merge_heuristic_tiles(
    cfg: dict[str, Any],
    tiles: dict[str, Any],
    *,
    sampled: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fill tile knobs from ``tiles``, keeping explicit ``sampled`` values.

    A sampled canonical axis is copied to every callsite of that axis.
    Cube L1 is copied from the matching L0 sample.
    """
    out = dict(cfg)
    chosen = _sampled_axes(sampled)
    for key, val in (tiles or {}).items():
        base = canonical_knob(key)
        if key in (sampled or {}):
            out[key] = sampled[key]
            continue
        if base in chosen:
            out[key] = chosen[base]
        else:
            out.setdefault(key, val)
    _copy_l1_from_l0(out, sampled)
    return out


def collapsed_heuristic_centers(centers: dict[str, Any]) -> dict[str, Any]:
    """Unsuffixed tile centers; Cube L1 axes omitted (they follow L0)."""
    out: dict[str, Any] = {}
    for key, val in (centers or {}).items():
        base = canonical_knob(key)
        if base not in TILE_SHAPE_KNOBS or base in L1_FOLLOWS_L0:
            continue
        out.setdefault(base, val)
    return out


def single_axis_tile_warmups(centers: dict[str, Any]) -> list[dict[str, Any]]:
    """One-knob probes: each config changes exactly one tile axis.

    Values are ``{h/2, 2h}`` (``h`` is the exact heuristic, already the
    baseline). Every other tile stays at the heuristic center.
    """
    grids = collapse_neighborhood_grids(heuristic_neighborhood_grids(centers))
    mid = collapsed_heuristic_centers(centers)
    rows: list[dict[str, Any]] = []
    for base, vals in grids.items():
        center = mid.get(base)
        for val in vals:
            if val == center:
                continue
            rows.append({base: val})
    return rows


def attach_random_single_tile(
    cfg: dict[str, Any],
    centers: dict[str, Any],
    rng: Any,
) -> dict[str, Any]:
    """Copy ``cfg`` and set exactly one tile axis to a random ``{h/2, h, 2h}``."""
    grids = collapse_neighborhood_grids(heuristic_neighborhood_grids(centers))
    if not grids:
        return dict(cfg)
    base = rng.choice(sorted(grids))
    val = rng.choice(list(grids[base]))
    out = dict(cfg)
    out[base] = val
    return out


def _cube_knobs(
    src: str, consts: dict[str, int], views: list[list[int]], dtype: str, nmm: int, n_cube: int, hw: HardwareProfile
) -> dict[str, Any]:
    """Heuristic Cube tile knobs for each of the ``n_cube`` callsites."""
    out: dict[str, Any] = {}
    cube_ms = list(_CUBE_CALL_RE.finditer(src))
    for i in range(int(n_cube)):
        m_l1 = k_l1 = n_l1 = 128
        if i < len(cube_ms):
            g = cube_ms[i]
            m_l1 = _resolve_tok(g.group(2), consts) or 128
            k_l1 = _resolve_tok(g.group(4), consts) or 128
            n_l1 = _resolve_tok(g.group(6), consts) or 128
        view = _largest_view(views, 2)
        if view and len(view) >= 2:
            m_l1 = max(m_l1, view[0])
            n_l1 = max(n_l1, view[-1])
        tm, tk, tn = choose_cube_tiles(
            m_l1, k_l1, n_l1, in_dtype=dtype, l1_reuse=1, nbuffer=1, num_matmuls=nmm, hw=hw
        )
        mapping = {
            "cube_mL0": tm,
            "cube_mL1": tm,
            "cube_kL0": tk,
            "cube_kL1": tk,
            "cube_nL0": tn,
            "cube_nL1": tn,
        }
        for base, val in mapping.items():
            out[site_knob(base, i, int(n_cube))] = val
    return out


def _vec_arity(vec_ms: list, i: int) -> int:
    """Number of arguments of the ``i``-th ``set_vec_tile_shapes`` call (2 when it is not in the source)."""
    arity = 2
    if i < len(vec_ms):
        extra = vec_ms[i].group(2) or ""
        arity = 1 + extra.count(",")
        if extra.strip():
            arity = 1 + len(re.findall(r"\d+|[A-Za-z_]\w*", extra))
    return arity


def _vec_call_knobs(i: int, n_vec: int, arity: int, tiles: list[int]) -> dict[str, Any]:
    """Map the tiles chosen for one Vector callsite to its ``vec_*`` knobs."""
    out: dict[str, Any] = {}
    if arity <= 2:
        out[site_knob("vec_m", i, int(n_vec))] = tiles[-2] if len(tiles) >= 2 else (tiles[0] if tiles else 16)
        out[site_knob("vec_n", i, int(n_vec))] = tiles[-1] if tiles else 64
        return out
    # 3+ args: (batch, m, n, *extras). Pad/truncate to arity.
    padded = list(tiles)
    while len(padded) < arity:
        padded.insert(0, 1)
    padded = padded[-arity:]
    out[site_knob("vec_batch", i, int(n_vec))] = padded[0]
    out[site_knob("vec_m", i, int(n_vec))] = padded[1]
    out[site_knob("vec_n", i, int(n_vec))] = padded[2]
    return out


def _vec_knobs(
    src: str, consts: dict[str, int], views: list[list[int]], in_b: int, nbuf: int, n_vec: int, hw: HardwareProfile
) -> dict[str, Any]:
    """Heuristic Vector tile knobs for each of the ``n_vec`` callsites."""
    out: dict[str, Any] = {}
    vec_ms = list(_VEC_CALL_RE.finditer(src))
    for i in range(int(n_vec)):
        arity = _vec_arity(vec_ms, i)
        rank = 2 if arity <= 2 else min(max(arity, 2), 3)
        shape = _largest_view(views, rank) or _largest_view(views)
        if shape is None:
            shape = [
                consts.get("M_TILE") or consts.get("VEC_M") or 64,
                consts.get("N_TILE") or consts.get("VEC_N") or 128,
            ]
        tiles = choose_vec_tiles(shape, type_size=in_b, nbuffer=nbuf, hw=hw)
        out.update(_vec_call_knobs(i, n_vec, arity, tiles))
    return out


def heuristic_tile_config(
    src: str,
    spec: Any,
    *,
    cfg: dict[str, Any] | None = None,
    n_cube: int | None = None,
    n_vec: int | None = None,
    hw: HardwareProfile,
) -> dict[str, Any]:
    """Tile knobs for ``patch_impl_source``, keyed like the search space."""
    cfg = dict(cfg or {})
    src = blank_inert(src)  # setters are numbered as the call-site scanner numbers them
    consts = _module_ints(src)
    views = _parse_views(src, consts)
    dtype = _infer_dtype(src)
    in_b = _dtype_bytes(dtype)
    nbuf = _nbuffer_from_cfg(cfg)
    nmm = max(len(_MATMUL_RE.findall(src)), 1)
    sites = dict(getattr(spec, "patch_sites", None) or {})
    counts = dict(getattr(spec, "callsite_counts", None) or {})
    if n_cube is None:
        n_cube = int(counts.get("cube") or len(list(_CUBE_CALL_RE.finditer(src))))
    if n_vec is None:
        n_vec = int(counts.get("vec") or len(list(_VEC_CALL_RE.finditer(src))))

    out: dict[str, Any] = {}
    if sites.get("cube") and n_cube:
        out.update(_cube_knobs(src, consts, views, dtype, nmm, n_cube, hw))
    if sites.get("vec") and n_vec:
        out.update(_vec_knobs(src, consts, views, in_b, nbuf, n_vec, hw))
    return out
