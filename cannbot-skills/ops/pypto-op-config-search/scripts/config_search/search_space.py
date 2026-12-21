# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolved search-space model for the config-level search.

A :class:`ResolvedSpace` is the structured, JSON-serializable representation of
a kernel's tunable configuration grid. It is built from
:data:`DEFAULT_KNOB_GRIDS` filtered by the impl's discovered ``patch_sites``.
Callsite counts are taken from the materialized impl (implicit Cube/Vector
/ runtime options made explicit) when an impl is available.

An explicit ``space: {knob: [values]}`` mapping is still accepted for tests.

The resolved space preserves the **factorized** shape of the grid (e.g.
``[3, 2, 2, 4]``) instead of a flattened ``n=[total]``, so each knob stays
one axis of the search.

Patch-site -> knob mapping. A knob is "supported" by a task iff the task's
patch_sites enable the site the knob belongs to:

* ``cube``         -> ``cube_mL0``, ``cube_mL1``, ``cube_kL0``, ``cube_kL1``,
                      ``cube_nL0``, ``cube_nL1``, ``enable_split_k``
* ``vec``          -> ``vec_batch``, ``vec_m``, ``vec_n``
* ``loop_unroll``  -> ``unroll_list``
* ``stitch``       -> ``stitch_function_max_num``
* ``device_sched`` -> ``device_sched_mode``
* ``vec_nbuffer``  -> ``vec_nbuffer`` (the ``-1`` value of a
  ``pass_options={"vec_nbuffer_setting": {-2: 1, -1: N}}`` literal -- a
  performance-only buffering knob; safe to tune without changing semantics)

Axes are searched unless listed in ``fixed_knobs``. ``fixed_cube`` /
``fixed_vec`` supply baseline literals only; they do not pin the search.

Key invariants
--------------
* Knob ordering is deterministic (insertion order of the resolved mapping).
* Value ordering within a knob is preserved as declared.
* ``encode(config)`` / ``decode(index_tuple)`` are exact inverses.
* ``enumerate_configs()`` yields configs in stable Cartesian order matching
  ``itertools.product`` over the value lists.
* Duplicate value detection and duplicate-configuration detection are
  performed at build time and surfaced via :meth:`duplicates`.
* Multiple option-setting calls of the same API are independent Cartesian
  knobs (``cube_kL1@0`` × ``cube_kL1@1`` × ...). A single call keeps the
  unsuffixed name.
* When the impl is known, the baseline is **impl-anchored**: every callsite
  knob's baseline is the value written at that callsite in the impl, and that
  value is part of the knob's grid. Patching the baseline config therefore
  reproduces the impl (see :data:`IMPL_VALUE`).
"""

from __future__ import annotations

__all__ = [
    "ALL_PATCH_SITES",
    "KNOWN_KNOBS",
    "KNOB_TO_PATCH_SITE",
    "DEFAULT_KNOB_GRIDS",
    "IMPL_VALUE",
    "LEVEL4_SITES",
    "FULL_SEARCH_SITES",
    "OPTION_LEVEL_FULL",
    "parse_option_level",
    "option_level_label",
    "MEMORY_MINIMAL_PREFERRED",
    "NON_TILE_SEARCH_KNOBS",
    "OPTION_LEVEL_DEFAULT",
    "OPTION_LEVEL_EXTENDED",
    "OPTION_LEVEL_FAILURE_HANDLING",
    "OPTION_LEVEL_ROBUST",
    "OPTION_LEVEL_SITES",
    "PROBE_VALUES",
    "ResolvedSpace",
    "SpaceValidationReport",
    "apply_option_level",
    "apply_heuristic_centers",
    "axis_defaults_from_fixed",
    "build_search_seeds",
    "load_seed_config",
    "seed_config_on_grid",
    "canonical_knob",
    "callsite_index",
    "complete_baseline",
    "configs_equivalent",
    "conservative_extras_config",
    "covering_configs",
    "ensure_enabled_site_knobs",
    "expand_knobs_for_callsites",
    "extended_knob_grids",
    "grid_with_value",
    "higher_level_keys",
    "knob_is_pinned",
    "level1_default_config",
    "memory_minimal_config",
    "one_factor_configs",
    "non_tile_keys",
    "one_factor_configs",
    "optuna_startup_warning",
    "patch_site_for_knob",
    "probe_configs",
    "random_warmup_configs",
    "resolve_space",
    "seed_kind_for",
    "site_knob",
    "snap_to_smaller",
    "tile_const_grid",
    "validate_space",
]

import itertools
import json
import random as _random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .kernel import FULL_SITE_NAMES, LEVEL4_SITE_NAMES, PATCH_SITES

KNOB_TO_PATCH_SITE: dict[str, str] = {
    "cube_mL0": "cube",
    "cube_mL1": "cube",
    "cube_kL0": "cube",
    "cube_kL1": "cube",
    "cube_nL0": "cube",
    "cube_nL1": "cube",
    "enable_split_k": "cube",
    "vec_batch": "vec",
    "vec_m": "vec",
    "vec_n": "vec",
    "unroll_list": "loop_unroll",
    "stitch_function_max_num": "stitch",
    "device_sched_mode": "device_sched",
    "vec_nbuffer": "vec_nbuffer",
    # Option level 4 (see LEVEL4_SITES).
    "scope_region": "scope",
    "cache_policy": "cache_policy",
    "valid_shape_optimize": "valid_shape",
    "tile_const": "tile_const",
    # ``pypto.experimental.set_operation_options(combine_axis=True)`` in the jit body.
    "combine_axis": "combine_axis",
    # Written as ``pass_options`` entries ``cube_l1_reuse_setting`` and ``cube_nbuffer_setting``, keyed by -1.
    "cube_l1_reuse": "cube_options",
    "cube_nbuffer": "cube_options",
    # One Vector setter's last argument = the row it covers (config_search.full_row).
    "vec_full_row": "vec_full_row",
}

KNOWN_KNOBS: frozenset[str] = frozenset(KNOB_TO_PATCH_SITE.keys())

# Knob value meaning "leave this callsite argument exactly as the impl wrote
# it". Used where the impl value is not a literal the grid can hold (a
# function-local name or expression such as ``seq_len_k``), and for option
# calls that materialization inserted where the impl had none: there it means
# "no explicit call" (the compiler keeps choosing), and the patcher emits
# ``pass`` instead of the setter.
IMPL_VALUE = "impl"

# Default discrete grids. Omission is not a pin: every enabled patch-site
# axis is searched unless ``fixed_knobs``.
_CUBE_TILE_GRID = [128, 256, 512]
_VEC_TILE_GRID = [1, 8, 16, 64, 128]
DEFAULT_KNOB_GRIDS: dict[str, list[Any]] = {
    "cube_mL0": list(_CUBE_TILE_GRID),
    "cube_mL1": list(_CUBE_TILE_GRID),
    "cube_kL0": list(_CUBE_TILE_GRID),
    "cube_kL1": list(_CUBE_TILE_GRID),
    "cube_nL0": list(_CUBE_TILE_GRID),
    "cube_nL1": list(_CUBE_TILE_GRID),
    "enable_split_k": [False, True],
    "vec_batch": list(_VEC_TILE_GRID),
    "vec_m": list(_VEC_TILE_GRID),
    "vec_n": [64, 128],
    "unroll_list": [None, [64, 16, 4, 1], [32, 8, 2, 1], [16, 4, 1]],
    "stitch_function_max_num": [None, 128],
    "device_sched_mode": [None, 0, 1, 2, 3],
    "vec_nbuffer": [None, 1, 2, 4],
    # Option level 4. True keeps an ``sg_set_scope`` region, False removes it.
    "scope_region": [True, False],
    # ``<tensor>.set_cache_policy(pypto.CachePolicy.NONE_CACHEABLE, True)``.
    "cache_policy": [None, "NONE_CACHEABLE"],
    "valid_shape_optimize": [None, 1],
    # Per-constant grids come from :func:`tile_const_grid`.
    "tile_const": [],
    # Additional pass options and full-row Vector tiles for the full search.
    "combine_axis": [None, True],
    "cube_l1_reuse": [None, 2, 4, 8, 16],
    "cube_nbuffer": [None, 2, 4, 8],
    "vec_full_row": [None, True],
}

_UNROLL_EXTENDED: list[Any] = [
    None,
    [2],
    [2, 1],
    [4, 2, 1],
    [8, 4, 2, 1],
    [16, 4, 1],
    [32, 8, 2, 1],
    [64, 16, 4, 1],
]
_CUBE_AXES = ("cube_mL0", "cube_mL1", "cube_kL0", "cube_kL1", "cube_nL0", "cube_nL1")


def extended_knob_grids(dims: list[int] | tuple[int, ...] = ()) -> dict[str, list[Any]]:
    """Option-level-4 value grids: :data:`DEFAULT_KNOB_GRIDS`, widened.

    Include smaller tiles, short unroll lists and additional stitch and
    buffering choices. For each aligned dimension in ``dims``, consider
    the full extent and its half when aligned to 16. Cube and Vector
    batch/row grids cap these values at 1024. The Vector column grid
    also accepts longer rows.
    """
    dim_vals = sorted({int(d) for d in dims if 16 <= int(d) <= 8192 and int(d) % 16 == 0})
    half_vals = sorted({d // 2 for d in dim_vals if (d // 2) % 16 == 0 and d // 2 >= 16})
    cube = sorted({16, 32, 64, 128, 256, 512} | {d for d in dim_vals + half_vals if d <= 1024})
    vec_mb = sorted({1, 4, 8, 16, 32, 64, 128} | {d for d in dim_vals + half_vals if d <= 1024})
    grids = {k: list(v) for k, v in DEFAULT_KNOB_GRIDS.items()}
    for axis in _CUBE_AXES:
        grids[axis] = list(cube)
    grids.update(
        {
            "vec_batch": list(vec_mb),
            "vec_m": list(vec_mb),
            "vec_n": sorted({32, 64, 128, 256, 512, 1024} | set(dim_vals) | set(half_vals)),
            "unroll_list": [list(u) if u else u for u in _UNROLL_EXTENDED],
            "stitch_function_max_num": [None, 128, 256, 512],
            "vec_nbuffer": [None, 1, 2, 3, 4, 8],
        }
    )
    return grids


def tile_const_grid(value: int) -> list[int]:
    """Grid of one ``*_TILE`` module constant: the impl value first, then /2, x2, /4, x4."""
    v = int(value)
    out = [v]
    for cand in (v // 2 if v % 2 == 0 else 0, v * 2, v // 4 if v % 4 == 0 else 0, v * 4):
        if cand >= 1 and cand not in out:
            out.append(cand)
    return out


_CUBE_FIXED_TO_KNOB = {
    "mL0": "cube_mL0",
    "mL1": "cube_mL1",
    "kL0": "cube_kL0",
    "kL1": "cube_kL1",
    "nL0": "cube_nL0",
    "nL1": "cube_nL1",
}
_VEC_FIXED_TO_KNOB = {
    "batch": "vec_batch",
    "m": "vec_m",
    "n": "vec_n",
}

# Independent lever per option-setting call: ``cube_kL1@0``, ``cube_kL1@1``, ...
# A single callsite keeps the unsuffixed name for backward compatibility.
_SITE_KNOB_RE = re.compile(r"^(.+)@(\d+)$")


def canonical_knob(name: str) -> str:
    """Strip a ``@<index>`` callsite suffix; unsuffixed names are unchanged."""
    m = _SITE_KNOB_RE.match(str(name))
    return m.group(1) if m else str(name)


def callsite_index(name: str) -> int | None:
    """Return the callsite index, or None when the knob is unsuffixed."""
    m = _SITE_KNOB_RE.match(str(name))
    return int(m.group(2)) if m else None


def site_knob(base: str, index: int, n_sites: int) -> str:
    """Knob name for callsite ``index``. Unsuffixed when ``n_sites <= 1``."""
    if n_sites <= 1:
        return base
    return f"{base}@{int(index)}"


def patch_site_for_knob(name: str) -> str | None:
    """Patch-site class for a (possibly suffixed) knob name."""
    return KNOB_TO_PATCH_SITE.get(canonical_knob(name))


# Nested importance groups. Each level contains the previous.
# Level 1 holds tiles and split-K; level 2 adds unroll/stitch; level 3 holds every discovered site;
# 4 = extended search space: the level-3 sites with wider value grids
# (:func:`extended_knob_grids`) plus the option knobs pypto-op-perf-tune
# gained most from -- removing ``sg_set_scope`` regions, cache policy,
# ``valid_shape_optimize``, ``*_TILE`` constants, an inserted
# ``vec_nbuffer_setting``, and Vector tiles around ``pypto.transpose``.
LEVEL4_SITES: frozenset[str] = frozenset(LEVEL4_SITE_NAMES)
# Additional compiler-option and tile sites in the full profile.
FULL_SEARCH_SITES: frozenset[str] = frozenset(FULL_SITE_NAMES)
OPTION_LEVEL_SITES: dict[int, frozenset[str]] = {
    1: frozenset({"cube", "vec"}),
    2: frozenset({"cube", "vec", "loop_unroll", "stitch"}),
    3: frozenset(
        {
            "cube",
            "vec",
            "loop_unroll",
            "stitch",
            "device_sched",
            "vec_nbuffer",
        }
    ),
}
OPTION_LEVEL_SITES[4] = OPTION_LEVEL_SITES[3] | LEVEL4_SITES
# Level 5 searches the level-4 space and turns on the failure handling
# (TuneConfig.from_env): static on-chip memory pre-check,
# late metrics, early worker kill, joint Cube (L0, L1) sampling.
OPTION_LEVEL_SITES[5] = OPTION_LEVEL_SITES[4]
# Level 6 also remeasures the top finalists before delivery.
OPTION_LEVEL_SITES[6] = OPTION_LEVEL_SITES[4]
OPTION_LEVEL_DEFAULT = 1
OPTION_LEVEL_EXTENDED = 4
OPTION_LEVEL_FAILURE_HANDLING = 5
OPTION_LEVEL_ROBUST = 6
# The default CLI profile adds compiler options and full-row Vector tiles
# to level 4, with guided search, failure handling and finalist checks.
OPTION_LEVEL_FULL = 55
OPTION_LEVEL_SITES[OPTION_LEVEL_FULL] = OPTION_LEVEL_SITES[4] | FULL_SEARCH_SITES
# Accept prior checkpoint callers without exposing selectors in normal CLI help.
OPTION_LEVEL_NAMES: dict[str, int] = {"full": OPTION_LEVEL_FULL, "5new": OPTION_LEVEL_FULL, "5_new": OPTION_LEVEL_FULL}


def parse_option_level(value: Any) -> int:
    """``full`` (also ``55``) or compatibility selectors ``1``..``6`` -> the internal int."""
    if isinstance(value, bool):
        raise ValueError(f"option level must be full or 1-6 (got {value!r})")
    if isinstance(value, int):
        level = value
    else:
        text = str(value).strip().lower()
        level = OPTION_LEVEL_NAMES.get(text)
        if level is None:
            try:
                level = int(text)
            except ValueError:
                raise ValueError(f"option level must be full or 1-6 (got {value!r})") from None
    if level not in OPTION_LEVEL_SITES:
        raise ValueError(f"option level must be full or 1-6 (got {value!r})")
    return level


def option_level_label(level: Any) -> str:
    """Display name of an option level (``55`` -> ``full``)."""
    return "full" if level == OPTION_LEVEL_FULL else str(level)


ALL_PATCH_SITES: tuple[str, ...] = PATCH_SITES

# Smallest searched value per canonical knob (memory-minimal seed).
MEMORY_MINIMAL_PREFERRED: dict[str, Any] = {
    "cube_mL0": 128,
    "cube_mL1": 128,
    "cube_kL0": 128,
    "cube_kL1": 128,
    "cube_nL0": 128,
    "cube_nL1": 128,
    "enable_split_k": False,
    "vec_batch": 1,
    "vec_m": 1,
    "vec_n": 64,
    "unroll_list": None,
    "stitch_function_max_num": None,
    "device_sched_mode": None,
    "vec_nbuffer": None,
    "combine_axis": None,
    "cube_l1_reuse": None,
    "cube_nbuffer": None,
    "vec_full_row": None,
}
_CONSERVATIVE_EXTRA_KNOBS: frozenset[str] = frozenset(
    {
        "unroll_list",
        "stitch_function_max_num",
        "device_sched_mode",
        "vec_nbuffer",
    }
)
# Axes that are not Cube/Vector tile shapes (still searched with heuristic tiles).
NON_TILE_SEARCH_KNOBS: frozenset[str] = _CONSERVATIVE_EXTRA_KNOBS | frozenset(
    {
        "enable_split_k",
    }
)


def apply_option_level(
    discovered: dict[str, bool],
    level: int | None,
    *,
    enable: tuple[str, ...] | list[str] = (),
    disable: tuple[str, ...] | list[str] = (),
) -> dict[str, bool]:
    """Intersect discovered sites with a nested option level, then overrides.

    ``level is None`` keeps every discovered site except the level-4-only
    ones (tests that construct a TuneConfig with an explicit ``patch_sites``
    map); level 4 must be asked for. Overrides never enable a site the impl
    lacks.
    """
    found = {s: bool(discovered.get(s)) for s in ALL_PATCH_SITES}
    if level is None:
        out = {s: found[s] and s not in LEVEL4_SITES and s not in FULL_SEARCH_SITES for s in ALL_PATCH_SITES}
    else:
        if level not in OPTION_LEVEL_SITES:
            raise ValueError(f"option_level must be full, 1, 2, 3, 4, 5 or 6 (got {level!r})")
        allowed = OPTION_LEVEL_SITES[level]
        out = {s: found[s] and s in allowed for s in ALL_PATCH_SITES}
        # Level 4 inserts a vec_nbuffer_setting literal into a @jit that has
        # none; levels 1-3 tune it only where the impl already wrote one.
        if level >= OPTION_LEVEL_EXTENDED and discovered.get("nbuffer_insert"):
            out["vec_nbuffer"] = True
    for site in enable:
        if found.get(site):
            out[site] = True
    for site in disable:
        if site in found:
            out[site] = False
    return out


def knob_is_pinned(name: str, pins: list[str] | tuple[str, ...] | None) -> bool:
    """True when ``name`` is pinned.

    An unsuffixed pin (``vec_m``) matches every callsite of that axis.
    A suffixed pin (``vec_m@0``) matches only that exact knob.
    """
    if not pins:
        return False
    name = str(name)
    for pin in pins:
        pin = str(pin)
        if pin == name:
            return True
        if callsite_index(pin) is None and canonical_knob(name) == pin:
            return True
    return False


def expand_knobs_for_callsites(
    knobs: dict[str, list[Any]],
    *,
    callsite_counts: dict[str, int] | None = None,
    baseline_config: dict[str, Any] | None = None,
    patch_sites: dict[str, bool] | None = None,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Replicate template knobs into one independent axis per callsite.

    Template knobs are unsuffixed (``cube_kL1: [128, 256]``).
    When ``callsite_counts['cube'] == 3`` that list becomes three Cartesian
    dimensions ``cube_kL1@0``, ``cube_kL1@1``, ``cube_kL1@2``. Single-site
    counts leave names unsuffixed.

    Returns ``(expanded_knobs, expanded_baseline)``.
    """
    counts = {str(k): int(v) for k, v in (callsite_counts or {}).items()}
    sites = dict(patch_sites or {})
    baseline = dict(baseline_config or {})
    expanded: dict[str, list[Any]] = {}

    for knob, vals in knobs.items():
        base = canonical_knob(knob)
        explicit_idx = callsite_index(knob)
        site = patch_site_for_knob(base)
        n = 1
        if site is not None and (not sites or sites.get(site, False)):
            n = max(1, counts.get(site, 1))
        if explicit_idx is not None:
            expanded[knob] = list(vals)
            continue
        if n <= 1:
            expanded[knob] = list(vals)
            continue
        for i in range(n):
            expanded[site_knob(base, i, n)] = list(vals)

    new_baseline = dict(baseline)
    for key in expanded:
        if key in new_baseline:
            continue
        base = canonical_knob(key)
        if base in baseline:
            new_baseline[key] = baseline[base]
    return expanded, new_baseline


def axis_defaults_from_fixed(
    fixed_cube: dict[str, Any] | None = None,
    fixed_vec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map optional ``fixed_cube`` / ``fixed_vec`` literals to knob names.

    These are baseline values, not search pins.
    """
    out: dict[str, Any] = {}
    for short, knob in _CUBE_FIXED_TO_KNOB.items():
        if fixed_cube and short in fixed_cube:
            out[knob] = fixed_cube[short]
    for short, knob in _VEC_FIXED_TO_KNOB.items():
        if fixed_vec and short in fixed_vec:
            out[knob] = fixed_vec[short]
    return out


def ensure_enabled_site_knobs(
    knobs: dict[str, list[Any]],
    *,
    patch_sites: dict[str, bool] | None = None,
    fixed_knobs: list[str] | tuple[str, ...] | None = None,
    grids: dict[str, list[Any]] | None = None,
) -> dict[str, list[Any]]:
    """Search every enabled patch-site axis unless it is in ``fixed_knobs``.

    Explicit value lists win. Missing axes get :data:`DEFAULT_KNOB_GRIDS`.
    A canonical axis already listed under a callsite suffix (``cube_mL0@0``)
    is treated as present: do **not** also inject an unsuffixed default grid
    (that Cartesian-products a dead broadcast knob onto the per-site space
    and can explode a few-hundred-point grid into billions of configs).
    """
    sites = dict(patch_sites or {})
    pins = list(fixed_knobs or [])
    grid_src = DEFAULT_KNOB_GRIDS if grids is None else grids
    pinned_canonical = {canonical_knob(k) for k in pins if callsite_index(str(k)) is None}
    present_canonical = {canonical_knob(k) for k in knobs}
    out: dict[str, list[Any]] = {}
    for knob, site in KNOB_TO_PATCH_SITE.items():
        if not sites.get(site, False):
            continue
        if knob in pinned_canonical:
            continue
        if knob in knobs:
            out[knob] = list(knobs[knob])
        elif knob in present_canonical:
            continue
        elif knob in grid_src:
            out[knob] = list(grid_src[knob])
    for knob, vals in knobs.items():
        if knob not in out:
            out[knob] = list(vals)
    return out


def complete_baseline(
    baseline: dict[str, Any],
    knobs: dict[str, list[Any]],
    axis_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ensure every search knob has a baseline value (needed for encode)."""
    out = dict(baseline)
    defaults = dict(axis_defaults or {})
    for key, vals in knobs.items():
        if key in out:
            continue
        base = canonical_knob(key)
        if base in out:
            out[key] = out[base]
            continue
        if base in defaults:
            out[key] = defaults[base]
            continue
        if vals:
            out[key] = vals[0]
    return out


def _value_key(v: Any) -> str:
    """Return a string key under which equal grid values (lists included) collide."""
    if v is None:
        return "__none__"
    if isinstance(v, (list, tuple)):
        return "list:" + ",".join(str(x) for x in v)
    return str(v)


def _repeated_values(vals: list[Any]) -> list[Any]:
    """Values whose key already occurred earlier in ``vals``, each listed once."""
    seen: set[str] = set()
    repeated: list[Any] = []
    for v in vals:
        key = _value_key(v)
        if key in seen:
            if v not in repeated:
                repeated.append(v)
        else:
            seen.add(key)
    return repeated


def _values_equivalent(a: Any, b: Any) -> bool:
    """Return True when two knob values have the same key."""
    return _value_key(a) == _value_key(b)


def configs_equivalent(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when two configs agree on the union of their keys."""
    keys = set(a) | set(b)
    return all(_values_equivalent(a.get(k), b.get(k)) for k in keys)


def _snap_int(preferred: int, values: list[Any]) -> Any:
    """Largest int on the grid not above ``preferred``, else the smallest int, else the first entry."""
    ints = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    le = [v for v in ints if v <= preferred]
    if le:
        return max(le)
    if ints:
        return min(ints)
    return values[0]


def snap_to_smaller(preferred: Any, values: list[Any]) -> Any:
    """Nearest grid value that is not larger than ``preferred``.

    Exact matches win. Integers snap to ``max(v for v in values if v <= preferred)``
    when any such v exists, else the smallest int on the grid. ``None`` / ``False``
    stay themselves when present, otherwise the first grid entry.
    """
    if not values:
        return preferred
    for v in values:
        if _values_equivalent(v, preferred):
            return v
    if preferred is None or preferred is False:
        for v in values:
            if v is None or v is False:
                return v
        return values[0]
    if isinstance(preferred, int) and not isinstance(preferred, bool):
        return _snap_int(preferred, values)
    return values[0]


def grid_with_value(values: list[Any], value: Any) -> list[Any]:
    """``values`` plus ``value`` when it is not already a grid point.

    :data:`IMPL_VALUE` goes first (it is the "leave as written" choice). An
    int joins an all-int grid in sorted position; anything else is appended.
    """
    vals = list(values)
    if any(_values_equivalent(value, v) for v in vals):
        return vals
    if isinstance(value, str) and value == IMPL_VALUE:
        return [value] + vals
    is_int = isinstance(value, int) and not isinstance(value, bool)
    if is_int and vals and all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        return sorted(vals + [value])
    return vals + [value]


def _preferred_for_knob(name: str, values: list[Any]) -> Any:
    """Return the memory-minimal preferred value of a knob (None when it has no preference)."""
    base = canonical_knob(name)
    if base == "vec_nbuffer":
        if any(v is None for v in values):
            return None
        return 1
    return MEMORY_MINIMAL_PREFERRED.get(base)


def memory_minimal_config(resolved: "ResolvedSpace") -> dict[str, Any]:
    """Smallest legal value on every searched axis; extras off."""
    cfg = {k: resolved.baseline_config[k] for k in resolved.keys if k in resolved.baseline_config}
    for k, vals in resolved.knobs.items():
        pref = _preferred_for_knob(k, vals)
        if pref is None and canonical_knob(k) not in MEMORY_MINIMAL_PREFERRED:
            if canonical_knob(k) != "vec_nbuffer":
                continue
        cfg[k] = snap_to_smaller(pref, vals)
    return cfg


def conservative_extras_config(resolved: "ResolvedSpace") -> dict[str, Any]:
    """Baseline tiles; L2/L3 knobs at their off / ``None`` values."""
    cfg = {k: resolved.baseline_config[k] for k in resolved.keys if k in resolved.baseline_config}
    for k, vals in resolved.knobs.items():
        if canonical_knob(k) not in _CONSERVATIVE_EXTRA_KNOBS:
            continue
        pref = _preferred_for_knob(k, vals)
        cfg[k] = snap_to_smaller(pref, vals)
    return cfg


def non_tile_keys(resolved: "ResolvedSpace") -> list[str]:
    """Searched knobs that are not Cube/Vector tile shapes."""
    keys = [k for k in resolved.keys if canonical_knob(k) in NON_TILE_SEARCH_KNOBS]
    return keys or list(resolved.keys)


def higher_level_keys(resolved: "ResolvedSpace") -> list[str]:
    """Option-level 2/3 knobs (unroll, stitch, sched, nbuffer)."""
    return [k for k in resolved.keys if canonical_knob(k) in _CONSERVATIVE_EXTRA_KNOBS]


def apply_heuristic_centers(
    cfg: dict[str, Any],
    centers: dict[str, Any] | None,
) -> dict[str, Any]:
    """Overlay heuristic tile shapes onto ``cfg`` (extras kept if unpinned)."""
    out = dict(cfg)
    mid = dict(centers or {})
    if not mid:
        return out
    for key in list(out):
        ck = canonical_knob(key)
        if ck in mid:
            out[key] = mid[ck]
    for ck, val in mid.items():
        if ck not in out:
            out[ck] = val
    return out


def level1_default_config(resolved: "ResolvedSpace") -> dict[str, Any]:
    """Compiler / option-level-1 defaults: first grid value of every searched knob.

    ``DEFAULT_KNOB_GRIDS`` lists the off/default first (``None`` / ``False``).
    Impl literals such as ``unroll_list=[1]`` are not this origin.
    """
    return {k: list(vals)[0] for k, vals in resolved.knobs.items() if vals}


def one_factor_configs(
    resolved: "ResolvedSpace",
    keys: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Configs that differ from L1/compiler defaults in exactly one knob.

    Each higher-level value other than the default is tried once; other
    knobs stay at :func:`level1_default_config`. Minimal level-2/3 warmup.
    """
    factor_keys = list(keys) if keys is not None else higher_level_keys(resolved)
    factor_keys = [k for k in factor_keys if k in resolved.knobs and resolved.knobs[k]]
    all_keys = list(resolved.keys)
    baseline = level1_default_config(resolved)
    rows: list[dict[str, Any]] = []
    for key in factor_keys:
        base_val = baseline.get(key)
        for val in resolved.knobs[key]:
            if _values_equivalent(val, base_val):
                continue
            cfg = dict(baseline)
            cfg[key] = val
            rows.append({k: cfg[k] for k in all_keys if k in cfg})
    return rows


def covering_configs(
    resolved: "ResolvedSpace",
    keys: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Strength-1 covering of ``keys``: every value of every knob appears.

    Size is ``max(len(values))``, not the Cartesian product. Shorter knobs
    round-robin. Each config still has every searched key (including tiles
    if they remain in the space).
    """
    cover_keys = list(keys) if keys is not None else non_tile_keys(resolved)
    cover_keys = [k for k in cover_keys if k in resolved.knobs and resolved.knobs[k]]
    if not cover_keys:
        return []
    n = max(len(resolved.knobs[k]) for k in cover_keys)
    rows: list[dict[str, Any]] = []
    all_keys = list(resolved.keys)
    baseline = {k: resolved.baseline_config[k] for k in all_keys if k in resolved.baseline_config}
    for i in range(n):
        cfg = dict(baseline)
        for k in all_keys:
            vals = resolved.knobs.get(k) or []
            if not vals:
                continue
            if k in cover_keys:
                cfg[k] = vals[i % len(vals)]
            elif k not in cfg:
                cfg[k] = vals[0]
        rows.append({k: cfg[k] for k in all_keys})
    return rows


def _random_config(resolved: "ResolvedSpace", all_keys: list[str], cover_keys: list[str], rng: Any) -> dict[str, Any]:
    """One config: level-1 defaults, with a random value on every ``cover_keys`` axis."""
    cfg = dict(level1_default_config(resolved))
    for k in all_keys:
        vals = resolved.knobs.get(k) or []
        if not vals:
            continue
        if k in cover_keys:
            cfg[k] = rng.choice(vals)
        elif k not in cfg:
            cfg[k] = vals[0]
    return {k: cfg[k] for k in all_keys}


def random_warmup_configs(
    resolved: "ResolvedSpace",
    n: int,
    rng: Any,
    *,
    keys: list[str] | tuple[str, ...] | None = None,
    exclude: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """``n`` unique random configs on ``keys`` (or the whole space)."""
    cover_keys = list(keys) if keys is not None else non_tile_keys(resolved)
    cover_keys = [k for k in cover_keys if k in resolved.knobs and resolved.knobs[k]]
    all_keys = list(resolved.keys)
    if not cover_keys or int(n) <= 0 or not all_keys:
        return []
    rng = rng if rng is not None else _random.Random(42)
    seen = list(exclude or [])
    out: list[dict[str, Any]] = []
    attempts = max(int(n) * 20, 16)
    for _ in range(attempts):
        if len(out) >= int(n):
            break
        trimmed = _random_config(resolved, all_keys, cover_keys, rng)
        if any(configs_equivalent(trimmed, s) for s in seen + out):
            continue
        out.append(trimmed)
    return out


# Warmup probes change one setting or group at a time. This isolates
# effects that can be hidden when the sampler varies several knobs.
PROBE_VALUES: dict[str, Any] = {
    "scope_region": False,
    "cache_policy": "NONE_CACHEABLE",
    "valid_shape_optimize": 1,
    "vec_nbuffer": 2,
    "combine_axis": True,
}


def probe_configs(resolved: "ResolvedSpace") -> list[dict[str, Any]]:
    """Impl baseline with one level-4 knob changed (groups first, then singles).

    ``tile_const`` knobs are probed at /2 and x2 of the impl value.
    """
    base = {k: resolved.baseline_config[k] for k in resolved.keys if k in resolved.baseline_config}
    groups: dict[str, list[str]] = {}
    singles: list[dict[str, Any]] = []
    for k in resolved.keys:
        ck = canonical_knob(k)
        vals = resolved.knobs.get(k) or []
        if ck == "tile_const":
            for v in vals[1:3]:
                singles.append({**base, k: v})
            continue
        if ck not in PROBE_VALUES:
            continue
        want = PROBE_VALUES[ck]
        if not any(_values_equivalent(want, v) for v in vals):
            continue
        if _values_equivalent(base.get(k), want):
            continue
        groups.setdefault(ck, []).append(k)
        singles.append({**base, k: want})
    together = [{**base, **{k: PROBE_VALUES[ck] for k in keys}} for ck, keys in groups.items() if len(keys) > 1]
    return together + singles


def _option_level_of(resolved: "ResolvedSpace") -> int:
    """Return the option level recorded in the space's provenance (0 when absent)."""
    level = (resolved.provenance or {}).get("option_level")
    try:
        return int(level)
    except (TypeError, ValueError):
        return 0


class _SeedBook:
    """Collects search seeds in order and drops a config equivalent to an earlier one."""

    def __init__(self, resolved: "ResolvedSpace", origin: dict[str, Any]) -> None:
        """Start an empty book for ``resolved``; ``origin`` fills axes a seed leaves out."""
        self.resolved = resolved
        self.origin = origin
        self.seeds: list[dict[str, Any]] = []

    def add(self, kind: str, cfg: dict[str, Any]) -> None:
        """Append ``cfg`` as a seed of ``kind`` unless an equivalent seed exists."""
        resolved = self.resolved
        space_part = {k: cfg[k] for k in resolved.keys if k in cfg}
        for k in resolved.keys:
            if k not in space_part:
                if k in self.origin:
                    space_part[k] = self.origin[k]
                elif k in resolved.baseline_config:
                    space_part[k] = resolved.baseline_config[k]
        extras = {k: v for k, v in cfg.items() if k not in resolved.knobs}
        full = {**space_part, **extras}
        if any(configs_equivalent(full, s["config"]) for s in self.seeds):
            return
        self.seeds.append({"kind": kind, "config": full})


def _add_heuristic_seeds(
    book: _SeedBook, centers: dict[str, Any], rng_seed: int, n_random: int | None
) -> None:
    """Add the one-parameter, tile-step and random seeds around the heuristic tile centers."""
    from .heuristic_tiles import (
        attach_random_single_tile,
        single_axis_tile_warmups,
    )

    resolved = book.resolved
    factor_keys = higher_level_keys(resolved)
    factor_rows = one_factor_configs(resolved, factor_keys)
    for cfg in factor_rows:
        book.add("one_param", apply_heuristic_centers(cfg, centers))
    heur_origin = apply_heuristic_centers(book.origin, centers)
    for extra in single_axis_tile_warmups(centers):
        # Overlay the one-axis step *after* centers so h/2 and 2h survive.
        book.add("tile_step", {**heur_origin, **extra})
    n_rand = int(n_random) if n_random is not None else max(2, len(factor_rows))
    rng = _random.Random(int(rng_seed))
    for cfg in random_warmup_configs(
        resolved,
        n_rand,
        rng,
        keys=factor_keys or non_tile_keys(resolved),
        exclude=[s["config"] for s in book.seeds],
    ):
        book.add("random", attach_random_single_tile(apply_heuristic_centers(cfg, centers), centers, rng))


def _add_probe_seeds(book: _SeedBook) -> None:
    """Add the level-4 probe seeds when the space is at the extended option level."""
    if _option_level_of(book.resolved) >= OPTION_LEVEL_EXTENDED:
        for cfg in probe_configs(book.resolved):
            book.add("probe", cfg)


def load_seed_config(path: str | Path) -> dict[str, Any]:
    """Read a starting config from a JSON file (``--seed-config``).

    The file is a plain ``{knob: value}`` object, or a result file of an earlier search
    (``optuna_result.json``): then the delivered finalist's config is used, else the
    search's best config.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: a seed config must be a JSON object")
    finalist = payload.get("finalist")
    if isinstance(finalist, dict) and finalist.get("delivered_label") not in (None, "original"):
        if isinstance(finalist.get("delivered_config"), dict):
            return dict(finalist["delivered_config"])
    for holder in (payload.get("best"), payload):
        if isinstance(holder, dict) and isinstance(holder.get("config"), dict):
            return dict(holder["config"])
    return dict(payload)


def seed_config_on_grid(resolved: "ResolvedSpace", cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Fit a config from another run to this space.

    Returns the full config (knobs that this space has, with a value on its grid; the
    impl's own value elsewhere) and the names of the knobs of ``cfg`` that were dropped.
    """
    fitted = {k: resolved.baseline_config[k] for k in resolved.keys if k in resolved.baseline_config}
    dropped: list[str] = []
    for knob, value in cfg.items():
        on_grid = [g for g in resolved.knobs.get(knob, []) if _values_equivalent(g, value)]
        if on_grid:
            fitted[knob] = on_grid[0]
        else:
            dropped.append(knob)
    return fitted, dropped


def build_search_seeds(
    resolved: "ResolvedSpace",
    *,
    heuristic_tiles: bool = False,
    rng_seed: int = 42,
    n_random: int | None = None,
    external: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Advised starting configs, in contract order, duplicates dropped.

    Each item is ``{"kind": str, "config": dict}``. ``external`` configs (``--seed-config``,
    already fitted to this space) come right after the first seed, as kind ``external``.

    The first seed is compiler/L1 optimizer-flag defaults plus heuristic
    tile shapes when those centers are known. Level-2/3 then add
    one-parameter deviations from those defaults, still with heuristic
    tiles. ``tile_step`` / ``random`` follow as extended warmup.
    Without heuristic centers: ``baseline``, ``memory_minimal``,
    ``conservative_extras``.
    """
    if not resolved.knobs:
        return []
    baseline = {k: resolved.baseline_config[k] for k in resolved.keys}
    defaults = level1_default_config(resolved)
    origin = dict(defaults) if defaults else dict(baseline)
    centers = dict((resolved.provenance or {}).get("heuristic_centers") or {})
    book = _SeedBook(resolved, origin)

    if centers:
        first = origin if heuristic_tiles else baseline
        book.add("heuristic", apply_heuristic_centers(first, centers))
    else:
        book.add("baseline", dict(origin) if heuristic_tiles else dict(baseline))
    for cfg in external or []:
        book.add("external", cfg)

    if heuristic_tiles:
        _add_heuristic_seeds(book, centers, rng_seed, n_random)
        _add_probe_seeds(book)
        return book.seeds

    if centers:
        book.add("baseline", dict(baseline))
    book.add("memory_minimal", memory_minimal_config(resolved))
    extra = conservative_extras_config(resolved)
    if any(canonical_knob(k) in _CONSERVATIVE_EXTRA_KNOBS for k in resolved.keys):
        book.add("conservative_extras", extra)
    _add_probe_seeds(book)
    return book.seeds


def seed_kind_for(cfg: dict[str, Any], seeds: list[dict[str, Any]]) -> str:
    """Return the seed kind matching ``cfg``, or ``sampled``."""
    for seed in seeds:
        if configs_equivalent(cfg, seed["config"]):
            return str(seed["kind"])
    return "sampled"


@dataclass
class ResolvedSpace:
    """Structured, factorized representation of a task search space."""

    knobs: dict[str, list[Any]]
    baseline_config: dict[str, Any] = field(default_factory=dict)
    profile: str | None = None
    overrides: dict[str, list[Any]] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def keys(self) -> list[str]:
        """Return the knob names in space order."""
        return list(self.knobs.keys())

    @property
    def shape(self) -> list[int]:
        """Return the number of values of each knob, in space order."""
        return [len(self.knobs[k]) for k in self.keys]

    @property
    def size(self) -> int:
        """Return the total number of configurations (product of the shape)."""
        n = 1
        for k in self.shape:
            n *= k
        return n

    def encode(self, config: dict[str, Any]) -> tuple[int, ...]:
        """Return the index tuple of ``config``; raise KeyError/ValueError when it is outside the space."""
        idx: list[int] = []
        for k in self.keys:
            if k not in config:
                raise KeyError(f"knob {k!r} missing from config")
            v = config[k]
            for i, candidate in enumerate(self.knobs[k]):
                if _values_equivalent(v, candidate):
                    idx.append(i)
                    break
            else:
                raise ValueError(f"value {v!r} for knob {k!r} not in {self.knobs[k]}")
        return tuple(idx)

    def decode(self, index: tuple[int, ...] | list[int]) -> dict[str, Any]:
        """Return the config at the index tuple ``index``; raise IndexError when out of range."""
        keys = self.keys
        if len(index) != len(keys):
            raise IndexError(f"index length {len(index)} != knob count {len(keys)}")
        cfg: dict[str, Any] = {}
        for k, i in zip(keys, index):
            ii = int(i)
            if ii < 0 or ii >= len(self.knobs[k]):
                raise IndexError(f"index {ii} out of range for knob {k!r}")
            cfg[k] = self.knobs[k][ii]
        return cfg

    def enumerate_configs(self) -> list[dict[str, Any]]:
        """Return every configuration of the space as a dict."""
        keys = self.keys
        return [dict(zip(keys, combo)) for combo in itertools.product(*[self.knobs[k] for k in keys])]

    def enumerate_indexed(self) -> list[tuple[tuple[int, ...], dict[str, Any]]]:
        """Return every configuration of the space together with its index tuple."""
        keys = self.keys
        out: list[tuple[tuple[int, ...], dict[str, Any]]] = []
        for combo in itertools.product(*[range(len(self.knobs[k])) for k in keys]):
            out.append((combo, dict(zip(keys, [self.knobs[k][i] for k, i in zip(keys, combo)]))))
        return out

    def duplicate_values(self) -> dict[str, list[Any]]:
        """Return, per knob, the values that repeat inside its grid."""
        dups: dict[str, list[Any]] = {}
        for k, vals in self.knobs.items():
            repeated = _repeated_values(vals)
            if repeated:
                dups[k] = repeated
        return dups

    def duplicate_configs(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """Return pairs of index tuples that stand for the same configuration."""
        dups: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        indexed = self.enumerate_indexed()
        sigs: dict[str, list[tuple[int, ...]]] = {}
        for idx, cfg in indexed:
            sig = ",".join(_value_key(cfg[k]) for k in self.keys)
            sigs.setdefault(sig, []).append(idx)
        for idxs in sigs.values():
            if len(idxs) > 1:
                for a, b in itertools.combinations(idxs, 2):
                    dups.append((a, b))
        return dups

    def baseline_in_space(self) -> bool:
        """Return True when the baseline config is a point of the space."""
        try:
            self.encode(self.baseline_config)
            return True
        except (KeyError, ValueError):
            return False

    def baseline_index(self) -> tuple[int, ...] | None:
        """Return the index tuple of the baseline config, or None when it is outside the space."""
        try:
            return self.encode(self.baseline_config)
        except (KeyError, ValueError):
            return None

    def unsupported_knobs(self, patch_sites: dict[str, bool]) -> list[str]:
        """Return the knobs whose patch site is not enabled in ``patch_sites``."""
        out: list[str] = []
        for k in self.keys:
            site = patch_site_for_knob(k)
            if site and not patch_sites.get(site, False):
                out.append(k)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return the space as a JSON-friendly dict (``search_space_*`` keys)."""
        return {
            "search_space_profile": self.profile,
            "search_space_keys": self.keys,
            "search_space_shape": self.shape,
            "search_space_size": self.size,
            "search_space_overrides": self.overrides,
            "search_space_values": {k: list(v) for k, v in self.knobs.items()},
            "search_space_provenance": dict(self.provenance),
        }

    def to_json(self, indent: int = 2) -> str:
        """Return the space as indented, key-sorted JSON text."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str) + "\n"


def _initial_knobs(
    space: dict[str, list[Any]] | None, sites: dict[str, bool]
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Return the knobs of the explicit ``space`` kept by the enabled sites, and the starting provenance."""
    provenance: dict[str, Any] = {"source": "explicit" if space is not None else "default_grids"}
    raw_knobs = {k: list(v) for k, v in space.items()} if space is not None else {}
    filtered, dropped = _filter_by_patch_sites(raw_knobs, sites)
    provenance["dropped_by_patch_sites"] = dropped
    provenance["patch_sites"] = {k: bool(v) for k, v in sites.items()}
    return filtered, provenance


def _expand_callsites(
    filtered: dict[str, list[Any]],
    callsite_counts: dict[str, int] | None,
    baseline_config: dict[str, Any],
    sites: dict[str, bool],
    provenance: dict[str, Any],
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Expand the knobs per callsite when counts are given (recording them in ``provenance``)."""
    counts = {str(k): int(v) for k, v in (callsite_counts or {}).items()}
    if counts:
        filtered, baseline_config = expand_knobs_for_callsites(
            filtered, callsite_counts=counts, baseline_config=baseline_config, patch_sites=sites
        )
        provenance["callsite_counts"] = dict(counts)
    return filtered, baseline_config


def _reject_legacy_args(space: dict[str, list[Any]] | None, space_profile: str | None, space_overrides: Any) -> None:
    """Raise ValueError for the removed YAML-profile arguments of :func:`resolve_space`."""
    if space_profile is not None:
        raise ValueError(
            "YAML search-space profiles are no longer supported; pass "
            "patch_sites and optional explicit 'space', or rely on "
            "DEFAULT_KNOB_GRIDS"
        )
    if space is not None and space_overrides:
        raise ValueError("space_overrides requires a profile; pass the merged mapping as " "'space' instead")


def _prune_knobs(
    filtered: dict[str, list[Any]],
    site_grids: dict[str, list[Any]] | None,
    not_applicable: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Apply per-knob grids, drop empty and not-applicable knobs (in place); return the dead names."""
    for knob, vals in (site_grids or {}).items():
        if knob in filtered:
            filtered[knob] = list(vals)
    for knob in [k for k, v in filtered.items() if not v]:
        filtered.pop(knob)

    dead = [k for k in (not_applicable or []) if k in filtered]
    for knob in dead:
        filtered.pop(knob)
    return dead


def _filter_by_patch_sites(
    raw_knobs: dict[str, list[Any]], sites: dict[str, bool]
) -> tuple[dict[str, list[Any]], list[str]]:
    """Split ``raw_knobs`` into (knobs whose patch site is enabled, names dropped)."""
    filtered: dict[str, list[Any]] = {}
    dropped: list[str] = []
    for knob, vals in raw_knobs.items():
        site = patch_site_for_knob(knob)
        if site is not None and not sites.get(site, False):
            dropped.append(knob)
            continue
        filtered[knob] = list(vals)
    return filtered, dropped


def _drop_pinned(filtered: dict[str, list[Any]], pins: list[str]) -> None:
    """Remove, in place, every knob of ``filtered`` that ``pins`` fixes."""
    for knob in list(filtered):
        if knob_is_pinned(knob, pins):
            filtered.pop(knob)


def _anchor_impl_values(
    filtered: dict[str, list[Any]], baseline_config: dict[str, Any], impl_values: dict[str, Any]
) -> dict[str, Any]:
    """Make each impl value its knob's baseline and a grid point (in place); return the anchors."""
    anchored: dict[str, Any] = {}
    for knob in list(filtered):
        if knob not in impl_values:
            continue
        value = impl_values[knob]
        filtered[knob] = grid_with_value(filtered[knob], value)
        baseline_config[knob] = value
        anchored[knob] = value
    return anchored


def resolve_space(
    *,
    space: dict[str, list[Any]] | None = None,
    space_profile: str | None = None,
    space_overrides: dict[str, list[Any]] | None = None,
    patch_sites: dict[str, bool] | None = None,
    baseline_config: dict[str, Any] | None = None,
    profiles_path: str | Path | None = None,
    callsite_counts: dict[str, int] | None = None,
    fixed_knobs: list[str] | tuple[str, ...] | None = None,
    axis_defaults: dict[str, Any] | None = None,
    impl_values: dict[str, Any] | None = None,
    not_applicable: list[str] | tuple[str, ...] | None = None,
    grids: dict[str, list[Any]] | None = None,
    site_grids: dict[str, list[Any]] | None = None,
) -> ResolvedSpace:
    """Build a :class:`ResolvedSpace` from discovered patch sites.

    ``callsite_counts`` maps a patch-site class (``cube``, ``vec``, ...) to
    the number of option-setting calls in the impl. Each call is an
    independent Cartesian dimension (``cube_kL1@0`` × ``cube_kL1@1`` × ...).

    Enabled Cube/Vector axes are always searched unless listed in
    ``fixed_knobs``. ``axis_defaults`` (from ``fixed_cube`` / ``fixed_vec``)
    fill baseline literals only. YAML profiles are not used.

    ``impl_values`` (per expanded knob, from the materialized impl) anchors
    the baseline: each value becomes that knob's baseline and is added to its
    grid when missing, so the impl's own configuration is always a point of
    the space. ``not_applicable`` knobs have no argument at their callsite
    (e.g. ``vec_batch`` of a 2-arg ``set_vec_tile_shapes``) and are dropped:
    searching them would only produce duplicate programs.

    ``grids`` replaces :data:`DEFAULT_KNOB_GRIDS` (option level 4 passes
    :func:`extended_knob_grids`). ``site_grids`` sets the grid of one
    expanded knob (``tile_const@1``); a knob left with an empty grid is
    dropped.
    """
    _reject_legacy_args(space, space_profile, space_overrides)
    baseline_config = {**(axis_defaults or {}), **dict(baseline_config or {})}
    sites = dict(patch_sites or {})
    _ = profiles_path  # profiles YAML removed; kept for call-site compatibility

    filtered, provenance = _initial_knobs(space, sites)
    pins = [str(k) for k in (fixed_knobs or [])]
    if pins:
        provenance["fixed_knobs"] = list(pins)
        _drop_pinned(filtered, pins)

    if any(bool(v) for v in sites.values()):
        filtered = ensure_enabled_site_knobs(filtered, patch_sites=sites, fixed_knobs=pins, grids=grids)

    filtered, baseline_config = _expand_callsites(filtered, callsite_counts, baseline_config, sites, provenance)

    if pins:
        _drop_pinned(filtered, pins)

    dead = _prune_knobs(filtered, site_grids, not_applicable)
    if not_applicable is not None:
        provenance["pinned_not_applicable"] = list(dead)

    if impl_values:
        provenance["impl_baseline"] = _anchor_impl_values(filtered, baseline_config, impl_values)

    baseline_config = complete_baseline(baseline_config, filtered, axis_defaults=axis_defaults)

    return ResolvedSpace(
        knobs=filtered,
        baseline_config=baseline_config,
        profile=None,
        overrides=None,
        provenance=provenance,
    )


@dataclass
class SpaceValidationReport:
    """Result of :func:`validate_space`: validity, errors, warnings and the space as a dict."""
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


def _unmatched_baseline_knobs(resolved: ResolvedSpace) -> list[str]:
    """Describe each knob whose baseline value is absent from its grid (or from the baseline)."""
    missing = []
    for k in resolved.keys:
        if k in resolved.baseline_config:
            want = resolved.baseline_config[k]
            if not any(_values_equivalent(want, v) for v in resolved.knobs[k]):
                missing.append(f"{k}={want!r}")
        else:
            missing.append(f"{k}=<absent>")
    return missing


def validate_space(
    resolved: ResolvedSpace,
    *,
    patch_sites: dict[str, bool] | None = None,
    check_baseline_in_space: bool = True,
) -> SpaceValidationReport:
    """Validate a resolved space. NPU-free, returns a report (does not raise)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not resolved.knobs:
        errors.append("search space is empty (no knobs after resolution)")
    if resolved.size == 0:
        errors.append("search space total size is zero")
    for knob, vals in resolved.knobs.items():
        if not vals:
            errors.append(f"knob {knob!r} has an empty value list")
    dup_vals = resolved.duplicate_values()
    for knob, vals in dup_vals.items():
        errors.append(f"knob {knob!r} has duplicate values: {vals}")
    if resolved.size <= 4096:
        dup_cfgs = resolved.duplicate_configs()
        if dup_cfgs:
            errors.append(f"{len(dup_cfgs)} duplicate configuration pair(s) detected " f"(first: {dup_cfgs[0]})")
    else:
        warnings.append(f"skipped full duplicate-configuration scan for space_size=" f"{resolved.size} (>{4096})")

    if patch_sites is not None:
        unsupported = resolved.unsupported_knobs(patch_sites)
        if unsupported:
            errors.append(
                f"knobs {unsupported} are in the space but their patch sites " f"are not enabled in patch_sites"
            )

    if check_baseline_in_space and resolved.knobs:
        if not resolved.baseline_in_space():
            missing = _unmatched_baseline_knobs(resolved)
            warnings.append(f"baseline config is not in the search space " f"(unmatched knobs: {missing})")

    return SpaceValidationReport(
        valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        info=resolved.to_dict(),
    )


def optuna_startup_warning(
    budget: int,
    n_startup_trials: int,
    resolved: ResolvedSpace | None = None,
) -> str | None:
    """Return a warning when the budget does not exceed the TPE startup trials, else None."""
    if budget <= n_startup_trials:
        return (
            f"evaluation_budget={budget} <= n_startup_trials={n_startup_trials}: "
            f"TPE will remain in random startup sampling; no model-guided trial "
            f"will run. Reduce n_startup_trials or increase the budget."
        )
    return None
