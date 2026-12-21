# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Source-derived Vector and Cube coordinates for guided search."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from ...kernel import KernelInputs
from ...full_row import cube_site_extents, vec_site_extents, vec_site_rows
from ...guided_search import (
    WHOLE_AXIS_MAX,
    CubeWholeAxisCoord,
    GuidedSearch,
    VecSite,
    group_splits,
    build_coordinates,
)
from ...search_space import ResolvedSpace, callsite_index, canonical_knob, site_knob
from ..settings.tune_config import TuneConfig
from ..util import _impl_src_for, _read_optional
from ..patching.tokens import _CUBE_SETTER_RE, _VEC_SETTER_RE, _call_spans
from ..patching.callsites import _vec_site
from ..patching.materialize import materialize_implicit_options
from ..space.prechecks import _CandidateSource, _candidate_config
from ..space.resolved import _search_spec_for
from .refine import _cube_axes_for, _vec_site_regions


def _joint_cube_axes(
    cube_axes: list[tuple[str, str, list[tuple[Any, Any]], Any, Any]],
) -> list[tuple[tuple, tuple]]:
    """(K axis, N axis) per Cube callsite (joint moves)."""
    by_site: dict[int, dict[str, tuple]] = {}
    for ax in cube_axes:
        base = canonical_knob(ax[0])  # cube_kL0 / cube_nL0 / cube_mL0
        by_site.setdefault(callsite_index(ax[0]) or 0, {})[base[5]] = ax
    return [(d["k"], d["n"]) for _i, d in sorted(by_site.items()) if "k" in d and "n" in d]


def _guided_vec_sites(materialized: str, space: dict[str, list[Any]], spec: KernelInputs) -> list[VecSite]:
    """Vector setters with their axis knobs, traced extents and full-row knobs (two-knob moves)."""
    spans = _call_spans(materialized, _VEC_SETTER_RE)
    n = len(spans)
    if not n or not any(canonical_knob(k) == "vec_full_row" for k in space):
        return []
    lines = [materialized.count("\n", 0, start) + 1 for start, _end in spans]
    test_src = _read_optional(Path(spec.test_path))
    golden_src = _read_optional(Path(spec.golden_path))
    extents = vec_site_extents(materialized, lines, test_src, golden_src)
    rows = vec_site_rows(materialized, lines, test_src, golden_src)
    out = []
    for i, (start, end) in enumerate(spans):
        site = _vec_site(materialized[start:end])
        if site is None:
            continue
        toks, axes = site
        knobs = {pos: site_knob(axis, i, n) for axis, pos in axes.items() if site_knob(axis, i, n) in space}
        fr = site_knob("vec_full_row", i, n)
        literals = {p: int(t) for p, t in enumerate(toks) if t.strip().isdigit()}
        out.append(
            VecSite(
                index=i,
                knobs=knobs,
                arity=len(toks),
                extents=list(extents.get(i, [])),
                full_row=fr if fr in space else None,
                row=rows.get(i),
                literals=literals,
            )
        )
    return out


def _cube_whole_coords(materialized: str, cube_axes: list[tuple], spec: KernelInputs) -> list[Any]:
    """The whole-axis Cube coordinate: each callsite axis with its traced extent."""
    spans = _call_spans(materialized, _CUBE_SETTER_RE)
    if not spans or not cube_axes:
        return []
    lines = [materialized.count("\n", 0, start) + 1 for start, _end in spans]
    mkn = cube_site_extents(
        materialized, lines, _read_optional(Path(spec.test_path)), _read_optional(Path(spec.golden_path))
    )
    axes: dict[tuple[int, str], tuple[tuple, int]] = {}
    for ax in cube_axes:
        site, letter = callsite_index(ax[0]) or 0, canonical_knob(ax[0])[5]
        whole = (mkn.get(site) or {}).get(letter)
        if not whole:
            continue
        if whole > WHOLE_AXIS_MAX:
            whole //= 2  # half the axis when the whole does not fit the grid
        if whole > WHOLE_AXIS_MAX or whole % 16:
            continue
        axes[(site, letter)] = (ax, whole)
    return [CubeWholeAxisCoord(axes=axes)] if axes else []


def _group_splits_for(
    tc: TuneConfig, spec: KernelInputs, resolved: ResolvedSpace, space: dict[str, list[Any]]
) -> list[Any]:
    """Vector group splits for the refinement, grouped by scope region like the guided steps."""
    impl_src = _impl_src_for(tc) or ""
    if not impl_src:
        return []
    materialized = materialize_implicit_options(impl_src, _search_spec_for(spec, tc))
    return group_splits(space, dict(resolved.baseline_config), _vec_site_regions(materialized))


def _source_coordinates(
    materialized: str, space: dict[str, list[Any]], spec: KernelInputs, cube_axes: list[tuple]
) -> dict[str, list[Any]]:
    """The coordinates that need the materialized source (all empty without a source)."""
    if not materialized:
        return {"vec_sites": [], "cube_whole": []}
    return {
        "vec_sites": _guided_vec_sites(materialized, space, spec),
        "cube_whole": _cube_whole_coords(materialized, cube_axes, spec),
    }


def _make_guided_search(
    tc: TuneConfig,
    spec: KernelInputs,
    resolved: ResolvedSpace,
    space: dict[str, list[Any]],
    log_path: Path,
) -> GuidedSearch:
    """Coordinates of this kernel's space, Cube pairs and Vector region groups."""
    impl_src = _impl_src_for(tc) or ""
    search_spec = _search_spec_for(spec, tc)
    materialized = materialize_implicit_options(impl_src, search_spec) if impl_src else ""
    vec_regions = _vec_site_regions(materialized) if materialized else {}
    cube_axes = _cube_axes_for(tc, space)
    coords = build_coordinates(
        space,
        dict(resolved.baseline_config),
        cube_axes=cube_axes,
        vec_regions=vec_regions,
        joint_cube=_joint_cube_axes(cube_axes),
        **_source_coordinates(materialized, space, spec, cube_axes),
        joint_tile_pairs=int(getattr(tc, "joint_tile_pairs", 0) or 0),
    )
    cand_src = _CandidateSource(tc, impl_src) if impl_src else None

    def source_fn(cfg: dict[str, Any]) -> str | None:
        """The patched source of ``cfg`` for the guided search's checks (None without an impl)."""
        if cand_src is None:
            return None
        return cand_src(_candidate_config(spec, resolved, cfg, tc))

    def log(line: str) -> None:
        """Append one line to the search log."""
        with open(log_path, "a") as lf:
            lf.write(line + "\n")

    gs = GuidedSearch(
        space,
        dict(resolved.baseline_config),
        coords,
        budget=int(tc.budget),
        share=float(getattr(tc, "guided_share", 0.7)),
        source_fn=source_fn,
        log=log,
        noise_repeats=int(getattr(tc, "guided_noise_repeats", 0) or 0),
        max_sweeps=max(1, int(getattr(tc, "guided_max_sweeps", 2) or 2)),
    )
    log(f"guided: {len(coords)} coordinates: " + ", ".join(c.name for c in coords)[:2000])
    return gs
