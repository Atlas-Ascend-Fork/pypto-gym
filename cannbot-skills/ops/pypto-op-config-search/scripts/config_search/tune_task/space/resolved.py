# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolve the search space of one task from the impl source and settings."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from ...feasibility import FeasibilityContext
from ...kernel import KernelInputs
from ...hw_profile import HardwareProfile
from ...heuristic_tiles import (
    collapse_neighborhood_grids,
    heuristic_neighborhood_grids,
    heuristic_pin_names,
    heuristic_tile_config,
    heuristic_tiles_active,
)
from ...search_space import (
    OPTION_LEVEL_EXTENDED,
    ResolvedSpace,
    apply_option_level,
    axis_defaults_from_fixed,
    canonical_knob,
    resolve_space,
    site_knob,
    extended_knob_grids,
    load_seed_config,
    seed_config_on_grid,
    tile_const_grid,
)
from ...console_out import echo
from ..settings.tune_config import TuneConfig
from ..util import _impl_src_for, _read_optional
from ..patching.regions import count_option_setting_sites, kernel_dimensions, tile_constants
from ..patching.callsites import identifier_bound_knobs
from ..patching.materialize import materialize_implicit_options
from ..patching.callsite_values import feasibility_context, impl_callsite_values
from .prechecks import _CandidateSource, _onchip_memory_check


def _discover_callsites(
    spec: KernelInputs, impl_src: str | None, sites: dict[str, bool], search_spec: KernelInputs
) -> tuple[dict[str, int], str | None]:
    """Per-site callsite counts (declared, checked against the impl) and the materialized impl source."""
    counts = dict(spec.callsite_counts or {})
    if impl_src is None:
        return counts, None
    materialized = materialize_implicit_options(impl_src, search_spec)
    discovered = count_option_setting_sites(materialized)
    for site, on in sites.items():
        if not on:
            continue
        n = int(discovered.get(site, 0))
        declared = counts.get(site)
        if declared is not None and int(declared) != n:
            raise ValueError(
                f"callsite_counts[{site!r}]={declared} but materialized "
                f"impl has {n} {site} option-setting calls"
            )
        if n > 0:
            counts[site] = n
    return counts, materialized


def _tile_site_grids(materialized: str | None, sites: dict[str, bool]) -> dict[str, list[Any]]:
    """One grid per ``*_TILE`` constant in the materialized implementation."""
    if materialized is None or not sites.get("tile_const"):
        return {}
    consts = tile_constants(materialized)
    return {
        site_knob("tile_const", i, len(consts)): tile_const_grid(v) for i, (_name, v, _span) in enumerate(consts)
    }


def _identifier_pins(
    resolve_idents: bool, materialized: str | None, impl_src: str | None, search_spec: KernelInputs
) -> list[str]:
    """Knobs bound to identifiers, which stay pinned unless identifiers are resolved."""
    if resolve_idents:
        return []
    src = materialized if materialized is not None else impl_src
    if src is None:
        return []
    return identifier_bound_knobs(src, search_spec)


def _set_heuristic_provenance(resolved: ResolvedSpace, heur_cfg: dict[str, Any]) -> None:
    """Record the heuristic tile neighborhood and centers on ``resolved`` (nothing without a heuristic config)."""
    if not heur_cfg:
        return
    resolved.provenance["heuristic_neighborhood"] = collapse_neighborhood_grids(heuristic_neighborhood_grids(heur_cfg))
    resolved.provenance["heuristic_centers"] = {canonical_knob(k): v for k, v in heur_cfg.items()}


def _heuristic_tiles_of(src: str, spec: KernelInputs, counts: dict[str, int], hw: HardwareProfile) -> dict[str, Any]:
    """The heuristic tile config of the baseline for ``src`` (empty without a source)."""
    if not src:
        return {}
    return heuristic_tile_config(
        src, spec, cfg=dict(spec.baseline_config), n_cube=counts.get("cube"), n_vec=counts.get("vec"), hw=hw
    )


def _record_provenance(
    resolved: ResolvedSpace,
    *,
    option_level: Any,
    dims: list[int],
    pins: tuple[list[str], list[str]],
    heur_on: bool,
    hw: HardwareProfile | None,
    patch_sites: tuple[dict[str, bool], dict[str, bool]],
) -> None:
    """Store the option level, pins, hardware and discovered/searched patch sites on ``resolved``."""
    resolved.provenance["option_level"] = option_level
    if dims:
        resolved.provenance["level4_dimensions"] = list(dims)
    resolved.provenance["pinned_by_identifier"] = list(pins[0])
    resolved.provenance["pinned_by_heuristic"] = list(pins[1])
    resolved.provenance["heuristic_tiles"] = heur_on
    resolved.provenance["hardware"] = asdict(hw) if hw else None
    resolved.provenance["discovered_patch_sites"] = patch_sites[0]
    resolved.provenance["searched_patch_sites"] = patch_sites[1]


def _discovered_sites(spec: KernelInputs, tc: TuneConfig | None) -> dict[str, bool]:
    """The patch sites the run discovered (``tc``) or else the kernel enables."""
    if tc is not None and tc.discovered_patch_sites:
        return dict(tc.discovered_patch_sites)
    return {k: bool(v) for k, v in spec.patch_sites.items() if v}


def _level_grids(
    option_level: Any, materialized: str | None, impl_src: str | None, search_spec: KernelInputs
) -> tuple[dict[str, list[Any]] | None, list[int]]:
    """Option level 4: wider grids built from the kernel's real dimensions (``(None, [])`` below it)."""
    if option_level is None or int(option_level) < OPTION_LEVEL_EXTENDED:
        return None, []
    dims = kernel_dimensions(materialized or impl_src or "", search_spec)
    return extended_knob_grids(dims), dims


def _resolve_pinned(
    spec: KernelInputs,
    space_args: dict[str, Any],
    fixed: list[str],
    tc: TuneConfig | None,
    src_info: tuple[str, dict[str, int]],
    hw: HardwareProfile | None,
) -> tuple[ResolvedSpace, list[str]]:
    """Resolve the space and, with heuristic tiles on, again with the heuristic knobs pinned.

    Pin names are known after a first resolve; do a dry resolve then pin.
    Neighborhood grids stay in provenance for one-axis warmup probes.
    Heuristic centers are always computed when source is available so
    level-1 warmup can lead with perfect tiles without pinning the grid.
    Offline inspection can resolve pins before the device supplies the centers.
    """
    resolved = resolve_space(fixed_knobs=fixed, **space_args)
    heur_pins: list[str] = []
    if tc is not None and heuristic_tiles_active(tc):
        heur_pins = heuristic_pin_names(resolved.keys)
        if heur_pins:
            resolved = resolve_space(fixed_knobs=fixed + heur_pins, **space_args)
    if hw is not None:
        heur_cfg = _heuristic_tiles_of(src_info[0], spec, src_info[1], hw)
        _set_heuristic_provenance(resolved, heur_cfg)
    return resolved, heur_pins


def _get_resolved_space(
    spec: KernelInputs,
    impl_src: str | None = None,
    tc: TuneConfig | None = None,
    *,
    offline: bool = False,
) -> ResolvedSpace:
    """Resolve the search space, expanding one Cartesian axis per callsite."""
    search_spec = _search_spec_for(spec, tc)
    sites = search_spec.patch_sites
    resolve_idents = search_spec.resolve_identifiers
    option_level = getattr(tc, "option_level", None) if tc is not None else None
    counts, materialized = _discover_callsites(spec, impl_src, sites, search_spec)

    impl_vals: dict[str, Any] = {}
    dead_knobs: list[str] | None = None
    if materialized is not None:
        impl_vals, dead_knobs = impl_callsite_values(
            materialized, search_spec, resolve_idents=resolve_idents, original=impl_src
        )

    # Option level 4: wider grids (with the kernel's real dimensions) and one
    # grid per *_TILE constant.
    grids, dims = _level_grids(option_level, materialized, impl_src, search_spec)
    site_grids = _tile_site_grids(materialized, sites)
    ident_pins = _identifier_pins(resolve_idents, materialized, impl_src, search_spec)
    space_args: dict[str, Any] = {
        "patch_sites": sites,
        "baseline_config": dict(spec.baseline_config),
        "callsite_counts": counts or None,
        "axis_defaults": axis_defaults_from_fixed(spec.fixed_cube, spec.fixed_vec),
        "impl_values": impl_vals,
        "not_applicable": dead_knobs,
        "grids": grids,
        "site_grids": site_grids or None,
    }
    src = materialized if materialized is not None else (impl_src or "")
    hw = tc.hardware if tc is not None and not offline else None
    resolved, heur_pins = _resolve_pinned(
        spec, space_args, list(spec.fixed_knobs or []) + ident_pins, tc, (src, counts), hw
    )
    _record_provenance(
        resolved,
        option_level=option_level,
        dims=dims,
        pins=(ident_pins, heur_pins),
        heur_on=bool(tc is not None and heuristic_tiles_active(tc)),
        hw=hw,
        patch_sites=(_discovered_sites(spec, tc), {k: bool(v) for k, v in sites.items() if v}),
    )
    return resolved


def _search_spec_for(spec: KernelInputs, tc: TuneConfig | None) -> KernelInputs:
    """``spec`` with the patch sites and identifier mode the search uses."""
    sites = dict(spec.patch_sites)
    option_level = getattr(tc, "option_level", None) if tc is not None else None
    enable = tuple(getattr(tc, "enable_sites", ()) or ()) if tc is not None else ()
    disable = tuple(getattr(tc, "disable_sites", ()) or ()) if tc is not None else ()
    if option_level is not None or enable or disable:
        sites = apply_option_level(sites, option_level, enable=enable, disable=disable)
    resolve_idents = tc.resolve_identifiers if tc is not None else spec.resolve_identifiers
    return replace(spec, patch_sites=sites, resolve_identifiers=resolve_idents)


def _feasibility_context_for(tc: TuneConfig) -> FeasibilityContext | None:
    """Pre-compile feasibility facts for ``tc``'s impl; None when the check is off."""
    if not getattr(tc, "precheck", False):
        return None
    impl_src = _impl_src_for(tc)
    if impl_src is None:
        return None
    search_spec = _search_spec_for(tc.spec, tc)
    materialized = materialize_implicit_options(impl_src, search_spec)
    ctx = feasibility_context(
        materialized,
        search_spec,
        max_unroll_product=tc.max_unroll_product,
        resolve_idents=search_spec.resolve_identifiers,
    )
    if getattr(tc, "oom_precheck", False):
        source = _CandidateSource(tc, impl_src)
        ctx.source_checks.append(("onchip_memory", _onchip_memory_check(tc, source)))
    return ctx


def _external_seeds(tc: TuneConfig, resolved: ResolvedSpace) -> list[dict[str, Any]]:
    """The ``--seed-config`` starting config fitted to this space (empty when the option is not set).

    A kernel tuned on one input shape is often a good start on another: the search measures
    the seed as an ordinary candidate, so it can only end at or below it.
    """
    path = getattr(tc, "seed_config", None)
    if not path or not resolved.knobs:
        return []
    fitted, dropped = seed_config_on_grid(resolved, load_seed_config(path))
    note = f"; {len(dropped)} knobs not in this space or off its grid: {', '.join(sorted(dropped))}" if dropped else ""
    echo(f"[{tc.task}] seed config {path}: {len(fitted)} knobs{note}")
    return [fitted]
