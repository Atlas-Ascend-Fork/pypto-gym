# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``patch_impl_source``: apply one candidate config to the kernel source."""

from __future__ import annotations

from typing import Any, Callable
from ...kernel import KernelInputs
from ...search_space import IMPL_VALUE, canonical_knob
from .tokens import (
    _CUBE_SETTER_RE,
    _MISSING,
    _VEC_SETTER_RE,
    _VNB_RE,
    _call_spans,
    _is_ident_token,
    _module_int_constants,
    _runtime_options_dict_spans,
)
from .regions import (
    _cfg_site_value,
    _loop_unroll_value,
    _replace_spans,
    _rewrite_loop_call,
    _runtime_option_values,
)
from .callsites import (
    VEC_AXES,
    _CUBE_AXIS_SLOTS,
    _cube_site,
    _cube_split_token,
    _format_cube_site,
    _requested,
    _set_cube_split,
    _span_is_materialized,
    _token_int,
    _vec_site,
)
from .materialize import materialize_implicit_options
from .patch_sites import (
    _patch_cache_policy,
    _patch_combine_axis,
    _patch_cube_pass_options,
    _patch_scope_regions,
    _patch_tile_constants,
    _vec_full_rows,
)
from .callsite_values import _rewrite_runtime_options_dict


def _any_requested(cfg: dict[str, Any], base: str) -> bool:
    """Whether ``cfg`` requests a value for any callsite of knob ``base``."""
    return any(canonical_knob(k) == base and _requested(v) for k, v in cfg.items())


def _same_value(token: str, value: Any, consts: dict[str, int]) -> bool:
    """True when ``token`` already denotes ``value`` (literal or module const)."""
    return _token_int(token, consts) == int(value)


def _cube_split_changed(site: dict[str, Any], value: Any) -> bool:
    """Set ``enable_split_k`` on the parsed Cube call; True when the text changes."""
    cur = _cube_split_token(site)
    if cur is None:
        cur_val: bool | None = False  # keyword absent == False
    elif cur.strip() in ("True", "False"):
        cur_val = cur.strip() == "True"
    else:
        cur_val = None  # expression: always rewrite
    if cur_val is not None and cur_val == bool(value):
        return False
    _set_cube_split(site, bool(value))
    return True


def _cube_axis_changed(
    site: dict[str, Any], axis: str, value: Any, text: str, resolve_idents: bool, consts: dict[str, int]
) -> bool:
    """Set one Cube tile axis on the parsed call; True when the text changes."""
    name, idx = _CUBE_AXIS_SLOTS[axis]
    elems = site["lists"]["mkn".index(name)]
    if elems is None or idx >= len(elems):
        raise RuntimeError(f"cube tile patch failed: {axis} has no literal slot in {text!r}")
    if (not resolve_idents) and _is_ident_token(elems[idx]):
        return False
    if _same_value(elems[idx], value, consts):
        return False
    elems[idx] = str(int(value))
    return True


def _patch_cube_call(
    text: str,
    cfg: dict[str, Any],
    i: int,
    n: int,
    *,
    materialized: bool,
    resolve_idents: bool,
    consts: dict[str, int],
) -> str | None:
    """New text for one Cube call, or None to leave it unchanged."""
    site = _cube_site(text)
    wants = {axis: _cfg_site_value(cfg, axis, i, n) for axis in (*_CUBE_AXIS_SLOTS, "enable_split_k")}
    requested = {a: v for a, v in wants.items() if _requested(v)}
    if site is None:
        if requested:
            raise RuntimeError(
                "cube tile patch failed: set_cube_tile_shapes arguments are not " f"addressable one by one: {text!r}"
            )
        return None
    changed = False
    for axis, value in requested.items():
        if axis == "enable_split_k":
            changed |= _cube_split_changed(site, value)
        else:
            changed |= _cube_axis_changed(site, axis, value, text, resolve_idents, consts)
    if materialized and not requested:
        return "pass"
    if materialized or changed:
        return _format_cube_site(site)
    return None


def _patch_vec_call(
    text: str,
    cfg: dict[str, Any],
    i: int,
    n: int,
    *,
    materialized: bool,
    resolve_idents: bool,
    consts: dict[str, int],
    full_row: int | None = None,
) -> str | None:
    """New text for one Vector call (arity preserved), or None to leave it.

    ``full_row`` (``vec_full_row@i``) sets the last argument to the
    row length the call covers, after the axis knobs.
    """
    site = _vec_site(text)
    wants = {axis: _cfg_site_value(cfg, axis, i, n) for axis in VEC_AXES}
    if site is None:
        if any(_requested(v) for v in wants.values()):
            raise RuntimeError(
                "vec tile patch failed: set_vec_tile_shapes arguments are not " f"addressable one by one: {text!r}"
            )
        return None
    toks, axes = site
    requested = False
    changed = False
    for axis, pos in axes.items():
        value = wants[axis]
        if not _requested(value):
            continue
        if (not resolve_idents) and _is_ident_token(toks[pos]):
            continue
        requested = True
        if not _same_value(toks[pos], value, consts):
            toks[pos] = str(int(value))
            changed = True
    if full_row is not None:
        requested = True
        if not _same_value(toks[-1], full_row, consts):
            toks[-1] = str(int(full_row))
            changed = True
    if materialized and not requested:
        return "pass"
    if materialized or changed:
        return "pypto.set_vec_tile_shapes(" + ", ".join(toks) + ")"
    return None


def _patch_calls(out: str, spans: list[tuple[int, int]], patch_call: Callable[..., Any]) -> str:
    """Rewrite every call span with ``patch_call``; a None result keeps the call as written."""
    new_texts = []
    for i, (start, end) in enumerate(spans):
        new_texts.append(patch_call(out[start:end], i, materialized=_span_is_materialized(out, end)))
    return _replace_spans(out, spans, new_texts)


def _apply_cube_sites(out: str, cfg: dict[str, Any], resolve_idents: bool, consts: dict[str, int]) -> str:
    """Patch every ``set_cube_tile_shapes`` call."""
    spans = _call_spans(out, _CUBE_SETTER_RE)
    if not spans:
        raise RuntimeError(
            "cube tile patch failed (0 matches); "
            "no set_cube_tile_shapes call and no pypto.matmul to insert "
            "one before, or disable patch_sites.cube"
        )
    n = len(spans)

    def patch_call(text: str, i: int, **kw: Any) -> str | None:
        """Patch one Cube call."""
        return _patch_cube_call(text, cfg, i, n, resolve_idents=resolve_idents, consts=consts, **kw)

    return _patch_calls(out, spans, patch_call)


def _vec_rows(out: str, cfg: dict[str, Any], spec: KernelInputs) -> dict[int, int]:
    """Row length per Vector call when ``vec_full_row`` is switched on, else empty."""
    if spec.patch_sites.get("vec_full_row") and any(
        v is True for k, v in cfg.items() if canonical_knob(k) == "vec_full_row"
    ):
        return _vec_full_rows(out, spec)
    return {}


def _apply_vec_sites(
    out: str, cfg: dict[str, Any], spec: KernelInputs, resolve_idents: bool, consts: dict[str, int]
) -> str:
    """Patch every ``set_vec_tile_shapes`` call."""
    spans = _call_spans(out, _VEC_SETTER_RE)
    if not spans:
        raise RuntimeError(
            "vec tile patch failed (0 matches); "
            "no set_vec_tile_shapes call and no @jit body to insert "
            "one into, or disable patch_sites.vec"
        )
    n = len(spans)
    rows = _vec_rows(out, cfg, spec)

    def patch_call(text: str, i: int, **kw: Any) -> str | None:
        """Patch one Vector call."""
        full_row = rows.get(i) if rows and _cfg_site_value(cfg, "vec_full_row", i, n) is True else None
        return _patch_vec_call(text, cfg, i, n, resolve_idents=resolve_idents, consts=consts, full_row=full_row, **kw)

    return _patch_calls(out, spans, patch_call)


def _apply_loop_unroll(out: str, cfg: dict[str, Any]) -> str:
    """Patch the ``unroll_list`` of every ``pypto.loop`` / ``pypto.loop_unroll`` call."""
    spans = _call_spans(out, r"pypto\.loop(?:_unroll)?\(")
    n = len(spans)
    any_ul = any(_requested(_cfg_site_value(cfg, "unroll_list", i, max(n, 1))) for i in range(max(n, 1)))
    if any_ul and n == 0:
        raise RuntimeError(
            "loop unroll patch failed: no pypto.loop(...) or " "pypto.loop_unroll(..., unroll_list=...) found"
        )
    new_texts = []
    for i in range(n):
        ul = _cfg_site_value(cfg, "unroll_list", i, n)
        if ul is _MISSING or (isinstance(ul, str) and ul == IMPL_VALUE):
            new_texts.append(None)
            continue
        start, end = spans[i]
        text = out[start:end]
        if _loop_unroll_value(text) == ul:
            new_texts.append(None)
            continue
        new_texts.append(_rewrite_loop_call(text, ul))
    return _replace_spans(out, spans, new_texts)


def _runtime_updates(text: str, cfg: dict[str, Any], sites: dict[str, Any], i: int, n: int) -> dict[str, Any]:
    """Runtime-option entries to set (None removes the key) in one ``runtime_options`` dict."""
    # Absent / IMPL_VALUE keeps the impl's entry; None removes the key
    # (compiler default); an int sets it.
    updates: dict[str, Any] = {}
    current = _runtime_option_values(text)
    for site, key in (
        ("stitch", "stitch_function_max_num"),
        ("device_sched", "device_sched_mode"),
        ("valid_shape", "valid_shape_optimize"),
    ):
        if not sites.get(site):
            continue
        val = _cfg_site_value(cfg, key, i, n)
        if val is _MISSING or (isinstance(val, str) and val == IMPL_VALUE):
            continue
        if current.get(key) == val:
            continue
        updates[key] = val
    return updates


def _apply_runtime_options(out: str, cfg: dict[str, Any], sites: dict[str, Any]) -> str:
    """Patch the stitch / device-scheduler / valid-shape entries of the ``runtime_options`` dicts."""
    spans = _runtime_options_dict_spans(out)
    wants_runtime = (
        _any_requested(cfg, "stitch_function_max_num")
        or _any_requested(cfg, "device_sched_mode")
        or _any_requested(cfg, "valid_shape_optimize")
    )
    if not spans and wants_runtime:
        raise RuntimeError(
            "runtime_options patch failed (0 matches); no @pypto.frontend.jit decorator to attach runtime_options to"
        )
    n = len(spans)
    new_texts = []
    for i, (start, end) in enumerate(spans):
        updates = _runtime_updates(out[start:end], cfg, sites, i, n)
        new_texts.append(_rewrite_runtime_options_dict(out[start:end], updates) if updates else None)
    return _replace_spans(out, spans, new_texts)


def _apply_vec_nbuffer(out: str, cfg: dict[str, Any]) -> str:
    """Patch every ``"vec_nbuffer_setting"`` literal."""
    matches = list(_VNB_RE.finditer(out))
    n = len(matches)
    any_vnb = any(_requested(_cfg_site_value(cfg, "vec_nbuffer", i, max(n, 1))) for i in range(max(n, 1)))
    if any_vnb and n == 0:
        raise RuntimeError(
            "vec_nbuffer patch failed: no " "'\"vec_nbuffer_setting\": {-2: 1, -1: <int>}' literal found"
        )
    spans = [(m.start(), m.end()) for m in matches]
    new_texts = []
    for i, m in enumerate(matches):
        vnb = _cfg_site_value(cfg, "vec_nbuffer", i, n)
        if not _requested(vnb) or int(vnb) == int(m.group(2)):
            new_texts.append(None)
        else:
            new_texts.append(m.group(1) + str(int(vnb)) + m.group(3))
    return _replace_spans(out, spans, new_texts)


# Apply these compiler-option and tile-constant patches last.
_TAIL_PATCHES = (
    ("scope", _patch_scope_regions),
    ("cache_policy", _patch_cache_policy),
    ("tile_const", _patch_tile_constants),
    ("combine_axis", _patch_combine_axis),
    ("cube_options", _patch_cube_pass_options),
)


def patch_impl_source(src: str, cfg: dict[str, Any], spec: KernelInputs) -> str:
    """Materialize implicit options, then patch every enabled callsite.

    Multiple Cube/Vector/loop/stitch/nbuffer calls are independent levers.
    Unsuffixed knob names broadcast to every callsite of that class (baseline
    configs). Suffixed names (``cube_kL1@0``) override one call. A knob that
    is absent from ``cfg`` or set to IMPL_VALUE keeps the impl's argument; on
    a materialized call that means "no call" (``pass``). So patching the
    impl-anchored baseline reproduces the impl. Call arity is never changed.
    An enabled site with zero matches after materialize still refuses.
    """
    sites = spec.patch_sites
    out = materialize_implicit_options(
        src,
        spec,
        insert_runtime=(
            _any_requested(cfg, "stitch_function_max_num")
            or _any_requested(cfg, "device_sched_mode")
            or _any_requested(cfg, "valid_shape_optimize")
        ),
        insert_nbuffer=_any_requested(cfg, "vec_nbuffer"),
    )
    resolve_idents = getattr(spec, "resolve_identifiers", True)
    consts = _module_int_constants(out) if resolve_idents else {}
    if sites.get("cube"):
        out = _apply_cube_sites(out, cfg, resolve_idents, consts)
    if sites.get("vec"):
        out = _apply_vec_sites(out, cfg, spec, resolve_idents, consts)
    if sites.get("loop_unroll"):
        out = _apply_loop_unroll(out, cfg)
    if sites.get("stitch") or sites.get("device_sched") or sites.get("valid_shape"):
        out = _apply_runtime_options(out, cfg, sites)
    if sites.get("vec_nbuffer"):
        out = _apply_vec_nbuffer(out, cfg)
    for site, patch in _TAIL_PATCHES:
        if sites.get(site):
            out = patch(out, cfg)
    return out
