# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Values of every patch site as written in the impl, and the feasibility context."""

from __future__ import annotations

import re
from typing import Any
from ...feasibility import DEFAULT_MAX_UNROLL_PRODUCT, CubeSite, FeasibilityContext, LoopSite
from ...kernel import KernelInputs
from ...search_space import IMPL_VALUE, site_knob
from .tokens import (
    _CUBE_CONSUMER_RE,
    _CUBE_SETTER_RE,
    _VEC_SETTER_RE,
    _VNB_RE,
    _call_spans,
    _module_int_constants,
    _runtime_options_dict_spans,
)
from .regions import (
    _cache_policy_call_re,
    _loop_unroll_value,
    _runtime_option_values,
    jit_tensor_params,
    scope_regions,
    tile_constants,
)
from .callsites import (
    VEC_AXES,
    _CUBE_AXIS_SLOTS,
    _KWARG_TEXT_RE,
    _call_arg_texts,
    _cube_site,
    _cube_slot_token,
    _cube_split_token,
    _span_is_materialized,
    _token_int,
    _vec_site,
)
from .patch_sites import _vec_full_rows


def _tok_value(tok: str, consts: dict[str, int]) -> Any:
    """Integer value of an argument token, or IMPL_VALUE when it is an expression."""
    v = _token_int(tok, consts)
    return v if v is not None else IMPL_VALUE


def _cube_split_value(site: dict[str, Any]) -> Any:
    """Impl value of ``enable_split_k``: False when absent, the literal, else IMPL_VALUE."""
    tok = _cube_split_token(site)
    if tok is None:
        return False
    if tok.strip() in ("True", "False"):
        return tok.strip() == "True"
    return IMPL_VALUE


def _cube_call_values(
    site: dict[str, Any] | None,
    inserted: bool,
    i: int,
    n: int,
    consts: dict[str, int],
    values: dict[str, Any],
    dead: list[str],
) -> None:
    """Record the knob values (or dead knobs) of one Cube call."""
    for axis in _CUBE_AXIS_SLOTS:
        key = site_knob(axis, i, n)
        tok = _cube_slot_token(site, axis) if site is not None else None
        if tok is None:
            dead.append(key)
        else:
            values[key] = IMPL_VALUE if inserted else _tok_value(tok, consts)
    key = site_knob("enable_split_k", i, n)
    if site is None:
        dead.append(key)
    elif inserted:
        values[key] = IMPL_VALUE
    else:
        values[key] = _cube_split_value(site)


def _cube_values(materialized: str, consts: dict[str, int], values: dict[str, Any], dead: list[str]) -> None:
    """Record the knob values of every Cube call."""
    spans = _call_spans(materialized, _CUBE_SETTER_RE)
    n = len(spans)
    for i, (start, end) in enumerate(spans):
        site = _cube_site(materialized[start:end])
        inserted = _span_is_materialized(materialized, end)
        _cube_call_values(site, inserted, i, n, consts, values, dead)


def _vec_values(materialized: str, consts: dict[str, int], values: dict[str, Any], dead: list[str]) -> None:
    """Record the knob values of every Vector call."""
    spans = _call_spans(materialized, _VEC_SETTER_RE)
    n = len(spans)
    for i, (start, end) in enumerate(spans):
        site = _vec_site(materialized[start:end])
        inserted = _span_is_materialized(materialized, end)
        for axis in VEC_AXES:
            key = site_knob(axis, i, n)
            if site is None or axis not in site[1]:
                dead.append(key)
                continue
            tok = site[0][site[1][axis]]
            values[key] = IMPL_VALUE if inserted else _tok_value(tok, consts)


def _loop_unroll_values(materialized: str, values: dict[str, Any]) -> None:
    """Record the ``unroll_list`` of every loop call."""
    spans = _call_spans(materialized, r"pypto\.loop(?:_unroll)?\(")
    n = len(spans)
    for i, (start, end) in enumerate(spans):
        values[site_knob("unroll_list", i, n)] = _loop_unroll_value(materialized[start:end])


def _runtime_option_site_values(materialized: str, sites: dict[str, Any], values: dict[str, Any]) -> None:
    """Record the stitch / device-scheduler / valid-shape entries of every ``runtime_options`` dict."""
    spans = _runtime_options_dict_spans(materialized)
    n = len(spans)
    for i, (start, end) in enumerate(spans):
        current = _runtime_option_values(materialized[start:end])
        for site, key in (
            ("stitch", "stitch_function_max_num"),
            ("device_sched", "device_sched_mode"),
            ("valid_shape", "valid_shape_optimize"),
        ):
            if sites.get(site):
                values[site_knob(key, i, n)] = current[key]


def _vec_nbuffer_values(materialized: str, original: str | None, values: dict[str, Any]) -> None:
    """Record the value of every ``vec_nbuffer_setting`` literal (None when only materialization added it)."""
    matches = list(_VNB_RE.finditer(materialized))
    n = len(matches)
    inserted = original is not None and not _VNB_RE.search(original)
    for i, m in enumerate(matches):
        values[site_knob("vec_nbuffer", i, n)] = None if inserted else int(m.group(2))


def _cache_policy_values(materialized: str, values: dict[str, Any]) -> None:
    """Record the cache policy each jit tensor parameter keeps (None unless the impl sets one)."""
    params = jit_tensor_params(materialized)
    n = len(params)
    for i, name in enumerate(params):
        values[site_knob("cache_policy", i, n)] = (
            "NONE_CACHEABLE" if _cache_policy_call_re(name).search(materialized) else None
        )


def _tile_const_values(materialized: str, values: dict[str, Any]) -> None:
    """Record the value each tile constant keeps."""
    consts = tile_constants(materialized)
    n = len(consts)
    for i, (_name, value, _span) in enumerate(consts):
        values[site_knob("tile_const", i, n)] = value


def _kept_site_values(materialized: str, sites: dict[str, Any], values: dict[str, Any]) -> None:
    """Record the scope regions, cache policies, and tile constants in the implementation."""
    # Option level 4: a scope region is kept, a tensor keeps its cache policy
    # (none unless the impl sets one), a tile constant keeps its value.
    if sites.get("scope"):
        n = len(scope_regions(materialized))
        for i in range(n):
            values[site_knob("scope_region", i, n)] = True
    if sites.get("cache_policy"):
        _cache_policy_values(materialized, values)
    if sites.get("tile_const"):
        _tile_const_values(materialized, values)


def _vec_full_row_values(
    materialized: str, spec: KernelInputs, values: dict[str, Any], dead: list[str]
) -> None:
    """Record ``vec_full_row`` where the traced row is longer than the call's last argument."""
    # A knob only where the traced row is longer than the call's last
    # argument (a literal or module constant; otherwise no knob).
    spans = _call_spans(materialized, _VEC_SETTER_RE)
    n = len(spans)
    rows = _vec_full_rows(materialized, spec) if n else {}
    int_consts = _module_int_constants(materialized)
    for i, (start, end) in enumerate(spans):
        key = site_knob("vec_full_row", i, n)
        site = _vec_site(materialized[start:end])
        row = rows.get(i)
        last = _token_int(site[0][-1], int_consts) if site is not None else None
        if row and last is not None and int(row) > last:
            values[key] = None
        else:
            dead.append(key)


def impl_callsite_values(
    materialized: str,
    spec: KernelInputs,
    *,
    resolve_idents: bool = True,
    original: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Per-callsite knob values that reproduce the impl, and dead knobs.

    ``materialized`` is :func:`materialize_implicit_options` output for
    ``spec.patch_sites``; keys use the same callsite naming as the resolved
    space (``cube_kL1@2``, unsuffixed when a site has one call). Values:

    * a literal (or, with ``resolve_idents``, a module constant) -> that int;
    * a function-local name / expression -> IMPL_VALUE (kept as written);
    * a call inserted by materialization -> IMPL_VALUE ("no call");
    * ``unroll_list`` / runtime options -> the literal, None when absent;
    * ``vec_nbuffer`` -> the literal, None when only materialization added it.

    The second item lists knobs whose callsite has no such argument (e.g.
    ``vec_batch`` of a 2-arg vec call, or a non-literal Cube list): they are
    not searchable and must be dropped from the space.
    """
    sites = spec.patch_sites
    consts = _module_int_constants(materialized) if resolve_idents else {}
    values: dict[str, Any] = {}
    dead: list[str] = []
    if sites.get("cube"):
        _cube_values(materialized, consts, values, dead)
    if sites.get("vec"):
        _vec_values(materialized, consts, values, dead)
    if sites.get("loop_unroll"):
        _loop_unroll_values(materialized, values)
    if sites.get("stitch") or sites.get("device_sched") or sites.get("valid_shape"):
        _runtime_option_site_values(materialized, sites, values)
    if sites.get("vec_nbuffer"):
        _vec_nbuffer_values(materialized, original, values)
    _kept_site_values(materialized, sites, values)
    if sites.get("vec_full_row"):
        _vec_full_row_values(materialized, spec, values, dead)
    if sites.get("combine_axis"):
        values["combine_axis"] = None
    if sites.get("cube_options"):
        values["cube_l1_reuse"] = None
        values["cube_nbuffer"] = None
    return values, dead


_DTYPE_TOKEN_RE = re.compile(r"^pypto\.(?:DataType\.)?DT_([A-Z0-9_]+)$")


def _matmul_out_dtype(call_text: str) -> str | None:
    """Literal output dtype of a ``pypto.matmul`` call (``"FP32"``, ``"BF16"``)."""
    args = _call_arg_texts(call_text)
    if not args:
        return None
    positional: list[str] = []
    token = None
    for a in args:
        m = _KWARG_TEXT_RE.match(a)
        if m:
            if m.group(1) == "out_dtype":
                token = m.group(2).strip()
        else:
            positional.append(a.strip())
    if token is None and len(positional) >= 3:
        token = positional[2]
    m = _DTYPE_TOKEN_RE.match(token or "")
    return m.group(1) if m else None


def _impl_split(site: dict[str, Any]) -> bool | None:
    """Literal ``enable_split_k`` of a Cube call (False when absent, None for an expression)."""
    split_tok = _cube_split_token(site)
    if split_tok is None:
        return False
    if split_tok.strip() == "True":
        return True
    if split_tok.strip() == "False":
        return False
    return None


def _cube_site_facts(
    materialized: str,
    site: dict[str, Any],
    i: int,
    spans: list[tuple[int, int]],
    consumers: list[tuple[int, int]],
    consts: dict[str, int],
) -> CubeSite:
    """Static facts of the Cube call ``i`` (the pre-compile check input)."""
    end = spans[i][1]
    impl = {
        axis: (_token_int(tok, consts) if tok is not None else None)
        for axis in _CUBE_AXIS_SLOTS
        for tok in (_cube_slot_token(site, axis),)
    }
    k_elems = site["lists"][1]
    has_k_l1b = k_elems is not None and len(k_elems) >= 3
    k_l1b = _token_int(k_elems[2], consts) if has_k_l1b else None
    next_setter = spans[i + 1][0] if i + 1 < len(spans) else len(materialized)
    consumer = next(((cs, ce) for cs, ce in consumers if end <= cs < next_setter), None)
    out_dtype = _matmul_out_dtype(materialized[consumer[0]:consumer[1]]) if consumer is not None else None
    return CubeSite(
        index=i,
        n_sites=len(spans),
        impl=impl,
        inserted=_span_is_materialized(materialized, end),
        has_k_l1b=has_k_l1b,
        k_l1b=k_l1b,
        out_dtype=out_dtype,
        impl_split=_impl_split(site),
    )


def _cube_sites(materialized: str, consts: dict[str, int]) -> list[CubeSite]:
    """Static facts of every Cube call whose arguments are addressable."""
    spans = _call_spans(materialized, _CUBE_SETTER_RE)
    consumers = _call_spans(materialized, _CUBE_CONSUMER_RE)
    cube: list[CubeSite] = []
    for i, (start, end) in enumerate(spans):
        site = _cube_site(materialized[start:end])
        if site is None:
            continue
        cube.append(_cube_site_facts(materialized, site, i, spans, consumers, consts))
    return cube


def feasibility_context(
    materialized: str,
    spec: KernelInputs,
    *,
    max_unroll_product: int = DEFAULT_MAX_UNROLL_PRODUCT,
    resolve_idents: bool = True,
) -> FeasibilityContext:
    """Static facts the pre-compile feasibility check needs (see feasibility.py).

    Callsite indexing matches :func:`impl_callsite_values`: Cube setters and
    ``pypto.loop`` calls in materialized-source order.
    """
    sites = spec.patch_sites
    consts = _module_int_constants(materialized) if resolve_idents else {}
    cube = _cube_sites(materialized, consts) if sites.get("cube") else []
    loops: list[LoopSite] = []
    if sites.get("loop_unroll"):
        spans = _call_spans(materialized, r"pypto\.loop(?:_unroll)?\(")
        n = len(spans)
        for i, (start, end) in enumerate(spans):
            loops.append(LoopSite(index=i, n_sites=n, impl=_loop_unroll_value(materialized[start:end])))
    return FeasibilityContext(cube=cube, loops=loops, max_unroll_product=int(max_unroll_product))


def _rewrite_runtime_options_dict(dict_text: str, updates: dict[str, Any]) -> str:
    """Drop the keys in ``updates`` from a ``runtime_options`` dict text and append the non-None ones."""
    inner = dict_text[1:-1] if dict_text.startswith("{") and dict_text.endswith("}") else dict_text
    for key in updates:
        inner = re.sub(
            rf",?\s*['\"]{re.escape(key)}['\"]\s*:\s*[^,}}]+",
            "",
            inner,
        )
    inner = inner.strip()
    if inner.endswith(","):
        inner = inner[:-1].rstrip()
    extras: list[str] = []
    for key, val in updates.items():
        if val is None:
            continue
        extras.append(f'"{key}": {int(val)}')
    if extras:
        extra = ", ".join(extras)
        inner = f"{inner}, {extra}" if inner else extra
    return "{" + inner + "}"
