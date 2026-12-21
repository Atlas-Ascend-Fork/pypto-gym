# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Patches for the option-level-4 sites (scope, cache policy, combine axis, Cube pass options, ...)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from ...kernel import KernelInputs
from ...full_row import vec_site_rows
from ...search_space import IMPL_VALUE
from ..util import _read_optional
from .tokens import _JIT_PREFIX_RE, _MISSING, _VEC_SETTER_RE, _call_spans, _match_brackets
from .regions import (
    _CACHE_POLICY_MARK,
    _SCOPE_REMOVED,
    _cache_policy_call_re,
    _cfg_site_value,
    _jit_body_insert,
    _replace_spans,
    jit_tensor_params,
    scope_regions,
    tile_constants,
)
from .callsites import _requested
from .materialize import _append_jit_kwarg, _has_kwarg, _jit_inner_bounds


def _vec_full_rows(text: str, spec: KernelInputs) -> dict[int, int]:
    """Vector setter index -> row length its tile covers (config_search.full_row)."""
    lines = [text.count("\n", 0, start) + 1 for start, _end in _call_spans(text, _VEC_SETTER_RE)]
    return vec_site_rows(text, lines, _read_optional(Path(spec.test_path)), _read_optional(Path(spec.golden_path)))


_COMBINE_AXIS_MARK = "# config-search: combine_axis"


_CUBE_PASS_OPTIONS = (("cube_l1_reuse", "cube_l1_reuse_setting"), ("cube_nbuffer", "cube_nbuffer_setting"))


def _patch_combine_axis(src: str, cfg: dict[str, Any]) -> str:
    """``combine_axis = True`` adds ``set_operation_options(combine_axis=True)`` atop the jit body."""
    if _cfg_site_value(cfg, "combine_axis", 0, 1) is not True:
        return src
    loc = _jit_body_insert(src)
    if loc is None:
        raise RuntimeError("combine_axis patch failed: no @jit function body")
    pos, indent = loc
    line = f"{indent}pypto.experimental.set_operation_options(combine_axis=True)" f"  {_COMBINE_AXIS_MARK}\n"
    return src[:pos] + line + src[pos:]


def _cube_pass_option_adds(cfg: dict[str, Any]) -> list[str]:
    """The ``"cube_*_setting": {-1: v}`` entries that ``cfg`` requests."""
    adds = []
    for knob, key in _CUBE_PASS_OPTIONS:
        v = _cfg_site_value(cfg, knob, 0, 1)
        if _requested(v) and not isinstance(v, bool) and int(v) > 0:
            adds.append(f'"{key}": {{-1: {int(v)}}}')
    return adds


def _extend_pass_options(text: str, adds: list[str]) -> str:
    """Append ``adds`` to the ``pass_options`` dict literal inside the jit decorator ``text``."""
    m = re.search(r"pass_options\s*=\s*\{", text)
    brace = m.end() - 1 if m else None
    close = _match_brackets(text, brace, "{", "}") if brace is not None else None
    if close is None:
        raise RuntimeError("cube pass-option patch failed: pass_options is not a dict literal")
    body = text[brace + 1:close - 1]
    for _knob, key in _CUBE_PASS_OPTIONS:
        if f'"{key}"' in body and any(a.startswith(f'"{key}"') for a in adds):
            raise RuntimeError(f"cube pass-option patch: the impl already sets {key}")
    stripped = body.strip()
    sep = "" if not stripped else (" " if stripped.endswith(",") else ", ")
    return text[: brace + 1] + body.rstrip() + sep + ", ".join(adds) + text[close - 1:]


def _patch_cube_pass_options(src: str, cfg: dict[str, Any]) -> str:
    """Add the ``cube_*_setting`` pass_options entry, keyed by -1, for ``cube_l1_reuse`` and ``cube_nbuffer``."""
    adds = _cube_pass_option_adds(cfg)
    if not adds:
        return src
    spans = _call_spans(src, _JIT_PREFIX_RE)
    if not spans:
        raise RuntimeError("cube pass-option patch failed: no @pypto.frontend.jit(...)")
    start, end = spans[0]
    text = src[start:end]
    bounds = _jit_inner_bounds(text)
    inner = text[bounds[0]:bounds[1]] if bounds else ""
    if _has_kwarg(inner, "pass_options"):
        text = _extend_pass_options(text, adds)
    else:
        text = _append_jit_kwarg(text, "pass_options={" + ", ".join(adds) + "}")
    return src[:start] + text + src[end:]


def _patch_scope_regions(src: str, cfg: dict[str, Any]) -> str:
    """``scope_region@i = False`` replaces region i's opener and closer with ``pass``."""
    regions = scope_regions(src)
    n = len(regions)
    edits: list[tuple[int, int]] = []
    for i, (opener, closer) in enumerate(regions):
        if _cfg_site_value(cfg, "scope_region", i, n) is False:
            edits.append(opener)
            if closer is not None:
                edits.append(closer)
    edits.sort()
    return _replace_spans(src, edits, [_SCOPE_REMOVED] * len(edits))


def _patch_cache_policy(src: str, cfg: dict[str, Any]) -> str:
    """Set (``"NONE_CACHEABLE"``) or drop (``None``) each tensor's cache policy call.

    New calls go at the top of the jit body, one line per tensor, in
    parameter order; a knob absent from ``cfg`` / IMPL_VALUE keeps the impl.
    """
    params = jit_tensor_params(src)
    n = len(params)
    add: list[str] = []
    for i, name in enumerate(params):
        want = _cfg_site_value(cfg, "cache_policy", i, n)
        if want is _MISSING or (isinstance(want, str) and want == IMPL_VALUE):
            continue
        call_re = _cache_policy_call_re(name)
        has = call_re.search(src) is not None
        if want == "NONE_CACHEABLE" and not has:
            add.append(name)
        elif want is None and has:
            src = call_re.sub("", src, count=1)
    if add:
        loc = _jit_body_insert(src)
        if loc is None:
            raise RuntimeError("cache policy patch failed: no @jit function body")
        pos, indent = loc
        lines = "".join(
            f"{indent}{name}.set_cache_policy(pypto.CachePolicy.NONE_CACHEABLE, True)" f"  {_CACHE_POLICY_MARK}\n"
            for name in add
        )
        src = src[:pos] + lines + src[pos:]
    return src


def _patch_tile_constants(src: str, cfg: dict[str, Any]) -> str:
    """``tile_const@i = v`` rewrites the value of the i-th ``*_TILE`` constant."""
    consts = tile_constants(src)
    n = len(consts)
    spans: list[tuple[int, int]] = []
    texts: list[str | None] = []
    for i, (_name, value, span) in enumerate(consts):
        v = _cfg_site_value(cfg, "tile_const", i, n)
        spans.append(span)
        texts.append(str(int(v)) if _requested(v) and int(v) != value else None)
    return _replace_spans(src, spans, texts)
