# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regular expressions and bracket/call-span scanners for kernel source text."""

from __future__ import annotations

import bisect
import math
import re

from ...source_patterns import inert_spans


# --------------------------------------------------------------------------- #
# Source patching for option literals.
# Each matching option-setting call is an independent lever.
# --------------------------------------------------------------------------- #
_MISSING = object()


_JIT_PREFIX_RE = r"@pypto\.frontend\.jit\("


_CUBE_SETTER_RE = r"pypto\.set_cube_tile_shapes\("


_VEC_SETTER_RE = r"pypto\.set_vec_tile_shapes\("


_CUBE_CONSUMER_RE = r"pypto\.(?:matmul|batch_matmul)\("


_VEC_BOUNDARY_RE = r"pypto\.(?:reshape|view|squeeze|unsqueeze)\("


_NBUFFER_LITERAL = '{"vec_nbuffer_setting": {-2: 1, -1: 1}}'


_VNB_RE = re.compile(r'("vec_nbuffer_setting"\s*:\s*\{\s*-2\s*:\s*1\s*,\s*-1\s*:\s*)' r'(\d+)' r'(\s*\})')


_KWARG_RE = {
    "runtime_options": re.compile(r"(?:^|[,(\s])runtime_options\s*="),
    "pass_options": re.compile(r"(?:^|[,(\s])pass_options\s*="),
}


# --------------------------------------------------------------------------- #
# Tile-shape literal resolution.
#
# A tile-shape argument is either an integer literal or an identifier bound
# to a module-level integer constant (e.g. ``VEC_M = 16`` used as
# ``pypto.set_vec_tile_shapes(VEC_M, VEC_N)``). Identifiers are resolved to
# their numeric values and become patchable literals; the call arity is
# preserved on rewrite (the signatures are variadic -- adding or removing a
# dim would change which dim each value applies to). Tokens that cannot be
# resolved keep the call unparseable (refuse, same as before).
# --------------------------------------------------------------------------- #
_TILE_ARG = r"(?:\d+|[A-Za-z_]\w*)"


_MODULE_INT_CONST_RE = re.compile(r"^([A-Za-z_]\w*)\s*=\s*(\d+)\s*(?:#.*)?$", re.MULTILINE)


def _module_int_constants(src: str) -> dict[str, int]:
    """Map simple module-level integer constants (``NAME = 16``) to values.

    Only unindented plain-integer assignments (an optional trailing comment is
    tolerated) are captured: no expressions, no annotations, no function
    locals. Generated kernels conventionally hoist tile constants to module
    scope (``M_TILE = 64``, ``VEC_M = 16``); anything else stays unresolvable.
    """
    return {m.group(1): int(m.group(2)) for m in _MODULE_INT_CONST_RE.finditer(src)}


def _is_ident_token(token: str) -> bool:
    """True for a non-digit identifier tile argument (``VEC_M``, not ``16``)."""
    if not token or token.isdigit():
        return False
    return bool(re.fullmatch(r"[A-Za-z_]\w*", token))


def _outer_call_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep only calls not nested inside another span in ``spans``.

    ``pypto.reshape(pypto.view(...), shape)`` yields both a reshape span and a
    view span; inserting after the inner view lands on a continuation line and
    produces an IndentationError.
    """
    outer: list[tuple[int, int]] = []
    for start, end in spans:
        nested = False
        for other_start, other_end in spans:
            if other_start == start and other_end == end:
                continue
            if other_start <= start and end <= other_end:
                nested = True
                break
        if not nested:
            outer.append((start, end))
    return outer


def _is_inert(pos: int, inert: tuple[tuple[int, int], ...]) -> bool:
    """Whether character offset ``pos`` lies inside a comment or a string literal."""
    i = bisect.bisect_right(inert, (pos, math.inf)) - 1
    return i >= 0 and inert[i][0] <= pos < inert[i][1]


def _call_spans(src: str, prefix_re: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans for each executable ``prefix(...)`` call (paren-matched).

    A match inside a comment or a string literal is not a call and is skipped.
    """
    spans: list[tuple[int, int]] = []
    inert = inert_spans(src)
    for m in re.finditer(prefix_re, src):
        if inert and _is_inert(m.start(), inert):
            continue
        paren = m.end() - 1
        if paren < 0 or src[paren] != "(":
            continue
        end = _match_brackets(src, paren, "(", ")")
        if end is None:
            continue
        spans.append((m.start(), end))
    return spans


def _match_brackets(src: str, open_pos: int, opener: str, closer: str) -> int | None:
    """Return exclusive end index of the matched bracket pair, or None."""
    depth = 0
    for j in range(open_pos, len(src)):
        ch = src[j]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return j + 1
    return None


def _runtime_options_dict_spans(src: str) -> list[tuple[int, int]]:
    """Brace span of each ``runtime_options`` dict literal on a ``@jit`` decorator."""
    spans: list[tuple[int, int]] = []
    for start, end in _call_spans(src, _JIT_PREFIX_RE):
        body = src[start:end]
        m = re.search(r"runtime_options\s*=\s*\{", body)
        if not m:
            continue
        brace = start + m.end() - 1
        close = _match_brackets(src, brace, "{", "}")
        if close is None:
            continue
        spans.append((brace, close))
    return spans


def _split_top_level(text: str) -> list[str]:
    """Split ``text`` on commas at bracket depth 0; empty trailing part dropped."""
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts
