# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Parse and format ``set_cube_tile_shapes`` / ``set_vec_tile_shapes`` call arguments."""

from __future__ import annotations

import re
from typing import Any
from ...kernel import KernelInputs
from ...search_space import IMPL_VALUE, site_knob
from .tokens import (
    _CUBE_SETTER_RE,
    _MISSING,
    _TILE_ARG,
    _VEC_SETTER_RE,
    _call_spans,
    _is_ident_token,
    _match_brackets,
    _split_top_level,
)


# --------------------------------------------------------------------------- #
# Callsite argument model (impl-anchored baseline).
#
# Every option-setting call is read argument by argument. An argument is
# either an int (literal, or a module constant when identifiers resolve) or
# an opaque token (function-local name, expression). A knob value of
# IMPL_VALUE -- or a knob absent from the config -- keeps the impl's token,
# so patching the baseline config reproduces the impl. Calls inserted by
# materialization carry _MATERIALIZED_MARK; for them IMPL_VALUE means "no
# call" and the patcher writes ``pass``.
# --------------------------------------------------------------------------- #
_MATERIALIZED_MARK = "# config-search: materialized"


_KWARG_TEXT_RE = re.compile(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", re.DOTALL)


_VEC_AXIS_POSITIONS: dict[int, dict[str, int]] = {
    1: {"vec_n": 0},
    2: {"vec_m": 0, "vec_n": 1},
}


_VEC_AXIS_POSITIONS_3PLUS = {"vec_batch": 0, "vec_m": 1, "vec_n": 2}


VEC_AXES: tuple[str, ...] = ("vec_batch", "vec_m", "vec_n")


_CUBE_AXIS_SLOTS: dict[str, tuple[str, int]] = {
    "cube_mL0": ("m", 0),
    "cube_mL1": ("m", 1),
    "cube_kL0": ("k", 0),
    "cube_kL1": ("k", 1),
    "cube_nL0": ("n", 0),
    "cube_nL1": ("n", 1),
}


def _call_arg_texts(call_text: str) -> list[str] | None:
    """Top-level argument texts of one ``name(...)`` call, or None."""
    paren = call_text.find("(")
    if paren < 0:
        return None
    end = _match_brackets(call_text, paren, "(", ")")
    if end is None:
        return None
    return _split_top_level(call_text[paren + 1:end - 1])


def _span_is_materialized(src: str, end: int) -> bool:
    """True when the call ending at ``end`` was inserted by materialization."""
    nl = src.find("\n", end)
    return _MATERIALIZED_MARK in src[end:(len(src) if nl < 0 else nl)]


def _token_int(token: str, const_map: dict[str, int] | None) -> int | None:
    """Int value of one argument token: literal or module constant, else None."""
    tok = token.strip()
    if re.fullmatch(r"\d+", tok):
        return int(tok)
    if re.fullmatch(r"[A-Za-z_]\w*", tok):
        return (const_map or {}).get(tok)
    return None


def _vec_site(text: str) -> tuple[list[str], dict[str, int]] | None:
    """``(tokens, axis -> position)`` of one ``set_vec_tile_shapes`` call.

    Arity is the number of arguments and is never changed by a patch. None
    when the arguments cannot be addressed one by one (``*shape``, keywords).
    """
    args = _call_arg_texts(text)
    if not args:
        return None
    if any(a.startswith("*") or _KWARG_TEXT_RE.match(a) for a in args):
        return None
    axes = _VEC_AXIS_POSITIONS_3PLUS if len(args) >= 3 else _VEC_AXIS_POSITIONS[len(args)]
    return list(args), dict(axes)


def _cube_site(text: str) -> dict[str, Any] | None:
    """Positional/keyword argument model of one ``set_cube_tile_shapes`` call.

    ``lists[i]`` holds the element tokens of positional list argument ``i``
    (m, k, n) or None when that argument is not a literal list.
    """
    args = _call_arg_texts(text)
    if args is None:
        return None
    positional: list[str] = []
    keywords: list[tuple[str, str]] = []
    for a in args:
        if a.startswith("*"):
            return None
        m = _KWARG_TEXT_RE.match(a)
        if m:
            keywords.append((m.group(1), m.group(2).strip()))
        else:
            positional.append(a)
    if len(positional) < 3:
        return None
    lists: list[list[str] | None] = []
    for a in positional[:3]:
        if a.startswith("[") and a.endswith("]"):
            lists.append(_split_top_level(a[1:-1]))
        else:
            lists.append(None)
    return {"positional": positional, "keywords": keywords, "lists": lists}


def _cube_slot_token(site: dict[str, Any], axis: str) -> str | None:
    """Text of the Cube tile element for ``axis`` in a parsed call, or None when it is not a literal slot."""
    name, idx = _CUBE_AXIS_SLOTS[axis]
    elems = site["lists"]["mkn".index(name)]
    if elems is None or idx >= len(elems):
        return None
    return elems[idx]


def _cube_split_token(site: dict[str, Any]) -> str | None:
    """Text of the ``enable_split_k`` argument of a parsed Cube call, or None when absent."""
    for name, val in site["keywords"]:
        if name == "enable_split_k":
            return val
    if len(site["positional"]) >= 4:
        return site["positional"][3]
    return None


def _format_cube_site(site: dict[str, Any]) -> str:
    """Render a parsed Cube call back to source text."""
    pos = list(site["positional"])
    for i, elems in enumerate(site["lists"]):
        if elems is not None:
            pos[i] = "[" + ", ".join(elems) + "]"
    kws = [f"{k}={v}" for k, v in site["keywords"]]
    return "pypto.set_cube_tile_shapes(" + ", ".join(pos + kws) + ")"


def _set_cube_split(site: dict[str, Any], value: bool) -> None:
    """Set ``enable_split_k`` on a parsed Cube call in place."""
    text = "True" if value else "False"
    for i, (name, _val) in enumerate(site["keywords"]):
        if name == "enable_split_k":
            site["keywords"][i] = (name, text)
            return
    if len(site["positional"]) >= 4:
        site["positional"][3] = text
    elif value:
        site["keywords"].append(("enable_split_k", text))


def _requested(v: Any) -> bool:
    """A config value that asks for an explicit literal (not 'keep impl')."""
    if v is _MISSING or v is None:
        return False
    return not (isinstance(v, str) and v == IMPL_VALUE)


def _boundary_rank(call_text: str) -> int | None:
    """Rank of the tensor a reshape/view produces, when its shape is a literal list."""
    name = re.match(r"pypto\.(\w+)", call_text)
    args = _call_arg_texts(call_text)
    if not name or not args:
        return None
    shape: str | None = None
    for a in args:
        m = _KWARG_TEXT_RE.match(a)
        if m and m.group(1) == "shape":
            shape = m.group(2).strip()
    positional = [a for a in args if not _KWARG_TEXT_RE.match(a)]
    if shape is None and name.group(1) in ("reshape", "view") and len(positional) >= 2:
        shape = positional[1]
    if shape is None or not (shape.startswith("[") and shape.endswith("]")):
        return None
    return len(_split_top_level(shape[1:-1])) or None


def _vec_template_for_rank(template: str, rank: int | None) -> str:
    """Re-shape a cloned/default vec setter so its arity equals ``rank``.

    Tile rank must match the tensor rank of the ops that follow; keep the
    trailing dims and pad leading dims with 1.
    """
    site = _vec_site(template)
    if rank is None or site is None or len(site[0]) == rank:
        return template
    toks = site[0]
    toks = toks[-rank:] if len(toks) > rank else ["1"] * (rank - len(toks)) + toks
    return "pypto.set_vec_tile_shapes(" + ", ".join(toks) + ")"


_CUBE_CALL_RE = re.compile(
    rf"pypto\.set_cube_tile_shapes\s*\(\s*"
    rf"\[({_TILE_ARG})\s*,\s*({_TILE_ARG})\]\s*,\s*"
    rf"\[({_TILE_ARG})\s*,\s*({_TILE_ARG})(?:\s*,\s*({_TILE_ARG}))?\]\s*,\s*"
    rf"\[({_TILE_ARG})\s*,\s*({_TILE_ARG})\]"
    r"((?:\s*,\s*enable_split_k\s*=\s*(?:True|False))?)"
    r"\s*\)"
)


_VEC_CALL_RE = re.compile(
    rf"pypto\.set_vec_tile_shapes\s*\(\s*" rf"({_TILE_ARG})" r"((?:\s*,\s*" + _TILE_ARG + r")*)" r"\s*\)"
)


_CUBE_AXIS_GROUPS: tuple[tuple[int, str], ...] = (
    (1, "cube_mL0"),
    (2, "cube_mL1"),
    (3, "cube_kL0"),
    (4, "cube_kL1"),
    (6, "cube_nL0"),
    (7, "cube_nL1"),
)


def _cube_raw_tokens(text: str) -> dict[str, str] | None:
    """Raw argument tokens for one ``set_cube_tile_shapes`` call."""
    m = _CUBE_CALL_RE.search(text)
    if not m:
        return None
    out = {name: (m.group(g) or "").strip() for g, name in _CUBE_AXIS_GROUPS}
    extra = m.group(5)
    out["_k_extra"] = extra.strip() if extra else ""
    out["_split"] = m.group(8) or ""
    return out


def _vec_raw_tokens(text: str) -> list[str] | None:
    """Raw argument tokens for one ``set_vec_tile_shapes`` call."""
    m = _VEC_CALL_RE.search(text)
    if not m:
        return None
    tokens = [m.group(1)] + re.findall(_TILE_ARG, m.group(2) or "")
    tokens = [t.strip() for t in tokens if t]
    if len(tokens) < 2:
        return None
    return tokens


def _cube_ident_pins(src: str) -> list[str]:
    """Cube knobs whose tile argument is an identifier."""
    pins: list[str] = []
    spans = _call_spans(src, _CUBE_SETTER_RE)
    n = len(spans)
    for i, (start, end) in enumerate(spans):
        raw = _cube_raw_tokens(src[start:end])
        if not raw:
            continue
        for _, axis in _CUBE_AXIS_GROUPS:
            if _is_ident_token(raw.get(axis, "")):
                pins.append(site_knob(axis, i, n))
    return pins


def _vec_ident_pins(src: str) -> list[str]:
    """Vector knobs whose tile argument is an identifier."""
    pins: list[str] = []
    spans = _call_spans(src, _VEC_SETTER_RE)
    n = len(spans)
    for i, (start, end) in enumerate(spans):
        toks = _vec_raw_tokens(src[start:end])
        if not toks:
            continue
        if len(toks) >= 3:
            mapping = (
                ("vec_batch", toks[0]),
                ("vec_m", toks[1]),
                ("vec_n", toks[2]),
            )
        else:
            mapping = (("vec_m", toks[0]), ("vec_n", toks[1]))
        for axis, tok in mapping:
            if _is_ident_token(tok):
                pins.append(site_knob(axis, i, n))
    return pins


def identifier_bound_knobs(src: str, spec: KernelInputs) -> list[str]:
    """Callsite knobs whose tile argument is an identifier, not a literal."""
    pins: list[str] = []
    if spec.patch_sites.get("cube"):
        pins.extend(_cube_ident_pins(src))
    if spec.patch_sites.get("vec"):
        pins.extend(_vec_ident_pins(src))
    return pins


def _format_cube_call(
    m_l0: Any,
    m_l1: Any,
    k_l0: Any,
    k_l1: Any,
    n_l0: Any,
    n_l1: Any,
    split_k: Any,
    k_triple: tuple[int, int, int] | None,
) -> str:
    """Format a ``set_cube_tile_shapes`` call from its tile values."""
    if k_triple is not None and _MISSING in (k_l0, k_l1):
        k_part = f"[{k_triple[0]}, {k_triple[1]}, {k_triple[2]}]"
    else:
        k_part = f"[{k_l0}, {k_l1}]"
    sk = ", enable_split_k=True" if split_k else ""
    return f"pypto.set_cube_tile_shapes([{m_l0}, {m_l1}], " f"{k_part}, [{n_l0}, {n_l1}]{sk})"
