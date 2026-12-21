# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Make the compiler's implicit options explicit before a candidate is patched."""

from __future__ import annotations

import re
from ...kernel import KernelInputs
from ...search_space import DEFAULT_KNOB_GRIDS
from .tokens import (
    _CUBE_CONSUMER_RE,
    _CUBE_SETTER_RE,
    _JIT_PREFIX_RE,
    _KWARG_RE,
    _NBUFFER_LITERAL,
    _VEC_BOUNDARY_RE,
    _VEC_SETTER_RE,
    _VNB_RE,
    _call_spans,
    _match_brackets,
    _module_int_constants,
    _outer_call_spans,
)
from .regions import _replace_spans
from .callsites import (
    _MATERIALIZED_MARK,
    _boundary_rank,
    _cube_site,
    _cube_split_token,
    _format_cube_call,
    _format_cube_site,
    _token_int,
    _vec_site,
    _vec_template_for_rank,
)


def _line_start(src: str, pos: int) -> int:
    """Index of the start of the line containing ``pos``."""
    nl = src.rfind("\n", 0, pos)
    return 0 if nl < 0 else nl + 1


def _line_indent(src: str, pos: int) -> str:
    """Leading whitespace of the line containing ``pos``."""
    start = _line_start(src, pos)
    m = re.match(r"[ \t]*", src[start:])
    return m.group(0) if m else ""


def _jit_inner_bounds(text: str) -> tuple[int, int] | None:
    """Span of the text inside the call parentheses of a decorator, or None."""
    paren = text.find("(")
    if paren < 0:
        return None
    end = _match_brackets(text, paren, "(", ")")
    if end is None:
        return None
    return paren + 1, end - 1


def _has_kwarg(inner: str, name: str) -> bool:
    """Whether the decorator arguments ``inner`` set the keyword ``name``."""
    cre = _KWARG_RE.get(name)
    if cre is None:
        return False
    return cre.search(inner) is not None


def _append_jit_kwarg(text: str, kwarg: str) -> str:
    """Append the keyword argument ``kwarg`` to a decorator call text."""
    bounds = _jit_inner_bounds(text)
    if bounds is None:
        return text
    inner_start, inner_end = bounds
    inner = text[inner_start:inner_end]
    stripped = inner.strip()
    if not stripped:
        new_inner = kwarg
    elif stripped.endswith(","):
        new_inner = inner.rstrip() + " " + kwarg
    else:
        new_inner = inner.rstrip() + ", " + kwarg
    return text[:inner_start] + new_inner + text[inner_end:]


def _inject_nbuffer_into_pass_options(text: str) -> str:
    """Add the default ``vec_nbuffer_setting`` entry to the ``pass_options`` dict literal in ``text``."""
    m = re.search(r"pass_options\s*=\s*\{", text)
    if not m:
        return text
    brace = m.end() - 1
    close = _match_brackets(text, brace, "{", "}")
    if close is None:
        return text
    body = text[brace + 1:close - 1]
    if "vec_nbuffer_setting" in body:
        return text
    stripped = body.strip()
    insert = '"vec_nbuffer_setting": {-2: 1, -1: 1}'
    if not stripped:
        new_body = insert
    elif stripped.endswith(","):
        new_body = body.rstrip() + " " + insert
    else:
        new_body = body.rstrip() + ", " + insert
    return text[: brace + 1] + new_body + text[close - 1:]


def _default_cube_setter(spec: KernelInputs) -> str:
    """Default Cube setter call text for a kernel without one."""
    fc = spec.fixed_cube or {}
    d = DEFAULT_KNOB_GRIDS
    return _format_cube_call(
        fc.get("mL0", d["cube_mL0"][0]),
        fc.get("mL1", d["cube_mL1"][0]),
        fc.get("kL0", d["cube_kL0"][0]),
        fc.get("kL1", d["cube_kL1"][0]),
        fc.get("nL0", d["cube_nL0"][0]),
        fc.get("nL1", d["cube_nL1"][0]),
        False,
        None,
    )


def _default_vec_setter(spec: KernelInputs) -> str:
    """Default Vector setter call text for a kernel without one."""
    fv = spec.fixed_vec or {}
    d = DEFAULT_KNOB_GRIDS
    batch = fv.get("batch", d["vec_batch"][0])
    vm = fv.get("m", d["vec_m"][0])
    vn = fv.get("n", d["vec_n"][0])
    return f"pypto.set_vec_tile_shapes({batch}, {vm}, {vn})"


def _clone_cube_setter(src: str, span: tuple[int, int], spec: KernelInputs) -> str:
    """Integer-only copy of the nearest Cube setter (a search template).

    The copy is inserted elsewhere, so it must not reference names that may
    be out of scope there: non-constant elements fall back to the default.
    """
    site = _cube_site(src[span[0]:span[1]])
    if site is None or any(lst is None for lst in site["lists"]):
        return _default_cube_setter(spec)
    consts = _module_int_constants(src)
    default = _cube_site(_default_cube_setter(spec))
    for li, elems in enumerate(site["lists"]):
        fill = default["lists"][li] if default else ["128", "128"]
        site["lists"][li] = [
            str(v) if (v := _token_int(t, consts)) is not None else fill[min(j, len(fill) - 1)]
            for j, t in enumerate(elems)
        ]
    split = _cube_split_token(site)
    site["keywords"] = []
    site["positional"] = site["positional"][:3]
    if split is not None and split.strip() == "True":
        site["keywords"].append(("enable_split_k", "True"))
    return _format_cube_site(site)


def _materialize_one_jit(text: str, want_runtime: bool, need_nbuffer: bool) -> str:
    """Add the missing ``runtime_options`` / ``vec_nbuffer_setting`` entries to one ``@jit`` decorator."""
    bounds = _jit_inner_bounds(text)
    inner = text[bounds[0]:bounds[1]] if bounds else ""
    if want_runtime and not _has_kwarg(inner, "runtime_options"):
        text = _append_jit_kwarg(text, "runtime_options={}")
        bounds = _jit_inner_bounds(text)
        inner = text[bounds[0]:bounds[1]] if bounds else inner
    if need_nbuffer and "vec_nbuffer_setting" not in text:
        if _has_kwarg(inner, "pass_options"):
            text = _inject_nbuffer_into_pass_options(text)
        else:
            text = _append_jit_kwarg(text, f"pass_options={_NBUFFER_LITERAL}")
    return text


def _materialize_jit_dicts(
    src: str,
    spec: KernelInputs,
    *,
    insert_runtime: bool = True,
    insert_nbuffer: bool = True,
) -> str:
    """Ensure ``runtime_options`` / ``pass_options`` exist on each ``@jit``.

    The patcher passes ``insert_*=False`` when no config value asks for an
    explicit literal there, so the baseline keeps the impl's decorator.
    """
    sites = spec.patch_sites
    want_runtime = bool(sites.get("stitch") or sites.get("device_sched") or sites.get("valid_shape")) and insert_runtime
    # Insert the nbuffer literal only when no PATCHABLE literal exists. A
    # bare substring check ("vec_nbuffer_setting" in src) false-positives on
    # docstrings / comments that merely mention the knob name (e.g. a
    # baseline header saying "no vec_nbuffer_setting tuning"), which would
    # leave the site with zero patchable literals and abort the study.
    # _VNB_RE is exactly the pattern the patch step can rewrite.
    need_nbuffer = bool(sites.get("vec_nbuffer")) and insert_nbuffer and not _VNB_RE.search(src)
    if not want_runtime and not need_nbuffer:
        return src
    spans = _call_spans(src, _JIT_PREFIX_RE)
    new_texts: list[str | None] = []
    for start, end in spans:
        text = _materialize_one_jit(src[start:end], want_runtime, need_nbuffer)
        new_texts.append(text if text != src[start:end] else None)
    return _replace_spans(src, spans, new_texts)


def _materialize_cube_setters(src: str, spec: KernelInputs) -> str:
    """Give every ``pypto.matmul`` its own immediately preceding Cube setter."""
    consumers = _call_spans(src, _CUBE_CONSUMER_RE)
    if not consumers:
        return src
    inserts: list[tuple[int, str]] = []
    for i, (c_start, _c_end) in enumerate(consumers):
        setters = _call_spans(src, _CUBE_SETTER_RE)
        prev_end = consumers[i - 1][1] if i else 0
        dedicated = [s for s in setters if prev_end <= s[0] < c_start]
        if dedicated:
            continue
        nearest = None
        for s in setters:
            if s[1] <= c_start:
                nearest = s
        setter = _clone_cube_setter(src, nearest, spec) if nearest is not None else _default_cube_setter(spec)
        indent = _line_indent(src, c_start)
        inserts.append((_line_start(src, c_start), f"{indent}{setter}  {_MATERIALIZED_MARK}\n"))
    for pos, text in reversed(inserts):
        src = src[:pos] + text + src[pos:]
    return src


def _first_jit_body_insert(src: str) -> tuple[int, str] | None:
    """Insertion point and indent at the start of the first ``@jit`` function."""
    jits = _call_spans(src, _JIT_PREFIX_RE)
    if not jits:
        return None
    after = jits[0][1]
    rest = src[after:]
    dm = re.search(r"def\s+\w+\s*\(", rest)
    if not dm:
        return None
    paren = after + dm.end() - 1
    sig_end = _match_brackets(src, paren, "(", ")")
    if sig_end is None:
        return None
    colon = src.find(":", sig_end)
    if colon < 0:
        return None
    nl = src.find("\n", colon)
    if nl < 0:
        return None
    insert_at = nl + 1
    indent_m = re.match(r"[ \t]+", src[insert_at:])
    indent = indent_m.group(0) if indent_m else "    "
    return insert_at, indent


def _clone_vec_setter(src: str, span: tuple[int, int], spec: KernelInputs) -> str:
    """Integer-only copy of the nearest Vector setter (a search template).

    Keeps the arity; non-constant arguments (function locals) fall back to
    the default fill so the inserted call is valid in any scope.
    """
    site = _vec_site(src[span[0]:span[1]])
    if site is None:
        return _default_vec_setter(spec)
    toks, axes = site
    consts = _module_int_constants(src)
    fv = spec.fixed_vec or {}
    d = DEFAULT_KNOB_GRIDS
    fill = {
        "vec_batch": fv.get("batch", d["vec_batch"][0]),
        "vec_m": fv.get("m", d["vec_m"][0]),
        "vec_n": fv.get("n", d["vec_n"][0]),
    }
    axis_at = {pos: axis for axis, pos in axes.items()}
    out: list[str] = []
    for i, tok in enumerate(toks):
        v = _token_int(tok, consts)
        out.append(str(v if v is not None else fill.get(axis_at.get(i, ""), 1)))
    return "pypto.set_vec_tile_shapes(" + ", ".join(out) + ")"


def _insert_after_line(src: str, pos: int) -> int:
    """Exclusive index just after the newline following ``pos``."""
    nl = src.find("\n", pos)
    return len(src) if nl < 0 else nl + 1


def _insert_default_vec_setter(src: str, spec: KernelInputs) -> str:
    """Insert one default Vector tile at the first JIT body (``src`` unchanged without a body)."""
    loc = _first_jit_body_insert(src)
    if loc is None:
        return src
    insert_at, indent = loc
    return src[:insert_at] + f"{indent}{_default_vec_setter(spec)}  {_MATERIALIZED_MARK}\n" + src[insert_at:]


def _nearest_before(setters: list[tuple[int, int]], pos: int) -> tuple[int, int] | None:
    """The last setter span that ends at or before ``pos``."""
    nearest = None
    for s in setters:
        if s[1] <= pos:
            nearest = s
    return nearest


def _cloned_vec_setter(src: str, setters: list[tuple[int, int]], pos: int, spec: KernelInputs) -> str:
    """Text of a Vector setter cloned from the nearest earlier one (default fill when none)."""
    nearest = _nearest_before(setters, pos)
    return _clone_vec_setter(src, nearest, spec) if nearest is not None else _default_vec_setter(spec)


def _vec_entry_insert(
    src: str, spec: KernelInputs, setters: list[tuple[int, int]], first_bound: int
) -> tuple[int, str] | None:
    """Insertion of a Vector tile at JIT entry when no setter precedes the first boundary."""
    if any(s[1] <= first_bound for s in setters):
        return None
    loc = _first_jit_body_insert(src)
    if loc is None or loc[0] > first_bound:
        return None
    insert_at, indent = loc
    text = _cloned_vec_setter(src, setters, insert_at, spec)
    return insert_at, f"{indent}{text}  {_MATERIALIZED_MARK}\n"


def _vec_boundary_inserts(
    src: str, spec: KernelInputs, boundaries: list[tuple[int, int]], setters: list[tuple[int, int]]
) -> list[tuple[int, str]]:
    """Insertions of a Vector tile after each reshape/view boundary that has no setter of its own."""
    inserts: list[tuple[int, str]] = []
    for i, (b_start, b_end) in enumerate(boundaries):
        next_start = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(src)
        dedicated = [s for s in setters if b_end <= s[0] < next_start]
        if dedicated:
            continue
        rank = _boundary_rank(src[b_start:b_end])
        text = _vec_template_for_rank(_cloned_vec_setter(src, setters, b_start, spec), rank)
        line = f"{_line_indent(src, b_start)}{text}  {_MATERIALIZED_MARK}\n"
        inserts.append((_insert_after_line(src, b_end), line))
    return inserts


def _materialize_vec_setters(src: str, spec: KernelInputs) -> str:
    """Insert Vector tiles at JIT entry and after each reshape/view boundary."""
    if not getattr(spec, "materialize_vec", True):
        # KernelInputs ``materialize_vec: false`` -- single-lever mode. The
        # impl's own ``set_vec_tile_shapes`` call(s) are the ONLY vec sites:
        # never insert per-view clones (an elementwise kernel with one shared
        # setter does not want per-branch tiles, and the per-callsite knob
        # product would explode). An impl with no setter at all still gets
        # one default inserted at the first JIT body so the site stays
        # patchable instead of refusing.
        if _call_spans(src, _VEC_SETTER_RE):
            return src
        return _insert_default_vec_setter(src, spec)
    boundaries = _outer_call_spans(_call_spans(src, _VEC_BOUNDARY_RE))
    setters = _call_spans(src, _VEC_SETTER_RE)
    if not boundaries:
        if setters:
            return src
        return _insert_default_vec_setter(src, spec)
    inserts: list[tuple[int, str]] = []
    entry = _vec_entry_insert(src, spec, setters, boundaries[0][0])
    if entry is not None:
        inserts.append(entry)
    inserts.extend(_vec_boundary_inserts(src, spec, boundaries, setters))
    for pos, text in reversed(inserts):
        src = src[:pos] + text + src[pos:]
    return src


def materialize_implicit_options(
    src: str,
    spec: KernelInputs,
    *,
    insert_runtime: bool = True,
    insert_nbuffer: bool = True,
) -> str:
    """Turn implicit compiler options into explicit literals the patcher can search.

    Idempotent. Does not change algorithm structure: only inserts option-setting
    calls / decorator dicts gated by ``spec.patch_sites``. Inserted setter
    lines carry ``_MATERIALIZED_MARK``; their baseline value is IMPL_VALUE
    ("no call"), so the materialized baseline is the impl itself.
    """
    sites = spec.patch_sites
    out = _materialize_jit_dicts(src, spec, insert_runtime=insert_runtime, insert_nbuffer=insert_nbuffer)
    if sites.get("cube"):
        out = _materialize_cube_setters(out, spec)
    if sites.get("vec"):
        out = _materialize_vec_setters(out, spec)
        if sites.get("vec_transpose"):
            out = _materialize_transpose_setters(out, spec)
    return out


def _materialize_transpose_setters(src: str, spec: KernelInputs) -> str:
    """Option level 4: a Vector tile just before and just after each ``pypto.transpose``.

    The transpose then gets its own tile and the code after it can get the
    previous one back. Both setters clone the nearest earlier one and are
    marked as materialized,
    so the impl-anchored baseline (no call) is unchanged. Idempotent: a
    transpose whose neighbouring line already sets a Vector tile is skipped.
    """
    spans = _outer_call_spans(_call_spans(src, r"pypto\.transpose\("))
    if not spans:
        return src
    setters = _call_spans(src, _VEC_SETTER_RE)
    inserts: list[tuple[int, str]] = []
    for start, end in spans:
        line_start = _line_start(src, start)
        nearest = None
        for setter in setters:
            if setter[1] <= start:
                nearest = setter
        text = _clone_vec_setter(src, nearest, spec) if nearest is not None else _default_vec_setter(spec)
        line = f"{_line_indent(src, start)}{text}  {_MATERIALIZED_MARK}\n"
        before = src[:line_start].rstrip("\n").rsplit("\n", 1)[-1]
        if "set_vec_tile_shapes(" not in before and line_start not in dict(inserts):
            inserts.append((line_start, line))
        after = _insert_after_line(src, end)
        if "set_vec_tile_shapes(" not in src[after:].split("\n", 1)[0] and after not in dict(inserts):
            inserts.append((after, line))
    for pos, text in sorted(inserts, key=lambda x: x[0], reverse=True):
        src = src[:pos] + text + src[pos:]
    return src
