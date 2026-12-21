# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kernel source regions: scopes, the ``@jit`` function, tile constants and option-site counts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from ...kernel import SCOPE_OPEN_RE, TILE_CONST_RE, KernelInputs
from ...search_space import IMPL_VALUE, site_knob
from .tokens import (
    _CUBE_CONSUMER_RE,
    _CUBE_SETTER_RE,
    _MISSING,
    _VEC_SETTER_RE,
    _VNB_RE,
    _call_spans,
    _match_brackets,
    _module_int_constants,
    _runtime_options_dict_spans,
    _split_top_level,
)


# --------------------------------------------------------------------------- #
# Option level 4 covers these sites: sg_set_scope regions, the cache policy,
# valid_shape and the *_TILE constants. Vector tiles around pypto.transpose
# are handled with the vec materialization below.
# --------------------------------------------------------------------------- #
_SCOPE_CLOSE_RE = re.compile(r"pypto\.set_pass_options\(\s*sg_set_scope\s*=\s*-1\s*\)")


_CACHE_POLICY_MARK = "# config-search: cache policy"


_SCOPE_REMOVED = "pass  # config-search: scope removed"


def scope_regions(src: str) -> list[tuple[tuple[int, int], tuple[int, int] | None]]:
    """``(opener span, closer span or None)`` of each removable ``sg_set_scope`` region.

    An opener is ``pypto.set_pass_options(sg_set_scope=N)`` with ``N >= 0`` as
    its only argument; its closer is the first ``sg_set_scope=-1`` call after
    it and before the next opener.
    """
    openers = [(m.start(), m.end()) for m in SCOPE_OPEN_RE.finditer(src)]
    closers = [(m.start(), m.end()) for m in _SCOPE_CLOSE_RE.finditer(src)]
    out: list[tuple[tuple[int, int], tuple[int, int] | None]] = []
    for i, op in enumerate(openers):
        limit = openers[i + 1][0] if i + 1 < len(openers) else len(src)
        close = next((c for c in closers if op[1] <= c[0] < limit), None)
        out.append((op, close))
    return out


def _jit_function(src: str) -> "ast.FunctionDef | None":
    """The first ``@pypto.frontend.jit`` function of ``src`` (None if unparsable)."""
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in node.decorator_list):
            return node
    return None


def jit_tensor_params(src: str) -> list[str]:
    """Names of the jit function's ``pypto.Tensor``-annotated parameters.

    When no parameter is annotated, every positional parameter counts.
    """
    import ast

    fn = _jit_function(src)
    if fn is None:
        return []
    args = list(fn.args.args)
    annotated = [a for a in args if a.annotation is not None]
    if not annotated:
        return [a.arg for a in args]
    return [a.arg for a in annotated if ast.unparse(a.annotation).startswith("pypto.Tensor")]


def _jit_body_insert(src: str) -> tuple[int, str] | None:
    """Insertion offset and indent before the jit body's first statement.

    A leading docstring stays first: the insertion goes after it.
    """
    import ast

    fn = _jit_function(src)
    if fn is None or not fn.body:
        return None
    first = fn.body[0]
    line_no = first.lineno
    if (
        isinstance(first, ast.Expr)
        and isinstance(getattr(first, "value", None), ast.Constant)
        and isinstance(first.value.value, str)
    ):
        if len(fn.body) < 2:
            return None
        line_no = fn.body[1].lineno
    lines = src.splitlines(keepends=True)
    offset = sum(len(x) for x in lines[: line_no - 1])
    indent = re.match(r"[ \t]*", lines[line_no - 1]).group(0)
    return offset, indent


def _cache_policy_call_re(name: str) -> "re.Pattern[str]":
    """Regex matching the ``set_cache_policy(NONE_CACHEABLE)`` line of tensor ``name``."""
    return re.compile(
        rf"^[ \t]*{re.escape(name)}\.set_cache_policy\(\s*pypto\.CachePolicy\." rf"NONE_CACHEABLE\b[^\n]*\n?",
        re.MULTILINE,
    )


def tile_constants(src: str) -> list[tuple[str, int, tuple[int, int]]]:
    """``(name, value, value span)`` of each module-level ``*_TILE`` constant."""
    return [(m.group(1), int(m.group(2)), m.span(2)) for m in TILE_CONST_RE.finditer(src)]


def _jit_annotation_dims(src: str) -> set[int]:
    """Integer literals of the jit parameters' ``pypto.Tensor`` annotations."""
    import ast

    dims: set[int] = set()
    fn = _jit_function(src)
    if fn is not None:
        for a in fn.args.args:
            if a.annotation is not None:
                dims.update(int(x) for x in re.findall(r"\b\d+\b", ast.unparse(a.annotation)))
    return dims


def _make_inputs_dims(test_src: str, spec: KernelInputs | None) -> set[int]:
    """Integers inside the test file's ``make_inputs`` function."""
    import ast

    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        tree = None
    dims: set[int] = set()
    for node in ast.walk(tree) if tree is not None else ():
        if isinstance(node, ast.FunctionDef) and node.name == getattr(spec, "make_inputs_name", "make_inputs"):
            dims.update(
                n.value
                for n in ast.walk(node)
                if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool)
            )
    return dims


def kernel_dimensions(src: str, spec: KernelInputs | None = None) -> list[int]:
    """Dimension sizes for the level-4 tile grids.

    Module integer constants and the integer literals of the jit parameters'
    ``pypto.Tensor`` annotations in the impl, plus the integers in the test
    file's ``make_inputs`` function and module constants (frozen benchmark
    shapes). The caller keeps the multiples of 16.
    """
    dims: set[int] = set(_module_int_constants(src).values())
    dims.update(_jit_annotation_dims(src))
    test_path = getattr(spec, "test_path", None) if spec is not None else None
    if test_path is not None and Path(test_path).is_file():
        test_src = Path(test_path).read_text(encoding="utf-8")
        dims.update(_module_int_constants(test_src).values())
        dims.update(_make_inputs_dims(test_src, spec))
    return sorted(d for d in dims if d > 0)


def count_option_setting_sites(src: str) -> dict[str, int]:
    """Count each option-setting API in ``src``. Independent of patch_sites."""
    return {
        "cube": len(_call_spans(src, _CUBE_SETTER_RE)),
        "vec": len(_call_spans(src, _VEC_SETTER_RE)),
        "loop_unroll": len(_call_spans(src, r"pypto\.loop(?:_unroll)?\(")),
        "stitch": len(_runtime_options_dict_spans(src)),
        "device_sched": len(_runtime_options_dict_spans(src)),
        "vec_nbuffer": len(list(_VNB_RE.finditer(src))),
        "scope": len(scope_regions(src)),
        "cache_policy": len(jit_tensor_params(src)),
        "valid_shape": len(_runtime_options_dict_spans(src)),
        "tile_const": len(tile_constants(src)),
        "vec_full_row": len(_call_spans(src, _VEC_SETTER_RE)),
        "combine_axis": 1 if _jit_function(src) is not None else 0,
        "cube_options": (1 if _jit_function(src) is not None and re.search(_CUBE_CONSUMER_RE, src) else 0),
    }


def _cfg_site_value(
    cfg: dict[str, Any],
    base: str,
    index: int,
    n_sites: int,
    default: Any = _MISSING,
) -> Any:
    """Value for callsite ``index``: suffixed key, else unsuffixed broadcast."""
    key = site_knob(base, index, n_sites)
    if key in cfg:
        return cfg[key]
    if base in cfg:
        return cfg[base]
    return default


def _replace_spans(src: str, spans: list[tuple[int, int]], new_texts: list[str | None]) -> str:
    """Replace each span of ``src`` by its new text (None keeps the span)."""
    out = src
    for (start, end), new in reversed(list(zip(spans, new_texts))):
        if new is None:
            continue
        out = out[:start] + new + out[end:]
    return out


_UNROLL_ASSIGN_RE = r"unroll_list\s*=\s*(?:\[[^\]]*\]|None|[A-Za-z_][\w.]*)"


def _loop_unroll_value(text: str) -> Any:
    """``unroll_list`` written on one loop call: list, None, or IMPL_VALUE.

    Absent and ``None`` both mean the compiler default (None). A name or
    expression is not a grid value, so it is IMPL_VALUE (kept as written).
    """
    m = re.search(r"unroll_list\s*=\s*", text)
    if not m:
        return None
    rest = text[m.end():]
    if rest.startswith("["):
        close = _match_brackets(rest, 0, "[", "]")
        if close is not None:
            elems = _split_top_level(rest[1:close - 1])
            if all(re.fullmatch(r"\d+", e) for e in elems):
                return [int(e) for e in elems]
        return IMPL_VALUE
    if re.match(r"None\b", rest):
        return None
    return IMPL_VALUE


def _runtime_option_values(dict_text: str) -> dict[str, Any]:
    """Literal int values of stitch / device_sched / valid_shape_optimize in one runtime_options dict.

    Absent keys are None. A non-literal value is IMPL_VALUE.
    """
    out: dict[str, Any] = {}
    for key in ("stitch_function_max_num", "device_sched_mode", "valid_shape_optimize"):
        m = re.search(rf"['\"]{re.escape(key)}['\"]\s*:\s*([^,}}]+)", dict_text)
        if not m:
            out[key] = None
            continue
        tok = m.group(1).strip()
        if re.fullmatch(r"-?\d+", tok):
            out[key] = int(tok)
        elif tok == "None":
            out[key] = None
        else:
            out[key] = IMPL_VALUE
    return out


def _rewrite_loop_call(text: str, ul: Any) -> str:
    """Set ``unroll_list`` or strip it when ``ul`` is None (compiler default)."""
    assign = re.search(_UNROLL_ASSIGN_RE, text, flags=re.DOTALL)
    if ul is None:
        if not assign:
            return text
        prefix = text[: assign.start()].rstrip()
        if prefix.endswith(","):
            prefix = prefix[:-1].rstrip()
        return prefix + text[assign.end():]
    ul_str = f"unroll_list={repr(ul)}"
    if assign:
        return text[: assign.start()] + ul_str + text[assign.end():]
    if not text.endswith(")"):
        raise RuntimeError("loop unroll patch failed: malformed call span")
    return text[:-1] + f", {ul_str})"
