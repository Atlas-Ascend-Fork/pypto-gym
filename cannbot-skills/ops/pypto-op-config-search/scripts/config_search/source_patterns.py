# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Source patterns of an impl that the call-site scanner does not read as written.

The scanner finds option setters and the operations they apply to by their spelling,
``pypto.<name>(``, in source order. Two patterns break that reading, and ``check`` reports
them instead of searching a space that does not match the kernel:

* **Aliased imports** (``import pypto as p``, ``from pypto import matmul``): the calls are
  not spelled ``pypto.<name>(``, so their sites would be missed. Reported as an error.
* **A setter inside a conditional branch with no operation after it in that branch**
  (``if flag: pypto.set_cube_tile_shapes(...)`` followed by an unconditional
  ``pypto.matmul``): the scanner takes it as that operation's own setter, but it does not
  run when the branch is skipped. Reported as a warning; the search still runs. An
  ``if`` / ``else`` that ends with a setter on both paths is not reported.

Call text inside comments and string literals is not executed and is not a site:
:func:`inert_spans` finds that text, ``tune_task.patching.tokens._call_spans`` skips matches
inside it, and :func:`blank_inert` gives the scanners that use plain regular expressions a
view of the source with that text blanked.
"""

from __future__ import annotations

__all__ = ["alias_errors", "blank_inert", "conditional_setter_warnings", "inert_spans"]

import ast
import functools
import io
import tokenize

SETTER_NAMES = frozenset({"set_cube_tile_shapes", "set_vec_tile_shapes"})
# Names the scanner looks for after ``pypto.``; importing one of them directly hides its calls.
SCANNED_NAMES = SETTER_NAMES | frozenset(
    {
        "matmul",
        "batch_matmul",
        "reshape",
        "view",
        "squeeze",
        "unsqueeze",
        "transpose",
        "loop",
        "loop_unroll",
        "set_pass_options",
        "frontend",
    }
)
_BRANCHING = (ast.If, ast.Try, ast.Match) if hasattr(ast, "Match") else (ast.If, ast.Try)


# Token types whose text is not executed: comments, string literals, and the literal parts
# of f-strings (Python 3.12+; the expressions inside the braces stay code).
_INERT_TOKENS = frozenset(
    t for t in (tokenize.COMMENT, tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", None)) if t is not None
)


@functools.lru_cache(maxsize=256)
def inert_spans(src: str) -> tuple[tuple[int, int], ...]:
    """Return the ``(start, end)`` character spans of the comments and string literals of ``src``.

    Text there is not executed: ``# pypto.set_cube_tile_shapes(...)`` in a comment or a
    docstring example is not a call site. A source that does not tokenize (a patch in
    progress) has no inert spans, so every match counts as before.
    """
    starts = [0]
    for line in src.split("\n"):  # the tokenizer's line numbers: "\n" only, not form feeds
        starts.append(starts[-1] + len(line) + 1)
    spans: list[tuple[int, int]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in _INERT_TOKENS:
                spans.append((starts[tok.start[0] - 1] + tok.start[1], starts[tok.end[0] - 1] + tok.end[1]))
    except (tokenize.TokenError, SyntaxError, IndexError):  # IndentationError is a SyntaxError
        return ()
    return tuple(spans)


@functools.lru_cache(maxsize=256)
def blank_inert(src: str) -> str:
    """Return ``src`` with comments and string literals replaced by spaces, offsets and lines kept.

    For scanners that search the source with plain regular expressions for call text
    (``pypto.matmul(``, ``pypto.set_vec_tile_shapes(``, ...): what they find in this view
    is executable, and a match's position is its position in ``src``.
    """
    chars = list(src)
    for start, end in inert_spans(src):
        for i in range(start, min(end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _import_error(node: ast.AST) -> str | None:
    """Return the error text when ``node`` is an import that hides ``pypto`` calls, else None."""
    if isinstance(node, ast.Import):
        aliases = [a.asname for a in node.names if a.name == "pypto" and a.asname not in (None, "pypto")]
        if aliases:
            return (
                f"impl line {node.lineno}: 'import pypto as {aliases[0]}' is not supported; the scanner "
                f"reads calls spelled 'pypto.<name>(' (write 'import pypto')"
            )
    if isinstance(node, ast.ImportFrom) and node.module == "pypto" and not node.level:
        hidden = sorted(a.name for a in node.names if a.name in SCANNED_NAMES or a.name == "*")
        if hidden:
            return (
                f"impl line {node.lineno}: 'from pypto import {', '.join(hidden)}' is not supported; the "
                f"scanner reads calls spelled 'pypto.<name>(' (write 'import pypto' and 'pypto.<name>(')"
            )
    return None


def alias_errors(tree: ast.AST) -> list[str]:
    """Return one error per import that hides ``pypto`` calls from the scanner."""
    found = (_import_error(node) for node in ast.walk(tree))
    return [text for text in found if text]


def _pypto_call_name(node: ast.AST) -> str | None:
    """Return ``name`` when ``node`` is the call ``pypto.name(...)``, else None."""
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "pypto":
        return fn.attr
    return None


def _branch_bodies(node: ast.AST) -> list[list[ast.stmt]]:
    """Return the statement lists that ``node`` may skip (a ``try`` body and ``finally`` always start)."""
    if isinstance(node, ast.If):
        return [node.body, node.orelse]
    if isinstance(node, ast.Try):
        return [node.orelse] + [h.body for h in node.handlers]
    return [case.body for case in getattr(node, "cases", [])]


def _covers_every_path(node: ast.AST, dangling: list[list[ast.Call]]) -> bool:
    """Whether an ``if`` / ``else`` sets the tiles on both paths (each branch ends with a setter)."""
    return isinstance(node, ast.If) and bool(node.orelse) and all(dangling)


def _dangling_setters(body: list[ast.stmt]) -> list[ast.Call]:
    """Return the setters of ``body`` that no other ``pypto`` call follows inside ``body``."""
    calls: list[ast.Call] = []
    for stmt in body:
        calls.extend(c for c in ast.walk(stmt) if _pypto_call_name(c))
    calls.sort(key=lambda c: (c.lineno, c.col_offset))
    dangling: list[ast.Call] = []
    for i, call in enumerate(calls):
        if _pypto_call_name(call) not in SETTER_NAMES:
            continue
        if all(_pypto_call_name(later) in SETTER_NAMES for later in calls[i + 1:]):
            dangling.append(call)
    return dangling


def _conditional_setters(tree: ast.AST) -> list[tuple[ast.Call, ast.AST]]:
    """Return ``(setter call, enclosing conditional block)`` pairs, one per dangling setter line."""
    pairs: dict[int, tuple[ast.Call, ast.AST]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, _BRANCHING):
            continue
        dangling = [_dangling_setters(body) for body in _branch_bodies(node)]
        if _covers_every_path(node, dangling):
            continue
        for call in (c for calls in dangling for c in calls):
            pairs.setdefault(call.lineno, (call, node))
    return [pair for _line, pair in sorted(pairs.items(), key=lambda item: item[0])]


def conditional_setter_warnings(tree: ast.AST) -> list[str]:
    """Return one warning per tile setter that runs only in a branch and tiles code after the branch."""
    return [
        f"impl line {call.lineno}: pypto.{_pypto_call_name(call)} runs only inside the conditional "
        f"block at line {node.lineno} and no operation follows it there; the search treats it as the "
        f"setter of the next operation, which keeps the compiler default when the branch is skipped"
        for call, node in _conditional_setters(tree)
    ]
