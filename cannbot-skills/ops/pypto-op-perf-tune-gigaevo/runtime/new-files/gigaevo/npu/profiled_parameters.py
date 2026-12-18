# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Spend the first few mutations on independent profiler-guided compute edits.
"""

from __future__ import annotations

import ast
from typing import Any


def _is_jit_function(node: ast.AST) -> bool:
    return isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)) and any(
        (
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Attribute)
            and decorator.func.attr == "jit"
        )
        or (isinstance(decorator, ast.Attribute) and decorator.attr == "jit")
        or (isinstance(decorator, ast.Name) and decorator.id == "jit")
        for decorator in node.decorator_list
    )


def _body_calls(function) -> list:
    """Every call a function's body makes, in the order its syntax tree gives them.
    """
    calls = []
    for statement in function.body:
        pending = [statement]
        while pending:
            node = pending.pop(0)
            pending.extend(ast.iter_child_nodes(node))
            if isinstance(node, ast.Call):
                calls.append(node)
    return calls


def _replace_span(code: str, node: ast.AST, value: Any) -> str:
    """The source with the span of ``node`` replaced by ``value``, written as a literal.
    """
    if any(not hasattr(node, name) for name in ("lineno", "col_offset", "end_lineno", "end_col_offset")):
        raise ValueError("source span unavailable")
    data = code.encode("utf-8")
    lines = data.splitlines(keepends=True)
    start = sum(map(len, lines[: node.lineno - 1])) + node.col_offset
    end = sum(map(len, lines[: node.end_lineno - 1])) + node.end_col_offset
    return (data[:start] + repr(value).encode("utf-8") + data[end:]).decode("utf-8")


_NOT_A_LITERAL = object()  # an expression that stands for no literal


def _literal(node: ast.AST) -> Any:
    """The literal an expression stands for, or ``_NOT_A_LITERAL`` when it stands for none.
    """
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return _NOT_A_LITERAL


def _assigned_name(statement: ast.stmt) -> ast.Name | None:
    """The one name a plain assignment binds, or None for any other statement.
    """
    if not isinstance(statement, ast.Assign):
        return None
    target, *others = statement.targets or [None]
    if not others and isinstance(target, ast.Name):
        return target
    return None


def _top_level_literals(code: str) -> dict[str, Any]:
    values = {}
    for statement in ast.parse(code).body:
        target = _assigned_name(statement)
        if target is None:
            continue
        value = _literal(statement.value)
        if value is not _NOT_A_LITERAL and isinstance(value, (int, float, bool, str, list, tuple)):
            values[target.id] = value
    return values


def _loaded_names(nodes: list) -> set[str]:
    """The names these nodes read.
    """
    names: set[str] = set()
    for node in nodes:
        for child in ast.walk(node):
            if not isinstance(child, ast.Name):
                continue
            if isinstance(child.ctx, ast.Load):
                names.add(child.id)
    return names


def _annotations(arguments: ast.arguments) -> list:
    """The annotation nodes among the parameters of a signature, those absent aside.
    """
    parameters = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
    return [parameter.annotation for parameter in parameters if parameter.annotation is not None]


def _pypto_compute_constants(code: str) -> set[str]:
    """Named integer knobs used by a JIT body but not by the input contract.
    """
    tree = ast.parse(code)
    constants = _top_level_literals(code)
    loads = _loaded_names

    body_uses: set[str] = set()
    other_uses: set[str] = set()
    for statement in tree.body:
        if _is_jit_function(statement):
            body_uses.update(loads(statement.body))
            other_uses.update(loads(statement.decorator_list))
            other_uses.update(loads(_annotations(statement.args)))
            if statement.returns is not None:
                other_uses.update(loads([statement.returns]))
        elif isinstance(statement, ast.Assign) and any(
            target.id in constants for target in statement.targets if isinstance(target, ast.Name)
        ):
            other_uses.update(loads([statement.value]))
        elif isinstance(statement, ast.Assert):
            continue  # Module-level assertions validate candidate values.
        else:
            other_uses.update(loads([statement]))
    return set(constants) & body_uses - other_uses
