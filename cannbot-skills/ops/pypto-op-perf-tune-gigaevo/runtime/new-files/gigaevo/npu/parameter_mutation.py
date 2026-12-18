# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Ordinary LLM mutation with an enforced PyPTO parameter-only source contract.
"""

from __future__ import annotations

import ast
from typing import Any

from gigaevo.evolution.mutation.utils import _DocstringRemover
from gigaevo.npu.profiled_parameters import (
    _body_calls,
    _is_jit_function,
    _pypto_compute_constants,
    _replace_span,
)

# What a name of a tunable setting has in it.
PARAMETER_WORDS = (
    "tile",
    "block",
    "chunk",
    "vec_",
    "cube_",
    "unroll",
    "nbuffer",
    "sched",
    "prefetch",
    "reuse",
)
# The ``pypto`` calls whose literal arguments and keywords are parameters.
_SETTING_CALLS = frozenset(
    {
        "set_vec_tile_shapes",
        "set_cube_tile_shapes",
        "set_pass_options",
        "set_runtime_options",
        "set_codegen_options",
    }
)


def _is_literal(node: ast.AST, errors) -> bool:
    """Whether ``ast.literal_eval`` reads ``node``; the errors it raises for what it cannot read are ``errors``.
    """
    try:
        ast.literal_eval(node)
    except errors:
        return False
    return True


def _eligible_by_name(constants: set[str]) -> set[str]:
    """The constants whose names say what they are for: tiles, blocks, unroll counts and the like.
    """
    return {name for name in constants if any(part in name.lower() for part in PARAMETER_WORDS)}


def _assigned_node(statement: ast.Assign, eligible: set[str]) -> dict[str, ast.AST]:
    """The node a top-level assignment gives an eligible name, when it is one assignment to one name.
    """
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return {}
    target = statement.targets[0]
    if isinstance(target, ast.Name) and target.id in eligible:
        return {target.id: statement.value}
    return {}


def _pypto_call_name(call: ast.Call) -> str:
    """The name of a ``pypto.<name>(...)`` call, or ``""`` for any other call.
    """
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "pypto":
        return func.attr
    return ""


def _setting_nodes(prefix: str, call: ast.Call) -> dict[str, ast.AST]:
    """The literal arguments and keywords of a ``pypto.set_*`` call, keyed by their position or name.

    A named constant is left out: it stays structurally fixed here.
    """
    nodes: dict[str, ast.AST] = {}
    errors = (ValueError, TypeError)
    for index, arg in enumerate(call.args):
        if _is_literal(arg, errors):
            nodes[f"{prefix}:arg{index}"] = arg
    for keyword in call.keywords:
        if _is_literal(keyword.value, errors):
            nodes[f"{prefix}:{keyword.arg}"] = keyword.value
    return nodes


def _unroll_nodes(prefix: str, call: ast.Call) -> dict[str, ast.AST]:
    """The literal ``unroll_list`` of a ``pypto.loop(...)`` call, keyed by its name.

    A named unroll list is left out: it is edited through its global.
    """
    errors = (ValueError, TypeError, SyntaxError)
    for keyword in call.keywords:
        if keyword.arg == "unroll_list" and _is_literal(keyword.value, errors):
            return {f"{prefix}:unroll_list": keyword.value}
    return {}


def _kernel_nodes(function) -> dict[str, ast.AST]:
    """The parameter nodes of one kernel: those its ``pypto`` calls set, in the order of the calls.
    """
    nodes: dict[str, ast.AST] = {}
    for index, call in enumerate(_body_calls(function)):
        name = _pypto_call_name(call)
        if not name:
            continue
        prefix = f"{function.name}:{index}:{name}"
        if name in _SETTING_CALLS:
            nodes.update(_setting_nodes(prefix, call))
        if name == "loop":
            nodes.update(_unroll_nodes(prefix, call))
    return nodes


def _parameter_nodes(source: str, eligible: set[str] | None = None):
    """``source``'s syntax tree with its parameters: the name of each and the node of its value, then the values.

    A parameter is a top-level literal of an eligible name, or a literal a kernel's ``pypto`` call sets. With
    no ``eligible`` given, the names are those of :func:`_eligible_by_name` over the compute constants.
    """
    if eligible is None:
        eligible = _eligible_by_name(_pypto_compute_constants(source))
    tree = ast.parse(source)
    nodes: dict[str, ast.AST] = {}
    for statement in tree.body:
        nodes.update(_assigned_node(statement, eligible))
        if _is_jit_function(statement):
            nodes.update(_kernel_nodes(statement))
    values = {key: ast.literal_eval(node) for key, node in nodes.items()}
    return tree, nodes, values


def parameter_values(source: str) -> dict[str, Any]:
    """Expose exactly the existing literals accepted by the source contract.
    """
    return _parameter_nodes(source)[2]


def apply_parameter_values(source: str, values: dict[str, Any]) -> str:
    """Apply named values through the same parameter-only AST contract.
    """
    _, nodes, _ = _parameter_nodes(source)
    if not values.keys() <= nodes.keys():
        raise ValueError("Unknown or frozen parameter")
    edited = source
    for name in sorted(
        values, key=lambda key: (nodes[key].lineno, nodes[key].col_offset), reverse=True
    ):
        edited = _replace_span(edited, nodes[name], values[name])
    return parameter_edit(source, edited)[0]


def parameter_edit(before: str, after: str) -> tuple[str, list[dict[str, Any]]]:
    """Validate the AST and apply only parameter literals to the parent source.

    Preserving the parent's text makes source hashes comparable across runs;
    formatting/comment changes from an LLM do not create false new candidates.
    """
    eligible = set(parameter_values(before))

    def collect(source: str):
        tree, nodes, values = _parameter_nodes(source, eligible)
        ids = {id(node) for node in nodes.values()}

        class Mask(ast.NodeTransformer):
            def visit(self, node):
                if id(node) in ids:
                    return ast.copy_location(
                        ast.Name(id="__parameter__", ctx=ast.Load()), node
                    )
                return super().visit(node)

        masked = _DocstringRemover().visit(Mask().visit(tree))
        return ast.dump(masked, include_attributes=False), nodes, values

    masked_before, nodes, old_values = collect(before)
    masked_after, _, new_values = collect(after)
    if masked_before != masked_after or old_values.keys() != new_values.keys():
        raise ValueError(
            "Candidate changes source outside existing PyPTO parameter literals"
        )
    changes = [
        {"parameter": key, "from": old_values[key], "to": new_values[key]}
        for key in old_values
        if old_values[key] != new_values[key]
    ]
    code = before
    for item in sorted(
        changes,
        key=lambda item: (
            nodes[item["parameter"]].lineno,
            nodes[item["parameter"]].col_offset,
        ),
        reverse=True,
    ):
        code = _replace_span(code, nodes[item["parameter"]], item["to"])
    return code, changes
