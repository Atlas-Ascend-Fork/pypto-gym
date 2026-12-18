# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Conservative lexical links from existing parameter literals to source operations.

These links establish where a parameter is applied, not its performance effect.
In particular, an in-core vector tile is not proof of inter-core partitioning.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from gigaevo.npu.profiled_parameters import _body_calls, _is_jit_function

# The settings that are tiles: the parameters of the one are not active around a call of the other's engine.
_TILE_SETTINGS = {"set_cube_tile_shapes", "set_vec_tile_shapes"}


def _call_name(call: ast.Call) -> str:
    """The name of a ``pypto.<name>(...)`` call, or ``""`` for any other call.
    """
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "pypto":
        return call.func.attr
    return ""


def _operation_ids(tree: ast.AST) -> dict[int, str]:
    """Id of each call a kernel makes -> ``<kernel>:<index of the call among the kernel's calls>``.
    """
    ids = {}
    for function in tree.body:
        if _is_jit_function(function):
            for index, call in enumerate(_body_calls(function)):
                ids[id(call)] = f"{function.name}:{index}"
    return ids


def _loop_kind(key: str) -> str:
    """What a parameter of a loop's header is: an unroll count, or else a tile of the loop.
    """
    lowered = key.lower()
    if "unroll_list" in lowered or lowered.endswith("_unroll"):
        return "loop_unroll"
    return "loop_tile"


def _setting_kind(name: str) -> str:
    """What a ``pypto.set_*`` call sets: a vector tile, a cube tile, or a configuration.
    """
    if name == "set_vec_tile_shapes":
        return "vector_tile"
    if name == "set_cube_tile_shapes":
        return "cube_tile"
    return "configuration"


def _loop_name(calls: list, statement) -> str:
    """The name the loop's ``pypto.loop(...)`` call declares, else ``loop@`` the line of the loop.
    """
    for call in calls:
        for keyword in call.keywords:
            if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                return keyword.value.value
    return f"loop@{statement.lineno}"


class _Binder:
    """Collects the bindings of one source: for each parameter its kind, and every operation that uses it.

    The kernels are walked statement by statement, keeping the settings and the loops in force at each one.
    """

    def __init__(self, source: str):
        from gigaevo.npu.parameter_mutation import _parameter_nodes

        tree, nodes, values = _parameter_nodes(source)
        self.tree = tree
        self.items = {
            key: {"value": values[key], "kind": "unknown", "source_lines": [], "uses": []}
            for key in nodes
        }
        self.literal_keys = {id(node): key for key, node in nodes.items()}
        self.operation_ids = _operation_ids(tree)

    def collect(self) -> None:
        """Walk every kernel of the source from its top level.
        """
        for statement in self.tree.body:
            if _is_jit_function(statement):
                self.walk(statement.body, {}, set(), [])

    def walk(self, statements, configs: dict, loop_keys: set, loops: list) -> None:
        """Walk statements under ``configs`` (setting -> its parameters) and inside ``loop_keys`` and ``loops``.
        """
        configs = {key: set(value) for key, value in configs.items()}
        for statement in statements:
            if isinstance(statement, (ast.For, ast.AsyncFor)):
                self._loop(statement, configs, loop_keys, loops)
            elif isinstance(statement, (ast.If, ast.With)):
                self.walk(statement.body, configs, loop_keys, loops)
                self.walk(getattr(statement, "orelse", []), configs, loop_keys, loops)
            else:
                self._simple(statement, configs, loop_keys, loops)

    def _referenced(self, node) -> set:
        """The parameters named inside a node.
        """
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in self.items}

    def _literals(self, node) -> set:
        """The parameters whose literal nodes are inside a node.
        """
        return {self.literal_keys[id(n)] for n in ast.walk(node) if id(n) in self.literal_keys}

    def _note(self, keys, kind, call, operation, loops) -> None:
        """Record that each of ``keys`` is used by ``call``.
        """
        for key in keys:
            item = self.items[key]
            if item["kind"] == "unknown":
                item["kind"] = kind
            item["source_lines"].append(call.lineno)
            item["uses"].append(
                {
                    "line": call.lineno,
                    "operation": operation,
                    "operation_id": self.operation_ids[id(call)],
                    "loops": list(loops),
                }
            )

    def _loop(self, statement, configs, loop_keys, loops) -> None:
        """A loop: the parameters of its header are loop tiles or unroll counts, and its body is walked in it.
        """
        calls = [c for c in ast.walk(statement.iter) if isinstance(c, ast.Call) and _call_name(c) == "loop"]
        keys = self._referenced(statement.iter)
        for call in calls:
            keys.update(self._literals(call))
        for key in keys:
            self.items[key]["kind"] = _loop_kind(key)
        name = _loop_name(calls, statement)
        self.walk(statement.body, configs, loop_keys | keys, loops + [str(name)])
        self.walk(statement.orelse, configs, loop_keys, loops)

    def _simple(self, statement, configs, loop_keys, loops) -> None:
        """Any other statement: its ``pypto`` calls are settings, or uses of the parameters in force.
        """
        calls = sorted(
            (c for c in ast.walk(statement) if isinstance(c, ast.Call) and _call_name(c)),
            key=lambda c: (c.lineno, c.col_offset),
        )
        for call in calls:
            name = _call_name(call)
            if name.startswith("set_"):
                self._setting(call, name, configs)
            else:
                self._use(call, name, configs, loop_keys, loops)

    def _setting(self, call, name, configs) -> None:
        """A ``pypto.set_*`` call: its parameters take the kind of what it sets, and are in force from here on.
        """
        keys = self._referenced(call) | self._literals(call)
        kind = _setting_kind(name)
        for key in keys:
            self.items[key]["kind"] = kind
        configs[name] = keys

    def _use(self, call, name, configs, loop_keys, loops) -> None:
        """A compute call: it uses the parameters in force around it, and those named in it.
        """
        # Cube tiles do not directly govern Vector operations and vice versa.
        tile_call = "set_cube_tile_shapes" if name == "matmul" else "set_vec_tile_shapes"
        active = configs.get(tile_call, set()) | loop_keys | self._referenced(call)
        for setting, keys in configs.items():
            if setting not in _TILE_SETTINGS:
                active |= keys
        self._note(active, "numeric", call, name, loops)


def source_parameter_bindings(source: str) -> dict[str, dict[str, Any]]:
    """Each parameter of ``source`` with its value, its kind, the source lines that use it and those uses.
    """
    binder = _Binder(source)
    binder.collect()
    for item in binder.items.values():
        item["source_lines"] = sorted(set(item["source_lines"]))
    return binder.items


def _is_candidate_path(path: str, explicit) -> bool:
    """Whether a source path is the candidate's: the one the leaf names, else a ``candidate.py`` or ``rewrite.py``.
    """
    if explicit:
        return path == explicit
    return Path(path).name in {"candidate.py", "rewrite.py"}


def candidate_annotations(leaf: dict) -> dict:
    """Never interpret a library line number as a line in the candidate.
    """
    explicit = leaf.get("candidate_source_file")
    return {path: rows for path, rows in leaf.get("source_lines", {}).items() if _is_candidate_path(path, explicit)}


def _annotated_rows(leaf: dict) -> list:
    """A leaf's annotation rows over every source path, each with its path.
    """
    pairs = []
    for path, rows in leaf.get("source_lines", {}).items():
        for row in rows:
            pairs.append((path, row))
    return pairs


def _numbered(row) -> bool:
    """Whether an annotation row carries a line number: a sequence that begins with a number.
    """
    return isinstance(row, (list, tuple)) and bool(row) and isinstance(row[0], (int, float))


def leaf_source_lines(leaf: dict) -> set[int]:
    """The candidate's lines a leaf's annotations name.
    """
    lines = set()
    for rows in candidate_annotations(leaf).values():
        for row in rows:
            if _numbered(row):
                lines.add(int(row[0]))
    return lines


def leaf_source_signature(leaf: dict) -> list[str]:
    """Source line plus opcode, independent of capture paths and unroll counts.

    One source reduction may compile into PAIRSUM and ROWSUM/MULS leaves on
    the same line. Line/AST IDs alone cannot distinguish those siblings.
    """
    candidate = candidate_annotations(leaf)
    signatures = set()
    for path, row in _annotated_rows(leaf):
        if _numbered(row) and len(row) > 1:
            prefix = "" if path in candidate else path + ":"
            signatures.add(f"{prefix}{int(row[0])}:{row[1]}")
    return sorted(signatures)


def _used_on_lines(bindings: dict, lines: set) -> tuple[list, list]:
    """Over the uses on ``lines``: the sorted names of the loops they sit in, and the sorted ids of their
    operations.
    """
    loops, operations = set(), set()
    for item in bindings.values():
        for use in item["uses"]:
            if use["line"] in lines:
                loops.update(use["loops"])
                operations.add(use["operation_id"])
    return sorted(loops), sorted(operations)


def bind_leaf(leaf: dict, bindings: dict) -> dict:
    """What a leaf is bound to: the parameters used on its candidate lines, the loops and operations there, and
    its source signature.
    """
    lines = leaf_source_lines(leaf)
    affected = {
        name: item["kind"]
        for name, item in bindings.items()
        if lines.intersection(item["source_lines"])
    }
    loops, operations = _used_on_lines(bindings, lines)
    return {
        "affected_parameters": affected,
        "source_loop_names": loops,
        "source_line_numbers": sorted(lines),
        "source_operation_ids": operations,
        "source_signature": leaf_source_signature(leaf),
        "binding_note": (
            "Candidate-unit lexical association, not proof of "
            "compiled influence; producer annotations may propagate."
        ),
    }
