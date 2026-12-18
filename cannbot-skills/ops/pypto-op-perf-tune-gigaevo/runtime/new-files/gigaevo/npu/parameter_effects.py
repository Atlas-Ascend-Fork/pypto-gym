# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Static source constraints, not a model of PyPTO compiler partitioning.

Conservative shape propagation supports the existing benchmark kernels. Unknown
operations, dimensions and incompatible broadcasts stay unknown. No code runs.
"""

from __future__ import annotations

import ast
import math
import operator

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}


def _op(node) -> str:
    """The name of a ``pypto.<name>(...)`` call, or ``""`` for anything else.
    """
    if not isinstance(node, ast.Call):
        return ""
    function = node.func
    if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name) and function.value.id == "pypto":
        return function.attr
    return ""


def _value(node, constants: dict):
    """The number, list or name a literal expression gives, or ``None`` when it is no static literal.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_value(item, constants) for item in node.elts]
        return items if all(item is not None for item in items) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = _value(node.operand, constants)
        return -operand if isinstance(operand, (int, float)) else None
    if isinstance(node, ast.BinOp):
        return _binary(node, constants)
    return None


def _binary(node: ast.BinOp, constants: dict):
    """The value of a literal sum, difference, product or floor division; ``None`` for any other operation.
    """
    function = _BINARY.get(type(node.op))
    left, right = _value(node.left, constants), _value(node.right, constants)
    if not function or not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return None
    try:
        return function(left, right)
    except ArithmeticError:
        return None


def _constants(tree: ast.AST) -> dict:
    """The top-level names assigned a literal, each with the value, as far as it can be read.
    """
    constants = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for name in _target_names(statement.targets):
                constants[name] = _value(statement.value, constants)
    return constants


def _target_names(targets) -> list:
    """The plain names among assignment targets.
    """
    return [target.id for target in targets if isinstance(target, ast.Name)]


def _broadcast(shapes: list) -> list | None:
    """The shape the given shapes broadcast to, or ``None`` when they do not.
    """
    if not shapes or any(shape is None for shape in shapes):
        return None
    dimensions = []
    for axis in range(1, max(map(len, shapes)) + 1):
        values = {shape[-axis] for shape in shapes if len(shape) >= axis} - {1}
        if len(values) > 1:
            return None
        dimensions.append(next(iter(values), 1))
    return list(reversed(dimensions))


def _keyword(node, key: str, constants: dict, default):
    """The literal value of a call's keyword ``key``, or ``default`` when the call does not give it.
    """
    for keyword in node.keywords:
        if keyword.arg == key:
            return _value(keyword.value, constants)
    return default


def _reshaped(node, constants: dict) -> list | None:
    """The shape a view or reshape declares, when every dimension of it is a positive literal.
    """
    dimensions = _value(node.args[1], constants)
    if isinstance(dimensions, list) and all(isinstance(d, int) and d > 0 for d in dimensions):
        return dimensions
    return None


def _reduced(node, tensors: dict, constants: dict) -> list | None:
    """The shape after a reduction over one axis, that axis kept as 1 or dropped.
    """
    dims, axis = _shape(node.args[0], tensors, constants), _value(node.args[1], constants)
    if not (dims and isinstance(axis, int) and -len(dims) <= axis < len(dims)):
        return None
    axis %= len(dims)
    keep = _keyword(node, "keepdim", constants, False)
    return dims[:axis] + ([1] if keep else []) + dims[axis + 1:]


def _matmul_shape(node, tensors: dict, constants: dict) -> list | None:
    """The shape of a matmul of two known matrices, or ``None`` when the source does not give it.
    """
    a, b = _shape(node.args[0], tensors, constants), _shape(node.args[1], tensors, constants)
    trans = _keyword(node, "b_trans", constants, False)
    if not (a and b and len(a) == len(b) == 2):
        return None
    if a[-1] != b[-1 if trans else -2]:
        return None
    return [a[0], b[-2 if trans else -1]]


def _call_shape(node, name: str, tensors: dict, constants: dict) -> list | None:
    """The shape of a ``pypto`` call, for the operations whose shape the source gives.
    """
    args = node.args
    if name in {"view", "reshape"} and len(args) > 1:
        return _reshaped(node, constants)
    if name in {"sqrt", "exp", "erf", "sigmoid", "cast"} and args:
        return _shape(args[0], tensors, constants)
    return _operation_shape(node, name, tensors, constants)


def _operation_shape(node, name: str, tensors: dict, constants: dict) -> list | None:
    """The shape of a broadcast operation, a reduction or a matmul; ``None`` for any other call.
    """
    args = node.args
    if name in {"add", "sub", "mul", "div", "maximum", "minimum"}:
        return _broadcast([_shape(arg, tensors, constants) for arg in args[:2]])
    if name in {"sum", "amax", "max"} and len(args) > 1:
        return _reduced(node, tensors, constants)
    if name == "matmul" and len(args) > 1:
        return _matmul_shape(node, tensors, constants)
    return None


def _shape(node, tensors: dict, constants: dict) -> list | None:
    """The shape an expression has by the source: ``[]`` for a scalar, ``[dim, ...]``, or ``None`` when unknown.
    """
    if isinstance(node, ast.Name):
        return tensors.get(node.id, [] if isinstance(constants.get(node.id), (int, float)) else None)
    if isinstance(node, ast.Constant):
        return [] if isinstance(node.value, (int, float)) else None
    if isinstance(node, ast.UnaryOp):
        return _shape(node.operand, tensors, constants)
    if isinstance(node, ast.BinOp):
        scalar = _shape(node.left, tensors, constants) == []
        return [] if scalar and _shape(node.right, tensors, constants) == [] else None
    name = _op(node)
    return _call_shape(node, name, tensors, constants) if name else None


def _names_in(nodes) -> set:
    """The names used anywhere inside these nodes.
    """
    names = set()
    for node in nodes:
        names.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
    return names


def _stored_names(node) -> set:
    """The names assigned anywhere inside a node.
    """
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


class _Constraints:
    """Collects the static constraints of one source: its loops, tile settings and the shapes of its calls.

    Each function that takes tensors is walked statement by statement. Nothing runs, and what cannot be read
    from the source stays unknown.
    """

    def __init__(self, tree: ast.AST):
        self.tree = tree
        self.constants = _constants(tree)
        self.rows: list[dict] = []
        self.loop_iterations: dict = {}

    @staticmethod
    def _describe_matmul(record, dims, inputs, cube_tile) -> None:
        """Add what the source says about a matmul: its cube tile setting and the extent of its operands.

        Cube API ordering is M, K, N. Preserve all hierarchy levels, including separate K values for A/B L1.
        These are source settings, never observed compiled tiles.
        """
        record["cube_tile"] = cube_tile
        record["cube_geometry_status"] = "source_setting_only"
        if cube_tile and len(cube_tile["values"]) == 3:
            record["cube_axes"] = dict(zip(("M", "K", "N"), cube_tile["values"]))
        if dims and inputs[0] and len(inputs[0]) == 2:
            record["matmul_extent_mkn"] = [dims[0], inputs[0][1], dims[1]]
        record["compiled_partition_status"] = "unknown_requires_child_graph"

    def collect(self) -> list[dict]:
        """One record per ``pypto.loop`` and per compute call of every function that takes tensors.
        """
        for function in self.tree.body:
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            tensors = self._inputs(function)
            if tensors:
                self.walk(function.body, tensors)
        return self.rows

    def walk(self, statements, tensors: dict, tile=None, loops=(), cube_tile=None) -> None:
        """Walk statements under the tile and the cube tile in force, inside ``loops`` (their line numbers).
        """
        tensors = dict(tensors)
        for statement in statements:
            if isinstance(statement, ast.For):
                self._loop(statement, tensors, tile, loops, cube_tile)
            elif isinstance(statement, (ast.If, ast.With)):
                self._branch(statement, tensors, tile, loops, cube_tile)
            else:
                tile, cube_tile = self._simple(statement, tensors, tile, loops, cube_tile)

    def _inputs(self, function) -> dict:
        """The declared shape of each tensor argument of a function, or ``None`` where the source does not give it.

        An unresolved input shape must not suppress independently known literal views, tile settings, or loop
        bounds in this function.
        """
        tensors = {}
        for argument in function.args.args:
            annotation = argument.annotation
            if _op(annotation) == "Tensor" and annotation.args:
                dimensions = _value(annotation.args[0], self.constants)
                known = isinstance(dimensions, list) and all(isinstance(d, int) and d > 0 for d in dimensions)
                tensors[argument.arg] = dimensions if known else None
        return tensors

    def _loop(self, statement, tensors, tile, loops, cube_tile) -> None:
        """A for statement: a ``pypto.loop`` head is recorded with its bounds, and the body is walked in it.
        """
        call = statement.iter
        if _op(call) == "loop":
            count = _value(call.args[0], self.constants) if call.args else None
            self.loop_iterations[statement.lineno] = count
            self.rows.append(self._loop_record(call, loops, count))
        self.walk(statement.body, tensors, tile, (*loops, statement.lineno), cube_tile)

    def _loop_record(self, call, loops, count) -> dict:
        """The record of a loop head: its line, the loops around it, its bounds and its options.
        """
        return {
            "line": call.lineno,
            "operation": "loop",
            "loop_lines": list(loops),
            "iterations": count,
            "options": {kw.arg: _value(kw.value, self.constants) for kw in call.keywords},
            "provenance": "static loop bounds; compiler unroll and partition unknown",
        }

    def _branch(self, statement, tensors, tile, loops, cube_tile) -> None:
        """An if or with statement: both of its bodies are walked; what they define stays in them.
        """
        self.walk(statement.body, tensors, tile, loops, cube_tile)
        self.walk(getattr(statement, "orelse", []), tensors, tile, loops, cube_tile)
        # Branch-local definitions are not propagated to later statements.
        for name in _stored_names(statement):
            tensors.pop(name, None)

    def _simple(self, statement, tensors, tile, loops, cube_tile) -> tuple:
        """Any other statement: its ``pypto`` calls are recorded, and the tiles it sets are given back.
        """
        for call in [n for n in ast.walk(statement) if _op(n)]:
            name = _op(call)
            if name == "set_vec_tile_shapes":
                tile = self._vector_tile(call)
            elif name == "set_cube_tile_shapes":
                cube_tile = self._cube_tile(call)
            elif not name.startswith("set_") and name not in {"loop", "assemble"}:
                self.rows.append(self._record(call, name, tensors, tile, loops, cube_tile))
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    tensors[target.id] = _shape(statement.value, tensors, self.constants)
        return tile, cube_tile

    def _vector_tile(self, call) -> dict:
        """A vector tile setting: the values of its arguments and the parameters they came from.
        """
        return {
            "values": [_value(arg, self.constants) for arg in call.args],
            "parameters": [arg.id if isinstance(arg, ast.Name) else None for arg in call.args],
        }

    def _cube_tile(self, call) -> dict:
        """A cube tile setting: the values of its arguments and the names in them.
        """
        return {
            "values": [_value(arg, self.constants) for arg in call.args],
            "parameters": sorted(_names_in(call.args)),
        }

    def _record(self, call, name, tensors, tile, loops, cube_tile) -> dict:
        """What the source says about one compute call.
        """
        dims = _shape(call, tensors, self.constants)
        inputs = [_shape(arg, tensors, self.constants) for arg in call.args[:2]]
        # A scalar reduction output does not describe its input tile extent.
        extent = inputs[0] if name in {"sum", "amax", "max"} and inputs else dims
        record = {
            "line": call.lineno,
            "operation": name,
            "loop_lines": list(loops),
            "input_shapes": inputs,
            "output_shape": dims,
            "extent": extent,
            "vector_tile": tile if name != "matmul" else None,
            "provenance": "static source inference; compiler partition and buffers unknown",
        }
        if name == "matmul":
            self._describe_matmul(record, dims, inputs, cube_tile)
        elif tile:
            self._describe_tiles(record, extent, tile, loops)
        return record

    def _describe_tiles(self, record, extent, tile, loops) -> None:
        """Add the nominal tiling of a vector operation by the tile in force: the tile bounded by the extent,
        its count, and that count over the loops around the call when all their bounds are known.
        """
        if not (tile and extent and len(extent) == len(tile["values"])):
            return
        if not all(isinstance(v, int) and v > 0 for v in tile["values"]):
            return
        record["nominal_bounded_tile"] = [min(v, d) for v, d in zip(tile["values"], extent)]
        record["nominal_tile_count"] = math.prod((d + v - 1) // v for v, d in zip(tile["values"], extent))
        counts = [self.loop_iterations.get(line) for line in loops]
        if all(isinstance(count, int) and count > 0 for count in counts):
            record["source_loop_instances"] = math.prod(counts)
            record["nominal_tiles_over_loops"] = record["nominal_tile_count"] * math.prod(counts)


def source_constraints(source: str) -> list[dict]:
    """The static constraints of ``source``: one record per loop and per compute call its functions make.
    """
    return _Constraints(ast.parse(source)).collect()


def _leaf_observations(leaf: dict, rows: list) -> list:
    """The observations that compare a leaf's task count with the nominal tile counts on its source lines.
    """
    from gigaevo.npu.parameter_bindings import leaf_source_lines

    lines = leaf_source_lines(leaf)
    observations = []
    for row in rows:
        if row["line"] not in lines or "nominal_tiles_over_loops" not in row:
            continue
        observations.append(
            {
                "evidence_id": leaf["evidence_id"],
                "line": row["line"],
                "operation": row["operation"],
                "parent_task_count": leaf["task_count"],
                "source_nominal_tiles": row["nominal_tiles_over_loops"],
                "count_matches": leaf["task_count"] == row["nominal_tiles_over_loops"],
                "note": (
                    "Current count agreement is a consistency "
                    "check, not proof of compiler partitioning."
                ),
            }
        )
    return observations


def partition_observations(interpretation: dict, rows: list[dict]) -> list[dict]:
    """The partition observations of an interpretation: for every leaf, the constraints on its source lines.
    """
    observations = []
    for kernel in interpretation.get("kernels", []):
        for leaf in kernel["leaves"]:
            observations += _leaf_observations(leaf, rows)
    return observations


def _source_effects(before: list, after: list) -> list:
    """The records that differ between two constraint lists, each with its old and its new self.
    """
    effects = []
    for old, new in zip(before, after):
        if old != new:
            effects.append(
                {
                    "line": old["line"],
                    "operation": old["operation"],
                    "old": old,
                    "new": new,
                    "nominal_bound_unchanged": old.get("nominal_bounded_tile") is not None
                    and old.get("nominal_bounded_tile") == new.get("nominal_bounded_tile"),
                }
            )
    return effects


def _builtin_associations(interpretation: dict, changes: dict) -> list:
    """The leaves whose inferred builtin association touches one of the changed parameters.
    """
    found = []
    for kernel in interpretation.get("kernels", []):
        for leaf in kernel.get("leaves", []):
            association = leaf.get("builtin_lexical_association", {})
            if association.get("status") != "inferred":
                continue
            linked = association["association"]
            affected = sorted(set(changes) & set(linked.get("active_parameters", {})))
            if affected:
                found.append(
                    {
                        "evidence_id": leaf["evidence_id"],
                        "changed_parameters": affected,
                        "association": linked,
                        "provenance": (
                            "inferred builtin lexical callsite; not "
                            "compiler-exported candidate source lines"
                        ),
                    }
                )
    return found


def _effect_on(effects: list, observation: dict):
    """The source effect on the line and operation an observation is about, or ``None`` when there is none.
    """
    for effect in effects:
        if effect["line"] == observation["line"] and effect["operation"] == observation["operation"]:
            return effect
    return None


def _partition_comparisons(interpretation: dict, before: list, effects: list) -> list:
    """Each partition observation next to the nominal tile count the change proposes for it.
    """
    comparisons = []
    for observation in partition_observations(interpretation, before):
        effect = _effect_on(effects, observation)
        if effect:
            comparisons.append(
                {
                    **observation,
                    "proposed_source_nominal_tiles": effect["new"].get("nominal_tiles_over_loops"),
                    "nominal_bound_unchanged": effect["nominal_bound_unchanged"],
                }
            )
    return comparisons


def _analyzer_coverage(source: str, changes: dict, before: list) -> dict:
    """For each changed parameter on its own, the operations it changes.

    A supported edit must not hide an opaque edit in the same bundle.
    """
    from gigaevo.npu.parameter_mutation import apply_parameter_values

    coverage = {}
    for parameter, proposed in changes.items():
        single = source_constraints(apply_parameter_values(source, {parameter: proposed}))
        changed = [(effect["line"], effect["operation"]) for effect in _source_effects(before, single)]
        coverage[parameter] = {
            "status": "partial" if changed else "unsupported_or_no_static_change",
            "changed_operations": [
                {"line": line, "operation": operation} for line, operation in changed
            ],
            "scope": "static_source_only; compiler lowering, buffers and task partition are not modeled",
        }
    return coverage


def parameter_effect_query(
    source: str, changes: dict, interpretation: dict | None = None
) -> dict:
    """What changing parameters does to the source's constraints, with each partition observation that bears
    on it. Empty output means analyzer limitation, not no-op.
    """
    from gigaevo.npu.parameter_mutation import apply_parameter_values

    before = source_constraints(source)
    after = source_constraints(apply_parameter_values(source, changes))
    effects = _source_effects(before, after)
    comparisons, associations = [], []
    if interpretation:
        associations = _builtin_associations(interpretation, changes)
        comparisons = _partition_comparisons(interpretation, before, effects)
    result = {
        "changes": changes,
        "source_effects": effects,
        "partition_comparisons": comparisons,
        "note": "Nominal bounds are source geometry, not observed compiler tiles or a no-op certificate. "
        "Nominal tile counts can be inside one task or distributed over tasks; compare with the parent trace. "
        "Check all affected operations; task/core partition changes need child graph evidence.",
    }
    result["analyzer_coverage"] = _analyzer_coverage(source, changes, before)
    result["empty_effects_mean_noop"] = False
    if interpretation and interpretation.get("builtin_bindings_v11"):
        result["inferred_builtin_associations"] = associations
    return result
