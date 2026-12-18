# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Fail-closed lexical inference for a single inlined ``pypto.softmax`` call.

This is deliberately separate from compiler-exported source annotations.  It
does not edit a leaf, infer a timing cause, or authorize a candidate by itself.

Each refusal names its reason. The checks run in a fixed order and the first
reason ends the inference, so a candidate is never judged by a later check than
the one that refuses it.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gigaevo.npu.parameter_bindings import source_parameter_bindings
from gigaevo.npu.profiled_parameters import _body_calls

_JIT_BODY_CALLS = {"set_vec_tile_shapes", "loop", "view", "softmax", "assemble"}

_SOFTMAX_BODY_CALLS = {"cast", "amax", "sub", "exp", "sum", "div"}

_DYNAMIC_CALLS = {"setattr", "delattr", "exec", "eval", "globals", "locals"}

_DEFINITIONS = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

_SCOPE_STATEMENTS = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)

_CONTROL_FLOW = (ast.If, ast.While, ast.Try, ast.With, ast.Match, ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "reason": reason, "association": None}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _pypto_call(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    target = node.func
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "pypto"
    ):
        return target.attr
    return None


def _literal_exports(tree: ast.Module) -> set[str] | None:
    exports = []
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in statement.targets
        ):
            try:
                names = ast.literal_eval(statement.value)
            except (TypeError, ValueError):
                return None
            if isinstance(names, (list, tuple)) and all(
                isinstance(name, str) for name in names
            ):
                exports.append(set(names))
                continue
            return None
        if _binds_name(statement, "__all__"):
            return None
    return exports[0] if len(exports) == 1 else None


def _binds_name(statement: ast.AST, name: str) -> bool:
    """Include import bindings, which do not create ast.Name Store nodes.
    """
    if isinstance(statement, ast.Import):
        return any(
            (alias.asname or alias.name.split(".")[0]) == name
            for alias in statement.names
        )
    if isinstance(statement, ast.ImportFrom):
        return any((alias.asname or alias.name) == name for alias in statement.names)
    return any(
        isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, (ast.Store, ast.Del))
        for node in ast.walk(statement)
    )


def _argument_names(function) -> list[str]:
    """The names of all a function's parameters, ``*args`` and ``**kwargs`` included.
    """
    arguments = function.args
    parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    if arguments.vararg:
        parameters.append(arguments.vararg)
    if arguments.kwarg:
        parameters.append(arguments.kwarg)
    return [parameter.arg for parameter in parameters]


def _stores(nodes, name: str) -> bool:
    """Whether ``nodes`` assign to the name ``name``.
    """
    return any(
        isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store)
        for node in nodes
    )


def _rebinds(nodes, name: str) -> bool:
    """Whether ``nodes`` assign to or delete the name ``name``.
    """
    return any(
        isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, (ast.Store, ast.Del))
        for node in nodes
    )


def _plain_import(statement: ast.AST, name: str) -> bool:
    """Whether ``statement`` is exactly ``import <name>``, alone and under its own name.
    """
    return (
        isinstance(statement, ast.Import)
        and len(statement.names) == 1
        and statement.names[0].name == name
        and statement.names[0].asname is None
    )


def _imports_named(statements, name: str) -> list:
    """The ``import`` statements that import ``name`` without an alias, each counted once.
    """
    found = []
    for statement in statements:
        if isinstance(statement, ast.Import) and any(
            alias.name == name and alias.asname is None for alias in statement.names
        ):
            found.append(statement)
    return found


def _imports_of(statements, name: str) -> list:
    """The ``import`` statements that name ``name``, once for each of their aliases that does.
    """
    found = []
    for statement in statements:
        if isinstance(statement, ast.Import):
            found.extend([statement for alias in statement.names if alias.name == name])
    return found


def _imports_as(statement: ast.AST, name: str) -> bool:
    """Whether an import statement brings in a module, or a name from one, as ``name``.
    """
    if not isinstance(statement, (ast.Import, ast.ImportFrom)):
        return False
    return any(alias.asname == name or alias.name == name for alias in statement.names)


def _imports_from(nodes, package: str) -> bool:
    """Whether ``nodes`` hold a ``from <package> import`` or a ``from <package>.part import``.
    """
    return any(
        isinstance(node, ast.ImportFrom)
        and (node.module == package or (node.module or "").startswith(package + "."))
        for node in nodes
    )


def _binds_besides_import(statements, name: str) -> bool:
    """Whether a statement other than a plain ``import <name>`` binds ``name``.
    """
    for statement in statements:
        if not _plain_import(statement, name) and _binds_name(statement, name):
            return True
    return False


def _changes_scope(nodes) -> bool:
    """Whether ``nodes`` import, or declare a name ``global`` or ``nonlocal``.
    """
    return any(isinstance(node, _SCOPE_STATEMENTS) for node in nodes)


def _dynamic_calls(nodes) -> bool:
    """Whether ``nodes`` call a builtin through which names can be rebound or code run.
    """
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _DYNAMIC_CALLS
        for node in nodes
    )


def _calls(nodes) -> bool:
    """Whether ``nodes`` hold a call.
    """
    return any(isinstance(node, ast.Call) for node in nodes)


def _is_npu_run_mode(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "NPU"
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "RunMode"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "pypto"
    )


def _writes_pypto_attribute(node: ast.AST) -> bool:
    if not isinstance(node, ast.Attribute) or not isinstance(
        node.ctx, (ast.Store, ast.Del)
    ):
        return False
    target = node.value
    while isinstance(target, ast.Attribute):
        target = target.value
    return isinstance(target, ast.Name) and target.id == "pypto"


def _is_run_mode_dict(options: ast.AST) -> bool:
    """Whether a decorator's ``runtime_options`` is exactly ``{"run_mode": <expression>}``.
    """
    if not isinstance(options, ast.Dict) or len(options.keys) != 1:
        return False
    key = options.keys[0]
    return isinstance(key, ast.Constant) and key.value == "run_mode"


def _bound_to_npu_mode(candidate: ast.Module, run_mode: ast.Name, decorator: ast.AST) -> bool:
    """Whether ``run_mode`` is a name the candidate binds, before the kernel, to ``pypto.RunMode.NPU`` alone.
    """
    bindings = []
    for statement in candidate.body:
        if _binds_name(statement, run_mode.id) or getattr(statement, "name", None) == run_mode.id:
            bindings.append(statement)
    if len(bindings) != 1 or not isinstance(bindings[0], ast.Assign):
        return False
    assignment = bindings[0]
    sole = (
        len(assignment.targets) == 1
        and isinstance(assignment.targets[0], ast.Name)
        and assignment.targets[0].id == run_mode.id
    )
    return sole and _is_npu_run_mode(assignment.value) and assignment.lineno < decorator.lineno


def _static_npu_jit_options(decorator: ast.AST, candidate: ast.Module) -> bool:
    """Whether the jit decorator shows, without running anything, that the kernel runs on the device.
    """
    if not isinstance(decorator, ast.Call):
        return True
    if not decorator.keywords:
        return not decorator.args
    return _sets_npu_run_mode(decorator, candidate)


def _sets_npu_run_mode(decorator: ast.Call, candidate: ast.Module) -> bool:
    """Whether a called jit decorator that has keywords sets ``run_mode`` to the device statically: by the
    attribute itself, or by a name the candidate binds to it before the kernel.
    """
    keyword = decorator.keywords[0]
    if decorator.args or len(decorator.keywords) != 1 or keyword.arg != "runtime_options":
        return False
    if not _is_run_mode_dict(keyword.value):
        return False
    run_mode = keyword.value.values[0]
    if _is_npu_run_mode(run_mode):
        return True
    return isinstance(run_mode, ast.Name) and _bound_to_npu_mode(candidate, run_mode, decorator)


def _same_package(init_path: Path, operator_path: Path) -> bool:
    """Whether the two paths are a package's ``__init__.py`` and a module beside it named ``operator.py``.
    """
    if init_path.name != "__init__.py" or operator_path.name != "operator.py":
        return False
    return init_path.parent.resolve() == operator_path.parent.resolve()


def _softmax_export_reason(package) -> str | None:
    """Unless the operator module lists ``softmax`` in its one literal ``__all__``.
    """
    exports = _literal_exports(package.operator_tree) or set()
    if "softmax" not in exports:
        return "operator_softmax_not_literal_export"
    return None


def _softmax_definition_reason(package) -> str | None:
    """Unless the operator module defines ``softmax`` once, as an undecorated synchronous function.

    The definition is recorded for the checks that follow.
    """
    definitions = []
    for node in package.operator_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "softmax":
            definitions.append(node)
    if len(definitions) != 1:
        return "operator_softmax_definition_ambiguous"
    function = definitions[0]
    package.function = function
    if function.decorator_list or isinstance(function, ast.AsyncFunctionDef):
        return "operator_softmax_wrapper_unknown"
    return None


def _softmax_callee_reason(package) -> str | None:
    """Unless every ``pypto.`` call in the definition is one of softmax's known building blocks.
    """
    for node in ast.walk(package.function):
        if isinstance(node, ast.Call) and _pypto_call(node) not in _SOFTMAX_BODY_CALLS:
            return "operator_softmax_callee_unknown_or_reset"
    return None


def _operator_import_reason(package) -> str | None:
    """Unless the operator module imports ``pypto`` exactly once, plainly.
    """
    if len(_imports_named(package.operator_tree.body, "pypto")) != 1:
        return "operator_pypto_import_ambiguous"
    return None


def _operator_shadow_reason(package) -> str | None:
    """Unless ``pypto`` is bound in the operator module by that one import alone.
    """
    for statement in package.operator_tree.body:
        if _plain_import(statement, "pypto"):
            continue
        if _binds_name(statement, "pypto") or any(_writes_pypto_attribute(node) for node in ast.walk(statement)):
            return "operator_pypto_shadowed"
    if "pypto" in _argument_names(package.function):
        return "operator_pypto_shadowed"
    if _rebinds(ast.walk(package.function), "pypto"):
        return "operator_pypto_shadowed"
    return None


def _softmax_scope_reason(package) -> str | None:
    """Unless the definition imports nothing and declares no name ``global`` or ``nonlocal``.
    """
    if _changes_scope(ast.walk(package.function)):
        return "operator_softmax_dynamic_scope"
    return None


def _softmax_name_reason(package) -> str | None:
    """Unless ``softmax`` is bound in the operator module by the definition alone.
    """
    for statement in package.operator_tree.body:
        if statement is package.function:
            continue
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and statement.name == "softmax":
            return "operator_softmax_redefined"
        if _binds_name(statement, "softmax"):
            return "operator_softmax_redefined"
    return None


def _operator_override_reason(package) -> str | None:
    """Unless no module-level statement of the operator module outside a definition calls a
    name-rebinding builtin.
    """
    for statement in package.operator_tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if _dynamic_calls(ast.walk(statement)):
            return "operator_dynamic_override_possible"
    return None


_OPERATOR_CHECKS = (
    _softmax_export_reason,
    _softmax_definition_reason,
    _softmax_callee_reason,
    _operator_import_reason,
    _operator_shadow_reason,
    _softmax_scope_reason,
    _softmax_name_reason,
    _operator_override_reason,
)


def _is_operator_reexport(statement: ast.AST) -> bool:
    """Whether ``statement`` is ``from .operator import *``.
    """
    if not isinstance(statement, ast.ImportFrom) or statement.level != 1 or statement.module != "operator":
        return False
    return len(statement.names) == 1 and statement.names[0].name == "*"


def _defines(statement: ast.AST, name: str) -> bool:
    """Whether a definition statement binds ``name``, or gives the name to a function or a class.
    """
    return _stores(ast.walk(statement), name) or getattr(statement, "name", None) == name


def _sibling_reason(package, statement: ast.ImportFrom) -> str | None:
    """Why a later star import from a sibling module leaves ``softmax`` uncertain.

    The sibling that was read is cited in the hashes whatever the answer is.
    """
    if statement.level != 1 or not statement.module:
        return "later_star_reexport_unknown"
    sibling = package.init_path.parent / (statement.module + ".py")
    try:
        raw = sibling.read_bytes()
        exports = _literal_exports(ast.parse(raw.decode("utf-8")))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return "later_star_reexport_unknown"
    package.hashes[str(sibling.resolve())] = _sha256(raw)
    if exports is None or "softmax" in exports:
        return "later_star_reexport_may_shadow_softmax"
    return None


def _later_statement_reason(package, statement: ast.AST) -> str | None:
    """Why one statement that follows the reexport leaves ``softmax`` uncertain; None if it cannot.
    """
    if isinstance(statement, ast.ImportFrom) and any(alias.name == "*" for alias in statement.names):
        return _sibling_reason(package, statement)
    if _imports_as(statement, "softmax"):
        return "package_softmax_rebound"
    if isinstance(statement, _DEFINITIONS) and _defines(statement, "softmax"):
        return "package_softmax_rebound"
    if _calls(ast.walk(statement)):
        return "package_dynamic_reexport_possible"
    return None


def _reexport_reason(package) -> str | None:
    """Why a statement of the package's ``__init__`` may replace the reexported ``softmax``; None if the
    reexport is there once and nothing after it can.
    """
    seen = False
    for statement in package.init_tree.body:
        if _is_operator_reexport(statement):
            if seen:
                return "operator_reexport_ambiguous"
            seen = True
            continue
        if seen:
            reason = _later_statement_reason(package, statement)
            if reason:
                return reason
    if not seen:
        return "operator_softmax_not_reexported"
    return None


def _verified_reexport(
    init_path: Path, operator_path: Path
) -> tuple[dict[str, str], str | None]:
    """Prove the star reexport is not replaced by later package imports.

    The hashes cite the files the proof read, a sibling module read on the way included.
    """
    if not _same_package(init_path, operator_path):
        return {}, "package_paths_not_matching"
    try:
        init_raw, operator_raw = init_path.read_bytes(), operator_path.read_bytes()
        init_tree = ast.parse(init_raw.decode("utf-8"))
        operator_tree = ast.parse(operator_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return {}, "package_source_unavailable"
    hashes = {
        str(init_path.resolve()): _sha256(init_raw),
        str(operator_path.resolve()): _sha256(operator_raw),
    }
    package = SimpleNamespace(
        init_path=init_path,
        init_tree=init_tree,
        operator_tree=operator_tree,
        hashes=hashes,
        function=None,
    )
    for check in _OPERATOR_CHECKS:
        reason = check(package)
        if reason:
            return hashes, reason
    return hashes, _reexport_reason(package)


def _is_jit_decorator(decorator: ast.AST) -> bool:
    """Whether a decorator is ``pypto.jit`` or ``pypto.frontend.jit``, called or not.
    """
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if not isinstance(target, ast.Attribute) or target.attr != "jit":
        return False
    owner = target.value
    if isinstance(owner, ast.Attribute) and owner.attr == "frontend":
        owner = owner.value
    return isinstance(owner, ast.Name) and owner.id == "pypto"


def _jit_functions(candidate: ast.Module) -> list:
    """The candidate's functions decorated as a PyPTO jit kernel, wherever they are defined.
    """
    found = []
    for statement in ast.walk(candidate):
        if isinstance(statement, ast.FunctionDef) and any(
            _is_jit_decorator(decorator) for decorator in statement.decorator_list
        ):
            found.append(statement)
    return found


def _aliases(imports: list) -> bool:
    """Whether any of the ``import pypto`` statements gives ``pypto`` an alias.
    """
    for statement in imports:
        for alias in statement.names:
            if alias.name == "pypto" and alias.asname:
                return True
    return False


def _sole_jit_function(candidate: ast.Module) -> tuple[ast.FunctionDef | None, str | None]:
    """The candidate's one jit kernel, and the reason there is not exactly one safely decorated one.
    """
    imports = _imports_of(candidate.body, "pypto")
    if len(imports) != 1 or _aliases(imports):
        return None, "candidate_pypto_import_ambiguous"
    if _binds_besides_import(candidate.body, "pypto"):
        return None, "candidate_pypto_shadowed"
    if _imports_from(ast.walk(candidate), "pypto"):
        return None, "candidate_pypto_alias_or_reexport"
    jit = _jit_functions(candidate)
    if len(jit) != 1 or jit[0] not in candidate.body:
        return None, "candidate_jit_count_not_one"
    function = jit[0]
    if len(function.decorator_list) != 1 or not _static_npu_jit_options(
        function.decorator_list[0], candidate
    ):
        return None, "candidate_jit_decorator_ambiguous"
    return function, None


def _jit_argument_reason(candidate, function) -> str | None:
    """Unless the kernel takes no parameter named ``pypto``.
    """
    if "pypto" in _argument_names(function):
        return "candidate_pypto_shadowed"
    return None


def _jit_rebinding_reason(candidate, function) -> str | None:
    """Unless nothing in the candidate rebinds ``pypto``.
    """
    if _rebinds(ast.walk(candidate), "pypto"):
        return "candidate_pypto_shadowed"
    return None


def _is_alias_of_pypto(value: ast.AST) -> bool:
    """Whether an expression is ``pypto`` or ``pypto.softmax``.
    """
    if isinstance(value, ast.Name):
        return value.id == "pypto"
    return (
        isinstance(value, ast.Attribute)
        and value.attr == "softmax"
        and isinstance(value.value, ast.Name)
        and value.value.id == "pypto"
    )


def _jit_alias_reason(candidate, function) -> str | None:
    """Unless nothing in the candidate binds another name to ``pypto`` or to ``pypto.softmax``.
    """
    for node in ast.walk(candidate):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and _is_alias_of_pypto(node.value):
            return "candidate_pypto_alias_or_override"
    return None


def _jit_attribute_reason(candidate, function) -> str | None:
    """Unless nothing in the candidate writes to an attribute of ``pypto``.
    """
    for node in ast.walk(candidate):
        if _writes_pypto_attribute(node):
            return "candidate_pypto_alias_or_override"
    return None


def _jit_scope_reason(candidate, function) -> str | None:
    """Unless the kernel imports nothing and declares no name ``global`` or ``nonlocal``.
    """
    if _changes_scope(ast.walk(function)):
        return "candidate_dynamic_scope"
    return None


def _jit_override_reason(candidate, function) -> str | None:
    """Unless nothing in the candidate calls a name-rebinding builtin.
    """
    if _dynamic_calls(ast.walk(candidate)):
        return "candidate_dynamic_override_possible"
    return None


def _jit_control_reason(candidate, function) -> str | None:
    """Unless the kernel's body is a straight line: no branch, loop, exception handler, context manager,
    match, lambda or nested definition in it.
    """
    for node in ast.walk(function):
        if isinstance(node, _CONTROL_FLOW) and node is not function:
            return "candidate_control_flow_ambiguous"
    return None


_JIT_CHECKS = (
    _jit_argument_reason,
    _jit_rebinding_reason,
    _jit_alias_reason,
    _jit_attribute_reason,
    _jit_scope_reason,
    _jit_override_reason,
    _jit_control_reason,
)


def _jit_function(candidate: ast.Module) -> tuple[ast.FunctionDef | None, str | None]:
    """The candidate's one PyPTO-jitted function, if it is certain which ``pypto`` that function calls;
    else the reason it is not.
    """
    function, reason = _sole_jit_function(candidate)
    if reason:
        return None, reason
    for check in _JIT_CHECKS:
        reason = check(candidate, function)
        if reason:
            return None, reason
    return function, None


def _calling(nodes, name: str) -> list:
    """The calls in ``nodes`` to ``pypto.<name>``.
    """
    return [node for node in nodes if isinstance(node, ast.Call) and _pypto_call(node) == name]


def _is_own_statement(function, expression: ast.AST) -> bool:
    """Whether ``expression`` is a statement of its own in the function's body.
    """
    return any(
        isinstance(statement, ast.Expr) and statement.value is expression
        for statement in function.body
    )


def _callsite_reason(function) -> str | None:
    """Why the kernel does not hold exactly one ``pypto.softmax`` call after exactly one tile setting that
    is a statement of its own; None if it does.
    """
    calls = _body_calls(function)
    if any(_pypto_call(call) not in _JIT_BODY_CALLS for call in calls):
        return "candidate_unknown_or_extra_compute_callee"
    softmax = _calling(calls, "softmax")
    setting = _calling(calls, "set_vec_tile_shapes")
    if len(softmax) != 1:
        return "candidate_softmax_call_count_not_one"
    if len(setting) != 1 or not _is_own_statement(function, setting[0]):
        return "candidate_tile_setting_ambiguous"
    setting_at = (setting[0].lineno, setting[0].col_offset)
    if setting_at >= (softmax[0].lineno, softmax[0].col_offset):
        return "candidate_tile_setting_not_active"
    if _calling(ast.walk(softmax[0]), "set_vec_tile_shapes"):
        return "candidate_tile_reset_at_call"
    return None


def _is_text(node: ast.AST) -> bool:
    """Whether a statement is a bare string, as a docstring is.
    """
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _executable_range(callee) -> tuple[list, str | None]:
    """The first and the last line of the callee's executable statements, with a reason if it has none.
    """
    body = [node for node in callee.body if not _is_text(node)]
    if not body:
        return [], "operator_softmax_body_empty"
    return [body[0].lineno, callee.end_lineno], None


def _in_body(row, executable_range: list) -> bool:
    """Whether a source row names, first, an integer line of the body.
    """
    if not isinstance(row, (list, tuple)) or not row or row[0].__class__ is not int:
        return False
    return executable_range[0] <= row[0] <= executable_range[1]


def _matched_lines(source_lines, op_path: Path, executable_range: list) -> tuple[list, str | None]:
    """The leaf's source lines inside the callee, with the reason the leaf is not located there alone.
    """
    if not isinstance(source_lines, dict) or not source_lines:
        return [], "leaf_library_location_missing"
    lines, reason = _rows_in_body(source_lines, op_path, executable_range)
    if reason:
        return [], reason
    if not lines:
        return [], "leaf_library_location_missing"
    return lines, None


def _rows_in_body(source_lines: dict, op_path: Path, executable_range: list) -> tuple[list, str | None]:
    """The lines the leaf's rows name, if every row is the operator module's and inside the callee's body.
    """
    lines = []
    for path, rows in source_lines.items():
        if Path(path).resolve() != op_path.resolve() or not isinstance(rows, list):
            return [], "leaf_has_other_or_ambiguous_source_location"
        for row in rows:
            if not _in_body(row, executable_range):
                return [], "leaf_location_outside_softmax_body"
            lines.append(row[0])
    return lines, None


def _active_at(bindings: dict, callsite_line: int) -> dict[str, str]:
    """The kind of binding each parameter has at the call site, for the parameters the softmax call uses.
    """
    active = {}
    for name, binding in bindings.items():
        if any(use["line"] == callsite_line and use["operation"] == "softmax" for use in binding["uses"]):
            active[name] = binding["kind"]
    return active


def _callsite(candidate_source: str, operator: ast.Module, function, leaf, op_path: Path):
    """Where the kernel's softmax call site is and what is in force there: (the facts, a reason).

    The reason is set when the operator's softmax has no executable body, when the leaf is not located
    in it, or when no vector tile binding is active at the call site.
    """
    callsite = _calling(_body_calls(function), "softmax")[0]
    callee = next(node for node in operator.body if isinstance(node, ast.FunctionDef) and node.name == "softmax")
    executable_range, reason = _executable_range(callee)
    if reason:
        return None, reason
    lines, reason = _matched_lines(leaf.get("source_lines"), op_path, executable_range)
    if reason:
        return None, reason
    active = _active_at(source_parameter_bindings(candidate_source), callsite.lineno)
    if not active or not any(kind == "vector_tile" for kind in active.values()):
        return None, "callsite_has_no_active_vector_tile_binding"
    facts = SimpleNamespace(
        function=function,
        callsite=callsite,
        callee=callee,
        executable_range=executable_range,
        matched_lines=sorted(set(lines)),
        active=active,
        op_path=op_path,
    )
    return facts, None


def _inferred(facts, candidate_source: str, package_hashes: dict) -> dict[str, Any]:
    """The association of one verified call site with the parameters in force there.
    """
    return {
        "status": "inferred",
        "reason": None,
        "association": {
            "kind": "inferred_builtin_callsite_lexical_association",
            "candidate_callsite": {
                "function": facts.function.name,
                "line": facts.callsite.lineno,
                "operation": "pypto.softmax",
            },
            "active_parameters": facts.active,
            "callee": {
                "file": str(facts.op_path.resolve()),
                "function": "softmax",
                "function_range": [facts.callee.lineno, facts.callee.end_lineno],
                "executable_range": facts.executable_range,
                "matched_leaf_library_lines": facts.matched_lines,
            },
            "source_sha256": {
                "candidate": _sha256(candidate_source.encode("utf-8")),
                **package_hashes,
            },
            "note": "Lexical source association inferred from one verified builtin call; "
            "not compiler-exported candidate provenance or causal timing evidence.",
        },
    }


def infer_softmax_builtin_binding(
    candidate_source: str,
    package_init_path: Path,
    operator_path: Path,
    leaf: dict[str, Any],
) -> dict[str, Any]:
    """Return a separately labeled lexical association or an unavailable reason.

    This checks one static call site; a loop may execute it many times.  The
    result is never inserted into ``leaf['source_lines']`` or treated as an
    observed compiler call-site record.
    """
    init_path, op_path = Path(package_init_path), Path(operator_path)
    package_hashes, reason = _verified_reexport(init_path, op_path)
    if reason:
        return _unavailable(reason)
    try:
        candidate = ast.parse(candidate_source)
        operator = ast.parse(op_path.read_text(encoding="utf-8"))
    except (SyntaxError, OSError, UnicodeDecodeError):
        return _unavailable("candidate_or_operator_source_unavailable")
    function, reason = _jit_function(candidate)
    if reason:
        return _unavailable(reason)
    reason = _callsite_reason(function)
    if reason:
        return _unavailable(reason)
    facts, reason = _callsite(candidate_source, operator, function, leaf, op_path)
    if reason:
        return _unavailable(reason)
    return _inferred(facts, candidate_source, package_hashes)
