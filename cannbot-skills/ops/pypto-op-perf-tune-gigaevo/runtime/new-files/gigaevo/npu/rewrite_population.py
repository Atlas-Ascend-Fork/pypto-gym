# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Opt-in population policy for measured PyPTO rewrites; no nested tuning loop.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
import random
import re


class ProposalRejected(ValueError):
    """A bounded proposal attempt failed validation, without an infrastructure failure.
    """


class ModelDeliveryError(RuntimeError):
    """No complete schema-valid final answer was delivered.
    """


async def classify_preflight_timeout(probe):
    """A source timeout can enter repair only after a fresh seed health check.
    """
    health = await probe()
    if health.get("is_valid") != 1:
        raise TimeoutError("Candidate timed out and frozen-seed health check failed")
    return {
        "is_valid": 0.0,
        "fitness": 0.0,
        "execution_timeout": 1.0,
        "execution_error": (
            "Candidate exceeded the 600-second preflight budget; frozen seed passed "
            "on the same device. Repair this candidate; no latency was measured."
        ),
    }


async def validated_rewrite_review(request, validate, reject, attempts=3):
    """Repair review citations without remeasuring or substituting a decision.
    """
    feedback = None
    for attempt in range(attempts):
        review = await request(feedback)
        try:
            validate(review)
        except ValueError as exc:
            reject(attempt, review, str(exc))
            if attempt + 1 == attempts:
                raise ModelDeliveryError(
                    "Rewrite review evidence validation exhausted: " + str(exc)
                ) from exc
            feedback = str(exc)
        else:
            return review


_RETRIABLE_FAILURE_TYPES = {
    "ModelDeliveryError",
    "APIError",
    "APIConnectionError",
    "APITimeoutError",
    "RateLimitError",
    "InternalServerError",
    "ConnectionError",
    "ConnectionResetError",
    "TimeoutError",
    "LengthFinishReasonError",
}

_RETRIABLE_FAILURE_MARKS = (
    "F71008",
    "MAP_REG_ADDR_FAILED",
    "No JSON answer",
    "JSON answer",
    "parsing_error",
    "Unterminated string",
    "Expecting value:",
    "Expecting ',' delimiter",
    "Response payload is not completed",
    "Current-parent profiling failed",
    "profiling failed",
)


def retryable_failure(failure: dict) -> bool:
    """Whether a failure says nothing about the candidate, so that the same step can be tried again.
    """
    if failure.get("type") in _RETRIABLE_FAILURE_TYPES:
        return True
    text = (
        str(failure.get("error", ""))
        + " "
        + str(failure.get("executor_stderr_tail", ""))
    )
    return any(token in text for token in _RETRIABLE_FAILURE_MARKS)


@dataclass
class CheckpointRetryBudget:
    checkpoint: str = ""
    failures: int = 0
    limit: int = 5

    def note_failure(self, checkpoint: str) -> bool:
        self.failures = self.failures + 1 if checkpoint == self.checkpoint else 1
        self.checkpoint = checkpoint
        return self.failures < self.limit

    def dump(self):
        return {
            "checkpoint": self.checkpoint,
            "failures": self.failures,
            "limit": self.limit,
        }


def length_limited_answer(exc) -> str | None:
    """The SDK may raise before returning already delivered answer text.
    """
    if type(exc).__name__ != "LengthFinishReasonError":
        return None
    completion = getattr(exc, "completion", None)
    choices = getattr(completion, "choices", None)
    if not choices:
        return None
    content = getattr(getattr(choices[0], "message", None), "content", None)
    return content if isinstance(content, str) and content.strip() else None


def _next_nonspace(text: str, index: int) -> int:
    """The first position at or after ``index`` that is not whitespace.
    """
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def complete_idea_records(content) -> list[dict]:
    """Read only complete objects before a truncated ideas-array tail; invent nothing.
    """
    if not isinstance(content, str):
        return []
    text = content.strip()
    if text.startswith("```json\n"):
        text = text[len("```json\n"):]
    prefix = re.match(r'^\s*\{\s*"ideas"\s*:\s*\[', text)
    if not prefix:
        return []
    decoder = json.JSONDecoder()
    records = []
    index = _next_nonspace(text, prefix.end())
    while index < len(text):
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            break
        if not isinstance(value, dict):
            break
        records.append(value)
        index = _next_nonspace(text, end)
        if index >= len(text) or text[index] != ",":
            break
        index = _next_nonspace(text, index + 1)
    return records


def valid_idea_subset(ideas, validate):
    """One invalid citation/reference must not discard other valid agent ideas.
    """
    accepted, rejected = [], []
    for idea in ideas:
        try:
            validate(idea)
        except ValueError as exc:
            rejected.append({"id": idea.id, "error": str(exc)})
        else:
            accepted.append(idea)
    return accepted, rejected


def _scalars(record: dict) -> dict:
    """The finite numbers of a metrics record under their names.

    A number whose name carries a unit in parentheses is also stored under the name with the unit as a
    suffix. Unit punctuation is a spelling alias, never a unit conversion.
    """
    values = {}
    for key, value in record.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            values[key] = value
    for key, value in list(values.items()):
        for unit in ("us", "ns", "ms"):
            if key.endswith("(" + unit + ")"):
                values.setdefault(key[: -(len(unit) + 2)].rstrip("_ ") + "_" + unit, value)
    return values


def _fill_in(summary: dict, values: dict, single: bool) -> None:
    """Adds a kernel's scalars to its runner's summary under unqualified names when the runner measured one
    kernel, so that the names are unambiguous; names the summary has keep their value.
    """
    if not single:
        return
    for key, value in values.items():
        summary.setdefault(key, value)


def capture_summary_evidence(report: dict) -> list[dict]:
    """Exact raw-runner scalars; unqualified per-kernel aliases only if unambiguous.
    """
    records = []
    for name, runner in report.get("runners", {}).items():
        if runner.get("status") != "completed":
            continue
        summary = _scalars(runner.get("metrics", {}))
        kernels = (
            runner.get("top_kernels", [])
            if name == "cann"
            else runner.get("kernels", [])
        )
        for index, kernel in enumerate(kernels):
            values = {**_scalars(kernel), **_scalars(kernel.get("pipe_counters", {}))}
            records.append({"evidence_id": f"{name}.k{index}", **values})
            _fill_in(summary, values, len(kernels) == 1)
        records.append({"evidence_id": name, **summary})
    return records


def intervention_kind(parent: str, candidate: str) -> str:
    return (
        "parameter_tuning"
        if structure_id(parent) == structure_id(candidate)
        else "structural_rewrite"
    )


def is_transient_npu_error(stderr: str) -> bool:
    return (
        "HostLauncherErr::MAP_REG_ADDR_FAILED" in stderr or "ErrCode: F71008" in stderr
    )


def is_worker_signal_death(returncode: int | None) -> bool:
    """The worker process was killed by a signal (a negative exit status).

    Every evaluation gets a fresh worker that runs one source, so this is that source
    crashing in its own worker — under the swimlane profiler typically the dynamic-path
    ``CACHE_RELOC`` crash — rather than a host outage: the source cannot be measured,
    which is a property of the candidate.
    """
    return returncode is not None and returncode < 0


def is_worker_crash(returncode: int | None, stderr: str) -> bool:
    """The worker died running the source: killed by a signal, or the kernel framework's own
    report of one — it prints ``segment fault !!!`` with a native backtrace and exits 1.

    Measured on mla_prolog_v3: a candidate's preflight died that way inside the scheduler's
    operation setup, and a search that knew only negative exit statuses failed as a whole,
    nine slots short of its budget.
    """
    if is_worker_signal_death(returncode):
        return True
    return any(
        token in stderr
        for token in ("segment fault !!!", "Segmentation fault", "segmentation fault")
    )


_SOURCE_ERROR_MARKS = (
    "ERR_CONFIG",
    "COMPILE_CODE_FAILED",
    "F40005",
    "F21009",
    "F4FFFF",
    "FC0001",
    "OP_SCOPE_ERROR",
    "out of bounds",
    "out-of-bounds",
    "507015",
    "Assertion",
    "TypeError:",
    "AttributeError:",
    "ValueError:",
    "pypto.error.RenderedParserError:",
)


def is_candidate_execution_error(stderr: str) -> bool:
    """Recognize source/compiler diagnostics; leave transport failures retriable.
    """
    return not is_transient_npu_error(stderr) and any(
        token in stderr for token in _SOURCE_ERROR_MARKS
    )


def fitness_weights(values: list[float]) -> list[float]:
    """GigaEvo's normalized Boltzmann policy, using only the standard library.
    """
    spread = max(values) - min(values)
    if spread < 1e-10:
        return [1 / len(values)] * len(values)
    normalized = [(v - min(values)) / spread for v in values]
    mean = sum(normalized) / len(normalized)
    temperature = max(
        math.sqrt(sum((v - mean) ** 2 for v in normalized) / (len(values) - 1)), 0.01
    )
    logits = [v / temperature for v in normalized]
    weights = [math.exp(v - max(logits)) for v in logits]
    return [v / sum(weights) for v in weights]


def source_id(code: str) -> str:
    try:
        canonical = ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        canonical = "INVALID_SOURCE\n" + code
    return hashlib.sha256(canonical.encode()).hexdigest()


_TUNABLE_WORDS = (
    "tile",
    "block",
    "chunk",
    "vec_",
    "cube_",
    "unroll",
    "nbuffer",
    "prefetch",
    "reuse",
)

_CONFIGURATION_CALLS = {
    "set_cube_tile_shapes",
    "set_vec_tile_shapes",
    "set_pass_options",
    "set_runtime_options",
    "set_codegen_options",
}


def _configures_tunable(node: ast.Assign) -> bool:
    """Whether an assignment gives a value to a name that names a tunable configuration value.
    """
    for target in node.targets:
        if isinstance(target, ast.Name) and any(word in target.id.lower() for word in _TUNABLE_WORDS):
            return True
    return False


def _blank_configuration_call(node: ast.Call) -> None:
    """Takes the configuration out of a ``pypto.`` call: a setting call's arguments, or a loop's unroll list.
    """
    func = node.func
    if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "pypto"):
        return
    if func.attr in _CONFIGURATION_CALLS:
        node.args = [ast.Constant(value="CONFIGURATION")]
        node.keywords = []
    elif func.attr == "loop":
        for keyword in node.keywords:
            if keyword.arg == "unroll_list":
                keyword.value = ast.Constant(value="CONFIGURATION")


class _AbstractConfiguration(ast.NodeTransformer):
    """Replaces every configuration value of a kernel by one placeholder, so that parameter variants of
    one kernel read as the same structure.
    """

    def generic_visit(self, node):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        if isinstance(node, ast.Assign) and _configures_tunable(node):
            node.value = ast.Constant(value="CONFIGURATION")
        elif isinstance(node, ast.Call):
            _blank_configuration_call(node)
        return ast.NodeTransformer.generic_visit(self, node)


def structure_id(code: str) -> str:
    """Group parameter variants, preserving operation/loop/dataflow differences.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return source_id(code)
    tree = _AbstractConfiguration().visit(tree)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _function(tree, name):
    result = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name),
        None,
    )
    if result is None:
        raise ValueError("Required function missing: " + name)
    return result


_FROZEN_NAMES = {"_M", "_K", "_N", "_B", "_I", "_H", "_O", "global_run_mode"}

_ALLOWED_MODULES = {"os", "pypto", "torch", "torch_npu", "math"}

_TILE_HELPERS = {"cube_tile", "vec_tile"}

_CODE_LOADING_CALLS = {"exec", "eval", "compile", "open", "__import__"}

_DATA_BUILTINS = {"range", "int", "float", "tuple", "list"}

_ALLOCATION_METHODS = {"empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like"}

_TORCH_DISPATCH_CALLS = {
    "torch.npu.synchronize",
    "torch.empty",
    "torch.empty_like",
    "torch.zeros",
    "torch.zeros_like",
    "torch.ones",
    "torch.ones_like",
}

_VIEW_METHODS = {"view", "reshape"}

_JIT_DECORATORS = {"pypto.frontend.jit", "pypto.jit"}

_MODULE_STATEMENTS = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.Expr)


def _assigned_values(tree: ast.Module, names: set | None = None) -> dict[str, str]:
    """The module's top-level assignments to a single name, each as the dumped expression it gives the
    name; only the assignments to a name in ``names``, if names are given.
    """
    values = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        if names is None or node.targets[0].id in names:
            values[node.targets[0].id] = ast.dump(node.value, include_attributes=False)
    return values


def _undecorated_helpers(tree: ast.Module) -> dict[str, str]:
    """The module's top-level functions without a decorator, ``entrypoint`` aside, each dumped.
    """
    helpers = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "entrypoint" and not node.decorator_list:
            helpers[node.name] = ast.dump(node)
    return helpers


def _imports_and_guards(tree: ast.Module) -> set[str]:
    """The module's import statements and ``if __name__ == '__main__':`` guards, each dumped.
    """
    dumps = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            dumps.add(ast.dump(node))
        elif isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            dumps.add(ast.dump(node))
    return dumps


def _shell(entry) -> list[str]:
    """The statements of a function's body that are not nested definitions, each dumped.
    """
    return [ast.dump(n, include_attributes=False) for n in entry.body if not isinstance(n, ast.FunctionDef)]


def _require_frozen_entrypoint(base: ast.Module, new: ast.Module) -> tuple:
    """Unless the candidate's ``entrypoint`` keeps the baseline's setup and returned interface, and the
    same ``make_inputs``.
    """
    be, ne = _function(base, "entrypoint"), _function(new, "entrypoint")
    bm, nm = _function(be, "make_inputs"), _function(ne, "make_inputs")
    if ast.dump(bm, include_attributes=False) != ast.dump(nm, include_attributes=False):
        raise ValueError("make_inputs must remain identical to the frozen baseline")
    if _shell(be) != _shell(ne):
        raise ValueError("entrypoint setup and returned interface must remain frozen")
    return be, ne


def _require_frozen_values(base: ast.Module, assigned: dict) -> None:
    """Unless the candidate gives the baseline's external dimensions and run mode the same values.
    """
    frozen = _assigned_values(base, _FROZEN_NAMES)
    for name, value in frozen.items():
        if assigned.get(name) != value:
            raise ValueError("External dimensions and production run mode are frozen")


def _frozen_nodes(base: ast.Module, new: ast.Module, helpers: dict, assigned: dict) -> set:
    """The candidate's nodes that are the baseline's own.

    Each of the baseline's host helpers must be there once, unchanged; its imports and main guards are
    the candidate's when they are written exactly as before.
    """
    frozen = set()
    for name, definition in helpers.items():
        definitions = [n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(definitions) != 1 or ast.dump(definitions[0]) != definition or name in assigned:
            raise ValueError(f"Baseline host helper {name} must remain frozen")
        frozen.add(definitions[0])
    kept = _imports_and_guards(base)
    frozen.update(n for n in new.body if ast.dump(n) in kept)
    return frozen


def _is_unallowed_import(node) -> bool:
    """Whether an import brings in anything but PyPTO and the frozen harness's modules; the tile helpers'
    ``cube_tile`` and ``vec_tile`` are the harness's.
    """
    if isinstance(node, ast.Import):
        return any(alias.name.split(".")[0] not in _ALLOWED_MODULES for alias in node.names)
    if not isinstance(node, ast.ImportFrom) or (node.module or "").split(".")[0] in _ALLOWED_MODULES:
        return False
    from_helpers = node.level == 0 and node.module == "gigaevo.npu.tile_helpers"
    return not (from_helpers and all(alias.name in _TILE_HELPERS for alias in node.names))


def _require_allowed_imports_and_calls(new: ast.Module, frozen: set) -> None:
    """Unless, outside the baseline's own nodes, the candidate imports only PyPTO and the frozen harness's
    modules, and loads no code at run time and opens no file.
    """
    verified = {child for node in frozen for child in ast.walk(node)}
    for node in ast.walk(new):
        if node in verified:
            continue
        if _is_unallowed_import(node):
            raise ValueError("Only PyPTO and the frozen harness imports are allowed")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CODE_LOADING_CALLS:
            raise ValueError("Runtime code loading or external IO is outside the kernel contract")


def _require_jit_decorators(new: ast.Module) -> set:
    """Unless every decorated function of the candidate carries the PyPTO JIT decorator; gives their names.
    """
    jit_names = {n.name for n in new.body if isinstance(n, ast.FunctionDef) and n.decorator_list}
    for node in new.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in jit_names:
            continue
        if not any(isinstance(d, ast.Call) and ast.unparse(d.func) in _JIT_DECORATORS for d in node.decorator_list):
            raise ValueError("Compute functions must use the PyPTO JIT decorator")
    return jit_names


def _require_dispatch_call(node: ast.Call, jit_names: set, helpers: dict, baseline_calls: set) -> None:
    """Unless a call in ``call_kernel`` is dispatch: to a jit kernel, to a builtin that only builds data,
    to a Torch allocation, to a view, or to a frozen helper exactly as the baseline called it.
    """
    func = node.func
    if isinstance(func, ast.Name):
        if func.id in helpers and ast.dump(node) in baseline_calls:
            return
        if func.id not in jit_names | _DATA_BUILTINS:
            raise ValueError("Host call_kernel may call only PyPTO JIT functions and allocation helpers")
    if isinstance(func, ast.Attribute):
        name = ast.unparse(func)
        if name.startswith("torch.") and name not in _TORCH_DISPATCH_CALLS:
            raise ValueError("Torch arithmetic is forbidden in measured dispatch")
        if not name.startswith("torch.") and func.attr not in _VIEW_METHODS:
            raise ValueError("Host tensor arithmetic is forbidden in measured dispatch")


def _require_jit_dispatch(be, new: ast.Module, helpers: dict) -> None:
    """Unless every compute function is a PyPTO jit kernel and ``call_kernel`` only dispatches: it may
    allocate scratch and call JIT functions, but cannot compute a Torch replacement.
    """
    call = _function(_function(new, "entrypoint"), "call_kernel")
    baseline_calls = {
        ast.dump(n) for n in ast.walk(_function(be, "call_kernel")) if isinstance(n, ast.Call)
    }
    jit_names = _require_jit_decorators(new)
    for node in ast.walk(call):
        if isinstance(node, ast.Call):
            _require_dispatch_call(node, jit_names, helpers, baseline_calls)


def _require_module_shape(new: ast.Module, frozen: set) -> None:
    """Unless, outside the baseline's own nodes, the candidate's module level holds only imports,
    assignments, jit kernels and docstrings: no undecorated helper but ``entrypoint``, and no other
    execution.
    """
    for node in new.body:
        if node in frozen:
            continue
        if isinstance(node, ast.FunctionDef) and node.name != "entrypoint" and not node.decorator_list:
            raise ValueError("Additional compute helpers must be PyPTO JIT functions")
        if not isinstance(node, _MODULE_STATEMENTS):
            raise ValueError("Unexpected module-level execution")
        if isinstance(node, ast.Expr) and not (
            isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        ):
            raise ValueError("Module-level execution is forbidden")


def validate_rewrite_contract(baseline: str, candidate: str) -> None:
    """Freeze external fixtures; allow arbitrary PyPTO compute and dispatch rewrites.
    """
    base, new = ast.parse(baseline), ast.parse(candidate)
    be, _ = _require_frozen_entrypoint(base, new)
    assigned = _assigned_values(new)
    _require_frozen_values(base, assigned)
    helpers = _undecorated_helpers(base)
    frozen = _frozen_nodes(base, new, helpers, assigned)
    _require_allowed_imports_and_calls(new, frozen)
    _require_jit_dispatch(be, new, helpers)
    _require_module_shape(new, frozen)


def _measured_correct(record: dict) -> bool:
    """Whether a record is a correct candidate with a finite, positive measurement.
    """
    if not record.get("valid") or record.get("correctness_disqualified"):
        return False
    return math.isfinite(record["latency_us"]) and record["latency_us"] > 0


def _founds_lineage(row: dict) -> bool:
    """Whether a first structural rewrite is promising enough to found a lineage on it.
    """
    if not row.get("valid") or row.get("kind") != "structural_rewrite":
        return False
    return bool(row.get("promising")) and bool(row.get("followup_ideas"))


@dataclass
class RewritePopulation:
    records: list[dict] = field(default_factory=list)
    lineages: dict[str, dict] = field(default_factory=dict)
    boost_offspring: int = 3
    bonus_strength: float = 3.0

    def valid(self):
        return [r for r in self.records if _measured_correct(r)]

    def champion(self):
        return min(self.valid(), key=lambda r: (r["latency_us"], r["index"]))

    def ingest(self, row: dict):
        if any(r["id"] == row["id"] for r in self.records):
            return
        parent = next(
            (r for r in self.records if r["id"] == row.get("parent_id")), None
        )
        row["lineage_root"] = parent.get("lineage_root") if parent else None
        if parent:
            self._join_lineage(row, parent)
        self.records.append(row)

    def selection_menu(self):
        # Retain all correct sources on disk; avoid giving many tile siblings extra population mass.
        by_structure = {}
        for r in self.valid():
            previous = by_structure.get(r["structure_id"])
            if previous is None or r["latency_us"] < previous["latency_us"]:
                by_structure[r["structure_id"]] = r
        members = list(by_structure.values())
        if not members:
            raise ValueError("Population has no measured correct parent")
        base = fitness_weights([1 / r["latency_us"] for r in members])
        menu = []
        for r, w in zip(members, base):
            lineage = self.lineages.get(r.get("lineage_root"), {})
            remaining = (
                max(
                    0, self.boost_offspring - lineage.get("spent", self.boost_offspring)
                )
                if lineage.get("active")
                else 0
            )
            bonus = 1 + self.bonus_strength * remaining / self.boost_offspring
            menu.append(
                {
                    "id": r["id"],
                    "latency_us": r["latency_us"],
                    "structure_id": r["structure_id"],
                    "base_weight": w,
                    "exploration_multiplier": bonus,
                    "weight": w * bonus,
                    "remaining_boosted_offspring": remaining,
                    "lineage_root": r.get("lineage_root"),
                }
            )
        total = sum(r["weight"] for r in menu)
        for r in menu:
            r["probability"] = r["weight"] / total
        return menu

    def select(self, seed: int):
        menu = self.selection_menu()
        chosen = random.Random(seed).choices(
            menu, weights=[r["weight"] for r in menu], k=1
        )[0]
        return next(r for r in self.records if r["id"] == chosen["id"]), menu

    def dump(self):
        return {
            "records": self.records,
            "lineages": self.lineages,
            "boost_offspring": self.boost_offspring,
            "bonus_strength": self.bonus_strength,
        }

    def _join_lineage(self, row: dict, parent: dict) -> None:
        """Places a rewrite in its parent's lineage, spending a boosted slot while the lineage has one, and
        founds a lineage on a promising first structural rewrite.
        """
        root = parent.get("lineage_root")
        if root and self.lineages[root]["spent"] < self.boost_offspring:
            self.lineages[root]["spent"] += 1
            row["used_exploration_credit"] = True
        if root and row.get("abandon_lineage"):
            self.lineages[root]["active"] = False
        if root or not _founds_lineage(row):
            return
        row["lineage_root"] = row["id"]
        self.lineages[row["id"]] = {
            "spent": 0,
            "active": True,
            "reason": row.get("promise_reason", ""),
            "followup_ideas": row["followup_ideas"],
        }
