# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate a kernel triple and discover the patchable search template.

The only supported input is three files that share a kernel name ``NAME``:

* ``<NAME>_impl.py``   -- PyPTO kernel (``@pypto.frontend.jit``)
* ``<NAME>_golden.py`` -- torch baseline
* ``test_<NAME>.py``   -- JIT-compiles the impl, builds one fixed-shape input,
  and checks torch vs PyPTO within ``ATOL`` / ``RTOL`` (or per-output ``atol=``)

There is no TaskSpec, Excel sheet, or cases YAML. Search knobs come from
the impl's option-setting calls plus :data:`search_space.DEFAULT_KNOB_GRIDS`.
"""

from __future__ import annotations

import ast
import py_compile
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .source_patterns import alias_errors, blank_inert, conditional_setter_warnings

BASE_SITE_NAMES = (
    "cube",
    "vec",
    "loop_unroll",
    "stitch",
    "device_sched",
    "vec_nbuffer",
)
# Option level 4 only (search_space.LEVEL4_SITES).
LEVEL4_SITE_NAMES = (
    "scope",
    "cache_policy",
    "valid_shape",
    "tile_const",
    "vec_transpose",
)
# Additional compiler-option and tile sites in the full search profile.
FULL_SITE_NAMES = (
    "combine_axis",
    "cube_options",
    "vec_full_row",
)
PATCH_SITES = BASE_SITE_NAMES + LEVEL4_SITE_NAMES + FULL_SITE_NAMES

_JIT_RE = re.compile(r"@pypto\.frontend\.jit\b")
_CUBE_RE = re.compile(r"pypto\.(?:matmul|batch_matmul|set_cube_tile_shapes)\(")
_VEC_RE = re.compile(r"pypto\.(?:set_vec_tile_shapes|reshape|view|squeeze|unsqueeze)\(")
_LOOP_RE = re.compile(r"pypto\.loop(?:_unroll)?\(")
# An ``sg_set_scope`` region opener the patcher can remove (its sole argument).
SCOPE_OPEN_RE = re.compile(r"pypto\.set_pass_options\(\s*sg_set_scope\s*=\s*(\d+)\s*\)")
# Module-level tile constants (``S_TILE = 16``, ``TILE_M = 64``); problem
# sizes such as ``S = 320`` are frozen and never tuned.
TILE_CONST_RE = re.compile(
    r"^((?:[A-Z][A-Z0-9_]*_TILE)|(?:TILE_[A-Z0-9_]+))[ \t]*=[ \t]*(\d+)[ \t]*(?:#.*)?$", re.MULTILINE
)
_TRANSPOSE_RE = re.compile(r"pypto\.transpose\(")
_NBUFFER_RE = re.compile(r'"vec_nbuffer_setting"\s*:\s*\{\s*-2\s*:\s*1\s*,\s*-1\s*:\s*')


class TripleError(ValueError):
    """The impl/golden/test triple failed validation."""

    def __init__(self, errors: list[str]):
        """Keep the validation messages as a list and build the combined error text."""
        self.errors = list(errors)
        super().__init__("invalid kernel triple:\n" + "\n".join(f"  - {e}" for e in self.errors))


@dataclass
class KernelInputs:
    """Discovered, validated description of one kernel triple."""

    name: str
    impl_path: Path
    golden_path: Path
    test_path: Path
    wrapper_name: str
    golden_name: str
    make_inputs_name: str
    atol: float
    rtol: float
    output_tols: list[tuple[str, tuple[float, float]]] = field(default_factory=list)
    inf_tolerant: bool = False
    patch_sites: dict[str, bool] = field(default_factory=dict)
    materialize_vec: bool = True
    fixed_cube: dict[str, int] | None = None
    fixed_vec: dict[str, int] | None = None
    fixed_knobs: list[str] = field(default_factory=list)
    baseline_config: dict[str, Any] = field(default_factory=dict)
    callsite_counts: dict[str, int] | None = None
    warnings: list[str] = field(default_factory=list)
    resolve_identifiers: bool = True

    @property
    def task(self) -> str:
        """Return the kernel name (the task name used in reports)."""
        return self.name

    @property
    def impl_module(self) -> str:
        """Return the impl module name (file stem)."""
        return self.impl_path.stem

    @property
    def impl_file(self) -> str:
        """Return the impl file name."""
        return self.impl_path.name

    @property
    def golden_module(self) -> str:
        """Return the golden module name (file stem)."""
        return self.golden_path.stem

    @property
    def golden_file(self) -> str:
        """Return the golden file name."""
        return self.golden_path.name

    @property
    def test_module(self) -> str:
        """Return the test module name (file stem)."""
        return self.test_path.stem

    @property
    def test_file(self) -> str:
        """Return the test file name."""
        return self.test_path.name

    @property
    def program_extra_imports(self) -> str:
        """Return the import line of the test's input hook for the generated program."""
        return f"from {self.test_module} import {self.make_inputs_name} " "as _kernel_make_inputs"

    @property
    def program_make_inputs(self) -> str:
        # Alias the test hook so the nested entrypoint.make_inputs does not
        # recurse into itself when the discovered name is also make_inputs.
        """Return the body of the generated program's ``make_inputs``."""
        return "return _normalize_inputs(_kernel_make_inputs(device))"

    @property
    def program_call(self) -> str:
        """Return the statement that calls the wrapper in the generated program."""
        return "args, kw = inputs; " f"result = {self.wrapper_name}(*args, **kw)"

    @property
    def measure_golden_call(self) -> str:
        """Return the statement that calls the golden in the generated measure script."""
        return f"return {self.golden_name}(*args, **kw)"

    @property
    def torch_us(self) -> float:
        """Return the torch reference time; not measured in this tool, so 0.0."""
        return 0.0

    @property
    def generated_us(self) -> float:
        """Return the generated-kernel reference time; not measured in this tool, so 0.0."""
        return 0.0

    @property
    def skill_us(self) -> float:
        """Return the perf-tune reference time; not measured in this tool, so 0.0."""
        return 0.0

    @property
    def effective_space(self) -> dict[str, list[Any]]:
        """Return the grid of values per knob of the search space for this kernel's sites."""
        from .search_space import resolve_space

        return dict(
            resolve_space(
                patch_sites=self.patch_sites,
                baseline_config=dict(self.baseline_config),
                fixed_knobs=list(self.fixed_knobs or []),
            ).knobs
        )

    def output_tols_repr(self) -> list:
        """Return the per-output tolerances as JSON-friendly ``[name, [atol, rtol]]`` rows."""
        tols = self.output_tols or [("output", (self.atol, self.rtol))]
        return [[name, [float(atol), float(rtol)]] for name, (atol, rtol) in tols]


def infer_name(impl_path: Path, golden_path: Path, test_path: Path) -> str:
    """Return ``NAME`` shared by ``NAME_impl.py``, ``NAME_golden.py``, ``test_NAME.py``."""
    impl = impl_path.name
    golden = golden_path.name
    test = test_path.name
    if not impl.endswith("_impl.py"):
        raise TripleError([f"impl must be named <NAME>_impl.py, got {impl!r}"])
    if not golden.endswith("_golden.py"):
        raise TripleError([f"golden must be named <NAME>_golden.py, got {golden!r}"])
    if not (test.startswith("test_") and test.endswith(".py")):
        raise TripleError([f"test must be named test_<NAME>.py, got {test!r}"])
    name = impl[: -len("_impl.py")]
    golden_name = golden[: -len("_golden.py")]
    test_name = test[len("test_"):-len(".py")]
    mismatches = []
    if golden_name != name:
        mismatches.append(f"golden stem {golden_name!r} does not match impl name {name!r}")
    if test_name != name:
        mismatches.append(f"test stem {test_name!r} does not match impl name {name!r}")
    if mismatches:
        raise TripleError(mismatches)
    if not name:
        raise TripleError(["kernel NAME inferred from filenames is empty"])
    return name


_REGEX_SITES = (
    ("cube", _CUBE_RE),
    ("vec", _VEC_RE),
    ("loop_unroll", _LOOP_RE),
    ("stitch", _JIT_RE),
    ("device_sched", _JIT_RE),
    ("vec_nbuffer", _NBUFFER_RE),
    # Option level 4 (apply_option_level keeps these only at level >= 4).
    ("scope", SCOPE_OPEN_RE),
    ("cache_policy", _JIT_RE),
    ("valid_shape", _JIT_RE),
    ("tile_const", TILE_CONST_RE),
)


def discover_patch_sites(impl_src: str) -> dict[str, bool]:
    """Enable a site when the impl already has it or materialize can insert it.

    Call text is looked for in executable code only (comments and string literals blanked),
    as the call-site scanner counts it; the ``vec_nbuffer_setting`` literal is a string key
    and is looked for in the raw text.
    """
    sites = {s: False for s in PATCH_SITES}
    code = blank_inert(impl_src)
    for site, pattern in _REGEX_SITES:
        if pattern.search(impl_src if pattern is _NBUFFER_RE else code):
            sites[site] = True
    if sites["vec"] and _TRANSPOSE_RE.search(code):
        sites["vec_transpose"] = True
    # Full-row Vector tiles: wherever Vector tiles are searched (knobs only for
    # setters whose traced row differs from their last argument).
    if sites.get("vec"):
        sites["vec_full_row"] = True
    # Full search: operation / Cube pass options perf-tune set by hand.
    if _JIT_RE.search(code):
        sites["combine_axis"] = True
        if _CUBE_RE.search(code):
            sites["cube_options"] = True
    # Not a site: level 4 may insert a vec_nbuffer_setting literal.
    sites["nbuffer_insert"] = bool(_JIT_RE.search(code)) and not sites["vec_nbuffer"]
    return sites


def _parse_or_empty(src: str, path: Path, label: str, errors: list[str]) -> ast.AST:
    """Parse ``src``; on a syntax error record it in ``errors`` and return an empty module."""
    try:
        return ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        errors.append(f"{label} parse error: {exc}")
        return ast.Module(body=[], type_ignores=[])


def _read_and_parse(files: tuple, errors: list[str]) -> tuple[str, str, tuple[ast.AST, ast.AST, ast.AST]]:
    """Read the (impl, golden, test) files; return the impl and test sources and the three parsed trees.

    Imports of the impl that hide ``pypto`` calls from the call-site scanner are recorded in ``errors``.
    """
    (_, impl), (_, golden), (_, test) = files
    impl_src = impl.read_text(encoding="utf-8")
    golden_src = golden.read_text(encoding="utf-8")
    test_src = test.read_text(encoding="utf-8")
    impl_tree = _parse_or_empty(impl_src, impl, "impl", errors)
    errors.extend(alias_errors(impl_tree))
    golden_tree = _parse_or_empty(golden_src, golden, "golden", errors)
    test_tree = _parse_or_empty(test_src, test, "test", errors)
    return impl_src, test_src, (impl_tree, golden_tree, test_tree)


def _name_or_fallback(impl: Path, golden: Path, test: Path, errors: list[str]) -> str:
    """Return the kernel NAME; on a naming error record it and fall back to the impl stem."""
    try:
        return infer_name(impl, golden, test)
    except TripleError as exc:
        errors.extend(exc.errors)
        return impl.stem.removesuffix("_impl") or impl.stem


def _compile_errors(files: tuple) -> list[str]:
    """Return one error per (label, path) file that ``py_compile`` rejects."""
    errors = []
    for label, path in files:
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{label} is not valid Python: {exc.msg}")
    return errors


def _discover_hooks(
    name: str, impl_tree: ast.AST, golden_tree: ast.AST, errors: list[str]
) -> tuple[str, str]:
    """Return the wrapper and golden function names, recording an error for each one not found."""
    wrapper = _discover_wrapper(name, impl_tree)
    if wrapper is None:
        errors.append(
            f"impl must define {name}_wrapper or another function whose name "
            "ends with _wrapper (or a @pypto.frontend.jit-decorated entrypoint)"
        )
        wrapper = f"{name}_wrapper"
    golden_fn = _discover_golden(name, golden_tree)
    if golden_fn is None:
        errors.append(f"golden must define {name}_golden or another function whose name " "ends with _golden")
        golden_fn = f"{name}_golden"
    return wrapper, golden_fn


def load_kernel(
    impl_path: str | Path,
    golden_path: str | Path,
    test_path: str | Path,
) -> KernelInputs:
    """Validate the triple and return a :class:`KernelInputs`.

    Raises :class:`TripleError` when the files are missing, misnamed, or
    do not expose the required hooks.
    """
    impl = Path(impl_path).expanduser().resolve()
    golden = Path(golden_path).expanduser().resolve()
    test = Path(test_path).expanduser().resolve()
    errors: list[str] = []
    files = (("impl", impl), ("golden", golden), ("test", test))

    errors.extend(f"{label} file not found: {path}" for label, path in files if not path.is_file())
    if errors:
        raise TripleError(errors)

    name = _name_or_fallback(impl, golden, test, errors)
    errors.extend(_compile_errors(files))

    impl_src, test_src, (impl_tree, golden_tree, test_tree) = _read_and_parse(files, errors)
    if not _JIT_RE.search(blank_inert(impl_src)):
        errors.append("impl must decorate the kernel with @pypto.frontend.jit " "(JIT compile path used by the test)")
    wrapper, golden_fn = _discover_hooks(name, impl_tree, golden_tree, errors)

    make_inputs, make_err = _discover_make_inputs(test_tree)
    if make_err:
        errors.append(make_err)

    atol, rtol, output_tols, tol_err = _discover_tolerances(test_tree, test_src)
    if tol_err:
        errors.append(tol_err)

    patch_sites = discover_patch_sites(impl_src)
    if not any(patch_sites.values()):
        errors.append(
            "impl has no patchable config sites (need cube/vec/loop/@jit/"
            "vec_nbuffer_setting literals, or a @pypto.frontend.jit kernel)"
        )

    if errors:
        raise TripleError(errors)

    assert make_inputs is not None
    atol, rtol = (1e-3 if atol is None else atol), (1e-3 if rtol is None else rtol)
    output_tols = output_tols or [("output", (atol, rtol))]

    return KernelInputs(
        name=name,
        impl_path=impl,
        golden_path=golden,
        test_path=test,
        wrapper_name=wrapper,
        golden_name=golden_fn,
        make_inputs_name=make_inputs,
        atol=float(atol),
        rtol=float(rtol),
        output_tols=output_tols,
        patch_sites=patch_sites,
        warnings=conditional_setter_warnings(impl_tree),
    )


def _functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return the module-level function definitions of ``tree``."""
    return [n for n in getattr(tree, "body", []) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _fn_names(tree: ast.AST) -> list[str]:
    """Return the names of the module-level functions of ``tree``."""
    return [n.name for n in _functions(tree)]


def _has_jit_decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True when ``fn`` is decorated with ``pypto.frontend.jit`` (or a ``.jit`` attribute)."""
    for dec in fn.decorator_list:
        text = ast.unparse(dec) if hasattr(ast, "unparse") else ""
        if "pypto.frontend.jit" in text or text.endswith("frontend.jit"):
            return True
        if isinstance(dec, ast.Call):
            dec = dec.func
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
    return False


def _discover_wrapper(name: str, tree: ast.AST) -> str | None:
    """Return the impl's wrapper function name (preferred, ``*_wrapper``, then a jitted function) or None."""
    fns = _functions(tree)
    preferred = f"{name}_wrapper"
    names = [f.name for f in fns]
    if preferred in names:
        return preferred
    wrappers = [n for n in names if n.endswith("_wrapper")]
    if wrappers:
        return wrappers[0]
    jitted = [f.name for f in fns if _has_jit_decorator(f)]
    if jitted:
        return jitted[0]
    return None


def _discover_golden(name: str, tree: ast.AST) -> str | None:
    """Return the golden function name (preferred or any ``*_golden``) or None."""
    names = _fn_names(tree)
    preferred = f"{name}_golden"
    if preferred in names:
        return preferred
    goldens = [n for n in names if n.endswith("_golden")]
    return goldens[0] if goldens else None


def _required_arg_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Return the names of the required positional arguments of ``fn`` (without self/cls)."""
    args = fn.args
    n_required = len(args.args) - len(args.defaults)
    names = [a.arg for a in args.args[:n_required]]
    return [n for n in names if n not in ("self", "cls")]


def _discover_make_inputs(tree: ast.AST) -> tuple[str | None, str | None]:
    """Return (hook name, None) for a fixed-shape ``make_inputs(device)`` hook, else (None, error text)."""
    fns = {f.name: f for f in _functions(tree)}
    for candidate in ("make_inputs", "_make_inputs"):
        fn = fns.get(candidate)
        if fn is None:
            continue
        required = _required_arg_names(fn)
        if required and required != ["device"]:
            sig = ", ".join(_required_arg_names(fn)) or "..."
            return None, (
                f"{candidate}({sig}) is not a fixed-shape hook. Add "
                "make_inputs(device) that returns the one shape used for "
                "tuning: a tensor tuple, (args, kwargs), or a dict of tensors."
            )
        return candidate, None
    return None, (
        "test must define make_inputs(device) (or _make_inputs(device)) that "
        "builds the single fixed-shape workload. Returning extra required "
        "arguments such as shape/seed is rejected; wrap them inside "
        "make_inputs(device)."
    )


def _numeric_const(node: ast.AST | None) -> float | None:
    """Return the float value of a numeric literal node (``-x`` included) or None."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _numeric_const(node.operand)
        return None if inner is None else -inner
    return None


def _module_numeric_assigns(tree: ast.AST) -> dict[str, float]:
    """Return the module-level numeric constants of ``tree`` by name."""
    out: dict[str, float] = {}
    for node in getattr(tree, "body", []):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        val = _numeric_const(node.value)
        if val is not None:
            out[target.id] = val
    return out


def _call_keyword_floats(call: ast.Call, name: str) -> list[float]:
    """Return the numeric literal values of the keyword ``name`` in one call."""
    vals = [_numeric_const(kw.value) for kw in call.keywords if kw.arg == name]
    return [v for v in vals if v is not None]


def _keyword_floats(tree: ast.AST, name: str) -> list[float]:
    """Return every numeric literal passed as keyword ``name`` anywhere in ``tree``."""
    found: list[float] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            found.extend(_call_keyword_floats(node, name))
    return found


def _discover_tolerances(
    tree: ast.AST,
    src: str,
) -> tuple[float | None, float | None, list[tuple[str, tuple[float, float]]], str | None]:
    """Return (atol, rtol, per-output tolerances, error text) read from the test file."""
    assigns = _module_numeric_assigns(tree)
    atol = assigns.get("ATOL")
    rtol = assigns.get("RTOL")
    call_atols = _keyword_floats(tree, "atol")
    call_rtols = _keyword_floats(tree, "rtol")
    output_tols: list[tuple[str, tuple[float, float]]] = []

    if atol is not None:
        rt = 0.0 if rtol is None else rtol
        if rtol is None:
            rtol = 0.0
        output_tols = [("output", (atol, rt))]
        return atol, rtol, output_tols, None

    if call_atols:
        default_rt = call_rtols[0] if call_rtols else 0.0
        rtol = default_rt if rtol is None else rtol
        atol = call_atols[0]
        if len(call_atols) == 1:
            output_tols = [("output", (atol, rtol))]
        else:
            output_tols = [(f"out{i}", (a, rtol)) for i, a in enumerate(call_atols)]
        return atol, rtol, output_tols, None

    if "atol" in src or "rtol" in src:
        return (
            None,
            None,
            [],
            (
                "test mentions atol/rtol but they could not be read as numeric "
                "literals. Define module-level ATOL and RTOL, or pass atol=/rtol= "
                "numeric keywords in the comparison."
            ),
        )
    return (
        None,
        None,
        [],
        ("test must declare numeric ATOL and RTOL (or pass atol=/rtol= on the " "torch-vs-pypto comparison)"),
    )
