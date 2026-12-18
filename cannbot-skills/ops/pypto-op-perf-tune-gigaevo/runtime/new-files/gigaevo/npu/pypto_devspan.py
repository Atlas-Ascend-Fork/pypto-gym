# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Shared PyPTO device-span measurement — the `worker_side_eval` for kernel tuning.

Fitness for a PyPTO kernel is its on-device **device span**: the PyPTO profiler's
swimlane time — per kernel the window from its first Cube/Vec core start to its last core
finish, summed over the kernels of a call — NOT host wall-clock. The
CANN-only option is ``pypto_devspan_dynamic`` (``pypto_measurer_target``): it reads the
span from ``torch_npu.profiler`` with no debug mode and gives no swimlane. What the two
share lives here: the input gate, the golden check, the L2 flush and the warm-up rule.
This module runs INSIDE the exec_runner worker (where the compiled `PyCapsule` kernel
lives and cannot cross IPC) and returns a plain picklable metrics dict.

The measurement mechanics are IDENTICAL for every kernel, so they live here once
instead of being copied into each problem's `_measure.py`. A tuning problem supplies
only two things, both fed in from config (see `config/pipeline/pypto_tune.yaml`):

  * ``golden(inputs) -> tensor | tuple[tensor, ...]`` — the reference result, in a
    problem-local ``golden.py``; and
  * ``atol`` — the correctness tolerance (``pypto_atol``, default 1e-2).

Verified mechanics on the Ascend 910B4 build (do NOT "simplify" these away):
  * ``pypto.set_debug_options(runtime_debug_mode=1)`` makes PyPTO emit, per kernel
    invocation, ``<TILE_FWK_OUTPUT_DIR>/**/merged_swimlane.json``.
  * Instrumentation is baked into a kernel at its FIRST compile and cached, so debug
    MUST be enabled BEFORE the first kernel call (a debug-off precompile yields
    permanently empty swimlanes).
  * A profiled kernel runs ~16 s/call, so we take exactly ONE profiled call to read
    the device span (no wall-clock loop here).
  * Debug mode writes C-level printf to fd 1/2 — which is the worker's response pipe —
    so we os.dup2-redirect fd 1/2 to a temp file around the call (else OutputTooLarge).
  * A multi-kernel pipeline writes one swimlane per kernel; we SUM the per-kernel spans
    so fusing kernels lowers the device span.
  * EMPTY swimlane (no AIC/AIV tasks, e.g. a pure-Torch bypass) => is_valid=0.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import glob
import hashlib
import inspect
import json
import math
import os
import shutil
import tempfile
import textwrap
import time
from typing import Any

from loguru import logger

_SETTLE_S = 1.5  # swimlane count must be unchanged this long before parsing
_WAIT_TIMEOUT_S = 40.0  # max time to wait for the profiled call's swimlanes to appear
# The flush's floor, for a device whose description states no L2: 2x an L2 of 192 MiB.
_FLUSH_MIN_BYTES = 384 * 1024 * 1024
DEFAULT_PYPTO_WARMUP_ITERS = 2  # unmeasured calls before the L2 flush and the measured one


def pypto_warmup_calls(pypto_warmup_iters: int) -> int:
    """Unmeasured calls before the L2 flush and the measured one.

    One rule for both measurers (this one and ``pypto_devspan_dynamic``). Never below 1:
    the first call compiles the kernel, and the compile must not be the measured call.
    """
    return max(1, int(pypto_warmup_iters))


class MakeInputsTampered(Exception):
    """``make_inputs`` does not match the fingerprint frozen at baseline.
    """


def _fingerprint_fn_node(fn: ast.AST) -> str:
    """sha256 over a normalised ``make_inputs`` FunctionDef node.
    """
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise MakeInputsTampered("make_inputs is not a plain function definition")
    fn.name = ""  # a rename is not a workload change
    fn.decorator_list = []
    first = fn.body[0] if fn.body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        fn.body = fn.body[1:]  # drop the docstring
    dumped = ast.dump(fn, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def _parsed_baseline(path: str) -> ast.AST:
    """The baseline's syntax tree; ``MakeInputsTampered`` when it cannot be read.
    """
    try:
        return ast.parse(open(path, encoding="utf-8").read())
    except (OSError, SyntaxError) as exc:
        raise MakeInputsTampered(f"cannot parse baseline {path}: {exc!r}") from exc


def make_inputs_fingerprint_from_source(path: str) -> str:
    """Fingerprint the baseline's ``make_inputs`` by PARSING ``path`` — no execution.

    The baseline defines ``make_inputs`` as a closure inside ``entrypoint()``, and
    calling ``entrypoint()`` needs a live NPU, so the reference fingerprint is taken
    statically on the parent side.
    """
    found = []
    for node in ast.walk(_parsed_baseline(path)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "make_inputs":
            found.append(node)
    if len(found) != 1:
        raise MakeInputsTampered(
            f"expected exactly one make_inputs in {path}, found {len(found)}"
        )
    return _fingerprint_fn_node(found[0])


def make_inputs_fingerprint(make_inputs: Callable) -> str:
    """Return a sha256 over the ``make_inputs`` AST, ignoring comments/docstrings/layout.

    The device-span gate compares ``kernel(inputs)`` with ``golden(inputs)`` over the one
    dict the candidate itself built, so tampering with that dict is invisible to the
    comparison by construction (pypto-gym#489, finding 2). Fingerprinting the function
    body is what makes the FROZEN contract enforceable at eval time.

    The function's own name is normalised away (a rename is not a workload change); arg
    names, literals and structure are all significant.
    """
    seen = set()
    while hasattr(make_inputs, "__wrapped__"):
        # A decorator would otherwise have us fingerprint the WRAPPER's source, which is
        # identical no matter what it wraps.
        if id(make_inputs) in seen:
            raise MakeInputsTampered("make_inputs decorator chain is cyclic")
        seen.add(id(make_inputs))
        make_inputs = make_inputs.__wrapped__

    try:
        src = textwrap.dedent(inspect.getsource(make_inputs))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError) as exc:
        # Fail CLOSED: an unverifiable make_inputs must not be silently trusted.
        raise MakeInputsTampered(f"make_inputs source unavailable: {exc!r}") from exc

    return _fingerprint_fn_node(tree.body[0] if tree.body else ast.Pass())


def _simple_repr(v: Any) -> str | None:
    """Canonical text for a captured value, or None if it is code rather than a setting.
    """
    import torch

    if v is None or isinstance(v, (bool, int, float, complex, str, bytes)):
        return repr(v)
    if isinstance(v, torch.Tensor):
        return f"Tensor(shape={tuple(v.shape)},dtype={v.dtype})"
    if isinstance(v, (tuple, list, set, frozenset)):
        parts = [_simple_repr(x) for x in v]
        return None if any(x is None for x in parts) else f"{type(v).__name__}({parts})"
    if isinstance(v, dict):
        items = []
        for k in sorted(v, key=repr):
            kv, vv = _simple_repr(k), _simple_repr(v[k])
            if kv is None or vv is None:
                return None
            items.append((kv, vv))
        return f"dict({items})"
    import types

    if isinstance(
        v, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)
    ):
        return None  # imports and helpers are code, not workload settings
    return None


def captured_settings(make_inputs: Callable) -> dict[str, str]:
    """The values ``make_inputs`` CAPTURES (closure cells and module globals).

    The AST hash covers the function body only. A candidate can leave the body byte
    identical and shrink the workload by editing an enclosing setting — the reviewer's
    case was an enclosing ``SIZE`` going from 64 to 1 (pypto-gym#489, 2026-11-23). This
    returns the captured settings so they can be frozen too.

    Values that are code rather than settings (modules, functions, classes) are skipped.
    """
    fn = make_inputs
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    out: dict[str, str] = {}
    code = getattr(fn, "__code__", None)
    if code is None:
        raise MakeInputsTampered("make_inputs has no code object")

    for name, cell in zip(code.co_freevars, fn.__closure__ or ()):
        try:
            val = cell.cell_contents
        except ValueError:
            continue  # empty cell
        r = _simple_repr(val)
        if r is not None:
            out[name] = r

    g = getattr(fn, "__globals__", {}) or {}
    for name in code.co_names:
        if name in g:
            r = _simple_repr(g[name])
            if r is not None:
                out[name] = r
    return out


def captured_values_fingerprint(make_inputs: Callable) -> str:
    """sha256 over the captured settings, so changing one changes the fingerprint.
    """
    items = sorted(captured_settings(make_inputs).items())
    return hashlib.sha256(repr(items).encode("utf-8")).hexdigest()


def _assigned_literals(tree: ast.AST, names: set[str]) -> list[tuple[str, str | None]]:
    """Every assignment to one of ``names`` in the tree, with the value's text when it is a literal and
    ``None`` when it is not.
    """
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                found.append((target.id, _literal_text(node.value)))
    return found


def _literal_text(value: ast.AST) -> str | None:
    """The canonical text of a literal value, or ``None`` for anything that is not a literal.
    """
    try:
        return _simple_repr(ast.literal_eval(value))
    except (ValueError, TypeError, SyntaxError):
        return None


def literal_settings_from_source(path: str, names: set[str]) -> dict[str, str]:
    """Literal assignments for ``names`` in ``path`` — module level or any function body.

    The reference side cannot execute the baseline (that needs a device), so the frozen
    values are read as literals from its source.
    """
    found: dict[str, str | None] = {}
    counts: dict[str, int] = {}
    for name, text in _assigned_literals(_parsed_baseline(path), names):
        counts[name] = counts.get(name, 0) + 1
        found[name] = text
    # Freeze ONLY names the baseline defines once, as a literal. A name assigned more
    # than once has no single source-of-truth value, and some of them are tile
    # parameters a candidate is SUPPOSED to change — freezing those would reject
    # legitimate mutants. Observed in 3 of the 15 shipped baselines (`B`, `bs_tile`,
    # `D_tile`), so this exclusion is load-bearing, not theoretical.
    return {k: v for k, v in found.items() if v is not None and counts.get(k, 0) == 1}


def golden_from_pristine(golden: Callable[[Any], Any], inputs: Any) -> Any:
    """Compute the reference from a DEEP COPY of ``inputs``, taken before the candidate runs.

    ``call_kernel(inputs)`` executes before ``golden(inputs)`` and receives the same dict,
    so a candidate could rebind a key (``inputs["k"] = inputs["q"]``) or mutate a tensor in
    place and the post-call reference would agree with its altered problem — accepting 5
    where the real workload requires 11 (pypto-gym#489, 2026-11-23). Snapshotting first
    makes the reference independent of anything the candidate does.
    """
    import copy

    import torch

    def snap(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            return v.detach().clone()
        if isinstance(v, dict):
            return {k: snap(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(snap(x) for x in v)
        try:
            return copy.deepcopy(v)
        except Exception:
            return v

    return golden(snap(inputs))


def _rejected() -> dict[str, Any]:
    """Metrics for a candidate rejected before measurement (so never timed).

    Deliberately returns EXACTLY the keys every problem's ``metrics.yaml`` declares,
    with the same sentinels an invalid measured candidate produces. No extra diagnostic
    key: this module runs in the exec_runner worker whose fd 1/2 ARE the response pipe,
    so it must neither log nor widen the metric schema.
    """
    return {
        "is_valid": 0.0,
        "fitness": 0.0,
        "device_span_us": 0.0,
        # The DECLARED sentinels from every pypto problem's metrics.yaml. These are
        # lower-is-better metrics, so returning 0.0 here would read as a perfect score for
        # a candidate that was rejected before it ever ran.
        "aic_span_us": 1.0e7,
        "aiv_span_us": 1.0e7,
        "max_abs_error": 1.0e6,
    }


def _thread_names(events: list) -> dict:
    """Each trace thread's name, by thread id.
    """
    names = {}
    for event in events:
        if event.get("ph") == "M" and event.get("name") == "thread_name":
            names[event["tid"]] = event["args"]["name"]
    return names


def _timed_tasks(events: list) -> list:
    """The real engine tasks of a trace, each as ``(thread id, start, duration)``.

    gym SwimlaneAnalyzer parity: a task counts when it has a positive duration and is no 'fake' placeholder
    (see _calculate_total_time_from_data). Verified byte-identical to gym; WITHOUT this filter the device span
    reads ~1 us high.
    """
    tasks = []
    for event in events:
        if event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        if "fake" not in event.get("name", "").lower():
            tasks.append((event["tid"], event.get("ts", 0.0), event.get("dur", 0.0)))
    return tasks


def _parse_swimlane(path: str) -> tuple[float, float, float, int, int]:
    """Return (device_span_us, aic_span_us, aiv_span_us, aic_tasks, aiv_tasks).
    """
    try:
        with open(path, encoding="utf-8") as handle:
            events = json.load(handle)["traceEvents"]
        tasks = _timed_tasks(events)
        if not tasks:
            return (0.0, 0.0, 0.0, 0, 0)
        names = _thread_names(events)
        aic = [t for t in tasks if names.get(t[0], "").startswith("AIC")]  # Cube engine
        aiv = [t for t in tasks if names.get(t[0], "").startswith("AIV")]  # Vector engine

        def span(ts: list[tuple[int, float, float]]) -> float:
            return (max(t[1] + t[2] for t in ts) - min(t[1] for t in ts)) if ts else 0.0

        dev = max(t[1] + t[2] for t in tasks) - min(t[1] for t in tasks)
        return (dev, span(aic), span(aiv), len(aic), len(aiv))
    except Exception:
        return (0.0, 0.0, 0.0, 0, 0)


def _log_fd(path: str) -> int:
    """The descriptor of a fresh log file, for output that must not reach the worker's stdout.
    """
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)


def _swimlanes(out_dir: str) -> set[str]:
    return set(glob.glob(out_dir + "/**/merged_swimlane.json", recursive=True))


def _wait_for_new(out_dir: str, seen: set[str]) -> set[str]:
    """Block until the set of NEW merged_swimlane.json files stops growing.

    General across any kernel count: we do not assume how many swimlanes a call
    produces, we just wait for the count to settle (no growth for _SETTLE_S) or time out.
    """
    deadline = time.time() + _WAIT_TIMEOUT_S
    last_n, last_change = -1, time.time()
    while time.time() < deadline:
        n = len(_swimlanes(out_dir) - seen)
        if n != last_n:
            last_n, last_change = n, time.time()
        elif n > 0 and (time.time() - last_change) >= _SETTLE_S:
            break
        time.sleep(0.25)
    return _swimlanes(out_dir) - seen


def _runtime_env_file() -> str:
    """Where bootstrap_runtime.sh records the target device's L2: <runtime>/_runtime/.
    """
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "_runtime",
        "runtime_env.json",
    )


def _l2_bytes(env_file: str | None = None) -> int:
    """The L2 of the target device in bytes: what bootstrap_runtime.sh recorded, or the device's own description.

    The record's ``l2_bytes`` is read by bootstrap_runtime.sh from the platform description
    the CANN toolkit names for the device (or taken from the operator's answer, where no
    description states it). Where no usable record is at hand, that description is read here,
    by ``gigaevo.npu.tile_helpers.find_l2_bytes``. Nothing is assumed in place of either:
    when no description states the L2, ``LookupError`` says what was looked for. No host
    runtime query exists (torch_npu's device properties expose no L2).
    """
    try:
        with open(env_file or _runtime_env_file()) as f:
            return int(json.load(f)["l2_bytes"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    from gigaevo.npu.tile_helpers import (
        find_l2_bytes,  # looked for only when the record is missing
    )

    return find_l2_bytes()[0]


def _flush_numel(l2_bytes: int) -> int:
    """Elements of the fp32 L2-flush buffer: 2x the L2, never below _FLUSH_MIN_BYTES.
    """
    return max(2 * l2_bytes, _FLUSH_MIN_BYTES) // 4


def _flush_l2(device) -> None:
    """Sweep a random fp32 buffer (2x the L2, min 384 MB) through the cache.

    The fill dirties every line and evicts what was there; the sum re-reads the
    buffer. It runs under ``torch.no_grad()``: ``sum`` is an autograd op, and the
    flush must not go through autograd or build a graph.
    """
    import torch

    with torch.no_grad():
        dummy = torch.randn(
            _flush_numel(_l2_bytes()), dtype=torch.float32, device=device
        )
        _ = dummy.sum()
        torch.npu.synchronize()
        del dummy
        torch.npu.synchronize()


def _redirected_call(call_kernel: Callable, inputs: Any, logfd: int) -> Any:
    """Run one kernel invocation with C-level fd 1/2 redirected to logfd; return output.

    Instrumented execs and torch_npu print to stdout, and this module runs in the exec_runner worker whose
    descriptors 1 and 2 ARE the response pipe: a stray byte would corrupt the payload sent to the parent.
    """
    import torch

    s1, s2 = os.dup(1), os.dup(2)
    try:
        os.dup2(logfd, 1)
        os.dup2(logfd, 2)
        out = call_kernel(inputs)
        torch.npu.synchronize()
        return out
    finally:
        os.dup2(s1, 1)
        os.dup2(s2, 2)
        os.close(s1)
        os.close(s2)


def _warm_ups(call_kernel: Callable, inp: Any, log_path: str, calls: int) -> Any:
    """Protocol step 1: ``calls`` unmeasured warm-ups under their own log; the last one's outputs.

    Warm-up 1 absorbs the JIT compile and the others stabilize the memory-system state. Each warm-up exec
    writes its own ``output_<ts>/`` swimlane directory; those spans are ignored, since the snapshot taken
    after the warm-ups excludes them.

    What the last warm-up returned is handed back on purpose: the caller keeps it alive across the measured
    call, which is how this protocol was measured.
    """
    logfd = _log_fd(log_path)
    try:
        outputs = None
        for _ in range(calls):
            outputs = _redirected_call(call_kernel, inp, logfd)
        return outputs
    finally:
        os.close(logfd)


def _fresh_cache(enabled: bool, inp: Any) -> None:
    """Protocol step 2: with ``enabled``, sweep the L2 so that the measured call starts from a clean cache.

    The golden and the warm-ups left their outputs dirty in L2; the flush pays their write-backs here, outside
    the timed window. The buffer is 2x the device's L2 (at least 384 MB, i.e. 2x an L2 of 192 MiB, a floor for
    a device that states none); ``_l2_bytes`` says where the size comes from, as no host runtime query for it
    exists. No read-commits are needed: the flush evicts dirt regardless of what left it.
    """
    import torch

    if not enabled:
        return
    device = next((v.device for v in inp.values() if torch.is_tensor(v)), None)
    _flush_l2(device)


def _drop_swimlanes(out_dir: str) -> set[str]:
    """Protocol step 3: delete the warm-ups' swimlane files and give the set of those still present.

    Each profiled exec REWRITES the merged swimlane file with its own events, so deleting them here makes the
    measured call recreate the file, and the parse then reads exactly the measured call's window, in the
    post-warmup clean-cache state.
    """
    for path in _swimlanes(out_dir):
        try:
            os.remove(path)
        except OSError:
            pass
    return _swimlanes(out_dir)  # empty now: only the measured call's file is new


def _note_swimlanes(out_dir: str, seen: set[str], new: set[str]) -> None:
    """With ``GIGAEVO_DEBUG_SWIM`` set, record which swimlane files were there and which are new.
    """
    if not os.environ.get("GIGAEVO_DEBUG_SWIM"):
        return
    note = f"seen={len(seen)} new={len(new)} all_dirs={sorted(_swimlanes(out_dir))}"
    logger.debug("[pypto_devspan] {}", note)
    with open(os.path.join(out_dir, "debug.txt"), "w") as handle:
        handle.write(note + "\n")


def _measured_spans(out_dir: str, seen: set[str]) -> tuple[tuple[float, float, float], int]:
    """The three spans and the task count of the measured call's swimlane files, summed over its kernels.

    Only files that appeared after the ``seen`` snapshot are read, so no warm-up's window can be counted.
    """
    new_dirs = _wait_for_new(out_dir, seen)  # measured call's swimlane(s) only
    _note_swimlanes(out_dir, seen, new_dirs)
    device = aic = aiv = 0.0
    tasks = 0
    for path in new_dirs:
        device_span, aic_span, aiv_span, aic_tasks, aiv_tasks = _parse_swimlane(path)
        device += device_span
        aic += aic_span
        aiv += aiv_span
        tasks += aic_tasks + aiv_tasks
    return (device, aic, aiv), tasks


def _inputs_tampered(make_inputs, make_inputs_sha, reference_baseline) -> bool:
    """Whether the frozen ``make_inputs`` is not the recorded one, or cannot be shown to be.

    Nothing that cannot be verified is measured: the answer is "tampered" whenever the check itself fails.
    """
    if make_inputs_sha is None:
        return False
    try:
        if make_inputs_fingerprint(make_inputs) != make_inputs_sha:
            return True
        if reference_baseline is None:
            return False
        # The body hash alone lets an enclosing setting change under it; freeze
        # the captured settings against the baseline's literals as well.
        live = captured_settings(make_inputs)
        frozen = literal_settings_from_source(reference_baseline, set(live))
        return any(live[k] != frozen[k] for k in frozen)
    except MakeInputsTampered:
        return True  # unverifiable => fail closed


def _inputs_preserved(torch, inp: dict, frozen_inputs: dict) -> bool:
    """Whether every input declared read-only is still the tensor it was: same dtype, device and values.
    """
    for key, expected in frozen_inputs.items():
        value = inp.get(key)
        if not isinstance(value, torch.Tensor):
            return False
        if value.dtype != expected.dtype or value.device != expected.device:
            return False
        if not torch.equal(value, expected):
            return False
    return True


def _outcome(correct, inputs_preserved, has_device, spans, max_abs_error, frozen_inputs) -> dict[str, Any]:
    """The metrics of one measured candidate: the keys every problem's ``metrics.yaml`` declares.

    A candidate is valid when its output was correct, its read-only inputs are as they were, and the measured
    call did device work. ``fitness`` is a rate in "device-Hz": one million divided by the device span in
    microseconds, so higher is faster. Without device work the spans are reported as zero.
    """
    device_span_us, aic_span_us, aiv_span_us = spans
    valid = bool(correct and inputs_preserved and has_device)
    return {
        **({"inputs_preserved": float(inputs_preserved)} if frozen_inputs else {}),
        "is_valid": 1.0 if valid else 0.0,
        "fitness": (1.0e6 / device_span_us) if (valid and device_span_us > 0) else 0.0,
        "device_span_us": device_span_us if has_device else 0.0,
        "aic_span_us": aic_span_us if has_device else 0.0,
        "aiv_span_us": aiv_span_us if has_device else 0.0,
        "max_abs_error": max_abs_error,
    }


def _check(out: Any, gold: Any, rtol: float, atol: float) -> tuple[bool, float]:
    """Structure-then-value correctness. Returns ``(within_tol, max_abs_error)``.

    Order matters, and every step exists because skipping it let a wrong candidate pass
    (pypto-gym#489 review rounds 2026-10-26 and 2026-11-02):

    1. **Normalise the type.** A ``torch.Tensor`` subclass can override ``shape`` or
       ``max``, and a ``list`` subclass can lie about ``__len__``, which restores the
       broadcasting and truncation holes below. Subclasses are stripped to the base type
       and sequences are materialised with ``tuple()`` before anything is trusted.
    2. **Structure** — sequence-vs-single and length must match. ``zip`` used to
       truncate, so a candidate that dropped an output scored as correct.
    3. **Shape, exactly** — no broadcasting. ``[1, 32]`` against ``[32]`` subtracts to
       all-zeros, so a shape-contract violation scored a perfect error.
    4. **dtype KIND** — bool, integer and floating are not interchangeable, and complex
       is unsupported rather than silently half-compared (the imaginary part was ignored).
       Differing widths within a kind are fine; that is what ``atol``/``rtol`` are for.
    5. **Non-finite positions, exactly** — NaN/+inf/-inf must occupy the same positions
       with the same sign. The paired tolerance is meaningless there: with an infinite
       golden and ``rtol > 0`` the test degrades to ``inf <= inf``, which is True.
    6. **Values, at full width.** Integers are differenced exactly in int64; floats in
       **float64**. The old code cast everything with ``.float()``, whose 24-bit mantissa
       made ``2**24 + 1`` equal ``2**24``, overflowed a float64 ``1e100`` into an infinity
       that then "matched" an infinite golden, and let a finite subtraction overflow so
       that ``inf <= inf`` reappeared. An overflow between finite operands is rejected.

    ``max_abs_error`` is the max over FINITE positions, so a legitimately infinite golden
    does not poison the metric; any structure/shape/kind/non-finite mismatch reports
    ``inf``, and a non-finite metric is never reported as a pass.
    """
    import torch

    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)

    def as_base(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x if x.__class__ is torch.Tensor else x.as_subclass(torch.Tensor)
        try:
            return torch.as_tensor(x)
        except Exception:
            return None

    def kind_of(t: Any) -> str:
        if t.is_complex():
            return "complex"
        if t.dtype is torch.bool:
            return "bool"
        return "int" if t.dtype in integer_dtypes else "float"

    def one(o: Any, g: Any) -> tuple[bool, float]:
        o, g = as_base(o), as_base(g)
        if o is None or g is None:
            return False, float("inf")
        if tuple(o.shape) != tuple(g.shape):
            return False, float("inf")

        ko, kg = kind_of(o), kind_of(g)
        if ko != kg or ko == "complex":
            return False, float("inf")

        if ko == "bool":
            ok = bool(torch.eq(o, g).all().item())
            return ok, 0.0 if ok else 1.0

        if ko == "int":
            o64, g64 = o.to(torch.int64), g.to(torch.int64)
            diff = (o64 - g64).abs().to(torch.float64)
            bound = atol + rtol * g64.abs().to(torch.float64)
            within = bool((diff <= bound).all().item())
            err = float(diff.max().item()) if diff.numel() else 0.0
            return within, err

        o, g = o.to(torch.float64), g.to(torch.float64)
        nonfinite_matches = (
            (torch.isnan(o) == torch.isnan(g))
            & (torch.isposinf(o) == torch.isposinf(g))
            & (torch.isneginf(o) == torch.isneginf(g))
        )
        if not bool(nonfinite_matches.all().item()):
            return False, float("inf")

        both_finite = torch.isfinite(o) & torch.isfinite(g)
        zeros = torch.zeros_like(g)
        raw = (o - g).abs()
        # A subtraction of two finite values that overflows is a real error, not a pass.
        if bool((both_finite & ~torch.isfinite(raw)).any().item()):
            return False, float("inf")
        diff = torch.where(both_finite, raw, zeros)
        bound = atol + rtol * torch.where(both_finite, g.abs(), zeros)
        if bool((~torch.isfinite(bound)).any().item()):
            return False, float("inf")
        within = bool((diff <= bound).all().item())
        err = float(diff.max().item()) if diff.numel() else 0.0
        if not math.isfinite(err):
            return False, float("inf")
        return within, err

    out_seq = isinstance(out, (tuple, list))
    gold_seq = isinstance(gold, (tuple, list))
    if out_seq != gold_seq:
        return False, float("inf")

    if gold_seq:
        o_items, g_items = tuple(out), tuple(gold)
        if len(o_items) != len(g_items) or not g_items:
            return False, float("inf")
        results = [one(o, g) for o, g in zip(o_items, g_items)]
        return all(w for w, _ in results), max(e for _, e in results)

    return one(out, gold)


def measure_devspan(
    payload: tuple[Callable, Callable],
    golden: Callable[[Any], Any],
    atol: float = 1e-2,
    rtol: float = 0.0,
    make_inputs_sha: str | None = None,
    pypto_reference_baseline: str | None = None,
    pypto_warmup_iters: int = DEFAULT_PYPTO_WARMUP_ITERS,
    pypto_flush_l2: bool = True,
    pypto_readonly_input_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Profile ONE call of ``call_kernel`` and return the device-span metrics dict.

    Runs inside the exec_runner worker. ``golden(inputs)`` and ``atol`` are the only
    problem-specific inputs; everything else is the shared, verified mechanism.

    ``make_inputs_sha`` (when set) is the baseline ``make_inputs`` fingerprint. It is
    checked FIRST, before any pypto/device work, so a candidate that edited the timed
    workload is rejected rather than timed.

    ``pypto_readonly_input_keys`` names input tensors the kernel must leave untouched (a
    problem may hand out immutable tensors next to writable output buffers). They are
    cloned before the warm-ups and compared after the measured call; a changed one
    makes the result invalid. Nothing of this runs inside the measured window.

    Measurement protocol (L2-state experiments, 2026-12-08/09 — all stages measured):

    The measured call's span depends on how many DIRTY victim lines it evicts (each
    dirty eviction = an HBM write-back inside its window; 562-571 us vs 482-494 us on
    the 176 MB-input apply_adam kernel). The protocol is:

    1. the on-device golden runs first (its result lines sit DIRTY in L2);
    2. ``pypto_warmup_iters`` (default 2, never below 1) unmeasured warmup calls — warmup 1
       absorbs the JIT compile; each exec writes its own output_<ts>/ swimlane dir;
    3. ``pypto_flush_l2``: sweep a random fp32 buffer sized 2x the device's L2 (min
       384 MB; the L2 is the ``l2_size`` of the platform description the CANN toolkit
       names for the device, or the operator's answer where none states it — read by
       bootstrap_runtime.sh, which records it as ``l2_bytes`` in
       ``<runtime>/_runtime/runtime_env.json``, and read from that description again
       by the measurer where the record is absent; there is no host query) through the
       cache: the fill dirties every line, evicting the golden's and the warmups'
       dirty lines with their write-backs paid HERE (outside the timed window),
       and the sum re-reads the sweep buffer under ``torch.no_grad()`` (``sum``
       is an autograd op; the flush must not build a graph). The measured call
       then starts from a defined clean-cache state. No read-commits are needed —
       the flush evicts dirt regardless of what left it;
    4. the swimlane files from steps 1-3 are deleted; the measured call recreates
       its own, and the ``seen`` snapshot ensures only the measured call's
       swimlanes are parsed.

    Constraints this works around: every profiled exec rewrites its swimlane file
    with its own events (hence step 4 — without it the parse would read a warm-up's
    window); instrumented execs / torch_npu print to stdout (warmups and the flush
    run under their own fd redirect — any stdout byte corrupts the cloudpickle
    payload).
    """
    make_inputs, call_kernel = payload
    if _inputs_tampered(make_inputs, make_inputs_sha, pypto_reference_baseline):
        return _rejected()

    import pypto
    import torch

    # CRITICAL ordering: instrumentation is baked in at a kernel's FIRST compile, so the tile framework's output
    # directory and PyPTO's instrumentation are both set here, before the very first kernel invocation. The
    # `finally` below undoes both: the directory is created here and removed there.
    out_dir = tempfile.mkdtemp(prefix="swim_")
    os.environ["TILE_FWK_OUTPUT_DIR"] = out_dir
    pypto.set_debug_options(runtime_debug_mode=1)
    max_abs_error = float("inf")
    correct = False
    try:
        logfd = _log_fd(os.path.join(out_dir, "profile.log"))
        try:
            inp = make_inputs()
            # A problem may declare immutable tensors alongside writable output buffers. Snapshot and
            # compare them outside warm-ups and the measured window.
            frozen_inputs = {key: inp[key].detach().clone() for key in pypto_readonly_input_keys}
            reference = golden_from_pristine(golden, inp)  # BEFORE call_kernel
            # (the golden's dirty result lines are NOT read-committed — the L2 flush below evicts them and
            # pays their write-backs before the measured call runs)
            calls = pypto_warmup_calls(pypto_warmup_iters)
            warmup_outputs = _warm_ups(call_kernel, inp, os.path.join(out_dir, "warmup.log"), calls)  # noqa: F841
            _fresh_cache(pypto_flush_l2, inp)
            seen = _drop_swimlanes(out_dir)
            out = _redirected_call(call_kernel, inp, logfd)  # the ONE MEASURED call
        finally:
            os.close(logfd)
        correct, max_abs_error = _check(out, reference, rtol, atol)
        inputs_preserved = _inputs_preserved(torch, inp, frozen_inputs)
        spans, ntasks = _measured_spans(out_dir, seen)
    finally:
        # The instrumentation is switched off again, and the directory is dropped — unless the run keeps it.
        pypto.set_debug_options(runtime_debug_mode=0)
        if not os.environ.get("GIGAEVO_DEBUG_SWIM"):
            shutil.rmtree(out_dir, ignore_errors=True)
        else:
            logger.warning("[pypto_devspan] kept swim dir: {}", out_dir)

    has_device = spans[0] > 0 and ntasks > 0
    return _outcome(correct, inputs_preserved, has_device, spans, max_abs_error, frozen_inputs)


class Measurer:
    """What both measurers are bound with: a problem's golden and tolerances, and the baseline that freezes
    its ``make_inputs``. The measurers are the pipeline's picklable ``worker_side_eval`` callables, made from
    ``config/pipeline/pypto_tune.yaml``::

        worker_side_eval:
          _target_: gigaevo.npu.pypto_devspan.PyptoDevspanMeasurer
          golden: ${get_object_from_path:golden.build_golden,${problem.dir}}
          atol: ${pypto_atol}
          pypto_reference_baseline: ${problem.dir}/initial_programs/baseline.py

    ``pypto_reference_baseline`` is the baseline program whose FROZEN ``make_inputs`` gates
    every evaluation. Omit it only to disable the gate (legacy runs).
    """

    def __init__(
        self,
        golden: Callable[[Any], Any],
        atol: float = 1e-2,
        rtol: float = 0.0,
        pypto_reference_baseline: str | None = None,
        pypto_readonly_input_keys: tuple[str, ...] = (),
    ):
        self.golden = golden
        self.atol = float(atol)
        self.rtol = float(rtol)
        self.make_inputs_sha = (
            make_inputs_fingerprint_from_source(pypto_reference_baseline)
            if pypto_reference_baseline is not None
            else None
        )
        self.pypto_reference_baseline = pypto_reference_baseline
        self.pypto_readonly_input_keys = tuple(pypto_readonly_input_keys)

    def problem_arguments(self) -> dict[str, Any]:
        """The arguments of a measurement that come from the problem, the same for both measurers.
        """
        return {
            "golden": self.golden,
            "atol": self.atol,
            "rtol": self.rtol,
            "make_inputs_sha": self.make_inputs_sha,
            "pypto_reference_baseline": self.pypto_reference_baseline,
            "pypto_readonly_input_keys": self.__dict__.get("pypto_readonly_input_keys", ()),
        }


class PyptoDevspanMeasurer(Measurer):
    """The swimlane measurer (see the module); its two knobs are ``pypto_warmup_iters`` and ``pypto_flush_l2``.
    """

    def __init__(
        self,
        golden: Callable[[Any], Any],
        atol: float = 1e-2,
        rtol: float = 0.0,
        pypto_reference_baseline: str | None = None,
        pypto_warmup_iters: int = DEFAULT_PYPTO_WARMUP_ITERS,
        pypto_flush_l2: bool = True,
        pypto_readonly_input_keys: tuple[str, ...] = (),
    ):
        super().__init__(golden, atol, rtol, pypto_reference_baseline, pypto_readonly_input_keys)
        # ``pypto_warmup_iters`` is the one warm-up knob, shared with the CANN measurer:
        # unmeasured calls before the L2 flush and the single measured call.
        self.pypto_warmup_iters = pypto_warmup_calls(pypto_warmup_iters)
        self.pypto_flush_l2 = bool(pypto_flush_l2)

    def __call__(self, payload: tuple[Callable, Callable]) -> dict[str, Any]:
        return measure_devspan(
            payload,
            **self.problem_arguments(),
            pypto_flush_l2=self.pypto_flush_l2,
            pypto_warmup_iters=self.pypto_warmup_iters,
        )
