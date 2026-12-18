# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""torch_npu.profiler device-span measurement — the CANN-only option, for STATIC and DYNAMIC kernels.

Selected with ``pypto_measurer_target`` in ``config/pipeline/pypto_tune.yaml``; the default
measurer is the swimlane one, ``gigaevo.npu.pypto_devspan``.

Drop-in sibling of ``gigaevo.npu.pypto_devspan`` (same output-dict contract), but the
device time comes from the CANN runtime profiler (``torch_npu.profiler`` ->
``ASCEND_PROFILER_OUTPUT/kernel_details.csv``) instead of PyPTO's own swimlane.

What it gives and what it does not
----------------------------------
It gives the device span: the window over the kernels one call launches on the device.
It does not give a swimlane — the per-core Cube/Vector tasks. Those come only from
PyPTO's own profiler, i.e. from the swimlane measurer or from the PyPTO capture of the
profile-guided search. So the engine can run on this measurer alone, and that search
cannot: its PyPTO capture is a swimlane, taken for every selected parent in a process of
its own.

Debug mode
----------
This measurer never enables ``runtime_debug_mode``: the kernel is compiled exactly as it
runs, and there is nothing to switch off. Debug mode is switched on only where a swimlane
is wanted — inside the swimlane measurer and inside the PyPTO capture worker — each in
its own process, and off again when that is done. Instrumentation is fixed at a kernel's
first compile, so the two measurers cannot share one process for the same kernel:
compiled instrumented, a call is the slow instrumented one; compiled clean, the kernel
never yields a swimlane.

Why a second measurer
---------------------
PyPTO's swimlane (``runtime_debug_mode=1`` -> ``merged_swimlane.json``) is instrumentation
baked into the kernel. On some DYNAMIC-execution kernels (``pypto.DYNAMIC`` axes +
``device_sched_mode`` + ``loop_unroll`` + custom ``stitch_function_max_num``) that
instrumentation path can segfault (``F76008 CACHE_RELOC_KIND_INVALID``). The CANN
profiler sits BELOW PyPTO — it observes device kernels via the ACL/runtime layer with no
PyPTO instrumentation — so it never trips that path and profiles static and dynamic
kernels identically. It also writes to a temp dir (no fd-redirect tricks needed).

What we compute (and why it matches the swimlane device span)
-------------------------------------------------------------
A single profiled ``call_kernel`` invocation of a DYNAMIC pypto kernel shows up in
``kernel_details.csv`` as SEVERAL rows of Type ``PyPTO``:

  * one MIX_AIC / AI_CORE / AI_VECTOR_CORE row  -> the ACTUAL compute kernel
    (``aicore_time``/``aiv_time`` > 0, tens of blocks). THIS is the device work.
  * one or more AI_CPU rows                     -> the ``device_sched_mode`` dispatcher /
    control kernels. ``aicore_time == aiv_time == 0`` and their ``Duration`` is dominated
    by multi-millisecond ``Wait Time`` — pure host/scheduling, NOT compute. Summing these
    is exactly the ~10x over-count that makes a naive sum over ``kernel_details`` rows
    meaningless.

So we keep every row on a compute engine (``aicore_time>0 or aiv_time>0``) — the actual
device work — and drop only the AI_CPU scheduler/control rows. We count compute rows of
ANY framework, not just Type-``PyPTO``: a mutant that hoists work (e.g. a bf16->fp32 cast)
out of its ``@jit`` kernel into an eager-torch NPU op still pays for it here, closing the
eval hole where such work would otherwise escape the span and inflate the speedup.

Protocol (the same as ``gigaevo.npu.pypto_devspan``, the warm-up count included): the
inputs and the golden are built before anything is traced, so data generation is never
counted; ``pypto_warmup_iters`` unprofiled calls run — default 2, never below 1, and the first
one compiles the kernel; an unprofiled L2 flush follows; then ONE call is profiled.
The profiling window is the profiler context alone, so neither the warm-ups nor the
flush is traced. The flush is what makes the window right: every call before it left
its outputs dirty in L2, and without the flush the measured call would pay their
write-backs inside the window instead of starting from a clean cache.

What is valid: the output matches the golden, and the profiled call ran compute kernels.
They may be of any framework. So, unlike the swimlane measurer — which rejects a rewrite
that launches no PyPTO kernel, because its swimlane is empty — this one times plain
torch-npu ops as device work: such a rewrite is valid here, scored by the kernels it
does launch.

For one cluster:
  * ``device_span_us`` = window = ``max(start+dur) - min(start)`` over its compute rows —
    the direct analog of the swimlane "first core start -> last core finish". For a single
    fused mixed kernel this equals its ``Duration``; for kernels that split into sequential
    Cube/Vector launches it correctly spans the whole device-busy window.
  * ``aic_span_us`` = sum of ``aicore_time`` (Cube busy), ``aiv_span_us`` = sum of
    ``aiv_time`` (Vector busy) over the cluster.

Empirically (static mhc_pre baseline, this box, measured before the L2 flush was part of
the protocol): swimlane device_span 45.9 us, aiv_span 45.9 us. torch_npu here: aiv_time
~47 us (matches swimlane to ~3%), compute window ~52 us (swimlane + a ~5 us per-kernel
launch bubble). The window stays a monotonic proxy for the swimlane span with a small,
roughly constant launch-bubble offset — which is what a fitness signal needs — but
re-establish that offset on the target box. Both are reported so the caller can pick.

Output dict keys are IDENTICAL to ``pypto_devspan.measure_devspan`` and
``fitness = 1e6 / device_span_us``.
"""

from __future__ import annotations

from collections.abc import Callable
import csv
import os
import shutil
import tempfile
from typing import Any

from gigaevo.npu.pypto_devspan import (
    DEFAULT_PYPTO_WARMUP_ITERS,
    Measurer,
    _check,
    _flush_l2,
    _inputs_preserved,
    _inputs_tampered,
    _outcome,
    _rejected,
    golden_from_pristine,
    pypto_warmup_calls,
)


def _find_kernel_details(prof_dir: str) -> str | None:
    """Newest ``ASCEND_PROFILER_OUTPUT/kernel_details.csv`` under ``prof_dir``.
    """
    found = []
    for root, dirs, _ in os.walk(prof_dir):
        if "ASCEND_PROFILER_OUTPUT" in dirs:
            found.append(os.path.join(root, "ASCEND_PROFILER_OUTPUT", "kernel_details.csv"))
    dated = [(os.path.getmtime(path), path) for path in found if os.path.exists(path)]
    return max(dated)[1] if dated else None


def experimental_config(profiler, **options):
    """The ``torch_npu.profiler`` configuration object of a profiling window.

    The package lists this class in its ``__all__`` and spells its name with a leading underscore; it has no
    other name. It is taken from the module rather than written as an attribute, so that the access is not
    read as a reach into the module's private part.
    """
    return getattr(profiler, "_ExperimentalConfig")(**options)


def _warmed_correctness(call_kernel, inp, reference, atol, rtol, warmup_calls) -> tuple[bool, float]:
    """Run the warm-ups, unprofiled, and check the last one's output against the reference.

    The first call compiles the kernel, and no warm-up is measured; the count is the swimlane measurer's, so
    both measure alike. Correctness is that of the last warm-up's output, with the paired (rtol, atol) of the
    vendor test; an output that cannot be checked counts as wrong.
    """
    import torch

    out = None
    for _ in range(warmup_calls):
        out = call_kernel(inp)
    torch.npu.synchronize()
    try:
        return _check(out, reference, rtol, atol)
    except Exception:
        return False, float("inf")


def _trace_one_call(torch_npu, call_kernel, inp, prof_dir: str) -> None:
    """Trace exactly one call into ``prof_dir``.
    """
    import torch

    exp_cfg = experimental_config(
        torch_npu.profiler,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        # PipeUtilization is what populates the per-engine aicore_time/aiv_time columns.
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    # The profiling window is this context: the warm-up calls and the L2 flush are
    # outside it, and exactly one call is traced.
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.NPU,
            torch_npu.profiler.ProfilerActivity.CPU,
        ],
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
        experimental_config=exp_cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
            prof_dir, analyse_flag=True
        ),
    ) as profiler:
        call_kernel(inp)
        torch.npu.synchronize()
        profiler.step()


def _profiled_spans(torch_npu, call_kernel, inp) -> tuple[float, float, float] | None:
    """Profile one call and give the spans of its cluster, or ``None`` when no compute kernel was traced.
    """
    prof_dir = tempfile.mkdtemp(prefix="cann_devspan_")
    try:
        _trace_one_call(torch_npu, call_kernel, inp, prof_dir)
        csv_path = _find_kernel_details(prof_dir)
        rows = _read_compute_rows(csv_path) if csv_path is not None else []
        if not rows:
            return None
        return _cluster_spans(rows)
    finally:
        shutil.rmtree(prof_dir, ignore_errors=True)


def _read_compute_rows(csv_path: str) -> list[tuple[float, float, float, float]]:
    """Return (start_us, dur_us, aicore_us, aiv_us) for EVERY on-device COMPUTE row.

    A compute row is any kernel that runs on a real engine (``aicore_time`` or
    ``aiv_time`` > 0), **regardless of framework** (``Type``). This deliberately counts
    NOT ONLY PyPTO's own ``@jit`` kernels but also any eager-torch NPU op the mutant
    emits — casts (``Cast``), ``Transpose``, elementwise aclnn kernels, etc. — because
    all of it is real device work the op is paying for.

    Counting only ``Type == "PyPTO"`` rows (the previous behaviour) was an EVAL HOLE:
    evolution could shrink the metric by hoisting work (e.g. a bf16->fp32 input cast)
    out of the ``@jit`` kernel into an eager-torch NPU op, which then vanished from the
    device span — an inflated speedup that the op does not actually gain. The engine-time
    filter below is sufficient on its own to drop the AI_CPU scheduler/control kernels
    (both engine times 0, dominated by host Wait Time), which are the only rows we must
    exclude. Pure in-kernel baselines emit only PyPTO compute rows, so their span is
    unchanged; only work moved onto torch NPU ops now (correctly) shows up.
    """

    def num(row: dict[str, str], key: str) -> float:
        try:
            return float(row[key])
        except (KeyError, ValueError, TypeError):
            return 0.0

    out: list[tuple[float, float, float, float]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            aic = num(row, "aicore_time(us)")
            aiv = num(row, "aiv_time(us)")
            if aic <= 0.0 and aiv <= 0.0:
                continue  # AI_CPU / host-side op (no compute-engine time) — not device work
            out.append((num(row, "Start Time(us)"), num(row, "Duration(us)"), aic, aiv))
    out.sort(key=lambda r: r[0])
    return out


def _cluster_spans(
    cluster: list[tuple[float, float, float, float]],
) -> tuple[float, float, float]:
    """(device_span_us, aic_span_us, aiv_span_us) for one invocation cluster.
    """
    span = max(s + d for s, d, _, _ in cluster) - min(s for s, _, _, _ in cluster)
    return span, sum(a for *_, a, _ in cluster), sum(v for *_, v in cluster)


def _empty_result(max_abs_error: float = float("inf")) -> dict[str, Any]:
    return {
        "is_valid": 0.0,
        "fitness": 0.0,
        "device_span_us": 0.0,
        "aic_span_us": 0.0,
        "aiv_span_us": 0.0,
        "max_abs_error": max_abs_error,
    }


def measure_devspan(
    payload: tuple[Callable, Callable],
    golden: Callable[[Any], Any],
    atol: float = 1e-2,
    rtol: float = 0.0,
    make_inputs_sha: str | None = None,
    pypto_reference_baseline: str | None = None,
    pypto_readonly_input_keys: tuple[str, ...] = (),
    pypto_flush_l2: bool = True,
    pypto_warmup_iters: int = DEFAULT_PYPTO_WARMUP_ITERS,
) -> dict[str, Any]:
    """Profile ``call_kernel`` with ``torch_npu.profiler`` and return the device-span dict.

    Same contract as ``gigaevo.npu.pypto_devspan.measure_devspan`` but profiler-based, so
    it also handles DYNAMIC-execution kernels that can crash the PyPTO swimlane. First
    ``pypto_warmup_iters`` unprofiled calls (default 2, never below 1: the first compiles the
    kernel), then the unprofiled L2 flush (``pypto_flush_l2``), then ONE profiled call.
    Runs inside the exec_runner worker; ``golden(inputs)`` and ``atol`` are the only
    problem-specific inputs.

    ``make_inputs_sha`` gates the FROZEN ``make_inputs`` before any device work — see
    ``gigaevo.npu.pypto_devspan.make_inputs_fingerprint``.
    """
    make_inputs, call_kernel = payload
    if _inputs_tampered(make_inputs, make_inputs_sha, pypto_reference_baseline):
        return _rejected()

    import torch
    import torch_npu

    inp = make_inputs()
    # A problem may declare immutable tensors alongside writable output buffers.
    # Snapshot and compare them outside both warmup and the profiling window.
    frozen_inputs = {key: inp[key].detach().clone() for key in pypto_readonly_input_keys}
    reference = golden_from_pristine(golden, inp)  # BEFORE call_kernel
    correct, max_abs_error = _warmed_correctness(
        call_kernel, inp, reference, atol, rtol, pypto_warmup_calls(pypto_warmup_iters)
    )
    device = next((v.device for v in inp.values() if torch.is_tensor(v)), None)
    if pypto_flush_l2:
        # Unprofiled, right before the one profiled call: the warm-ups (and the golden)
        # left their outputs dirty in L2, and the window must not pay their write-backs.
        _flush_l2(device)
    spans = _profiled_spans(torch_npu, call_kernel, inp)
    if spans is None:
        return _empty_result(max_abs_error)
    has_device = spans[0] > 0.0
    inputs_preserved = _inputs_preserved(torch, inp, frozen_inputs)
    return _outcome(correct, inputs_preserved, has_device, spans, max_abs_error, frozen_inputs)


class PyptoDevspanDynamicMeasurer(Measurer):
    """The profiler measurer, the CANN-only option of ``config/pipeline/pypto_tune.yaml``; the arguments are
    ``Measurer``'s, and the two knobs those of the swimlane measurer::

        worker_side_eval:
          _target_: gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer
          golden: ${get_object_from_path:golden.build_golden,${problem.dir}}
          atol: ${pypto_atol}
          rtol: ${pypto_rtol}
          pypto_reference_baseline: ${problem.dir}/initial_programs/baseline.py
    """

    def __init__(
        self,
        golden: Callable[[Any], Any],
        atol: float = 1e-2,
        rtol: float = 0.0,
        pypto_reference_baseline: str | None = None,
        pypto_readonly_input_keys: tuple[str, ...] = (),
        pypto_flush_l2: bool = True,
        pypto_warmup_iters: int = DEFAULT_PYPTO_WARMUP_ITERS,
    ):
        super().__init__(golden, atol, rtol, pypto_reference_baseline, pypto_readonly_input_keys)
        self.pypto_flush_l2 = bool(pypto_flush_l2)
        # The swimlane measurer's warm-up rule, so both measure alike.
        self.pypto_warmup_iters = pypto_warmup_calls(pypto_warmup_iters)

    def __call__(self, payload: tuple[Callable, Callable]) -> dict[str, Any]:
        return measure_devspan(
            payload,
            **self.problem_arguments(),
            pypto_flush_l2=self.pypto_flush_l2,
            pypto_warmup_iters=self.pypto_warmup_iters,
        )
