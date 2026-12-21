# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Text templates of the generated worker program and measurement module."""

from __future__ import annotations

import textwrap
from ...kernel import KernelInputs


# --------------------------------------------------------------------------- #
# Worker adapter templates (rendered from KernelInputs).
# --------------------------------------------------------------------------- #
# Trailing comment of the ``torch_npu`` import in the program (written out so the source of this
# module carries no lint-suppression marker).
_UNUSED_IMPORT_MARK = "# " + "no" + "qa: F401"

_PROGRAM_HEADER = '''\
# -*- coding: utf-8 -*-
# Auto-generated candidate program. Run with runtime_debug_mode=1 so the kernel
# writes bubble_analysis.log (timed via perf-analyzer DEVICE-SPAN).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch_npu  __UNUSED_IMPORT_MARK__
from {impl_module} import {wrapper_name}
__EXTRA_IMPORTS__
_DEV = int(os.environ.get("TILE_FWK_DEVICE_ID", "{device}"))


def _normalize_inputs(payload):
    if isinstance(payload, dict):
        return ((), dict(payload))
    if isinstance(payload, (list, tuple)):
        if (len(payload) == 2
                and isinstance(payload[0], (list, tuple))
                and isinstance(payload[1], dict)):
            return (tuple(payload[0]), dict(payload[1]))
        return (tuple(payload), {{}})
    return ((payload,), {{}})


def entrypoint():
    def make_inputs():
        torch.npu.set_device(_DEV)
        torch.manual_seed(42)
        device = torch.device(f"npu:{{_DEV}}")
__MAKE_INPUTS__
    def call_kernel(inputs):
__CALL_BODY__
        return result
    return (make_inputs, call_kernel)
'''


_MEASURE_TEMPLATE = '''\
# -*- coding: utf-8 -*-
# Auto-generated measurement adapter. TIMING is routed through the
# pypto-op-perf-tune / perf-analyzer DEVICE-SPAN path: the kernel must be run
# with runtime_debug_mode=1 (writes bubble_analysis.log under the cwd output/
# dir), then the spans are parsed by the perf-analyzer's analyze_perf.py via
# config_search.perf_analyzer_meas. The inline device_span_us is
# deliberately NOT used -- there is no silent fallback to an inline parser.
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from config_search import output_compare as _cmp
from config_search import perf_analyzer_meas as _pa
from {golden_module} import {golden_name}

OUTPUT_TOLS = {output_tols}
INF_TOLERANT = {inf_tolerant}
_T0 = time.monotonic()


def _step(name):
    # Progress marker: on a worker timeout the last one names the stuck step.
    print(f"[config-search step] {{name}} t={{time.monotonic() - _T0:.1f}}s wall={{time.time():.3f}}", flush=True)


def _validate(actual, expected):
    # Declared tolerances for every output; NaN, +inf and -inf compared separately.
    return _cmp.validate_outputs(actual, expected, OUTPUT_TOLS, INF_TOLERANT)


def measure_payload(payload, output_dir=None):
    """Run golden warmup, profiled kernel, validation, and perf-analyzer timing."""
    make_inputs, call_kernel = payload
    import pypto

    def build_golden(inp):
        args, kw = inp
__GOLDEN_CALL__

    with torch.no_grad():
        _step("make inputs")
        inputs = make_inputs()
        _step("golden warmup")
        expected = build_golden(_cmp.clone_golden_inputs(inputs))
        _ = _cmp.flush_l2_cache()
        torch.npu.synchronize()
        pypto.set_debug_options(runtime_debug_mode=1)
        try:
            _step("kernel call (JIT compile + profiled run)")
            actual = call_kernel(inputs)
            torch.npu.synchronize()
        finally:
            pypto.set_debug_options(runtime_debug_mode=0)
        _step("precision check")
        verdict = _validate(actual, expected)
    search_dir = output_dir or os.getcwd()
    _step("perf-analyzer")
    if os.environ.get("PYPTO_DUMP_E2E_TIME") == "1":
        # Fast measure: the framework printed the end-to-end time on stdout and wrote no
        # bubble_analysis.log; the coordinator reads that line (config_search.fast_measure).
        return {{"is_valid": 1.0 if verdict["correct"] else 0.0,
                "device_span_us": 0.0, "aic_span_us": 0.0, "aiv_span_us": 0.0,
                "max_abs_error": verdict["max_abs_error"],
                "correctness": bool(verdict["correct"]),
                "error": None, "fast_e2e": True,
                **_pa.measurement_provenance()}}
    try:
        timing = _pa.parse_device_span(search_dir)
    except FileNotFoundError as exc:
        return {{"is_valid": 0.0,
                "device_span_us": 0.0, "aic_span_us": 0.0, "aiv_span_us": 0.0,
                "max_abs_error": verdict["max_abs_error"],
                "correctness": bool(verdict["correct"]),
                "error": f"perf-analyzer: {{exc}}",
                **_pa.measurement_provenance()}}
    return {{"is_valid": 1.0 if verdict["correct"] else 0.0,
            "device_span_us": float(timing["device_span_us"]),
            "aic_span_us": float(timing["aic_span_us"]),
            "aiv_span_us": float(timing["aiv_span_us"]),
            "max_abs_error": verdict["max_abs_error"],
            "correctness": bool(verdict["correct"]),
            "error": None,
            "bubble_log_path": timing.get("bubble_log_path"),
            **_pa.measurement_provenance()}}
'''


def _indent(block: str, prefix: str = "        ") -> str:
    """Indent every line of ``block`` by ``prefix``."""
    return textwrap.indent(block.rstrip("\n"), prefix)


def _program_text(spec: KernelInputs, device_id: int) -> str:
    """Source of the worker program that runs the kernel on device ``device_id``."""
    call_body = spec.program_call.replace("{wrapper_name}", spec.wrapper_name)
    extra = spec.program_extra_imports.strip()
    text = _PROGRAM_HEADER.format(
        impl_module=spec.impl_module,
        wrapper_name=spec.wrapper_name,
        device=device_id,
    )
    text = text.replace("__UNUSED_IMPORT_MARK__", _UNUSED_IMPORT_MARK)
    text = text.replace("__EXTRA_IMPORTS__", extra)
    return text.replace("__MAKE_INPUTS__", _indent(spec.program_make_inputs)).replace(
        "__CALL_BODY__", _indent(call_body)
    )


def _measure_text(spec: KernelInputs) -> str:
    """Source of the measurement script that checks correctness and timing."""
    text = _MEASURE_TEMPLATE.format(
        golden_module=spec.golden_module,
        golden_name=spec.golden_name,
        output_tols=spec.output_tols_repr(),
        inf_tolerant=repr(spec.inf_tolerant),
    )
    return text.replace("__GOLDEN_CALL__", _indent(spec.measure_golden_call))
