# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare a candidate's outputs with the golden's, within the tolerances the test declares.

The generated measurement adapter of every candidate calls :func:`validate_outputs`.
Rules:

* The tolerances come from the test file (``KernelSpec.output_tols``). One declared entry
  (module-level ``ATOL`` / ``RTOL``, or a single ``atol=`` comparison) applies to every
  output. Several entries are per-output and must cover every output; a mismatch between
  their number and the number of outputs is a failed comparison, never a looser default.
* NaN, ``+inf`` and ``-inf`` are three different values: each must appear at the same
  positions in both tensors. The numeric tolerances apply to the finite elements only.
* ``inf_tolerant`` skips the positions where either side is not finite instead of failing
  on them; the finite elements are still compared.
* Integer values retain their precision when compared with the declared tolerances.
* Floating-point pairs involving FP64 use FP64 arithmetic on the CPU.
"""

from __future__ import annotations

__all__ = [
    "L2_FLUSH_BYTES",
    "L2_FLUSH_MARGIN_BYTES",
    "clone_golden_inputs",
    "flush_l2_cache",
    "l2_flush_bytes_for_soc",
    "output_tolerance",
    "validate_outputs",
]

import math
from fractions import Fraction
from typing import Any, Sequence

OutputTols = Sequence[tuple[str, tuple[float, float]]]


def clone_golden_inputs(inputs: Any) -> Any:
    """Give the golden its own tensors, preserving repeated arguments and non-tensor values."""
    return _clone_input(inputs, {})


def _clone_input(value: Any, copies: dict[int, Any]) -> Any:
    """Scope the memo to one call so unused tensors are released before profiling."""
    import torch

    if isinstance(value, torch.Tensor):
        key = id(value)
        if key not in copies:
            copies[key] = value.clone()
        return copies[key]
    if isinstance(value, dict):
        return {key: _clone_input(item, copies) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_input(item, copies) for item in value]
    if isinstance(value, tuple):
        items = tuple(_clone_input(item, copies) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    return value


def output_tolerance(output_tols: OutputTols, index: int, count: int) -> tuple[str, tuple[float, float]]:
    """Return ``(name, (atol, rtol))`` of output ``index`` of ``count``.

    A single declared entry covers every output; otherwise entry ``index`` is used.
    """
    if len(output_tols) == 1:
        name, tol = output_tols[0]
        return (name if count == 1 else f"out{index}"), (float(tol[0]), float(tol[1]))
    name, tol = output_tols[index]
    return name, (float(tol[0]), float(tol[1]))


def _failure(details: dict[str, Any]) -> dict[str, Any]:
    """The result of a comparison that failed before any element was within tolerance."""
    return {"correct": False, "max_abs_error": float("inf"), "details": details}


def _classes(t: Any) -> tuple[Any, Any, Any]:
    """Return the ``(NaN, +inf, -inf)`` masks of ``t``.

    Uses ``isnan``, ``isinf`` and comparisons supported by the NPU and CPU.
    """
    import torch

    inf = torch.isinf(t)
    return torch.isnan(t), inf & (t > 0), inf & (t < 0)


def _nonfinite_mismatches(a: Any, b: Any) -> int:
    """The number of positions where NaN, ``+inf`` or ``-inf`` is in one tensor and not in the other."""
    a_nan, a_pos, a_neg = _classes(a)
    b_nan, b_pos, b_neg = _classes(b)
    differs = (a_nan != b_nan) | (a_pos != b_pos) | (a_neg != b_neg)
    return int(differs.sum().item())


_MIB = 1024 * 1024
# Portable fallback (256 MiB) exceeding the 192 MiB maximum L2 across all Atlas A2/A3 SKUs.
L2_FLUSH_BYTES = 256 * _MIB
# Extra read margin above SoC L2_SIZE so every cache line is evicted (matches cannbench: 192 + 4 = 196 MiB).
L2_FLUSH_MARGIN_BYTES = 4 * _MIB
# Ordered specific-before-general SoC prefixes -> CANN L2_SIZE in MiB (from platform_config/*.ini).
_SOC_L2_MIB_PREFIXES: tuple[tuple[str, int], ...] = (
    ("Ascend910B4-1", 168),
    ("Ascend910B4", 96),
    ("Ascend910B1", 192),
    ("Ascend910B2", 192),
    ("Ascend910B3", 192),
    ("Ascend910_9362", 168),
    ("Ascend910_93", 192),
    ("Ascend950PR_957d", 96),
    ("Ascend950PR_950", 16),
    ("Ascend950DT_950", 32),
    ("Ascend950", 128),
    ("Ascend910", 32),
    ("Ascend310P", 16),
    ("Ascend310B", 4),
)


def _query_cann_l2_bytes(soc: str | None) -> int | None:
    """Query CANN ``L2_SIZE`` in bytes for ``soc`` (or current compile SoC), returning None if unavailable."""
    try:
        from tbe.common import platform
    except ImportError:
        return None
    try:
        if soc:
            platform.set_current_compile_soc_info(soc)
        value = platform.get_soc_spec("L2_SIZE")
    except Exception:
        return None
    return value if isinstance(value, int) and value > 0 else None


def _read_soc_name(getter: Any) -> str | None:
    """Invoke ``getter`` and return a non-empty stripped SoC name, or None on query error."""
    try:
        name = getter()
    except (RuntimeError, AttributeError, TypeError, OSError):
        return None
    return name.strip() if isinstance(name, str) and name.strip() else None


def _active_npu_soc() -> str | None:
    """Return the active NPU device's SoC name via ``torch.npu``, or None when unavailable."""
    import torch

    npu = getattr(torch, "npu", None)
    if npu is None:
        return None
    get_props = getattr(npu, "get_device_properties", None)
    cur_dev = getattr(npu, "current_device", None)
    if callable(get_props) and callable(cur_dev):
        def _from_props() -> Any:
            return getattr(get_props(cur_dev()), "name", None)

        name = _read_soc_name(_from_props)
        if name:
            return name
    get_name = getattr(npu, "get_device_name", None)
    return _read_soc_name(get_name) if callable(get_name) else None


def l2_flush_bytes_for_soc(soc: str | None = None, *, query_cann: bool = True) -> int:
    """Return L2 cache flush buffer size in bytes (``L2_SIZE + 4 MiB``) for ``soc``.

    Queries CANN ``get_soc_spec("L2_SIZE")`` first when enabled, then falls back to the
    per-architecture SoC prefix table, and finally to ``L2_FLUSH_BYTES`` (256 MiB).
    """
    if query_cann:
        cann_l2 = _query_cann_l2_bytes(soc)
        if cann_l2 is not None:
            return cann_l2 + L2_FLUSH_MARGIN_BYTES
    if soc:
        for prefix, mib in _SOC_L2_MIB_PREFIXES:
            if soc.startswith(prefix):
                return mib * _MIB + L2_FLUSH_MARGIN_BYTES
    return L2_FLUSH_BYTES


def flush_l2_cache(size_bytes: int | None = None, device: Any = None) -> Any:
    """Evict the NPU L2 cache by reducing a random buffer larger than the active SoC's L2 cache.

    Reads ``size_bytes`` on-device (auto-sized from CANN ``L2_SIZE`` or SoC name when omitted,
    defaulting to 256 MiB) and writes back a single scalar via ``.sum()`` so dirty cache lines
    from input generation, golden, or warmups are flushed and inputs do not stay warm in L2
    before the timed kernel runs. No-op when no NPU is available unless ``device`` is passed.
    """
    import torch

    target = device
    if target is None:
        npu = getattr(torch, "npu", None)
        is_avail = getattr(npu, "is_available", None)
        if callable(is_avail) and is_avail():
            target = "npu"
        else:
            return None
    flush_bytes = l2_flush_bytes_for_soc(_active_npu_soc()) if size_bytes is None else int(size_bytes)
    count = max(1, (flush_bytes + 3) // 4)
    buf = torch.randn(count, dtype=torch.float32, device=target)
    result = buf.sum()
    del buf
    return result


def _finite_errors(a: Any, b: Any, tol: tuple[float, float]) -> tuple[float, int, int]:
    """Return ``(max abs error, elements out of tolerance, elements compared)`` over the finite elements."""
    import torch

    mask = ~(torch.isnan(a) | torch.isinf(a) | torch.isnan(b) | torch.isinf(b))
    compared = int(mask.sum().item())
    if compared == 0:
        return 0.0, 0, 0
    zero = torch.zeros((), dtype=a.dtype, device=a.device)
    a_fin = torch.where(mask, a, zero)
    b_fin = torch.where(mask, b, zero)
    diff = (a_fin - b_fin).abs()
    allowed = tol[0] + tol[1] * b_fin.abs()
    oot = int(((diff > allowed) & mask).sum().item())
    return float(diff.max().item()), oot, compared


def _is_integer(tensor: Any) -> bool:
    """Whether the tensor holds integers or booleans."""
    return not (tensor.is_floating_point() or tensor.is_complex() or tensor.is_quantized)


def _fits_in_double(tensor: Any) -> bool:
    """Whether integer operands in this range can be subtracted exactly in FP64."""
    import torch

    if tensor.element_size() <= 4 or not tensor.numel():
        return True
    if tensor.dtype != torch.int64:
        return False
    low, high = torch.aminmax(tensor)
    return low.item() >= -(2**52) and high.item() <= 2**52


def _exact_errors(a: Any, b: Any, tol: tuple[float, float]) -> tuple[float, int, int, int]:
    """Compare wide integers and mixed real dtypes using exact scalar arithmetic."""
    atol, rtol = (Fraction(value) if math.isfinite(value) else value for value in tol)
    worst, oot, compared, mismatches = 0, 0, 0, 0
    for actual, expected in zip(a.reshape(-1).tolist(), b.reshape(-1).tolist()):
        if not (math.isfinite(actual) and math.isfinite(expected)):
            mismatches += 1
            continue
        if isinstance(actual, float):
            actual = Fraction(actual)
        if isinstance(expected, float):
            expected = Fraction(expected)
        diff = abs(actual - expected)
        allowed = atol + rtol * abs(expected) if rtol else atol
        worst = max(worst, diff)
        oot += diff > allowed
        compared += 1
    return float(worst), oot, compared, mismatches


def _output_errors(a: Any, b: Any, tol: tuple[float, float], inf_tolerant: bool) -> tuple[float, int, int, int]:
    """Return max error, out-of-tolerance count, finite count and nonfinite mismatches."""
    import torch

    a_integer, b_integer = _is_integer(a), _is_integer(b)
    both_integers = a_integer and b_integer
    integer_and_float = (a_integer and b.is_floating_point()) or (b_integer and a.is_floating_point())
    if both_integers or integer_and_float:
        a, b = a.cpu(), b.cpu()
        if both_integers and _fits_in_double(a) and _fits_in_double(b):
            # FP64 on the host represents both operands and their difference exactly.
            return (*_finite_errors(a.double(), b.double(), tol), 0)
        return _exact_errors(a, b, tol)
    if torch.float64 in (a.dtype, b.dtype):
        a, b = a.cpu().double(), b.cpu().double()
    else:
        a, b = a.float(), b.float()
    mismatches = _nonfinite_mismatches(a, b)
    if mismatches and not inf_tolerant:
        return 0.0, 0, 0, mismatches
    return (*_finite_errors(a, b, tol), mismatches)


def validate_outputs(
    actual: Any, expected: Any, output_tols: OutputTols, inf_tolerant: bool = False
) -> dict[str, Any]:
    """Compare the kernel's outputs with the golden's; returns ``correct``, ``max_abs_error`` and ``details``."""
    import torch

    a_tuple = actual if isinstance(actual, (list, tuple)) else (actual,)
    b_tuple = expected if isinstance(expected, (list, tuple)) else (expected,)
    if len(a_tuple) != len(b_tuple):
        return _failure({"output_count": f"{len(a_tuple)} vs {len(b_tuple)}"})
    if len(output_tols) not in (1, len(a_tuple)):
        return _failure({"tolerance_count": f"{len(output_tols)} tolerances for {len(a_tuple)} outputs"})
    max_abs, total_oot, total_el = 0.0, 0, 0
    with torch.no_grad():
        for i, (a, b) in enumerate(zip(a_tuple, b_tuple)):
            name, tol = output_tolerance(output_tols, i, len(a_tuple))
            if a.shape != b.shape:
                return _failure({f"{name}_shape": f"{list(a.shape)} vs {list(b.shape)}"})
            worst, oot, compared, mismatches = _output_errors(a, b, tol, inf_tolerant)
            if mismatches and not inf_tolerant:
                return _failure({f"{name}_inf_mismatch": mismatches})
            max_abs = max(max_abs, worst)
            total_oot += oot
            total_el += compared
    correct = total_oot == 0 and not math.isnan(max_abs)
    return {
        "correct": correct,
        "max_abs_error": max_abs,
        "details": {"total_oot": total_oot, "total_elements": total_el},
    }
