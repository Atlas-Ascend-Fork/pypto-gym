# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The candidate-vs-golden comparison: declared tolerances for every output, NaN and signed infinity."""

from __future__ import annotations

import math
import pytest

from helpers import write_toy_triple
from config_search.kernel import load_kernel
from config_search.output_compare import (
    L2_FLUSH_BYTES,
    L2_FLUSH_MARGIN_BYTES,
    flush_l2_cache,
    l2_flush_bytes_for_soc,
    output_tolerance,
    validate_outputs,
)
from config_search.tune_task.worker.templates import _measure_text

torch = pytest.importorskip("torch")

GLOBAL_TOL = [("output", (1e-6, 1e-6))]


def _t(*values):
    """A float32 tensor of ``values``."""
    return torch.tensor(list(values), dtype=torch.float32)


# --------------------------------------------------------------------------- tolerances
def test_the_global_tolerance_applies_to_every_output():
    """The reviewer's case: ATOL = RTOL = 1e-6, the second output is off by 1e-4."""
    res = validate_outputs((_t(0.0), _t(1e-4)), (_t(0.0), _t(0.0)), GLOBAL_TOL)
    assert res["correct"] is False and res["details"]["total_oot"] == 1
    assert validate_outputs((_t(0.0), _t(1e-7)), (_t(0.0), _t(0.0)), GLOBAL_TOL)["correct"] is True
    assert output_tolerance(GLOBAL_TOL, 2, 3) == ("out2", (1e-6, 1e-6))
    assert output_tolerance(GLOBAL_TOL, 0, 1) == ("output", (1e-6, 1e-6))


def test_a_looser_global_tolerance_is_not_tightened_to_the_old_default():
    """ATOL = 2e-2 holds for the third output too (it used to be checked at 1e-3)."""
    tols = [("output", (2e-2, 0.0))]
    actual, expected = (_t(1.0), _t(1.0), _t(1.01)), (_t(1.0), _t(1.0), _t(1.0))
    assert validate_outputs(actual, expected, tols)["correct"] is True


def test_per_output_tolerances_must_cover_every_output():
    """Two declared tolerances for three outputs fail the comparison; they are not padded."""
    tols = [("out0", (1e-6, 0.0)), ("out1", (1e-6, 0.0))]
    same = (_t(1.0), _t(2.0), _t(3.0))
    res = validate_outputs(same, same, tols)
    assert res["correct"] is False and res["details"] == {"tolerance_count": "2 tolerances for 3 outputs"}
    full = tols + [("out2", (1e-1, 0.0))]
    assert validate_outputs((_t(1.0), _t(2.0), _t(3.05)), same, full)["correct"] is True
    assert validate_outputs((_t(1.0), _t(2.00001), _t(3.0)), same, full)["correct"] is False


def test_output_count_and_shape_mismatches_fail():
    """A missing output or another shape is a failed comparison."""
    assert validate_outputs((_t(1.0),), (_t(1.0), _t(2.0)), GLOBAL_TOL)["details"] == {"output_count": "1 vs 2"}
    res = validate_outputs(_t(1.0, 2.0), _t(1.0), GLOBAL_TOL)
    assert res["correct"] is False and "output_shape" in res["details"]


# --------------------------------------------------------------------------- NaN and signed infinity
@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (float("inf"), float("-inf")),
        (float("nan"), float("inf")),
        (float("inf"), float("nan")),
        (float("-inf"), 1.0),
        (1.0, float("nan")),
    ],
)
def test_nan_and_signed_infinity_are_different_values(actual, expected):
    """The reviewer's cases: +inf vs -inf and NaN vs +inf are not equal."""
    res = validate_outputs(_t(actual, 1.0), _t(expected, 1.0), GLOBAL_TOL)
    assert res["correct"] is False and res["details"] == {"output_inf_mismatch": 1}


def test_matching_non_finite_values_pass_and_finite_ones_are_still_checked():
    """Equal NaN / +inf / -inf positions pass; the finite elements keep their tolerance."""
    special = (float("nan"), float("inf"), float("-inf"))
    assert validate_outputs(_t(*special, 1.0), _t(*special, 1.0), GLOBAL_TOL)["correct"] is True
    res = validate_outputs(_t(*special, 1.5), _t(*special, 1.0), GLOBAL_TOL)
    assert res["correct"] is False and res["details"]["total_elements"] == 1
    only = validate_outputs(_t(float("nan")), _t(float("nan")), GLOBAL_TOL)
    assert only["correct"] is True and only["details"]["total_elements"] == 0


def test_inf_tolerant_skips_non_finite_positions_only():
    """With the tolerant policy a non-finite mismatch is skipped; a finite error still fails."""
    assert validate_outputs(_t(float("inf"), 1.0), _t(float("nan"), 1.0), GLOBAL_TOL, True)["correct"] is True
    assert validate_outputs(_t(float("inf"), 1.5), _t(float("nan"), 1.0), GLOBAL_TOL, True)["correct"] is False


def test_integer_outputs_are_compared_exactly():
    """Index outputs with zero tolerances must match exactly."""
    tols = [("output", (0.0, 0.0))]
    a = torch.tensor([3, 1, 2])
    assert validate_outputs(a, a.clone(), tols)["correct"] is True
    assert validate_outputs(a, torch.tensor([3, 2, 1]), tols)["correct"] is False


@pytest.mark.parametrize(("dtype", "value"), [("int32", 2**24), ("int64", 2**53)])
def test_adjacent_large_integers_keep_their_difference(dtype, value):
    """Adjacent large integers still differ by one and obey the declared tolerance."""
    a = torch.tensor([value + 1], dtype=getattr(torch, dtype))
    b = torch.tensor([value], dtype=getattr(torch, dtype))
    res = validate_outputs(a, b, [("output", (0.0, 0.0))])
    assert res == {"correct": False, "max_abs_error": 1.0, "details": {"total_oot": 1, "total_elements": 1}}
    assert validate_outputs(a, b, [("output", (1.0, 0.0))])["correct"] is True
    assert validate_outputs(a, b, [("output", (0.0, 1 / value))])["correct"] is True


def test_int64_difference_does_not_overflow():
    """Opposite signed extrema can have a difference larger than int64."""
    a, b = torch.tensor([-(2**63)]), torch.tensor([2**63 - 1])
    res = validate_outputs(a, b, [("output", (0.0, 0.0))])
    assert res["correct"] is False and res["max_abs_error"] == float(2**64 - 1)


def test_mixed_integer_and_float_outputs_keep_the_integer_value():
    """A rounded floating-point value fails an exact comparison to an int64."""
    a = torch.tensor([2**53 + 1], dtype=torch.int64)
    b = torch.tensor([2**53], dtype=torch.float64)
    res = validate_outputs(a, b, [("output", (0.0, 0.0))])
    assert res["correct"] is False and res["max_abs_error"] == 1.0


@pytest.mark.parametrize("fp64_is_golden", [True, False], ids=["fp64-golden", "fp64-candidate"])
def test_mixed_float32_and_float64_preserve_the_difference(fp64_is_golden):
    """FP64 differences smaller than one FP32 step still count toward the tolerance."""
    narrow = _t(1.0)
    wide = torch.tensor([1.000000001], dtype=torch.float64)
    actual, expected = (narrow, wide) if fp64_is_golden else (wide, narrow)
    result = validate_outputs(actual, expected, [("output", (1e-12, 0.0))])
    assert result["correct"] is False
    assert result["max_abs_error"] == pytest.approx(1e-9)
    assert result["details"] == {"total_oot": 1, "total_elements": 1}
    assert validate_outputs(actual, expected, [("output", (0.0, 2e-9))])["correct"] is True


# --------------------------------------------------------------------------- the generated adapter
def test_flush_l2_cache_reduces_large_buffer_and_skips_without_npu(monkeypatch):
    """``flush_l2_cache`` exceeds 192 MiB by default, returns a scalar on a device, and is a no-op without NPU."""
    assert L2_FLUSH_BYTES > 192 * 1024 * 1024
    scalar = flush_l2_cache(size_bytes=16, device="cpu")
    assert isinstance(scalar, torch.Tensor) and scalar.ndim == 0
    monkeypatch.setattr(torch, "npu", None, raising=False)
    assert flush_l2_cache(size_bytes=16) is None


@pytest.mark.parametrize(
    ("soc", "expected_mib"),
    [
        ("Ascend910B2", 196),
        ("Ascend910B4", 100),
        ("Ascend910B4-1", 172),
        ("Ascend910_9391", 196),
        ("Ascend910_9362", 172),
        ("Ascend950DT_9591", 132),
        ("Ascend910A", 36),
        ("Ascend310P3", 20),
        ("Ascend310B1", 8),
        (None, 256),
        ("UnknownFutureSoC", 256),
    ],
)
def test_l2_flush_bytes_for_soc_matches_architecture_table(soc, expected_mib):
    """SoC lookup returns L2_SIZE plus 4 MiB margin per architecture, falling back to 256 MiB."""
    assert L2_FLUSH_MARGIN_BYTES == 4 * 1024 * 1024
    assert l2_flush_bytes_for_soc(soc, query_cann=False) == expected_mib * 1024 * 1024


def test_the_generated_adapter_uses_the_shared_comparison(tmp_path):
    """Every candidate's measurement script calls ``validate_outputs`` with the test's tolerances."""
    spec = load_kernel(*write_toy_triple(tmp_path))
    text = _measure_text(spec)
    assert "from config_search import output_compare as _cmp" in text
    assert "_cmp.validate_outputs(actual, expected, OUTPUT_TOLS, INF_TOLERANT)" in text
    assert "with torch.no_grad():" in text
    assert "_ = _cmp.flush_l2_cache()" in text
    assert "(1e-3, 1e-3)" not in text and "OUTPUT_TOLS = [['output', [0.001, 0.001]]]" in text
    compile(text, "_measure.py", "exec")


def _make_flush_spy(events, grad_states):
    """Record ``flush_l2_cache`` calls and grad state without allocating a 256 MiB tensor on CPU."""

    def _spy(*_args, **_kwargs):
        events.append("flush_l2_cache")
        grad_states["flush_l2_cache"] = torch.is_grad_enabled()
        return None

    return _spy


def _install_measure_stubs(spec, monkeypatch, events, grad_states):
    """Stub golden, ``pypto``, ``torch.npu``, ``flush_l2_cache`` and ``perf_analyzer_meas`` for CPU tests."""
    import sys
    import types
    import config_search.output_compare as cmp_mod
    import config_search.perf_analyzer_meas as pa_mod

    golden_mod = types.ModuleType(spec.golden_module)

    def _fake_golden(x):
        events.append("golden")
        grad_states["golden"] = torch.is_grad_enabled()
        return (x * 2.0, x + 1.0)

    setattr(golden_mod, spec.golden_name, _fake_golden)
    monkeypatch.setitem(sys.modules, spec.golden_module, golden_mod)

    pypto_mod = types.ModuleType("pypto")

    def _set_debug_options(**kw):
        events.append(f"debug_mode:{kw.get('runtime_debug_mode')}")

    setattr(pypto_mod, "set_debug_options", _set_debug_options)
    monkeypatch.setitem(sys.modules, "pypto", pypto_mod)

    def _sync():
        events.append("sync")

    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(synchronize=_sync), raising=False)
    monkeypatch.setattr(cmp_mod, "flush_l2_cache", _make_flush_spy(events, grad_states))

    def _parse_span(_dir):
        return {"device_span_us": 12.5, "aic_span_us": 10.0, "aiv_span_us": 12.5, "bubble_log_path": "b.log"}

    def _provenance():
        return {"measurement_skill": "perf-analyzer"}

    monkeypatch.setattr(pa_mod, "parse_device_span", _parse_span)
    monkeypatch.setattr(pa_mod, "measurement_provenance", _provenance)


def _load_measure_module(tmp_path, monkeypatch, golden=None):
    """Compile generated ``_measure.py`` with CPU stubs; return ``(measure_payload, events, grad_states)``."""
    events: list[str] = []
    grad_states: dict[str, bool] = {}
    spec = load_kernel(*write_toy_triple(tmp_path))
    _install_measure_stubs(spec, monkeypatch, events, grad_states)
    ns: dict[str, object] = {"__file__": str(tmp_path / "_measure.py")}
    exec(compile(_measure_text(spec), "_measure.py", "exec"), ns)
    if golden is not None:
        ns[spec.golden_name] = golden
    return ns.get("measure_payload"), events, grad_states


def test_golden_view_survives_a_wrong_in_place_kernel(tmp_path, monkeypatch):
    """A candidate must not rewrite the tensor view used as its expected result."""
    def golden(x):
        return x.view_as(x)

    def inputs():
        return ((_t(1.0),), {})

    def wrong_kernel(payload):
        return payload[0][0].add_(4)

    measure, _, _ = _load_measure_module(tmp_path, monkeypatch, golden)
    result = measure((inputs, wrong_kernel), output_dir=str(tmp_path))
    assert result["correctness"] is False
    assert math.isclose(result["max_abs_error"], 4.0)


def test_golden_mutation_does_not_change_nested_keyword_inputs(tmp_path, monkeypatch):
    """The golden sees repeated tensor arguments but cannot modify the kernel's inputs."""
    def golden(x, *, extra):
        assert extra["items"][0] is x
        return extra["items"][1].add_(x)

    def inputs():
        x = _t(3.0)
        return ((x,), {"extra": {"items": [x, _t(1.0)]}})

    def kernel(payload):
        args, kw = payload
        return kw["extra"]["items"][1] + args[0]

    measure, _, _ = _load_measure_module(tmp_path, monkeypatch, golden)
    result = measure((inputs, kernel), output_dir=str(tmp_path))
    assert result["correctness"] is True


def test_generated_measure_wrapper_order_and_no_grad(tmp_path, monkeypatch):
    """Golden, L2 cache flush, and sync run before the profiled kernel under no-grad."""
    measure_payload, events, grad_states = _load_measure_module(tmp_path, monkeypatch)

    def _make_inputs():
        events.append("make_inputs")
        grad_states["make_inputs"] = torch.is_grad_enabled()
        return ((_t(1.0, 2.0),), {})

    def _call_kernel(inp):
        events.append("call_kernel")
        grad_states["call_kernel"] = torch.is_grad_enabled()
        (x,), _kw = inp
        return (x * 2.0, x + 1.0)

    res = measure_payload((_make_inputs, _call_kernel), output_dir=str(tmp_path))
    assert math.isclose(res.get("is_valid", 0.0), 1.0)
    assert res.get("correctness") is True and math.isclose(res.get("device_span_us", 0.0), 12.5)
    assert events == [
        "make_inputs",
        "golden",
        "flush_l2_cache",
        "sync",
        "debug_mode:1",
        "call_kernel",
        "sync",
        "debug_mode:0",
    ]
    assert all(enabled is False for enabled in grad_states.values())


def test_generated_measure_wrapper_resets_debug_mode_on_error(tmp_path, monkeypatch):
    """Debug mode is reset in the cleanup block when the kernel raises."""
    measure_payload, events, grad_states = _load_measure_module(tmp_path, monkeypatch)

    def _make_inputs():
        return ((_t(1.0, 2.0),), {})

    def _boom(_inp):
        events.append("call_kernel")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        measure_payload((_make_inputs, _boom), output_dir=str(tmp_path))
    assert events[-2:] == ["call_kernel", "debug_mode:0"]
    assert grad_states["golden"] is False
