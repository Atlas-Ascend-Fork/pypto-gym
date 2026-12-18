# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Input-integrity holes reported on cann/pypto-gym#489 (2026-11-23, lim-jiunnbin).

Freezing the SOURCE of `make_inputs` is not enough to freeze the WORKLOAD:

* the AST hash covers the function body but not the values it captures, so changing an
  enclosing `SIZE` shrinks the workload with an unchanged fingerprint;
* `call_kernel(inputs)` runs BEFORE `golden(inputs)`, so a candidate that mutates the
  inputs dict makes the reference agree with its own altered problem.

Both reproductions below are the reviewer's, on CPU.
"""

from __future__ import annotations

import pytest
import torch

from gigaevo.npu.pypto_devspan import (
    captured_values_fingerprint,
    golden_from_pristine,
)


def _entrypoint(size):
    """Mimic a baseline: make_inputs is a closure over an enclosing setting.
    """

    def make_inputs():
        x = torch.ones(size, size)
        return {"x": x}

    return make_inputs


def test_changing_a_captured_setting_changes_the_fingerprint():
    """The reviewer's case: body identical, enclosing SIZE 64 -> 1.
    """
    big = _entrypoint(64)
    small = _entrypoint(1)
    assert captured_values_fingerprint(big) != captured_values_fingerprint(small)


def test_identical_captured_settings_fingerprint_the_same():
    assert captured_values_fingerprint(_entrypoint(64)) == captured_values_fingerprint(
        _entrypoint(64)
    )


def test_golden_is_computed_from_inputs_the_kernel_cannot_have_touched():
    """The reviewer's case: call_kernel aliases k onto q, so a post-call golden agrees.

    q=[[1,2]], k=[[3,4]]: the honest answer is q @ k.T = 11; the tampered one is 5.
    """
    q = torch.tensor([[1.0, 2.0]])
    k = torch.tensor([[3.0, 4.0]])
    inputs = {"q": q, "k": k}

    def call_kernel(inp):
        inp["k"] = inp["q"]  # mutate the shared dict
        return inp["q"] @ inp["k"].T  # -> 5

    def golden(inp):
        return inp["q"] @ inp["k"].T

    ref = golden_from_pristine(golden, inputs)  # must be bound to the ORIGINAL inputs
    out = call_kernel(inputs)

    assert float(out) == 5.0
    assert float(ref) == 11.0, (
        "golden must reflect the original workload, not the mutated one"
    )


def test_pristine_golden_survives_in_place_tensor_mutation():
    x = torch.ones(4)
    inputs = {"x": x}

    def golden(inp):
        return inp["x"] * 2

    ref = golden_from_pristine(golden, inputs)
    inputs["x"].zero_()  # in-place, same object
    assert torch.allclose(ref, torch.full((4,), 2.0))


def test_measurer_rejects_a_shrunk_captured_setting_end_to_end(tmp_path):
    """Full scoring path: baseline says SIZE = 64; candidate keeps the body, sets SIZE = 1.
    Must be rejected BEFORE any device work (the gate fires before `import pypto`).
    """
    from gigaevo.npu.pypto_devspan import PyptoDevspanMeasurer

    src = tmp_path / "baseline.py"
    src.write_text(
        "import torch\n"
        "def entrypoint():\n"
        "    SIZE = 64\n"
        "    def make_inputs():\n"
        "        x = torch.ones(SIZE, SIZE)\n"
        "        return {'x': x}\n"
        "    def call_kernel(inputs):\n"
        "        return inputs['x']\n"
        "    return make_inputs, call_kernel\n",
        encoding="utf-8",
    )
    measurer = PyptoDevspanMeasurer(
        golden=lambda i: i["x"], pypto_reference_baseline=str(src)
    )

    tampered = (
        "import torch\n"
        "def entrypoint():\n"
        "    SIZE = 1\n"
        "    def make_inputs():\n"
        "        x = torch.ones(SIZE, SIZE)\n"
        "        return {'x': x}\n"
        "    def call_kernel(inputs):\n"
        "        raise AssertionError('must not be timed')\n"
        "    return make_inputs, call_kernel\n"
    )
    ns: dict = {}
    exec(compile(tampered, str(tmp_path / "cand.py"), "exec"), ns)
    payload = ns["entrypoint"]()
    metrics = measurer(payload)
    assert metrics["is_valid"] == 0.0 and metrics["fitness"] == 0.0


def test_measurer_still_accepts_the_unchanged_baseline_at_the_gate(
    tmp_path, monkeypatch
):
    """An unchanged workload reaches the device path on both CPU and NPU hosts.
    """
    import sys

    from gigaevo.npu.pypto_devspan import PyptoDevspanMeasurer

    monkeypatch.setitem(sys.modules, "pypto", None)

    code = (
        "import torch\n"
        "def entrypoint():\n"
        "    SIZE = 64\n"
        "    def make_inputs():\n"
        "        x = torch.ones(SIZE, SIZE)\n"
        "        return {'x': x}\n"
        "    def call_kernel(inputs):\n"
        "        return inputs['x']\n"
        "    return make_inputs, call_kernel\n"
    )
    src = tmp_path / "baseline.py"
    src.write_text(code, encoding="utf-8")
    measurer = PyptoDevspanMeasurer(
        golden=lambda i: i["x"], pypto_reference_baseline=str(src)
    )
    ns: dict = {}
    exec(compile(code, str(src), "exec"), ns)
    with pytest.raises(ModuleNotFoundError, match="pypto"):
        measurer(ns["entrypoint"]())


def test_a_name_the_baseline_assigns_twice_is_not_frozen(tmp_path):
    """Tile parameters are reassigned and a candidate is meant to change them; freezing a
    name with no single source value would reject legitimate mutants.
    """
    from gigaevo.npu.pypto_devspan import literal_settings_from_source

    src = tmp_path / "b.py"
    src.write_text("SIZE = 64\nTILE = 16\nTILE = 32\n", encoding="utf-8")
    got = literal_settings_from_source(str(src), {"SIZE", "TILE"})
    assert "SIZE" in got
    assert "TILE" not in got


def test_every_shipped_baseline_still_passes_its_own_captured_settings_gate():
    """A baseline must never be rejected against itself.
    """
    import pathlib

    from gigaevo.npu.pypto_devspan import literal_settings_from_source

    probs = sorted(pathlib.Path("problems").glob("pypto*"))
    if not probs:
        pytest.skip("problems/ not present")
    for d in probs:
        b = d / "initial_programs" / "baseline.py"
        if not b.exists():
            continue
        frozen = literal_settings_from_source(
            str(b), {"B", "bs_tile", "D_tile", "SIZE"}
        )
        for amb in ("B", "bs_tile", "D_tile"):
            if amb in frozen:
                src = b.read_text(encoding="utf-8", errors="replace")
                assert src.count(f"\n{amb} = ") + src.count(f"    {amb} = ") <= 1, (
                    f"{d.name}: {amb} frozen despite multiple assignments"
                )


@pytest.fixture
def cann_device(monkeypatch):
    """The CANN measurer on a fake device: profiler sessions, calls and flushes are logged.
    """
    import sys
    from types import SimpleNamespace

    from gigaevo.npu import pypto_devspan_dynamic

    events, trace_paths = [], []

    class Profiler:
        def __init__(self, **options):
            self.options = options

        def __enter__(self):
            events.append("session+")
            return self

        def __exit__(self, *args):
            events.append("session-")
            self.options["on_trace_ready"](self)

        def step(self):
            pass

    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False
    )
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            profiler=SimpleNamespace(
                profile=Profiler,
                _ExperimentalConfig=lambda **kwargs: None,
                ProfilerLevel=SimpleNamespace(Level1=1),
                AiCMetrics=SimpleNamespace(PipeUtilization=1),
                ProfilerActivity=SimpleNamespace(NPU=1, CPU=2),
                tensorboard_trace_handler=lambda path, **kwargs: (
                    lambda _: trace_paths.append(path)
                ),
            )
        ),
    )
    monkeypatch.setattr(
        pypto_devspan_dynamic, "_find_kernel_details", lambda _: "fixture"
    )
    monkeypatch.setattr(
        pypto_devspan_dynamic, "_read_compute_rows", lambda _: [(0.0, 8.0, 0.0, 8.0)]
    )
    monkeypatch.setattr(
        pypto_devspan_dynamic, "_flush_l2", lambda device: events.append("flush")
    )

    def make_inputs():
        events.append("make_inputs")
        return {"x": torch.ones(2), "output": torch.zeros(2)}

    def reference(inputs):
        events.append("golden")
        return 2 * inputs["x"]

    return events, trace_paths, make_inputs, reference


def test_dynamic_measurement_disqualifies_mutated_readonly_inputs(cann_device):
    from gigaevo.npu import pypto_devspan_dynamic

    events, trace_paths, make_inputs, reference = cann_device

    def call_kernel(inputs):
        events.append("call")
        inputs["x"].zero_()
        return inputs["output"].fill_(2)

    measured = pypto_devspan_dynamic.measure_devspan(
        (make_inputs, call_kernel), reference, pypto_readonly_input_keys=("x",)
    )
    assert measured["device_span_us"] == 8
    assert (
        measured["inputs_preserved"] == measured["is_valid"] == measured["fitness"] == 0
    )
    assert len(trace_paths) == 1  # one profiling window
    assert (
        pypto_devspan_dynamic.measure_devspan((make_inputs, call_kernel), reference)[
            "is_valid"
        ]
        == 1
    )


# What one measurement of the CANN measurer does, in order: the unprofiled warm-ups — the first compiles the
# kernel — and the L2 flush stay outside the profiling window; the one profiled call is inside it.
ONE_PROFILED_CALL = [
    "make_inputs",
    "golden",
    "call",
    "call",
    "flush",
    "session+",
    "call",
    "session-",
]


def test_cann_profiles_one_call_after_unprofiled_warmups_and_flush(cann_device):
    """The profiling window is the profiler context alone. The warm-up calls — the first
    compiles the kernel — and the L2 flush stay outside it; the flush is what keeps the
    write-backs of everything the earlier calls left dirty out of the window.
    """
    from gigaevo.npu import pypto_devspan_dynamic

    events, trace_paths, make_inputs, reference = cann_device

    def call_kernel(inputs):
        events.append("call")
        return inputs["output"].fill_(2)

    measured = pypto_devspan_dynamic.measure_devspan(
        (make_inputs, call_kernel), reference
    )
    assert events == ONE_PROFILED_CALL
    assert len(trace_paths) == 1
    assert measured["device_span_us"] == 8


@pytest.mark.parametrize("asked", [0, 1, 2, 3, 5])
def test_cann_does_the_swimlane_measurers_warmup_count(cann_device, asked):
    """`pypto_warmup_iters` is one knob for both measurers, never below 1: the CANN measurer
    runs as many unprofiled calls as the swimlane measurer runs unmeasured ones, so that
    in both the compile is a call of its own, outside the measured one.
    """
    from gigaevo.npu import pypto_devspan_dynamic
    from gigaevo.npu.pypto_devspan import (
        DEFAULT_PYPTO_WARMUP_ITERS,
        PyptoDevspanMeasurer,
        pypto_warmup_calls,
    )

    events, _, make_inputs, reference = cann_device

    def call_kernel(inputs):
        events.append("call")
        return inputs["output"].fill_(2)

    events.clear()
    measured = pypto_devspan_dynamic.measure_devspan(
        (make_inputs, call_kernel), reference, pypto_warmup_iters=asked
    )
    unprofiled = events.count("call") - 1  # less the one profiled call
    assert unprofiled == pypto_warmup_calls(asked) == max(1, asked)
    assert events[-3:] == ["session+", "call", "session-"]
    assert measured["device_span_us"] == 8
    measurer = pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer(
        golden=reference, pypto_warmup_iters=asked
    )
    assert measurer.pypto_warmup_iters == pypto_warmup_calls(asked)
    assert (
        pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer(golden=reference).pypto_warmup_iters
        == PyptoDevspanMeasurer(golden=reference).pypto_warmup_iters
        == DEFAULT_PYPTO_WARMUP_ITERS
        == 2
    )


def test_the_cann_only_option_never_touches_debug_mode(cann_device, monkeypatch):
    """The option exists to measure with debug mode off. The CANN measurer must not call
    `pypto.set_debug_options` at all — with `pypto` unimportable it still measures.
    """
    import sys

    from gigaevo.npu import pypto_devspan_dynamic

    events, trace_paths, make_inputs, reference = cann_device
    monkeypatch.setitem(sys.modules, "pypto", None)

    def call_kernel(inputs):
        events.append("call")
        return inputs["output"].fill_(2)

    measured = pypto_devspan_dynamic.measure_devspan((make_inputs, call_kernel), reference)
    assert measured["is_valid"] == 1.0
    assert measured["device_span_us"] == 8
    assert events == ONE_PROFILED_CALL


def test_cann_flush_is_a_switch(cann_device):
    from gigaevo.npu import pypto_devspan_dynamic

    events, trace_paths, make_inputs, reference = cann_device

    def call_kernel(inputs):
        events.append("call")
        return inputs["output"].fill_(2)

    pypto_devspan_dynamic.measure_devspan(
        (make_inputs, call_kernel), reference, pypto_flush_l2=False
    )
    assert "flush" not in events
    assert events.count("call") == 3 and len(trace_paths) == 1  # two warm-ups, one profiled
