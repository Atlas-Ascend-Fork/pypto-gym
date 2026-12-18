# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The swimlane measurement protocol on a fake device: what runs, and in which order.
"""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

import gigaevo.npu.pypto_devspan as m


@pytest.fixture
def device(monkeypatch):
    """The device and the profiler become an event log; each call writes a swimlane file.
    """
    if getattr(torch, "npu", None) is None:
        pytest.skip("torch_npu not installed")
    events = []
    monkeypatch.setenv("TILE_FWK_OUTPUT_DIR", "unused")
    monkeypatch.setitem(
        sys.modules,
        "pypto",
        SimpleNamespace(set_debug_options=lambda **kwargs: None),
    )
    monkeypatch.setattr(torch.npu, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(m, "_flush_l2", lambda device: events.append("flush"))
    monkeypatch.setattr(m, "_parse_swimlane", lambda path: (10.0, 4.0, 6.0, 2, 2))

    def swimlane(out_dir):
        path = os.path.join(out_dir, "merged_swimlane.json")
        return {path} if os.path.exists(path) else set()

    monkeypatch.setattr(m, "_swimlanes", swimlane)
    monkeypatch.setattr(
        m, "_wait_for_new", lambda out_dir, seen: list(swimlane(out_dir) - seen)
    )

    def call_kernel(inputs):
        # Every profiled exec rewrites the swimlane file with its own events. The
        # measurer drops the warm-ups' file before the measured call, which therefore
        # finds none — unlike warm-ups 2..n, which find the previous call's file.
        had_file = bool(swimlane(os.environ["TILE_FWK_OUTPUT_DIR"]))
        first = "call" not in events
        events.append("measured" if not had_file and not first else "call")
        path = os.path.join(os.environ["TILE_FWK_OUTPUT_DIR"], "merged_swimlane.json")
        with open(path, "w") as f:
            f.write("swimlane")
        return inputs["x"] * 2

    return events, call_kernel


def measure(events, call_kernel, **kwargs):
    return m.measure_devspan(
        (lambda: {"x": torch.ones(4)}, call_kernel),
        lambda inputs: events.append("golden") or inputs["x"] * 2,
        **kwargs,
    )


def test_golden_then_two_warmups_then_the_flush_then_one_measured_call(device):
    events, call_kernel = device
    metrics = measure(events, call_kernel)
    assert events == ["golden", "call", "call", "flush", "measured"]
    assert metrics["is_valid"] == 1.0
    assert metrics["device_span_us"] == 10.0
    assert metrics["fitness"] == 1e5
    assert metrics["aic_span_us"] == 4.0
    assert metrics["aiv_span_us"] == 6.0


def test_pypto_warmup_iters_is_the_one_knob_for_the_warmup_count(device):
    events, call_kernel = device
    measure(events, call_kernel, pypto_warmup_iters=3)
    assert events == ["golden", "call", "call", "call", "flush", "measured"]


@pytest.mark.parametrize("asked", [0, 1, 2, 3, 5])
def test_the_count_never_drops_below_one_so_the_compile_is_never_the_measured_call(
    device, asked
):
    """The first call compiles the kernel; it must not be the measured call.
    """
    events, call_kernel = device
    measure(events, call_kernel, pypto_warmup_iters=asked)
    assert events.count("call") == max(1, asked)
    assert events[-2:] == ["flush", "measured"]


def test_the_swimlane_measurer_switches_debug_mode_on_for_the_call_and_off_afterwards(
    device, monkeypatch
):
    """The swimlane exists only under runtime_debug_mode=1, so the default measurer enables
    it before the first kernel call and restores 0 when the measurement ends.
    """
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "pypto",
        SimpleNamespace(set_debug_options=lambda **options: calls.append(options)),
    )
    events, call_kernel = device
    metrics = measure(events, call_kernel)
    assert metrics["is_valid"] == 1.0
    assert calls == [{"runtime_debug_mode": 1}, {"runtime_debug_mode": 0}]


def test_the_default_count_is_two():
    """`pypto_warmup_iters` is absent from the config, so this default is the single definition.
    """
    assert m.DEFAULT_PYPTO_WARMUP_ITERS == 2
    measurer = m.PyptoDevspanMeasurer(golden=lambda inputs: inputs)
    assert measurer.pypto_warmup_iters == 2
    assert m.PyptoDevspanMeasurer(golden=lambda inputs: inputs, pypto_warmup_iters=0).pypto_warmup_iters == 1


def test_without_the_flush_nothing_runs_between_the_warmups_and_the_measured_call(device):
    events, call_kernel = device
    measure(events, call_kernel, pypto_flush_l2=False)
    assert "flush" not in events
    assert events == ["golden", "call", "call", "measured"]


def test_a_declared_readonly_input_must_survive_the_calls(device):
    events, call_kernel = device
    metrics = measure(events, call_kernel, pypto_readonly_input_keys=("x",))
    assert metrics["inputs_preserved"] == 1.0
    assert metrics["is_valid"] == 1.0


def test_a_kernel_that_writes_a_declared_readonly_input_is_invalid(device):
    events, call_kernel = device

    def mutating(inputs):
        inputs["x"].add_(1)
        return call_kernel(inputs)

    metrics = measure(events, mutating, pypto_readonly_input_keys=("x",))
    assert metrics["inputs_preserved"] == 0.0
    assert metrics["is_valid"] == 0.0
    assert metrics["fitness"] == 0.0


def test_the_readonly_guard_is_opt_in(device):
    events, call_kernel = device
    assert "inputs_preserved" not in measure(events, call_kernel)
