#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Six Sparse MLA shape tests and device-kernel-only Torch benchmark.

Run pytest from the repository root, or this file with ``accuracy`` / ``bench``.
Each profiling context contains repeated calls with verified task sequences.
PyPTO selects its main kernel; Torch sums every device kernel in each call.
No Python elapsed time, host dispatch time or device-kernel gaps are counted.
"""

import argparse
import csv
import importlib.util
import json
import logging
import os
import statistics
import sys
from functools import partial
from pathlib import Path

import pytest
import torch
import torch_npu

# Pytest receives op_kernel/ from the repository conftest.py.
# The command-line benchmark uses the same public entry.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_kernel"))

from sparse_flash_mla import sparse_flash_mla

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sparse_flash_mla_golden", ROOT / "tests/assets/gen_golden.py")
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)
pytestmark = pytest.mark.soc("950")


logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
_LOG = logging.getLogger(__name__)


def require_a5():
    """Select the requested Ascend 950 device for this test."""
    torch.set_num_threads(4)
    device = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
    torch.npu.set_device(device)
    if "Ascend950" not in torch.npu.get_device_name(device):
        pytest.skip("requires Ascend 950")
    torch.npu.matmul.allow_hf32 = False
    return f"npu:{device}"


def _run_case(tokens, kv_tokens):
    device = require_a5()
    cpu_inputs = golden.make_inputs(tokens, kv_tokens)
    inputs = tuple(t.to(device) for t in cpu_inputs)
    op = sparse_flash_mla
    actual = op(*inputs, golden.SCALE)
    expected = golden.reference(*inputs)
    torch.npu.synchronize()
    metrics = golden.assert_close(actual, expected)
    first = tuple(t.cpu() for t in actual)
    for _ in range(2):
        result = op(*inputs, golden.SCALE)
        torch.npu.synchronize()
        assert len(first) == len(result)
        assert all(torch.equal(first[i], result[i].cpu()) for i in range(len(first)))
    _LOG.info("[s%d_kv%d] %s", tokens, kv_tokens, metrics)
    del actual, expected, inputs, cpu_inputs, first
    torch.npu.empty_cache()
    return metrics


def test_s4096_kv32768():
    """Compare the 4096-query, 32768-KV shape against Torch."""
    _run_case(4096, 32768)


def test_s4096_kv65536():
    """Compare the 4096-query, 65536-KV shape against Torch."""
    _run_case(4096, 65536)


def test_s4096_kv131072():
    """Compare the 4096-query, 131072-KV shape against Torch."""
    _run_case(4096, 131072)


def test_s4096_kv262144():
    """Compare the 4096-query, 262144-KV shape against Torch."""
    _run_case(4096, 262144)


def test_s4096_kv524288():
    """Compare the 4096-query, 524288-KV shape against Torch."""
    _run_case(4096, 524288)


def test_s8192_kv1048576():
    """Compare the 8192-query, 1048576-KV shape against Torch."""
    _run_case(8192, 1048576)


def profile_calls(call, output_dir, main_kernel_only, repeats):
    """Attribute identical task sequences to calls without host-time heuristics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    handler = torch_npu.profiler.tensorboard_trace_handler(str(output_dir))
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=handler,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as profiler:
        for _ in range(repeats):
            result = call()
            torch.npu.synchronize()
        profiler.step()
    paths = list(output_dir.rglob("kernel_details.csv"))
    assert len(paths) == 1, paths
    with paths[0].open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert rows, "no device kernels collected"
    rows.sort(key=lambda row: float(row["Start Time(us)"]))
    if main_kernel_only:
        rows = [row for row in rows if "sparse_flash_mla" in row["Name"].lower()]
        assert len(rows) == repeats, "unexpected main-kernel count"
    assert len(rows) % repeats == 0, "incomplete device task sequences"
    count = len(rows) // repeats
    names = [row["Name"] for row in rows[:count]]
    durations = []
    for repeat in range(repeats):
        start = repeat * count
        end = start + count
        selected = rows[start:end]
        assert [row["Name"] for row in selected] == names, "device task sequence changed"
        duration = sum(float(row["Duration(us)"]) for row in selected)
        assert duration > 0
        durations.append(duration)
    return durations, [count] * repeats, result


def benchmark(output_dir, cases=golden.CASES, warmup=5, repeats=7):
    """Measure seven repeated device-only calls per implementation and shape."""
    device = require_a5()
    op = sparse_flash_mla
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for case_index, (tokens, kv_tokens) in enumerate(cases):
        name = f"s{tokens}_kv{kv_tokens}"
        inputs = tuple(t.to(device) for t in golden.make_inputs(tokens, kv_tokens))
        calls = {"PyPTO": partial(op, *inputs, golden.SCALE), "Torch": partial(golden.reference, *inputs)}
        for call in calls.values():
            for _ in range(warmup):
                result = call()
            torch.npu.synchronize()
        values = {key: [] for key in calls}
        counts = {key: [] for key in calls}
        ordered_calls = list(calls.items())
        if case_index % 2 != 0:
            ordered_calls.reverse()
        for key, call in ordered_calls:
            samples, kernel_counts, result = profile_calls(
                call, output_dir / name / key, key == "PyPTO", repeats
            )
            values[key] = samples
            counts[key] = kernel_counts
        record = {
            "case": name,
            "T1": tokens,
            "T2": kv_tokens,
            "samples_us": values,
            "kernels_per_call": counts,
            "median_us": {k: statistics.median(v) for k, v in values.items()},
        }
        record["torch_over_pypto"] = record["median_us"]["Torch"] / record["median_us"]["PyPTO"]
        records.append(record)
        (output_dir / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        _LOG.info("BENCH %s", json.dumps(record))
        del calls, inputs, result
        torch.npu.empty_cache()
    return records


def main():
    """Run six-case accuracy checks or device-only profiling from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["accuracy", "bench"])
    parser.add_argument("--kv-tokens", type=int)
    parser.add_argument("--output-dir", default="/tmp/sparse_flash_mla_bench")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    cases = [c for c in golden.CASES if args.kv_tokens is None or c[1] == args.kv_tokens]
    if args.action == "bench":
        benchmark(args.output_dir, cases, args.warmup, args.repeats)
    else:
        for tokens, kv_tokens in cases:
            _run_case(tokens, kv_tokens)


if __name__ == "__main__":
    main()
