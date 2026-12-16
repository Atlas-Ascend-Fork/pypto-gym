# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the six mega_compressor cases with pytest, or use accuracy / bench on Ascend 950."""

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
from tempfile import mkdtemp

import pytest
import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "op_kernel"))

from mega_compressor import mega_compressor

_spec = importlib.util.spec_from_file_location("mega_compressor_golden", ROOT / "tests/assets/gen_golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)
pytestmark = pytest.mark.soc("950")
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


def _run_case(name):
    """Check the public entry against the CPU reference and repeat with the original cache."""
    device = require_a5()
    args, kwargs, prior, expected = golden.make_inputs(name, device)
    state = prior.to(device)
    out = mega_compressor(*args, state, **kwargs).cpu()
    cache = state.cpu()
    metrics = golden.check(out, cache, prior, expected)
    for _ in range(2):
        state = prior.to(device)
        repeated = mega_compressor(*args, state, **kwargs).cpu()
        assert torch.equal(out.view(torch.int16), repeated.view(torch.int16))
        assert torch.equal(cache.view(torch.int32), state.cpu().view(torch.int32))
    _LOG.info("[%s] %s", name, metrics)
    return metrics


def test_decode_r1():
    _run_case("decode_r1")


def test_decode_r2():
    _run_case("decode_r2")


def test_decode_r2_odd():
    _run_case("decode_r2_odd")


def test_prefill_r1():
    _run_case("prefill_r1")


def test_prefill_r2():
    _run_case("prefill_r2")


def test_prefill_r2_odd():
    _run_case("prefill_r2_odd")


def profile_calls(call, weights, prior, directory, pro, warmup, repeats):
    """Rotate the weights and allocate a fresh cache per call outside the measured region."""
    states = [prior.clone() for _ in range(warmup + repeats)]
    for i in range(warmup):
        call(*weights[i % len(weights)], states[i])
    torch.npu.synchronize()
    handler = torch_npu.profiler.tensorboard_trace_handler(str(directory))
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=handler,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as profiler:
        for i in range(warmup, warmup + repeats):
            call(*weights[i % len(weights)], states[i])
            torch.npu.synchronize()
        profiler.step()
    paths = list(directory.rglob("kernel_details.csv"))
    assert len(paths) == 1, paths
    with paths[0].open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: float(row["Start Time(us)"]))
    assert rows and len(rows) % repeats == 0, "incomplete device task sequences"
    count = len(rows) // repeats
    names = [row["Name"] for row in rows[:count]]
    durations = []
    for i in range(0, len(rows), count):
        end = i + count
        group = rows[i:end]
        assert [row["Name"] for row in group] == names, "device task sequence changed"
        if pro:
            assert count == 1 and "mega_compressor_kernel" in names[0], names
            assert (int(group[0]["Block Num"]), int(group[0]["Mix Block Num"])) == (32, 64)
        duration = sum(float(row["Duration(us)"]) for row in group)
        assert duration > 0
        durations.append(duration)
    return durations, names


def benchmark(output_dir, cases=golden.CASES, warmup=32, repeats=32):
    """Measure the Pro kernel and the full Torch device sequence for each case."""
    device = require_a5()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = Path(mkdtemp(prefix="traces_", dir=output_dir))
    records = []
    for index, name in enumerate(cases):
        batch, seq, ratio, start = golden.CASES[name]
        (x, wk, wg), kwargs, prior, expected = golden.make_inputs(name, device)
        pro = partial(mega_compressor, x, **kwargs)
        torch_ref = partial(golden.torch_typical, x, gamma=kwargs["norm_weight"], ratio=ratio, start=start)
        calls = [("Pro", pro), ("Torch", torch_ref)]
        if index % 2:
            calls.reverse()
        weights = [(wk.clone(), wg.clone()) for _ in range(32)]
        initial = prior.to(device)
        samples, tasks = {}, {}
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            for key, call in calls:
                state = initial.clone()
                out = call(wk, wg, state)
                golden.check(out.cpu(), state.cpu(), prior, expected)
                samples[key], tasks[key] = profile_calls(
                    call, weights, initial, trace_dir / name / key, key == "Pro", warmup, repeats
                )
        medians = {k: statistics.median(v) for k, v in samples.items()}
        record = {
            "case": name,
            "B": batch,
            "S": seq,
            "r": ratio,
            "start_pos": start,
            "warmup": warmup,
            "repeats": repeats,
            "samples_us": samples,
            "tasks": tasks,
            "min_us": {k: min(v) for k, v in samples.items()},
            "median_us": medians,
            "torch_over_pro": medians["Torch"] / medians["Pro"],
        }
        records.append(record)
        (output_dir / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        _LOG.info("[%s] median (us) %s, Torch/Pro %.3fx", name, medians, record["torch_over_pro"])
    return records


def main():
    """Run all reported cases or select one by name."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["accuracy", "bench"])
    parser.add_argument("--case", choices=golden.CASES)
    parser.add_argument("--output-dir", default="/tmp/mega_compressor_bench")
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=32)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be non-negative and repeats must be positive")
    cases = [args.case] if args.case else golden.CASES
    if args.action == "bench":
        benchmark(args.output_dir, cases, args.warmup, args.repeats)
    else:
        for name in cases:
            _run_case(name)


if __name__ == "__main__":
    main()
