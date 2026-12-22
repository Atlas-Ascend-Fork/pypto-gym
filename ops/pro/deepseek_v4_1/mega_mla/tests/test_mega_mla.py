# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Test Mega MLA with pytest or run accuracy / bench on Ascend 950."""

import argparse
import csv
import importlib.util
import json
import logging
import os
import shutil
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import pytest
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_kernel"))

from mega_mla import mega_mla

_spec = importlib.util.spec_from_file_location(
    "mega_mla_golden", Path(__file__).resolve().parent / "assets/gen_golden.py"
)
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)
pytestmark = pytest.mark.soc("950")
_LOG = logging.getLogger(__name__)
BF16_TFLOPS = 471.8592
BANDWIDTH_TBS = 1.6
# One two-round cycle alternates which implementation runs first.
CALL_ORDER = ("Pro", "Torch", "Torch", "Pro")


def require_a5():
    """Use the same 32 Cube and 64 Vector cores for both implementations."""
    torch.set_num_threads(4)
    device = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
    torch.npu.set_device(device)
    if "Ascend950" not in torch.npu.get_device_name(device):
        pytest.skip("requires Ascend 950")
    torch.npu.matmul.allow_hf32 = False
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    return stream


def _run_case(tokens, heads):
    """Compare both paths to CPU and check repeatability from a fresh window."""
    with torch.npu.stream(require_a5()):
        cpu = golden.make_inputs(tokens, heads)
        expected = golden.oracle(cpu)
        dev = golden.to_device(cpu)
        ref, values = golden.reference_inputs(dev)
        small = golden.torch_reference(ref, values)
        ref_error = golden.assert_close(small, expected, ref.window)
        first = mega_mla(*dev).cpu()
        error = golden.assert_close(first, expected, dev.window)
        for _ in range(2):
            dev.window.copy_(cpu.window)
            actual = mega_mla(*dev).cpu()
            assert torch.equal(actual.view(torch.int16), first.view(torch.int16))
            assert torch.equal(dev.window.cpu(), expected[1])
        assert torch.equal(dev.compressed.cpu(), cpu.compressed)
    _LOG.info(
        "[t%d_h%d] max_abs=%.9g torch_max_abs=%.9g", tokens, heads, error, ref_error
    )


def test_t32_h8():
    _run_case(32, 8)


def test_t32_h16():
    _run_case(32, 16)


def test_t32_h64():
    _run_case(32, 64)


def test_t64_h8():
    _run_case(64, 8)


def test_t64_h16():
    _run_case(64, 16)


def test_t64_h64():
    _run_case(64, 64)


def test_t128_h8():
    _run_case(128, 8)


def test_t128_h16():
    _run_case(128, 16)


def test_t128_h64():
    _run_case(128, 64)


def test_packed_t8_h16():
    """Check empty requests, page gaps and reusable metadata in all decode modes."""
    with torch.npu.stream(require_a5()):
        cpu, opts = golden.make_packed_inputs()
        expected = golden.packed_oracle(cpu, opts)
        dev = golden.to_device(cpu)
        device = dev.hidden.device
        win, win_backing = golden.native_cache_tensor(cpu.window, 33, 13, device)
        cmp, cmp_backing = golden.native_cache_tensor(cpu.compressed, 65, 13, device)
        dev = dev._replace(window=win, compressed=cmp)
        kwargs = {k: v.to(device) for k, v in opts.items()}
        with pytest.raises(
            ValueError, match="invalid compressed cache decode strategy"
        ):
            mega_mla(*dev, **kwargs, cmp_decode_strategy="invalid")
        with pytest.raises(ValueError, match="sequence_metadata must be"):
            mega_mla(*dev, sequence_metadata=object())
        out = torch.empty((8, 16, golden.D), dtype=torch.bfloat16, device=device)
        result, meta = mega_mla(
            *dev,
            **kwargs,
            out=out,
            return_sequence_metadata=True,
            cmp_decode_strategy="indexed",
        )
        assert result is out
        golden.assert_close(result, expected, win)
        kwargs.pop("cu_seqlens_qo")
        kwargs.pop("seqused_q")
        for mode in ("predecode", "auto"):
            win.copy_(cpu.window)
            actual = mega_mla(
                *dev, **kwargs, sequence_metadata=meta, cmp_decode_strategy=mode
            )
            golden.assert_close(actual, expected, win)
        assert torch.equal(cmp.cpu(), cpu.compressed)
        golden.assert_cache_padding(win, win_backing)
        golden.assert_cache_padding(cmp, cmp_backing)


def profile_calls(cases, warmup, repeats):
    """Alternate the two paths. A 256 MiB device operation separates adjacent calls."""
    stream = require_a5()
    limits = torch.npu.get_stream_limit(stream)
    assert (limits["cube_core_num"], limits["vector_core_num"]) == (32, 64)
    _LOG.info("Stream limits %s", limits)
    with torch.npu.stream(stream):
        pressure = torch.zeros(
            64 * 1024 * 1024, dtype=torch.int32, device=stream.device
        )
        for name in cases:
            t, h = golden.CASES[name]
            cpu = golden.make_inputs(t, h)
            expected = golden.oracle(cpu)
            dev = golden.to_device(cpu)
            ref, values = golden.reference_inputs(dev)
            out = torch.empty(
                (t, h, golden.D), dtype=torch.bfloat16, device=dev.hidden.device
            )
            pro = partial(mega_mla, *dev, out=out)
            small = partial(golden.torch_reference, ref, values)
            golden.assert_close(pro(), expected, dev.window)
            golden.assert_close(small(), expected, ref.window)
            for i in range(2 * (warmup + repeats)):
                pressure.bitwise_not_()
                torch.npu.synchronize()
                call = pro if CALL_ORDER[i % len(CALL_ORDER)] == "Pro" else small
                call()
                torch.npu.synchronize()
            pressure.bitwise_not_()
            torch.npu.synchronize()
            _LOG.info("Collected %s", name)


def benchmark(output_dir, cases=golden.CASES, warmup=10, repeats=50):
    """Collect all cases once, then sum only msprof Task Duration within each call."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = Path(mkdtemp(prefix="traces_", dir=output_dir))
    msprof = shutil.which("msprof")
    if not msprof:
        raise RuntimeError("Source the CANN environment to use msprof")
    command = [msprof, f"--output={trace_dir}", "--task-time=on", "--ai-core=on"]
    runner = [sys.executable, str(Path(__file__).resolve()), "bench", "--collect-only"]
    options = [f"--warmup={warmup}", f"--repeats={repeats}", "--case", *cases]
    subprocess.run(command + runner + options, check=True)
    paths = list(trace_dir.rglob("op_summary*.csv"))
    assert len(paths) == 1, paths
    with paths[0].open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: float(row["Task Start Time(us)"]))
    markers = [
        i for i, r in enumerate(rows) if r["Op Name"].startswith("aclnnBitwiseNot_")
    ]
    stride = 2 * (warmup + repeats) + 1
    assert len(markers) == stride * len(cases), "incomplete msprof capture"

    def case_samples(name, bounds):
        """Check each device sequence and exclude markers, warmup and host gaps."""
        samples, tasks = {"Pro": [], "Torch": []}, {}
        for i in range(2 * warmup, len(bounds) - 1):
            begin, end = bounds[i] + 1, bounds[i + 1]
            group = rows[begin:end]
            key = CALL_ORDER[i % len(CALL_ORDER)]
            names = [row["Op Name"] for row in group]
            if not names or tasks.setdefault(key, names) != names:
                raise ValueError(f"{name} {key} device task sequence changed")
            if key == "Pro":
                grid = int(group[0]["Block Num"]), int(group[0]["Mix Block Num"])
                assert len(group) == 1 and grid == (32, 64), (
                    "expected one 32-core MIX task"
                )
                assert "mega_mla_kernel" in names[0], names[0]
            duration = sum(float(row["Task Duration(us)"]) for row in group)
            assert duration > 0, "missing device work"
            samples[key].append(duration)
        return samples, tasks

    records = []
    for index, name in enumerate(cases):
        start, stop = index * stride, (index + 1) * stride
        samples, tasks = case_samples(name, markers[start:stop])
        medians = {key: statistics.median(v) for key, v in samples.items()}
        t, h = golden.CASES[name]
        flops, size = golden.workload(golden.make_inputs(t, h))
        throughput = flops / (medians["Pro"] * 1e6)
        record = {
            "case": name,
            "T": t,
            "H": h,
            "warmup": warmup,
            "repeats": repeats,
            "samples_us": samples,
            "tasks": tasks,
            "min_us": {key: min(v) for key, v in samples.items()},
            "median_us": medians,
            "torch_over_pro": medians["Torch"] / medians["Pro"],
            "tflops": throughput,
            "logical_mb": size / 1e6,
            "mfu_pct": 100 * throughput / BF16_TFLOPS,
            "mbu_pct": 100 * size / (medians["Pro"] * 1e6 * BANDWIDTH_TBS),
        }
        records.append(record)
        _LOG.info("[%s] median (us) %s", name, medians)
    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main():
    """Run all shapes or select individual cases."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["accuracy", "bench"])
    parser.add_argument("--case", nargs="+", choices=[*golden.CASES, "packed_t8_h16"])
    parser.add_argument("--output-dir", default="/tmp/mega_mla_bench")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--collect-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be non-negative and repeats must be positive")
    cases = args.case or golden.CASES
    if args.action == "accuracy":
        for name in cases:
            if name != "packed_t8_h16":
                _run_case(*golden.CASES[name])
        if not args.case or "packed_t8_h16" in cases:
            test_packed_t8_h16()
    elif "packed_t8_h16" in cases:
        parser.error("packed_t8_h16 is an accuracy-only case")
    elif args.collect_only:
        profile_calls(cases, args.warmup, args.repeats)
    else:
        benchmark(args.output_dir, cases, args.warmup, args.repeats)


if __name__ == "__main__":
    main()
