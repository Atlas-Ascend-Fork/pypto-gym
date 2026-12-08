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
"""Step-5-Preview precision tests and Torch NPU benchmark entry point."""

import argparse
import csv
import json
import logging
import os
import shlex
import subprocess
import sys
from decimal import Decimal
from itertools import cycle
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

import pytest
import torch
import torch_npu
from torch_npu import npu

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from ops.pro.step5_preview.sparse_decode_attention import sparse_decode_attention
from ops.pro.step5_preview.sparse_decode_attention.op_kernel.sparse_decode_attention import core_counts
from ops.pro.step5_preview.sparse_decode_attention.tests.assets import gen_golden as golden

pytestmark = [pytest.mark.soc("950"), pytest.mark.jit_only]
DEVICE = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', '0'))}"
SCALE = 192 ** -0.5
WARMUP = 15
ROUNDS = 7
ROUND_ORDER = (("torch", "pro"), ("pro", "torch"))
LAUNCH_ORDER = [(round_no, impl) for round_no in range(ROUNDS) for impl in ROUND_ORDER[round_no % 2]]
KV_ROTATION_BYTES = 512 * 1024 * 1024
MARKER = "aclnnSin_SinAiCore_Sin"
TASK_START = "Task Start Time(us)"
TASK_DURATION = "Task Duration(us)"
logger = logging.getLogger(__name__)


def _prepare_device():
    """Select the device and apply the optional stream limit."""
    npu.set_device(DEVICE)
    stream = npu.current_stream()
    limit = os.environ.get("STEP5_TEST_CUBE_LIMIT")
    if limit is not None:
        cube, vector = core_counts(stream)
        take = min(int(limit), cube)
        npu.set_stream_limit(stream, cube_num=take, vector_num=min(vector, 2 * take))
    return stream, limit


@pytest.fixture(scope="module", autouse=True)
def validation_device():
    stream, limit = _prepare_device()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        if limit is not None:
            npu.reset_stream_limit(stream)
        torch.set_num_threads(threads)


def _run_case(case):
    """Compare with the CPU reference and verify repeat-call consistency."""
    cpu_inputs = golden.benchmark_inputs(case)
    _, query_len, *_ = golden.BENCHMARK_CASES[case]
    expected = golden.reference(*cpu_inputs, scale=SCALE, query_len=query_len)
    inputs = tuple(t.to(DEVICE) for t in cpu_inputs)
    actual = sparse_decode_attention(*inputs, scale=SCALE, query_len=query_len).cpu()
    logger.info("%s precision PASS %s", case, golden.check(actual, expected))
    for _ in range(2):
        repeated = sparse_decode_attention(*inputs, scale=SCALE, query_len=query_len).cpu()
        assert torch.equal(repeated.view(torch.int16), actual.view(torch.int16))


def test_qlen1_fp16():
    _run_case("qlen1-fp16")


def test_qlen4_fp16():
    _run_case("qlen4-fp16")


def test_qlen8_fp16():
    _run_case("qlen8-fp16")


def test_g4_fp16():
    _run_case("g4-fp16")


def test_g4_bf16():
    _run_case("g4-bf16")


def test_qlen32_fp16():
    _run_case("qlen32-fp16")


def test_g2_fp16():
    _run_case("g2-fp16")


def test_requests2_fp16():
    _run_case("requests2-fp16")


def test_page64_fp16():
    _run_case("page64-fp16")


def test_context16k_fp16():
    _run_case("context16k-fp16")


def test_regions128_fp16():
    _run_case("regions128-fp16")


def test_regions256_fp16():
    _run_case("regions256-fp16")


# The performance CLI uses the same operator and golden inputs as pytest.


def _profile_calls(pro, torch_ops, kv_copies):
    """Record alternating launches with device markers."""
    marker = torch.zeros(8, dtype=torch.float32, device=DEVICE)
    marker_out = torch.empty_like(marker)
    rotation = cycle(enumerate(kv_copies))
    npu.synchronize()
    torch.sin(marker, out=marker_out)
    for _ in range(WARMUP):
        pro(next(rotation)[1])
        torch_ops(next(rotation)[1])
    npu.synchronize()
    calls = []
    for round_no, impl in LAUNCH_ORDER:
        torch.sin(marker, out=marker_out)
        slot, kv = next(rotation)
        launch = pro if impl == "pro" else torch_ops
        launch(kv)
        npu.synchronize()
        calls.append({"round": round_no, "implementation": impl, "kv_slot": slot})
    torch.sin(marker, out=marker_out)
    npu.synchronize()
    return calls


def benchmark(case, plan_path):
    """Run matched Torch and Pro launches and save the order for msprof parsing."""
    requests, query_len, groups, heads, pages, block, rc, _ = golden.BENCHMARK_CASES[case]
    torch.set_num_threads(1)
    stream, _ = _prepare_device()
    inputs = golden.benchmark_inputs(case)
    rows, _, dim = inputs.query.shape
    expected = golden.reference(*inputs, scale=SCALE, query_len=query_len)
    # Count unique regions per request/group. The fixture uses a permuted page table.
    by_group = inputs.regions.view(requests, query_len, groups, rc).transpose(1, 2).reshape(-1, query_len * rc)
    selected_bytes = sum(row.unique().numel() for row in by_group) * 8 * 2 * dim * inputs.cache.element_size()
    replicas = max(8, (KV_ROTATION_BYTES + selected_bytes - 1) // selected_bytes)
    replica_count = 1 << (replicas - 1).bit_length()
    q, cache, regions, table, positions, active = (tensor.to(DEVICE) for tensor in inputs)
    kv_copies = [cache] + [cache.clone() for _ in range(replica_count - 1)]
    pro_out, torch_out = torch.empty_like(q), torch.empty_like(q)
    torch_reference = golden.make_torch_npu_reference(
        q, regions, table, positions, active, query_len, groups, block, SCALE,
    )

    def pro(kv):
        sparse_decode_attention(
            q, kv, regions, table, positions, active, pro_out, scale=SCALE,
            query_len=query_len, sync=False,
        )

    def torch_ops(kv):
        torch_reference(kv, torch_out)

    calls = _profile_calls(pro, torch_ops, kv_copies)
    precision = {
        "pro_vs_cpu": golden.check(pro_out, expected),
        "torch_vs_cpu": golden.check(torch_out, expected),
        "pro_vs_torch": golden.check(pro_out, torch_out),
    }
    cube, vector = core_counts(stream)
    plan = {
        "case": case, "requests": requests, "query_len": query_len, "rows": rows, "groups": groups,
        "heads": heads, "dim": dim, "page_size": block, "page_table_width": pages, "regions": rc,
        "context": pages * block, "q_dtype": str(q.dtype), "kv_dtype": str(cache.dtype),
        "metadata_dtype": str(positions.dtype), "device": torch.npu.get_device_name(),
        "cube_cores": cube, "vector_cores": vector,
        "torch_version": torch.__version__, "torch_npu_version": torch_npu.__version__,
        "precision": precision, "kv_rotation_copies": replica_count, "calls": calls,
    }
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    logger.info("%s precision PASS %s", case, precision)


def parse_benchmark(csv_path, plan_path):
    """Match native device tasks to launches and compute median durations."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    calls = plan["calls"]
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        tasks = sorted(csv.DictReader(source), key=lambda row: Decimal(row[TASK_START]))
    markers = [i for i, task in enumerate(tasks) if task["Op Name"] == MARKER]
    order = [(call["round"], call["implementation"]) for call in calls]
    if order != LAUNCH_ORDER or len(markers) != len(LAUNCH_ORDER) + 2:
        raise ValueError("launch order or marker count differs from the plan")
    replicas = plan.get("kv_rotation_copies")
    if replicas is not None:
        slots = [(2 * WARMUP + i) % replicas for i in range(len(calls))] if replicas >= 8 else []
        if [call.get("kv_slot") for call in calls] != slots:
            raise ValueError("KV slots differ from the rotation plan")
    signatures, mixed_launches = {}, set()
    values = {"pro": [], "torch": []}
    for (round_no, impl), begin, end in zip(order, markers[1:-1], markers[2:]):
        window = tasks[begin + 1:end]
        signature = tuple((task["Op Name"], task["Task Type"]) for task in window)
        if not signature or signature != signatures.setdefault(impl, signature):
            raise ValueError(f"unexpected device task sequence for {impl} in round {round_no}")
        if len({task["Stream ID"] for task in tasks[begin:end + 1]}) != 1:
            raise ValueError(f"mixed streams for {impl}")
        starts = [Decimal(task[TASK_START]) for task in window]
        durations = [Decimal(task[TASK_DURATION]) for task in window]
        if min(durations) <= 0 or any(start + duration > following + Decimal("0.001")
                                      for start, duration, following in zip(starts, durations, starts[1:])):
            raise ValueError(f"nonpositive or overlapping task durations for {impl}")
        if impl == "pro":
            mixed_launches.update((int(task["Block Num"]), int(task["Mix Block Num"]))
                                  for task in window if task["Task Type"] == "MIX_AIC")
        values.setdefault(impl, []).append((round_no, float(sum(durations))))
    if markers[1] - markers[0] - 1 != WARMUP * sum(map(len, signatures.values())):
        raise ValueError("warmup task count differs from the launch plan")
    if any(not (0 < cube <= plan["cube_cores"] and 0 < vector <= plan["vector_cores"])
           for cube, vector in mixed_launches):
        raise ValueError("mixed launch outside stream core limits")
    medians = {impl: median(duration for _, duration in times) for impl, times in values.items()}
    return {
        "case": plan["case"], "device_kernel_us": medians,
        "speedup": medians["torch"] / medians["pro"],
        "tasks_per_call": {impl: len(names) for impl, names in signatures.items()},
        "precision": plan["precision"], "rounds_us": values,
        "mixed_cube_vector_blocks": sorted(mixed_launches),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    collect = actions.add_parser("bench", help="launch the benchmark under msprof")
    collect.add_argument("--case", choices=tuple(golden.BENCHMARK_CASES), required=True)
    output = collect.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path, help="collect and parse with msprof")
    output.add_argument("--plan", type=Path, help="record launches under an external profiler")
    parse = actions.add_parser("parse", help="read the native op_summary CSV")
    parse.add_argument("--csv", type=Path, required=True)
    parse.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "parse":
        json.dump(parse_benchmark(args.csv, args.plan), sys.stdout, indent=2)
        return
    logging.basicConfig(level=logging.INFO)
    if args.plan is not None:
        benchmark(args.case, args.plan)
        return

    cann_home = os.environ.get("ASCEND_HOME_PATH")
    if not cann_home:
        parser.error("source the CANN set_env.sh before running bench")
    msprof = (Path(cann_home) / "tools" / "profiler" / "bin" / "msprof").resolve()
    if not msprof.is_file():
        parser.error(f"msprof was not found at {msprof}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=f"{args.case}-", dir=args.output_dir))
    plan = run / "plan.json"
    application = shlex.join([
        sys.executable, str(Path(__file__).resolve()), "bench", "--case", args.case, "--plan", str(plan.resolve()),
    ])
    logger.info("Profiling %s in %s", args.case, run)
    with (run / "msprof.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [str(msprof), f"--output={run.resolve()}", "--ai-core=off", "--task-time=on",
             f"--application={application}"],
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    csv_files = list(run.glob("PROF_*/mindstudio_profiler_output/op_summary*.csv"))
    if len(csv_files) != 1 or not plan.is_file():
        raise RuntimeError(f"benchmark capture incomplete, see {run / 'msprof.log'}")
    result = parse_benchmark(csv_files[0], plan)
    (run / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    json.dump(result, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
