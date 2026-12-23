# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Alternate Pro and CANNBotDSL launches for every moved DSL performance case."""

from __future__ import annotations
import logging
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import torch
import torch_npu  # noqa: F401 - registers the torch.npu backend

_TESTS = Path(__file__).resolve().parent
for _p in (str(_TESTS), str(_TESTS / "assets"), str(_TESTS.parent / "op_kernel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import perf_cases  # noqa: E402
import mega_full_index as pro_op  # noqa: E402


def _measure_e2e_step_1_step_1(
    dsl_stages, eviction, names, pro_stages, samples, stream
):
    """Execute the step phase in its original operation order."""
    writer = csv.writer(stream)
    writer.writerow(("case", "kv_capacity", "pro_e2e_us", "dsl_e2e_us"))
    stream.flush()
    for name, pro_stage, dsl_stage in zip(names, pro_stages, dsl_stages):
        calls = (pro_stage.run, dsl_stage.run)
        times = ([], [])
        for sample in range(samples):
            order = (0, 1) if sample % 2 == 0 else (1, 0)
            for implementation in order:
                eviction.zero_()
                torch.npu.synchronize()
                start = perf_counter_ns()
                calls[implementation]()
                torch.npu.synchronize()
                times[implementation].append((perf_counter_ns() - start) / 1000)
        row = (name, pro_stage.max_k, *(round(median(values), 3) for values in times))
        writer.writerow(row)
        stream.flush()
        logging.info("%s", ",".join(map(str, row)))


def _measure_e2e_step_1(dsl_stages, eviction, names, pro_stages, samples, stream):
    """Execute the step phase in its original operation order."""
    _measure_e2e_step_1_step_1(dsl_stages, eviction, names, pro_stages, samples, stream)


def measure_e2e(pro_stages, dsl_stages, names, eviction, samples, output):
    """Measure each ordinary run through device completion with preparation outside timing."""
    with Path(output).open("w", newline="") as stream:
        _measure_e2e_step_1(dsl_stages, eviction, names, pro_stages, samples, stream)


def _main_step_2():
    """Execute the step phase in its original operation order."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--measure", choices=("kernel", "e2e"), default="kernel")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output-csv")
    parser.add_argument("--only", default="")
    parser.add_argument("--l2-mb", type=int, default=128)
    parser.add_argument("--manifest", default="/tmp/opencode/cmp_pro_dsl_manifest.json")
    args = parser.parse_args()
    return (args, parser)


def _main_step_3():
    """Execute the step phase in its original operation order."""
    args, parser = _main_step_2()
    if args.samples <= 0 or args.warmup < 1 or args.l2_mb < 0:
        parser.error("samples and warmup must be positive, l2-mb must be non-negative")
    if args.measure == "e2e" and (not args.output_csv):
        parser.error("--measure e2e requires --output-csv")
    from samples.attention.mega_full_index.mega_full_index import (
        prepare_mega_full_index as dsl_prepare,
    )

    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))
    cases = [
        c
        for c in perf_cases.ALL_CASES
        if not args.only or c[1] in set(args.only.split(","))
    ]
    pro_stages, dsl_stages, names = ([], [], [])
    for kind, name, case in cases:
        kwargs = perf_cases.build_case(kind, name, case)
        pro_stages.append(pro_op.prepare_mega_full_index(**kwargs))
        dsl_stages.append(dsl_prepare(**kwargs))
        names.append(name)
    for i in range(len(names)):
        for _ in range(args.warmup):
            pro_stages[i].run()
            dsl_stages[i].run()
    torch.npu.synchronize()
    return (args, dsl_stages, i, names, pro_stages)


def _main_step_4_step_2():
    """Execute the step phase in its original operation order."""
    args, dsl_stages, i, names, pro_stages = _main_step_3()
    eviction = torch.empty(
        (args.l2_mb * 1024 * 1024,),
        dtype=torch.uint8,
        device=torch.npu.current_device(),
    )
    if args.measure == "e2e":
        measure_e2e(
            pro_stages, dsl_stages, names, eviction, args.samples, args.output_csv
        )
    else:
        for i in range(len(names)):
            for _ in range(args.samples):
                eviction.zero_()
                pro_stages[i].run()
                eviction.zero_()
                dsl_stages[i].run()
    torch.npu.synchronize()
    Path(args.manifest).write_text(
        json.dumps(
            {
                "cases": names,
                "samples": args.samples,
                "warmup": args.warmup,
                "measure": args.measure,
                "l2_mb": args.l2_mb,
            },
            indent=2,
        )
        + "\n"
    )
    logging.info("%s %s", "COMPARE_DONE", len(names))


def _main_step_4():
    """Execute the step phase in its original operation order."""
    _main_step_4_step_2()


def main():
    _main_step_4()


if __name__ == "__main__":
    main()
