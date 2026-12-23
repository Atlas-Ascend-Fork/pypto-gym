# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cold-L2 profiler driver for all CANNBotDSL mega_full_index performance cases."""

from __future__ import annotations
import logging
import argparse
import json
import os
import sys
from pathlib import Path
import torch
import torch_npu  # noqa: F401 - registers the torch.npu backend

_TESTS = Path(__file__).resolve().parent
for _p in (str(_TESTS), str(_TESTS / "assets"), str(_TESTS.parent / "op_kernel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import perf_cases  # noqa: E402


def load_prepare(impl):
    if impl == "pro":
        import mega_full_index as op

        return op.prepare_mega_full_index
    if impl == "dsl":
        from samples.attention.mega_full_index.mega_full_index import (
            prepare_mega_full_index as dsl_prepare,
        )

        return dsl_prepare
    raise ValueError(impl)


def _main_step_1():
    """Execute the step phase in its original operation order."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=("pro", "dsl"), required=True)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--l2-mb", type=int, default=128)
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))
    return args


def main():
    args = _main_step_1()
    prepare = load_prepare(args.impl)
    cases = list(perf_cases.ALL_CASES)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c[1] in wanted]
    stages = []
    names = []
    for kind, name, case in cases:
        kwargs = perf_cases.build_case(kind, name, case)
        stage = prepare(**kwargs)
        stages.append(stage)
        names.append(name)
        logging.info("%s %s %s", "PREPARED", args.impl, name)
    for stage in stages:
        stage.run()
    torch.npu.synchronize()
    eviction = torch.empty(
        (args.l2_mb * 1024 * 1024,),
        dtype=torch.uint8,
        device=torch.npu.current_device(),
    )
    for stage in stages:
        for _ in range(args.samples):
            eviction.zero_()
            stage.run()
    torch.npu.synchronize()
    manifest = {
        "impl": args.impl,
        "cases": names,
        "warmup": args.warmup,
        "samples": args.samples,
        "l2_mb": args.l2_mb,
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n")
    logging.info("%s %s %s", "BENCH_DONE", args.impl, len(names))


if __name__ == "__main__":
    main()
