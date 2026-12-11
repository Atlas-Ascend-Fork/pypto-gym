# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify
# it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file
# except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF
# ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
# FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text
# of the License.
"""Compare five plan outputs for identical inputs across implementations."""

import logging
import argparse
import os
import sys
import json
import time
import statistics
from importlib import import_module
from pathlib import Path
from datetime import timedelta
import torch
import torch_npu
import torch.distributed as dist

logging.basicConfig(
    level=logging.INFO, stream=sys.stdout, format="%(message)s"
)
p = argparse.ArgumentParser()
p.add_argument("--impl", choices=["reference", "pro"], required=True)
p.add_argument("--tokens", type=int, default=32)
p.add_argument("--top-k", type=int, default=2)
p.add_argument("--epn", type=int, default=4)
p.add_argument("--routing", default="balanced")
p.add_argument("--out", required=True)
p.add_argument("--iters", type=int, default=10)
p.add_argument("--context-src", required=True)
p.add_argument(
    "--reference-variant",
    choices=["original-snapshot", "scalar-count-diagnostic"],
    default="original-snapshot",
)
a = p.parse_args()
torch.set_num_threads(1)
rank = int(os.environ["RANK"])
r = int(os.environ["WORLD_SIZE"])
torch.npu.set_device(rank)
dist.init_process_group("hccl", timeout=timedelta(seconds=120))
group = dist.group.WORLD
root = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(a.context_src).resolve()))
golden_module = import_module("moonep_golden")

shape = golden_module.RouteShape(r, a.tokens, a.top_k, r * a.epn)
alltop, _ = golden_module.make_router_inputs(shape, mode=a.routing, seed=42)
top = alltop[rank].int().contiguous().npu()
tpe = torch.bincount(alltop[rank].flatten(), minlength=r * a.epn).int().npu()
if a.impl == "pro":
    sys.path.insert(0, str(root.parent / "op_kernel"))
context_module = import_module("moonep_context")
moonep_plan = import_module("moonep_plan").moonep_plan

ctx = context_module.create_moonep_context(group=group)


def call():
    return moonep_plan(ctx, tpe, top)


for _ in range(3):
    out = call()
torch.npu.synchronize()
values = [v.cpu().clone() for v in out[:5]]
if not (len(out) == 5 and out.vtopk.shape == top.shape):
    raise AssertionError(
        "expected len(out) == 5 and out.vtopk.shape == top.shape"
    )
folder = Path(a.out)
folder.mkdir(parents=True, exist_ok=True)
key = f"r{r}-s{a.tokens}-k{a.top_k}-e{r * a.epn}-{a.routing}-rank{rank}"
exact = None
if a.impl == "reference":
    torch.save(values, folder / (key + "-reference.pt"))
else:
    ref = folder / (key + "-reference.pt")
    if not ref.exists():
        raise FileNotFoundError(
            "run the reference first into the same output directory"
        )
    other = torch.load(ref, map_location="cpu", weights_only=True)
    exact = all(torch.equal(x, y) for x, y in zip(values, other))
    sys.path.insert(0, str(Path(__file__).resolve().parent / "assets"))
    from moonep_plan_golden_cpu import golden

    expected = golden(alltop.tolist(), r * a.epn)
    if not (values[1].tolist() == expected["cu"][rank]):
        raise AssertionError(
            "expected values[1].tolist() == expected['cu'][rank]"
        )
    if not (values[2].tolist() == expected["etc"]):
        raise AssertionError("expected values[2].tolist() == expected['etc']")
    if not (values[4].flatten().tolist() == expected["vtopk"][rank]):
        raise AssertionError(
            "expected values[4].flatten().tolist() == expected['vtopk'][rank]"
        )
    if not (values[0].count_nonzero() == values[3].count_nonzero() == 0):
        raise AssertionError(
            "expected values[0].count_nonzero() == "
            "values[3].count_nonzero() == 0"
        )
    torch.save(values, folder / (key + "-" + a.impl + ".pt"))
# Same group barrier + stream synchronization before both implementations.
host = []
wall = []
device = []
for _ in range(a.iters):
    dist.barrier()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    t = time.perf_counter()
    call()
    launch = time.perf_counter()
    end.record()
    end.synchronize()
    done = time.perf_counter()
    host.append((launch - t) * 1e6)
    wall.append((done - t) * 1e6)
    device.append(start.elapsed_time(end) * 1000)
vc = values[4].long()
cross = int((vc // (2 * a.epn) != rank).sum())
result = {
    "reference_variant": a.reference_variant,
    "impl": a.impl,
    "rank": rank,
    "R": r,
    "S": a.tokens,
    "K": a.top_k,
    "E": r * a.epn,
    "routing": a.routing,
    "reference_exact_match": exact,
    "cross_routes": cross,
    "host_us": statistics.median(host),
    "wall_us": statistics.median(wall),
    "stream_event_us": statistics.median(device),
    "iters": a.iters,
}
(folder / (key + "-" + a.impl + ".json")).write_text(
    json.dumps(result, indent=2)
)
logging.info("%s", "RESULT " + json.dumps(result))
ok = torch.tensor([int(exact is not False)], device="npu", dtype=torch.int32)
dist.all_reduce(ok, op=dist.ReduceOp.MIN)
success = bool(ok.item())
ctx.close()
dist.destroy_process_group()
if __name__ == "__main__":
    raise SystemExit(0 if success else 2)
