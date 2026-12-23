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
"""Four-rank Ascend 950 JIT regression with a balanced CPU torch reference."""

from datetime import timedelta
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_kernel"))

RANKS = 4
EXPERTS_PER_RANK = 4


def _check_round(plan, rank, step, tokens):
    slots = EXPERTS_PER_RANK
    topk = torch.arange(tokens * 2, dtype=torch.int32).reshape(tokens, 2) % slots
    topk += ((rank + step) % RANKS) * slots
    tpe = torch.bincount(topk.flatten().long(), minlength=RANKS * slots).int()
    zeros = torch.zeros(topk.numel(), dtype=torch.int32)
    home_counts = torch.full(
        (slots,), topk.numel() // slots, dtype=torch.int32
    )
    ends = torch.cat((home_counts, torch.zeros_like(home_counts))).cumsum(
        0, dtype=torch.int32
    )
    copies = torch.full((RANKS, slots), -1, dtype=torch.int32)
    vids = ((topk // slots) * (2 * slots) + topk % slots).flatten()
    expected = (
        zeros,
        ends,
        copies,
        zeros,
        vids,
        torch.zeros(1, dtype=torch.int32),
    )
    actual = plan(tpe.npu(), topk.npu())
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)


def _run_rank(rank, rendezvous, tokens):
    from moonep_plan_distributed import LatestDistributedPlan

    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl",
        init_method=rendezvous,
        rank=rank,
        world_size=RANKS,
        timeout=timedelta(seconds=120),
    )
    try:
        plan = LatestDistributedPlan(
            dist.group.WORLD, RANKS * EXPERTS_PER_RANK, tokens, 2, workers=4
        )
        try:
            for step in range(2):
                _check_round(plan, rank, step, tokens)
        finally:
            plan.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.soc("950")
@pytest.mark.world_size(RANKS)
@pytest.mark.jit_only
@pytest.mark.parametrize("tokens", [8, 130], ids=["short", "simd-tail"])
def test_moonep_plan_a5(tmp_path, tokens):
    """Verify rank histograms across two rounds on the same Window."""
    rendezvous = (tmp_path / "hccl-store").as_uri()
    torch.multiprocessing.spawn(
        _run_rank, args=(rendezvous, tokens), nprocs=RANKS, join=True
    )
