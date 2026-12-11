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
"""Real multi-NPU numerical test; use python directly (spawns its ranks)."""

import logging
import argparse
import os
import sys
import time
import random
import faulthandler
from datetime import timedelta
from pathlib import Path
import torch
import torch_npu
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_kernel"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "assets"))
from moonep_plan_distributed import LatestDistributedPlan as DistributedPlan
from moonep_plan_golden_cpu import golden

logging.basicConfig(
    level=logging.INFO, stream=sys.stdout, format="%(message)s"
)

SCRATCH = (
    (1, "rem"),
    (2, "order"),
    (3, "loads"),
    (4, "jrep"),
    (8, "counts"),
    (9, "pcnt"),
    (10, "dpre"),
    (11, "fixed"),
    (12, "ord_rank"),
    (13, "ord_end"),
)


def _require_mode(plan, trusted):
    expected = 0 if trusted else 1
    if getattr(plan, "_strict_mode") != expected:
        raise AssertionError(
            "expected plan._strict_mode == (0 if trusted else 1)"
        )


def _hot_shape(step, experts, lanes, tokens):
    if step < 3:
        return False
    if experts != 16:
        return False
    if lanes != 4:
        return False
    if tokens < 8:
        return False
    return tokens % 4 == 0


def _rows(step, rank, tokens, experts, lanes):
    return [
        [
            ((token * lanes + lane + rank + step) % experts)
            for lane in range(lanes)
        ]
        for token in range(tokens)
    ]


def _base_case(step, ranks, tokens, experts, lanes):
    return [_rows(step, rank, tokens, experts, lanes) for rank in range(ranks)]


def _one_draw(rng, experts, lanes):
    if lanes <= experts:
        return rng.sample(range(experts), lanes)
    return rng.choices(range(experts), k=lanes)


def _draw_case(rng, ranks, tokens, experts, lanes):
    return [
        [_one_draw(rng, experts, lanes) for _ in range(tokens)]
        for _ in range(ranks)
    ]


def _uniform_case(ranks, tokens, experts, lanes):
    row = [lane % experts for lane in range(lanes)]
    return [[row[:] for _ in range(tokens)] for _ in range(ranks)]


def _stamp_zero(row, changed, need):
    if 0 in row:
        return changed
    if changed >= need:
        return changed
    row[0] = 0
    return changed + 1


def _force_zero(case, ranks, tokens):
    for rank in range(ranks):
        need = tokens // 4 + (rank % 3) - 1
        changed = 0
        for row in case[rank]:
            changed = _stamp_zero(row, changed, need)
        expected = tokens // 2 + rank % 3 - 1
        if sum(0 in row for row in case[rank]) != expected:
            raise AssertionError(
                "expected sum((0 in row for row in case[r])) == tokens // "
                "2 + r % 3 - 1"
            )


def _hot_rank(rng, step, rank, tokens, experts, lanes, hot):
    if (rank + step) % 3 == 0:
        return [rng.sample(range(experts), lanes) for _ in range(tokens)]
    return [rng.sample(hot, lanes) for _ in range(tokens)]


def _hot_case(rng, step, ranks, tokens, experts, lanes):
    hot = [2, 7, 9, 15]
    case = [
        _hot_rank(rng, step, rank, tokens, experts, lanes, hot)
        for rank in range(ranks)
    ]
    if step % 3 == 2:
        case = [_rows(0, 0, tokens, experts, lanes) for _ in range(ranks)]
        _force_zero(case, ranks, tokens)
    return case


def _make_case(rng, step, ranks, tokens, experts, lanes):
    case = _base_case(step, ranks, tokens, experts, lanes)
    if step % 3 == 1:
        case = _draw_case(rng, ranks, tokens, experts, lanes)
    if step % 3 == 2:
        case = _uniform_case(ranks, tokens, experts, lanes)
    if _hot_shape(step, experts, lanes, tokens):
        case = _hot_case(rng, step, ranks, tokens, experts, lanes)
    return case


def _demand(case, experts):
    rows = []
    for rank_rows in case:
        rows.append(
            [
                sum(value == expert for row in rank_rows for value in row)
                for expert in range(experts)
            ]
        )
    return rows


def _log_mismatch(plan, rank, step, case, out, expected):
    logging.info(
        "%s %s %s %s %s %s %s %s %s",
        "MISMATCH",
        rank,
        step,
        "topk",
        case[rank],
        "actual",
        out,
        "expected",
        expected,
    )
    for index, name in SCRATCH:
        logging.info(
            "%s %s %s %s",
            "SCRATCH",
            rank,
            name,
            plan.buffers[index].cpu().tolist(),
        )


def _check_success(plan, rank, step, case, packed, expected, tokens, lanes):
    zero, cu, etc, zero2, out, status = packed
    if status != [0]:
        raise AssertionError((rank, step, status))
    if cu != expected.get("cu")[rank]:
        raise AssertionError((rank, step, "cu", cu, expected.get("cu")[rank]))
    if etc != expected.get("etc"):
        raise AssertionError((rank, step, "etc"))
    if out != expected.get("vtopk")[rank]:
        _log_mismatch(plan, rank, step, case, out, expected.get("vtopk")[rank])
        raise AssertionError((rank, step, "vtopk"))
    if zero != zero2 or zero != [0] * (tokens * lanes):
        raise AssertionError((rank, step, "zero"))


def _check_golden(plan, rank, step, case, outputs, tokens, lanes, experts):
    packed = [value.cpu().tolist() for value in outputs]
    try:
        expected = golden(case, experts)
    except RuntimeError as exc:
        if packed[5] != [6]:
            raise AssertionError((rank, step, packed[5])) from exc
        return
    _check_success(plan, rank, step, case, packed, expected, tokens, lanes)


def _run_round(plan, rank, ranks, tokens, experts, lanes, step):
    rng = random.Random(937 + step)
    case = _make_case(rng, step, ranks, tokens, experts, lanes)
    dem = _demand(case, experts)
    local = torch.tensor(case[rank], dtype=torch.int32).npu()
    tpe = torch.tensor(dem[rank], dtype=torch.int32).npu()
    if step % 2:
        time.sleep(rank * 0.03)
    logging.info("%s", f"LAUNCH rank={rank} round={step + 1}")
    outputs = plan(tpe, local)
    logging.info("%s", f"ENQUEUED rank={rank} round={step + 1}")
    torch.npu.synchronize()
    if plan.dem.cpu().tolist() != dem:
        raise AssertionError((rank, step, "exchange"))
    _check_golden(plan, rank, step, case, outputs, tokens, lanes, experts)
    logging.info(
        "%s",
        f"PASS rank={rank} round={step + 1} S={tokens} epoch={plan.epoch}",
    )
    return case, dem, tpe, local


def _run_rounds(plan, rank, ranks, tokens, rounds, experts, lanes):
    last = None
    for step in range(rounds):
        last = _run_round(plan, rank, ranks, tokens, experts, lanes, step)
    return last


def _expect_error(action, error, text):
    try:
        action()
    except error:
        return
    raise AssertionError(text)


def _run_guards(plan, rank, tpe, local):
    previous = plan.epoch
    _expect_error(
        lambda: plan(tpe[:-1], local), ValueError, "bad shape accepted"
    )
    if plan.epoch != previous:
        raise AssertionError("expected plan.epoch == previous")
    logging.info("%s", f"GUARDS rank={rank} shape")
    alternate = torch.npu.Stream()
    with torch.npu.stream(alternate):
        _expect_error(
            lambda: plan(tpe, local), RuntimeError, "wrong stream accepted"
        )
    if plan.epoch != previous:
        raise AssertionError("expected plan.epoch == previous")
    logging.info("%s", f"GUARDS rank={rank} stream")
    setattr(plan, "_epoch", 2**63 - 1)
    _expect_error(
        lambda: plan(tpe, local), OverflowError, "epoch overflow accepted"
    )
    setattr(plan, "_epoch", previous)
    return previous


def _changed_case(case, queued, experts):
    return [
        [[((value + queued + 1) % experts) for value in row] for row in rows]
        for rows in case
    ]


def _check_queued_values(outputs, expected, rank):
    if outputs[-1].cpu().tolist() != [0]:
        raise AssertionError("expected outputs[-1].cpu().tolist() == [0]")
    if outputs[4].cpu().tolist() != expected.get("vtopk")[rank]:
        raise AssertionError(
            "expected outputs[4].cpu().tolist() == "
            "queued_expected['vtopk'][rank]"
        )
    if outputs[1].cpu().tolist() != expected.get("cu")[rank]:
        raise AssertionError(
            "expected outputs[1].cpu().tolist() == queued_expected['cu'][rank]"
        )
    if outputs[2].cpu().tolist() != expected.get("etc"):
        raise AssertionError(
            "expected outputs[2].cpu().tolist() == queued_expected['etc']"
        )


def _check_queued(outputs, changed, rank, experts):
    try:
        expected = golden(changed, experts)
    except RuntimeError as exc:
        if outputs[-1].cpu().tolist() != [6]:
            raise AssertionError(
                "expected outputs[-1].cpu().tolist() == [6]"
            ) from exc
        return
    _check_queued_values(outputs, expected, rank)


def _run_queued(plan, rank, ranks, case, experts):
    logging.info("%s", f"QUEUED rank={rank} begin")
    outputs = None
    changed = case
    changed_dem = None
    for queued in range(3):
        changed = _changed_case(case, queued, experts)
        changed_dem = _demand(changed, experts)
        queued_tpe = torch.tensor(changed_dem[rank], dtype=torch.int32).npu()
        queued_topk = torch.tensor(changed[rank], dtype=torch.int32).npu()
        outputs = plan(queued_tpe, queued_topk)
    logging.info("%s", f"QUEUED rank={rank} enqueued")
    torch.npu.synchronize()
    if plan.dem.cpu().tolist() != changed_dem:
        raise AssertionError("expected plan.dem.cpu().tolist() == changed_dem")
    _check_queued(outputs, changed, rank, experts)
    return changed


def _reject_local(plan, rank, case, tpe, experts):
    bad_local = torch.tensor(case[rank], dtype=torch.int32)
    if rank == 0:
        bad_local[0, 0] = experts
    bad_outputs = plan(tpe, bad_local.npu())
    torch.npu.synchronize()
    if (bad_outputs[-1].cpu().item() != 0) != (rank == 0):
        raise AssertionError(
            "expected (bad_outputs[-1].cpu().item() != 0) == (rank == 0)"
        )


def _reject_negative(plan, rank, dem, local):
    negative = torch.tensor(dem[rank], dtype=torch.int32)
    if rank == 0:
        negative[0] = -1
    bad_outputs = plan(negative.npu(), local)
    torch.npu.synchronize()
    if bad_outputs[-1].cpu().item() == 0:
        raise AssertionError("expected bad_outputs[-1].cpu().item() != 0")


def _reject_token(plan, rank, case, tpe, token, experts):
    invalid_top = torch.tensor(case[rank], dtype=torch.int32)
    if rank == 0:
        invalid_top[token, 0] = experts
    invalid_result = plan(tpe, invalid_top.npu())
    torch.npu.synchronize()
    if invalid_result[-1].cpu().item() != (2 if rank == 0 else 0):
        raise AssertionError((rank, token, "bounds"))


def _reject_duplicate(plan, rank, case, tpe, tokens):
    duplicate_top = torch.tensor(case[rank], dtype=torch.int32)
    if rank == 0:
        duplicate_top[tokens - 1, 1] = duplicate_top[tokens - 1, 0]
    invalid_result = plan(tpe, duplicate_top.npu())
    torch.npu.synchronize()
    if invalid_result[-1].cpu().item() != (3 if rank == 0 else 0):
        raise AssertionError((rank, "duplicate-tail"))


def _check_invalid(
    plan, rank, case, dem, tpe, local, tokens, experts, lanes, trusted
):
    if trusted:
        logging.info("%s", f"TRUSTED VALID INPUTS rank={rank} pass")
        return
    _reject_local(plan, rank, case, tpe, experts)
    _reject_negative(plan, rank, dem, local)
    for token in sorted(set((0, tokens // 2, tokens - 1))):
        _reject_token(plan, rank, case, tpe, token, experts)
    if lanes >= 2:
        _reject_duplicate(plan, rank, case, tpe, tokens)
    logging.info("%s", f"INVALID INPUTS rank={rank} pass")


def _close_and_reject(plan, tpe, local):
    plan.close()
    _expect_error(
        lambda: plan(tpe, local), RuntimeError, "closed window accepted"
    )


def worker(rank, ranks, tokens, rounds, experts, lanes, workers, trusted):
    faulthandler.dump_traceback_later(45, repeat=True)
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl",
        init_method="env://",
        rank=rank,
        world_size=ranks,
        timeout=timedelta(seconds=120),
    )
    group = dist.group.WORLD
    logging.info("%s", f"INIT rank={rank} group ready")
    options = {} if trusted else {"validate_inputs": True}
    plan = DistributedPlan(
        group, experts, tokens, lanes, workers=workers, **options
    )
    _require_mode(plan, trusted)
    logging.info(
        "%s", f"MODE rank={rank} trusted={trusted} workers={plan.workers}"
    )
    logging.info("%s", f"INIT rank={rank} window ready")
    try:
        case, dem, tpe, local = _run_rounds(
            plan, rank, ranks, tokens, rounds, experts, lanes
        )
        _run_guards(plan, rank, tpe, local)
        _run_queued(plan, rank, ranks, case, experts)
        _check_invalid(
            plan, rank, case, dem, tpe, local, tokens, experts, lanes, trusted
        )
        logging.info("%s", f"QUEUED rank={rank} complete")
        _close_and_reject(plan, tpe, local)
    finally:
        plan.close()
        dist.destroy_process_group()
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--topk", type=int, default=2)
    p.add_argument("--port", type=int, default=29741)
    p.add_argument("--trusted", action="store_true")
    a = p.parse_args()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(a.port)
    if not (torch.npu.device_count() >= a.ranks):
        raise AssertionError("expected torch.npu.device_count() >= a.ranks")
    torch.multiprocessing.spawn(
        worker,
        args=(
            a.ranks,
            a.tokens,
            a.rounds,
            a.experts,
            a.topk,
            a.workers,
            a.trusted,
        ),
        nprocs=a.ranks,
        join=True,
    )
    logging.info(
        "%s",
        "ALL RANKS PASS: strict/trusted Pro exchange + plan exact "
        "numerical results",
    )
