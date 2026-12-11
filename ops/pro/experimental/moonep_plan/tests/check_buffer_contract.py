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
"""Compare both Buffer implementations in separate torchrun invocations."""

import logging
import argparse
import os
import sys
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

logging.basicConfig(
    level=logging.INFO, stream=sys.stdout, format="%(message)s"
)
parser = argparse.ArgumentParser()
parser.add_argument("--impl", choices=("reference", "pro"), required=True)
parser.add_argument("--context-src", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.context_src.resolve()))
if args.impl == "pro":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_kernel"))

Buffer = import_module("moonep_buffer").Buffer
finish_op = import_module("moonep_context").finish_op
plan_module = import_module("moonep_plan")
MoonepPlan = plan_module.MoonepPlan
moonep_plan = plan_module.moonep_plan

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
group = dist.group.WORLD
r = group.size()
e, s, k = r, 65, r + 3
buf = Buffer(s, 8, 8, k, e, r, group)
ctx = getattr(buf, "_ctx")
launch = getattr(buf, "_plan")
args.out.mkdir(exist_ok=True, parents=True)


def inputs(tokens, choices, experts, seed):
    g = torch.Generator().manual_seed(seed + rank)
    raw = (
        torch.randint(
            experts, (choices, tokens), generator=g, dtype=torch.int32
        )
        .npu()
        .t()
    )
    demand = torch.bincount(raw.flatten().long(), minlength=experts).int()
    return demand, raw


def _named_fields(plan):
    return getattr(plan, "_fields")


def _is_moonep_plan(plan):
    if not isinstance(plan, MoonepPlan):
        return False
    return len(plan) == 5


def _outputs_contiguous(outputs):
    for value in outputs:
        if value.dtype != torch.int32:
            return False
        if not value.is_contiguous():
            return False
    return True


def _values_match(left, right):
    if left.dtype != right.dtype:
        return False
    return bool(torch.equal(left, right))


def _check_layout(plan, shape):
    if not _is_moonep_plan(plan):
        raise AssertionError(
            "expected isinstance(plan, MoonepPlan) and len(plan) == 5"
        )
    names = ("dst_n", "cu_seqlens", "experts_to_copy", "src_n", "vtopk")
    if _named_fields(plan) != names:
        raise AssertionError(
            "expected plan._fields == ('dst_n', 'cu_seqlens', "
            "'experts_to_copy', 'src_n', 'vtopk')"
        )
    if tuple(plan.vtopk.shape) != shape:
        raise AssertionError("expected tuple(plan.vtopk.shape) == shape")
    if plan.dst_n is not plan.src_n:
        raise AssertionError("expected plan.dst_n is plan.src_n")
    if tuple(plan.dst_n.shape) != (shape[0] * shape[1],):
        raise AssertionError(
            "expected tuple(plan.dst_n.shape) == (shape[0] * shape[1],)"
        )
    if torch.count_nonzero(plan.dst_n).item():
        raise AssertionError(
            "expected not torch.count_nonzero(plan.dst_n).item()"
        )
    outputs = (plan.cu_seqlens, plan.experts_to_copy, plan.vtopk)
    if not _outputs_contiguous(outputs):
        raise AssertionError(
            "expected all((v.dtype == torch.int32 and v.is_contiguous() "
            "for v in outputs))"
        )
    cu, copies, _ = outputs
    if tuple(copies.shape) != (r, cu.numel() // 2):
        raise AssertionError(
            "expected tuple(copies.shape) == (r, cu.numel() // 2)"
        )
    if cu.shape != (2 * copies.shape[1],):
        raise AssertionError("expected cu.shape == (2 * copies.shape[1],)")
    _check_packed_storage(outputs)


def _check_packed_storage(outputs):
    cu, copies, _ = outputs
    pointers = {value.untyped_storage().data_ptr() for value in outputs}
    if len(pointers) != 1:
        raise AssertionError(
            "expected len({v.untyped_storage().data_ptr() for v in "
            "outputs}) == 1"
        )
    offsets = [value.storage_offset() for value in outputs]
    if offsets != [0, cu.numel(), cu.numel() + copies.numel()]:
        raise AssertionError(
            "expected [v.storage_offset() for v in outputs] == [0, "
            "cu.numel(), cu.numel() + copies.numel()]"
        )
    nbytes = sum(value.numel() * value.element_size() for value in outputs)
    if cu.untyped_storage().nbytes() != nbytes:
        raise AssertionError(
            "expected cu.untyped_storage().nbytes() == sum((v.numel() * "
            "v.element_size() for v in outputs))"
        )


def _check_saved(plan, tag):
    values = [item.cpu() for item in plan]
    if rank == 0:
        logging.info("%s %s", "CHECK", tag)
    path = args.out / f"{tag}-rank{rank}.pt"
    if args.impl == "reference":
        torch.save(values, path)
        return
    expected = torch.load(path, weights_only=True)
    for name, left, right in zip(_named_fields(plan), values, expected):
        if not _values_match(left, right):
            raise AssertionError((rank, tag, name))


def check(plan, tag, shape):
    _check_layout(plan, shape)
    _check_saved(plan, tag)


def _match_error(exact, text, actual, exc):
    if exact:
        if text != actual:
            raise AssertionError((text, actual)) from exc
        return
    if text not in actual:
        raise AssertionError(actual) from exc


def expect(error, action, text="", *, exact=False):
    try:
        action()
    except error as exc:
        _match_error(exact, text, str(exc), exc)
    else:
        raise AssertionError(f"expected {error.__name__}: {text}")


try:
    tpe, top = inputs(s, k, e, 29)
    old = launch(tpe, top)
    other = torch.npu.Stream()
    with torch.npu.stream(other):
        tpe2, top2 = inputs(s, k, e, 423)
        new = launch(tpe2, top2)
        if not (ctx.transport_stream == other):
            raise AssertionError("expected ctx.transport_stream == other")
    # Submit on the original stream again before host-side output comparisons.
    small_t, small = inputs(17, 3, 2 * r, 515)
    resized = moonep_plan(ctx, small_t, small)
    if not (ctx.transport_stream == torch.npu.current_stream()):
        raise AssertionError(
            "expected ctx.transport_stream == torch.npu.current_stream()"
        )
    if not (
        ctx.last_plan_shape == (17, 3) and ctx.reduce_copy_plan_token == 3
    ):
        raise AssertionError(
            "expected ctx.last_plan_shape == (17, 3) and "
            "ctx.reduce_copy_plan_token == 3"
        )
    if not (old.dst_n is new.dst_n and resized.dst_n is not old.dst_n):
        raise AssertionError(
            "expected old.dst_n is new.dst_n and resized.dst_n is not "
            "old.dst_n"
        )
    if not (len({x.cu_seqlens.data_ptr() for x in (old, new, resized)}) == 3):
        raise AssertionError(
            "expected len({x.cu_seqlens.data_ptr() for x in (old, new, "
            "resized)}) == 3"
        )
    check(old, "original", (s, k))
    check(new, "stream", (s, k))
    check(resized, "resized", (17, 3))
    restored = launch(tpe, top)
    if restored.dst_n is not old.dst_n:
        raise AssertionError("expected restored.dst_n is old.dst_n")
    if not (restored.cu_seqlens.data_ptr() != old.cu_seqlens.data_ptr()):
        raise AssertionError(
            "expected restored.cu_seqlens.data_ptr() != "
            "old.cu_seqlens.data_ptr()"
        )
    check(restored, "restored-spec", (s, k))
    check(old, "after-resize", (s, k))
    pending = ctx.pending_overflow
    epoch = ctx.bar_epoch_t
    if not (pending[0] is restored.cu_seqlens and pending[1] == s * k):
        raise AssertionError(
            "expected pending[0] is restored.cu_seqlens and pending[1] == "
            "s * k"
        )
    if not (pending[2].dtype == torch.bool and (not pending[2].item())):
        raise AssertionError(
            "expected pending[2].dtype == torch.bool and (not "
            "pending[2].item())"
        )
    bad_dtype = top.long()
    # dtype is rejected even when E is invalid, before epoch/bookkeeping
    # changes.
    expect(
        TypeError,
        lambda: moonep_plan(ctx, tpe[:0], bad_dtype),
        "tpe/topk 须为 int32"
        "（bincount/topk 默认 int64，需 .to(torch.int32)）："
        f"got {tpe.dtype} / {bad_dtype.dtype}",
        exact=True,
    )
    if r > 1:
        expect(
            ValueError,
            lambda: moonep_plan(ctx, tpe[: r - 1], top),
            f"E={r - 1} 不能被 R={r} 整除",
            exact=True,
        )
    oversized_e = (1024 // r + 1) * r
    too_many = torch.empty(oversized_e, device=tpe.device, dtype=tpe.dtype)
    expect(
        ValueError,
        lambda: moonep_plan(ctx, too_many, top),
        f"E={oversized_e} 超过 v1 上限 MAX_E=1024",
        exact=True,
    )
    if not (ctx.pending_overflow is pending and ctx.bar_epoch_t is epoch):
        raise AssertionError(
            "expected ctx.pending_overflow is pending and ctx.bar_epoch_t "
            "is epoch"
        )
    if not (ctx.last_plan_shape == (s, k) and ctx.reduce_copy_plan_token == 4):
        raise AssertionError(
            "expected ctx.last_plan_shape == (s, k) and "
            "ctx.reduce_copy_plan_token == 4"
        )
    for bad, boundary in ((-1, 0), (e, e - 1)):
        bad_top = top.contiguous().clone()
        bad_top[0, 0] = bad
        safe = bad_top.clamp(0, e - 1)
        counts = torch.bincount(safe.flatten().long(), minlength=e).int()
        clamped = launch(counts, bad_top)
        check(clamped, f"clamped-{boundary}", (s, k))
        if ctx.pending_overflow[0] is not clamped.cu_seqlens:
            raise AssertionError(
                "expected ctx.pending_overflow[0] is clamped.cu_seqlens"
            )
        if not (
            ctx.pending_overflow[1] == s * k and ctx.pending_overflow[2].item()
        ):
            raise AssertionError(
                "expected ctx.pending_overflow[1] == s * k and "
                "ctx.pending_overflow[2].item()"
            )
        if not (bad_top[0, 0].item() == bad):
            raise AssertionError("expected bad_top[0, 0].item() == bad")
        token = ctx.reduce_copy_plan_token
        # The first invalid call returns a handle. Flush at either plan
        # checkpoint.
        flush = (
            (lambda: finish_op(ctx)) if bad < 0 else (lambda: launch(tpe, top))
        )
        expect(RuntimeError, flush, "topk")
        if not (
            ctx.pending_overflow is None
            and ctx.reduce_copy_plan_token == token
        ):
            raise AssertionError(
                "expected ctx.pending_overflow is None and "
                "ctx.reduce_copy_plan_token == token"
            )
    final = launch(tpe, top)
    final.cu_seqlens[-1] = 0
    expect(RuntimeError, lambda: finish_op(ctx), "副本槽溢出")
    check(launch(tpe, top), "recovered", (s, k))
    finish_op(ctx)
    if args.impl == "pro":
        consumer = torch.npu.current_stream()
        producer = torch.npu.Stream()
        producer.wait_stream(consumer)
        with torch.npu.stream(producer):
            borrowed = top.clone(memory_format=torch.contiguous_format)
        consumer.wait_stream(producer)
        # Keep the consumer busy while the producer tries to reclaim the input.
        # The previous finish_op cleared the pending synchronous checkpoint.
        delay_input = torch.ones(
            (3072, 3072), dtype=torch.float16, device=top.device
        )
        delay_output = torch.empty_like(delay_input)
        for _ in range(24):
            torch.mm(delay_input, delay_input, out=delay_output)
        borrowed_plan = launch(tpe, borrowed)
        del borrowed
        with torch.npu.stream(producer):
            torch.full((s, k), e, dtype=top.dtype, device=top.device)
        producer.synchronize()
    else:
        # Generate the reference from the same routes with a live input.
        borrowed_plan = launch(tpe, top)
    check(borrowed_plan, "borrowed-topk", (s, k))
    finish_op(ctx)
    hot = torch.zeros_like(top)
    hot_counts = torch.bincount(hot.flatten().long(), minlength=e).int()
    hot_plan = launch(hot_counts, hot)
    weight = torch.full(
        (1, 8, 8), rank + 1, dtype=torch.bfloat16, device="npu"
    )
    views, scales = buf.prefetch_weight(
        plan=hot_plan,
        local_gate_weight=weight,
        local_up_weight=weight,
        local_down_weight=weight,
    )
    if not (len(views) == 3 and len(scales) == 0):
        raise AssertionError("expected len(views) == 3 and len(scales) == 0")
    for view in views:
        if not (torch.all(view[0] == rank + 1).item()):
            raise AssertionError(
                "expected torch.all(view[0] == rank + 1).item()"
            )
        replica = hot_plan.experts_to_copy[rank, 0].item()
        if replica >= 0:
            if not (torch.all(view[1] == replica + 1).item()):
                raise AssertionError(
                    "expected torch.all(view[1] == replica + 1).item()"
                )
    if ctx.pending_overflow is not None:
        raise AssertionError("expected ctx.pending_overflow is None")
    if r <= 16:
        # With 64 experts per rank, both output boundaries land on
        # 512-byte lines.
        wide_t, wide_top = inputs(17, 3, 64 * r, 811)
        wide = moonep_plan(ctx, wide_t, wide_top)
        check(wide, "aligned-output-boundaries", (17, 3))
        if wide.dst_n is not resized.dst_n:
            raise AssertionError("expected wide.dst_n is resized.dst_n")
        finish_op(ctx)
    logging.info("%s", f"CONTRACT_PASS {args.impl} rank={rank}")
finally:
    buf.destroy()
    dist.destroy_process_group()
