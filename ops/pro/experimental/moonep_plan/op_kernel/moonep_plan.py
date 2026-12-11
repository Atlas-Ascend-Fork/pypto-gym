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
"""PyTorch routing-plan entry point for MoonEP Buffer."""

__all__ = ["MoonepPlan", "moonep_plan"]

from typing import NamedTuple

import torch

from moonep_context import (
    MAX_E,
    MAX_R,
    check_pending_overflow,
    next_barrier_epoch,
    record_transport_event,
    sync_transport_stream,
)
from moonep_plan_runtime import launch_plan


class MoonepPlan(NamedTuple):
    """Routing outputs for one Buffer call, with one virtual expert ID
    per top-k entry.

    For R ranks and E experts, cu_seqlens holds the cumulative ends of this
    rank's 2*(E/R) slots. experts_to_copy[R, E/R] maps replica slots to expert
    IDs (-1 for an empty slot). vtopk has the same [S, K] shape as the input.
    These three tensors share storage allocated for this call. dst_n and src_n
    alias a read-only zero tensor of length S*K.
    """

    dst_n: torch.Tensor
    cu_seqlens: torch.Tensor
    experts_to_copy: torch.Tensor
    src_n: torch.Tensor
    vtopk: torch.Tensor


_PLACEHOLDERS = {}


def _zero_placeholder(num_rows, stream):
    # A context may change shape and later reuse the same read-only
    # placeholder.
    key = (stream.device, num_rows)
    cached = _PLACEHOLDERS.get(key)
    if cached is None:
        zero = torch.zeros(num_rows, dtype=torch.int32, device=stream.device)
        ready = torch.npu.Event()
        ready.record(stream)
        cached = _PLACEHOLDERS.setdefault(key, (zero, stream, ready))
    zero, producer, ready = cached
    if producer != stream:
        stream.wait_event(ready)
    return zero


def moonep_plan(context, tokens_per_expert, topk_experts_sk):
    """Return the five plan outputs on the caller's transport stream."""
    if (tokens_per_expert.dtype != torch.int32
            or topk_experts_sk.dtype != torch.int32):
        raise TypeError(
            "tpe/topk 须为 int32"
            "（bincount/topk 默认 int64，需 .to(torch.int32)）："
            f"got {tokens_per_expert.dtype} / {topk_experts_sk.dtype}"
        )
    stream = sync_transport_stream(context)
    r = context.rank_size
    if r > MAX_R:
        raise RuntimeError(f"EP 组规模 {r} 超过 MAX_R={MAX_R}"
                           "（dem/rhome 表维度上限）")
    s, k = topk_experts_sk.shape
    e = tokens_per_expert.shape[0]
    if e % r:
        raise ValueError(f"E={e} 不能被 R={r} 整除")
    if e > MAX_E:
        raise ValueError(f"E={e} 超过 v1 上限 MAX_E={MAX_E}")
    ub_bytes = 2 * r * e * 4
    budget = 192 * 1024
    if ub_bytes > budget:
        raise ValueError(
            f"plan 的 dem/order UB 需求 {ub_bytes}B 超过预算 {budget}B："
            f"R={r}, E={e}；当前支持 2*R*E*4 <= {budget}"
        )

    num_rows = s * k
    if topk_experts_sk.device == stream.device:
        # reshape and clamp can still be reading this storage after we return.
        topk_experts_sk.record_stream(stream)
    flat = topk_experts_sk.reshape(-1)
    bad_topk = ((flat < 0) | (flat >= e)).any()
    safe_topk = flat.clamp(0, e - 1).view(s, k)

    zero = _zero_placeholder(num_rows, stream)
    cu_end = 2 * (e // r)
    etc_end = cu_end + e
    packed = torch.empty(
        etc_end + num_rows, dtype=torch.int32, device=stream.device
    )
    cu = packed[:cu_end]
    etc = packed[cu_end:etc_end].view(r, e // r)
    vid = packed[etc_end:]

    next_barrier_epoch(context)
    launch_plan(context, tokens_per_expert, safe_topk, stream, packed)
    record_transport_event(context, stream=stream)
    check_pending_overflow(context)
    context.pending_overflow = (cu, num_rows, bad_topk)
    context.last_plan_shape = (s, k)
    context.reduce_copy_plan_token += 1
    return MoonepPlan(zero, cu, etc, zero, vid.view(s, k))
