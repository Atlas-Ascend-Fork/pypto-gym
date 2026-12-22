# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Flash MLA FullQuant: PyPTO-Pro fused kernel and public tensor interface."""

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch_npu
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.tilingkey import TilingKeyField


# Input scale validation.
DEFAULT_SOFTMAX_SCALE = 1.0 / math.sqrt(512.0)


def _softmax_scale(value):
    if isinstance(value, torch.Tensor):
        raise TypeError("softmax_scale must be a Python scalar")
    scale = DEFAULT_SOFTMAX_SCALE if value is None else float(value)
    if not math.isfinite(scale) or not 0 < scale <= torch.finfo(torch.float32).max:
        raise ValueError("softmax_scale must be finite and positive in float32")
    return scale


def validate_scales(q_descale, k_descale, softmax_scale):
    """Optional offline validation of CPU inputs before uploading them to the NPU."""
    if q_descale.device.type != "cpu" or k_descale.device.type != "cpu":
        raise ValueError("validate_scales expects CPU tensors")
    if q_descale.dtype != torch.float32 or k_descale.dtype != torch.float32 or k_descale.shape != (1,):
        raise TypeError("expected float32 descales and one global K scale")
    ss = _softmax_scale(softmax_scale)
    kd = float(k_descale[0])
    if not math.isfinite(kd) or kd <= 0:
        raise ValueError("k_descale must be finite and positive")
    qk_scale = ss * kd
    factor = k_descale * ss
    if not 0 < float(factor[0]) <= torch.finfo(torch.float32).max:
        raise ValueError("softmax_scale * k_descale is outside the positive float32 range")
    row_factors = q_descale * factor
    if not torch.isfinite(row_factors).all() or not (row_factors > 0).all():
        raise ValueError("row factors must be finite and positive in float32")
    return ss, kd, qk_scale


FP32 = pl.DT_FP32
M, N, D, V = 64, 256, 576, 512
PAGE, QK, VALUE = 128, D, V


@pl.vector_function
def _update_lookahead(values, state, running, first, half):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    for row in pl.range(half):
        if not first:
            alpha = vf.load_align(state, [2 * HALF + row, 0], dist=pl.LoadDist.BRC_B32)
        for chunk in pl.range(V // 64):
            col = chunk * 64
            part = vf.load_align(values, [row, col])
            if not first:
                old = vf.load_align(running, [row, col])
                old = vf.mul_dst_add(alpha, part, mask)
                part = old
            vf.store_align(running, part, mask, [row, col])


@pl.vector_function
def _fold_slices(values, maxima, sums, weights, result, lse, descale, slices, clear_output):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    stat = vf.update_mask(8, dtype=FP32)
    peak = vf.load_align(maxima, [0, 0], dist=pl.LoadDist.BRC_B32)
    for segment in pl.range(1, slices):
        maximum = vf.load_align(maxima, [segment, 0], dist=pl.LoadDist.BRC_B32)
        peak = vf.max(peak, maximum, mask)
    denom = vf.full(0.0, mask, dtype=FP32)
    for segment in pl.range(slices):
        maximum = vf.load_align(maxima, [segment, 0], dist=pl.LoadDist.BRC_B32)
        total = vf.load_align(sums, [segment, 0], dist=pl.LoadDist.BRC_B32)
        weight = vf.exp_sub(maximum, peak, mask)
        denom = vf.mul_add_dst_acc(denom, total, weight, mask)
        vf.store_align(weights, weight, stat, [segment, 0])
    empty = vf.eq(denom, vf.full(0.0, mask, dtype=FP32), mask)
    denom = vf.max(denom, vf.full(1.0, mask, dtype=FP32), mask)
    scale = vf.div(vf.full(descale, mask, dtype=FP32), denom, mask)
    if WriteLse:
        log_value = vf.add(peak, vf.ln(denom, mask), mask)
        log_value = vf.select(vf.full(float("inf"), mask, dtype=FP32), log_value, empty)
        vf.store_align(lse, log_value, stat, [0, 0])
    if clear_output:
        scale = vf.full(0.0, mask, dtype=FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for chunk in pl.range(VALUE // 64):
        col = chunk * 64
        acc = vf.full(0.0, mask, dtype=FP32)
        for segment in pl.range(slices):
            weight = vf.load_align(weights, [segment, 0], dist=pl.LoadDist.BRC_B32)
            value = vf.load_align(values, [segment, col])
            acc = vf.mul_add_dst_acc(acc, weight, value, mask)
        value = vf.mul(acc, scale, mask)
        converted = vf.astype(value, mask, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO,
                              round_mode=pl.VFRoundMode.CAST_RINT)
        vf.store_align(result, converted, mask, [0, col], dist=pl.StoreDist.PACK_B32)


class MlaKey:
    Heads = TilingKeyField(bits=4, values=[1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    Mode = TilingKeyField(bits=1, values=[0, 1])
    Direct = TilingKeyField(bits=1, values=[0, 1])
    Causal = TilingKeyField(bits=1, values=[0, 1])
    WriteLse = TilingKeyField(bits=1, values=[0, 1])
    Truncate = TilingKeyField(bits=1, values=[0, 1])
    Slices = TilingKeyField(bits=5, values=list(range(1, 33)))


HALF = M // 2
PRELOAD = 1
Q_SPLIT = PV_SPLIT = L0_EXTENT = 128
K_DEPTH = 3
L0_DEPTH = 2


@pl.vector_function
def _store_probabilities(out, a, b, c, d, mask, row):
    bits = pl.DT_FP8E4M3FN if Mode else pl.DT_HF8
    rounding = pl.VFRoundMode.CAST_RINT if Mode else pl.VFRoundMode.CAST_ROUND
    packed_a = vf.astype(a, mask, dtype=bits, round_mode=rounding)
    packed_b = vf.astype(b, mask, dtype=bits, round_mode=rounding)
    packed_c = vf.astype(c, mask, dtype=bits, round_mode=rounding)
    packed_d = vf.astype(d, mask, dtype=bits, round_mode=rounding)
    vf.store_align(out, packed_a, mask, [row, 0], dist=pl.StoreDist.PACK4_B32)
    vf.store_align(out, packed_b, mask, [row, 64], dist=pl.StoreDist.PACK4_B32)
    vf.store_align(out, packed_c, mask, [row, 128], dist=pl.StoreDist.PACK4_B32)
    vf.store_align(out, packed_d, mask, [row, 192], dist=pl.StoreDist.PACK4_B32)


@pl.vector_function
def _store_row_state(state, previous, peak, alpha, accumulation, mask, row, first):
    compact = vf.update_mask(8, dtype=FP32)
    total = vf.full(vf.reduce_sum(accumulation, mask), mask)
    if not first:
        last_sum = vf.load_align(previous, [HALF + row, 0], dist=pl.LoadDist.BRC_B32)
        total = vf.add(total, vf.mul(last_sum, alpha, mask), mask)
    vf.store_align(state, peak, compact, [row, 0])
    vf.store_align(state, total, compact, [HALF + row, 0])
    vf.store_align(state, alpha, compact, [2 * HALF + row, 0])


@pl.vector_function
def normalize(scores, scales, prob, previous, state, first, row_offset, visible, qk_scale, masked):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    for row in pl.range(HALF):
        scale_index = [0, row] if Direct else [row, 0]
        factor = vf.load_align(scales, scale_index, dist=pl.LoadDist.BRC_B32)
        factor = vf.muls(factor, qk_scale, mask)
        logits = (vf.mul(vf.load_align(scores, [row, 0]), factor, mask),
                  vf.mul(vf.load_align(scores, [row, 64]), factor, mask),
                  vf.mul(vf.load_align(scores, [row, 128]), factor, mask),
                  vf.mul(vf.load_align(scores, [row, 192]), factor, mask))
        valid = visible
        if Causal:
            token = 0
            for bit in pl.range(31):
                step = 1 << (30 - bit)
                token = token + step * pl.min(1, pl.max(0, row_offset + row - (token + step) * Heads + 1))
            valid = visible + token
        if masked:
            valid_lanes = (vf.update_mask(pl.max(0, pl.min(64, valid)), dtype=FP32),
                           vf.update_mask(pl.max(0, pl.min(64, valid - 64)), dtype=FP32),
                           vf.update_mask(pl.max(0, pl.min(64, valid - 128)), dtype=FP32),
                           vf.update_mask(pl.max(0, pl.min(64, valid - 192)), dtype=FP32))
            neutral = vf.full(-3.4028234663852886e38, mask, dtype=FP32)
            logits = (vf.select(logits[0], neutral, valid_lanes[0]),
                      vf.select(logits[1], neutral, valid_lanes[1]),
                      vf.select(logits[2], neutral, valid_lanes[2]),
                      vf.select(logits[3], neutral, valid_lanes[3]))
        peak = vf.max(vf.max(logits[0], logits[1], mask), vf.max(logits[2], logits[3], mask), mask)
        peak = vf.full(vf.reduce_max(peak, mask), mask)
        alpha = vf.full(0.0, mask, dtype=FP32)
        if not first:
            old = vf.load_align(previous, [row, 0], dist=pl.LoadDist.BRC_B32)
            peak = vf.max(peak, old, mask)
            alpha = vf.exp(vf.sub(old, peak, mask), mask)
        a, b, c, d = (vf.exp(vf.sub(logits[0], peak, mask), mask),
                      vf.exp(vf.sub(logits[1], peak, mask), mask),
                      vf.exp(vf.sub(logits[2], peak, mask), mask),
                      vf.exp(vf.sub(logits[3], peak, mask), mask))
        if masked:
            zero = vf.full(0.0, mask, dtype=FP32)
            a, b = vf.select(a, zero, valid_lanes[0]), vf.select(b, zero, valid_lanes[1])
            c, d = vf.select(c, zero, valid_lanes[2]), vf.select(d, zero, valid_lanes[3])
        _store_probabilities(prob, a, b, c, d, mask, row)
        accumulation = vf.add(vf.add(vf.add(a, b, mask), c, mask), d, mask)
        _store_row_state(state, previous, peak, alpha, accumulation, mask, row, first)


def signal_k(slot):
    if slot == 0:
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=4)
    elif slot == 1:
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=5)
    else:
        pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=6)


def wait_k(slot):
    if slot == 0:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=4)
    elif slot == 1:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=5)
    else:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=6)


def signal_k_ready(slot):
    if slot == 0:
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=4)
    elif slot == 1:
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=5)
    else:
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=6)


def wait_k_ready(slot):
    if slot == 0:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=4)
    elif slot == 1:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=5)
    else:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=6)


@dataclass(frozen=True)
class LaunchPlan:
    """Host-only workspace sizes, strides and scalar launch parameters."""

    rows: int
    pages: int
    tokens: int
    batch_count: int
    table_width: int
    q_batch: int
    q_token: int
    q_head: int
    s_batch: int
    s_token: int
    s_head: int
    ragged: int
    output_layout: int
    default_used: int
    softmax_scale: float


def _bounds(meta, plan, batch):
    size = plan.tokens // plan.batch_count
    first = batch * size
    last = first + size
    if not Direct and plan.ragged != 0 and plan.output_layout >= 2:
        first = pl.max(0, pl.min(plan.tokens, pl.astype(meta.cu[batch], pl.DT_INT64)))
        last = pl.max(first, pl.min(plan.tokens, pl.astype(meta.cu[batch + 1], pl.DT_INT64)))
    kv = pl.max(0, pl.min(plan.table_width * PAGE, pl.astype(meta.kv[batch], pl.DT_INT64)))
    # Each batch has an integral number of M tiles. Reserve one extra tile
    # per boundary without allocating B times the longest sequence.
    base = ((first * Heads + M - 1) // M + batch) * M
    return first, last - first, base, kv


def _split_count(meta, plan):
    tiles = 0
    longest = 0
    for batch in pl.range(plan.batch_count):
        first, size, base, kv = _bounds(meta, plan, batch)
        tiles = tiles + (size * Heads + M - 1) // M
        longest = pl.max(longest, kv)
    budget = pl.max(tiles, 1)
    return pl.min(Slices, pl.min((32 + budget - 1) // budget, pl.max(1, (longest + N - 1) // N)))


@pl.vector_function(mode="simt", max_threads=256)
def _stage_query(src, dst, scale, expanded, live: pl.DT_INT64):
    lane = pl.simt.linear_thread_idx()
    for col in pl.range(lane, D, 256):
        value = pl.simt.cast(0, pl.DT_UINT8)
        if live != 0:
            value = src[col]
        dst[col] = value
    if lane < 8:
        factor = pl.simt.cast(1.0, pl.DT_FP32)
        if live != 0:
            factor = scale[0]
        expanded[lane] = factor


@pl.vector_function(mode="simt", max_threads=256)
def _stage_page_row(src, dst, live: pl.DT_INT64):
    lane = pl.simt.linear_thread_idx()
    for col in pl.range(lane, D, 256):
        value = pl.simt.cast(0, pl.DT_UINT8)
        if live != 0:
            value = src[col]
        dst[col] = value


def _prepare_queries(inputs, plan, batch, bounds):
    first, size, base, kv = bounds
    count = size * Heads
    for row in pl.range(pl.get_block_idx(), (count + M - 1) // M * M, pl.get_block_num() * pl.get_subblock_num()):
        index = pl.min(row, count - 1)
        token = first + index // Heads
        head = index % Heads
        q_offset = batch * plan.q_batch + token * plan.q_token + head * plan.q_head
        s_offset = batch * plan.s_batch + token * plan.s_token + head * plan.s_head
        _stage_query[256](
            pl.make_tensor(pl.addptr(inputs.q, q_offset), [D]),
            pl.make_tensor(pl.addptr(inputs.padded, (base + row) * D), [D]),
            pl.make_tensor(pl.addptr(inputs.qs, s_offset), [1]),
            pl.make_tensor(pl.addptr(inputs.expanded, (base + row) * 8), [8]),
            pl.max(0, count - row),
        )


def _prepare_tail(inputs, plan, table, batch, kv):
    # No inactive table entry is dereferenced. Invalid tail bytes may encode
    # NaNs: mask them before PV, where multiplying them by zero is too late.
    valid = kv % PAGE
    if valid != 0:
        page = pl.astype(table[batch * plan.table_width + kv // PAGE], pl.DT_INT64)
        if page < 0 or page >= plan.pages:
            page = 0
            valid = 0
        for token in pl.range(pl.get_block_idx(), PAGE, pl.get_block_num() * pl.get_subblock_num()):
            _stage_page_row[256](
                pl.make_tensor(pl.addptr(inputs.cache, (page * PAGE + token) * D), [D]),
                pl.make_tensor(pl.addptr(inputs.tails, (batch * PAGE + token) * D), [D]),
                pl.max(0, valid - token),
            )


def _prepare_zero_page(inputs, plan):
    # The final workspace page is shared by all missing half-blocks.
    for token in pl.range(pl.get_block_idx(), PAGE, pl.get_block_num() * pl.get_subblock_num()):
        offset = (plan.batch_count * PAGE + token) * D
        zeros = pl.make_tensor(pl.addptr(inputs.tails, offset), [D])
        _stage_page_row[256](zeros, zeros, 0)


def _load_page(target, source, batch, logical):
    if logical < source.kv // PAGE:
        page = pl.astype(source.table[batch * source.width + logical], pl.DT_INT64)
        if page >= 0 and page < source.pages:
            pl.load(target, source.cache, [page, 0, 0], order=[1, 2])
        else:
            pl.load(target, source.tails, [source.zero, 0, 0], order=[1, 2])
    elif logical * PAGE < source.kv:
        pl.load(target, source.tails, [batch, 0, 0], order=[1, 2])
    else:
        pl.load(target, source.tails, [source.zero, 0, 0], order=[1, 2])


def load_k(source, batch, block, page_lo, page_hi, part):
    slot = part % K_DEPTH
    if part >= K_DEPTH:
        wait_k(slot)
    if Direct and (block + 1) * N <= source.kv:
        left = pl.astype(source.table[block * 2], pl.DT_INT64)
        right = pl.astype(source.table[block * 2 + 1], pl.DT_INT64)
        pl.load(page_lo[slot], source.cache, [pl.max(0, pl.min(left, source.pages - 1)), 0, 0], order=[1, 2])
        pl.load(page_hi[slot], source.cache, [pl.max(0, pl.min(right, source.pages - 1)), 0, 0], order=[1, 2])
    else:
        _load_page(page_lo[slot], source, batch, block * 2)
        _load_page(page_hi[slot], source, batch, block * 2 + 1)
    signal_k_ready(slot)


def qk_stage(work_q, work_kt, left, right, acc, handover, part):
    a = work_q.current()
    slot = part % K_DEPTH
    c = acc.current()
    wait_k_ready(slot)
    pl.gemm(c, a, work_kt[slot], l0a=left, l0b=right, splitk=Q_SPLIT)
    if part > 0:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=1)
    pl.move(handover.current(), c, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


def p_stage(scores, scale_tile, scales, row, probability_tiles, state, part, block, offsets, qk_scale):
    nd, nz, p = probability_tiles
    batch_start, kv_len, q_len = offsets
    kv_remaining = kv_len - block * N
    visible = kv_remaining
    if Causal:
        # For every live token t < q_len, visible + t never exceeds kv_remaining.
        visible = kv_remaining - q_len + 1
    nd_tile = nd.current()
    nz_tile = nz.current()
    factor = scale_tile.current()
    logits = scores.next()
    slot = part % (PRELOAD + 1)
    if part == 0:
        if Direct:
            offset = pl.min(row // M * M, Heads - M) + row % M
            pl.load(factor, scales, [0, offset])
        else:
            pl.load(factor, scales, [row, 0])
        if Direct and kv_remaining >= N:
            normalize(logits, factor, nd_tile, state[slot], state[slot],
                      True, row - batch_start, visible, qk_scale, False)
        else:
            normalize(logits, factor, nd_tile, state[slot], state[slot],
                      True, row - batch_start, visible, qk_scale, True)
    else:
        prev = (part + PRELOAD) % (PRELOAD + 1)
        if Direct and kv_remaining >= N:
            normalize(logits, factor, nd_tile, state[prev], state[slot],
                      False, row - batch_start, visible, qk_scale, False)
        else:
            normalize(logits, factor, nd_tile, state[prev], state[slot],
                      False, row - batch_start, visible, qk_scale, True)
    pl.move(nz_tile, nd_tile)
    pl.insert(p.next(), nz_tile, [pl.get_subblock_idx() * HALF, 0])


def pv_stage(p, cache, left, right, acc, handover, part):
    c = acc.current()
    pl.gemm(c, p.next(), cache[part % K_DEPTH], l0a=left, l0b=right, splitn=PV_SPLIT)
    signal_k(part % K_DEPTH)
    if part > 0:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=5)
    pl.move(handover.current(), c, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)


def finish_stage(part, rounds, row, segment, handover, running, state, numerator, stats):
    state_tile = state[part % (PRELOAD + 1)]
    product = handover.next()
    current = running.current()
    if part == 0:
        _update_lookahead(product, state_tile, current, True, HALF)
    else:
        _update_lookahead(product, state_tile, current, False, HALF)
    if part + 1 == rounds:
        pl.store(numerator, current, [segment, row, 0], order=[1, 2])
        # Only the first two sections are needed for merging. Alpha stays in UB.
        partial = pl.reinterpret(state_tile, shape=[2 * HALF, 8])
        pl.store(stats, partial, [segment, row // HALF, 0, 0], order=[2, 3])


def _cube_tiles(bits):
    work_q = pl.make_tile_group(
        type=pl.TileType(shape=[M, D], dtype=bits, target_memory=pl.MemorySpace.Mat),
        addrs=0, depth=1, mutex_ids="auto",
    )
    work_k = pl.make_tile_group(
        type=pl.TileType(shape=[N, D], dtype=bits, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=M * D, depth=K_DEPTH,
    )
    page_type = pl.TileType(shape=[N, D], valid_shape=[128, D], dtype=bits,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=0)
    page_lo = pl.make_tile_group(type=page_type,
                                addrs=[(M + N * slot) * D for slot in range(K_DEPTH)],
                                depth=K_DEPTH)
    page_hi = pl.make_tile_group(type=page_type,
                                addrs=[(M + N * slot) * D + 128 * 32 for slot in range(K_DEPTH)],
                                depth=K_DEPTH)
    work_v = pl.reinterpret(work_k, shape=[N, V])
    work_kt = pl.reinterpret(work_k, shape=[D, N], layout=pl.ZN)
    probability = pl.make_tile_group(
        type=pl.TileType(shape=[M, N], dtype=bits, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
        addrs=(M + N * K_DEPTH) * D, depth=1, mutex_ids="auto",
    )
    pv_left = pl.make_tile_group(
        type=pl.TileType(shape=[M, N], dtype=bits, target_memory=pl.MemorySpace.Left),
        addrs=0, depth=L0_DEPTH, mutex_ids="auto",
    )
    qk_left = pl.reinterpret(pv_left, shape=[M, Q_SPLIT])
    pv_right = pl.make_tile_group(
        type=pl.TileType(shape=[N, L0_EXTENT], dtype=bits, target_memory=pl.MemorySpace.Right),
        addrs=0, depth=L0_DEPTH, mutex_ids="auto",
    )
    qk_right = pl.reinterpret(pv_right, shape=[Q_SPLIT, N])
    pv_acc = pl.make_tile_group(
        type=pl.TileType(shape=[M, V], dtype=FP32, target_memory=pl.MemorySpace.Acc),
        addrs=0, depth=1, mutex_ids="auto",
    )
    qk_acc = pl.make_tile_group(type=pl.TileType(shape=[M, N], dtype=FP32,
                                                target_memory=pl.MemorySpace.Acc),
                                addrs=M * V * 4, depth=1, mutex_ids="auto")
    load_tiles = (work_q, page_lo, page_hi)
    qk_tiles = (work_kt, qk_left, qk_right, qk_acc)
    pv_tiles = (work_v, pv_left, pv_right, pv_acc)
    return load_tiles, qk_tiles, pv_tiles, probability


def _vector_tiles(bits):
    score_depth = 1
    stat_depth = PRELOAD + 1
    score_bytes = HALF * N * 4 * score_depth
    pv_bytes = HALF * V * 4 * score_depth
    accum_bytes = HALF * V * 4
    byte_tile = HALF * N
    stat_bytes = HALF * 8 * 4
    packed_base = score_bytes + pv_bytes + accum_bytes
    stat_base = packed_base + 2 * byte_tile
    scores = pl.make_tile_group(
        type=pl.TileType(shape=[HALF, N], dtype=FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND),
        addrs=0, depth=score_depth, mutex_ids="auto",
    )
    pv_values = pl.make_tile_group(
        type=pl.TileType(shape=[HALF, V], dtype=FP32, target_memory=pl.MemorySpace.Vec, layout=pl.ND),
        addrs=score_bytes, depth=score_depth, mutex_ids="auto",
    )
    running = pl.make_tile_group(
        type=pl.TileType(shape=[HALF, V], dtype=FP32, target_memory=pl.MemorySpace.Vec),
        addrs=score_bytes + pv_bytes, depth=1, mutex_ids="auto",
    )
    p_nd = pl.make_tile_group(
        type=pl.TileType(shape=[HALF, N], dtype=bits, target_memory=pl.MemorySpace.Vec, layout=pl.ND),
        addrs=packed_base, depth=1, mutex_ids="auto",
    )
    p_nz = pl.make_tile_group(
        type=pl.TileType(shape=[HALF, N], dtype=bits, target_memory=pl.MemorySpace.Vec, layout=pl.NZ),
        addrs=packed_base + byte_tile, depth=1, mutex_ids="auto",
    )
    stat_type = pl.TileType(shape=[1, HALF] if Direct else [HALF, 8], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    scale_tile = pl.make_tile_group(type=stat_type, addrs=stat_base, depth=1, mutex_ids="auto")
    state_type = pl.TileType(shape=[3 * HALF, 8], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    state = pl.make_tile_group(
        type=state_type, addrs=stat_base + stat_bytes, depth=stat_depth, mutex_ids="auto",
    )
    exchange_tiles = (scores, pv_values)
    probability_views = (p_nd, p_nz)
    return exchange_tiles, running, probability_views, scale_tile, state


def _cube_scan(query, source, cube_tiles, probability_scores, pv_values, batch, row, interval):
    load_tiles, qk_tiles, pv_tiles, probability = cube_tiles
    work_q, page_lo, page_hi = load_tiles
    work_kt, qk_left, qk_right, qk_acc = qk_tiles
    work_v, pv_left, pv_right, pv_acc = pv_tiles
    start, rounds = interval
    if Direct:
        # Shift the last 64-row read back to a full, in-bounds tile.
        pl.load(work_q.current(), query, [pl.min(row, Heads - M), 0])
    else:
        pl.load(work_q.current(), query, [row, 0])
    load_k(source, batch, start, page_lo, page_hi, 0)
    if rounds > 1:
        load_k(source, batch, start + 1, page_lo, page_hi, 1)
    qk_stage(work_q, work_kt, qk_left, qk_right, qk_acc, probability_scores, 0)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=0)
    for part in pl.range(rounds):
        if part + 1 < rounds:
            nxt = part + 1
            if nxt + 1 < rounds:
                load_k(source, batch, start + nxt + 1, page_lo, page_hi, nxt + 1)
            qk_stage(work_q, work_kt, qk_left, qk_right, qk_acc, probability_scores, nxt)
            pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=0)
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=2)
        pv_stage(probability, work_v, pv_left, pv_right, pv_acc, pv_values, part)
        pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=3)
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=4)
    for remaining in pl.range(pl.max(0, rounds - K_DEPTH), rounds):
        wait_k(remaining % K_DEPTH)
    pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=1)
    pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=5)


def _vector_scan(scales, probability, vector_tiles, row, segment, interval, offsets, qk_scale, numerator, stats):
    exchange_tiles, running, probability_views, scale_tile, state = vector_tiles
    scores, pv_values = exchange_tiles
    p_nd, p_nz = probability_views
    start, rounds = interval
    for part in pl.range(rounds):
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=0)
        if part > 0:
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=3)
        p_stage(scores, scale_tile, scales, row, (p_nd, p_nz, probability), state,
                part, start + part, offsets, qk_scale)
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=1)
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=2)
        if part > 0:
            pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=4)
            finish_stage(part - 1, rounds, row, segment, pv_values, running, state, numerator, stats)
            pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=5)
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=4)
    finish_stage(rounds - 1, rounds, row, segment, pv_values, running, state, numerator, stats)
    pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=5)
    pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=3)


def _output_indices(plan, first, local_row):
    token = first + local_row // Heads
    head = local_row % Heads
    row = first * Heads + local_row
    lse_index = head * plan.tokens + token
    if plan.output_layout <= 1:
        lse_index = first * Heads + head * (plan.tokens // plan.batch_count) + local_row // Heads
    if plan.output_layout == 1 or plan.output_layout == 3:
        row = lse_index
    return row, lse_index


def _compute_attention(inputs, meta, tiles, plan, workspace, split_count):
    cube_tiles, vector_tiles = tiles
    scores, pv_values = vector_tiles[0]
    probability = cube_tiles[3]
    group = pl.get_block_idx() // pl.get_subblock_num()
    bits = pl.DT_FP8E4M3FN if Mode else pl.DT_HF8
    if Direct:
        query = pl.make_tensor(inputs.q, [Heads, D], dtype=bits)
        scales = pl.make_tensor(inputs.qs, [1, Heads])
    else:
        query = pl.make_tensor(inputs.padded, [plan.rows, D], dtype=bits)
        scales = pl.make_tensor(inputs.expanded, [plan.rows, 8])
    cache = pl.make_tensor(inputs.cache, [plan.pages, PAGE, D], dtype=bits)
    tails = pl.make_tensor(inputs.tails, [plan.batch_count + 1, PAGE, D], dtype=bits)
    for batch in pl.range(plan.batch_count):
        first, q_len, batch_start, kv_len = _bounds(meta, plan, batch)
        row_tiles = (q_len * Heads + M - 1) // M
        blocks = pl.max(1, (kv_len + N - 1) // N)
        span = (blocks + split_count - 1) // split_count
        active = (blocks + span - 1) // span
        source = pl.make_tuple(cache=cache, tails=tails, table=meta.table, width=plan.table_width,
                               pages=plan.pages, kv=kv_len, zero=plan.batch_count)
        for task in pl.range(group, active * row_tiles, pl.get_block_num()):
            segment = task % active
            row = batch_start + task // active * M
            row_v = row + pl.get_subblock_idx() * HALF
            start = segment * span
            rounds = pl.min(span, blocks - start)
            with pl.section_cube():
                _cube_scan(query, source, cube_tiles, scores, pv_values, batch, row, (start, rounds))
            with pl.section_vector():
                _vector_scan(scales, probability, vector_tiles, row_v, segment, (start, rounds),
                             (batch_start, kv_len, q_len), plan.softmax_scale * meta.kd[0],
                             workspace.numerator, workspace.stats)


def _merge_rows(numerator, stats, meta, out, lse, plan, split_count):
    value_bytes = Slices * VALUE * 4
    stats_bytes = Slices * 32
    vals_group = pl.make_tile_group(
        type=pl.TileType(shape=[Slices, VALUE], dtype=FP32, target_memory=pl.MemorySpace.Vec),
        addrs=0, mutex_ids="auto", depth=1,
    )
    stat_type = pl.TileType(shape=[Slices, 8], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    highs_group = pl.make_tile_group(type=stat_type, addrs=value_bytes, mutex_ids="auto", depth=1)
    sums_group = pl.make_tile_group(type=stat_type, addrs=value_bytes + stats_bytes, mutex_ids="auto", depth=1)
    weights = pl.make_tile_group(type=stat_type, addrs=value_bytes + 2 * stats_bytes, mutex_ids="auto", depth=1)
    logs = pl.make_tile_group(
        type=pl.TileType(shape=[1, 8], valid_shape=[1, 1], dtype=FP32, target_memory=pl.MemorySpace.Vec),
        addrs=value_bytes + 3 * stats_bytes, mutex_ids="auto", depth=1,
    )
    result = pl.make_tile_group(
        type=pl.TileType(shape=[1, VALUE], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec),
        addrs=value_bytes + 3 * stats_bytes + 32, mutex_ids="auto", depth=1,
    )
    for batch in pl.range(plan.batch_count):
        first, size, base, kv = _bounds(meta, plan, batch)
        blocks = pl.max(1, (kv + N - 1) // N)
        span = (blocks + split_count - 1) // split_count
        active = (blocks + span - 1) // span
        keep = plan.default_used
        if Truncate:
            keep = pl.astype(meta.used[batch], pl.DT_INT64)
        for local_row in pl.range(pl.get_block_idx(), size * Heads, pl.get_block_num() * pl.get_subblock_num()):
            row = base + local_row
            # The second 64-row read covers heads 32..95. Keep its upper half.
            if Direct and Heads == 96 and local_row >= M:
                row = row + HALF
            vals = vals_group.current()
            highs = highs_group.current()
            totals = sums_group.current()
            pl.load(vals, numerator, [0, row, 0], order=[0, 2])
            subblock, lane = row // HALF, row % HALF
            pl.load(highs, stats, [0, subblock, lane, 0], order=[0, 3])
            pl.load(totals, stats, [0, subblock, HALF + lane, 0], order=[0, 3])
            clear = local_row >= keep * Heads
            _fold_slices(vals, highs, totals, weights.current(), result.current(), logs.current(),
                         meta.kd[0], active, clear)
            dst, idx = _output_indices(plan, first, local_row)
            pl.store(out, result.current(), [dst, 0])
            if WriteLse:
                pl.store(lse, logs.current(), [idx, 0])


def _prepare_inputs(inputs, meta, plan):
    _prepare_zero_page(inputs, plan)
    for batch in pl.range(plan.batch_count):
        bounds = _bounds(meta, plan, batch)
        if not Direct:
            _prepare_queries(inputs, plan, batch, bounds)
        _prepare_tail(inputs, plan, meta.table, batch, bounds[3])


def _device_workspace(scratch, plan):
    # Byte storage for queries and page tails, then aligned FP32 buffers.
    rows = plan.rows
    tails = pl.addptr(scratch, rows * D)
    expanded = pl.make_ptr(pl.addptr(tails, (plan.batch_count + 1) * PAGE * D), FP32)
    values = pl.addptr(expanded, rows * 8)
    stats = pl.addptr(values, Slices * rows * V)
    return pl.make_tuple(
        padded=scratch, tails=tails, expanded=expanded,
        numerator=pl.make_tensor(values, [Slices, rows, V]),
        stats=pl.make_tensor(stats, [Slices, rows // HALF, 2 * HALF, 8]),
    )


def _run_attention(inputs, meta, plan, workspace, result):
    bits = pl.DT_FP8E4M3FN if Mode else pl.DT_HF8
    count = plan.tokens * Heads
    out_ptr = pl.make_ptr(result)
    out = pl.make_tensor(out_ptr, [count, VALUE])
    lse_ptr = pl.make_ptr(pl.addptr(out_ptr, count * VALUE), FP32)
    lse = pl.make_tensor(lse_ptr, [count, 1])
    if Direct:
        # Single-token rows are fixed. A shorter cache simply reduces the
        # number of active segments, even for an overallocated page table.
        split_count = Slices
    else:
        split_count = _split_count(meta, plan)
    if not Direct or meta.kv[0] <= 0 or meta.kv[0] % N != 0:
        with pl.section_vector():
            _prepare_inputs(inputs, meta, plan)
            pl.system.bar_all()
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        with pl.section_cube():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    _compute_attention(inputs, meta, (_cube_tiles(bits), _vector_tiles(bits)), plan, workspace, split_count)
    with pl.section_cube():
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        _merge_rows(workspace.numerator, workspace.stats, meta, out, lse, plan, split_count)


@lru_cache(maxsize=32)
def get_flash_mla_fullquant_kernel(query_strides, scale_strides, output_layout, keep_limit, softmax_scale):
    """Return the JIT kernel for the given strides, output layout and host scalar settings."""
    # Only immutable layout attributes are specialized. Tensor addresses and
    # sequence lengths remain runtime inputs, including on a cached launch.
    use_all = keep_limit is None
    host_limit = 0 if use_all else keep_limit
    q_batch, q_token, q_head = query_strides
    s_batch, s_token, s_head = scale_strides

    @pl.jit(auto_mutex=True, tiling_key=MlaKey, name="flash_mla_fullquant_fused")
    def flash_mla_fullquant_kernel(
        query_ptr: pl.Ptr[pl.DT_UINT8], cache: pl.Tensor[[pl.DYNAMIC], pl.DT_UINT8],
        scale_ptr: pl.Ptr[FP32], k_descale: pl.Tensor[[1], FP32],
        table: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32], lengths: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
        cu: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32], used: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
        scratch: pl.Ptr[pl.DT_UINT8], result: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    ):
        if Direct:
            batch_count = 1
            tokens = 1
            rows = (Heads + M - 1) // M * M
        else:
            batch_count = lengths.shape[0]
            tokens = result.shape[0] // Heads
            rows = (result.shape[0] + M - 1) // M * M
            if batch_count > 1:
                rows = rows + batch_count * M
        plan = pl.make_tuple(
            rows=rows, pages=cache.shape[0] // (PAGE * D), tokens=tokens,
            batch_count=batch_count, table_width=table.shape[0] // batch_count,
            q_batch=q_batch, q_token=q_token, q_head=q_head,
            s_batch=s_batch, s_token=s_token, s_head=s_head,
            ragged=cu.shape[0] - batch_count, output_layout=output_layout,
            default_used=tokens if use_all else host_limit, softmax_scale=softmax_scale,
        )
        space = _device_workspace(scratch, plan)
        inputs = pl.make_tuple(q=query_ptr, qs=scale_ptr, cache=pl.make_ptr(cache),
                               padded=space.padded, tails=space.tails, expanded=space.expanded)
        meta = pl.make_tuple(kv=lengths, cu=cu, used=used, table=table, kd=k_descale)
        _run_attention(inputs, meta, plan, space, result)

    return flash_mla_fullquant_kernel


LAYOUT_Q = ("BSND", "BNSD", "TND", "TND_NTD")


LAYOUT_KV = ("PA_BBND", "PA_BNBD")


LAYOUT_OUT = ("BSND", "BNSD", "TND", "NTD")


HEADS = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def _validate_quantized_dtype(q, k_cache, quant_mode):
    if quant_mode not in (0, 1):
        raise ValueError("quant_mode must be 0 (HIF8) or 1 (FP8 E4M3)")
    dtypes = (
        (torch.float8_e4m3fn,) if quant_mode == 1 else
        (torch.int8, torch.uint8, getattr(torch_npu, "hifloat8", None))
    )
    if q.dtype not in dtypes or k_cache.dtype not in dtypes:
        raise TypeError("Q and KV cache must use the selected 8-bit format")


def _validate_layout(q, k_cache, block_table, cache_seqlens, layouts, head_dim_v):
    layout_q, layout_kv, layout_out = layouts
    if block_table.dtype != torch.int32 or cache_seqlens.dtype != torch.int32:
        raise TypeError("block_table and cache_seqlens must be int32")
    if layout_kv == "PA_NZ":
        raise NotImplementedError("PA_NZ cache layout is not supported")
    if layout_q not in LAYOUT_Q or layout_kv not in LAYOUT_KV or layout_out not in LAYOUT_OUT:
        raise ValueError("unsupported Q, KV or output layout")
    if head_dim_v != VALUE or q.shape[-1] != QK or k_cache.shape[-1] != QK:
        raise ValueError("MLA requires head_dim_qk=576 and head_dim_v=512")


def _validate_mask(mask_mode, attn_mask):
    if mask_mode not in (0, 3):
        raise ValueError("mask_mode must be 0 or 3")
    if mask_mode != 3:
        return
    if attn_mask is None or attn_mask.dtype != torch.int8 or attn_mask.shape != (2048, 2048):
        raise ValueError("mask_mode=3 requires attn_mask int8 (2048, 2048)")


def _check_vector(x, device, count, name):
    if x.dtype != torch.int32 or x.device != device:
        raise ValueError(f"{name} must be int32 on the query device")
    if x.shape != (count,) or not x.is_contiguous():
        raise ValueError(f"{name} must be a contiguous vector of length {count}")


def _batch_strides(x, s, h):
    # Absolute token indices already include the batch prefix.
    return x.stride(0) - x.shape[s] * x.stride(s), x.stride(s), x.stride(h)


def _query_geometry(q, scale, layout, batch, cu):
    if q.shape[:-1] != scale.shape or q.stride(-1) != 1:
        raise ValueError("q_descale shape or query feature stride is invalid")
    if layout in ("BSND", "BNSD"):
        if q.ndim != 4 or q.shape[0] != batch:
            raise ValueError("query rank or batch does not match layout")
        s, h = (1, 2) if layout == "BSND" else (2, 1)
        tokens, heads = batch * q.shape[s], q.shape[h]
        strides = _batch_strides(q, s, h) + _batch_strides(scale, s, h)
        return tokens, heads, strides, False
    if q.ndim != 3 or (cu is None and batch != 1):
        raise ValueError("TND requires rank 3 and cumulative lengths for multiple batches")
    if cu is not None:
        _check_vector(cu, q.device, batch + 1, "cu_seqlens_q")
    return q.shape[0], q.shape[1], (0, *q.stride()[:2], 0, *scale.stride()), cu is not None


def _check_inputs(q, cache, qs, kd, table, lengths):
    if qs.dtype != torch.float32 or kd.dtype != torch.float32 or kd.shape != (1,):
        raise TypeError("q_descale and k_descale must be float32 with one global K scale")
    if any(x.device != q.device for x in (cache, qs, kd, table)):
        raise ValueError("query, cache, scales and page table must be on the same device")
    if cache.ndim != 4 or tuple(cache.shape[1:3]) not in ((PAGE, 1), (1, PAGE)) or not cache.is_contiguous():
        raise ValueError("expected a contiguous cache with 128 tokens and one head per page")
    if table.ndim != 2 or not table.is_contiguous() or not table.size(0):
        raise ValueError("expected a contiguous page table with a nonempty batch")
    _check_vector(lengths, q.device, table.size(0), "cache_seqlens")


def _flat_storage(x):
    # A metadata-only view preserves BNSD strides, even for a transposed query.
    span = 1 + sum((n - 1) * stride for n, stride in zip(x.shape, x.stride()))
    return x.as_strided((span,), (1,))


def _workspace(plan, slices, device):
    query_bytes = plan.rows * D
    tail_bytes = (plan.batch_count + 1) * PAGE * D
    scale_elements = plan.rows * 8
    partial_elements = slices * plan.rows * (V + 2 * 8)
    size = query_bytes + tail_bytes + 4 * (scale_elements + partial_elements)
    return torch.empty(size, dtype=torch.uint8, device=device)


def _result_views(out, lse, plan, heads, write_lse):
    tokens, batch = plan.tokens, plan.batch_count
    if plan.output_layout <= 1:
        shape = (batch, tokens // batch, heads)
        log_shape = (batch, heads, tokens // batch)
        if plan.output_layout == 1:
            shape = log_shape
    else:
        shape = (tokens, heads)
        log_shape = (heads, tokens)
        if plan.output_layout == 3:
            shape = log_shape
    return out.view(*shape, V), lse.view(log_shape) if write_lse else lse


def _launch_attention(inputs, plan, options):
    q, cache, qs, kd, table, lengths, cu, used = inputs
    heads, mode, causal, write_lse = options
    min_tiles = max(1, math.ceil(plan.tokens * heads / M))
    slices = min(math.ceil(32 / min_tiles), max(1, math.ceil(plan.table_width / 2)))
    limit = int(os.getenv("FLA_FULLQUANT_FD_MAX_SLICES") or 0)
    if limit > 0:
        slices = min(slices, limit)
    count = plan.tokens * heads
    work = _workspace(plan, slices, q.device)
    result = torch.empty((count, V + 2 * int(write_lse)), dtype=torch.bfloat16, device=q.device)
    query = _flat_storage(q).view(torch.uint8)
    pages = cache.view(torch.uint8).view(-1) if plan.pages else query[:1]
    direct = (plan.batch_count == 1 and plan.tokens == 1 and plan.pages > 0 and heads >= M and not causal
              and q.is_contiguous() and qs.is_contiguous())
    core_num = min(32, torch.npu.get_device_properties(q.device).cube_core_num)
    kernel = get_flash_mla_fullquant_kernel(
        (plan.q_batch, plan.q_token, plan.q_head), (plan.s_batch, plan.s_token, plan.s_head),
        plan.output_layout, None if plan.default_used == plan.tokens else plan.default_used, plan.softmax_scale,
    )
    kernel[None, core_num, {
        "Heads": heads, "Mode": mode, "Direct": int(direct), "Causal": int(causal),
        "WriteLse": int(write_lse), "Truncate": int(used is not None), "Slices": slices,
    }](query, pages, _flat_storage(qs), kd, table.view(-1), lengths,
       cu if plan.ragged else lengths, used if used is not None else lengths, work, result)
    flat = result.view(-1)
    out = flat[:count * V]
    logs = flat[count * V:].view(torch.float32) if write_lse else torch.empty(0, device=q.device, dtype=torch.float32)
    return _result_views(out, logs, plan, heads, write_lse)


def flash_mla_fullquant(
    q, k_cache, q_descale, k_descale, block_table, cache_seqlens, quant_mode, *,
    cu_seqlens_q=None, seqused_q=None, attn_mask=None,
    head_dim_v=VALUE, softmax_scale=None, mask_mode=0, max_seqlen_q=-1,
    max_seqlen_kv=-1, layout_q="BSND", layout_kv="PA_BNBD", layout_out="BSND",
    return_softmax_lse=False,
):
    """Return (BF16 attention, FP32 LSE or an empty FP32 tensor)."""
    _validate_quantized_dtype(q, k_cache, quant_mode)
    ss = _softmax_scale(softmax_scale)
    _validate_layout(q, k_cache, block_table, cache_seqlens, (layout_q, layout_kv, layout_out), head_dim_v)
    _validate_mask(mask_mode, attn_mask)
    _check_inputs(q, k_cache, q_descale, k_descale, block_table, cache_seqlens)
    batch, width = block_table.shape
    tokens, heads, strides, ragged = _query_geometry(q, q_descale, layout_q, batch, cu_seqlens_q)
    if tokens == 0 or heads not in HEADS:
        raise ValueError("invalid query token or head count")
    if layout_out in ("BSND", "BNSD") and tokens % batch != 0:
        raise ValueError("nonuniform output shape")
    default_used = tokens
    if seqused_q is not None:
        if seqused_q.device.type == "cpu" and batch == 1 and seqused_q.shape == (1,):
            if seqused_q.dtype != torch.int32:
                raise TypeError("seqused_q must be int32")
            default_used = int(seqused_q[0])
            seqused_q = None
        else:
            _check_vector(seqused_q, q.device, batch, "seqused_q")
    rows = (math.ceil(tokens * heads / M) + (batch if batch > 1 else 0)) * M
    plan = LaunchPlan(rows, k_cache.shape[0], tokens, batch, width, *strides, int(ragged),
                      LAYOUT_OUT.index(layout_out), default_used, ss)
    args = (q, k_cache, q_descale, k_descale, block_table, cache_seqlens, cu_seqlens_q, seqused_q)
    return _launch_attention(args, plan, (heads, quant_mode, mask_mode == 3, return_softmax_lse))


def _checked_entry(function, expected, mode_index, args, kwargs):
    actual_mode = args[mode_index] if len(args) > mode_index else kwargs.get("quant_mode")
    if actual_mode != expected:
        raise ValueError(f"this entry requires quant_mode={expected}")
    return function(*args, **kwargs)


def flash_mla_fullquant_fp8(*args, **kwargs):
    return _checked_entry(flash_mla_fullquant, 1, 6, args, kwargs)


def flash_mla_fullquant_hif8(*args, **kwargs):
    return _checked_entry(flash_mla_fullquant, 0, 6, args, kwargs)
