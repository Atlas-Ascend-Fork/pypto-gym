# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Paired dot products, weighted reductions and stable selection."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from ._tiles import (
    _acc_fp32_tiles,
    _l0a_fp4_tiles,
    _l0a_scale_tiles,
    _l0b_fp4_tiles,
    _l0b_scale_tiles,
    _l1_fp4_tiles,
    _l1_scale_nn_tiles,
    _l1_scale_zz_tiles,
)

if TYPE_CHECKING:
    from ._tiling import ShortKV


def _dot_heads(q, qs, key, ks, dots, counts, extent):
    ax = _l1_fp4_tiles(32, 128, 0, 1)
    bx = _l1_fp4_tiles(128, 128, 16384, 1)
    asx = _l1_scale_zz_tiles(32, 4, 49152, 1)
    bsx = _l1_scale_nn_tiles(4, 128, 53248, 1)
    la = _l0a_fp4_tiles(32, 128, 0, 1)
    lb = _l0b_fp4_tiles(128, 128, 0, 1)
    pa = _l0a_scale_tiles(32, 4, 0, 1)
    pb = _l0b_scale_tiles(4, 128, 0, 1)
    acc = _acc_fp32_tiles(32, 128, 0, 1)
    core = pl.get_block_idx() // pl.get_subblock_num()
    for task in pl.range(core, extent.rows * (extent.width // 128), pl.get_block_num()):
        row = task // (extent.width // 128)
        col = task % (extent.width // 128) * 128
        batch = row // extent.seq
        limit = extent.length
        if extent.compact != 0:
            count = counts[row]
            if 0 <= count and count <= 2048:
                limit = count * 8
            else:
                limit = 0
        if col < limit:
            live = pl.min(extent.length - col, 128)
            left = ax.current()
            right = bx.current()
            a_scale = asx.current()
            b_scale = bsx.current()
            c = acc.current()
            pl.set_validshape(right, [live, 128])
            pl.set_validshape(b_scale, [4, live])
            pl.load(left, q, [row * 32, 0])
            pl.load(right, key, [batch * extent.length + col, 0])
            pl.load(a_scale, qs, [row * 32, 0, 0], order=[0, 1])
            pl.load(b_scale, ks, [batch * extent.length + col, 0, 0], order=[1, 0])
            pl.gemm_mx(
                c, left, right, a_scale, b_scale, l0a=la, l0b=lb, scale_a=pa, scale_b=pb, trans_b=True, init=True
            )
            pl.set_validshape(c, [32, live])
            pl.store(dots, c, [task * 32, 0])


def _dot_produce(row, col, key_row, length, inputs, l1, l0, shared, slot_id):
    left = l1.ax.current()
    a_scale = l1.asx.current()
    pl.load(left, inputs.query, [row * 32, 0])
    pl.load(a_scale, inputs.query_scales, [row * 32, 0, 0], order=[0, 1])
    _dot_compute(
        col, key_row, length, inputs, pl.make_tuple(left=left, a_scale=a_scale, bx=l1.bx, bsx=l1.bsx), l0, shared,
        slot_id,
    )


def _dot_compute(col, key_row, length, inputs, l1, l0, shared, slot_id):
    if ShortKV == 1:
        right = l1.bx.current()
    else:
        right = l1.bx[0]
    b_scale = l1.bsx.current()
    c = l0.acc.current()
    key_offset = key_row * length + col
    pl.load(right, inputs.key, [key_offset, 0])
    pl.load(b_scale, inputs.ks, [key_offset, 0, 0], order=[1, 0])
    pl.gemm_mx(
        c, l1.left, right, l1.a_scale, b_scale, l0a=l0.la, l0b=l0.lb, scale_a=l0.pa, scale_b=l0.pb, trans_b=True,
        init=True,
    )
    _dot_publish(c, shared, slot_id)


@pl.vector_function
def _copy_pa_payload_to_nz(raw, payload):
    lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    for record in pl.range(32):
        source = record * 136
        target = record * 64
        first = vf.load_align(
            raw + source, lanes, dtype=pl.DT_UINT32, block_stride=2, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY
        )
        second = vf.load_align(
            raw + source + 8, lanes, dtype=pl.DT_UINT32, block_stride=2, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY
        )
        vf.store_align(payload, first, lanes, target)
        vf.store_align(payload, second, lanes, target + 2048)


def _dot_wide(col, key_row, length, inputs, tiles, shared, slots, load_key, reuse_pa):
    key_l0 = tiles.lb[slots.key_slot]
    key_scale_l0 = tiles.pb[slots.key_slot]
    if load_key:
        right = tiles.bx[slots.key_slot]
        b_scale = tiles.bsx[slots.key_slot]
        key_offset = key_row * length + col
        if reuse_pa != 0:
            pl.load(right, inputs.key, [key_offset, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(b_scale, inputs.ks, [key_offset, 0, 0], order=[1, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
        else:
            pl.load(right, inputs.key, [key_offset, 0])
            pl.load(b_scale, inputs.ks, [key_offset, 0, 0], order=[1, 0])
        transposed = pl.reinterpret(tiles.bx, shape=[128, 512], layout=pl.ZN)
        pl.move(key_l0, transposed[slots.key_slot])
        pl.move(key_scale_l0, b_scale)
    c = tiles.acc.next()
    pl.matmul_mx(c, tiles.query_l0, key_l0, tiles.query_scale_l0, key_scale_l0)
    _publish_wide(c, shared, slots.slot_id)


def _publish_wide(c, shared, slot_id):
    if slot_id == 0:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=3)
    else:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=5)
    slot = shared.next()
    pl.move(slot, c, [0, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)
    pl.move(slot, c, [0, 256], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec1)
    if slot_id == 0:
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=4)
    else:
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=6)


def _dot_compute_resident_query(
    col, key_row, length, inputs, tiles, shared, slots, load_key, pair_key_ptr, pair_active
):
    key_l0 = tiles.lb[slots.key_slot]
    key_scale_l0 = tiles.pb[slots.key_slot]
    if load_key:
        right = tiles.bx[slots.key_slot]
        b_scale = tiles.bsx[slots.key_slot]
        key_offset = key_row * length + col
        if pair_active:
            nz_type = pl.reinterpret(tiles.bx, dtype=pl.DT_BF16, shape=[512, 16], layout=pl.NZ)
            nz_source = pl.make_tensor(pl.make_ptr(pl.addptr(pair_key_ptr, key_offset * 64), pl.DT_BF16), [512, 16])
            pl.load(nz_type[slots.key_slot], nz_source, [0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
        else:
            pl.load(right, inputs.key, [key_offset, 0])
        pl.load(b_scale, inputs.ks, [key_offset, 0, 0], order=[1, 0])
        transposed = pl.reinterpret(tiles.bx, shape=[128, 256], layout=pl.ZN)
        pl.move(key_l0, transposed[slots.key_slot])
        pl.move(key_scale_l0, b_scale)
    c = tiles.acc.next()
    pl.matmul_mx(c, tiles.query_l0, key_l0, tiles.query_scale_l0, key_scale_l0)
    _dot_publish(c, shared, slots.slot_id)


def _dot_publish(c, shared, slot_id):
    if slot_id == 0:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=3)
    else:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=5)
    slot = shared.next()
    pl.move(slot, c, [0, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)
    pl.move(slot, c, [32, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec1)
    if slot_id == 0:
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=4)
    else:
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=6)


@pl.vector_function
def _score_fused_heads(dots, weights, scores):
    active = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    zero = vf.full(0.0, active, dtype=pl.DT_BF16)
    acc = vf.full(0.0, active, dtype=pl.DT_BF16)
    for head in pl.range(32):
        dot = vf.load_align(dots, [head, 0], dtype=pl.DT_BF16)
        rectified = vf.max(dot, zero, active)
        weight = vf.load_align(weights, head, dist=pl.LoadDist.BRC_B16, dtype=pl.DT_BF16)
        acc = vf.mul_add_dst_acc(acc, rectified, weight, active)
    vf.store_align(scores, acc, active, [0, 0])


@pl.vector_function
def _score_halves(dots, weights, block_mask, scores, col: pl.DT_UINT16, masked: pl.DT_INT64):
    active = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    zero = vf.full(0.0, active, dtype=pl.DT_BF16)
    left = vf.full(0.0, active, dtype=pl.DT_BF16)
    right = vf.full(0.0, active, dtype=pl.DT_BF16)
    for head in pl.range(32):
        dot_left = vf.load_align(dots, [head, 0], dtype=pl.DT_BF16)
        dot_right = vf.load_align(dots, [head, 128], dtype=pl.DT_BF16)
        rectified_left = vf.max(dot_left, zero, active)
        rectified_right = vf.max(dot_right, zero, active)
        weight = vf.load_align(weights, head, dist=pl.LoadDist.BRC_B16, dtype=pl.DT_BF16)
        left = vf.mul_add_dst_acc(left, rectified_left, weight, active)
        right = vf.mul_add_dst_acc(right, rectified_right, weight, active)
    if masked != 0:
        lanes = vf.arange(col, dtype=pl.DT_UINT16)
        blocks = vf.shift_right(lanes, 3, active)
        right_blocks = vf.add(blocks, vf.full(16, active, dtype=pl.DT_UINT16), active)
        gathered_left = vf.gather(block_mask, blocks, active)
        gathered_right = vf.gather(block_mask, right_blocks, active)
        # VGATHER zero-extends UINT8 to 16 bits while the frontend retains UINT8.
        live_left = vf.bit_cast(gathered_left, dtype=pl.DT_UINT16)
        live_right = vf.bit_cast(gathered_right, dtype=pl.DT_UINT16)
        lane_mask = vf.full(7, active, dtype=pl.DT_UINT16)
        offset = vf.and_(lanes, lane_mask, active)
        valid_left = vf.lt(offset, live_left, active)
        valid_right = vf.lt(offset, live_right, active)
        neg_bits = vf.full(65408, active, dtype=pl.DT_UINT16)
        neg = vf.bit_cast(neg_bits, dtype=pl.DT_BF16)
        vf.store_align(scores, vf.select(left, neg, valid_left), active, [0, 0])
        vf.store_align(scores, vf.select(right, neg, valid_right), active, [0, 128])
    else:
        vf.store_align(scores, left, active, [0, 0])
        vf.store_align(scores, right, active, [0, 128])


@pl.vector_function(mode="simt", max_threads=128)
def _mask_fused_scores(scores, mask, visible, col, compact):
    lane = pl.simt.linear_thread_idx()
    live = mask[lane // 8]
    tail = compact != 0 and lane % 8 >= live
    if col + lane >= visible[0] or live == 0 or tail:
        scores[0, lane] = pl.simt.bitcast(pl.simt.cast(65408, pl.DT_UINT16), pl.DT_BF16)


def _dot_consume(row, col0, layout, outputs, tiles, slot_id, active):
    col = col0
    wt = tiles.weight_group.next()
    result = tiles.result_group.next()
    if active:
        pl.load(wt, pl.make_tensor(pl.addptr(outputs.weights, row * 32), [1, 32]), [0, 0])
    if slot_id == 0:
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=4)
    else:
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=6)
    slot = tiles.shared.next()
    if active:
        _score_fused_heads(slot, wt, result)
    if slot_id == 0:
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=3)
    else:
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=5)
    if active:
        _mask_fused_scores[128](
            result, pl.make_tensor(pl.addptr(outputs.mask_ptr, row * layout.mstride + col // 8), [16]),
            pl.make_tensor(pl.addptr(outputs.visible_ptr, row), [1]), col, layout.compact,
        )
        pl.store(pl.make_tensor(pl.addptr(outputs.score_ptr, row * layout.width + col), [1, 128]), result, [0, 0])


def _dot_consume_masked(row, col, width, score_ptr, tiles, slot_id, active, all_visible):
    result = tiles.result_group.next()
    if slot_id == 0:
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=4)
    else:
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=6)
    slot = tiles.shared.next()
    if active and all_visible:
        _score_halves(slot, tiles.wt, tiles.block_mask, result, pl.astype(col, pl.DT_UINT16), 0)
    elif active:
        _score_halves(slot, tiles.wt, tiles.block_mask, result, pl.astype(col, pl.DT_UINT16), 1)
    if slot_id == 0:
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=3)
    else:
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=5)
    if active:
        pl.store(pl.make_tensor(pl.addptr(score_ptr, row * width + col), [1, 256]), result, [0, 0])


def _compact_tile_count(count):
    tiles = 0
    if 0 <= count and count <= 2048:
        tiles = (count + 31) // 32
    return tiles


@pl.vector_function
def _clear_compact_tail(tile):
    pred = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    neg = vf.bit_cast(vf.full(65408, pred, dtype=pl.DT_UINT16), dtype=pl.DT_BF16)
    for j in pl.range(0, 2048, 128):
        vf.store_align(tile, neg, pred, [0, j])


@pl.vector_function(mode="simt", max_threads=32)
def _scale_weights(raw, weights, scale):
    lane = pl.simt.linear_thread_idx()
    weights[lane] = pl.simt.cast(raw[lane] * scale, pl.DT_BF16)


@pl.vector_function
def _clear_score_tile(acc):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    neg_inf = vf.bit_cast(vf.full(65408, p, dtype=pl.DT_UINT16), dtype=pl.DT_BF16)
    vf.store_align(acc, neg_inf, p, [0, 0])


U16 = pl.DT_UINT16
I32 = pl.DT_INT32
U32 = pl.DT_UINT32
BF = pl.DT_BF16


@pl.vector_function
def _keys_and_high_histogram(scores, keys, hist_high_tile, size):
    preg_b8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    preg_b16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    preg_b32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    sign = vf.full(128, preg_b8, dtype=pl.DT_UINT8)
    invert = vf.full(255, preg_b8, dtype=pl.DT_UINT8)
    zero = vf.full(0, preg_b8, dtype=pl.DT_UINT8)
    cout0 = vf.full(0, preg_b16, dtype=pl.DT_UINT16)
    cout1 = vf.full(0, preg_b16, dtype=pl.DT_UINT16)
    for c in pl.range(0, size, 256):
        low, high = vf.load_align(scores, c, dist=pl.LoadDist.DINTLV_B8, dtype=pl.DT_UINT8)
        negative = vf.ge(high, sign, preg_b8)
        low_key = vf.xor(low, vf.select(invert, zero, negative), preg_b8)
        high_key = vf.xor(high, vf.select(invert, sign, negative), preg_b8)
        vf.store_align(keys + c, low_key, high_key, preg_b8, dist=pl.StoreDist.INTLV_B8)
        cout0 = vf.histograms(high_key, preg_b8, bin_type=pl.BinType.BIN0, hist_type=pl.HistType.ACCUMULATE)
        cout1 = vf.histograms(high_key, preg_b8, bin_type=pl.BinType.BIN1, hist_type=pl.HistType.ACCUMULATE)
    c0_even = vf.astype(cout0, preg_b16, layout=pl.CastLayout.ZERO, dtype=pl.DT_UINT32)
    c0_odd = vf.astype(cout0, preg_b16, layout=pl.CastLayout.ONE, dtype=pl.DT_UINT32)
    c1_even = vf.astype(cout1, preg_b16, layout=pl.CastLayout.ZERO, dtype=pl.DT_UINT32)
    c1_odd = vf.astype(cout1, preg_b16, layout=pl.CastLayout.ONE, dtype=pl.DT_UINT32)
    vf.store_align(hist_high_tile, c0_even, c0_odd, preg_b32, dist=pl.StoreDist.INTLV_B32)
    vf.store_align(hist_high_tile + 128, c1_even, c1_odd, preg_b32, dist=pl.StoreDist.INTLV_B32)
    vf.mem_bar()


@pl.vector_function
def find_high_bin_and_histograms_low(
    hist_low_tile,
    idx_high_tile,
    hist_high_tile,
    score_u16_tile,
    sqz_idx_buf,
    nk_value_tile,
    bottom_k,
    hist_loop,
    base,
):
    p8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    target = vf.full(bottom_k, p32, dtype=U32)
    absent = vf.full(256, p32, dtype=U32)
    best = vf.full(256, p32, dtype=U32)
    for i in pl.range(4):
        idx = vf.arange(i * 64, dtype=U32)
        counts = vf.load_align(hist_high_tile, i * 64)
        match = vf.ge(counts, target, p32)
        chosen = vf.select(idx, absent, match)
        best = vf.min(best, chosen, p32)
    minimum = vf.reduce_min(best, p32)
    high = vf.full(minimum, p32)
    prev = vf.maxs(high, 1, p32)
    one = vf.full(1, p32, dtype=U32)
    prev = vf.sub(prev, one, p32)
    counts = vf.gather(hist_high_tile, prev, p32)
    zero = vf.full(0, p32, dtype=U32)
    has_prev = vf.gt(high, zero, p32)
    preceding = vf.select(counts, zero, has_prev)
    next_k = vf.sub(target, preceding, p32)
    repeated = vf.muls(high, 0x01010101, p32)
    vf.store_align(idx_high_tile, repeated, p32, 0)
    vf.store_align(nk_value_tile, next_k, p32, 0)
    high8 = vf.bit_cast(repeated, dtype=pl.DT_UINT8)
    count0 = vf.full(0, p16, dtype=U16)
    count1 = vf.full(0, p16, dtype=U16)
    pairs = hist_loop // 2 * 2
    for i in pl.range(0, pairs, 2):
        low0, hi0 = vf.load_align(score_u16_tile, base + i * 256, dist=pl.LoadDist.DINTLV_B8, dtype=pl.DT_UINT8)
        low1, hi1 = vf.load_align(score_u16_tile, base + (i + 1) * 256, dist=pl.LoadDist.DINTLV_B8, dtype=pl.DT_UINT8)
        match0 = vf.eq(hi0, high8, p8)
        match1 = vf.eq(hi1, high8, p8)
        count0 = vf.histograms(low0, match0, bin_type=pl.BinType.BIN0, hist_type=pl.HistType.ACCUMULATE)
        count0 = vf.histograms(low1, match1, bin_type=pl.BinType.BIN0, hist_type=pl.HistType.ACCUMULATE)
        count1 = vf.histograms(low0, match0, bin_type=pl.BinType.BIN1, hist_type=pl.HistType.ACCUMULATE)
        count1 = vf.histograms(low1, match1, bin_type=pl.BinType.BIN1, hist_type=pl.HistType.ACCUMULATE)
    if hist_loop % 2 == 1:
        low0, hi0 = vf.load_align(score_u16_tile, base + pairs * 256, dist=pl.LoadDist.DINTLV_B8, dtype=pl.DT_UINT8)
        match0 = vf.eq(hi0, high8, p8)
        count0 = vf.histograms(low0, match0, bin_type=pl.BinType.BIN0, hist_type=pl.HistType.ACCUMULATE)
        count1 = vf.histograms(low0, match0, bin_type=pl.BinType.BIN1, hist_type=pl.HistType.ACCUMULATE)
    e0 = vf.astype(count0, p16, layout=pl.CastLayout.ZERO, dtype=U32)
    o0 = vf.astype(count0, p16, layout=pl.CastLayout.ONE, dtype=U32)
    e1 = vf.astype(count1, p16, layout=pl.CastLayout.ZERO, dtype=U32)
    o1 = vf.astype(count1, p16, layout=pl.CastLayout.ONE, dtype=U32)
    vf.store_align(hist_low_tile, e0, o0, p32, dist=pl.StoreDist.INTLV_B32)
    vf.store_align(hist_low_tile + 128, e1, o1, p32, dist=pl.StoreDist.INTLV_B32)


@pl.vector_function
def _find_threshold(kth_value_tile, hist_low_tile, idx_high_tile, sqz_idx_buf, nk_value_tile, request: pl.DT_INT64):
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    target = vf.load_align(nk_value_tile, 0)
    absent = vf.full(256, p32, dtype=U32)
    best = vf.full(256, p32, dtype=U32)
    for i in pl.range(4):
        idx = vf.arange(i * 64, dtype=U32)
        counts = vf.load_align(hist_low_tile, i * 64)
        match = vf.ge(counts, target, p32)
        chosen = vf.select(idx, absent, match)
        best = vf.min(best, chosen, p32)
    minimum = vf.reduce_min(best, p32)
    low = vf.full(minimum, p32)
    # The cumulative count at the selected bin includes its equal keys.
    # Subtracting the within-bin target gives the zero-based tie rank.
    cumulative = vf.gather(hist_low_tile, low, p32)
    tie_rank = vf.sub(cumulative, target, p32)
    vf.store_align(nk_value_tile, tie_rank, p32, 0)
    high = vf.load_align(idx_high_tile, 0)
    mask = vf.full(255, p32, dtype=U32)
    high = vf.and_(high, mask, p32)
    high = vf.shift_left(high, 8, p32)
    key = vf.or_(high, low, p32)
    upper = vf.shift_left(key, 16, p32)
    both = vf.or_(key, upper, p32)
    key16 = vf.bit_cast(both, dtype=U16)
    vf.store_align(kth_value_tile, key16, p16, 0)
    if request != 0:
        prev = vf.sub(vf.maxs(low, 1, p32), vf.full(1, p32, dtype=U32), p32)
        zeros = vf.full(0, p32, dtype=U32)
        before = vf.select(vf.gather(hist_low_tile, prev, p32), zeros, vf.gt(low, zeros, p32))
        keep_count = vf.adds(vf.sub(target, before, p32), 511, p32)
        vf.store_align(idx_high_tile, keep_count, p32, 0)
        vf.mem_bar()


@pl.vector_function
def _filter_request_keys(keys, threshold, tagged):
    # Bits 0..13 hold the original position. Bit 14 marks equal keys.
    # Invalid keys use 65535, above every feasible tie cutoff.
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    kth = vf.load_align(threshold, 0, dist=pl.LoadDist.BRC_B16, dtype=U16)
    tag = vf.full(16384, p, dtype=U16)
    floor = vf.full(127, p, dtype=U16)
    invalid = vf.full(65535, p, dtype=U16)
    vf.clear_spr()
    align = vf.unalign_reg_for_store()
    for col in pl.range(0, 16384, 128):
        key = vf.load_align(keys, col)
        pos = vf.arange(col, dtype=U16)
        tie = vf.or_(pos, tag, p)
        val = vf.select(tie, pos, vf.eq(key, kth, p))
        val = vf.select(val, invalid, vf.gt(key, floor, p))
        sq = vf.squeeze(val, vf.ge(key, kth, p), gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(tagged, sq, align)
    vf.squeeze_store_unalign_post(tagged, align)
    vf.mem_bar()


@pl.vector_function
def _request_ties(tagged, ties):
    # With G strictly greater keys, the first 512 entries must already
    # include at least 512 - G ties. Only that prefix is needed for rank.
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    tag = vf.full(16384, p, dtype=U16)
    vf.clear_spr()
    align = vf.unalign_reg_for_store()
    for col in pl.range(0, 512, 128):
        val = vf.load_align(tagged, col)
        sq = vf.squeeze(val, vf.ge(val, tag, p), gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(ties, sq, align)
    vf.squeeze_store_unalign_post(ties, align)
    vf.mem_bar()


@pl.vector_function
def _request_sorted_indices(tagged, out, cutoff, n):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    upper = vf.full(cutoff, p, dtype=U16)
    mask = vf.full(16383, p, dtype=U16)
    empty = vf.full(65535, p, dtype=U16)
    for col in pl.range(0, 512, 128):
        vf.store_align(out, empty, p, col)
    vf.mem_bar()
    vf.clear_spr()
    align = vf.unalign_reg_for_store()
    for col in pl.range(0, n, 128):
        take = vf.update_mask(n - col, dtype=U16)
        val = vf.load_align(tagged, col)
        idx = vf.and_(val, mask, p)
        sq = vf.squeeze(idx, vf.le(val, upper, take), gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(out, sq, align)
    vf.squeeze_store_unalign_post(out, align)
    vf.mem_bar()


@pl.vector_function
def collect_equal_indices_vf(
    output_idx_tile,
    score_u16_tile,
    kth_value_tile,
    begin_idx: pl.DT_INT64,
    vf_loop: pl.DT_INT64,
    base,
):
    """Collect kth-key indices in increasing index order."""
    preg_b16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)

    vf.clear_spr()
    align_idx = vf.unalign_reg_for_store()

    kth_value = vf.load_align(kth_value_tile, 0, dist=pl.LoadDist.BRC_B16, dtype=pl.DT_UINT16)

    pairs = vf_loop // 2 * 2
    for i in pl.range(0, pairs, 2):
        idx0 = vf.arange(begin_idx + i * 128, dtype=pl.DT_UINT16)
        idx1 = vf.arange(begin_idx + (i + 1) * 128, dtype=pl.DT_UINT16)
        in0 = vf.load_align(score_u16_tile, base + i * 128)
        in1 = vf.load_align(score_u16_tile, base + (i + 1) * 128)
        p0 = vf.eq(in0, kth_value, preg_b16)
        p1 = vf.eq(in1, kth_value, preg_b16)
        eq0 = vf.squeeze(idx0, p0, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(output_idx_tile, eq0, align_idx)
        eq1 = vf.squeeze(idx1, p1, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(output_idx_tile, eq1, align_idx)
    for i in pl.range(pairs, vf_loop):
        idx_c = vf.arange(begin_idx + i * 128, dtype=pl.DT_UINT16)
        vreg_input = vf.load_align(score_u16_tile, base + i * 128)
        pout_eq = vf.eq(vreg_input, kth_value, preg_b16)
        sqz_idx_out = vf.squeeze(idx_c, pout_eq, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(output_idx_tile, sqz_idx_out, align_idx)

    vf.squeeze_store_unalign_post(output_idx_tile, align_idx)


@pl.vector_function
def _stable_select(keys, threshold, out, cutoff, n, k):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    kth = vf.load_align(threshold, 0, dist=pl.LoadDist.BRC_B16, dtype=pl.DT_UINT16)
    empty = vf.full(65535, p, dtype=pl.DT_UINT16)
    upper = vf.full(cutoff, p, dtype=pl.DT_UINT16)
    floor = vf.full(127, p, dtype=pl.DT_UINT16)
    for c in pl.range(0, k, 128):
        vf.store_align(out, empty, p, c)
    vf.mem_bar()
    vf.clear_spr()
    align = vf.unalign_reg_for_store()
    for c in pl.range(0, n, 128):
        key = vf.load_align(keys, c)
        pos = vf.arange(c, dtype=pl.DT_UINT16)
        # For ties, discard positions following the final selected tie.
        equal = vf.eq(key, kth, p)
        early = vf.le(pos, upper, p)
        ones = vf.full(1, p, dtype=pl.DT_UINT16)
        zero = vf.full(0, p, dtype=pl.DT_UINT16)
        tie = vf.select(ones, zero, early)
        tie = vf.select(tie, zero, equal)
        take = vf.select(ones, tie, vf.gt(key, kth, p))
        live = vf.gt(key, floor, p)
        valid = vf.gt(take, zero, live)
        squeezed = vf.squeeze(pos, valid, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(out, squeezed, align)
    vf.squeeze_store_unalign_post(out, align)


@pl.vector_function
def _write_union_selection(positions, logical, result):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    bottom = vf.full(7, p, dtype=pl.DT_UINT32)
    mask = vf.full(16383, p, dtype=pl.DT_UINT32)
    invalid = vf.full(4294967295, p, dtype=pl.DT_UINT32)
    for col in pl.range(0, 512, 128):
        packed = vf.load_align(positions, col)
        pos = vf.unpack(packed, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32)
        idx = vf.shift_right(vf.and_(pos, mask, p), 3, p)
        base = vf.gather(logical, idx, p)
        out = vf.or_(vf.shift_left(base, 3, p), vf.and_(pos, bottom, p), p)
        vf.store_align(result, vf.select(out, invalid, vf.le(pos, mask, p)), p, col + 0)
        pos = vf.unpack(packed, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32)
        idx = vf.shift_right(vf.and_(pos, mask, p), 3, p)
        base = vf.gather(logical, idx, p)
        out = vf.or_(vf.shift_left(base, 3, p), vf.and_(pos, bottom, p), p)
        vf.store_align(result, vf.select(out, invalid, vf.le(pos, mask, p)), p, col + 64)
    vf.mem_bar()


@pl.vector_function(mode="simt", max_threads=256)
def _store_selection(result, output, mapping, topk, compact):
    tid = pl.simt.linear_thread_idx()
    for i in pl.range(tid, topk, 256):
        idx = pl.simt.cast(result[0, i], pl.DT_INT32)
        output_idx = pl.simt.cast(-1, pl.DT_INT32)
        if idx != 65535:
            output_idx = idx
            if compact != 0:
                output_idx = mapping[idx // 8] * 8 + idx % 8
        output[i] = output_idx
