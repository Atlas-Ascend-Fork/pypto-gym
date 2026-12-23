# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Vector primitives for score ordering and candidate reduction."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

try:
    from . import mega_qli_config as qli_config_ops
except ImportError:
    import mega_qli_config as qli_config_ops
BF = qli_config_ops.BF
CANDIDATES_NEG_INF = qli_config_ops.CANDIDATES_NEG_INF
CANDIDATES_POS_INF = qli_config_ops.CANDIDATES_POS_INF
F32 = qli_config_ops.F32
I32 = qli_config_ops.I32
U16 = qli_config_ops.U16
U32 = qli_config_ops.U32
if TYPE_CHECKING:
    SELECT_WIDTH = 0


def vector_row_bounds(plan, rows):
    """Read this AIV's postprocessing row range from the device task plan."""
    record = 1 + 3 * rows + 2 * pl.get_block_idx()
    return pl.make_tuple(
        value_0=pl.getval(plan, record), value_1=pl.getval(plan, record + 1)
    )


@pl.vector_function
def selection_keys_from_scores(scores, keys, size, valid_size):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    sign = vf.full(32768, p, dtype=U16)
    allbits = vf.full(65535, p, dtype=U16)
    zero = vf.full(0, p, dtype=U16)
    for c in pl.range(0, size, 128):
        value = vf.load_align(scores, [0, c])
        bits = vf.bit_cast(value, dtype=U16)
        negative = vf.ge(bits, sign, p)
        flip = vf.select(allbits, sign, negative)
        key = vf.xor(bits, flip, p)
        active = vf.update_mask(pl.max(0, pl.min(128, valid_size - c)), dtype=U16)
        safe_key = vf.select(key, zero, active)
        vf.store_align(keys, safe_key, p, [0, c])


@pl.vector_function
def selection_emit_ordered(scores, out_idx, out_val, topk, count, offset, write_values):
    """All keys fit: preserve logical order and pad without selection."""
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    inf_bits = vf.full(65408, p, dtype=U32)
    minus_one = vf.full(-1, p, dtype=I32)
    for c in pl.range(0, topk, 64):
        active = vf.update_mask(pl.min(64, topk - c), dtype=U32)
        present = vf.update_mask(pl.max(0, pl.min(64, count - c)), dtype=U32)
        raw = vf.load_align(
            scores,
            pl.min(c, (count - 1) // 64 * 64),
            dist=pl.LoadDist.UNPK_B16,
            dtype=U32,
        )
        valid = vf.ne(raw, inf_bits, present)
        index = vf.arange(offset + c, dtype=I32)
        oi = vf.select(index, minus_one, valid)
        ov = vf.select(raw, inf_bits, valid)
        vf.store_align(out_idx, oi, active, c)
        if write_values:
            vf.store_align(out_val, ov, active, c, dist=pl.StoreDist.PACK_B32)


@pl.vector_function
def _selection_emit_indices_only_vf(indices16, out_idx, topk, visible, offset):
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    for c in pl.range(0, topk, 64):
        active = vf.update_mask(pl.min(64, topk - c), dtype=U32)
        raw = vf.load_align(
            indices16,
            [0, pl.min(c, pl.max(0, topk - 1) // 64 * 64)],
            dist=pl.LoadDist.UNPK_B16,
            dtype=U32,
        )
        _zero = vf.full(0, p32, dtype=U32)
        idx = vf.bit_cast(raw, dtype=U32)
        index = vf.adds(idx, offset, active)
        valid = vf.lt(idx, visible, active)
        negone = vf.full(-1, p32, dtype=I32)
        oi = vf.select(vf.bit_cast(index, dtype=I32), negone, valid)
        vf.store_align(out_idx, oi, active, [0, c])


@pl.vector_function
def selection_sorted_emit_vf(
    selected,
    scores,
    flags,
    out_idx,
    out_val,
    topk,
    count,
    offset,
    write_values,
    visible,
):
    """Sort the selected positions ascending (bitmap scan) and emit TopK."""
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    zero = vf.full(0, p16, dtype=U16)
    one = vf.full(1, p16, dtype=U16)
    for c in pl.range(0, SELECT_WIDTH, 128):
        vf.store_align(flags, zero, p16, [0, c])
    vf.mem_bar()
    for c in pl.range(0, count, 128):
        active = vf.update_mask(pl.min(128, count - c), dtype=U16)
        idx = vf.load_align(selected, [0, c])
        vf.scatter(flags, one, idx, active)
    vf.mem_bar()
    vf.clear_spr()
    align_idx = vf.unalign_reg_for_store()
    for c in pl.range(0, SELECT_WIDTH, 128):
        flags_reg = vf.load_align(flags, [0, c])
        present = vf.ne(flags_reg, zero, p16)
        pos = vf.arange(c, dtype=pl.DT_INT16)
        sqz = vf.squeeze(pos, present, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(selected, sqz, align_idx)
    vf.squeeze_store_unalign_post(selected, align_idx)
    vf.mem_bar()
    if write_values:
        selection_emit_selection(
            selected, scores, out_idx, out_val, topk, count, 0, offset, write_values
        )
    else:
        _selection_emit_indices_only_vf(selected, out_idx, topk, visible, offset)


@pl.vector_function
def selection_emit_selection(
    indices16, scores, out_idx, out_val, topk, count, begin, offset, write_values
):
    _p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    for c in pl.range(0, topk, 64):
        active = vf.update_mask(pl.min(64, topk - c), dtype=U32)
        valid = vf.update_mask(pl.max(0, pl.min(64, count - c)), dtype=U32)
        raw = vf.load_align(
            indices16,
            [0, pl.min(c, pl.max(0, count - 1) // 64 * 64)],
            dist=pl.LoadDist.UNPK_B16,
            dtype=U32,
        )
        zero = vf.full(0, p32, dtype=U32)
        idx = vf.select(raw, zero, valid)
        value = vf.gather(scores, idx, active)
        index = vf.adds(idx, begin, active)
        negone = vf.full(-1, p32, dtype=I32)
        si = vf.bit_cast(index, dtype=I32)
        shifted = vf.adds(si, offset, active)
        bits = vf.bit_cast(value, dtype=U32)
        invalid_bits = vf.full(65408, p32, dtype=U32)
        finite = vf.ne(bits, invalid_bits, valid)
        oi = vf.select(shifted, negone, finite)
        vf.store_align(out_idx, oi, active, [0, c])
        ov = vf.select(bits, invalid_bits, finite)
        if write_values:
            vf.store_align(out_val, ov, active, [0, c], dist=pl.StoreDist.PACK_B32)


@pl.vector_function
def selection_histograms_high_vf(
    hist_high_tile, score_u16_tile, hist_loop: pl.DT_INT64, base
):
    """Histogram high byte (BYTE_1, MSB); chistv2 accumulates into dst reg."""
    preg_b8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    preg_b16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    preg_b32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    cout0 = vf.full(0, preg_b16, dtype=pl.DT_UINT16)
    cout1 = vf.full(0, preg_b16, dtype=pl.DT_UINT16)
    for i in pl.range(0, hist_loop):
        vreg_low, vreg_high = vf.load_align(
            score_u16_tile,
            base + i * 256,
            dist=pl.LoadDist.DINTLV_B8,
            dtype=pl.DT_UINT8,
        )
        cout0 = vf.histograms(
            vreg_high,
            preg_b8,
            bin_type=pl.BinType.BIN0,
            hist_type=pl.HistType.ACCUMULATE,
        )
        cout1 = vf.histograms(
            vreg_high,
            preg_b8,
            bin_type=pl.BinType.BIN1,
            hist_type=pl.HistType.ACCUMULATE,
        )
    c0_even = vf.astype(cout0, preg_b16, layout=pl.CastLayout.ZERO, dtype=pl.DT_UINT32)
    c0_odd = vf.astype(cout0, preg_b16, layout=pl.CastLayout.ONE, dtype=pl.DT_UINT32)
    c1_even = vf.astype(cout1, preg_b16, layout=pl.CastLayout.ZERO, dtype=pl.DT_UINT32)
    c1_odd = vf.astype(cout1, preg_b16, layout=pl.CastLayout.ONE, dtype=pl.DT_UINT32)
    vf.store_align(
        hist_high_tile, c0_even, c0_odd, preg_b32, dist=pl.StoreDist.INTLV_B32
    )
    vf.store_align(
        hist_high_tile + 128, c1_even, c1_odd, preg_b32, dist=pl.StoreDist.INTLV_B32
    )
    vf.mem_bar()


@pl.vector_function
def selection_find_kth_vf(kth_value_tile, hist_low_tile, idx_high_tile, nk_value_tile):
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
    high = vf.load_align(idx_high_tile, 0)
    mask = vf.full(255, p32, dtype=U32)
    high = vf.and_(high, mask, p32)
    high = vf.shift_left(high, 8, p32)
    key = vf.or_(high, low, p32)
    upper = vf.shift_left(key, 16, p32)
    both = vf.or_(key, upper, p32)
    key16 = vf.bit_cast(both, dtype=U16)
    vf.store_align(kth_value_tile, key16, p16, 0)


@pl.vector_function
def selection_collect_indices_gt_eq_vf(
    output_idx_tile, score_u16_tile, kth_value_tile, vf_loop: pl.DT_INT64, base
):
    """Collect indices where value > kth (GT), then value == kth (EQ).

    GT indices come first, EQ indices follow. The downstream pl.store
    with set_validshape(topk) truncates to exactly topk entries.
    Output indices are DT_INT32 (matching reference implementation).
    """
    preg_b16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    vf.clear_spr()
    align_idx = vf.unalign_reg_for_store()
    kth_value = vf.load_align(
        kth_value_tile, 0, dist=pl.LoadDist.BRC_B16, dtype=pl.DT_UINT16
    )
    for i in pl.range(0, vf_loop):
        idx_c = vf.arange(i * 128, dtype=pl.DT_INT16)
        vreg_input = vf.load_align(score_u16_tile, base + i * 128)
        pout_gt = vf.gt(vreg_input, kth_value, preg_b16)
        sqz_idx_out = vf.squeeze(idx_c, pout_gt, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(output_idx_tile, sqz_idx_out, align_idx)
    for i in pl.range(0, vf_loop):
        idx_c = vf.arange(i * 128, dtype=pl.DT_INT16)
        vreg_input = vf.load_align(score_u16_tile, base + i * 128)
        pout_eq = vf.eq(vreg_input, kth_value, preg_b16)
        sqz_idx_out = vf.squeeze(idx_c, pout_eq, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(output_idx_tile, sqz_idx_out, align_idx)
    vf.squeeze_store_unalign_post(output_idx_tile, align_idx)


@pl.vector_function
def _selection_low_histograms(
    hist_low_tile, idx_high_tile, score_u16_tile, hist_loop, base
):
    p8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    repeated = vf.load_align(idx_high_tile, 0)
    high8 = vf.bit_cast(repeated, dtype=pl.DT_UINT8)
    count0 = vf.full(0, p16, dtype=U16)
    count1 = vf.full(0, p16, dtype=U16)
    for i in pl.range(hist_loop):
        low, hi = vf.load_align(
            score_u16_tile,
            base + i * 256,
            dist=pl.LoadDist.DINTLV_B8,
            dtype=pl.DT_UINT8,
        )
        match = vf.eq(hi, high8, p8)
        count0 = vf.histograms(
            low, match, bin_type=pl.BinType.BIN0, hist_type=pl.HistType.ACCUMULATE
        )
        count1 = vf.histograms(
            low, match, bin_type=pl.BinType.BIN1, hist_type=pl.HistType.ACCUMULATE
        )
    e0 = vf.astype(count0, p16, layout=pl.CastLayout.ZERO, dtype=U32)
    o0 = vf.astype(count0, p16, layout=pl.CastLayout.ONE, dtype=U32)
    e1 = vf.astype(count1, p16, layout=pl.CastLayout.ZERO, dtype=U32)
    o1 = vf.astype(count1, p16, layout=pl.CastLayout.ONE, dtype=U32)
    vf.store_align(hist_low_tile, e0, o0, p32, dist=pl.StoreDist.INTLV_B32)
    vf.store_align(hist_low_tile + 128, e1, o1, p32, dist=pl.StoreDist.INTLV_B32)
    vf.mem_bar()


def selection_find_high_bin_and_histograms_low(
    hist_low_tile,
    idx_high_tile,
    hist_high_tile,
    score_u16_tile,
    nk_value_tile,
    bottom_k,
    hist_loop,
    base,
):
    streaming_pick_high_vf(hist_high_tile, idx_high_tile, nk_value_tile, bottom_k)
    _selection_low_histograms(
        hist_low_tile, idx_high_tile, score_u16_tile, hist_loop, base
    )


@pl.vector_function
def candidates_block_max(src, dst, active, start, partial):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ninf = vf.full(CANDIDATES_NEG_INF, p, dtype=F32)
    pinf = vf.full(CANDIDATES_POS_INF, p, dtype=F32)
    idx = vf.arange(0, dtype=U32)
    eight = vf.full(8, p, dtype=U32)
    shifted = vf.sub(idx, eight, p)
    first = vf.lt(idx, eight, p)
    out_mask = vf.update_mask(16, dtype=F32)
    for c in pl.range(0, active, 128):
        x0 = vf.load_align(src, c, dist=pl.LoadDist.UNPK_B16)
        x1 = vf.load_align(src, c + 64, dist=pl.LoadDist.UNPK_B16)
        f0 = vf.astype(x0, p, dtype=F32, layout=pl.CastLayout.ZERO)
        f1 = vf.astype(x1, p, dtype=F32, layout=pl.CastLayout.ZERO)
        p0 = vf.update_mask(pl.min(64, active - c), dtype=F32)
        p1 = vf.update_mask(pl.max(0, pl.min(64, active - c - 64)), dtype=F32)
        a0 = vf.select(f0, ninf, p0)
        a1 = vf.select(f1, ninf, p1)
        m0 = vf.reduce_max(a0, p, datablock=True)
        m1 = vf.reduce_max(a1, p, datablock=True)
        hi = vf.gather(m1, shifted)
        joined = vf.select(m0, hi, first)
        indices = vf.adds(idx, (start + c) // 8, p)
        si = vf.bit_cast(indices, dtype=I32)
        tail = vf.eq(si, partial, p)
        value = vf.select(pinf, joined, tail)
        bf = vf.astype(value, out_mask, dtype=BF, layout=pl.CastLayout.ZERO)
        bits = vf.bit_cast(bf, dtype=U32)
        vf.store_align(dst, bits, out_mask, c // 8, dist=pl.StoreDist.PACK_B32)


@pl.vector_function
def candidates_write_count(dst, count):
    p = vf.update_mask(8, dtype=I32)
    value = vf.full(count, p, dtype=I32)
    vf.store_align(dst, value, p, 0)


@pl.vector_function
def streaming_selection_collect_keys(
    src, index_tile, count_tile, active, threshold, equal
):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    zero = vf.full(0, p, dtype=U16)
    one = vf.full(1, p, dtype=U16)
    sign = vf.full(32768, p, dtype=U16)
    neg = vf.full(65535, p, dtype=U16)
    target = vf.full(threshold, p, dtype=U16)
    counts = vf.full(0, p, dtype=U16)
    vf.clear_spr()
    ar = vf.unalign_reg_for_store()
    for c in pl.range(0, active, 128):
        valid = vf.update_mask(pl.min(128, active - c), dtype=U16)
        raw = vf.load_align(src, c)
        bits = vf.bit_cast(raw, dtype=U16)
        negative = vf.ge(bits, sign, p)
        flip = vf.select(neg, sign, negative)
        key = vf.xor(bits, flip, p)
        if equal:
            selected = vf.eq(key, target, valid)
        else:
            selected = vf.gt(key, target, valid)
        increment = vf.select(one, zero, selected)
        counts = vf.add(counts, increment, p)
        index = vf.arange(c, dtype=U16)
        compact = vf.squeeze(index, selected, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(index_tile, compact, ar)
    vf.squeeze_store_unalign_post(index_tile, ar)
    total = vf.reduce_sum(counts, p)
    vf.store_align(count_tile, total, p, 0)


@pl.vector_function
def streaming_selection_fill_padding(indices, values, size):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=I32)
    minus_one = vf.full(-1, p, dtype=I32)
    inf_bits = vf.full(65408, p, dtype=pl.DT_UINT32)
    for c in pl.range(0, size, 64):
        active = vf.update_mask(pl.min(64, size - c), dtype=I32)
        vf.store_align(indices, minus_one, active, c)
        vf.store_align(values, inf_bits, active, c, dist=pl.StoreDist.PACK_B32)


@pl.vector_function
def hist_clear_vf(tile):
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    zero = vf.full(0, p32, dtype=U32)
    for i in pl.range(4):
        vf.store_align(tile, zero, p32, i * 64)
    vf.mem_bar()


@pl.vector_function
def streaming_hist_high_acc_vf(hist_acc, temp_hist, keys_tile, hist_loop: pl.DT_INT64):
    p8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    cout0 = vf.full(0, p16, dtype=pl.DT_UINT16)
    cout1 = vf.full(0, p16, dtype=pl.DT_UINT16)
    for i in pl.range(hist_loop):
        _, vreg_high = vf.load_align(
            keys_tile, i * 256, dist=pl.LoadDist.DINTLV_B8, dtype=pl.DT_UINT8
        )
        cout0 = vf.histograms(
            vreg_high, p8, bin_type=pl.BinType.BIN0, hist_type=pl.HistType.ACCUMULATE
        )
        cout1 = vf.histograms(
            vreg_high, p8, bin_type=pl.BinType.BIN1, hist_type=pl.HistType.ACCUMULATE
        )
    c0_even = vf.astype(cout0, p16, layout=pl.CastLayout.ZERO, dtype=U32)
    c0_odd = vf.astype(cout0, p16, layout=pl.CastLayout.ONE, dtype=U32)
    c1_even = vf.astype(cout1, p16, layout=pl.CastLayout.ZERO, dtype=U32)
    c1_odd = vf.astype(cout1, p16, layout=pl.CastLayout.ONE, dtype=U32)
    vf.store_align(temp_hist, c0_even, c0_odd, p32, dist=pl.StoreDist.INTLV_B32)
    vf.store_align(temp_hist + 128, c1_even, c1_odd, p32, dist=pl.StoreDist.INTLV_B32)
    vf.mem_bar()
    for i in pl.range(4):
        old = vf.load_align(hist_acc, i * 64)
        add = vf.load_align(temp_hist, i * 64)
        vf.store_align(hist_acc, vf.add(old, add, p32), p32, i * 64)
    vf.mem_bar()


@pl.vector_function
def streaming_pick_high_vf(hist_high_tile, idx_high_tile, nk_value_tile, bottom_k):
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
    repeated = vf.muls(high, 16843009, p32)
    vf.store_align(idx_high_tile, repeated, p32, 0)
    vf.store_align(nk_value_tile, next_k, p32, 0)
    vf.mem_bar()


@pl.vector_function
def streaming_hist_low_acc_vf(
    hist_acc, temp_hist, idx_high_tile, keys_tile, hist_loop: pl.DT_INT64
):
    _selection_low_histograms(temp_hist, idx_high_tile, keys_tile, hist_loop, 0)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    for i in pl.range(4):
        old = vf.load_align(hist_acc, i * 64)
        add = vf.load_align(temp_hist, i * 64)
        vf.store_align(hist_acc, vf.add(old, add, p32), p32, i * 64)
    vf.mem_bar()
