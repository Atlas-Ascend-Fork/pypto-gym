# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""RoPE, MXFP4 quantization and partial weight reduction vector functions."""

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

try:
    from . import mega_qw_config as qw_config_ops
except ImportError:
    import mega_qw_config as qw_config_ops
D = qw_config_ops.D
DR = qw_config_ops.DR
E2M1_MIDPOINTS = qw_config_ops.E2M1_MIDPOINTS
LUT_REGS = qw_config_ops.LUT_REGS
LUT_SHIFT = qw_config_ops.LUT_SHIFT
ROWS_VEC = qw_config_ops.ROWS_VEC
VL = qw_config_ops.VL


@pl.vector_function
def ipqw_build_lut_vf(lut_tile):
    """片上生成 E2M1 幅值查找表。

    职责：为 MXFP4 量化准备一张 E2M1 幅值桶表，使 host 侧无需传入任何私有
    输入。``lut_tile[k]`` 等于“不超过桶值 ``2^(k//8 - 127) * (1 + (k%8)/8)``
    的 E2M1 中点个数”；每个 E2M1 中点都恰好落在某个桶的下界上，因此收尾阶段
    用截断索引即可得到精确的最近邻（含 .5 处远离零取整）。

    参数：
        lut_tile (pl.TileType[1, LUT_LEN] INT32)：输出表，长度
            ``LUT_LEN=1088``，按 ``VL=64`` 个 lane 分 ``LUT_REGS=17`` 个寄存器
            块写入。

    数据流：没有外部输入；结果写入底层 UB（``lut_ub``），供
        ``ipqw_epilogue_vf`` 通过 ``vf.gather`` 查询。

    前置条件：调用前需 ``set_validshape(lut_ub, [1, LUT_LEN])`` 并分配好
        ``lut_tile``；每个核调用一次即可。
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    seven_i = vf.full(7, preg, dtype=pl.DT_INT32)
    zero_i = vf.full(0, preg, dtype=pl.DT_INT32)
    one_i = vf.full(1, preg, dtype=pl.DT_INT32)
    mid0 = vf.full(E2M1_MIDPOINTS[0], preg, dtype=pl.DT_FP32)
    mid1 = vf.full(E2M1_MIDPOINTS[1], preg, dtype=pl.DT_FP32)
    mid2 = vf.full(E2M1_MIDPOINTS[2], preg, dtype=pl.DT_FP32)
    mid3 = vf.full(E2M1_MIDPOINTS[3], preg, dtype=pl.DT_FP32)
    mid4 = vf.full(E2M1_MIDPOINTS[4], preg, dtype=pl.DT_FP32)
    mid5 = vf.full(E2M1_MIDPOINTS[5], preg, dtype=pl.DT_FP32)
    mid6 = vf.full(E2M1_MIDPOINTS[6], preg, dtype=pl.DT_FP32)
    for b in pl.range(LUT_REGS):
        idx = vf.adds(lane, b * VL, preg)
        exp_field = vf.shift_right(idx, 3, preg)
        mant3 = vf.and_(idx, seven_i, preg)
        eb = vf.shift_left(exp_field, 23, preg)
        mb = vf.shift_left(mant3, 20, preg)
        bits = vf.or_(eb, mb, preg)
        value = vf.bit_cast(bits, dtype=pl.DT_FP32)
        g0 = vf.ge(value, mid0, preg)
        g1 = vf.ge(value, mid1, preg)
        g2 = vf.ge(value, mid2, preg)
        g3 = vf.ge(value, mid3, preg)
        g4 = vf.ge(value, mid4, preg)
        g5 = vf.ge(value, mid5, preg)
        g6 = vf.ge(value, mid6, preg)
        s0 = vf.select(one_i, zero_i, g0)
        s1 = vf.select(one_i, zero_i, g1)
        s2 = vf.select(one_i, zero_i, g2)
        s3 = vf.select(one_i, zero_i, g3)
        s4 = vf.select(one_i, zero_i, g4)
        s5 = vf.select(one_i, zero_i, g5)
        s6 = vf.select(one_i, zero_i, g6)
        code = vf.add(s0, s1, preg)
        code = vf.add(code, s2, preg)
        code = vf.add(code, s3, preg)
        code = vf.add(code, s4, preg)
        code = vf.add(code, s5, preg)
        code = vf.add(code, s6, preg)
        vf.store_align(lut_tile, code, preg, b * VL)


@pl.vector_function
def _qw_rope_amax(cv_tile, amax_tile, cos_tile, sin_tile, rows):
    """Apply adjacent-pair RoPE and retain the original group maxima."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    m_lo = vf.create_mask(pattern=pl.MaskPattern.H, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    zero_i = vf.full(0, preg, dtype=pl.DT_INT32)
    one_i = vf.full(1, preg, dtype=pl.DT_INT32)
    lane_wrap = vf.full(VL - 1, preg, dtype=pl.DT_INT32)
    lane_shift = vf.adds(lane, VL // 2, preg)
    group_idx = vf.bit_cast(vf.and_(lane_shift, lane_wrap, preg), dtype=pl.DT_UINT32)
    pair_idx = vf.bit_cast(vf.xor(lane, one_i, preg), dtype=pl.DT_UINT32)
    one_f = vf.full(1.0, preg, dtype=pl.DT_FP32)
    neg_one_f = vf.full(-1.0, preg, dtype=pl.DT_FP32)
    odd_lane = vf.ne(vf.and_(lane, one_i, preg), zero_i, preg)
    rope_sgn = vf.select(one_f, neg_one_f, odd_lane)
    for r in pl.range(rows):
        base = r * D
        x0 = vf.load_align(cv_tile, base)
        x1 = vf.load_align(cv_tile, base + (D - DR))
        cosv = vf.load_align(cos_tile, r * DR)
        sinv = vf.load_align(sin_tile, r * DR)
        rot_raw = vf.gather(x1, pair_idx)
        rot = vf.mul(rot_raw, rope_sgn, preg)
        rot_sin = vf.mul(rot, sinv, preg)
        x1_cos = vf.mul(x1, cosv, preg)
        x1 = vf.add(rot_sin, x1_cos, preg)
        vf.store_align(cv_tile, x1, preg, base + (D - DR))
        a0 = vf.abs(x0, preg)
        a1 = vf.abs(x1, preg)
        a0h = vf.gather(a0, group_idx)
        a1h = vf.gather(a1, group_idx)
        m0 = vf.reduce_max(a0, m_lo)
        m1 = vf.reduce_max(a0h, m_lo)
        m2 = vf.reduce_max(a1, m_lo)
        m3 = vf.reduce_max(a1h, m_lo)
        vf.store_align(
            amax_tile, m0, preg, r + 0 * ROWS_VEC, dist=pl.StoreDist.FIRST_ELEMENT
        )
        vf.store_align(
            amax_tile, m1, preg, r + 1 * ROWS_VEC, dist=pl.StoreDist.FIRST_ELEMENT
        )
        vf.store_align(
            amax_tile, m2, preg, r + 2 * ROWS_VEC, dist=pl.StoreDist.FIRST_ELEMENT
        )
        vf.store_align(
            amax_tile, m3, preg, r + 3 * ROWS_VEC, dist=pl.StoreDist.FIRST_ELEMENT
        )
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _qw_scale_offsets(amax_tile, off_tile):
    """Encode four E8M0 scale slots with the original exponent rounding."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    zero_i = vf.full(0, preg, dtype=pl.DT_INT32)
    one_i = vf.full(1, preg, dtype=pl.DT_INT32)
    mant_mask = vf.full(8388607, preg, dtype=pl.DT_INT32)
    for slot in pl.range(4):
        ld_a = vf.load_align(amax_tile, slot * VL)
        ab = vf.bit_cast(ld_a, dtype=pl.DT_INT32)
        exp_bits = vf.shift_right(ab, 23, preg)
        mant = vf.and_(ab, mant_mask, preg)
        mant_hi = vf.gt(mant, 4194304, preg)
        bump = vf.select(one_i, zero_i, mant_hi)
        exp_m2 = vf.adds(exp_bits, -2, preg)
        exponent = vf.add(exp_m2, bump, preg)
        exponent = vf.maxs(exponent, 1, preg)
        offset = vf.shift_left(exponent, 3, preg)
        offset = vf.adds(offset, -1016, preg)
        vf.store_align(off_tile, offset, preg, slot * VL)


@pl.vector_function
def _qw_publish_descales(off_tile, dsc_all_tile, col):
    """Recover the exact E8M0 integers from their offsets and publish packed words."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    e8_0 = vf.shift_right(vf.adds(vf.load_align(off_tile, 0), 1016, preg), 3, preg)
    e8_1 = vf.shift_right(vf.adds(vf.load_align(off_tile, VL), 1016, preg), 3, preg)
    e8_2 = vf.shift_right(vf.adds(vf.load_align(off_tile, 2 * VL), 1016, preg), 3, preg)
    e8_3 = vf.shift_right(vf.adds(vf.load_align(off_tile, 3 * VL), 1016, preg), 3, preg)
    w1 = vf.shift_left(e8_1, 8, preg)
    w2 = vf.shift_left(e8_2, 16, preg)
    w3 = vf.shift_left(e8_3, 24, preg)
    or01 = vf.or_(e8_0, w1, preg)
    or23 = vf.or_(w2, w3, preg)
    word = vf.or_(or01, or23, preg)
    prow = vf.shift_left(lane, 3, preg)
    idx_i = vf.adds(prow, col, preg)
    idx_u = vf.bit_cast(idx_i, dtype=pl.DT_UINT32)
    vf.scatter(dsc_all_tile, word, idx_u, preg)


@pl.vector_function
def _qw_pack_values(cv_tile, q_tile, off_tile, lut_tile, rows):
    """Look up E2M1 codes and pack signed even/odd nibbles in the original order."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    m_lo = vf.create_mask(pattern=pl.MaskPattern.H, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    zero_i = vf.full(0, preg, dtype=pl.DT_INT32)
    one_i = vf.full(1, preg, dtype=pl.DT_INT32)
    one_f = vf.full(1.0, preg, dtype=pl.DT_FP32)
    sign8 = vf.full(8, preg, dtype=pl.DT_INT32)
    sixteen_f = vf.full(16.0, preg, dtype=pl.DT_FP32)
    lane1 = vf.and_(lane, one_i, preg)
    odd = vf.ne(lane1, zero_i, preg)
    pack_w = vf.select(sixteen_f, one_f, odd)
    gsel = vf.shift_right(lane, 5, preg)
    gsel64 = vf.shift_left(gsel, 6, preg)
    mag_mask = vf.full(2147483647, preg, dtype=pl.DT_INT32)
    for r in pl.range(rows):
        base = r * D
        for i in pl.range(2):
            idx_i = vf.adds(gsel64, r + 128 * i, preg)
            idx_u = vf.bit_cast(idx_i, dtype=pl.DT_UINT32)
            off = vf.gather(off_tile, idx_u, preg)
            xv = vf.load_align(cv_tile, base + i * VL)
            xv_i = vf.bit_cast(xv, dtype=pl.DT_INT32)
            mag = vf.and_(xv_i, mag_mask, preg)
            sh = vf.shift_right(mag, LUT_SHIFT, preg)
            li = vf.sub(sh, off, preg)
            li = vf.maxs(li, 0, preg)
            li_u = vf.bit_cast(li, dtype=pl.DT_UINT32)
            code = vf.gather(lut_tile, li_u, preg)
            nonzero_mag = vf.ne(mag, zero_i, preg)
            code = vf.select(code, zero_i, nonzero_mag)
            neg = vf.lt(xv_i, zero_i, preg)
            sign = vf.select(sign8, zero_i, neg)
            nib = vf.or_(code, sign, preg)
            nibf = vf.astype(nib, preg, dtype=pl.DT_FP32)
            nibw = vf.mul(nibf, pack_w, preg)
            pair = vf.pair_reduce_sum(nibw, preg)
            packed = vf.astype(pair, preg, dtype=pl.DT_INT32)
            vf.store_align(
                q_tile, packed, m_lo, base // 2 + i * (VL // 2), dist=pl.StoreDist.PACK4
            )


@pl.vector_function
def ipqw_epilogue_vf(
    cv_tile,
    q_tile,
    dsc_all_tile,
    off_tile,
    amax_tile,
    cos_tile,
    sin_tile,
    lut_tile,
    rows,
    col,
):
    """Complete the Q epilogue through explicit UB publication boundaries."""
    _qw_rope_amax(cv_tile, amax_tile, cos_tile, sin_tile, rows)
    _qw_scale_offsets(amax_tile, off_tile)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    _qw_publish_descales(off_tile, dsc_all_tile, col)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    _qw_pack_values(cv_tile, q_tile, off_tile, lut_tile, rows)


@pl.vector_function
def qw_reduce_first_half(b0, b1, b2, b3, b4, b5, b6, b7, out_tile):
    """Accumulate shards 0 through 7 in their original FP32 order."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    acc = vf.add(vf.load_align(b0, 0), vf.load_align(b1, 0), preg)
    acc = vf.add(acc, vf.load_align(b2, 0), preg)
    acc = vf.add(acc, vf.load_align(b3, 0), preg)
    acc = vf.add(acc, vf.load_align(b4, 0), preg)
    acc = vf.add(acc, vf.load_align(b5, 0), preg)
    acc = vf.add(acc, vf.load_align(b6, 0), preg)
    acc = vf.add(acc, vf.load_align(b7, 0), preg)
    vf.store_align(out_tile, acc, preg)


@pl.vector_function
def qw_reduce_second_half(b8, b9, b10, b11, b12, b13, b14, b15, out_tile):
    """Continue the same FP32 accumulator through shards 8 to 15."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    acc = vf.load_align(out_tile, 0)
    acc = vf.add(acc, vf.load_align(b8, 0), preg)
    acc = vf.add(acc, vf.load_align(b9, 0), preg)
    acc = vf.add(acc, vf.load_align(b10, 0), preg)
    acc = vf.add(acc, vf.load_align(b11, 0), preg)
    acc = vf.add(acc, vf.load_align(b12, 0), preg)
    acc = vf.add(acc, vf.load_align(b13, 0), preg)
    acc = vf.add(acc, vf.load_align(b14, 0), preg)
    acc = vf.add(acc, vf.load_align(b15, 0), preg)
    vf.store_align(out_tile, acc, preg)
