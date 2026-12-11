# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""MlaPrologV3 BF16 nonquantized, one mixed JIT launch.

Down projection -> CQ normalization -> query up projection / KV epilogue
in parallel -> UK projection / query RoPE in parallel. Global barriers
protect down-to-normalization, CQ-to-up and up-to-UK dependencies.
The two parallel branches write distinct outputs and share no writable tiles
across Cube/Vector memory spaces. MRows specializes to 16/32/64/128.
Weights are read directly as FRACTAL_NZ through the backend's NZ window loads.
Scratch is reused across token rounds after both engines retire the preceding
round. The query RoPE load gathers only its FP32 columns from the up projection.
CQ/KV normalized rows and 16-head query RoPE groups are packed before GM stores.
"""

from typing import Optional

import torch
import torch_npu  # noqa: F401

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.tilingkey import TilingKeyField

FP32 = pl.DT_FP32
BF16 = pl.DT_BF16
I64 = pl.DT_INT64
TORCH_BF16 = torch.bfloat16

HCQ = 1536
HCKV = 512
DR = 64
D = 128
NH = 128
NKR = HCKV + DR  # 576

DOWN_KSTEP = 128
DOWN_NB = 64

UP_KSTEP = 32
UP_NB = 512

ROUND_ROWS = 2560  # Aligned to each supported MRows.
LARGE_T_MIN = 1024
SMALL_T = 0
LARGE_T = 1
DOWN_REUSE_MIN_M_BLOCKS = 3
KV_DOWN_GROUP3_MIN_T = 8192
UK_M_GROUP = 4
HB = 16
UP_ROPE_HEAD_GROUP = 16  # A multiple of HB that divides NH.

# 混合 kernel 的启动块数按实际平台查询，不写死核数：Cube 每个 block 对应 2 个
# AIV 线程，所以可用块数受 min(cube_core_num, vector_core_num // 2) 约束。
# 查询失败或平台返回非法值时退回最小 A5 配置。
_DEFAULT_CUBE_CORES = 28
_DEFAULT_VECTOR_CORES = 56
_CUBE_WORKERS = None


def _cube_workers() -> int:
    """按当前平台返回混合 kernel 的 Cube block 数。"""
    global _CUBE_WORKERS
    if _CUBE_WORKERS is None:
        try:
            from pypto_pro.runtime.platform import get_platform_info

            info = get_platform_info()
            # get_platform_info() 已把 per-type 字段回退到 core_num，无需再兜底。
            cube = int(info.cube_core_num)
            vector = int(info.vector_core_num)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            cube, vector = 0, 0
        if cube <= 0 or vector <= 0:
            cube, vector = _DEFAULT_CUBE_CORES, _DEFAULT_VECTOR_CORES
        # 按实际 AIV 对数取上界，避免平台非严格 1:2 时超发 block。
        _CUBE_WORKERS = max(1, min(cube, vector // 2))
    return _CUBE_WORKERS


class MlaKey:
    Schedule = TilingKeyField(bits=1, values=[SMALL_T, LARGE_T])
    MRows = TilingKeyField(bits=2, values=[16, 32, 64, 128])
    UpMRows = TilingKeyField(bits=2, values=[0, 16, 32])
    UpNGroup = TilingKeyField(bits=2, values=[1, 2, 3])
    UpKStep = TilingKeyField(bits=1, values=[128, 64])
    CqDownNGroup = TilingKeyField(bits=2, values=[1, 2, 3])
    KvDownNGroup = TilingKeyField(bits=2, values=[1, 2, 3])
    DownShortTail = TilingKeyField(bits=2, values=[0, 1, 2, 3])
    FuseQr = TilingKeyField(bits=1, values=[0, 1])
    PagedCache = TilingKeyField(bits=1, values=[0, 1])


def _pick_m(tokens):
    if tokens <= 16:
        return 16
    if tokens <= 32:
        return 32
    if tokens <= 64:
        return 64
    return 128


def _up_k(m):
    return 1536 if m <= 32 else 256


def _up_step(m):
    return 128 if m == 128 else 64


def _up_width(m):
    return 256 if m <= 64 else 128


# --------------------------------------------------------------------- VF
@pl.vector_function
def _pack_chunk(src, dst):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    preg16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
    reg = vf.load_align(src, 0)
    c0 = vf.astype(reg, preg, dtype=BF16, layout=pl.CastLayout.ZERO)
    lo, hi = vf.de_interleave(c0, c0)
    vf.store_align(dst, lo, preg16, 0)


@pl.vector_function
def _rowsum_sq4_a(s0, part):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    total = vf.full(0.0, preg, dtype=FP32)
    for c in pl.range(12):
        a = vf.load_align(s0, c * 64)
        square = vf.mul(a, a, preg)
        part_r = vf.reduce_sum(square, preg)
        total = vf.add(total, part_r, preg)
    tb = vf.full(total, preg)
    vf.store_align(part, tb, preg, 0)


@pl.vector_function
def _rowsum_sq4_b(s0, part):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    total = vf.full(0.0, preg, dtype=FP32)
    for c in pl.range(12):
        a = vf.load_align(s0, (c + 12) * 64)
        square = vf.mul(a, a, preg)
        part_r = vf.reduce_sum(square, preg)
        total = vf.add(total, part_r, preg)
    tb = vf.full(total, preg)
    vf.store_align(part, tb, preg, 0)


@pl.vector_function
def _rowsum_sq4_kv(s0, part):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    total = vf.full(0.0, preg, dtype=FP32)
    for c in pl.range(8):
        a = vf.load_align(s0, c * 64)
        square = vf.mul(a, a, preg)
        part_r = vf.reduce_sum(square, preg)
        total = vf.add(total, part_r, preg)
    tb = vf.full(total, preg)
    vf.store_align(part, tb, preg, 0)


@pl.vector_function
def _rms_from_parts(p0, p1, acc, inv_w: pl.DT_FP32, eps: pl.DT_FP32):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    t0 = vf.load_align(p0, 0)
    t1 = vf.load_align(p1, 0)
    total = vf.add(t0, t1, preg)
    mean = vf.muls(total, inv_w, preg)
    mean = vf.adds(mean, eps, preg)
    rms = vf.sqrt(mean, preg)
    rms_b = vf.full(rms, preg)
    vf.store_align(acc, rms_b, preg, 0)


@pl.vector_function
def _rms_from_part(part, acc, inv_w: pl.DT_FP32, eps: pl.DT_FP32):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    total = vf.load_align(part, 0)
    mean = vf.muls(total, inv_w, preg)
    mean = vf.adds(mean, eps, preg)
    rms = vf.sqrt(mean, preg)
    rms_b = vf.full(rms, preg)
    vf.store_align(acc, rms_b, preg, 0)


@pl.vector_function
def _copy_kr_chunk(src, dst, off: pl.DT_INT64):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    a = vf.load_align(src, off)
    vf.store_align(dst, a, preg, 0)


@pl.vector_function
def _rope_row(src, sin_tile, cos_tile, dst, base: pl.DT_INT64):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    lanes = vf.arange(0, dtype=pl.DT_INT32)
    idxloc = vf.add(lanes, lanes, preg_i)
    c63 = vf.full(63, preg_i, dtype=pl.DT_INT32)
    idxloc = vf.and_(idxloc, c63, preg_i)
    base_r = vf.full(base, preg_i, dtype=pl.DT_INT32)
    idx_e = vf.add(base_r, idxloc, preg_i)
    idx_o = vf.adds(idx_e, 1, preg_i)
    half = vf.full(32, preg_i, dtype=pl.DT_INT32)
    high = vf.ge(lanes, half, preg_i)
    cos_bf = vf.load_align(cos_tile, 0, dist=pl.LoadDist.UNPK_B16)
    sin_bf = vf.load_align(sin_tile, 0, dist=pl.LoadDist.UNPK_B16)
    cos = vf.astype(cos_bf, preg, dtype=FP32)
    sin = vf.astype(sin_bf, preg, dtype=FP32)
    # FP32 gather takes unsigned 32-bit offsets. These offsets are nonnegative.
    idx_e_u32 = vf.bit_cast(idx_e, dtype=pl.DT_UINT32)
    idx_o_u32 = vf.bit_cast(idx_o, dtype=pl.DT_UINT32)
    xe = vf.gather(src, idx_e_u32, preg)
    xo = vf.gather(src, idx_o_u32, preg)
    sneg = vf.neg(sin, preg)
    s_signed = vf.select(sin, sneg, high)
    x_cos = vf.select(xo, xe, high)
    x_sin = vf.select(xe, xo, high)
    a = vf.mul(x_cos, cos, preg)
    b = vf.mul(x_sin, s_signed, preg)
    out = vf.add(a, b, preg)
    vf.store_align(dst, out, preg, 0)


@pl.vector_function
def _norm_pack_cq(src, gamma, rms_tile, dst, alpha: pl.DT_FP32, start: pl.DT_INT64):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    mask16 = vf.create_mask(pattern=pl.MaskPattern.VL64, dtype=BF16)
    rms = vf.load_align(rms_tile, 0)
    for c in pl.range(24):
        off = (start + c) * 64
        a = vf.load_align(src, off)
        g_bf = vf.load_align(gamma, off, dist=pl.LoadDist.UNPK_B16)
        g = vf.astype(g_bf, mask, dtype=FP32)
        normalized = vf.div(a, rms, mask)
        weighted = vf.mul(normalized, g, mask)
        scaled = vf.muls(weighted, alpha, mask)
        converted = vf.astype(scaled, mask, dtype=BF16, layout=pl.CastLayout.ZERO)
        lo, hi = vf.de_interleave(converted, converted)
        vf.store_align(dst, lo, mask16, 64, post_update=True)


@pl.vector_function
def _norm_pack_kv(src, gamma, rms_tile, dst, alpha: pl.DT_FP32, start: pl.DT_INT64):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    mask16 = vf.create_mask(pattern=pl.MaskPattern.VL64, dtype=BF16)
    rms = vf.load_align(rms_tile, 0)
    for c in pl.range(8):
        off = (start + c) * 64
        a = vf.load_align(src, off)
        g_bf = vf.load_align(gamma, off, dist=pl.LoadDist.UNPK_B16)
        g = vf.astype(g_bf, mask, dtype=FP32)
        normalized = vf.div(a, rms, mask)
        weighted = vf.mul(normalized, g, mask)
        scaled = vf.muls(weighted, alpha, mask)
        converted = vf.astype(scaled, mask, dtype=BF16, layout=pl.CastLayout.ZERO)
        lo, hi = vf.de_interleave(converted, converted)
        vf.store_align(dst, lo, mask16, 64, post_update=True)


@pl.vector_function
def _rope_pack_heads(src, sin_tile, cos_tile, dst):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    mask16 = vf.create_mask(pattern=pl.MaskPattern.VL64, dtype=BF16)
    lanes = vf.arange(0, dtype=pl.DT_INT32)
    idxloc = vf.add(lanes, lanes, preg_i)
    c63 = vf.full(63, preg_i, dtype=pl.DT_INT32)
    idxloc = vf.and_(idxloc, c63, preg_i)
    half = vf.full(32, preg_i, dtype=pl.DT_INT32)
    high = vf.ge(lanes, half, preg_i)
    cos_bf = vf.load_align(cos_tile, 0, dist=pl.LoadDist.UNPK_B16)
    sin_bf = vf.load_align(sin_tile, 0, dist=pl.LoadDist.UNPK_B16)
    cos = vf.astype(cos_bf, preg, dtype=FP32)
    sin = vf.astype(sin_bf, preg, dtype=FP32)
    sneg = vf.neg(sin, preg)
    s_signed = vf.select(sin, sneg, high)
    for head in pl.range(16):
        idx_e = vf.adds(idxloc, head * 64, preg_i)
        idx_o = vf.adds(idx_e, 1, preg_i)
        idx_e_u32 = vf.bit_cast(idx_e, dtype=pl.DT_UINT32)
        idx_o_u32 = vf.bit_cast(idx_o, dtype=pl.DT_UINT32)
        xe = vf.gather(src, idx_e_u32, preg)
        xo = vf.gather(src, idx_o_u32, preg)
        x_cos = vf.select(xo, xe, high)
        x_sin = vf.select(xe, xo, high)
        a = vf.mul(x_cos, cos, preg)
        b = vf.mul(x_sin, s_signed, preg)
        out = vf.add(a, b, preg)
        converted = vf.astype(out, preg, dtype=BF16, layout=pl.CastLayout.ZERO)
        lo, hi = vf.de_interleave(converted, converted)
        vf.store_align(dst, lo, mask16, 64, post_update=True)


@pl.vector_function
def _rope_pack_qr_pair(src0, src1, sin_tile, cos_tile, dst, rows: pl.DT_INT64):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    mask16 = vf.create_mask(pattern=pl.MaskPattern.VL64, dtype=BF16)
    lanes = vf.arange(0, dtype=pl.DT_INT32)
    idxloc = vf.add(lanes, lanes, preg_i)
    c63 = vf.full(63, preg_i, dtype=pl.DT_INT32)
    idxloc = vf.and_(idxloc, c63, preg_i)
    half = vf.full(32, preg_i, dtype=pl.DT_INT32)
    high = vf.ge(lanes, half, preg_i)
    for row in pl.range(rows):
        cos_bf = vf.load_align(cos_tile, [row, 0], dist=pl.LoadDist.UNPK_B16)
        sin_bf = vf.load_align(sin_tile, [row, 0], dist=pl.LoadDist.UNPK_B16)
        cos = vf.astype(cos_bf, preg, dtype=FP32)
        sin = vf.astype(sin_bf, preg, dtype=FP32)
        sneg = vf.neg(sin, preg)
        s_signed = vf.select(sin, sneg, high)
        for head in pl.range(2):
            idx_e = vf.adds(idxloc, row * 128 + head * 64, preg_i)
            idx_o = vf.adds(idx_e, 1, preg_i)
            idx_e_u32 = vf.bit_cast(idx_e, dtype=pl.DT_UINT32)
            idx_o_u32 = vf.bit_cast(idx_o, dtype=pl.DT_UINT32)
            if head == 0:
                xe = vf.gather(src0, idx_e_u32, preg)
                xo = vf.gather(src0, idx_o_u32, preg)
            else:
                xe = vf.gather(src1, idx_e_u32, preg)
                xo = vf.gather(src1, idx_o_u32, preg)
            x_cos = vf.select(xo, xe, high)
            x_sin = vf.select(xe, xo, high)
            a = vf.mul(x_cos, cos, preg)
            b = vf.mul(x_sin, s_signed, preg)
            out = vf.add(a, b, preg)
            converted = vf.astype(out, preg, dtype=BF16, layout=pl.CastLayout.ZERO)
            lo, hi = vf.de_interleave(converted, converted)
            vf.store_align(dst, lo, mask16, [row, head * 64])


# --------------------------------------------------------------------- stages

@pl.pipeline.stage
def _stage_down(m0, n0, rows, token_base, he, x, weight, out,
                a_l1, b_l1, a_l0, b_l0, acc):
    """Compute one N64 tile of the caller's projection."""
    cur_acc = acc.current()
    first_a = a_l1.next()
    first_b = b_l1.next()
    first_k = pl.min(he, 512)
    pl.set_validshape(first_a, [rows, first_k])
    pl.set_validshape(first_b, [first_k, DOWN_NB])
    pl.load(first_a, x, [token_base + m0, 0])
    pl.load(first_b, weight, [0, n0])
    for ki in pl.range(0, he, 512):
        cur_a = a_l1.current()
        cur_b = b_l1.current()
        next_ki = ki + 512
        if next_ki < he:
            next_a = a_l1.next()
            next_b = b_l1.next()
            next_k = pl.min(he - next_ki, 512)
            pl.set_validshape(next_a, [rows, next_k])
            pl.set_validshape(next_b, [next_k, DOWN_NB])
            pl.load(next_a, x, [token_base + m0, next_ki])
            pl.load(next_b, weight, [next_ki, n0])
        for k0 in pl.range(pl.min(he - ki, 512) // DOWN_KSTEP):
            al = a_l0.next()
            br = b_l0.next()
            pl.move(al, cur_a, [0, k0 * DOWN_KSTEP])
            pl.move(br, cur_b, [k0 * DOWN_KSTEP, 0])
            if ki == 0 and k0 == 0:
                pl.matmul(cur_acc, al, br)
            else:
                pl.matmul_acc(cur_acc, cur_acc, al, br)
    pl.set_validshape(cur_acc, [rows, DOWN_NB])
    pl.store(out, cur_acc, [m0, n0])


@pl.pipeline.stage
def _stage_down_macro(m0, n0, rows, token_base, he, n_group, x, weight, out,
                      a_l1, b_l1, a_l0, b_l0, acc0, acc1, acc2):
    """Accumulate adjacent N64 tiles with a shared X panel and L0A slice."""
    c0 = acc0.current()
    c1 = acc1.current()
    c2 = acc2.current()
    first_a = a_l1.next()
    first_b = b_l1.next()
    pl.set_validshape(first_a, [rows, 256])
    pl.set_validshape(first_b, [256, n_group * DOWN_NB])
    pl.load(first_a, x, [token_base + m0, 0])
    pl.load(first_b, weight, [0, n0])
    for ki in pl.range(0, he, 256):
        a = a_l1.current()
        b = b_l1.current()
        if ki + 256 < he:
            next_a = a_l1.next()
            next_b = b_l1.next()
            pl.set_validshape(next_a, [rows, 256])
            pl.set_validshape(next_b, [256, n_group * DOWN_NB])
            pl.load(next_a, x, [token_base + m0, ki + 256])
            pl.load(next_b, weight, [ki + 256, n0])
        for k0 in pl.range(0, 256, DOWN_KSTEP):
            left = a_l0.next()
            right0 = b_l0.next()
            right1 = b_l0.next()
            pl.move(left, a, [0, k0])
            pl.move(right0, b, [k0, 0])
            pl.move(right1, b, [k0, DOWN_NB])
            if ki + k0 == 0:
                pl.matmul(c0, left, right0)
                pl.matmul(c1, left, right1)
            else:
                pl.matmul_acc(c0, c0, left, right0)
                pl.matmul_acc(c1, c1, left, right1)
            if n_group == 3:
                right2 = b_l0.next()
                pl.move(right2, b, [k0, 2 * DOWN_NB])
                if ki + k0 == 0:
                    pl.matmul(c2, left, right2)
                else:
                    pl.matmul_acc(c2, c2, left, right2)
    pl.set_validshape(c0, [rows, DOWN_NB])
    pl.set_validshape(c1, [rows, DOWN_NB])
    pl.store(out, c0, [m0, n0])
    pl.store(out, c1, [m0, n0 + DOWN_NB])
    if n_group == 3:
        pl.set_validshape(c2, [rows, DOWN_NB])
        pl.store(out, c2, [m0, n0 + 2 * DOWN_NB])


@pl.pipeline.stage
def _stage_up(tick, m_blocks, tokens, cq_base, c_q, w_uq_qr, a_small, b_upuk, l0a_small, l0b_upuk,
              acc_big, qcqr, qcqr_f32):
    """up 的一拍：一个 (n_slab, m_block) 任务。"""
    ns = tick // m_blocks
    m0 = (tick - ns * m_blocks) * MRows
    n0 = ns * _up_width(MRows)
    rows = pl.min(MRows, tokens - m0)
    cur_acc = acc_big.current()
    cur_a = a_small.current()
    prefetch_b = MRows >= 64
    if _up_k(MRows) == HCQ:
        pl.set_validshape(cur_a, [rows, HCQ])
        pl.load(cur_a, c_q, [cq_base + m0, 0])
    if prefetch_b:
        first_b = b_upuk.next()
        pl.load(first_b, w_uq_qr, [0, n0])
    for ki in pl.range(0, HCQ, 256):
        if prefetch_b:
            cur_b = b_upuk.current()
        else:
            cur_b = b_upuk.next()
        if _up_k(MRows) != HCQ:
            pl.set_validshape(cur_a, [rows, 256])
            pl.load(cur_a, c_q, [cq_base + m0, ki])
        if prefetch_b:
            # Keep the current B slot for both L0 moves while filling the other slot.
            if ki + 256 < HCQ:
                next_b = b_upuk.next()
                pl.load(next_b, w_uq_qr, [ki + 256, n0])
        else:
            pl.load(cur_b, w_uq_qr, [ki, n0])
        for k0 in pl.range(256 // _up_step(MRows)):
            al = l0a_small.next()
            br = l0b_upuk.next()
            if _up_k(MRows) == HCQ:
                pl.move(al, cur_a, [0, ki + k0 * _up_step(MRows)])
            else:
                pl.move(al, cur_a, [0, k0 * _up_step(MRows)])
            pl.move(br, cur_b, [k0 * _up_step(MRows), 0])
            if ki == 0 and k0 == 0:
                pl.matmul(cur_acc, al, br)
            else:
                pl.matmul_acc(cur_acc, cur_acc, al, br)
    pl.set_validshape(cur_acc, [rows, _up_width(MRows)])
    pl.store(qcqr, cur_acc, [m0, n0])
    pl.store(qcqr_f32, cur_acc, [m0, n0])


@pl.pipeline.stage
def _stage_up_macro(m0, n0, rows, cq_base, c_q, w_uq_qr, a_l1, b_l1,
                    a_l0, b_l0, acc0, acc1, acc2, qcqr, qcqr_f32, qr_left, qr_right):
    """Reuse both L1 and L0A across adjacent N tiles of the same rows."""
    a = a_l1.current()
    c0 = acc0.current()
    c1 = acc1.current()
    if UpNGroup == 3:
        c2 = acc2.current()
    first_b = b_l1.next()
    pl.load(first_b, w_uq_qr, [0, n0])
    for ki in pl.range(0, HCQ, 256):
        b = b_l1.current()
        pl.set_validshape(a, [rows, 256])
        pl.load(a, c_q, [cq_base + m0, ki])
        if ki + 256 < HCQ:
            next_b = b_l1.next()
            pl.load(next_b, w_uq_qr, [ki + 256, n0])
        for k0 in pl.range(0, 256, UpKStep):
            left = a_l0.next()
            right0 = b_l0.next()
            right1 = b_l0.next()
            pl.move(left, a, [0, k0])
            pl.move(right0, b, [k0, 0])
            pl.move(right1, b, [k0, 128])
            if ki + k0 == 0:
                pl.matmul(c0, left, right0)
                pl.matmul(c1, left, right1)
            else:
                pl.matmul_acc(c0, c0, left, right0)
                pl.matmul_acc(c1, c1, left, right1)
            if UpNGroup == 3:
                right2 = b_l0.next()
                pl.move(right2, b, [k0, 256])
                if ki + k0 == 0:
                    pl.matmul(c2, left, right2)
                else:
                    pl.matmul_acc(c2, c2, left, right2)
    if FuseQr:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=10)
        # Publish the full physical M tile so each AIV always owns a 64-row half.
        pl.set_validshape(c1, [128, 128])
        pl.set_validshape(c2, [128, 128])
        left_qr = qr_left.current()
        right_qr = qr_right.current()
        pl.move(left_qr, c1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
        pl.move(right_qr, c2, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=9)
    pl.set_validshape(c0, [rows, 128])
    pl.set_validshape(c1, [rows, 128])
    pl.store(qcqr, c0, [m0, n0])
    if not FuseQr:
        pl.store(qcqr_f32, c0, [m0, n0])
    pl.store(qcqr, c1, [m0, n0 + 128])
    if not FuseQr:
        pl.store(qcqr_f32, c1, [m0, n0 + 128])
    if UpNGroup == 3:
        pl.set_validshape(c2, [rows, 128])
        pl.store(qcqr, c2, [m0, n0 + 256])
        if not FuseQr:
            pl.store(qcqr_f32, c2, [m0, n0 + 256])


@pl.pipeline.stage
def _stage_up_split_m(row_base, rows, cq_base, c_q, w_uq_qr, a_l1, b_l1, a_l0, b_l0,
                      acc, qcqr, qcqr_f32):
    """Produce all heads for one locally owned row tile."""
    a = a_l1.current()
    pl.set_validshape(a, [rows, HCQ])
    pl.load(a, c_q, [cq_base + row_base, 0])
    for n0 in pl.range(0, NH * (D + DR), 256):
        c = acc.current()
        for ki in pl.range(0, HCQ, 256):
            b = b_l1.next()
            pl.load(b, w_uq_qr, [ki, n0])
            for k0 in pl.range(0, 256, 64):
                al = a_l0.next()
                br = b_l0.next()
                pl.move(al, a, [0, ki + k0])
                pl.move(br, b, [k0, 0])
                if ki + k0 == 0:
                    pl.matmul(c, al, br)
                else:
                    pl.matmul_acc(c, c, al, br)
        pl.set_validshape(c, [rows, 256])
        pl.store(qcqr, c, [row_base, n0])
        pl.store(qcqr_f32, c, [row_base, n0])


@pl.pipeline.stage
def _stage_query_rope(first, stop, stride, row_base, head_base, panels, token_base,
                      rope_sin, rope_cos, qr_heads, query_rope, src, sin, cos, dst):
    """Prefetch the next 16-head panel into the other UB slot."""
    if first < stop:
        row = row_base + first // panels
        h0 = head_base + (first % panels) * HB
        pl.load(src.next(), qr_heads, [row, h0, D])
        pl.load(sin.next(), rope_sin, [token_base + row, 0])
        pl.load(cos.next(), rope_cos, [token_base + row, 0])
        packed = dst.current()
        for task in pl.range(first, stop, stride):
            qr_tile = src.current()
            sin_tile = sin.current()
            cos_tile = cos.current()
            following = task + stride
            if following < stop:
                next_row = row_base + following // panels
                next_head = head_base + (following % panels) * HB
                pl.load(src.next(), qr_heads, [next_row, next_head, D])
                pl.load(sin.next(), rope_sin, [token_base + next_row, 0])
                pl.load(cos.next(), rope_cos, [token_base + next_row, 0])
            row = row_base + task // panels
            h0 = head_base + (task % panels) * HB
            _rope_pack_heads(qr_tile, sin_tile, cos_tile, packed)
            pl.store(query_rope, packed, [token_base + row, h0 * DR])


@pl.pipeline.stage
def _stage_uk(tick, m_blocks, uk_m_group, tokens, token_base, qcqr, w_uk, a_big, b_upuk, l0a_small, l0b_upuk,
              acc_big, query):
    """uk 的一拍：一个 (head, M-tile group) 任务。"""
    m_groups = (m_blocks + uk_m_group - 1) // uk_m_group
    h = tick // m_groups
    mi = (tick % m_groups) * uk_m_group
    cur_b = b_upuk.next()
    pl.load(cur_b, w_uk, [h * D, 0])
    for block in pl.range(mi, pl.min(mi + uk_m_group, m_blocks)):
        m0 = block * MRows
        rows = pl.min(MRows, tokens - m0)
        cur_a = a_big.next()
        pl.set_validshape(cur_a, [rows, D])
        pl.load(cur_a, qcqr, [m0, h * (D + DR)])
        al = l0a_small.next()
        pl.move(al, cur_a)
        for ni in pl.range(4):
            br = l0b_upuk.next()
            pl.move(br, cur_b, [0, ni * 128])
            cur_acc = acc_big.current()
            pl.matmul(cur_acc, al, br)
            pl.set_validshape(cur_acc, [rows, 128])
            pl.store(query, cur_acc, [token_base + m0, h * HCKV + ni * 128])


# --------------------------------------------------------------------- query schedules
@pl.inline
def _query_by_heads(rows_in_round, m_blocks, token_base, cq_base, c_q, w_uq_qr,
                    qcqr, qcqr_f32, qr_heads, query_rope, rope_sin, rope_cos,
                    up_a_l1, up_b_l1, up_a_l0, up_b_l0, up_acc,
                    macro_b_l1, macro_a_l0, macro_b_l0, macro_acc1, macro_acc2,
                    qr_source, qr_sin, qr_cos, qr_packed):
    """Publish all heads at once for small T and one head group at a time for large T."""
    small_t = Schedule == SMALL_T
    heads_per_group = NH if small_t else UP_ROPE_HEAD_GROUP
    use_macro = UpNGroup > 1 and (not small_t or (MRows == 128 and UpNGroup == 2))
    n_width = 128 * UpNGroup if use_macro else _up_width(MRows)
    panels_per_group = heads_per_group // HB
    columns = heads_per_group * (D + DR) // n_width
    ticks_per_group = columns * m_blocks
    if use_macro:
        with pl.section_cube():
            # The wider L1 B slots overlap storage from the down projection.
            pl.system.bar_all()
    for head_base in pl.range(0, NH, heads_per_group):
        with pl.section_cube():
            cube_workers = pl.get_block_num()
            if small_t:
                tick_base = 0
                first_tick = pl.get_block_idx()
            else:
                tick_base = (head_base // heads_per_group) * ticks_per_group
                # Keep the cyclic tile ownership across head groups.
                first_tick = tick_base + (pl.get_block_idx() + cube_workers - tick_base % cube_workers) % cube_workers
            for tick in pl.range(first_tick, tick_base + ticks_per_group, cube_workers):
                if use_macro:
                    item = tick - tick_base
                    # Small T varies M first; large T varies N first within each group.
                    if small_t:
                        m0 = item % m_blocks * MRows
                        n0 = item // m_blocks * n_width
                    else:
                        m0 = item // columns * MRows
                        n0 = head_base * (D + DR) + item % columns * n_width
                    rows = pl.min(MRows, rows_in_round - m0)
                    _stage_up_macro(m0, n0, rows, cq_base, c_q, w_uq_qr, up_a_l1,
                                    macro_b_l1, macro_a_l0, macro_b_l0, up_acc,
                                    macro_acc1, macro_acc2, qcqr, qcqr_f32, qr_source, qr_source)
                else:
                    _stage_up(tick, m_blocks, rows_in_round, cq_base, c_q, w_uq_qr,
                              up_a_l1, up_b_l1, up_a_l0, up_b_l0, up_acc, qcqr, qcqr_f32)
            if not small_t and head_base > 0:
                # Event 6 can be reused only after both Vector consumers took it.
                pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=8)
            if small_t or head_base + heads_per_group == NH:
                # UK can read output tiles produced by any Cube worker.
                pl.system.bar_all()
                pl.system.sync_all(core_type=pl.SyncCoreType.AIC_ONLY)
            pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=6)
        with pl.section_vector():
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=6)
            if not small_t and head_base + heads_per_group < NH:
                pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=8)
            workers = pl.get_block_num() * pl.get_subblock_num()
            _stage_query_rope(pl.get_block_idx(), rows_in_round * panels_per_group,
                              workers, 0, head_base, panels_per_group,
                              token_base, rope_sin, rope_cos, qr_heads, query_rope,
                              qr_source, qr_sin, qr_cos, qr_packed)


@pl.pipeline.stage
def _stage_fused_qr_rope(m0, n0, rows, token_base, query_rope, rope_sin, rope_cos,
                         qr_left, qr_right, qr_sin, qr_cos, qr_packed):
    half_start = pl.get_subblock_idx() * 64
    live = pl.min(64, pl.max(0, rows - half_start))
    src0 = qr_left.current()
    src1 = qr_right.current()
    packed = qr_packed.current()
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=9)
    if live > 0:
        token = token_base + m0 + half_start
        sin_tile = qr_sin.current()
        cos_tile = qr_cos.current()
        pl.set_validshape(sin_tile, [live, DR])
        pl.set_validshape(cos_tile, [live, DR])
        pl.load(sin_tile, rope_sin, [token, 0])
        pl.load(cos_tile, rope_cos, [token, 0])
        _rope_pack_qr_pair(src0, src1, sin_tile, cos_tile, packed, live)
        pl.set_validshape(packed, [live, 2 * DR])
        pl.store(query_rope, packed, [token, n0 // (D + DR) * DR])
    # Empty halves still owe a credit. V must consume READY before releasing it.
    pl.system.bar_all()
    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=10)


@pl.inline
def _query_fused_qr(rows_in_round, m_blocks, token_base, cq_base, c_q, w_uq_qr,
                    qcqr, qcqr_f32, query_rope, rope_sin, rope_cos, up_a_l1,
                    macro_b_l1, macro_a_l0, macro_b_l0, up_acc, macro_acc1, macro_acc2,
                    qr_left, qr_right, qr_sin, qr_cos, qr_packed):
    # Keep the N-first tile ownership of the large-T 1x3 projection.
    columns = UP_ROPE_HEAD_GROUP * (D + DR) // 384
    workers = pl.get_block_num()
    owner = pl.get_block_idx() // pl.get_subblock_num()
    ticks_per_group = m_blocks * columns
    total = ticks_per_group * (NH // UP_ROPE_HEAD_GROUP)
    with pl.section_cube():
        pl.system.bar_all()
    with pl.section_vector():
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=10)
    for tick in pl.range(owner, total, workers):
        group = tick // ticks_per_group
        item = tick % ticks_per_group
        m0 = item // columns * MRows
        n0 = group * UP_ROPE_HEAD_GROUP * (D + DR) + item % columns * 384
        rows = pl.min(MRows, rows_in_round - m0)
        with pl.section_cube():
            _stage_up_macro(m0, n0, rows, cq_base, c_q, w_uq_qr, up_a_l1,
                            macro_b_l1, macro_a_l0, macro_b_l0, up_acc,
                            macro_acc1, macro_acc2, qcqr, qcqr_f32, qr_left, qr_right)
        with pl.section_vector():
            _stage_fused_qr_rope(m0, n0, rows, token_base, query_rope, rope_sin, rope_cos,
                                 qr_left, qr_right, qr_sin, qr_cos, qr_packed)
    with pl.section_cube():
        # Drain every group's last credit before UK or the next round.
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=10)
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.AIC_ONLY)


@pl.inline
def _query_split_m(rows_in_round, token_base, cq_base, c_q, w_uq_qr, qcqr, qcqr_f32,
                   qr_heads, query_rope, rope_sin, rope_cos,
                   up_a_l1, up_b_l1, up_a_l0, up_b_l0, up_acc,
                   qr_source, qr_sin, qr_cos, qr_packed):
    """Explicit SplitM entry uses local row ownership in either schedule."""
    subblocks = pl.get_subblock_num()
    owner = pl.get_block_idx() // subblocks
    # The launch count is in Cube/Vector groups on both engines.
    owners = pl.get_block_num()
    rows_per_owner = rows_in_round // owners
    extra_rows = rows_in_round % owners
    owner_start = owner * rows_per_owner + pl.min(owner, extra_rows)
    owner_end = (owner + 1) * rows_per_owner + pl.min(owner + 1, extra_rows)
    owner_rows = owner_end - owner_start
    for offset in pl.range(0, owner_rows, UpMRows):
        row_base = owner_start + offset
        rows = pl.min(UpMRows, owner_rows - offset)
        with pl.section_cube():
            _stage_up_split_m(row_base, rows, cq_base, c_q, w_uq_qr,
                              up_a_l1, up_b_l1, up_a_l0, up_b_l0, up_acc,
                              qcqr, qcqr_f32)
            if offset > 0:
                pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=8)
            pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=6)
        with pl.section_vector():
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=6)
            if offset + UpMRows < owner_rows:
                # Order the local MTE3 acknowledgement after the MTE2 wait.
                pl.system.bar_all()
                pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=8)
            panels = NH // HB
            _stage_query_rope(pl.get_subblock_idx(), rows * panels, subblocks,
                              row_base, 0, panels, token_base, rope_sin, rope_cos,
                              qr_heads, query_rope, qr_source, qr_sin, qr_cos, qr_packed)
    with pl.section_cube():
        # UK can read output tiles produced by any Cube worker.
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.AIC_ONLY)


# --------------------------------------------------------------------- kernel
@pl.jit(arch='a5', auto_mutex=True, tiling_key=MlaKey, name="mla_prolog_v3_kernel")
def mla_prolog_v3_kernel(
    x: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], BF16],
    w_dq: pl.Tensor[[pl.DYNAMIC, HCQ], BF16, pl.NZ],
    w_dkv_kr: pl.Tensor[[pl.DYNAMIC, NKR], BF16, pl.NZ],
    gamma_cq: pl.Tensor[[1, HCQ], BF16],
    gamma_ckv: pl.Tensor[[1, HCKV], BF16],
    rope_sin: pl.Tensor[[pl.DYNAMIC, DR], BF16],
    rope_cos: pl.Tensor[[pl.DYNAMIC, DR], BF16],
    w_uq_qr: pl.Tensor[[HCQ, NH * (D + DR)], BF16, pl.NZ],
    w_uk: pl.Tensor[[NH * D, HCKV], BF16],
    cq_raw: pl.Tensor[[pl.DYNAMIC, HCQ], FP32],
    dkv_raw: pl.Tensor[[pl.DYNAMIC, NKR], FP32],
    c_q: pl.Tensor[[pl.DYNAMIC, HCQ], BF16],
    qcqr: pl.Tensor[[pl.DYNAMIC, NH * (D + DR)], BF16],
    qcqr_f32: pl.Tensor[[pl.DYNAMIC, NH * (D + DR)], FP32],
    qr_heads: pl.Tensor[[pl.DYNAMIC, NH, D + DR], FP32],
    kv_cache: pl.Tensor[[pl.DYNAMIC, HCKV], BF16],
    kr_cache: pl.Tensor[[pl.DYNAMIC, DR], BF16],
    cache_index: pl.Tensor[[pl.DYNAMIC], I64],
    query: pl.Tensor[[pl.DYNAMIC, NH * HCKV], BF16],
    query_rope: pl.Tensor[[pl.DYNAMIC, NH * DR], BF16],
    tokens: pl.DT_INT64,
    round_rows: pl.DT_INT64,
    retain_cq: pl.DT_INT64,
    alpha_q: pl.DT_FP32,
    alpha_kv: pl.DT_FP32,
    eps_cq: pl.DT_FP32,
    eps_ckv: pl.DT_FP32,
):
    Schedule = Schedule
    MRows = MRows
    UpMRows = UpMRows
    UpNGroup = UpNGroup
    UpKStep = UpKStep
    FuseQr = FuseQr
    CqDownNGroup = CqDownNGroup
    KvDownNGroup = KvDownNGroup
    DownShortTail = DownShortTail
    up_tile_rows = MRows if UpMRows == 0 else UpMRows
    he = x.shape[1]
    f32_1536 = pl.TileType(shape=[1, HCQ], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    f32_576 = pl.TileType(shape=[1, NKR], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    f32_64 = pl.TileType(shape=[1, DR], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    bf16_1536 = pl.TileType(shape=[1, HCQ], dtype=BF16, target_memory=pl.MemorySpace.Vec)
    bf16_512 = pl.TileType(shape=[1, HCKV], dtype=BF16, target_memory=pl.MemorySpace.Vec)
    bf16_64 = pl.TileType(shape=[1, DR], dtype=BF16, target_memory=pl.MemorySpace.Vec)
    sm = pl.make_tile_group(type=f32_1536, addrs=18432, mutex_ids=[16])
    gcq = pl.make_tile_group(type=bf16_1536, addrs=24576, mutex_ids=[17])
    gckv = pl.make_tile_group(type=bf16_512, addrs=30720, mutex_ids=[18])
    qs = pl.make_tile_group(type=f32_576, addrs=39680, mutex_ids=[22])
    acc_v = pl.make_tile_group(type=f32_64, addrs=41984, mutex_ids=[23])
    part0 = pl.make_tile_group(type=f32_64, addrs=42240, mutex_ids=[24])
    part1 = pl.make_tile_group(type=f32_64, addrs=42496, mutex_ids=[25])
    chunk = pl.make_tile_group(type=f32_64, addrs=42752, mutex_ids=[26])
    chunkbf = pl.make_tile_group(type=bf16_64, addrs=43008, mutex_ids=[27])
    sn = pl.make_tile_group(type=bf16_64, addrs=43264, mutex_ids=[28])
    cs = pl.make_tile_group(type=bf16_64, addrs=43520, mutex_ids=[29])
    rorf = pl.make_tile_group(type=f32_64, addrs=43776, mutex_ids=[30])
    a_big = pl.make_tile_group(
        type=pl.TileType(shape=[MRows, DOWN_KSTEP], dtype=BF16, target_memory=pl.MemorySpace.Mat),
        addrs=0, mutex_ids=[0])
    l0a_big = pl.make_tile_group(
        type=pl.TileType(shape=[MRows, DOWN_KSTEP], dtype=BF16, target_memory=pl.MemorySpace.Left),
        addrs=[0, 32768], mutex_ids=[6, 7])
    l0b_down = pl.make_tile_group(
        type=pl.TileType(shape=[DOWN_KSTEP, DOWN_NB], dtype=BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=[0, 32768], mutex_ids=[9, 10])
    # Cube computes all MRows. Keep that L0C pitch for the tail stores in
    # down, up and UK, where valid rows only bound the GM write.
    acc_down = pl.make_tile_group(
        type=pl.TileType(shape=[MRows, DOWN_NB], dtype=FP32, target_memory=pl.MemorySpace.Acc, compact=0),
        addrs=0, mutex_ids=[11])
    uk_b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[128, 512], dtype=BF16, target_memory=pl.MemorySpace.Mat),
        addrs=[131072, 262144], mutex_ids=[4, 5])
    uk_a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[MRows, 128], dtype=BF16, target_memory=pl.MemorySpace.Left),
        addrs=[0, 32768], mutex_ids=[6, 7])
    uk_b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[128, 128], dtype=BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=[0, 32768], mutex_ids=[9, 10])
    uk_acc = pl.make_tile_group(
        type=pl.TileType(shape=[MRows, 128], dtype=FP32, target_memory=pl.MemorySpace.Acc, compact=0),
        addrs=0, mutex_ids=[11])
    up_a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[up_tile_rows, _up_k(up_tile_rows)], dtype=BF16, target_memory=pl.MemorySpace.Mat),
        addrs=0, mutex_ids=[0])
    up_b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[256, _up_width(up_tile_rows)], dtype=BF16, target_memory=pl.MemorySpace.Mat),
        addrs=[131072, 262144], mutex_ids=[4, 5])
    up_a_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[up_tile_rows, _up_step(up_tile_rows)], dtype=BF16, target_memory=pl.MemorySpace.Left),
        addrs=[0, 32768], mutex_ids=[6, 7])
    up_b_l0 = pl.make_tile_group(
        type=pl.TileType(shape=[_up_step(up_tile_rows), _up_width(up_tile_rows)],
                         dtype=BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN),
        addrs=[0, 32768], mutex_ids=[9, 10])
    up_acc = pl.make_tile_group(
        type=pl.TileType(shape=[up_tile_rows, _up_width(up_tile_rows)],
                         dtype=FP32, target_memory=pl.MemorySpace.Acc, compact=0),
        addrs=0, mutex_ids=[11])
    large_t_macro = Schedule == LARGE_T and UpNGroup > 1
    m128_n2_macro = MRows == 128 and UpNGroup == 2
    if large_t_macro or m128_n2_macro:
        b_span = 256 * 128 * UpNGroup * 2
        macro_b_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[256, 128 * UpNGroup], dtype=BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[131072, 131072 + b_span], mutex_ids=[4, 5])
        macro_a_l0 = pl.make_tile_group(
            type=pl.TileType(shape=[128, UpKStep], dtype=BF16, target_memory=pl.MemorySpace.Left),
            addrs=[0, 32768], mutex_ids=[6, 7])
        right_type = pl.TileType(shape=[UpKStep, 128], dtype=BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN)
        if UpKStep == 64:
            macro_b_l0 = pl.make_tile_group(type=right_type, addrs=[0, 16384, 32768, 49152], mutex_ids=[9, 2, 10, 3])
        else:
            macro_b_l0 = pl.make_tile_group(type=right_type, addrs=[0, 32768], mutex_ids=[9, 10])
        acc_type = pl.TileType(shape=[128, 128], dtype=FP32, target_memory=pl.MemorySpace.Acc, compact=0)
        macro_acc1 = pl.make_tile_group(type=acc_type, addrs=65536, mutex_ids=[13])
        # For N256 this accumulator is unused and aliases acc1.
        if UpNGroup == 3:
            macro_acc2 = pl.make_tile_group(type=acc_type, addrs=131072, mutex_ids=[14])
        else:
            macro_acc2 = macro_acc1
    else:
        # The query schedules share buffer arguments across the up-projection variants.
        macro_b_l1 = up_b_l1
        macro_a_l0 = up_a_l0
        macro_b_l0 = up_b_l0
        macro_acc1 = up_acc
        macro_acc2 = up_acc
    down_a_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[MRows, 512], dtype=BF16, target_memory=pl.MemorySpace.Mat),
        addrs=[0, 393216], mutex_ids=[0, 1])
    down_b_l1 = pl.make_tile_group(
        type=pl.TileType(shape=[512, 64], dtype=BF16, target_memory=pl.MemorySpace.Mat),
        addrs=[131072, 262144], mutex_ids=[4, 5])
    if CqDownNGroup > 1 or KvDownNGroup > 1:
        # The macro panels alias the base panels within the same L1 slots.
        down_macro_a = pl.make_tile_group(
            type=pl.TileType(shape=[MRows, 256], dtype=BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[0, 393216], mutex_ids=[0, 1])
        down_macro_b = pl.make_tile_group(
            type=pl.TileType(shape=[256, 3 * DOWN_NB], dtype=BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[131072, 262144], mutex_ids=[4, 5])
        down_macro_acc_type = pl.TileType(shape=[MRows, DOWN_NB], dtype=FP32,
                                         target_memory=pl.MemorySpace.Acc, compact=0)
        down_macro_acc1 = pl.make_tile_group(type=down_macro_acc_type, addrs=65536, mutex_ids=[13])
        down_macro_acc2 = pl.make_tile_group(type=down_macro_acc_type, addrs=131072, mutex_ids=[14])
    qr_source = pl.make_tile_group(
        type=pl.TileType(shape=[HB, DR], dtype=FP32, target_memory=pl.MemorySpace.Vec),
        addrs=[65536, 69632], mutex_ids=[31, 0])
    qr_sin = pl.make_tile_group(type=bf16_64, addrs=[73728, 74240], mutex_ids=[1, 3])
    qr_cos = pl.make_tile_group(type=bf16_64, addrs=[73984, 74496], mutex_ids=[2, 4])
    qr_packed = pl.make_tile_group(
        type=pl.TileType(shape=[1, HB * DR], dtype=BF16, target_memory=pl.MemorySpace.Vec),
        addrs=81920, mutex_ids=[12])
    # These three BF16 panels alias the same UB span across exclusive phases.
    # Share mutex 12; the largest panel occupies [81920, 84992).
    norm_cq_packed = pl.make_tile_group(
        type=pl.TileType(shape=[1, HCQ], dtype=BF16, target_memory=pl.MemorySpace.Vec),
        addrs=81920, mutex_ids=[12])
    norm_kv_packed = pl.make_tile_group(
        type=pl.TileType(shape=[1, HCKV], dtype=BF16, target_memory=pl.MemorySpace.Vec),
        addrs=81920, mutex_ids=[12])
    if FuseQr:
        qr_half = pl.TileType(shape=[64, 128], dtype=FP32, target_memory=pl.MemorySpace.Vec)
        qr_left = pl.make_tile_group(type=qr_half, addrs=98304, mutex_ids=[7])
        qr_right = pl.make_tile_group(type=qr_half, addrs=131072, mutex_ids=[8])
        qr_trig = pl.TileType(shape=[64, DR], dtype=BF16, target_memory=pl.MemorySpace.Vec)
        qr_batch_sin = pl.make_tile_group(type=qr_trig, addrs=163840, mutex_ids=[1])
        qr_batch_cos = pl.make_tile_group(type=qr_trig, addrs=180224, mutex_ids=[2])
        qr_pair_out = pl.make_tile_group(
            type=pl.TileType(shape=[64, 2 * DR], dtype=BF16, target_memory=pl.MemorySpace.Vec),
            addrs=196608, mutex_ids=[12])
    # Small-T has exactly one round. Both schedules share the front
    # projection and normalization before their query-specific handoff.
    round_limit = 1 if Schedule == SMALL_T else tokens
    round_step = 1 if Schedule == SMALL_T else round_rows
    uk_m_group = 1 if Schedule == SMALL_T else UK_M_GROUP
    cache_capacity = pl.min(kv_cache.shape[0], kr_cache.shape[0]) if PagedCache else 0
    for token_base in pl.range(0, round_limit, round_step):
        rows_in_round = tokens if Schedule == SMALL_T else pl.min(round_rows, tokens - token_base)
        m_blocks = (rows_in_round + MRows - 1) // MRows
        # With a public CQ output, its global rows also feed the up projection.
        cq_base = token_base * retain_cq
        n_ticks_uk = NH * ((m_blocks + uk_m_group - 1) // uk_m_group)
        cq_ticks = (HCQ // DOWN_NB) * m_blocks
        kv_ticks = (NKR // DOWN_NB) * m_blocks
        with pl.section_cube():
            if CqDownNGroup == 1 or ((DownShortTail & 1) != 0 and rows_in_round < round_rows):
                for tick in pl.range(pl.get_block_idx(), cq_ticks, pl.get_block_num()):
                    m0 = (tick % m_blocks) * MRows
                    n0 = (tick // m_blocks) * DOWN_NB
                    rows = pl.min(MRows, rows_in_round - m0)
                    _stage_down(m0, n0, rows, token_base, he, x, w_dq, cq_raw,
                                down_a_l1, down_b_l1, l0a_big, l0b_down, acc_down)
            else:
                for tick in pl.range(pl.get_block_idx(), cq_ticks // CqDownNGroup, pl.get_block_num()):
                    m0 = (tick % m_blocks) * MRows
                    n0 = (tick // m_blocks) * CqDownNGroup * DOWN_NB
                    rows = pl.min(MRows, rows_in_round - m0)
                    _stage_down_macro(m0, n0, rows, token_base, he, CqDownNGroup, x, w_dq, cq_raw,
                                      down_macro_a, down_macro_b, l0a_big, l0b_down,
                                      acc_down, down_macro_acc1, down_macro_acc2)
        with pl.section_cube():
            pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=4)
        with pl.section_cube():
            if KvDownNGroup == 1 or ((DownShortTail & 2) != 0 and rows_in_round < round_rows):
                for tick in pl.range(pl.get_block_idx(), kv_ticks, pl.get_block_num()):
                    m0 = (tick % m_blocks) * MRows
                    n0 = (tick // m_blocks) * DOWN_NB
                    rows = pl.min(MRows, rows_in_round - m0)
                    _stage_down(m0, n0, rows, token_base, he, x, w_dkv_kr, dkv_raw,
                                down_a_l1, down_b_l1, l0a_big, l0b_down, acc_down)
            else:
                kv_groups = (NKR // DOWN_NB + KvDownNGroup - 1) // KvDownNGroup
                for tick in pl.range(pl.get_block_idx(), kv_groups * m_blocks, pl.get_block_num()):
                    m0 = (tick % m_blocks) * MRows
                    n0 = (tick // m_blocks) * KvDownNGroup * DOWN_NB
                    rows = pl.min(MRows, rows_in_round - m0)
                    if KvDownNGroup == 2 and n0 == HCKV:
                        _stage_down(m0, n0, rows, token_base, he, x, w_dkv_kr, dkv_raw,
                                    down_a_l1, down_b_l1, l0a_big, l0b_down, acc_down)
                    else:
                        _stage_down_macro(m0, n0, rows, token_base, he, KvDownNGroup, x, w_dkv_kr, dkv_raw,
                                          down_macro_a, down_macro_b, l0a_big, l0b_down,
                                          acc_down, down_macro_acc1, down_macro_acc2)
            pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=7)
        with pl.section_vector():
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=4)
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
        with pl.section_vector():
            gcq_t = gcq.current()
            norm_cq_t = norm_cq_packed.current()
            norm_kv_t = norm_kv_packed.current()
            gckv_t = gckv.current()
            acc_v_t = acc_v.current()
            part0_t = part0.current()
            part1_t = part1.current()
            chunk_t = chunk.current()
            chunkbf_t = chunkbf.current()
            sn_t = sn.current()
            cs_t = cs.current()
            rorf_t = rorf.current()
            sm_t = sm.current()
            qs_t = qs.current()
            pl.load(gcq_t, gamma_cq, [0, 0])
            pl.load(gckv_t, gamma_ckv, [0, 0])
            # AIV indices are flattened across both subblocks of each launch group.
            vector_workers = pl.get_block_num() * pl.get_subblock_num()
            inv_cq = 0.0006510416666666667
            inv_ckv = 0.001953125
            for row in pl.range(pl.get_block_idx(), rows_in_round, vector_workers):
                pl.load(sm_t, cq_raw, [row, 0])
                _rowsum_sq4_a(sm_t, part0_t)
                _rowsum_sq4_b(sm_t, part1_t)
                _rms_from_parts(part0_t, part1_t, acc_v_t, inv_cq, eps_cq)
                _norm_pack_cq(sm_t, gcq_t, acc_v_t, norm_cq_t, alpha_q, 0)
                pl.store(c_q, norm_cq_t, [cq_base + row, 0])
            pl.system.bar_all()
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=5)
        with pl.section_cube():
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=5)
        with pl.section_vector():
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=7)
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            for row in pl.range(pl.get_block_idx(), rows_in_round, vector_workers):
                token_row = token_base + row
                slot = token_row
                if PagedCache:
                    slot = pl.getval(cache_index, token_row)
                if not PagedCache or (slot >= 0 and slot < cache_capacity):
                    pl.load(qs_t, dkv_raw, [row, 0])
                    _rowsum_sq4_kv(qs_t, part0_t)
                    _rms_from_part(part0_t, acc_v_t, inv_ckv, eps_ckv)
                    _norm_pack_kv(qs_t, gckv_t, acc_v_t, norm_kv_t, alpha_kv, 0)
                    pl.store(kv_cache, norm_kv_t, [slot, 0])
                    _copy_kr_chunk(qs_t, chunk_t, HCKV)
                    pl.load(sn_t, rope_sin, [token_row, 0])
                    pl.load(cs_t, rope_cos, [token_row, 0])
                    _rope_row(chunk_t, sn_t, cs_t, rorf_t, 0)
                    _pack_chunk(rorf_t, chunkbf_t)
                    pl.store(kr_cache, chunkbf_t, [slot, 0])
            pl.system.bar_all()
        if FuseQr:
            _query_fused_qr(rows_in_round, m_blocks, token_base, cq_base, c_q, w_uq_qr,
                            qcqr, qcqr_f32, query_rope, rope_sin, rope_cos, up_a_l1,
                            macro_b_l1, macro_a_l0, macro_b_l0, up_acc, macro_acc1, macro_acc2,
                            qr_left, qr_right, qr_batch_sin, qr_batch_cos, qr_pair_out)
        elif UpMRows != 0:
            _query_split_m(rows_in_round, token_base, cq_base, c_q, w_uq_qr, qcqr, qcqr_f32,
                           qr_heads, query_rope, rope_sin, rope_cos,
                           up_a_l1, up_b_l1, up_a_l0, up_b_l0, up_acc,
                           qr_source, qr_sin, qr_cos, qr_packed)
        else:
            _query_by_heads(rows_in_round, m_blocks, token_base, cq_base, c_q, w_uq_qr,
                            qcqr, qcqr_f32, qr_heads, query_rope, rope_sin, rope_cos,
                            up_a_l1, up_b_l1, up_a_l0, up_b_l0, up_acc,
                            macro_b_l1, macro_a_l0, macro_b_l0, macro_acc1, macro_acc2,
                            qr_source, qr_sin, qr_cos, qr_packed)

        with pl.section_cube():
            for tick in pl.range(pl.get_block_idx(), n_ticks_uk, pl.get_block_num()):
                _stage_uk(tick, m_blocks, uk_m_group, rows_in_round, token_base, qcqr,
                          w_uk, a_big, uk_b_l1, uk_a_l0, uk_b_l0, uk_acc, query)

        # Each round consumes its cross-core events before this boundary. Drain
        # UK and RoPE on both sides before overwriting scratch in the next round.
        if Schedule == LARGE_T and token_base + round_rows < tokens:
            with pl.section_cube():
                pl.system.bar_all()
                pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
            with pl.section_vector():
                pl.system.bar_all()
                pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


# ---------------------------------------------------------------------- host
def _check_bf16(t, name):
    if t.dtype != TORCH_BF16:
        raise TypeError(f"{name} 必须为 bfloat16，实际 {t.dtype}")


def _flatten_tokens(t, name):
    if t.dim() == 3:
        b, s, w = t.shape
        return t.reshape(b * s, w), b, s
    if t.dim() == 2:
        return t, t.shape[0], 1
    raise ValueError(f"{name} 维度应为 2 或 3")


def _flatten_cache(t, width, name):
    if t.dim() == 2:
        if t.shape[1] != width:
            raise ValueError(f"{name} 末维应为 {width}")
        return t
    if t.dim() in (3, 4):
        if t.shape[-2] != 1 or t.shape[-1] != width:
            raise ValueError(f"{name} 应为 [..., 1, {width}]")
        flat = t.reshape(-1, width)
        if flat.data_ptr() != t.data_ptr():
            raise ValueError(f"{name} 仅首轴允许非连续")
        return flat
    raise ValueError(f"{name} 维度应为 2/3/4")


def mla_prolog_v3(
    token_x: torch.Tensor,
    weight_dq: torch.Tensor,
    weight_uq_qr: torch.Tensor,
    weight_uk: torch.Tensor,
    weight_dkv_kr: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    kv_cache: torch.Tensor,
    kr_cache: torch.Tensor,
    cache_index: Optional[torch.Tensor] = None,
    *,
    cache_mode: str = "PA_BSND",
    query_norm_flag: bool = False,
    rmsnorm_epsilon_cq: float = 1e-5,
    rmsnorm_epsilon_ckv: float = 1e-5,
    qc_qr_scale: float = 1.0,
    kc_scale: float = 1.0,
):
    """BF16 MLA prolog with head-group overlap for Query RoPE."""
    return _mla_prolog_v3(
        0, token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
        rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache, cache_index,
        cache_mode=cache_mode, query_norm_flag=query_norm_flag,
        rmsnorm_epsilon_cq=rmsnorm_epsilon_cq, rmsnorm_epsilon_ckv=rmsnorm_epsilon_ckv,
        qc_qr_scale=qc_qr_scale, kc_scale=kc_scale,
    )


def mla_prolog_v3_split_m(*args, up_m_rows: int = 16, **kwargs):
    """Same interface as mla_prolog_v3, with 16- or 32-row local Cube tiles."""
    if up_m_rows not in (16, 32):
        raise ValueError("up_m_rows must be 16 or 32")
    return _mla_prolog_v3(up_m_rows, *args, **kwargs)


def mla_prolog_v3_cv_qr(*args, **kwargs):
    """Use on-chip Cube-to-Vector QR handover in the large-T projection."""
    return _mla_prolog_v3(0, *args, fuse_qr=True, **kwargs)


def mla_prolog_v3_up_macro(*args, up_n_group: int = 3, up_k_step: int = 128, **kwargs):
    """Group adjacent up-projection N tiles, including 1x2 for small M128."""
    if up_n_group not in (2, 3) or up_k_step not in (64, 128):
        raise ValueError("Expected up_n_group in (2, 3) and up_k_step in (64, 128)")
    return _mla_prolog_v3(0, *args, up_n_group=up_n_group, up_k_step=up_k_step, **kwargs)


def _mla_prolog_v3(
    up_m_rows: int,
    token_x: torch.Tensor,
    weight_dq: torch.Tensor,
    weight_uq_qr: torch.Tensor,
    weight_uk: torch.Tensor,
    weight_dkv_kr: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    kv_cache: torch.Tensor,
    kr_cache: torch.Tensor,
    cache_index: Optional[torch.Tensor] = None,
    *,
    up_n_group: Optional[int] = None,
    up_k_step: int = 128,
    fuse_qr: bool = False,
    cq_down_n_group: Optional[int] = None,
    kv_down_n_group: Optional[int] = None,
    cache_mode: str = "PA_BSND",
    query_norm_flag: bool = False,
    rmsnorm_epsilon_cq: float = 1e-5,
    rmsnorm_epsilon_ckv: float = 1e-5,
    qc_qr_scale: float = 1.0,
    kc_scale: float = 1.0,
):
    if cq_down_n_group not in (None, 1, 2, 3) or kv_down_n_group not in (None, 1, 2, 3):
        raise ValueError("Down-projection N groups must be None, 1, 2 or 3")
    _check_bf16(token_x, "token_x")
    _check_bf16(weight_dq, "weight_dq")
    _check_bf16(weight_uq_qr, "weight_uq_qr")
    _check_bf16(weight_uk, "weight_uk")
    _check_bf16(weight_dkv_kr, "weight_dkv_kr")
    _check_bf16(rmsnorm_gamma_cq, "rmsnorm_gamma_cq")
    _check_bf16(rmsnorm_gamma_ckv, "rmsnorm_gamma_ckv")
    _check_bf16(rope_sin, "rope_sin")
    _check_bf16(rope_cos, "rope_cos")
    _check_bf16(kv_cache, "kv_cache")
    _check_bf16(kr_cache, "kr_cache")

    he = token_x.shape[-1]
    if he % 256 != 0:
        raise ValueError(f"He={he} 需为 256 的倍数")
    if tuple(weight_dq.shape) != (he, HCQ):
        raise ValueError(f"weight_dq shape {tuple(weight_dq.shape)} != {(he, HCQ)}")
    if tuple(weight_uq_qr.shape) != (HCQ, NH * (D + DR)):
        raise ValueError(
            f"weight_uq_qr shape {tuple(weight_uq_qr.shape)} != {(HCQ, NH * (D + DR))}"
        )
    if tuple(weight_uk.shape) != (NH, D, HCKV):
        raise ValueError(f"weight_uk shape {tuple(weight_uk.shape)} != {(NH, D, HCKV)}")
    if tuple(weight_dkv_kr.shape) != (he, NKR):
        raise ValueError(
            f"weight_dkv_kr shape {tuple(weight_dkv_kr.shape)} != {(he, NKR)}"
        )

    x2, b, s = _flatten_tokens(token_x, "token_x")
    sin2 = rope_sin.reshape(-1, rope_sin.shape[-1])
    cos2 = rope_cos.reshape(-1, rope_cos.shape[-1])
    t = b * s
    if sin2.shape[0] != t or cos2.shape[0] != t:
        raise ValueError("rope_sin/rope_cos 行数须与 token 数一致")
    dev = token_x.device
    if kv_cache.device != dev or kr_cache.device != dev:
        raise ValueError("kv_cache 和 kr_cache 需与 token_x 位于同一设备")
    kv_flat = _flatten_cache(kv_cache, HCKV, "kv_cache")
    kr_flat = _flatten_cache(kr_cache, DR, "kr_cache")

    paged_cache = cache_mode == "PA_BSND"
    if paged_cache:
        if cache_index is None:
            raise ValueError("cache_mode=PA_BSND 需要 cache_index")
        if cache_index.dtype != torch.int64:
            raise TypeError("cache_index 需为 int64")
        if cache_index.device != dev:
            raise ValueError("cache_index 需与 token_x 位于同一设备")
        if tuple(cache_index.shape) not in ((t,), (b, s)):
            raise ValueError(f"cache_index 形状须为 {(t,)} 或 {(b, s)}")
        ci_flat = cache_index.reshape(t)
    elif cache_mode in ("BSND", "TND"):
        if t > min(kv_flat.shape[0], kr_flat.shape[0]):
            raise ValueError("kv_cache 和 kr_cache 均需容纳所有 token")
    else:
        raise ValueError(f"不支持 cache_mode={cache_mode}")

    m_phys = _pick_m(t)
    capacity = (t + m_phys - 1) // m_phys * m_phys

    prefix = tuple(token_x.shape[:-1])
    query = torch.empty((*prefix, NH, HCKV), dtype=TORCH_BF16, device=dev)
    query_rope = torch.empty((*prefix, NH, DR), dtype=TORCH_BF16, device=dev)
    query_norm = (
        torch.empty((*prefix, HCQ), dtype=TORCH_BF16, device=dev) if query_norm_flag and t == 0 else None
    )
    if t == 0:
        return query, query_rope, query_norm, None, None

    if not paged_cache:
        # Keep the JIT tensor parameter; sequential specializations never read it.
        ci_flat = torch.empty((1,), dtype=torch.int64, device=dev)
    gamma_cq = rmsnorm_gamma_cq.reshape(1, HCQ).contiguous()
    gamma_ckv = rmsnorm_gamma_ckv.reshape(1, HCKV).contiguous()

    round_rows = min(capacity, ROUND_ROWS)
    cq_raw = torch.empty((round_rows, HCQ), dtype=torch.float32, device=dev)
    dkv_raw = torch.empty((round_rows, NKR), dtype=torch.float32, device=dev)
    c_q = torch.empty((t if query_norm_flag else round_rows, HCQ), dtype=TORCH_BF16, device=dev)
    qcqr = torch.empty((round_rows, NH * (D + DR)), dtype=TORCH_BF16, device=dev)
    if fuse_qr:
        unsupported_schedule = t < LARGE_T_MIN or up_m_rows != 0
        if unsupported_schedule or up_n_group not in (None, 3) or up_k_step != 128:
            raise ValueError("Fused QR requires the large-T 1x3 / K128 path")
    # The fused specialization does not access either FP32 argument.
    qr_workspace_rows = 1 if fuse_qr else round_rows
    qcqr_f32 = torch.empty((qr_workspace_rows, NH * (D + DR)), dtype=torch.float32, device=dev)
    query_flat = query.view(b * s, NH * HCKV)
    rope_flat = query_rope.view(b * s, NH * DR)

    qr_heads = qcqr_f32.view(qr_workspace_rows, NH, D + DR)
    schedule = LARGE_T if t >= LARGE_T_MIN else SMALL_T
    if up_n_group is None:
        if up_m_rows == 0 and m_phys == 128:
            up_n_group = 2 if schedule == SMALL_T else 3
        else:
            up_n_group = 1
    if schedule == SMALL_T and (m_phys != 128 or up_n_group != 2):
        up_n_group = 1
    # Specialize short calls and full rounds at launch. Only a short final
    # round of a multi-round call needs a runtime choice.
    min_reuse_rows = (DOWN_REUSE_MIN_M_BLOCKS - 1) * m_phys + 1
    short_tail = t > round_rows and 0 < t % round_rows < min_reuse_rows
    down_short_tail = 0
    if cq_down_n_group is None:
        cq_down_n_group = 1 if t < min_reuse_rows else 3
        if short_tail:
            down_short_tail |= 1
    if kv_down_n_group is None:
        kv_down_n_group = 1 if t < min_reuse_rows else 2
        if t >= KV_DOWN_GROUP3_MIN_T:
            kv_down_n_group = 3
        if short_tail:
            down_short_tail |= 2
    tiling = {
        "FuseQr": int(fuse_qr),
        "PagedCache": int(paged_cache),
        "Schedule": schedule,
        "MRows": m_phys, "UpMRows": up_m_rows,
        "UpNGroup": up_n_group,
        "UpKStep": up_k_step,
        "CqDownNGroup": cq_down_n_group,
        "KvDownNGroup": kv_down_n_group,
        "DownShortTail": down_short_tail,
    }
    mla_prolog_v3_kernel[None, _cube_workers(), tiling](
        x2, weight_dq, weight_dkv_kr,
        gamma_cq, gamma_ckv, sin2.contiguous(), cos2.contiguous(),
        weight_uq_qr, weight_uk.reshape(NH * D, HCKV),
        cq_raw, dkv_raw, c_q, qcqr, qcqr_f32,
        qr_heads, kv_flat, kr_flat, ci_flat, query_flat, rope_flat,
        t, round_rows, int(query_norm_flag),
        float(qc_qr_scale), float(kc_scale),
        float(rmsnorm_epsilon_cq), float(rmsnorm_epsilon_ckv),
    )

    if query_norm_flag:
        # CQ is already stored in the final output allocation.
        query_norm = c_q.view(*prefix, HCQ)
    return query, query_rope, query_norm, None, None
