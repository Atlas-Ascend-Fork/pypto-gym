# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FP8 projection, normalization, rotary transform and FP4 packing."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from ._tiles import (
    _acc_fp32_tiles,
    _l0a_fp8_tiles,
    _l0a_scale_tiles,
    _l0b_fp8_tiles,
    _l0b_scale_tiles,
    _l1_fp8_tiles,
    _l1_scale_nn_tiles,
    _l1_scale_zz_tiles,
)

if TYPE_CHECKING:
    from ._tiling import ProjectionRows, RequestCores


def _wqa_weight_tiles(inner_tile):
    bx = pl.make_tile_group(
        type=pl.TileType(
            shape=[inner_tile, 64], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1
        ),
        addrs=[
            0, 20480, 40960, 61440, 81920, 102400, 122880, 143360, 163840, 425984, 204800, 225280, 245760, 266240,
            286720, 307200,
        ],
        depth=16,
        mutex_ids=None,
    )
    return bx


def _wqa_scale_tiles(mx_groups):
    bsx = pl.make_tile_group(
        type=pl.TileType(
            shape=[mx_groups, 64], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.NN, compact=1
        ),
        addrs=[458752 + i * 1024 for i in range(16)],
        depth=16,
        mutex_ids=None,
    )
    return bsx


def _accumulate_head(result, left, right, a_scale, b_scale, la, lb, pa, pb, block):
    if block == 0:
        pl.gemm_mx(
            result, left, right, a_scale, b_scale, l0a=la, l0b=lb, scale_a=pa, scale_b=pb,
            trans_b=False, init=True,
        )
    else:
        pl.gemm_mx(
            result, left, right, a_scale, b_scale, l0a=la, l0b=lb, scale_a=pa, scale_b=pb,
            trans_b=False, init=False,
        )


def _wqb_weight_tiles(head_cols):
    bx = pl.make_tile_group(
        type=pl.TileType(
            shape=[head_cols, 256], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1
        ),
        addrs=[
            0, 16384, 32768, 49152, 65536, 81920, 98304, 114688, 131072, 147456, 163840, 180224, 229376, 245760,
            262144,
        ],
        depth=15,
        mutex_ids=None,
    )
    return bx


def _e4m3(value):
    magnitude = pl.simt.abs(value)
    bits = pl.simt.bitcast(magnitude, pl.DT_INT32)
    if magnitude >= 0.015625:
        rounded = (bits + 524287 + ((bits >> 20) & 1)) >> 20
        code = pl.simt.cast(rounded - 960, pl.DT_INT32)
    else:
        code = pl.simt.cast(pl.simt.rint(magnitude * 512.0), pl.DT_INT32)
    sign = (pl.simt.bitcast(value, pl.DT_UINT32) >> 24) & 128
    return pl.simt.cast(code | pl.simt.cast(sign, pl.DT_INT32), pl.DT_UINT8)


@pl.vector_function(mode="simt", max_threads=256)
def _quant_fp8(source, payload, scales):
    lane = pl.simt.linear_thread_idx()
    # The four stripes are independent; interleaving them overlaps the
    # dependent scalar instructions of each stripe in the SIMT pipeline.
    value0 = pl.simt.cast(source[0, lane], pl.DT_FP32)
    value1 = pl.simt.cast(source[0, 256 + lane], pl.DT_FP32)
    value2 = pl.simt.cast(source[0, 512 + lane], pl.DT_FP32)
    value3 = pl.simt.cast(source[0, 768 + lane], pl.DT_FP32)
    maximum0 = pl.simt.warp_reduce_max(pl.simt.abs(value0))
    maximum1 = pl.simt.warp_reduce_max(pl.simt.abs(value1))
    maximum2 = pl.simt.warp_reduce_max(pl.simt.abs(value2))
    maximum3 = pl.simt.warp_reduce_max(pl.simt.abs(value3))
    ratio0 = pl.simt.max(maximum0, 0.0001) * (1.0 / 448.0)
    ratio1 = pl.simt.max(maximum1, 0.0001) * (1.0 / 448.0)
    ratio2 = pl.simt.max(maximum2, 0.0001) * (1.0 / 448.0)
    ratio3 = pl.simt.max(maximum3, 0.0001) * (1.0 / 448.0)
    exponent0 = (pl.simt.bitcast(ratio0, pl.DT_INT32) + 8388607) >> 23
    exponent1 = (pl.simt.bitcast(ratio1, pl.DT_INT32) + 8388607) >> 23
    exponent2 = (pl.simt.bitcast(ratio2, pl.DT_INT32) + 8388607) >> 23
    exponent3 = (pl.simt.bitcast(ratio3, pl.DT_INT32) + 8388607) >> 23
    scale0 = pl.simt.bitcast(pl.simt.cast(exponent0 << 23, pl.DT_INT32), pl.DT_FP32)
    scale1 = pl.simt.bitcast(pl.simt.cast(exponent1 << 23, pl.DT_INT32), pl.DT_FP32)
    scale2 = pl.simt.bitcast(pl.simt.cast(exponent2 << 23, pl.DT_INT32), pl.DT_FP32)
    scale3 = pl.simt.bitcast(pl.simt.cast(exponent3 << 23, pl.DT_INT32), pl.DT_FP32)
    payload[0, lane] = _e4m3(value0 / scale0)
    payload[0, 256 + lane] = _e4m3(value1 / scale1)
    payload[0, 512 + lane] = _e4m3(value2 / scale2)
    payload[0, 768 + lane] = _e4m3(value3 / scale3)
    if lane % 32 == 0:
        scales[0, lane // 32] = pl.simt.cast(exponent0, pl.DT_UINT8)
        scales[0, 8 + lane // 32] = pl.simt.cast(exponent1, pl.DT_UINT8)
        scales[0, 16 + lane // 32] = pl.simt.cast(exponent2, pl.DT_UINT8)
        scales[0, 24 + lane // 32] = pl.simt.cast(exponent3, pl.DT_UINT8)


@pl.vector_function
def _quantize_input_vf(source, payload, exponent_words, scales):
    lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    half = vf.update_mask(32, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    high_half = vf.ge(lane, 32, lanes)
    swap = vf.bit_cast(
        vf.and_(vf.adds(lane, 32, lanes), vf.full(63, lanes, dtype=pl.DT_INT32), lanes), dtype=pl.DT_UINT32
    )
    first = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    zero = vf.full(0, first, dtype=pl.DT_INT32)
    magnitude_max = zero
    for pair in pl.range(16):
        offset = pair * 64
        bf16 = vf.load_align(source, offset, dist=pl.LoadDist.UNPK)
        value = vf.astype(bf16, lanes, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        magnitude = vf.abs(value, lanes)
        magnitude_bits = vf.bit_cast(magnitude, dtype=pl.DT_INT32)
        magnitude_max = vf.max(magnitude_max, magnitude_bits, first)
        low = vf.full(vf.reduce_max(magnitude, half), lanes, pos=pl.DuplicatePos.LOWEST)
        high = vf.full(vf.reduce_max(vf.gather(magnitude, swap), half), lanes, pos=pl.DuplicatePos.LOWEST)
        maximum = vf.select(high, low, high_half)
        ratio = vf.muls(vf.maxs(maximum, 0.0001, lanes), 0.002232142857142857, lanes)
        exp = vf.shift_right(vf.adds(vf.bit_cast(ratio, dtype=pl.DT_INT32), 8388607, lanes), 23, lanes)
        reciprocal_bits = vf.shift_left(vf.adds(vf.neg(exp, lanes), 254, lanes), 23, lanes)
        scaled = vf.mul(value, vf.bit_cast(reciprocal_bits, dtype=pl.DT_FP32), lanes)
        quantized = vf.astype(
            scaled, lanes, dtype=pl.DT_FP8E4M3FN, layout=pl.CastLayout.ZERO, round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.ON,
        )
        vf.store_align(payload, vf.bit_cast(quantized, dtype=pl.DT_INT32), first, offset, dist=pl.StoreDist.PACK4)
        vf.store_align(exponent_words, exp, first, pair * 2, dist=pl.StoreDist.FIRST_ELEMENT)
        vf.store_align(exponent_words, vf.gather(exp, swap), first, pair * 2 + 1, dist=pl.StoreDist.FIRST_ELEMENT)
    found_special = vf.reduce_max(magnitude_max, first)
    vf.store_align(exponent_words, found_special, first, 63, dist=pl.StoreDist.FIRST_ELEMENT)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    vf.store_align(scales, vf.load_align(exponent_words, 0), half, 0, dist=pl.StoreDist.PACK4)


def _rms_group(qa, lane, low, high):
    a0 = pl.simt.cast(qa[0, 0 + lane], pl.DT_FP32)
    b0 = pl.simt.cast(qa[0, 32 + lane], pl.DT_FP32)
    a1 = pl.simt.cast(qa[0, 64 + lane], pl.DT_FP32)
    b1 = pl.simt.cast(qa[0, 96 + lane], pl.DT_FP32)
    a2 = pl.simt.cast(qa[0, 128 + lane], pl.DT_FP32)
    b2 = pl.simt.cast(qa[0, 160 + lane], pl.DT_FP32)
    a3 = pl.simt.cast(qa[0, 192 + lane], pl.DT_FP32)
    b3 = pl.simt.cast(qa[0, 224 + lane], pl.DT_FP32)
    low = low + a0 * a0
    high = high + b0 * b0
    low = low + a1 * a1
    high = high + b1 * b1
    low = low + a2 * a2
    high = high + b2 * b2
    low = low + a3 * a3
    high = high + b3 * b3
    return low, high


def _inverse_rms_tile(qa, lane, dim, eps):
    # dim == 1280: 20 parts of 64 columns, unrolled 4 parts per group so that 8 independent
    # UB reads are in flight per step. Accumulation order per lane is unchanged.
    low = 0.0
    high = 0.0
    low, high = _rms_group(qa, 0 + lane, low, high)
    low, high = _rms_group(qa, 256 + lane, low, high)
    low, high = _rms_group(qa, 512 + lane, low, high)
    low, high = _rms_group(qa, 768 + lane, low, high)
    low, high = _rms_group(qa, 1024 + lane, low, high)
    total = pl.simt.warp_reduce_add(low + high)
    inv = pl.simt.sqrt(1.0 / (total * (1.0 / pl.simt.cast(dim, pl.DT_FP32)) + eps))
    return inv


def _store_normalized(q_value, gamma_value, inv, lane, column, qr, payload, scales):
    rounded = pl.simt.cast(q_value * inv * gamma_value, pl.DT_BF16)
    qr[0, column] = rounded
    value = pl.simt.cast(rounded, pl.DT_FP32)
    maximum = pl.simt.warp_reduce_max(pl.simt.abs(value))
    ratio = pl.simt.max(maximum, 0.0001) * (1.0 / 448.0)
    exponent = (pl.simt.bitcast(ratio, pl.DT_INT32) + 8388607) >> 23
    scale = pl.simt.bitcast(pl.simt.cast(exponent << 23, pl.DT_INT32), pl.DT_FP32)
    payload[0, column] = _e4m3(value / scale)
    if lane == 0:
        scales[0, (column) // 32] = pl.simt.cast(exponent, pl.DT_UINT8)


@pl.vector_function(mode="simt", max_threads=256)
def _normalize(qa, gamma, qr, payload, scales, eps):
    tid = pl.simt.linear_thread_idx()
    lane = tid % 32
    inv = _inverse_rms_tile(qa, lane, 1280, eps)
    q0 = pl.simt.cast(qa[0, 0 + tid], pl.DT_FP32)
    g0 = pl.simt.cast(gamma[0, 0 + tid], pl.DT_FP32)
    q1 = pl.simt.cast(qa[0, 256 + tid], pl.DT_FP32)
    g1 = pl.simt.cast(gamma[0, 256 + tid], pl.DT_FP32)
    q2 = pl.simt.cast(qa[0, 512 + tid], pl.DT_FP32)
    g2 = pl.simt.cast(gamma[0, 512 + tid], pl.DT_FP32)
    q3 = pl.simt.cast(qa[0, 768 + tid], pl.DT_FP32)
    g3 = pl.simt.cast(gamma[0, 768 + tid], pl.DT_FP32)
    q4 = pl.simt.cast(qa[0, 1024 + tid], pl.DT_FP32)
    g4 = pl.simt.cast(gamma[0, 1024 + tid], pl.DT_FP32)
    _store_normalized(q0, g0, inv, lane, 0 + tid, qr, payload, scales)
    _store_normalized(q1, g1, inv, lane, 256 + tid, qr, payload, scales)
    _store_normalized(q2, g2, inv, lane, 512 + tid, qr, payload, scales)
    _store_normalized(q3, g3, inv, lane, 768 + tid, qr, payload, scales)
    _store_normalized(q4, g4, inv, lane, 1024 + tid, qr, payload, scales)


@pl.vector_function(mode="simt", max_threads=64)
def _export_norm_scales(scales, result):
    lane = pl.simt.linear_thread_idx()
    if lane < 40:
        result[lane] = scales[0, lane]


def _fp4(value):
    # E2M1 uses one fraction bit. Round the normalized FP32 fraction
    # to nearest even and keep the original sign rule for signed zeros.
    mag = pl.simt.abs(value)
    delta = pl.simt.bitcast(mag, pl.DT_INT32) - 1065353216
    code = 2 + ((delta + 2097151 + ((delta >> 22) & 1)) >> 22)
    if mag < 1.0:
        code = 0
        if mag > 0.25:
            code = 1
        if mag >= 0.75:
            code = 2
    if mag > 5.0:
        code = 7
    if mag != mag:
        code = 0
    if value < 0.0:
        code = code + 8
    return code


def _rotate_heads(values, rope, dim, head):
    # The four head parts are independent; their instruction streams are
    # interleaved so that the SIMT pipeline overlaps their latencies.
    val0 = pl.simt.cast(values[0, head * 128 + dim], pl.DT_FP32)
    val1 = pl.simt.cast(values[0, (head + 2) * 128 + dim], pl.DT_FP32)
    val2 = pl.simt.cast(values[0, (head + 4) * 128 + dim], pl.DT_FP32)
    val3 = pl.simt.cast(values[0, (head + 6) * 128 + dim], pl.DT_FP32)
    other0 = pl.simt.warp_shfl_xor(val0, 1)
    other1 = pl.simt.warp_shfl_xor(val1, 1)
    other2 = pl.simt.warp_shfl_xor(val2, 1)
    other3 = pl.simt.warp_shfl_xor(val3, 1)
    if dim >= 64:
        pair = (dim - 64) // 2
        cosine = rope[0, pair * 2]
        sine = rope[0, pair * 2 + 1]
        if dim % 2 == 0:
            val0 = val0 * cosine - other0 * sine
            val1 = val1 * cosine - other1 * sine
            val2 = val2 * cosine - other2 * sine
            val3 = val3 * cosine - other3 * sine
        else:
            val0 = other0 * sine + val0 * cosine
            val1 = other1 * sine + val1 * cosine
            val2 = other2 * sine + val2 * cosine
            val3 = other3 * sine + val3 * cosine
    return val0, val1, val2, val3


@pl.vector_function(mode="simt", max_threads=256)
def _pack_query(values, rope, payload, scales):
    lane = pl.simt.linear_thread_idx()
    dim = lane % 128
    head = lane // 128
    val0, val1, val2, val3 = _rotate_heads(values, rope, dim, head)
    val0 = pl.simt.cast(pl.simt.cast(val0, pl.DT_BF16), pl.DT_FP32)
    val1 = pl.simt.cast(pl.simt.cast(val1, pl.DT_BF16), pl.DT_FP32)
    val2 = pl.simt.cast(pl.simt.cast(val2, pl.DT_BF16), pl.DT_FP32)
    val3 = pl.simt.cast(pl.simt.cast(val3, pl.DT_BF16), pl.DT_FP32)
    maximum0 = pl.simt.warp_reduce_max(pl.simt.abs(val0))
    maximum1 = pl.simt.warp_reduce_max(pl.simt.abs(val1))
    maximum2 = pl.simt.warp_reduce_max(pl.simt.abs(val2))
    maximum3 = pl.simt.warp_reduce_max(pl.simt.abs(val3))
    ratio0 = pl.simt.max(maximum0, 7.052966104933725e-38) * (1.0 / 6.0)
    ratio1 = pl.simt.max(maximum1, 7.052966104933725e-38) * (1.0 / 6.0)
    ratio2 = pl.simt.max(maximum2, 7.052966104933725e-38) * (1.0 / 6.0)
    ratio3 = pl.simt.max(maximum3, 7.052966104933725e-38) * (1.0 / 6.0)
    exponent0 = (pl.simt.bitcast(ratio0, pl.DT_INT32) + 8388607) >> 23
    exponent1 = (pl.simt.bitcast(ratio1, pl.DT_INT32) + 8388607) >> 23
    exponent2 = (pl.simt.bitcast(ratio2, pl.DT_INT32) + 8388607) >> 23
    exponent3 = (pl.simt.bitcast(ratio3, pl.DT_INT32) + 8388607) >> 23
    scale0 = pl.simt.bitcast(pl.simt.cast(exponent0 << 23, pl.DT_INT32), pl.DT_FP32)
    scale1 = pl.simt.bitcast(pl.simt.cast(exponent1 << 23, pl.DT_INT32), pl.DT_FP32)
    scale2 = pl.simt.bitcast(pl.simt.cast(exponent2 << 23, pl.DT_INT32), pl.DT_FP32)
    scale3 = pl.simt.bitcast(pl.simt.cast(exponent3 << 23, pl.DT_INT32), pl.DT_FP32)
    code0 = pl.simt.cast(_fp4(val0 / scale0), pl.DT_INT32)
    code1 = pl.simt.cast(_fp4(val1 / scale1), pl.DT_INT32)
    code2 = pl.simt.cast(_fp4(val2 / scale2), pl.DT_INT32)
    code3 = pl.simt.cast(_fp4(val3 / scale3), pl.DT_INT32)
    odd0 = pl.simt.warp_shfl_xor(code0, 1)
    odd1 = pl.simt.warp_shfl_xor(code1, 1)
    odd2 = pl.simt.warp_shfl_xor(code2, 1)
    odd3 = pl.simt.warp_shfl_xor(code3, 1)
    if dim % 2 == 0:
        payload[0, head * 64 + dim // 2] = pl.simt.cast(code0 + 16 * odd0, pl.DT_UINT8)
        payload[0, (head + 2) * 64 + dim // 2] = pl.simt.cast(code1 + 16 * odd1, pl.DT_UINT8)
        payload[0, (head + 4) * 64 + dim // 2] = pl.simt.cast(code2 + 16 * odd2, pl.DT_UINT8)
        payload[0, (head + 6) * 64 + dim // 2] = pl.simt.cast(code3 + 16 * odd3, pl.DT_UINT8)
    if dim % 32 == 0:
        scales[0, head * 4 + dim // 32] = pl.simt.cast(exponent0, pl.DT_UINT8)
        scales[0, (head + 2) * 4 + dim // 32] = pl.simt.cast(exponent1, pl.DT_UINT8)
        scales[0, (head + 4) * 4 + dim // 32] = pl.simt.cast(exponent2, pl.DT_UINT8)
        scales[0, (head + 6) * 4 + dim // 32] = pl.simt.cast(exponent3, pl.DT_UINT8)


def _project_a(a, b, sa, sb, out, rows, inner, cols):
    inner_tile = 512 if ProjectionRows == 16 else 320
    mx_groups = inner_tile // 32
    a_l1_addr = 0 if ProjectionRows == 16 else [327680, 393216]
    a_l0_addr = 0 if ProjectionRows == 16 else [0, 32768]
    ax = _l1_fp8_tiles(ProjectionRows, inner_tile, a_l1_addr, 2)
    bx = _l1_fp8_tiles(inner_tile, 64, 65536 if ProjectionRows == 16 else [225280, 245760], 2)
    asx = _l1_scale_zz_tiles(ProjectionRows, mx_groups, [196608, 200704], 2)
    bsx = _l1_scale_nn_tiles(mx_groups, 64, [212992, 217088], 2)
    la = _l0a_fp8_tiles(ProjectionRows, inner_tile, a_l0_addr, 2)
    lb = _l0b_fp8_tiles(inner_tile, 64, 0 if ProjectionRows == 16 else [0, 32768], 2)
    pa = _l0a_scale_tiles(
        ProjectionRows, mx_groups, [0, ProjectionRows * mx_groups * 2] if ProjectionRows == 16 else [0, 2048], 2
    )
    pb = _l0b_scale_tiles(mx_groups, 64, [0, mx_groups * 128] if ProjectionRows == 16 else [0, 2048], 2)
    acc = _acc_fp32_tiles(ProjectionRows, 64, 0, 1)
    core = pl.get_block_idx() // pl.get_subblock_num()
    for task in pl.range(core, ((rows + ProjectionRows - 1) // ProjectionRows) * (cols // 64), pl.get_block_num()):
        row = task // (cols // 64) * ProjectionRows
        col = task % (cols // 64) * 64
        live = pl.min(rows - row, ProjectionRows)
        c = acc.current()
        for start in pl.range(0, inner, inner_tile):
            left = ax.next()
            right = bx.next()
            a_scale = asx.next()
            b_scale = bsx.next()
            pl.set_validshape(left, [live, inner_tile])
            pl.set_validshape(a_scale, [live, mx_groups])
            pl.load(left, a, [row, start])
            pl.load(a_scale, sa, [row, start // 64, 0], order=[0, 1])
            pl.load(right, b, [start, col])
            pl.load(b_scale, sb, [start // 64, col, 0], order=[0, 1])
            if start == 0:
                pl.gemm_mx(
                    c, left, right, a_scale, b_scale, l0a=la, l0b=lb, scale_a=pa, scale_b=pb, trans_b=False, init=True
                )
            else:
                pl.gemm_mx(
                    c, left, right, a_scale, b_scale, l0a=la, l0b=lb, scale_a=pa, scale_b=pb, trans_b=False, init=False
                )
        pl.set_validshape(c, [live, 64])
        pl.store(out, c, [row, col])


def _project_b(a, b, sa, sb, out, rows, inner, cols, streaming):
    head_cols = 128 if streaming or ProjectionRows == 16 else 64
    ax = _l1_fp8_tiles(ProjectionRows, 256, [327680, 393216], 2)
    bx = _l1_fp8_tiles(head_cols, 256, 65536, 2)
    asx = _l1_scale_zz_tiles(ProjectionRows, 8, [196608, 200704], 2)
    bsx = _l1_scale_nn_tiles(8, head_cols, [212992, 217088], 2)
    la = _l0a_fp8_tiles(ProjectionRows, 256, [0, 32768], 2)
    lb = _l0b_fp8_tiles(256, head_cols, [0, 32768], 2)
    pa = _l0a_scale_tiles(ProjectionRows, 8, [0, 2048], 2)
    pb = _l0b_scale_tiles(8, head_cols, [0, 2048], 2)
    acc = _acc_fp32_tiles(ProjectionRows, head_cols, 65536 if streaming else 0, 1)
    transposed = pl.reinterpret(bx, shape=[256, head_cols], layout=pl.ZN)
    core = pl.get_block_idx() // pl.get_subblock_num()
    for task in pl.range(
        core, ((rows + ProjectionRows - 1) // ProjectionRows) * (cols // head_cols), pl.get_block_num()
    ):
        row = task // (cols // head_cols) * ProjectionRows
        col = task % (cols // head_cols) * head_cols
        live = pl.min(rows - row, ProjectionRows)
        c = acc.current()
        for start in pl.range(0, inner, 256):
            left = ax.next()
            right = bx.next()
            a_scale = asx.next()
            b_scale = bsx.next()
            pl.set_validshape(left, [live, 256])
            pl.set_validshape(a_scale, [live, 8])
            pl.load(left, a, [row, start])
            pl.load(a_scale, sa, [row, start // 64, 0], order=[0, 1])
            if streaming:
                pl.load(right, b, [col, start], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
                pl.load(b_scale, sb, [col, start // 64, 0], order=[1, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            else:
                pl.load(right, b, [col, start])
                pl.load(b_scale, sb, [col, start // 64, 0], order=[1, 0])
            if start == 0:
                pl.gemm_mx(
                    c, left, transposed.current(), a_scale, b_scale, l0a=la, l0b=lb, scale_a=pa, scale_b=pb,
                    trans_b=False, init=True,
                )
            else:
                pl.gemm_mx(
                    c, left, transposed.current(), a_scale, b_scale, l0a=la, l0b=lb, scale_a=pa, scale_b=pb,
                    trans_b=False, init=False,
                )
        pl.set_validshape(c, [live, head_cols])
        pl.store(out, c, [row, col])


def _project_b_resident(a, b, sa, sb, out, rows, inner, cols, transpose_weight):
    head_cols = 64
    ax = _l1_fp8_tiles(ProjectionRows, 256, [327680, 393216], 2)
    bx = _wqb_weight_tiles(head_cols)
    asx = _l1_scale_zz_tiles(ProjectionRows, 8, [196608, 200704], 2)
    bsx = pl.make_tile_group(
        type=pl.TileType(
            shape=[8, head_cols], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.NN, compact=1
        ),
        addrs=[458752 + i * 1024 for i in range(15)],
        depth=15,
        mutex_ids=None,
    )
    la = _l0a_fp8_tiles(ProjectionRows, 256, [0, 32768], 2)
    lb = _l0b_fp8_tiles(256, head_cols, [0, 32768], 2)
    pa = _l0a_scale_tiles(ProjectionRows, 8, [0, 2048], 2)
    pb = _l0b_scale_tiles(8, head_cols, [0, 2048], 2)
    acc = _acc_fp32_tiles(ProjectionRows, head_cols, [65536, 131072, 196608], 3)
    transposed = pl.reinterpret(bx, shape=[256, head_cols], layout=pl.ZN)
    core = pl.get_block_idx() // pl.get_subblock_num()
    # Every AIC computes two tiles. With 28 AICs the first eight
    # compute a third tile. Each accumulator sees the five K blocks in order.
    for task in pl.range(core, 64, RequestCores):
        col = task * 64
        for block in pl.range(5):
            slot = task // RequestCores * 5 + block
            pl.load(bx[slot], b, [col, block * 256], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(bsx[slot], sb, [col, block * 4, 0], order=[1, 0], l2_cache_mode=pl.TLoadL2Hint.NormalLastVictim)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    for block in pl.range(5):
        left = ax.next()
        a_scale = asx.next()
        pl.load(left, a, [0, block * 256])
        pl.load(a_scale, sa, [0, block * 4, 0], order=[0, 1])
        _accumulate_head(acc[0], left, transposed[block], a_scale, bsx[block], la, lb, pa, pb, block)
        _accumulate_head(acc[1], left, transposed[block + 5], a_scale, bsx[block + 5], la, lb, pa, pb, block)
        if core < 64 - 2 * RequestCores:
            _accumulate_head(acc[2], left, transposed[block + 10], a_scale, bsx[block + 10], la, lb, pa, pb, block)
    pl.store(out, acc[0], [0, core * 64])
    pl.store(out, acc[1], [0, (core + RequestCores) * 64])
    if core < 64 - 2 * RequestCores:
        pl.store(out, acc[2], [0, (core + 2 * RequestCores) * 64])
    pl.system.bar_all()


def _head_projection(a, b, out, rows):
    ax = pl.make_tile_group(
        type=pl.TileType(shape=[16, 1024], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1),
        addrs=0, depth=2, mutex_ids="auto",
    )
    bx = pl.make_tile_group(
        type=pl.TileType(shape=[16, 1024], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1),
        addrs=65536, depth=2, mutex_ids="auto",
    )
    la = pl.make_tile_group(
        type=pl.TileType(
            shape=[16, 1024], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ, compact=1
        ),
        addrs=0,
        depth=2,
        mutex_ids="auto",
    )
    lb = pl.make_tile_group(
        type=pl.TileType(
            shape=[1024, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN, compact=1
        ),
        addrs=0,
        depth=2,
        mutex_ids="auto",
    )
    acc = _acc_fp32_tiles(16, 16, 0, 1)

    transposed = pl.reinterpret(bx, shape=[1024, 16], layout=pl.ZN)
    core = pl.get_block_idx() // pl.get_subblock_num()
    for tile in pl.range(pl.get_block_num() - 1 - core, ((rows + 15) // 16) * 2, pl.get_block_num()):
        row = tile // 2 * 16
        col = tile % 2 * 16
        live = pl.min(rows - row, 16)
        c = acc.current()
        for start in pl.range(0, 5120, 1024):
            left = ax.next()
            right = bx.next()
            pl.set_validshape(left, [live, 1024])
            pl.load(left, a, [row, start])
            pl.load(right, b, [col, start])
            if start == 0:
                pl.gemm(c, left, transposed.current(), l0a=la, l0b=lb, trans_b=False, init=True)
            else:
                pl.gemm(c, left, transposed.current(), l0a=la, l0b=lb, trans_b=False, init=False)
        pl.set_validshape(c, [live, 16])
        pl.store(out, c, [row, col])


def _project_a_block(a, sa, block, left_tiles, right_tiles, local, c):
    left = left_tiles.ax.next()
    a_scale = left_tiles.asx.next()
    pl.load(left, a, [0, block * 320])
    pl.load(a_scale, sa, [0, block * 5, 0], order=[0, 1])
    if block == 0:
        pl.gemm_mx(
            c, left, right_tiles.bx[block], a_scale, right_tiles.bsx[block], l0a=local.la, l0b=local.lb,
            scale_a=local.pa, scale_b=local.pb, trans_b=False, init=True,
        )
    else:
        pl.gemm_mx(
            c, left, right_tiles.bx[block], a_scale, right_tiles.bsx[block], l0a=local.la, l0b=local.lb,
            scale_a=local.pa, scale_b=local.pb, trans_b=False, init=False,
        )


def _wa96_compute(a, b, sa, sb, out, col, bx, bsx):
    inner_tile = 320
    mx_groups = inner_tile // 32
    a_l1_addr = [327680, 393216]
    a_l0_addr = 0 if ProjectionRows == 16 else [0, 32768]
    ax = _l1_fp8_tiles(ProjectionRows, inner_tile, a_l1_addr, 2)
    asx = _l1_scale_zz_tiles(ProjectionRows, mx_groups, [196608, 200704], 2)
    la = _l0a_fp8_tiles(ProjectionRows, inner_tile, a_l0_addr, 2)
    lb = _l0b_fp8_tiles(inner_tile, 96, 0 if ProjectionRows == 16 else [0, 32768], 2)
    pa = _l0a_scale_tiles(
        ProjectionRows, mx_groups, [0, ProjectionRows * mx_groups * 2] if ProjectionRows == 16 else [0, 2048], 2
    )
    pb = _l0b_scale_tiles(mx_groups, 96, [0, mx_groups * 128] if ProjectionRows == 16 else [0, 2048], 2)
    acc = _acc_fp32_tiles(ProjectionRows, 96, 65536, 1)
    c = acc.current()
    for block in pl.range(14):
        _project_a_block(
            a, sa, block, pl.make_tuple(ax=ax, asx=asx), pl.make_tuple(bx=bx, bsx=bsx),
            pl.make_tuple(la=la, lb=lb, pa=pa, pb=pb), c,
        )
        if block == 7:
            # Refill the first two of the 14 resident slots after the L0B
            # loads have consumed them. Keep all 16 MMA blocks in K order.
            pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=6)
            pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=6)
            for refill in pl.range(2):
                pl.load(bx[refill], b, [(refill + 14) * 320, col], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
                pl.load(
                    bsx[refill], sb, [(refill + 14) * 5, col, 0], order=[0, 1],
                    l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
                )
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=6)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=6)
    for tail_idx in pl.range(2):
        tail_left = ax.next()
        tail_scale = asx.next()
        pl.load(tail_left, a, [0, (tail_idx + 14) * 320])
        pl.load(tail_scale, sa, [0, (tail_idx + 14) * 5, 0], order=[0, 1])
        pl.gemm_mx(
            c, tail_left, bx[tail_idx], tail_scale, bsx[tail_idx], l0a=la, l0b=lb, scale_a=pa, scale_b=pb,
            trans_b=False, init=False,
        )
    pl.store(out, c, [0, col])


def _wa64_compute(a, sa, out, col, bx, bsx):
    inner_tile = 320
    mx_groups = inner_tile // 32
    a_l1_addr = [327680, 393216]
    a_l0_addr = 0 if ProjectionRows == 16 else [0, 32768]
    ax = _l1_fp8_tiles(ProjectionRows, inner_tile, a_l1_addr, 2)
    asx = _l1_scale_zz_tiles(ProjectionRows, mx_groups, [196608, 200704], 2)
    la = _l0a_fp8_tiles(ProjectionRows, inner_tile, a_l0_addr, 2)
    lb = _l0b_fp8_tiles(inner_tile, 64, 0 if ProjectionRows == 16 else [0, 32768], 2)
    pa = _l0a_scale_tiles(
        ProjectionRows, mx_groups, [0, ProjectionRows * mx_groups * 2] if ProjectionRows == 16 else [0, 2048], 2
    )
    pb = _l0b_scale_tiles(mx_groups, 64, [0, mx_groups * 128] if ProjectionRows == 16 else [0, 2048], 2)
    acc = _acc_fp32_tiles(ProjectionRows, 64, 0, 1)
    c = acc.current()
    for block in pl.range(16):
        _project_a_block(
            a, sa, block, pl.make_tuple(ax=ax, asx=asx), pl.make_tuple(bx=bx, bsx=bsx),
            pl.make_tuple(la=la, lb=lb, pa=pa, pb=pb), c,
        )
    pl.store(out, c, [0, col])


def _project_a_wide(a, b, sa, sb, out, rows, x_bf, ww, raw):
    # On the 32-AIC grid, workers 0..11 cover [0,1152), workers 12..13
    # cover [1152,1280), and workers 20..31 compute the Head projection.
    # AICs own independent L1 memory, so the two WQA layouts may overlap.
    inner_tile = 320
    mx_groups = 10
    wide_bx = pl.make_tile_group(
        type=pl.TileType(
            shape=[inner_tile, 96], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1
        ),
        addrs=[0, 30720, 61440, 92160, 122880, 153600, 204800, 235520, 266240, 296960, 360448, 425984, 456704, 487424],
        depth=14,
        mutex_ids=None,
    )
    wide_bsx = pl.make_tile_group(
        type=pl.TileType(
            shape=[mx_groups, 96], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.NN, compact=1
        ),
        addrs=[
            184320, 185856, 187392, 188928, 190464, 192000, 193536, 195072, 202240, 358400, 518144, 519680, 521216,
            522752,
        ],
        depth=14,
        mutex_ids=None,
    )
    bx = _wqa_weight_tiles(inner_tile)
    bsx = _wqa_scale_tiles(mx_groups)
    core = pl.get_block_idx() // pl.get_subblock_num()
    if core < 12:
        for block in pl.range(14):
            pl.load(wide_bx[block], b, [block * 320, core * 96], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(
                wide_bsx[block], sb, [block * 5, core * 96, 0], order=[0, 1], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
            )
    elif core < 14:
        for block in pl.range(16):
            pl.load(bx[block], b, [block * 320, core * 64 + 384], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(
                bsx[block], sb, [block * 5, core * 64 + 384, 0], order=[0, 1], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
            )
    _head_projection(x_bf, ww, raw, rows)
    pl.system.bar_all()
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    if core < 12:
        _wa96_compute(a, b, sa, sb, out, core * 96, wide_bx, wide_bsx)
    elif core < 14:
        _wa64_compute(a, sa, out, core * 64 + 384, bx, bsx)
    pl.system.bar_all()


def _wa64_scale_resident(a, sa, out, col, bx, bsx):
    inner_tile = 320
    mx_groups = inner_tile // 32
    a_l1_addr = [327680, 393216]
    a_l0_addr = 0 if ProjectionRows == 16 else [0, 32768]
    ax = _l1_fp8_tiles(ProjectionRows, inner_tile, a_l1_addr, 2)
    asx = pl.make_tile_group(
        type=pl.TileType(
            shape=[96, 160], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.ZZ, compact=1
        ),
        addrs=499712,
        depth=1,
        mutex_ids=None,
    )
    la = _l0a_fp8_tiles(ProjectionRows, inner_tile, a_l0_addr, 2)
    lb = _l0b_fp8_tiles(inner_tile, 64, 0 if ProjectionRows == 16 else [0, 32768], 2)
    pa = _l0a_scale_tiles(
        ProjectionRows, mx_groups, [0, ProjectionRows * mx_groups * 2] if ProjectionRows == 16 else [0, 2048], 2
    )
    pb = _l0b_scale_tiles(mx_groups, 64, [0, mx_groups * 128] if ProjectionRows == 16 else [0, 2048], 2)
    acc = _acc_fp32_tiles(ProjectionRows, 64, 0, 1)
    c = acc.current()
    full_scale = asx.current()
    pl.load(full_scale, sa, [0, 0, 0], order=[0, 1])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=6)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=6)
    for block in pl.range(16):
        left = ax.next()
        pl.load(left, a, [0, block * 320])
        a0 = la.next()
        as0 = pa.next()
        b0 = lb.next()
        bs0 = pb.next()
        pl.move(a0, left)
        pl.move(as0, full_scale, [0, block * 10])
        pl.move(b0, bx[block])
        pl.move(bs0, bsx[block])
        if block == 0:
            pl.matmul_mx(c, a0, b0, as0, bs0)
        else:
            pl.matmul_mx_acc(c, c, a0, b0, as0, bs0)
    pl.store(out, c, [0, col])


def _project_a_resident(a, b, sa, sb, out, rows, x_bf, ww, raw):
    inner_tile = 320
    mx_groups = inner_tile // 32
    bx = _wqa_weight_tiles(inner_tile)
    bsx = _wqa_scale_tiles(mx_groups)
    core = pl.get_block_idx() // pl.get_subblock_num()
    if core < 16:
        for block in pl.range(16):
            pl.load(bx[block], b, [block * 320, core * 64], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(bsx[block], sb, [block * 5, core * 64, 0], order=[0, 1], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    _head_projection(x_bf, ww, raw, rows)
    pl.system.bar_all()
    if core >= 16 and core < 20:
        for block in pl.range(16):
            pl.load(bx[block], b, [block * 320, core * 64], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(bsx[block], sb, [block * 5, core * 64, 0], order=[0, 1], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    if core < 20:
        _wa64_scale_resident(a, sa, out, core * 64, bx, bsx)
    pl.system.bar_all()
