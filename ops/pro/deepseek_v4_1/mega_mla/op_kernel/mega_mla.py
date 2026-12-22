# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""DeepSeek V4.1 Mega MLA PyPTO-Pro operator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

import pypto_pro.language as pl
import torch
import torch_npu
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.platform import get_platform_info
from pypto_pro.runtime.tilingkey import TilingKeyField

# MXFP8 projection and cache writeback
# Mega MLA native projection, adapted from the DS4.1 attn_prologue Pro kernel.
#
# P0 quantizes the BF16 hidden state to MXFP8. A1 projects QA and KV in
# Cube. A2 rounds to BF16 before RMSNorm, quantizes the
# normalized QA, and writes the 544-byte window KV record. QB projects
# queries and applies compact interleaved RoPE and BF16 scaling.
#
# ---------------------------------------------------------------------------
# Frozen geometry / tiling constants
# ---------------------------------------------------------------------------
H = 5120  # hidden size (QA/KV reduction)
R = 1280  # rank size (QA output width / QB reduction)
D = 512  # head size (KV output width / per-head Q width)
DR = 64  # RoPE width (tail)
DR_HALF = DR // 2  # 32

BASE_M = 128  # T-tile height (GEMM M)
ROWS_VEC = BASE_M // 2  # 64 rows per AIV half (DualModeSplitM)
VL = 64  # FP32 lanes per vector register

K0 = 256  # L0 K step (multiple of 64, mandatory for matmul_mx).
# Two 32 KiB slots fill L0A and L0B. The paired scale slots use 4 KiB.
SK0 = K0 // 32  # 8 MX scale groups per K step
NK_A = H // K0  # 20  (QA/KV K steps)
NK_B = R // K0  # 5   (QB K steps)
SQ_ALL_A = H // 32  # 160 (A-scale groups over full H)
SQ_HALF_A = SQ_ALL_A // 2  # Each A1 core consumes only its half of K.
SQ_ALL_B = R // 32  # 40  (A-scale groups over full R)

BN_A = 128  # QA/KV output column block
BN_B = 128  # QB output column block
QA_BLOCKS = R // BN_A  # 10
KV_BLOCKS = D // BN_A  # 4
HEAD_BLOCKS = D // BN_B  # 4 col-blocks per head
NA1 = QA_BLOCKS + KV_BLOCKS  # 14 A1 output col-blocks per tile (QA then KV)

MX_GROUP = 32
E8M0_BIAS = 127
QUANT_EXP_HEADROOM = 8
FP32_EXP_SHIFT = 23
E4M3_MAX = 448.0
INV_RANK = 1.0 / R  # hoisted: scalar float division is illegal inside a VF
INV_HEAD = 1.0 / D
QR_GROUPS = R // MX_GROUP  # 40
QR_PAD = ((R + VL - 1) // VL + 1) * VL  # 1344: pad qa/gamma so the last 32-group's
#                                          64-lane load stays in-tile
KV_VEC = D // VL  # 8 full 64-lane vectors per KV row
KV_QUANT_GROUPS = D // MX_GROUP  # 16 group-32 scales in the KV cache record
KV_RECORD_BYTES = D + 2 * KV_QUANT_GROUPS  # 544: E4M3 payload + BF16 scales
INV_E4M3_MAX = 0.002232142857142857  # 1/448, same literal as kv_compress

T_MAX = BASE_M
DECODE_GRID = 32


class MegaMlaProjectionTilingKey:
    """Specialize the head count and optional shared cache decoding."""

    Heads = TilingKeyField(bits=7, values=[8, 16, 64])
    DecodePool = TilingKeyField(bits=1, values=[0, 1])
    PoolT = TilingKeyField(bits=8, values=list(range(129)))
    PoolW = TilingKeyField(bits=5, values=list(range(17)))
    PoolC = TilingKeyField(bits=5, values=list(range(17)))


@dataclass
class MegaMlaProjectionTiling:
    t: int
    cache_rows: int
    block_size: int
    block_stride: int
    row_stride: int
    ws_rows: int
    norm_eps: float
    pool_pages: int
    pool_page_size: int
    pool_page_stride: int


# Cube publishes finished accumulators on events 0/1. Vector releases
# each slot on 2/3. MIX barriers reserve the high event IDs below.
EV_READY = 0
EV_FREE = 2
_AIC_RESERVED = (11, 12, 13)

# ---------------------------------------------------------------------------
# On-chip address maps (byte offsets).  There is no allocator and overlap is not
# checked, so every map ends in an explicit fit assertion (see _check_constants).
# ---------------------------------------------------------------------------
# A1 uses 2 X slices, 4 weight slices and their MX scales.
L1_A_L1 = 0x00000
L1_SA_L1 = 0x10000
L1_B_NZ = 0x16000
L1_B_NZ2 = 0x26000
L1_SB_L1 = 0x36000

# The A1 barrier releases L1. QB keeps two complete [128, 1280] weight
# tiles, their scales and one [T, 1280] activation with its scales.
L1_QB_WEIGHTS = [0, BN_B * R]
L1_SW_K = 320 * 1024
L1_SW_K2 = 328 * 1024
L1_QR_L1 = 336 * 1024
L1_SQ_K = 496 * 1024
L1_END = L1_SQ_K + BASE_M * SQ_ALL_B
L1_BYTES = 512 * 1024
# L0A (Left, 64 KB) / L0B (Right, 64 KB): [BASE_M,K0] / [K0,BN] e4m3, depth2
# At K0=256 each slot is 32 KB so depth-2 EXACTLY fills the 64 KB L0A/L0B.
L0A_BASE = 0x0000  # slots 0x0000, 0x8000
L0B_BASE = 0x0000  # slots 0x0000, 0x8000
L0_SLOT = BASE_M * K0  # 32 KB
L0_BYTES = 64 * 1024
# L0A_MX / L0B_MX (4 KB each): scale slot address == data slot address >> 4
L0MX_BASE = 0x0000  # slots 0x0000, 0x0800  (== 0x0000>>4, 0x8000>>4)
L0MX_BYTES = 4 * 1024

# A1 and QB share four 64 KiB accumulator slots.
L0C_SLOT_BYTES = BASE_M * BN_A * 4
L0C_A1_SLOTS = [i * L0C_SLOT_BYTES for i in range(4)]
L0C_END = 4 * L0C_SLOT_BYTES
L0C_BYTES = 256 * 1024

# Vector scratch begins after the two Cube handoff slots.
UB_CV0 = 0x00000  # cv_ub slot0 [ROWS_VEC,BN_B] FP32 (32 KB)
UB_CV1 = 0x08000  # cv_ub slot1
UB_QA_ROW = 0x10000  # A2: qa row [1,QR_PAD] FP32
UB_GAMMA_QR = 0x11600  # A2: gamma_qr [1,QR_PAD] FP32
UB_QR_PAYLOAD = 0x12C00  # A2: qr payload [1,R] UINT8
UB_EXP = 0x13200  # A2: exponent scratch [1,VL] INT32
UB_SCALE_U8 = 0x13400  # A2: packed scale bytes [1,VL] UINT8
UB_KV_ROW = 0x13600  # A2: kv row [1,D] FP32
UB_GAMMA_KV = 0x13E00  # A2: gamma_kv [1,D] FP32
UB_KVB = 0x14600  # A2: kv record [1,544] UINT8 (payload + BF16 scales)
UB_COS_ROW = 0x14A00  # A2: cos row [1,DR] FP32
UB_SIN_ROW = 0x14C00  # A2: sin row [1,DR] FP32
UB_Q_BF16_0 = 0x15000  # B-epi: q bf16 out [ROWS_VEC,BN_B] depth2 (0x15000,0x19000)
UB_Q_BF16_1 = 0x19000
UB_COS_UB = 0x1D000  # B-epi: cos [ROWS_VEC,DR] FP32
UB_SIN_UB = 0x21000  # B-epi: sin [ROWS_VEC,DR] FP32
# The second FP32 partial row is staged in UB for the A2 split-K merge.
UB_QA_ROW2 = 0x25000  # A2 merge: qa band-1 row [1,QR_PAD] FP32
UB_KV_ROW2 = 0x26600  # A2 merge: kv band-1 row [1,D] FP32
# P0 activation quantization and optional index compaction.
UB_INPUT = 0x29000
UB_INPUT_PAYLOAD = 0x2BA00
UB_INPUT_EXP = 0x2D000
UB_INPUT_SCALE = 0x2D400
UB_POOL_RAW = 0x31800  # 8 packed window records of 544 bytes
UB_POOL_OUT = UB_POOL_RAW + 8 * KV_RECORD_BYTES  # 8 BF16 rows of width D
PROJ_POOL_MAX_ROWS = 1536
UB_END = 0x35800
UB_BYTES = 216 * 1024


def _check_constant(cond, msg):
    """Import-time hard check (module ``assert`` is stripped under ``python -O``)."""
    if not cond:
        raise RuntimeError(msg)


def _check_memory_map():
    # memory-map fit
    _check_constant(L1_END <= L1_BYTES, f"L1 overflow: {L1_END} > {L1_BYTES}")
    _check_constant(L0C_END <= L0C_BYTES, f"L0C overflow: {L0C_END} > {L0C_BYTES}")
    _check_constant(
        L1_SA_L1 + BASE_M * SQ_HALF_A <= L1_B_NZ
        and L1_B_NZ2 + 2 * L0_SLOT <= L1_SB_L1
        and L1_SB_L1 + SQ_HALF_A * BN_A <= L1_BYTES,
        "A1 scales overlap or exceed L1",
    )
    _check_constant(
        L1_QB_WEIGHTS[1] + BN_B * R <= L1_SW_K
        and L1_SW_K + SQ_ALL_B * BN_B <= L1_SW_K2
        and L1_SW_K2 + SQ_ALL_B * BN_B <= L1_QR_L1
        and L1_QR_L1 + BASE_M * R <= L1_SQ_K,
        "QB weight, activation and scale tiles overlap",
    )
    _check_constant(
        BN_A == BN_B,
        "QB must match the reused A1 accumulator width",
    )
    _check_constant(2 * L0_SLOT <= L0_BYTES, "L0A/L0B depth-2 overflow")
    _check_constant(
        UB_KVB + KV_RECORD_BYTES <= UB_COS_ROW,
        "kv record buffer overflows into cos_row",
    )
    _check_constant(
        KV_RECORD_BYTES == D + 2 * (D // MX_GROUP),
        "KV record must be payload + one BF16 scale per 32 values",
    )
    _check_constant(
        UB_KV_ROW2 + D * 4 <= UB_INPUT
        and UB_INPUT + (H + 64) * 2 <= UB_INPUT_PAYLOAD
        and UB_INPUT_PAYLOAD + H <= UB_INPUT_EXP
        and UB_INPUT_EXP + (SQ_ALL_A + 32) * 4 <= UB_INPUT_SCALE
        and UB_INPUT_SCALE + SQ_ALL_A <= UB_POOL_RAW,
        "hidden input staging overlaps another UB tile",
    )
    _check_constant(UB_POOL_OUT + 8 * D * 2 <= UB_END, "pool staging overflows UB")
    _check_constant(UB_END <= UB_BYTES, f"UB overflow: {UB_END} > {UB_BYTES}")


def _check_constants():
    # event-id reservations
    ids = {EV_READY, EV_READY + 1, EV_FREE, EV_FREE + 1}
    _check_constant(
        not (ids & set(_AIC_RESERVED)),
        f"cross-core event ids {sorted(ids)} hit sync_all(MIX) reserved {_AIC_RESERVED}",
    )
    _check_constant(all(0 <= i <= 15 for i in ids), "event id out of 0..15")
    # MX scale address == data address >> 4
    _check_constant(L0MX_BASE == (L0A_BASE >> 4), "L0A_MX base != L0A base >> 4")
    _check_constant(
        (L0A_BASE + L0_SLOT) >> 4 == L0MX_BASE + (L0_SLOT >> 4),
        "rotating L0A slot does not rotate its MX scale slot at >>4",
    )
    _check_constant(
        L0MX_BASE + 2 * (L0_SLOT >> 4) <= L0MX_BYTES, "L0_MX depth-2 overflow"
    )
    _check_memory_map()
    # geometry sanity
    _check_constant(H % K0 == 0 and R % K0 == 0, "H/R must be multiples of K0")
    _check_constant(NK_A % 2 == 0, "L1 split-K SK=2 needs an even NK_A")
    _check_constant(K0 % 64 == 0, "matmul_mx requires K multiple of 64")
    _check_constant(
        R % MX_GROUP == 0 and D % MX_GROUP == 0, "R/D must be multiples of MX_GROUP"
    )
    _check_constant(D % BN_B == 0 and HEAD_BLOCKS >= 1, "D must be a multiple of BN_B")
    _check_constant(
        QR_PAD % VL == 0 and QR_PAD >= R + VL,
        "QR_PAD must cover the last group over-read",
    )


_check_constants()


# ---------------------------------------------------------------------------
# Round the merged projection once for both RMSNorm passes.
# ---------------------------------------------------------------------------
@pl.vector_function
def merge_projection_vf(left, right, out, count: pl.DT_INT32):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    for chunk in pl.range(count // 64):
        a = vf.load_align(left, chunk * 64)
        b = vf.load_align(right, chunk * 64)
        total = vf.add(a, b, mask)
        if count == D:
            # TwoSum recovers the rounding error of the FP32 split-K addition.
            # At BF16 midpoints preserve its direction before the cache write.
            part_b = vf.sub(total, a, mask)
            delta_a = vf.sub(a, vf.sub(total, part_b, mask), mask)
            delta_b = vf.sub(b, part_b, mask)
            error = vf.add(delta_a, delta_b, mask)
            bits = vf.bit_cast(total, dtype=pl.DT_INT32)
            low = vf.and_(bits, vf.full(0xFFFF, mask, dtype=pl.DT_INT32), mask)
            signs = vf.xor(bits, vf.bit_cast(error, dtype=pl.DT_INT32), mask)
            neighbor = vf.select(
                vf.adds(bits, -1, mask), vf.adds(bits, 1, mask), vf.lt(signs, 0, mask)
            )
            corrected = vf.select(neighbor, bits, vf.ne(error, 0.0, mask))
            bits = vf.select(corrected, bits, vf.eq(low, 0x8000, mask))
            total = vf.bit_cast(bits, dtype=pl.DT_FP32)
        reduced = vf.astype(
            total,
            mask,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        rounded = vf.astype(reduced, mask, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        vf.store_align(out, rounded, mask, chunk * 64)


@pl.vector_function
def _store_mx_group(value, payload_tile, exp_tile, group: pl.DT_INT64, mask, zero):
    """Quantize 32 lanes to E4M3 and write their shared E8M0 exponent."""
    maximum = vf.reduce_max(vf.abs(value, mask), mask)
    amax = vf.full(maximum, mask, pos=pl.DuplicatePos.LOWEST)
    bits = vf.bit_cast(amax, dtype=pl.DT_INT32)
    exponent = vf.shift_right(bits, FP32_EXP_SHIFT, mask)
    exponent = vf.adds(exponent, -(E8M0_BIAS + QUANT_EXP_HEADROOM), mask)
    exponent = vf.maxs(exponent, -E8M0_BIAS, mask)
    field = vf.adds(vf.neg(exponent, mask), E8M0_BIAS, mask)
    field = vf.shift_left(field, FP32_EXP_SHIFT, mask)
    reciprocal = vf.bit_cast(field, dtype=pl.DT_FP32)
    scaled = vf.maxs(vf.mul(value, reciprocal, mask), -E4M3_MAX, mask)
    scaled = vf.mins(scaled, E4M3_MAX, mask)
    payload = vf.astype(
        scaled,
        mask,
        dtype=pl.DT_FP8E4M3FN,
        layout=pl.CastLayout.ZERO,
        round_mode=pl.VFRoundMode.CAST_RINT,
        saturate=pl.SaturateMode.ON,
    )
    vf.store_align(
        payload_tile, payload, mask, group * MX_GROUP, dist=pl.StoreDist.PACK4
    )
    biased = vf.adds(exponent, E8M0_BIAS, mask)
    scale = vf.select(biased, zero, vf.ne(bits, zero, mask))
    vf.store_align(exp_tile, scale, mask, group, dist=pl.StoreDist.FIRST_ELEMENT)


@pl.vector_function
def input_mx_vf(bf16, payload, exp_tile, scale_tile, groups: pl.DT_INT64):
    """A hidden-state panel, exact per-32 MX E8M0 quantization."""
    pm = vf.update_mask(32, dtype=pl.DT_FP32)
    zero_i = vf.full(0, pm, dtype=pl.DT_INT32)
    for group in pl.range(groups):
        off = group * 32
        low = vf.load_align(bf16, off, dist=pl.LoadDist.UNPK)
        x = vf.astype(low, pm, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        _store_mx_group(x, payload, exp_tile, group, pm, zero_i)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for part in pl.range(groups // 32):
        values = vf.load_align(exp_tile, part * 32)
        vf.store_align(
            scale_tile,
            values,
            pm,
            part * 32,
            dist=pl.StoreDist.PACK4,
        )


@pl.vector_function
def input_mx_pair_vf(bf16, payload, exp_tile, scale_tile):
    """Quantize two independent MX groups in one 64-lane vector."""
    full = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    lo = vf.update_mask(32, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    hi = vf.ge(lane, 32, full)
    zero = vf.full(0, full, dtype=pl.DT_INT32)
    for pair in pl.range(16):
        off = pair * 64
        source = vf.load_align(bf16, off, dist=pl.LoadDist.UNPK)
        x = vf.astype(source, full, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        mag = vf.abs(x, full)
        a = vf.reduce_max(mag, lo)
        b = vf.reduce_max(mag, hi)
        amax = vf.select(
            vf.full(b, full, pos=pl.DuplicatePos.LOWEST),
            vf.full(a, full, pos=pl.DuplicatePos.LOWEST),
            hi,
        )
        ab = vf.bit_cast(amax, dtype=pl.DT_INT32)
        bits = vf.shift_right(ab, 23, full)
        exponent = vf.maxs(vf.adds(bits, -135, full), -127, full)
        field = vf.shift_left(vf.adds(vf.neg(exponent, full), 127, full), 23, full)
        reciprocal = vf.bit_cast(field, dtype=pl.DT_FP32)
        scaled = vf.mins(
            vf.maxs(vf.mul(x, reciprocal, full), -448.0, full), 448.0, full
        )
        q = vf.astype(
            scaled,
            full,
            dtype=pl.DT_FP8E4M3FN,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.ON,
        )
        vf.store_align(payload, q, full, off, dist=pl.StoreDist.PACK4)
        scale = vf.select(vf.adds(exponent, 127, full), zero, vf.ne(ab, zero, full))
        hi_bits = vf.bit_cast(
            vf.full(b, full, pos=pl.DuplicatePos.LOWEST), dtype=pl.DT_INT32
        )
        hi_e = vf.maxs(
            vf.adds(vf.shift_right(hi_bits, 23, full), -135, full), -127, full
        )
        scale_hi = vf.select(vf.adds(hi_e, 127, full), zero, vf.ne(hi_bits, zero, full))
        vf.store_align(exp_tile, scale, full, pair * 2, dist=pl.StoreDist.FIRST_ELEMENT)
        vf.store_align(
            exp_tile, scale_hi, full, pair * 2 + 1, dist=pl.StoreDist.FIRST_ELEMENT
        )
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    vf.store_align(
        scale_tile, vf.load_align(exp_tile, 0), lo, 0, dist=pl.StoreDist.PACK4
    )


@pl.vector_function
def qr_row_vf(
    qa_tile,
    gamma_tile,
    qr_u8_tile,
    exp_tile,
    scale_tile,
    eps: pl.DT_FP32,
):
    """Normalize a QA row and emit one E8M0 scale per 32 E4M3 values."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    gmask = vf.update_mask(MX_GROUP, dtype=pl.DT_FP32)  # 32 active lanes
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)

    # ---- RMSNorm over R: rstd = 1/sqrt(mean(v^2)+eps) (inline) ----
    acc = vf.full(0.0, preg, dtype=pl.DT_FP32)
    for j in pl.range(R // VL):
        xj = vf.load_align(qa_tile, j * VL)
        sq = vf.mul(xj, xj, preg)
        s = vf.reduce_sum(sq, preg)
        acc = vf.add(acc, s, preg)
    ss = vf.full(acc, preg, pos=pl.DuplicatePos.LOWEST)  # broadcast lane0 -> all
    ms = vf.muls(ss, INV_RANK, preg)
    ms = vf.adds(ms, eps, preg)
    root = vf.sqrt(ms, preg)
    rstd = vf.div(one, root, preg)

    zero_i = vf.full(0, preg, dtype=pl.DT_INT32)
    for g in pl.range(QR_GROUPS):
        off = g * MX_GROUP
        v = vf.load_align(qa_tile, off)
        v = vf.mul(v, rstd, gmask)
        gam = vf.load_align(gamma_tile, off)
        v = vf.mul(v, gam, gmask)  # normed = (qa*rstd)*gamma
        _store_mx_group(v, qr_u8_tile, exp_tile, g, gmask, zero_i)

    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    pack_mask = vf.update_mask(QR_GROUPS, dtype=pl.DT_FP32)  # 40 lanes
    exp_reg = vf.load_align(exp_tile, 0)
    vf.store_align(scale_tile, exp_reg, pack_mask, 0, dist=pl.StoreDist.PACK4)


@pl.vector_function
def _store_rotary_kv(
    kv_tile, gamma_tile, cos_tile, sin_tile, kv_bf16, rstd, preg, even_u, odd_u
):
    """Round the normalized tail to BF16 before interleaved RoPE."""
    m_half = vf.update_mask(DR_HALF, dtype=pl.DT_FP32)  # 32 active lanes
    tail_off = D - DR
    t = vf.load_align(kv_tile, tail_off)  # 64 lanes = tail[0..63]
    gt = vf.load_align(gamma_tile, tail_off)
    even = vf.gather(t, even_u)
    odd = vf.gather(t, odd_u)
    even_g = vf.gather(gt, even_u)
    odd_g = vf.gather(gt, odd_u)
    even = vf.mul(even, rstd, m_half)
    even = vf.mul(even, even_g, m_half)
    even = vf.astype(
        vf.astype(
            even,
            m_half,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        ),
        m_half,
        dtype=pl.DT_FP32,
        layout=pl.CastLayout.ZERO,
    )
    odd = vf.mul(odd, rstd, m_half)
    odd = vf.mul(odd, odd_g, m_half)
    odd = vf.astype(
        vf.astype(
            odd,
            m_half,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        ),
        m_half,
        dtype=pl.DT_FP32,
        layout=pl.CastLayout.ZERO,
    )
    cosine = vf.load_align(cos_tile, 0)
    sine = vf.load_align(sin_tile, 0)
    first = vf.sub(vf.mul(even, cosine, m_half), vf.mul(odd, sine, m_half), m_half)
    second = vf.add(vf.mul(even, sine, m_half), vf.mul(odd, cosine, m_half), m_half)
    il0, _il1 = vf.interleave(first, second)
    fb = vf.astype(
        il0,
        preg,
        dtype=pl.DT_BF16,
        layout=pl.CastLayout.ZERO,
        round_mode=pl.VFRoundMode.CAST_RINT,
    )
    fbu = vf.bit_cast(fb, dtype=pl.DT_UINT32)
    vf.store_align(kv_bf16, fbu, preg, tail_off, dist=pl.StoreDist.PACK)


@pl.vector_function
def kv_row_vf(kv_tile, gamma_tile, cos_tile, sin_tile, kv_bf16, eps: pl.DT_FP32):
    """Normalize one KV row, keeping the reduction order stable for FP8 writeback."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(1.0, preg, dtype=pl.DT_FP32)
    acc = vf.full(0.0, preg, dtype=pl.DT_FP32)
    for j in pl.range(D // VL):
        xj = vf.load_align(kv_tile, j * VL)
        sq = vf.mul(xj, xj, preg)
        acc = vf.add(acc, sq, preg)
    # Reduce once after accumulating the lanes to avoid rounding every chunk.
    sum_squares = vf.reduce_sum(acc, preg)
    ss = vf.full(sum_squares, preg, pos=pl.DuplicatePos.LOWEST)
    ms = vf.muls(ss, INV_HEAD, preg)
    ms = vf.adds(ms, eps, preg)
    root = vf.sqrt(ms, preg)
    rstd = vf.div(one, root, preg)

    # non-tail vectors: columns [0, D-DR)
    for j in pl.range(KV_VEC - 1):
        off = j * VL
        v = vf.load_align(kv_tile, off)
        v = vf.mul(v, rstd, preg)
        gam = vf.load_align(gamma_tile, off)
        v = vf.mul(v, gam, preg)
        b = vf.astype(
            v,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        bu = vf.bit_cast(b, dtype=pl.DT_UINT32)
        vf.store_align(kv_bf16, bu, preg, off, dist=pl.StoreDist.PACK)

    lane = vf.arange(0, dtype=pl.DT_INT32)
    max63 = vf.full(63, preg, dtype=pl.DT_INT32)
    two = vf.shift_left(lane, 1, preg)
    even_idx = vf.min(two, max63, preg)
    even_u = vf.bit_cast(even_idx, dtype=pl.DT_UINT32)
    odd_raw = vf.adds(two, 1, preg)
    odd_idx = vf.min(odd_raw, max63, preg)
    odd_u = vf.bit_cast(odd_idx, dtype=pl.DT_UINT32)
    _store_rotary_kv(
        kv_tile, gamma_tile, cos_tile, sin_tile, kv_bf16, rstd, preg, even_u, odd_u
    )


@pl.vector_function
def kv_compress_row_vf(kv_bf16, kvb_tile, kvb_scale):
    """One BF16 KV row -> kv_compress FP8 E4M3 group-32 record.

    Per group: ``s = round_up_pow2(max(amax,1e-4)/448)`` in FP32;
    ``payload = E4M3(clamp(x/s, ±448))``; scale stored as BF16.  The payload and
    the 16 BF16 scales fill the 544-byte cache record.
    """
    pm32 = vf.update_mask(MX_GROUP, dtype=pl.DT_FP32)
    pm1 = vf.update_mask(1, dtype=pl.DT_FP32)
    emask = vf.full(0x7F800000, pm1, dtype=pl.DT_UINT32)
    mmask = vf.full(0x007FFFFF, pm1, dtype=pl.DT_UINT32)
    increment = vf.full(0x00800000, pm1, dtype=pl.DT_UINT32)
    zero32 = vf.full(0, pm1, dtype=pl.DT_UINT32)
    for g in pl.range(KV_QUANT_GROUPS):
        low = vf.load_align(kv_bf16, g * MX_GROUP, dist=pl.LoadDist.UNPK)
        x32 = vf.astype(low, pm32, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        ax = vf.abs(x32, pm32)
        amax = vf.reduce_max(ax, pm32)
        amax = vf.full(amax, pm32, pos=pl.DuplicatePos.LOWEST)
        unrounded = vf.muls(amax, INV_E4M3_MAX, pm1)
        unrounded = vf.maxs(unrounded, 1.0e-4, pm1)
        raw = vf.bit_cast(unrounded, dtype=pl.DT_UINT32)
        exp = vf.and_(raw, emask, pm1)
        mantissa = vf.and_(raw, mmask, pm1)
        nz = vf.ne(mantissa, 0, pm1)
        inc = vf.select(increment, zero32, nz)
        rounded_exp = vf.add(exp, inc, pm1)
        scale32 = vf.bit_cast(rounded_exp, dtype=pl.DT_FP32)
        scale_broadcast = vf.full(scale32, pm32)
        divided = vf.div(x32, scale_broadcast, pm32)
        bounded = vf.maxs(divided, -E4M3_MAX, pm32)
        bounded = vf.mins(bounded, E4M3_MAX, pm32)
        quantized = vf.astype(
            bounded,
            pm32,
            dtype=pl.DT_FP8E4M3FN,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.ON,
        )
        qbytes = vf.bit_cast(quantized, dtype=pl.DT_UINT8)
        vf.store_align(
            kvb_tile, qbytes, pm32, g * MX_GROUP, dist=pl.StoreDist.PACK4_B32
        )
        sb16 = vf.astype(
            scale32,
            pm1,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.OFF,
        )
        vf.store_align(kvb_scale, sb16, pm1, g, dist=pl.StoreDist.FIRST_ELEMENT_B16)


@pl.vector_function
def _store_scaled_query(q_tile, offset: pl.DT_INT64, rounded, mask):
    """Scale BF16 in FP32 before rounding for the QK matmul."""
    value = vf.astype(rounded, mask, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
    scaled = vf.astype(
        vf.muls(value, 0.04419417382415922, mask),
        mask,
        dtype=pl.DT_BF16,
        layout=pl.CastLayout.ZERO,
        round_mode=pl.VFRoundMode.CAST_RINT,
    )
    payload = vf.bit_cast(scaled, dtype=pl.DT_UINT32)
    vf.store_align(q_tile, payload, mask, offset, dist=pl.StoreDist.PACK)


@pl.vector_function
def q_bf16_vf(cv_tile, q_tile, cos_tile, sin_tile, rows: pl.DT_INT64, rotate: bool):
    """Round and scale both vectors. Only the final vector of a head uses RoPE."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    m_half = vf.update_mask(DR_HALF, dtype=pl.DT_FP32)
    # ---- GPTJ_INTERLEAVED gather indices (clamped to 0..63), inline ----
    lane = vf.arange(0, dtype=pl.DT_INT32)
    max63 = vf.full(63, preg, dtype=pl.DT_INT32)
    two = vf.shift_left(lane, 1, preg)
    even_idx = vf.min(two, max63, preg)
    even_u = vf.bit_cast(even_idx, dtype=pl.DT_UINT32)
    odd_raw = vf.adds(two, 1, preg)
    odd_idx = vf.min(odd_raw, max63, preg)
    odd_u = vf.bit_cast(odd_idx, dtype=pl.DT_UINT32)
    for r in pl.range(rows):
        base = r * BN_B
        # Only the second vector can contain the rotary tail.
        x0 = vf.load_align(cv_tile, base)
        b0 = vf.astype(
            x0,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        _store_scaled_query(q_tile, base, b0, preg)
        x1 = vf.load_align(cv_tile, base + VL)
        b1 = vf.astype(
            x1,
            preg,
            dtype=pl.DT_BF16,
            layout=pl.CastLayout.ZERO,
            round_mode=pl.VFRoundMode.CAST_RINT,
        )
        if rotate:
            t = vf.astype(b1, preg, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
            even = vf.gather(t, even_u)
            odd = vf.gather(t, odd_u)
            cos_row = vf.load_align(cos_tile, r * DR)
            sin_row = vf.load_align(sin_tile, r * DR)
            first = vf.sub(
                vf.mul(even, cos_row, m_half), vf.mul(odd, sin_row, m_half), m_half
            )
            second = vf.add(
                vf.mul(even, sin_row, m_half), vf.mul(odd, cos_row, m_half), m_half
            )
            interleaved, _upper = vf.interleave(first, second)
            b1 = vf.astype(
                interleaved,
                preg,
                dtype=pl.DT_BF16,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
        _store_scaled_query(q_tile, base + VL, b1, preg)


# ---------------------------------------------------------------------------
# QB weight streaming and Cube/Vector handoff.
def _ub_tiles(shape, dtype, addrs, mutex_ids):
    """Declare vector scratch with explicit addresses and synchronization slots."""
    return pl.make_tile_group(
        type=pl.TileType(shape=shape, dtype=dtype, target_memory=pl.MemorySpace.Vec),
        addrs=addrs,
        mutex_ids=mutex_ids,
    )


def _load_qb_tile(nz, scale, weight, descale, col):
    pl.set_validshape(scale, [SQ_ALL_B, BN_B])
    pl.load(scale, descale, [col, 0, 0], order=[1, 0])
    pl.load(nz, weight, [col, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)


def _qb_beat(
    qr_l1,
    sq_k,
    b_zn,
    sw_k,
    l0a,
    l0b,
    scale_a_l0,
    scale_b_l0,
    acc,
    rows_r,
):
    """Consume one resident full-K Wqb tile in five 256-column K steps."""
    for kk in pl.range(NK_B):
        la = l0a.next()
        pl.set_validshape(la, [rows_r, K0])
        pl.move(la, qr_l1.current(), offset=[0, kk * K0])
        lb = l0b.next()
        pl.move(lb, b_zn, offset=[kk * K0, 0])
        sa = scale_a_l0.next()
        pl.move(sa, sq_k.current(), offset=[0, kk * SK0])
        sb = scale_b_l0.next()
        pl.move(sb, sw_k, offset=[kk * SK0, 0])
        if kk == 0:
            pl.matmul_mx(acc, la, lb, sa, sb)
        else:
            pl.matmul_mx_acc(acc, acc, la, lb, sa, sb)
    pl.set_validshape(acc, [rows_r, BN_B])


def _publish_qb(q_acc, cv_ub, beat, rows_r):
    if beat >= 2:
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=EV_FREE + beat % 2)
    slot = cv_ub[beat % 2]
    pl.set_validshape(slot, [rows_r // 2, BN_B])
    pl.move(slot, q_acc[beat % 2], acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
    pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=EV_READY + beat % 2)


def _q_epi_beat(
    cv_ub, q_bf16, q2d, cos_ub, sin_ub, ro, store_rows, rows_vec, col0, beat
):
    """One B-epi beat: consume cv_ub -> (RoPE if tail) BF16 -> store q col-block."""
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=EV_READY + beat % 2)
    slot = cv_ub[beat % 2]
    pl.set_validshape(slot, [rows_vec, BN_B])
    qt = q_bf16[beat % 2]
    pl.set_validshape(qt, [ROWS_VEC, BN_B])
    if col0 % D == D - BN_B:
        q_bf16_vf(slot, qt, cos_ub.current(), sin_ub.current(), store_rows, True)
    else:
        q_bf16_vf(slot, qt, cos_ub.current(), sin_ub.current(), store_rows, False)
    if store_rows > 0:
        pl.set_validshape(qt, [store_rows, BN_B])
        pl.store(q2d, qt, [ro, col0])
    pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=EV_FREE + beat % 2)


def _a1_prefetch(wgt, dsw, b_nz, sb_l1, col, klo):
    scale = sb_l1[0]
    pl.set_validshape(scale, [SQ_HALF_A, BN_A])
    pl.load(scale, dsw, [col, klo * (SK0 // 2), 0], order=[1, 0])
    # Four advances restore the depth-4 slot cursor. The matching b_zn
    # consumer starts at the original slot after the collective barrier.
    for j in pl.range(4):
        w = b_nz.next()
        pl.set_validshape(w, [BN_A, K0])
        pl.load(
            w, wgt, [col, (klo + j) * K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep
        )


def _a1_block_sk(x, wgt, ws_out, l1_tiles, l0_tiles, a1_acc, ks, rows_full, c0):
    """Reduce half of K into one FP32 workspace band for A2 to merge."""
    sa_l1, sb_l1, a_l1, b_nz, b_zn = l1_tiles
    l0a, l0b, scale_a_l0, scale_b_l0 = l0_tiles
    ws_row = ks * BASE_M
    kk_lo = ks * (NK_A // 2)
    # Round the valid M extent to an NZ fractal before the L1 to L0A move.
    rows_r = (rows_full + 15) // 16 * 16
    sb = sb_l1[0]
    for step in pl.range(NK_A // 2):
        kk = kk_lo + step
        xa = a_l1.next()
        pl.set_validshape(xa, [rows_full, K0])
        pl.load(xa, x, [0, kk * K0])
        wqn = b_nz.next()
        pl.set_validshape(wqn, [BN_A, K0])
        if step >= 4:
            pl.load(wqn, wgt, [c0, kk * K0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
        la = l0a.next()
        pl.set_validshape(la, [rows_r, K0])
        pl.move(la, xa)
        lb = l0b.next()
        pl.move(lb, b_zn.next())
        sa = scale_a_l0.next()
        pl.move(sa, sa_l1[0], offset=[0, step * SK0])
        sbm = scale_b_l0.next()
        pl.move(sbm, sb, offset=[step * SK0, 0])
        if step == 0:
            pl.matmul_mx(a1_acc[0], la, lb, sa, sbm)
        else:
            pl.matmul_mx_acc(a1_acc[0], a1_acc[0], la, lb, sa, sbm)
    pl.set_validshape(a1_acc[0], [rows_full, BN_A])
    pl.store(ws_out, a1_acc[0], [ws_row, c0])


def _mx_l1_tiles(shape, dtype, layout, addrs, mutex_ids):
    """L1 input and scale tiles use the active row count of the current batch."""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=shape,
            dtype=dtype,
            layout=layout,
            target_memory=pl.MemorySpace.Mat,
            valid_shape=[-1, -1],
        ),
        addrs=addrs,
        mutex_ids=mutex_ids,
    )


def _mx_l0_tiles(shape, dtype, layout, memory, addrs, mutex_ids):
    """A1 and QB move fixed-size data and scale slices into L0."""
    return pl.make_tile_group(
        type=pl.TileType(shape=shape, dtype=dtype, layout=layout, target_memory=memory),
        addrs=addrs,
        mutex_ids=mutex_ids,
    )


def _a1_l1_tiles():
    """Allocate two input slices and four views of the weight ring."""
    a_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_M, K0],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[L1_A_L1, L1_A_L1 + L0_SLOT],
        mutex_ids=[0, 1],
    )
    # Each core owns one K half and loads its scales once for all ten steps.
    sa_l1 = _mx_l1_tiles([BASE_M, SQ_HALF_A], pl.DT_FP8E8M0, pl.ZZ, L1_SA_L1, [2])
    b_nz = pl.make_tile_group(
        type=pl.TileType(
            shape=[BN_A, K0],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[L1_B_NZ, L1_B_NZ + L0_SLOT, L1_B_NZ2, L1_B_NZ2 + L0_SLOT],
        mutex_ids=[3, 4, 22, 23],
    )
    b_zn = pl.make_tile_group(
        type=pl.TileType(
            shape=[K0, BN_A],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            valid_shape=[-1, -1],
            compact=1,
        ),
        addrs=[L1_B_NZ, L1_B_NZ + L0_SLOT, L1_B_NZ2, L1_B_NZ2 + L0_SLOT],
        mutex_ids=[3, 4, 22, 23],
    )
    sb_l1 = _mx_l1_tiles([SQ_HALF_A, BN_A], pl.DT_FP8E8M0, pl.NN, L1_SB_L1, [5])
    return sa_l1, sb_l1, a_l1, b_nz, b_zn


def _qb_l1_tiles():
    """Reuse A1's L1 storage after its writeback barrier."""
    qb_nz = pl.make_tile_group(
        type=pl.TileType(
            shape=[BN_B, R],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
        ),
        addrs=L1_QB_WEIGHTS,
        mutex_ids=[29, 30],
    )
    qb_zn = pl.make_tile_group(
        type=pl.TileType(
            shape=[R, BN_B],
            dtype=pl.DT_FP8E4M3FN,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
        ),
        addrs=L1_QB_WEIGHTS,
        mutex_ids=[29, 30],
    )
    qr_l1 = _mx_l1_tiles([BASE_M, R], pl.DT_FP8E4M3FN, pl.NZ, L1_QR_L1, [6])
    sq_k = _mx_l1_tiles([BASE_M, SQ_ALL_B], pl.DT_FP8E8M0, pl.ZZ, L1_SQ_K, [7])
    sw_k = _mx_l1_tiles(
        [SQ_ALL_B, BN_B], pl.DT_FP8E8M0, pl.NN, [L1_SW_K, L1_SW_K2], [8, 26]
    )
    return qb_nz, qb_zn, qr_l1, sq_k, sw_k


def _projection_l0_tiles():
    """Both projection stages share L0, including all four accumulator slots."""
    l0a = _mx_l0_tiles(
        [BASE_M, K0], pl.DT_FP8E4M3FN, pl.NZ, pl.MemorySpace.Left, L0A_BASE, [9, 10]
    )
    l0b = _mx_l0_tiles(
        [K0, BN_A], pl.DT_FP8E4M3FN, pl.ZN, pl.MemorySpace.Right, L0B_BASE, [11, 12]
    )
    scale_a_l0 = _mx_l0_tiles(
        [BASE_M, SK0],
        pl.DT_FP8E8M0,
        pl.ZZ,
        pl.MemorySpace.ScaleLeft,
        [L0MX_BASE, L0MX_BASE + (L0_SLOT >> 4)],
        [13, 16],
    )
    scale_b_l0 = _mx_l0_tiles(
        [SK0, BN_A],
        pl.DT_FP8E8M0,
        pl.NN,
        pl.MemorySpace.ScaleRight,
        [L0MX_BASE, L0MX_BASE + (L0_SLOT >> 4)],
        [17, 18],
    )
    # ---- L0C accumulators ----
    a1_acc = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_M, BN_A],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
        ),
        addrs=L0C_A1_SLOTS,
        mutex_ids=[19, 24, 20, 21],
    )
    return l0a, l0b, scale_a_l0, scale_b_l0, a1_acc


def _project_split_k(
    wqa, wkv, x, scale_ptrs, ws_qa, ws_kv, l1_tiles, l0_tiles, a1_acc, grid
):
    core_id, _num_cores, t_live, _beats = grid
    sx, sa, sk = scale_ptrs
    descale_x = pl.make_tensor(sx, [t_live, H // 64, 2])
    descale_wqa = pl.make_tensor(sa, [R, H // 64, 2])
    descale_wkv = pl.make_tensor(sk, [D, H // 64, 2])
    sa_l1, sb_l1, _a_l1, b_nz, _b_zn = l1_tiles
    block = core_id % NA1
    half = core_id // NA1
    if core_id < NA1 * 2:
        klo = half * (NK_A // 2)
        if block < QA_BLOCKS:
            _a1_prefetch(wqa, descale_wqa, b_nz, sb_l1, block * BN_A, klo)
        else:
            _a1_prefetch(wkv, descale_wkv, b_nz, sb_l1, (block - QA_BLOCKS) * BN_A, klo)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    # A1 split-K=2, one owner per output column block and K half.
    if core_id < NA1 * 2:
        sal = sa_l1[0]
        pl.set_validshape(sal, [t_live, SQ_HALF_A])
        pl.load(sal, descale_x, [0, half * (SQ_HALF_A // 2), 0], order=[0, 1])
        if block < QA_BLOCKS:
            _a1_block_sk(
                x, wqa, ws_qa, l1_tiles, l0_tiles, a1_acc, half, t_live, block * BN_A
            )
        else:
            _a1_block_sk(
                x,
                wkv,
                ws_kv,
                l1_tiles,
                l0_tiles,
                a1_acc,
                half,
                t_live,
                (block - QA_BLOCKS) * BN_A,
            )


def _project_query(
    wqb, descale_wqb, qr, descale_qr, l1_tiles, l0_tiles, q_acc, cv_ub, grid
):
    core_id, num_cores, t_live, beats_per_tile = grid
    qb_nz, qb_zn, qr_l1, sq_k, sw_k = l1_tiles
    l0a, l0b, scale_a_l0, scale_b_l0 = l0_tiles
    # Load the first complete weight tile during A2.
    _load_qb_tile(qb_nz[0], sw_k[0], wqb, descale_wqb, core_id * BN_B)
    # ---------------- barrier2: qr visible to Cube (A2 done) ----------------
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    pl.set_validshape(qr_l1.current(), [t_live, R])
    pl.load(qr_l1.current(), qr, [0, 0])
    pl.set_validshape(sq_k.current(), [t_live, SQ_ALL_B])
    pl.load(sq_k.current(), descale_qr, [0, 0, 0], order=[0, 1])
    # Stream the following weight tile into the other bank during MMA.
    for wu in pl.range(core_id, beats_per_tile, num_cores):
        klocal = (wu - core_id) // num_cores
        if wu + num_cores < beats_per_tile:
            _load_qb_tile(
                qb_nz[(klocal + 1) % 2],
                sw_k[(klocal + 1) % 2],
                wqb,
                descale_wqb,
                (wu + num_cores) * BN_B,
            )
        rows_r = (t_live + 31) // 32 * 32
        _qb_beat(
            qr_l1,
            sq_k,
            qb_zn[klocal % 2],
            sw_k[klocal % 2],
            l0a,
            l0b,
            scale_a_l0,
            scale_b_l0,
            q_acc[klocal % 2],
            rows_r,
        )
        _publish_qb(q_acc, cv_ub, klocal, rows_r)


def _project_cube(wqa, wqb, wkv, scales, scratch, ws_qa, ws_kv, cv_ub, grid):
    sx, sa, sb, sk, sqr = scales
    x_ptr, qr_ptr = scratch
    _core_id, _num_cores, t_live, beats_per_tile = grid
    x = pl.make_tensor(x_ptr, [t_live, H])
    qr = pl.make_tensor(qr_ptr, [t_live, R])
    descale_qr = pl.make_tensor(sqr, [t_live, R // 64, 2])
    descale_wqb = pl.make_tensor(sb, [beats_per_tile * BN_B, R // 64, 2])
    a1_l1 = _a1_l1_tiles()
    qb_l1 = _qb_l1_tiles()
    l0a, l0b, scale_a, scale_b, acc = _projection_l0_tiles()
    l0_tiles = (l0a, l0b, scale_a, scale_b)
    _project_split_k(
        wqa,
        wkv,
        x,
        (sx, sa, sk),
        ws_qa,
        ws_kv,
        a1_l1,
        l0_tiles,
        acc,
        grid,
    )
    # All K halves are visible to Vector. The first two L0C slots now belong to QB.
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    _project_query(wqb, descale_wqb, qr, descale_qr, qb_l1, l0_tiles, acc, cv_ub, grid)


def _quantize_hidden(hidden, x_ptr, sx, t_live, pool_tokens, worker, n_aiv):
    x_u8 = pl.make_tensor(x_ptr, [t_live, H], dtype=pl.DT_UINT8)
    sx_u8 = pl.make_tensor(sx, [t_live, H // 32], dtype=pl.DT_UINT8)
    hidden_tile = _ub_tiles([1, H + 64], pl.DT_BF16, UB_INPUT, [26])
    xpayload = _ub_tiles([1, H], pl.DT_UINT8, UB_INPUT_PAYLOAD, [27])
    xexp = _ub_tiles([1, H // 32 + 32], pl.DT_INT32, UB_INPUT_EXP, [28])
    xscale = _ub_tiles([1, H // 32], pl.DT_UINT8, UB_INPUT_SCALE, [29])
    # For 32 tokens, use both AIVs per token. Split at 3072 so that
    # both panels contain whole 32-byte blocks of MX scale values.
    panels = 2 if pool_tokens == 32 else (1 if pool_tokens > 32 else 5)
    for task in pl.range(worker, t_live * panels, n_aiv):
        token = task // panels
        chunk = task % panels
        if pool_tokens == 32:
            width = 3072 - chunk * 1024
            offset = chunk * 3072
        else:
            width = H // panels
            offset = chunk * width
        bf = hidden_tile.current()
        pl.set_validshape(bf, [1, width])
        pl.load(bf, hidden, [token, offset])
        payload = xpayload.current()
        scale = xscale.current()
        pl.set_validshape(payload, [1, width])
        pl.set_validshape(scale, [1, width // 32])
        if t_live == 1:
            input_mx_pair_vf(bf, payload, xexp.current(), scale)
        else:
            input_mx_vf(bf, payload, xexp.current(), scale, width // 32)
        pl.store(x_u8, payload, [token, offset])
        pl.store(sx_u8, scale, [token, offset // 32])


def _pool_views(raw, rows):
    """Window FP8 and compressed FP4 records occupy the same raw UB buffer."""
    win_payload = pl.reinterpret(raw, shape=[1, rows * 544], dtype=pl.DT_FP8E4M3FN)
    win_scale = pl.reinterpret(raw, shape=[1, rows * 272], dtype=pl.DT_BF16)
    cmp_raw = pl.reinterpret(raw, shape=[rows, 320])
    cmp_bytes = pl.reinterpret(raw, shape=[1, rows * 320])
    cmp_scales = pl.reinterpret(raw, shape=[1, rows * 160], dtype=pl.DT_BF16)
    return (raw, win_payload, win_scale), (cmp_raw, cmp_bytes, cmp_scales)


def _decode_slab(pool_win, pool_cmp, views, output, geometry, index, rows):
    """Decode contiguous rows from one page into a single BF16 slab."""
    cache_rows, block_size, pool_page = geometry
    win_views, cmp_views = views
    if index < cache_rows:
        pool_raw, win_payload, win_scale = win_views
        pl.load(
            pool_raw.current(),
            pool_win,
            [index // block_size, index % block_size, 0],
            order=[1, 2],
        )
        for j in pl.range(rows):
            decode_window_slab(
                win_payload.current(),
                win_scale.current(),
                output,
                j * D,
                True,
                j * 544,
            )
    else:
        cmp_raw, cmp_bytes, cmp_scales = cmp_views
        cmp_row = index - cache_rows
        raw = cmp_raw.current()
        pl.set_validshape(raw, [rows, 320])
        pl.load(
            raw,
            pool_cmp,
            [cmp_row // pool_page, cmp_row % pool_page, 0],
            order=[1, 2],
        )
        for j in pl.range(rows):
            decode_compressed_slab(
                cmp_bytes.current(),
                cmp_scales.current(),
                output,
                j * D,
                True,
                j * 320,
            )


def _decode_pool_rows(
    pool_win, pool_cmp, destination, pool_raw, pool_output, tiling, worker, n_aiv
):
    geometry = (tiling.cache_rows, tiling.block_size, tiling.pool_page_size)
    count = tiling.cache_rows + tiling.pool_pages * tiling.pool_page_size
    views = _pool_views(pool_raw, 8)
    for task in pl.range(worker, count // 8, n_aiv):
        index = task * 8
        output = pool_output.current()
        _decode_slab(pool_win, pool_cmp, views, output, geometry, index, 8)
        pl.store(destination, output, [index, 0])


def _prepare_projection_pool(kv_cache, pool, geometry, tiling, worker, n_aiv):
    """Overlap cache decoding and index counting on Vector with A1 on Cube."""
    pool_source, pool_target, counts_ptr, wi_ptr, ci_ptr = pool
    pool_tokens, window_blocks, compressed_blocks = geometry
    t_live = tiling.t
    cache_rows = tiling.cache_rows
    block_size = tiling.block_size
    block_stride = tiling.block_stride
    row_stride = tiling.row_stride
    pool_page = tiling.pool_page_size
    count = tiling.pool_pages * pool_page
    pool_cmp = pl.make_tensor(
        pool_source,
        [tiling.pool_pages, pool_page, 320],
        [tiling.pool_page_stride, 320, 1],
    )
    pool_win = pl.make_tensor(
        kv_cache,
        [cache_rows // block_size, block_size, 544],
        [block_stride, row_stride, 1],
    )
    destination = pl.make_tensor(pool_target, [cache_rows + count, D])
    pool_raw = _ub_tiles([8, 544], pl.DT_UINT8, UB_POOL_RAW, [30])
    pool_output = _ub_tiles([8, D], pl.DT_BF16, UB_POOL_OUT, [31])
    _decode_pool_rows(
        pool_win, pool_cmp, destination, pool_raw, pool_output, tiling, worker, n_aiv
    )
    # Reuse the same UB bank after the pool stores have consumed it.
    # Capacity here is 1536 rows (the short-pool dispatch bound).
    histogram = pl.reinterpret(
        pool_output, shape=[1, PROJ_POOL_MAX_ROWS], dtype=pl.DT_INT32
    )
    win_width = window_blocks * 64
    cmp_width = compressed_blocks * 64
    win_indices = pl.make_tensor(wi_ptr, [pool_tokens, win_width])
    cmp_indices = pl.make_tensor(ci_ptr, [pool_tokens, cmp_width])
    histograms = pl.make_tensor(counts_ptr, [t_live, cache_rows + count])
    for token in pl.range(worker, t_live, n_aiv):
        row_counts = histogram.current()
        pl.set_validshape(row_counts, [1, cache_rows + count])
        _count_pool_indices[128](
            win_indices,
            cmp_indices,
            row_counts,
            token,
            win_width,
            cmp_width,
            cache_rows,
            count,
        )
        pl.store(histograms, row_counts, [token, 0])


def _finish_qa(task, ws_qa, qr_u8, dqr_u8, tiles, tiling):
    qa_row, qa_row2, gamma_qr, qr_payload, exp_tile, scale_u8 = tiles
    pl.set_validshape(qa_row.current(), [1, R])
    pl.load(qa_row.current(), ws_qa, [task, 0])
    pl.set_validshape(qa_row2.current(), [1, R])
    pl.load(qa_row2.current(), ws_qa, [BASE_M + task, 0])
    merge_projection_vf(qa_row.current(), qa_row2.current(), qa_row2.current(), R)
    pl.set_validshape(qr_payload.current(), [1, R])
    qr_row_vf(
        qa_row2.current(),
        gamma_qr.current(),
        qr_payload.current(),
        exp_tile.current(),
        scale_u8.current(),
        tiling.norm_eps,
    )
    pl.set_validshape(qr_payload.current(), [1, R])
    pl.store(qr_u8, qr_payload.current(), [task, 0])
    pl.set_validshape(scale_u8.current(), [1, QR_GROUPS])
    pl.store(dqr_u8, scale_u8.current(), [task, 0])


def _finish_kv(row, ws_kv, cache_index, kv_cache_pages, rope, tiles, tiling):
    kv_row, kv_row2, gamma_kv, kv_bf16_2, kvb, kvb_scale, cos_row, sin_row = tiles
    cos_ptr, sin_ptr = rope
    rope_cos = pl.make_tensor(cos_ptr, [tiling.t, DR_HALF])
    rope_sin = pl.make_tensor(sin_ptr, [tiling.t, DR_HALF])
    block_size, cache_rows, row_stride = (
        tiling.block_size,
        tiling.cache_rows,
        tiling.row_stride,
    )
    pl.set_validshape(kv_row.current(), [1, D])
    pl.load(kv_row.current(), ws_kv, [row, 0])
    pl.set_validshape(kv_row2.current(), [1, D])
    pl.load(kv_row2.current(), ws_kv, [BASE_M + row, 0])
    merge_projection_vf(kv_row.current(), kv_row2.current(), kv_row2.current(), D)
    pl.set_validshape(cos_row.current(), [1, DR_HALF])
    pl.load(cos_row.current(), rope_cos, [row, 0])
    pl.set_validshape(sin_row.current(), [1, DR_HALF])
    pl.load(sin_row.current(), rope_sin, [row, 0])
    kv_row_vf(
        kv_row2.current(),
        gamma_kv.current(),
        cos_row.current(),
        sin_row.current(),
        kv_bf16_2.current(),
        tiling.norm_eps,
    )
    kv_compress_row_vf(kv_bf16_2.current(), kvb.current(), kvb_scale.current())
    slot = pl.getval(cache_index, row)
    if slot >= block_size and slot < cache_rows:
        pl.set_validshape(kvb.current(), [1, KV_RECORD_BYTES])
        page = slot // block_size
        row_offset = (slot % block_size) * row_stride
        pl.store(kv_cache_pages, kvb.current(), [page, row_offset])


def _refresh_pool(
    pool_target, cache_index, kv_cache_pages, kvb, kv_bf16_2, tiling, worker, n_aiv
):
    t_live = tiling.t
    block_size, cache_rows, row_stride = (
        tiling.block_size,
        tiling.cache_rows,
        tiling.row_stride,
    )
    # A2 has published every write. Refresh the changed window rows
    # while Cube reads the normalized QA and computes its first QB tile.
    current_pool = pl.make_tensor(
        pool_target, [cache_rows + tiling.pool_pages * tiling.pool_page_size, D]
    )
    packed = pl.reinterpret(kvb, shape=[1, KV_RECORD_BYTES], dtype=pl.DT_FP8E4M3FN)
    packed_scales = pl.reinterpret(
        kvb, shape=[1, KV_RECORD_BYTES // 2], dtype=pl.DT_BF16
    )
    for row in pl.range(worker, t_live, n_aiv):
        slot = pl.getval(cache_index, row)
        if slot >= block_size and slot < cache_rows:
            pl.load(
                kvb.current(),
                kv_cache_pages,
                [slot // block_size, (slot % block_size) * row_stride],
            )
            updated = kv_bf16_2.current()
            decode_window_slab(
                packed.current(), packed_scales.current(), updated, 0, True, 0
            )
            pl.store(current_pool, updated, [slot, 0])


def _merge_projection(
    position, ws_qa, ws_kv, qr_ptr, sqr, pool, decode_pool, tiling, workers, rope
):
    """Merge split-K partials, then publish QR scales and changed KV records."""
    worker, n_aiv = workers
    norm_weight_qr, norm_weight_kv, slots_ptr, kv_cache = position
    t_live = tiling.t
    slots = pl.make_tensor(slots_ptr, [t_live])
    cache_rows = tiling.cache_rows
    block_size = tiling.block_size
    block_stride = tiling.block_stride
    qr_u8 = pl.make_tensor(qr_ptr, [t_live, R], dtype=pl.DT_UINT8)
    dqr_u8 = pl.make_tensor(sqr, [t_live, QR_GROUPS], dtype=pl.DT_UINT8)
    pages = pl.make_tensor(
        kv_cache, [cache_rows // block_size, block_stride], dtype=pl.DT_UINT8
    )
    gamma_qr_gm = pl.make_tensor(norm_weight_qr, [1, R])
    gamma_kv_gm = pl.make_tensor(norm_weight_kv, [1, D])
    qa_row = _ub_tiles([1, QR_PAD], pl.DT_FP32, UB_QA_ROW, [0])
    gamma_qr = _ub_tiles([1, QR_PAD], pl.DT_FP32, UB_GAMMA_QR, [1])
    qr_payload = _ub_tiles([1, R], pl.DT_UINT8, UB_QR_PAYLOAD, [2])
    exp_tile = _ub_tiles([1, VL], pl.DT_INT32, UB_EXP, [3])
    scale_u8 = _ub_tiles([1, VL], pl.DT_UINT8, UB_SCALE_U8, [4])
    kv_row = _ub_tiles([1, D], pl.DT_FP32, UB_KV_ROW, [5])
    gamma_kv = _ub_tiles([1, D], pl.DT_FP32, UB_GAMMA_KV, [6])
    kvb = _ub_tiles([1, KV_RECORD_BYTES], pl.DT_UINT8, UB_KVB, [7])
    kvb_scale = _ub_tiles([1, KV_QUANT_GROUPS], pl.DT_BF16, UB_KVB + D, [7])
    cos_row = _ub_tiles([1, DR], pl.DT_FP32, UB_COS_ROW, [8])
    sin_row = _ub_tiles([1, DR], pl.DT_FP32, UB_SIN_ROW, [9])
    qa_row2 = _ub_tiles([1, QR_PAD], pl.DT_FP32, UB_QA_ROW2, [16])
    kv_row2 = _ub_tiles([1, D], pl.DT_FP32, UB_KV_ROW2, [17])
    kv_bf16_2 = _ub_tiles([1, D], pl.DT_BF16, UB_KV_ROW2, [17])

    qa_tiles = (qa_row, qa_row2, gamma_qr, qr_payload, exp_tile, scale_u8)
    kv_tiles = (kv_row, kv_row2, gamma_kv, kv_bf16_2, kvb, kvb_scale, cos_row, sin_row)
    # Load gamma while Cube is still finishing QA and KV.
    pl.set_validshape(gamma_qr.current(), [1, R])
    pl.load(gamma_qr.current(), gamma_qr_gm, [0, 0])
    pl.set_validshape(gamma_kv.current(), [1, D])
    pl.load(gamma_kv.current(), gamma_kv_gm, [0, 0])
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    for task in pl.range(worker, 2 * t_live, n_aiv):
        if task < t_live:
            _finish_qa(task, ws_qa, qr_u8, dqr_u8, qa_tiles, tiling)
        else:
            row = task - t_live
            _finish_kv(row, ws_kv, slots, pages, rope, kv_tiles, tiling)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    if decode_pool:
        _refresh_pool(pool, slots, pages, kvb, kv_bf16_2, tiling, worker, n_aiv)


def _write_queries(q, cv_ub, rope, grid, sub):
    core_id, num_cores, t_live, beats_per_tile = grid
    cos_ptr, sin_ptr = rope
    rope_cos = pl.make_tensor(cos_ptr, [t_live, DR_HALF])
    rope_sin = pl.make_tensor(sin_ptr, [t_live, DR_HALF])
    q2d = pl.make_tensor(q, [t_live, beats_per_tile * BN_B])
    q_bf16 = _ub_tiles(
        [ROWS_VEC, BN_B], pl.DT_BF16, [UB_Q_BF16_0, UB_Q_BF16_1], [10, 11]
    )
    cos_ub = _ub_tiles([ROWS_VEC, DR], pl.DT_FP32, UB_COS_UB, [12])
    sin_ub = _ub_tiles([ROWS_VEC, DR], pl.DT_FP32, UB_SIN_UB, [13])
    # Mirror the Cube output block ownership for Q RoPE and writeback.
    for wu in pl.range(core_id, beats_per_tile, num_cores):
        klocal = (wu - core_id) // num_cores
        rows_vec = (t_live + 31) // 32 * 16
        ro = sub * rows_vec
        store_rows = pl.min(rows_vec, pl.max(t_live - ro, 0))
        if klocal == 0:
            pl.set_validshape(cos_ub.current(), [store_rows, DR_HALF])
            pl.set_validshape(sin_ub.current(), [store_rows, DR_HALF])
            pl.load(cos_ub.current(), rope_cos, [ro, 0])
            pl.load(sin_ub.current(), rope_sin, [ro, 0])
        _q_epi_beat(
            cv_ub,
            q_bf16,
            q2d,
            cos_ub,
            sin_ub,
            ro,
            store_rows,
            rows_vec,
            wu * BN_B,
            klocal,
        )


def _projection_stage(
    hidden, wqa, wqb, wkv, scales, position, scratch, pool, specialization, tiling
):
    """Project QA and KV, update the window cache and produce scaled queries."""
    sx, _sa, _sb, _sk, sqr = scales
    norm_weight_qr, norm_weight_kv, sin_ptr, cos_ptr, slots, kv_cache = position
    x_ptr, q, qr_ptr, workspace = scratch
    heads, decode_pool, pool_tokens, window_blocks, compressed_blocks = specialization
    t_live = tiling.t
    num_cores = pl.get_block_num()
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    grid = (core_id, num_cores, t_live, heads * HEAD_BLOCKS)
    ws_qa = pl.make_tensor(workspace, [tiling.ws_rows, R], dtype=pl.DT_FP32)
    ws_kv = pl.make_tensor(
        pl.addptr(workspace, tiling.ws_rows * R * 4),
        [tiling.ws_rows, D],
        dtype=pl.DT_FP32,
    )
    # cross-section handoff buffer (touched by BOTH sections) -> declared outside
    cv_ub = _ub_tiles([ROWS_VEC, BN_B], pl.DT_FP32, [UB_CV0, UB_CV1], [14, 15])
    with pl.section_cube():
        _project_cube(wqa, wqb, wkv, scales, (x_ptr, qr_ptr), ws_qa, ws_kv, cv_ub, grid)

    with pl.section_vector():
        sub = pl.get_subblock_idx()
        worker = core_id * pl.get_subblock_num() + sub
        n_aiv = num_cores * pl.get_subblock_num()
        _quantize_hidden(hidden, x_ptr, sx, t_live, pool_tokens, worker, n_aiv)
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        if decode_pool:
            geometry = (pool_tokens, window_blocks, compressed_blocks)
            _prepare_projection_pool(kv_cache, pool, geometry, tiling, worker, n_aiv)
        _merge_projection(
            (norm_weight_qr, norm_weight_kv, slots, kv_cache),
            ws_qa,
            ws_kv,
            qr_ptr,
            sqr,
            pool[1],
            decode_pool,
            tiling,
            (worker, n_aiv),
            (cos_ptr, sin_ptr),
        )
        _write_queries(q, cv_ub, (cos_ptr, sin_ptr), grid, sub)


@dataclass(frozen=True)
class AttentionSequenceMetadata:
    """Per-token request ownership and validity, reusable within a step."""

    batch: torch.Tensor
    active: torch.Tensor
    batches: int


class _ProjectionInputs(NamedTuple):
    hidden: torch.Tensor
    query_norm: torch.Tensor
    kv_norm: torch.Tensor
    qa: torch.Tensor
    kv: torch.Tensor
    qb: torch.Tensor
    qa_scale: torch.Tensor
    kv_scale: torch.Tensor
    qb_scale: torch.Tensor


class _AttentionInputs(NamedTuple):
    window: torch.Tensor
    compressed: torch.Tensor
    wi: torch.Tensor
    ci: torch.Tensor
    sink: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    slots: torch.Tensor


class _RoutingInputs(NamedTuple):
    topk_length: torch.Tensor | None
    extra_topk_length: torch.Tensor | None
    block_table: torch.Tensor | None
    extra_block_table: torch.Tensor | None
    cu_seqlens_qo: torch.Tensor | None
    seqused_q: torch.Tensor | None
    cache_seqlens: torch.Tensor | None
    extra_cache_seqlens: torch.Tensor | None
    metadata: AttentionSequenceMetadata | None


class _RoutingLayout(NamedTuple):
    batches: int
    window: tuple
    compressed: tuple
    has_cu: bool
    has_used: bool
    has_metadata: bool


class _AttentionLayout(NamedTuple):
    """Only immutable geometry and mode flags participate in the JIT cache key."""

    tokens: int
    heads: int
    widths: tuple[int, int]
    window: tuple[int, int, int]
    compressed: tuple[int, int, int]
    keys: int
    shared_pool: bool
    prepared_pool: bool
    predecode: bool

    @property
    def local(self):
        return (
            self.prepared_pool
            and self.heads == 64
            and self.keys == 896
            and self.tokens in (32, 64, 128)
        )

    @property
    def value_batches(self):
        return 1 if self.shared_pool else self.tokens


@cache
def _packed_tiling(t, window_layout, pool_layout, device):
    from pypto_pro.language.typing._tiling import tiling_instance_to_bytes

    cache_rows, block_size, page_stride, row_stride = window_layout
    pool_pages, pool_page_size, pool_page_stride = pool_layout
    tiling = MegaMlaProjectionTiling(
        t=t,
        cache_rows=cache_rows,
        block_size=block_size,
        block_stride=page_stride,
        row_stride=row_stride,
        ws_rows=2 * BASE_M,
        norm_eps=1e-20,
        pool_pages=pool_pages,
        pool_page_size=pool_page_size,
        pool_page_stride=pool_page_stride,
    )
    return torch.frombuffer(
        bytearray(tiling_instance_to_bytes(tiling)), dtype=torch.uint8
    ).to(device)


def _projection_tiling(hidden, attention, decode_pool):
    """Describe the window strides and the optional compressed cache pool."""
    t = hidden.shape[0]
    win, cmp = attention.window, attention.compressed
    pages, page = win.shape[:2]
    layout = (pages * page, page, win.stride(0), win.stride(1))
    pool_layout = (
        (cmp.shape[0], cmp.shape[1], cmp.stride(0)) if decode_pool else (0, 0, 0)
    )
    keys = {
        "Heads": attention.sink.shape[1],
        "DecodePool": int(decode_pool),
        "PoolT": t if decode_pool else 0,
        "PoolW": attention.wi.shape[1] // 64 if decode_pool else 0,
        "PoolC": attention.ci.shape[1] // 64 if decode_pool else 0,
    }
    return _packed_tiling(t, layout, pool_layout, hidden.device), keys


def _prepare_projection(projection, attention):
    """Pack projection tensors in the order required by the device entry point."""
    hidden = projection.hidden
    t, dev = hidden.shape[0], hidden.device
    x = torch.empty((t, H), dtype=torch.float8_e4m3fn, device=dev)
    descale_x = torch.empty((t, H // 64, 2), dtype=torch.float8_e8m0fnu, device=dev)
    ws_rows = 2 * BASE_M
    heads = attention.sink.shape[1]
    q = torch.empty((t, heads, D), dtype=torch.bfloat16, device=dev)
    qr = torch.empty((t, R), dtype=torch.float8_e4m3fn, device=dev)
    descale_qr = torch.empty((t, R // 64, 2), dtype=torch.float8_e8m0fnu, device=dev)
    workspace = torch.empty((ws_rows * (R + D) * 4,), dtype=torch.uint8, device=dev)
    operands = (hidden, x, projection.qa, projection.qb, projection.kv)
    scales = (descale_x, projection.qa_scale, projection.qb_scale, projection.kv_scale)
    norm_rope = (
        projection.query_norm.reshape(-1),
        projection.kv_norm.reshape(-1),
        attention.sin[:t],
        attention.cos[:t],
    )
    scratch = (q, qr, descale_qr, workspace)
    return operands, scales, norm_rope, scratch


def get_grid(device, requested):
    with torch.npu.device(device):
        info = get_platform_info()
    cube, vector = int(info.cube_core_num), int(info.vector_core_num)
    get_limit = getattr(torch.npu, "get_stream_limit", None)
    if get_limit is not None:
        limits = get_limit(torch.npu.current_stream(device))
        cube = min(cube, int(limits["cube_core_num"]))
        vector = min(vector, int(limits["vector_core_num"]))
    maximum = min(cube, vector // 2)
    if requested is not None and (
        type(requested) is not int or requested != DECODE_GRID
    ):
        raise ValueError(f"grid must be {DECODE_GRID}")
    if maximum < DECODE_GRID:
        raise RuntimeError(f"mega_mla requires {DECODE_GRID} paired AIC/AIV blocks")
    return DECODE_GRID


def _validate_inputs(projection, attention, route, out):
    if route.metadata is not None and not isinstance(
        route.metadata, AttentionSequenceMetadata
    ):
        raise ValueError("sequence_metadata must be an AttentionSequenceMetadata")
    x, sink = projection.hidden, attention.sink
    if not isinstance(x, torch.Tensor) or x.device.type != "npu":
        raise ValueError("hidden_states must be an NPU tensor")
    if x.ndim != 2 or not 1 <= x.shape[0] <= T_MAX:
        raise ValueError(f"hidden_states must have shape [T,{H}] with 1<=T<={T_MAX}")
    t = x.shape[0]
    if not isinstance(sink, torch.Tensor) or sink.shape not in (
        (1, 8),
        (1, 16),
        (1, 64),
    ):
        raise ValueError("attn_sink must be FP32 [1,H], H=8/16/64")
    h = sink.shape[1]
    dev = x.device

    def check(name, tensor, shape, dtype, dense=True):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != dev
            or tensor.dtype != dtype
        ):
            raise ValueError(f"{name} must be {dtype} on {dev}")
        if tensor.ndim != len(shape) or any(
            expected is not None and actual != expected
            for actual, expected in zip(tensor.shape, shape, strict=True)
        ):
            raise ValueError(
                f"{name} has invalid shape {tuple(tensor.shape)}, expected {shape}"
            )
        if dense and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    _check_projection(projection, t, h, check)
    _check_attention(attention, t, h, check)
    batches = _check_routing(route, t, check)
    if out is not None:
        check("out", out, (t, h, D), torch.bfloat16)
    return batches


def _check_projection(projection, t, h, check):
    x, gq, gkv, wa, wkv, wb, sa, sk, sb = projection
    for name, tensor, shape, dtype in (
        ("hidden_states", x, (t, 5120), torch.bfloat16),
        ("query_norm_weight", gq, (1, 1280), torch.float32),
        ("kv_norm_weight", gkv, (1, 512), torch.float32),
        ("query_down_proj_scale", sa, (1280, 80, 2), torch.float8_e8m0fnu),
        ("kv_proj_scale", sk, (512, 80, 2), torch.float8_e8m0fnu),
        ("query_up_proj_scale", sb, (h * 512, 20, 2), torch.float8_e8m0fnu),
    ):
        check(name, tensor, shape, dtype)
        if torch_npu.get_npu_format(tensor) != 2:
            raise ValueError(f"{name} must use ND storage")
    for name, tensor, shape in (
        ("query_down_proj_weight", wa, (1280, 5120)),
        ("kv_proj_weight", wkv, (512, 5120)),
        ("query_up_proj_weight", wb, (h * 512, 1280)),
    ):
        check(name, tensor, shape, torch.float8_e4m3fn, dense=False)
        if (
            torch_npu.get_npu_format(tensor) != torch_npu.Format.FRACTAL_NZ
            or tensor.storage_offset()
        ):
            raise ValueError(f"{name} must be a root FRACTAL_NZ weight")


def _check_attention(attention, t, h, check):
    win, cmp, wi, ci, sink, cos, sin, slots = attention
    check("attn_sink", sink, (1, h), torch.float32)
    for name, tensor, shape, dtype in (
        ("rope_cos", cos, (None, 32), torch.float32),
        ("rope_sin", sin, (None, 32), torch.float32),
        ("window_cache_slots", slots, (None,), torch.int32),
        ("indices_in_kvcache", wi, (None, None), torch.int32),
        ("extra_indices_in_kvcache", ci, (None, None), torch.int32),
    ):
        check(name, tensor, shape, dtype)
        if tensor.shape[0] < t:
            raise ValueError(f"{name} requires at least T rows")
    for name, tensor in (
        ("rope_cos", cos),
        ("rope_sin", sin),
        ("window_cache_slots", slots),
    ):
        if torch_npu.get_npu_format(tensor) != 2:
            raise ValueError(f"{name} must use ND storage")
    _check_cache(win, cmp, check)
    kw, kc = wi.shape[1], ci.shape[1]
    if min(kw, kc) <= 0:
        raise ValueError("both TopK widths must be positive")
    if kw % 64 or kw % win.shape[1] or (kw + kc) % 128:
        raise ValueError("invalid TopK width alignment")
    if kw + kc > 16384:
        raise ValueError("native materialized attention supports K up to 16384")


def _check_cache(win, cmp, check):
    for name, tensor, record in (
        ("k_cache", win, KV_RECORD_BYTES),
        ("extra_k_cache", cmp, 320),
    ):
        check(name, tensor, (None, None, 1, record), torch.uint8, dense=False)
        if torch_npu.get_npu_format(tensor) not in (0, 2):
            raise ValueError(f"{name} must use ND or NCHW storage")
        pages, page = tensor.shape[:2]
        if pages <= 0 or page <= 0 or tuple(tensor.stride()[1:]) != (record, record, 1):
            raise ValueError(f"{name} has an invalid cache layout")
        if tensor.stride(0) < page * record:
            raise ValueError(f"{name} has overlapping pages")
        required = (pages - 1) * tensor.stride(0) + page * record
        available = tensor.untyped_storage().nbytes() - tensor.storage_offset()
        if available < required:
            raise ValueError(f"{name} storage cannot cover its cache view")
    if cmp.shape[1] not in (64, 128):
        raise ValueError("compressed cache page size must be 64 or 128")


def _check_request_count(route, t, check):
    """Infer the request count and validate all request-sized tensors."""
    _, _, wt, ct, cu, used, wused, cused, metadata = route
    b = None
    if metadata is not None:
        if cu is not None or used is not None:
            raise ValueError("sequence_metadata cannot be combined with query lengths")
        b = metadata.batches
        check("metadata.batch", metadata.batch, (t,), torch.int32)
        check("metadata.active", metadata.active, (t,), torch.int32)
    if cu is not None:
        check("cu_seqlens_qo", cu, (None,), torch.int32)
        b = cu.numel() - 1
    for name, tensor in (
        ("block_table", wt),
        ("extra_block_table", ct),
        ("seqused_q", used),
        ("cache_seqlens", wused),
        ("extra_cache_seqlens", cused),
    ):
        if tensor is not None:
            shape = (None, None) if name.endswith("block_table") else (None,)
            check(name, tensor, shape, torch.int32)
            b = tensor.shape[0] if b is None else b
            if not tensor.numel() or tensor.shape[0] != b:
                raise ValueError(f"{name} has invalid request count")
    if b is None:
        return None
    if b <= 0:
        raise ValueError("request count must be positive")
    if cu is None and metadata is None and t % b:
        raise ValueError("invalid equal-length request geometry")
    return b


def _check_routing(route, t, check):
    wl, cl, wt, ct, cu, used, wused, cused, metadata = route
    if (wt is None) != (ct is None):
        raise ValueError("both block tables must be supplied together")
    if wt is None and (wused is not None or cused is not None):
        raise ValueError("cache sequence lengths require block tables")
    b = _check_request_count(route, t, check)
    sequence = any(v is not None for v in (metadata, cu, used, wused, cused))
    for name, lengths in (("topk_length", wl), ("extra_topk_length", cl)):
        if lengths is None:
            continue
        check(name, lengths, (None,), torch.int32)
        n = lengths.numel()
        if not n:
            raise ValueError(f"{name} cannot be empty")
        if sequence and n not in (t, b):
            raise ValueError(f"{name} has invalid length count")
        if not sequence and t % n:
            raise ValueError(f"T must divide by {name} length count")
        # If no request metadata is present, one prefix length defines one group.
        if b is None:
            b = n
    paired_lengths = wl is not None and cl is not None
    if not sequence and paired_lengths and wl.shape != cl.shape:
        raise ValueError("legacy TopK lengths must have the same shape")
    return 1 if b is None else b


# SIMT routing for packed/equal query sequences and independent page tables.


def _make_request_mapping(t, b, window_shape, has_cu, has_used, has_meta):
    """Resolve ownership once per token, including empty packed requests."""
    nw, pw = window_shape
    threads = 128

    @pl.vector_function(mode="simt", max_threads=threads)
    def map_requests(
        slots, cu, used, in_batch, in_active, slot_out, batch_out, active_out
    ):
        token = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        batch = 0
        if has_cu and token < t:
            # Equal starts denote empty requests. Keep the last matching start.
            for request in pl.range(1, b):
                if token >= cu[request]:
                    batch = request
        if token < t:
            active = True
            if has_meta:
                batch = in_batch[token]
                active = in_active[token] != 0
            elif has_cu:
                if has_used:
                    active = token - cu[batch] < used[batch]
            else:
                span = t // b
                batch = token // span
                if has_used:
                    active = token % span < used[batch]
            slot = slots[token]
            slot_out[token] = -1
            if active and slot >= pw and slot < nw * pw:
                slot_out[token] = slot
            batch_out[token] = batch
            active_out[token] = 0
            if active:
                active_out[token] = 1

    def route_requests(
        slots, cu_ptr, used_ptr, batch_ptr, active_ptr, slot_ptr, batch_out, active_out
    ):
        slot_out = pl.make_tensor(slot_ptr, [t])
        cu = pl.make_tensor(cu_ptr, [b + 1])
        used = pl.make_tensor(used_ptr, [b])
        in_batch = pl.make_tensor(batch_ptr, [t])
        in_active = pl.make_tensor(active_ptr, [t])
        map_requests[threads](
            slots, cu, used, in_batch, in_active, slot_out, batch_out, active_out
        )

    return route_requests


def _make_index_mapping(t, b, window, compressed):
    """Apply one SIMT mapping to both flattened index lists."""
    kw, nw, pw, lw, nwl, has_win = window
    kc, nc, pc, lc, ncl, has_cmp = compressed

    def prefix_span(count):
        """Negative means unrestricted, zero selects the packed request ID."""
        if not count:
            return -1
        if count == b and count != t:
            return 0
        return t // count

    window_span = prefix_span(nwl)
    compressed_span = prefix_span(ncl)
    threads = 128

    @pl.vector_function(mode="simt", max_threads=threads)
    def map_indices(
        indices, batches, active, table, prefixes, lengths, output, extra: pl.DT_INT32
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        width = kw
        pages = nw
        page_size = pw
        table_width = lw
        span = window_span
        use_length = has_win
        if extra != 0:
            width = kc
            pages = nc
            page_size = pc
            table_width = lc
            span = compressed_span
            use_length = has_cmp
        for linear in pl.range(start, t * width, step):
            token = linear // width
            col = linear % width
            batch = batches[token]
            idx = indices[linear]
            valid = active[token] != 0 and idx >= 0
            if span == 0:
                valid = valid and col < prefixes[batch]
            elif span > 0:
                valid = valid and col < prefixes[token // span]
            output[linear] = -1
            if table_width > 0:
                valid = valid and idx < table_width * page_size
                if use_length != 0:
                    valid = valid and idx < lengths[batch]
            if table_width > 0 and valid:
                page = table[batch * table_width + idx // page_size]
                if page >= 0 and page < pages:
                    output[linear] = page * page_size + idx % page_size
            if table_width == 0 and valid and idx < pages * page_size:
                output[linear] = idx

    def route_indices(
        indices_ptr,
        batches,
        active,
        table_ptr,
        prefix_ptr,
        length_ptr,
        output_ptr,
        extra,
    ):
        width = kc if extra else kw
        table_width = lc if extra else lw
        prefix_count = ncl if extra else nwl
        indices = pl.make_tensor(indices_ptr, [t * width])
        table = pl.make_tensor(table_ptr, [b * max(table_width, 1)])
        prefixes = pl.make_tensor(prefix_ptr, [max(prefix_count, 1)])
        lengths = pl.make_tensor(length_ptr, [b])
        output = pl.make_tensor(output_ptr, [t * width])
        map_indices[threads](
            indices, batches, active, table, prefixes, lengths, output, extra
        )

    return route_indices


def _routing_layout(batches, attention, route):
    """Describe request ownership and physical index lookups without retaining tensors."""

    def layout(kv_cache, indices, table, prefix, lengths):
        table_width = table.shape[1] if table is not None else 0
        prefix_count = prefix.numel() if prefix is not None else 0
        return (
            indices.shape[1],
            *kv_cache.shape[:2],
            table_width,
            prefix_count,
            int(lengths is not None),
        )

    window = layout(
        attention.window,
        attention.wi,
        route.block_table,
        route.topk_length,
        route.cache_seqlens,
    )
    compressed = layout(
        attention.compressed,
        attention.ci,
        route.extra_block_table,
        route.extra_topk_length,
        route.extra_cache_seqlens,
    )
    return _RoutingLayout(
        batches,
        window,
        compressed,
        route.cu_seqlens_qo is not None,
        route.seqused_q is not None,
        route.metadata is not None,
    )


def _make_routing_stage(t, layout):
    requests = _make_request_mapping(
        t,
        layout.batches,
        layout.window[1:3],
        layout.has_cu,
        layout.has_used,
        layout.has_metadata,
    )
    route_indices = _make_index_mapping(
        t, layout.batches, layout.window, layout.compressed
    )

    def resolve_routes(slots, slot_out, batches, active, metadata, window, compressed):
        """Resolve request ownership before either cache reads its index list."""
        cu, used, batch_in, active_in = metadata
        wi, wt, wtlen, wlen, wo = window
        ci, ct, ctlen, clen, co = compressed
        with pl.section_vector():
            requests(slots, cu, used, batch_in, active_in, slot_out, batches, active)
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            route_indices(wi, batches, active, wt, wtlen, wlen, wo, 0)
            route_indices(ci, batches, active, ct, ctlen, clen, co, 1)
        with pl.section_cube():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        with pl.section_vector():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    return resolve_routes


def _prepare_routing(t, attention, route, batches, return_metadata):
    wi, ci, slots = attention.wi[:t], attention.ci[:t], attention.slots[:t]
    if not return_metadata and all(arg is None for arg in route):
        # Direct mode skips the route stage. Reuse pointers for unused ABI slots.
        args = (wi, ci, slots, *([slots] * 10), wi, ci, slots, slots, slots)
        return None, None, args
    metadata = route.metadata
    layout = _routing_layout(batches, attention, route)
    wo, co = torch.empty_like(wi), torch.empty_like(ci)
    so, bout, aout = (torch.empty_like(slots) for _ in range(3))

    def arg(value):
        return slots if value is None else value

    args = (
        wi,
        ci,
        slots,
        arg(route.cu_seqlens_qo),
        arg(route.seqused_q),
        arg(route.block_table),
        arg(route.extra_block_table),
        arg(route.topk_length),
        arg(route.extra_topk_length),
        arg(route.cache_seqlens),
        arg(route.extra_cache_seqlens),
        arg(None if metadata is None else metadata.batch),
        arg(None if metadata is None else metadata.active),
        wo,
        co,
        so,
        bout,
        aout,
    )
    if return_metadata and metadata is None:
        metadata = AttentionSequenceMetadata(bout, aout, batches)
    return layout, metadata, args


# Shared vector FP8/FP4 cache decoding and row-copy helpers.


@pl.vector_function
def decode_window_slab(
    fp8,
    scales,
    out,
    base_offset: pl.DT_INT32,
    sanitize: bool,
    source_offset: pl.DT_INT32,
):
    pm16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    pm8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP8E4M3FN)
    pm32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pmb = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    srow = vf.load_align(scales, source_offset // 2 + 256)
    lane = vf.arange(0, dtype=pl.DT_UINT16)
    base = vf.shift_right(lane, 5, pm16)
    for j in pl.range(4):
        e0 = vf.load_align(fp8, source_offset + j * 128, dist=pl.LoadDist.UNPK4)
        e1 = vf.load_align(fp8, source_offset + j * 128 + 64, dist=pl.LoadDist.UNPK4)
        f0 = vf.astype(e0, pm8, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT)
        f1 = vf.astype(e1, pm8, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT)
        b0 = vf.astype(f0, pm32, dtype=pl.DT_BF16)
        b1 = vf.astype(f1, pm32, dtype=pl.DT_BF16)
        reg, _dummy = vf.de_interleave(b0, b1)
        idx = vf.adds(base, j * 4, pm16)
        reg = vf.mul(reg, vf.gather(srow, idx), pmb)
        if sanitize:
            # Unselected cache records can contain nonfinite encodings.
            bits = vf.bit_cast(reg, dtype=pl.DT_UINT16)
            exp_mask = vf.full(0x7F80, pmb, dtype=pl.DT_UINT16)
            finite = vf.ne(vf.and_(bits, exp_mask, pmb), exp_mask, pmb)
            reg = vf.select(reg, vf.full(0, pmb, dtype=pl.DT_BF16), finite)
        vf.store_align(out, reg, pmb, base_offset + j * 128)


@pl.vector_function
def decode_compressed_slab(
    raw,
    scales,
    out,
    base_offset: pl.DT_INT32,
    sanitize: bool,
    source_offset: pl.DT_INT32,
):
    pmb = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    pm8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT8)
    for j in pl.range(4):
        u = vf.load_align(raw, source_offset + j * 64, dist=pl.LoadDist.UNPK4)
        packed = vf.bit_cast(u, dtype=pl.DT_FP4E2M1)
        vals = vf.astype(
            packed,
            pm8,
            dtype=pl.DT_BF16,
            round_mode=pl.VFRoundMode.CAST_RINT,
            saturate=pl.SaturateMode.OFF,
        )
        s = vf.load_align(
            scales, source_offset // 2 + 128 + j * 8, dist=pl.LoadDist.E2B_B16
        )
        reg = vf.mul(vals, s, pmb)
        if sanitize:
            # Unselected cache records can contain nonfinite encodings.
            bits = vf.bit_cast(reg, dtype=pl.DT_UINT16)
            exp_mask = vf.full(0x7F80, pmb, dtype=pl.DT_UINT16)
            finite = vf.ne(vf.and_(bits, exp_mask, pmb), exp_mask, pmb)
            reg = vf.select(reg, vf.full(0, pmb, dtype=pl.DT_BF16), finite)
        vf.store_align(out, reg, pmb, base_offset + j * 128)


@pl.vector_function
def zero_slab_row(out, base_offset: pl.DT_INT32):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    zero = vf.full(0, mask, dtype=pl.DT_BF16)
    for j in pl.range(4):
        vf.store_align(out, zero, mask, base_offset + j * 128)


@pl.vector_function
def copy_slab_row(src, dst, base_offset: pl.DT_INT32):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    for j in pl.range(4):
        reg = vf.load_align(src, j * 128)
        vf.store_align(dst, reg, mask, base_offset + j * 128)


# Materialized attention
# MIX materialized sparse attention: indexed cache decode, QK, sink softmax and PV.
# The three global barriers order the GM stage boundaries. Each stage assigns
# independent output units to the complete active AIC/AIV grid.

FP32 = pl.DT_FP32


@pl.vector_function(mode="simt", max_threads=128)
def _count_pool_indices(
    window_indices,
    compressed_indices,
    counts,
    token,
    win_width,
    cmp_width,
    window_rows,
    compressed_rows,
):
    thread = pl.simt.linear_thread_idx()
    for col in pl.range(thread, window_rows + compressed_rows, 128):
        counts[0, col] = 0
    pl.simt.syncthreads()
    for col in pl.range(thread, win_width + cmp_width, 128):
        if col < win_width:
            idx = window_indices[token, col]
            if idx >= 0 and idx < window_rows:
                pl.simt.atomic_add(counts, [0, idx], 1)
        else:
            idx = compressed_indices[token, col - win_width]
            if idx >= 0 and idx < compressed_rows:
                pl.simt.atomic_add(counts, [0, window_rows + idx], 1)
    pl.simt.syncthreads()


def _make_local_attention(batch):
    """Keep scores and probabilities inside one Cube and its two AIVs."""
    dtype = pl.DT_BF16
    sync_scope = pl.CrossCoreSyncMode.INTRA_BLOCK
    score_ready, prob_ready, score_free, prob_free = 4, 5, 6, 7
    kv_addrs = [64 * 1024, 192 * 1024]
    score_addrs = [i * 16384 for i in range(7)]

    def pv_panel(p, v, left, right, pv, j, first):
        # Keep the four output strips live across all seven KV panels.
        a = left.next()
        pl.move(a, p, offset=[0, j * 128])
        for d in pl.range(4):
            b = right.next()
            pl.move(b, v, offset=[0, d * 128])
            if first:
                pl.matmul(pv[d], a, b)
            else:
                pl.matmul_acc(pv[d], pv[d], a, b)

    @pl.vector_function
    def store_local_probabilities(src, dst, valid, r: pl.DT_INT64, inverse, mask):
        # Round before multiplying by the count to match repeated BF16
        # probabilities. Pack pairs directly into the NZ layout used by PV.
        hp = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
        for j in pl.range(7):
            p = vf.mul(vf.load_align(src, [j * 32 + r, 0]), inverse, mask)
            lo = vf.astype(
                p,
                mask,
                dtype=dtype,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
            v = vf.load_align(valid, j * 128)
            multiplicity = vf.astype(
                v, mask, dtype=FP32, round_mode=pl.VFRoundMode.CAST_RINT
            )
            rounded = vf.astype(lo, mask, dtype=FP32)
            lo = vf.astype(
                vf.mul(rounded, multiplicity, mask),
                mask,
                dtype=dtype,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
            p = vf.mul(vf.load_align(src, [j * 32 + r, 64]), inverse, mask)
            hi = vf.astype(
                p,
                mask,
                dtype=dtype,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
            v = vf.load_align(valid, j * 128 + 64)
            multiplicity = vf.astype(
                v, mask, dtype=FP32, round_mode=pl.VFRoundMode.CAST_RINT
            )
            rounded = vf.astype(hi, mask, dtype=FP32)
            hi = vf.astype(
                vf.mul(rounded, multiplicity, mask),
                mask,
                dtype=dtype,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
            packed, _ = vf.de_interleave(lo, hi)
            vf.store_align(
                dst + j * 4096 + r * 16,
                packed,
                hp,
                data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=32,
            )

    @pl.vector_function
    def normalize_rows(src, dst, valid, sink_tile, head: pl.DT_INT64):
        # The seven contiguous [32, 128] panels share a single row maximum
        # and denominator. Count duplicates in both the denominator and PV.
        mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        neutral = vf.full(-1.7e38, mask, dtype=FP32)
        zero = vf.full(0.0, mask, dtype=FP32)
        for r in pl.range(32):
            sink_reg = vf.load_align(sink_tile, [0, head + r], dist=pl.LoadDist.BRC_B32)
            lane_max = sink_reg
            for part in pl.range(7):
                v = vf.load_align(valid, part * 128)
                active = vf.ne(v, 0, mask)
                x = vf.load_align(src, [part * 32 + r, 0])
                safe = vf.select(x, neutral, active)
                lane_max = vf.max(lane_max, safe, mask)
                v = vf.load_align(valid, part * 128 + 64)
                active = vf.ne(v, 0, mask)
                x = vf.load_align(src, [part * 32 + r, 64])
                safe = vf.select(x, neutral, active)
                lane_max = vf.max(lane_max, safe, mask)
            maximum = vf.reduce_max(lane_max, mask)
            peak = vf.full(maximum, mask)
            lane_sum = vf.full(0.0, mask, dtype=FP32)
            for part in pl.range(7):
                v = vf.load_align(valid, part * 128)
                active = vf.ne(v, 0, mask)
                x = vf.load_align(src, [part * 32 + r, 0])
                safe = vf.select(x, peak, active)
                e = vf.exp(vf.sub(safe, peak, mask), mask)
                masked = vf.select(e, zero, active)
                multiplicity = vf.astype(
                    v, mask, dtype=FP32, round_mode=pl.VFRoundMode.CAST_RINT
                )
                lane_sum = vf.add(lane_sum, vf.mul(masked, multiplicity, mask), mask)
                vf.store_align(src, masked, mask, [part * 32 + r, 0])
                v = vf.load_align(valid, part * 128 + 64)
                active = vf.ne(v, 0, mask)
                x = vf.load_align(src, [part * 32 + r, 64])
                safe = vf.select(x, peak, active)
                e = vf.exp(vf.sub(safe, peak, mask), mask)
                masked = vf.select(e, zero, active)
                multiplicity = vf.astype(
                    v, mask, dtype=FP32, round_mode=pl.VFRoundMode.CAST_RINT
                )
                lane_sum = vf.add(lane_sum, vf.mul(masked, multiplicity, mask), mask)
                vf.store_align(src, masked, mask, [part * 32 + r, 64])
            vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
            total = vf.reduce_sum(lane_sum, mask)
            denominator = vf.add(
                vf.full(total, mask), vf.exp(vf.sub(sink_reg, peak, mask), mask), mask
            )
            inverse = vf.div(vf.full(1.0, mask, dtype=FP32), denominator, mask)
            store_local_probabilities(src, dst, valid, r, inverse, mask)

    def first_scores(core, x, y, l1, l0, scores):
        q, kv, kt = l1
        left, right, qk, _pv = l0
        # With one token, finish on panels 0,1 so PV can reuse them.
        # Otherwise leave 5,6 in L1 for the next query.
        pl.load(q.current(), x, [core, 0, 0], order=[1, 2])
        for j in pl.range(7):
            kpanel = j if batch > 32 else (j + 2) % 7
            slot = j % 2 if batch > 32 else (j + 1) % 2
            pl.load(kv[slot], y, [0, kpanel * 128, 0], order=[1, 2])
            acc = qk.next()
            pl.gemm(acc, q.current(), kt[slot], l0a=left, l0b=right, splitk=128)
            pl.move(scores[kpanel], acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
        pl.system.set_cross_core(
            pipe=pl.PipeType.FIX, event_id=score_ready, sync_mode=sync_scope
        )

    def stage_next_scores(token, groups, x, y, l1, l0, scores):
        q, kv, kt = l1
        left, right, qk, _pv = l0
        if token + groups < batch:
            pl.load(q.current(), x, [token + groups, 0, 0], order=[1, 2])
            # While the AIVs own the score UB, stage panels 5,6,0,1
            # for the next token in the lower 128 KiB of L0C.
            for j in pl.range(4):
                slot = ((j + 5) % 7) % 2
                if j >= 2:
                    pl.load(kv[slot], y, [0, (j - 2) * 128, 0], order=[1, 2])
                pl.gemm(
                    qk[j],
                    q.current(),
                    kt[slot],
                    l0a=left,
                    l0b=right,
                    splitk=128,
                )
            pl.system.wait_cross_core(
                pipe=pl.PipeType.FIX, event_id=score_free, sync_mode=sync_scope
            )
            for j in pl.range(4):
                pl.move(
                    scores[(j + 5) % 7],
                    qk[j],
                    acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                )
        elif batch > 32:
            pl.load(kv[0], y, [0, 0, 0], order=[1, 2])
            pl.load(kv[1], y, [0, 128, 0], order=[1, 2])

    def accumulate_values(token, groups, y, l1, l0, scores, p_l1, out):
        q, kv, kt = l1
        left, right, qk, pv = l0
        pl.system.wait_cross_core(
            pipe=pl.PipeType.MTE1, event_id=prob_ready, sync_mode=sync_scope
        )
        pv_panel(p_l1.current(), kv[0], left, right, pv, 0, True)
        pv_panel(p_l1.current(), kv[1], left, right, pv, 1, False)
        for j in pl.range(2, 7):
            pl.load(kv[j % 2], y, [0, j * 128, 0], order=[1, 2])
            pv_panel(p_l1.current(), kv[j % 2], left, right, pv, j, False)
            # Share panels 2..4 with the next QK. Start its softmax
            # as soon as panel 4 is ready, overlapping PV panels 5..6.
            if token + groups < batch and j < 5:
                acc = qk.next()
                pl.gemm(acc, q.current(), kt[j % 2], l0a=left, l0b=right, splitk=128)
                pl.move(
                    scores[j],
                    acc,
                    acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                )
                if j == 4:
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX,
                        event_id=score_ready,
                        sync_mode=sync_scope,
                    )
        if token + groups < batch:
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE1, event_id=prob_free, sync_mode=sync_scope
            )
        for d in pl.range(4):
            pl.store(out, pv[d], [token, 0, d * 128], order=[1, 2])

    def local_l1():
        q = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, 512],
                dtype=dtype,
                layout=pl.NZ,
                target_memory=pl.MemorySpace.Mat,
            ),
            addrs=0,
            depth=1,
            mutex_ids=[1],
        )
        kv = pl.make_tile_group(
            type=pl.TileType(
                shape=[128, 512],
                dtype=dtype,
                layout=pl.NZ,
                target_memory=pl.MemorySpace.Mat,
            ),
            addrs=kv_addrs,
            depth=2,
            mutex_ids=[2, 3],
        )
        # The NZ and ZN views use the same mutexes and L1 addresses.
        kt = pl.make_tile_group(
            type=pl.TileType(
                shape=[512, 128],
                dtype=dtype,
                layout=pl.ZN,
                target_memory=pl.MemorySpace.Mat,
            ),
            addrs=kv_addrs,
            depth=2,
            mutex_ids=[2, 3],
        )
        return q, kv, kt

    def local_l0():
        left = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, 128],
                dtype=dtype,
                compact=1,
                target_memory=pl.MemorySpace.Left,
            ),
            addrs=[0, 16384],
            depth=2,
            mutex_ids=[4, 5],
        )
        right = pl.make_tile_group(
            type=pl.TileType(
                shape=[128, 128],
                dtype=dtype,
                compact=1,
                target_memory=pl.MemorySpace.Right,
            ),
            addrs=[0, 32768],
            depth=2,
            mutex_ids=[6, 7],
        )
        qk = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, 128],
                dtype=FP32,
                compact=1,
                target_memory=pl.MemorySpace.Acc,
            ),
            addrs=[0, 32768, 65536, 98304],
            depth=4,
            mutex_ids=[8, 9, 14, 15],
        )
        pv = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, 128],
                dtype=FP32,
                compact=1,
                target_memory=pl.MemorySpace.Acc,
            ),
            addrs=[131072, 163840, 196608, 229376],
            depth=4,
            mutex_ids=[10, 11, 12, 13],
        )
        return left, right, qk, pv

    def local_softmax(core, groups, sub, valid, sinks, p_l1):
        # View the seven FIXP destinations as one panel-major buffer.
        # The score and probability handshakes guard both aliased views.
        score = pl.make_tile_group(
            type=pl.TileType(
                shape=[224, 128], dtype=FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=0,
            depth=1,
            mutex_ids=None,
        )
        p_nz = pl.make_tile_group(
            type=pl.TileType(
                shape=[32, 896],
                dtype=dtype,
                layout=pl.NZ,
                target_memory=pl.MemorySpace.Vec,
            ),
            addrs=112 * 1024,
            depth=1,
            mutex_ids=[20],
        )
        count = _ub_tiles([1, 896], pl.DT_INT32, 168 * 1024, [21])
        sink = _ub_tiles([1, 64], FP32, 172 * 1024, [22])
        table = pl.make_tensor(sinks, [1, 64])
        pl.load(sink.current(), table, [0, 0])
        for token in pl.range(core, batch, groups):
            pl.load(count.current(), valid, [token, 0])
            pl.system.wait_cross_core(
                pipe=pl.PipeType.V, event_id=score_ready, sync_mode=sync_scope
            )
            normalize_rows(
                score.current(),
                p_nz.current(),
                count.current(),
                sink.current(),
                sub * 32,
            )
            if token + groups < batch:
                pl.system.set_cross_core(
                    pipe=pl.PipeType.V, event_id=score_free, sync_mode=sync_scope
                )
            if token != core:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE3, event_id=prob_free, sync_mode=sync_scope
                )
            pl.insert(p_l1.current(), p_nz.current(), [sub * 32, 0])
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE3, event_id=prob_ready, sync_mode=sync_scope
            )

    def local_attention(valid, x_ptr, y, sinks, output_ptr):
        groups = pl.get_block_num()
        core = pl.get_block_idx() // pl.get_subblock_num()
        sub = pl.get_subblock_idx()
        # Per AIV, reserve 112 KiB of UB for FP32 scores, then 56 KiB
        # for BF16 probabilities. P occupies 112 KiB of L1 after Q and KV.
        scores = pl.make_tile_group(
            type=pl.TileType(
                shape=[32, 128], dtype=FP32, target_memory=pl.MemorySpace.Vec
            ),
            addrs=score_addrs,
            depth=7,
            mutex_ids=None,
        )
        p_l1 = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, 896],
                dtype=dtype,
                layout=pl.NZ,
                target_memory=pl.MemorySpace.Mat,
            ),
            addrs=320 * 1024,
            depth=1,
            mutex_ids=None,
        )
        with pl.section_cube():
            x = pl.make_tensor(x_ptr, [batch, 64, 512])
            out = pl.make_tensor(output_ptr, [batch, 64, 512])
            l1 = local_l1()
            l0 = local_l0()
            first_scores(core, x, y, l1, l0, scores)
            for token in pl.range(core, batch, groups):
                stage_next_scores(token, groups, x, y, l1, l0, scores)
                accumulate_values(token, groups, y, l1, l0, scores, p_l1, out)
        with pl.section_vector():
            local_softmax(core, groups, sub, valid, sinks, p_l1)

    return local_attention


def _panel_widths(t, heads, keys, shared_pool):
    """Choose QK and PV widths from the number of query rows sharing each KV tile."""
    short_batch = 4 <= t <= 16 and heads <= 16 and keys <= 1024
    wide_pool = 768 < keys <= 1024 and heads < 64 and t * heads >= 512
    wide_pv = (heads == 64 or wide_pool) if shared_pool else short_batch
    pv_width = 128 if wide_pv else 64
    if t == 1 and keys <= 1024:
        return 64, pv_width
    return (256 if wide_pv and keys <= 1024 else 128), pv_width


def _attention_waves(t, heads, shared_pool, score_tiles):
    """Keep every wave aligned to 32 QK tasks for stable L1 ownership."""
    norm_rows = min(8, t * heads // 64) if shared_pool and t % 32 == 0 else 1
    wave_rows = 2048 if t * heads >= 4096 else 1024
    waves = 1
    if shared_pool and t * heads % wave_rows == 0 and score_tiles == 4:
        waves = t * heads // wave_rows
    return norm_rows, waves


def _make_sparse_attention(layout):
    """Build the QK, softmax and PV stages for a fixed cache layout."""
    t, heads, keys = layout.tokens, layout.heads, layout.keys
    kw, kc = layout.widths
    nw, pw, sw = layout.window
    nc, pc, sc = layout.compressed
    shared_pool, prepared_pool = layout.shared_pool, layout.prepared_pool
    predecode = layout.predecode
    batch, rows, features, channels = t, heads, D, D
    window_rows = nw * pw
    dtype = pl.DT_BF16
    slab_rows = 8 if t == 1 and keys <= 1024 else 16
    raw_addrs = [i * 1024 for i in range(slab_rows)]
    qk_width, pv_width = _panel_widths(t, heads, keys, shared_pool)
    # Two 32 KiB L0B slots let MTE1 stage the next K slice during MMA.
    # QK and PV reuse both slots after the last attention barrier.
    double_buffer = qk_width == 256 and shared_pool and t >= 32
    # With ping-pong buffering the upper 256 KiB of L1 hold a KV tile.
    # With more than one tile per core the lower half alternates two Q tiles,
    # then two probability tiles after the QK barrier.
    ping_pong = double_buffer and t * heads > 512
    qk_step = 64 if double_buffer else (256 if qk_width == 64 else 128)
    panel = min(keys, 1024)
    kv_bank_rows = max(panel, qk_width * features // pv_width)
    pv_step = 128 if double_buffer else min(panel, 256)
    reuse_l1 = shared_pool and t > 16
    coalesce_queries = reuse_l1 and heads < 64
    cube_batches = 1 if coalesce_queries else batch
    cube_rows = batch * rows if coalesce_queries else rows
    m_tiles = (cube_rows + 63) // 64
    score_tiles = (keys + qk_width - 1) // qk_width
    output_tiles = channels // pv_width

    norm_rows, waves = _attention_waves(t, heads, shared_pool, score_tiles)
    # Retain V only when every subsequent task uses the same output panel.
    prefetch_values = reuse_l1 and keys == panel and DECODE_GRID % output_tiles == 0
    qk_wave = cube_batches * m_tiles * score_tiles // waves
    norm_wave = batch * rows // norm_rows // waves

    @pl.vector_function
    def store_probabilities(src, dst, valid, r: pl.DT_INT64, inverse, mask):
        """Round before weighting so duplicate indices retain their BF16 semantics."""
        for c in pl.range(keys // 64):
            masked = vf.load_align(src, [r, c * 64])
            p = vf.mul(masked, inverse, mask)
            narrowed = vf.astype(
                p,
                mask,
                dtype=dtype,
                layout=pl.CastLayout.ZERO,
                round_mode=pl.VFRoundMode.CAST_RINT,
            )
            if shared_pool:
                v = vf.load_align(valid, c * 64)
                multiplicity = vf.astype(
                    v, mask, dtype=FP32, round_mode=pl.VFRoundMode.CAST_RINT
                )
                rounded = vf.astype(narrowed, mask, dtype=FP32)
                narrowed = vf.astype(
                    vf.mul(rounded, multiplicity, mask),
                    mask,
                    dtype=dtype,
                    layout=pl.CastLayout.ZERO,
                    round_mode=pl.VFRoundMode.CAST_RINT,
                )
            vf.store_align(dst, narrowed, mask, [r, c * 64], dist=pl.StoreDist.PACK_B32)

    @pl.vector_function
    def normalize_rows(src, dst, valid, sink_tile, head: pl.DT_INT64):
        # Shared-pool masks hold occurrence counts, which preserve duplicate
        # indices in the softmax denominator and the weighted value sum.
        mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        neutral = vf.full(-1.7e38, mask, dtype=FP32)
        zero = vf.full(0.0, mask, dtype=FP32)
        for r in pl.range(norm_rows):
            sink_reg = vf.load_align(sink_tile, [0, head + r], dist=pl.LoadDist.BRC_B32)
            lane_max = sink_reg
            for c in pl.range(keys // 64):
                v = vf.load_align(valid, c * 64)
                active = vf.ne(v, 0, mask)
                x = vf.load_align(src, [r, c * 64])
                safe = vf.select(x, neutral, active)
                lane_max = vf.max(lane_max, safe, mask)
            maximum = vf.reduce_max(lane_max, mask)
            peak = vf.full(maximum, mask)
            lane_sum = vf.full(0.0, mask, dtype=FP32)
            for c in pl.range(keys // 64):
                v = vf.load_align(valid, c * 64)
                active = vf.ne(v, 0, mask)
                x = vf.load_align(src, [r, c * 64])
                safe = vf.select(x, peak, active)
                e = vf.exp(vf.sub(safe, peak, mask), mask)
                masked = vf.select(e, zero, active)
                if shared_pool:
                    multiplicity = vf.astype(
                        v, mask, dtype=FP32, round_mode=pl.VFRoundMode.CAST_RINT
                    )
                    lane_sum = vf.add(
                        lane_sum, vf.mul(masked, multiplicity, mask), mask
                    )
                else:
                    lane_sum = vf.add(lane_sum, masked, mask)
                vf.store_align(src, masked, mask, [r, c * 64])
            vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
            total = vf.reduce_sum(lane_sum, mask)
            denominator = vf.add(
                vf.full(total, mask), vf.exp(vf.sub(sink_reg, peak, mask), mask), mask
            )
            inverse = vf.div(vf.full(1.0, mask, dtype=FP32), denominator, mask)
            store_probabilities(src, dst, valid, r, inverse, mask)

    def query_tiles():
        """The mutex list sets the buffer depth for Q, P and their L0A slices."""
        x_g = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, features], dtype=dtype, target_memory=pl.MemorySpace.Mat
            ),
            addrs=[0, 65536] if ping_pong else 0,
            mutex_ids=[1, 19] if ping_pong else [1],
        )
        left = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, qk_step],
                dtype=dtype,
                target_memory=pl.MemorySpace.Left,
                compact=1,
            ),
            addrs=[0, 8192] if double_buffer else 0,
            mutex_ids=[4, 14] if double_buffer else [4],
        )
        probability_g = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, panel], dtype=dtype, target_memory=pl.MemorySpace.Mat
            ),
            addrs=[0, 128 * 1024]
            if ping_pong
            else (
                128 * features + 2 * pv_width * kv_bank_rows
                if pv_width >= 128
                else 384 * features
            ),
            mutex_ids=[8, 18] if ping_pong else [8],
        )
        pv_left = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, pv_step],
                dtype=dtype,
                target_memory=pl.MemorySpace.Left,
                compact=1,
            ),
            addrs=[16384, 16384 + 128 * pv_step] if double_buffer else 128 * qk_step,
            mutex_ids=[11, 15] if double_buffer else [11],
        )
        return x_g, left, probability_g, pv_left

    def kv_l1_tiles():
        """Alias K and V across the QK-to-PV barrier on wide panels."""
        if pv_width >= 128:
            # The QK-to-PV barriers separate the two uses of this L1 bank.
            kv_bank = pl.make_tile_group(
                type=pl.TileType(
                    shape=[kv_bank_rows, pv_width],
                    dtype=dtype,
                    target_memory=pl.MemorySpace.Mat,
                ),
                addrs=256 * 1024 if ping_pong else 128 * features,
                mutex_ids=[2],
                depth=1,
            )
            y_g = pl.reinterpret(kv_bank, shape=[qk_width, features])
            value_g = pl.reinterpret(kv_bank, shape=[panel, pv_width])
        else:
            y_g = pl.make_tile_group(
                type=pl.TileType(
                    shape=[qk_width, features],
                    dtype=dtype,
                    target_memory=pl.MemorySpace.Mat,
                ),
                addrs=128 * features,
                mutex_ids=[3],
                depth=1,
            )
            value_g = pl.make_tile_group(
                type=pl.TileType(
                    shape=[panel, pv_width],
                    dtype=dtype,
                    target_memory=pl.MemorySpace.Mat,
                ),
                addrs=384 * features + 128 * panel,
                mutex_ids=[9],
                depth=1,
            )
        return y_g, value_g

    def kv_l0_tiles():
        if pv_width >= 128:
            right_bank = pl.make_tile_group(
                type=pl.TileType(
                    shape=[pv_step, pv_width],
                    dtype=dtype,
                    target_memory=pl.MemorySpace.Right,
                    compact=1,
                ),
                addrs=[0, 32768] if double_buffer else 0,
                mutex_ids=[5, 17] if double_buffer else [5],
                depth=2 if double_buffer else 1,
            )
            right = pl.reinterpret(right_bank, shape=[qk_step, qk_width])
            pv_right = right_bank
        else:
            right = pl.make_tile_group(
                type=pl.TileType(
                    shape=[qk_step, qk_width],
                    dtype=dtype,
                    target_memory=pl.MemorySpace.Right,
                ),
                addrs=0,
                mutex_ids=[6],
                depth=1,
            )
            pv_right = pl.make_tile_group(
                type=pl.TileType(
                    shape=[pv_step, pv_width],
                    dtype=dtype,
                    target_memory=pl.MemorySpace.Right,
                ),
                addrs=32768,
                mutex_ids=[12],
                depth=1,
            )
        return right, pv_right

    def accumulator_tiles():
        acc_g = pl.make_tile_group(
            type=pl.TileType(
                shape=[64, qk_width],
                dtype=FP32,
                target_memory=pl.MemorySpace.Acc,
                compact=1,
            ),
            addrs=[0, 65536] if double_buffer else 0,
            mutex_ids=[7, 16] if double_buffer else [7],
            depth=2 if double_buffer else 1,
        )
        if qk_width == 256:
            pv_acc_g = pl.reinterpret(acc_g, shape=[64, pv_width])
        else:
            pv_acc_g = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, pv_width],
                    dtype=FP32,
                    target_memory=pl.MemorySpace.Acc,
                    compact=1,
                ),
                addrs=32768,
                mutex_ids=[13],
                depth=1,
            )
        return acc_g, pv_acc_g

    def query_key(core, groups, x_ptr, y, scores_ptr, tiles):
        """Produce one wave of scores per MIX barrier, retaining K on its owner."""
        x_g, y_g, left, right, acc_g = tiles
        cube_x = pl.make_tensor(x_ptr, [cube_batches, cube_rows, features])
        cube_scores = pl.make_tensor(scores_ptr, [cube_batches, cube_rows, keys])
        if predecode:
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        if not prepared_pool:
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        for wave in pl.range(waves):
            for task in pl.range(core + wave * qk_wave, (wave + 1) * qk_wave, groups):
                b = task // (m_tiles * score_tiles)
                m0 = ((task // score_tiles) % m_tiles) * 64
                m_valid = pl.min(64, cube_rows - m0)
                n0 = (task % score_tiles) * qk_width
                n_valid = pl.min(qk_width, keys - n0)
                a = x_g.next()
                k_tile = y_g.current()
                acc = acc_g.next()
                pl.set_validshape(a, [m_valid, features])
                pl.set_validshape(acc, [m_valid, n_valid])
                pl.set_validshape(k_tile, [n_valid, features])
                pl.load(a, cube_x, [b, m0, 0], order=[1, 2])
                # With an even grid, this AIC owns the same pool panel
                # across all its query tiles. Keep the panel in L1.
                if not reuse_l1 or groups % score_tiles != 0 or task == core:
                    pl.load(k_tile, y, [0 if shared_pool else b, n0, 0], order=[1, 2])
                pl.gemm(
                    acc,
                    a,
                    k_tile,
                    l0a=left,
                    l0b=right,
                    m=m_valid,
                    n=n_valid,
                    trans_b=True,
                    splitk=qk_step,
                )
                pl.store(cube_scores, acc, [b, m0, n0], order=[1, 2])

            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    def full_panels(cube_probs, values, offsets, tiles, m_valid):
        b, m0, d0 = offsets
        p, v, acc, pv_left, pv_right = tiles
        for part in pl.range(keys // panel):
            pl.set_validshape(p, [m_valid, panel])
            pl.set_validshape(v, [panel, pv_width])
            pl.load(p, cube_probs, [b, m0, part * panel], order=[1, 2])
            if not prefetch_values:
                pl.load(
                    v,
                    values,
                    [0 if shared_pool else b, part * panel, d0],
                    order=[1, 2],
                )
            if part == 0:
                pl.gemm(
                    acc,
                    p,
                    v,
                    l0a=pv_left,
                    l0b=pv_right,
                    m=m_valid,
                    splitk=pv_step,
                )
            else:
                pl.gemm(
                    acc,
                    p,
                    v,
                    l0a=pv_left,
                    l0b=pv_right,
                    m=m_valid,
                    splitk=pv_step,
                    init=False,
                )

    def probability_value(core, groups, probabilities_ptr, values, output_ptr, tiles):
        probability_g, value_g, pv_left, pv_right, pv_acc_g = tiles
        cube_probs = pl.make_tensor(probabilities_ptr, [cube_batches, cube_rows, keys])
        cube_out = pl.make_tensor(output_ptr, [cube_batches, cube_rows, channels])
        # Prefetch V while the last score wave is being normalized.
        if prefetch_values and core < cube_batches * m_tiles * output_tiles:
            out_col = (core % output_tiles) * pv_width
            pl.load(value_g.current(), values, [0, 0, out_col], order=[1, 2])
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        for task in pl.range(core, cube_batches * m_tiles * output_tiles, groups):
            b = task // (m_tiles * output_tiles)
            m0 = ((task // output_tiles) % m_tiles) * 64
            m_valid = pl.min(64, cube_rows - m0)
            d0 = (task % output_tiles) * pv_width
            p = probability_g.next()
            v = value_g.current()
            acc = pv_acc_g.next()
            pl.set_validshape(acc, [m_valid, pv_width])
            pv_tiles = (p, v, acc, pv_left, pv_right)
            full_panels(cube_probs, values, (b, m0, d0), pv_tiles, m_valid)
            if keys % panel != 0:
                tail = keys % panel
                start = keys - tail
                pl.set_validshape(p, [m_valid, tail])
                pl.set_validshape(v, [tail, pv_width])
                pl.load(p, cube_probs, [b, m0, start], order=[1, 2])
                pl.load(
                    v,
                    values,
                    [0 if shared_pool else b, start, d0],
                    order=[1, 2],
                )
                pl.gemm(
                    acc,
                    p,
                    v,
                    l0a=pv_left,
                    l0b=pv_right,
                    m=m_valid,
                    k=tail,
                    splitk=pv_step,
                    init=False,
                )
            pl.store(cube_out, acc, [b, m0, d0], order=[1, 2])

    def attention_cube(core, groups, x_ptr, values, workspace, output_ptr):
        scores_ptr, probabilities_ptr = workspace
        x_g, left, probability_g, pv_left = query_tiles()
        y_g, value_g = kv_l1_tiles()
        right, pv_right = kv_l0_tiles()
        acc_g, pv_acc_g = accumulator_tiles()
        qk = (x_g, y_g, left, right, acc_g)
        pv = (probability_g, value_g, pv_left, pv_right, pv_acc_g)
        query_key(core, groups, x_ptr, values, scores_ptr, qk)
        probability_value(core, groups, probabilities_ptr, values, output_ptr, pv)

    def predecode_cache(vec, groups, cmp, decoded):
        single_raw = _ub_tiles([1, 320], pl.DT_UINT8, 33024, [20])
        single_sc = pl.reinterpret(single_raw, shape=[1, 160], dtype=pl.DT_BF16)
        single_out = _ub_tiles([1, 512], pl.DT_BF16, 33792, [21])
        for index in pl.range(vec, nc * pc, groups * 2):
            pl.load(single_raw.current(), cmp, [index // pc, (index % pc) * 320])
            dst = single_out.current()
            decode_compressed_slab(
                single_raw.current(), single_sc.current(), dst, 0, False, 0
            )
            pl.store(decoded, dst, [index, 0])
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    def decode_shared_cache(vec, groups, caches, values, slab_group):
        window, compressed = caches
        window_records = pl.make_tensor(window, [nw, pw, 544], [sw, 544, 1])
        compressed_records = pl.make_tensor(compressed, [nc, pc, 320], [sc, 320, 1])
        raw = _ub_tiles([slab_rows, 544], pl.DT_UINT8, 0, [16])
        views = _pool_views(raw, slab_rows)
        for block in pl.range(vec, keys // slab_rows, groups * 2):
            col = block * slab_rows
            slab = slab_group.current()
            _decode_slab(
                window_records,
                compressed_records,
                views,
                slab,
                (window_rows, pw, pc),
                col,
                slab_rows,
            )
            pl.store(values, slab, [0, col, 0], order=[1, 2])

    def gather_window(win, idx_tile, mask_part, slab, views):
        raw, fp8_views, scale_views = views
        for j in pl.range(slab_rows):
            idx = pl.getval(idx_tile, j)
            if idx >= 0 and idx < nw * pw:
                pl.set_validshape(raw[j], [1, 544])
                pl.load(raw[j], win, [idx // pw, (idx % pw) * 544])
                pl.setval(mask_part, j, 1)
            else:
                pl.setval(mask_part, j, 0)
        for j in pl.range(slab_rows):
            idx = pl.getval(idx_tile, j)
            if idx >= 0 and idx < nw * pw:
                decode_window_slab(
                    fp8_views[j],
                    scale_views[j],
                    slab,
                    j * 512,
                    False,
                    0,
                )
            else:
                zero_slab_row(slab, j * 512)

    def gather_compressed(cmp, decoded, idx_tile, mask_part, slab, views):
        raw, decoded_views, scale_views = views
        for j in pl.range(slab_rows):
            idx = pl.getval(idx_tile, j)
            if idx >= 0 and idx < nc * pc:
                if predecode:
                    pl.load(decoded_views[j], decoded, [idx, 0])
                else:
                    pl.set_validshape(raw[j], [1, 320])
                    pl.load(raw[j], cmp, [idx // pc, (idx % pc) * 320])
                pl.setval(mask_part, j, 1)
            else:
                pl.setval(mask_part, j, 0)
        for j in pl.range(slab_rows):
            idx = pl.getval(idx_tile, j)
            if idx >= 0 and idx < nc * pc:
                if predecode:
                    copy_slab_row(decoded_views[j], slab, j * 512)
                else:
                    decode_compressed_slab(
                        raw[j], scale_views[j], slab, j * 512, False, 0
                    )
            else:
                zero_slab_row(slab, j * 512)

    def gather_indexed_cache(
        vec, groups, win, cmp, decoded, wi, ci, valid, values, slab_group
    ):
        raw = pl.make_tile_group(
            type=pl.TileType(
                shape=[1, 1024], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
            ),
            addrs=raw_addrs,
            mutex_ids=list(range(slab_rows)),
            depth=slab_rows,
        )
        decoded_views = pl.reinterpret(raw, shape=[1, 512], dtype=pl.DT_BF16)
        fp8_views = pl.reinterpret(raw, shape=[1, 1024], dtype=pl.DT_FP8E4M3FN)
        scale_views = pl.reinterpret(raw, shape=[1, 512], dtype=pl.DT_BF16)
        index_group = _ub_tiles([1, slab_rows], pl.DT_INT32, 32768, [18])
        mask_group = _ub_tiles([1, slab_rows], pl.DT_INT32, 32832, [19])
        window_views = (raw, fp8_views, scale_views)
        compressed_views = (raw, decoded_views, scale_views)
        for block in pl.range(vec, t * keys // slab_rows, groups * 2):
            token = (block * slab_rows) // keys
            col = (block * slab_rows) % keys
            idx_tile = index_group.current()
            mask_part = mask_group.current()
            slab = slab_group.current()
            if col < kw:
                pl.load(idx_tile, wi, [token, col])
                gather_window(win, idx_tile, mask_part, slab, window_views)
            else:
                pl.load(idx_tile, ci, [token, col - kw])
                gather_compressed(
                    cmp, decoded, idx_tile, mask_part, slab, compressed_views
                )
            pl.store(values, slab, [token, col, 0], order=[1, 2])
            pl.store(valid, mask_part, [token, col])

    def prepare_values(
        vec, groups, caches, wi, ci, valid, decoded_ptr, values, valid_g
    ):
        slab_group = _ub_tiles([slab_rows, 512], pl.DT_BF16, 16384, [17])
        if shared_pool:
            decode_shared_cache(vec, groups, caches, values, slab_group)
            for token in pl.range(vec, t, groups * 2):
                counts = valid_g.current()
                _count_pool_indices[128](
                    wi, ci, counts, token, kw, kc, window_rows, nc * pc
                )
                pl.store(valid, counts, [token, 0])
        else:
            window, compressed = caches
            win = pl.make_tensor(window, [nw, pw * 544], [sw, 1])
            cmp = pl.make_tensor(compressed, [nc, pc * 320], [sc, 1])
            decoded = pl.make_tensor(decoded_ptr, [nc * pc if predecode else 1, D])
            if predecode:
                predecode_cache(vec, groups, cmp, decoded)
            gather_indexed_cache(
                vec, groups, win, cmp, decoded, wi, ci, valid, values, slab_group
            )
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    def normalize_waves(vec, groups, workspace, valid, sinks, valid_g):
        scores_ptr, probabilities_ptr = workspace
        scores = pl.make_tensor(scores_ptr, [batch, rows, keys])
        probabilities = pl.make_tensor(probabilities_ptr, [batch, rows, keys])
        score_g = _ub_tiles([norm_rows, keys], FP32, 34816, [23])
        norm_probability_g = _ub_tiles(
            [norm_rows, keys], dtype, 34816 + 4 * norm_rows * keys, [24]
        )
        sink_g = _ub_tiles([1, rows], FP32, 34816 + (6 * norm_rows + 4) * keys, [26])
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        sink_table = pl.make_tensor(sinks, [1, rows])
        pl.load(sink_g.current(), sink_table, [0, 0])
        for wave in pl.range(waves):
            for task in pl.range(
                vec + wave * norm_wave, (wave + 1) * norm_wave, groups * 2
            ):
                b = task // (rows // norm_rows)
                row = (task % (rows // norm_rows)) * norm_rows
                src = score_g.current()
                dst = norm_probability_g.current()
                pl.load(src, scores, [b, row, 0], order=[1, 2])
                selected = valid_g.current()
                pl.load(selected, valid, [b, 0])
                normalize_rows(src, dst, selected, sink_g.current(), row)
                pl.store(probabilities, dst, [b, row, 0], order=[1, 2])

            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    def sparse_attention(
        caches,
        wi,
        ci,
        valid,
        decoded_ptr,
        x_ptr,
        y,
        sinks,
        workspace,
        output_ptr,
    ):
        groups = pl.get_block_num()
        core = pl.get_block_idx() // pl.get_subblock_num()
        vec = pl.get_block_idx()
        with pl.section_cube():
            attention_cube(core, groups, x_ptr, y, workspace, output_ptr)
        with pl.section_vector():
            valid_g = _ub_tiles(
                [1, keys], pl.DT_INT32, 34816 + 6 * norm_rows * keys, [25]
            )
            if not prepared_pool:
                prepare_values(
                    vec, groups, caches, wi, ci, valid, decoded_ptr, y, valid_g
                )
            normalize_waves(vec, groups, workspace, valid, sinks, valid_g)

    return sparse_attention


def _attention_layout(t, attention, strategy):
    """Choose one attention path before allocating its temporary buffers."""
    if strategy not in ("auto", "indexed", "predecode"):
        raise ValueError("invalid compressed cache decode strategy")
    window, compressed = attention.window, attention.compressed
    widths = (attention.wi.shape[1], attention.ci.shape[1])
    width = sum(widths)
    nw, pw = window.shape[:2]
    nc, pc = compressed.shape[:2]
    window_rows, compressed_rows = nw * pw, nc * pc
    pool_rows = window_rows + compressed_rows
    aligned = pw % 16 == 0 and window_rows % 128 == 0 and compressed_rows % 128 == 0
    fits_pool = pool_rows <= (4096 if t <= 16 else 1024) and pool_rows * 2 <= 3 * width
    shared_pool = strategy == "auto" and t >= 4 and aligned and fits_pool
    # Wider index lists are counted during attention instead of projection.
    prepared_pool = shared_pool and width <= 1024
    predecode = strategy == "predecode" or (
        strategy == "auto"
        and not shared_pool
        and t >= 16
        and t * widths[1] >= 2 * compressed_rows
    )
    return _AttentionLayout(
        t,
        attention.sink.shape[1],
        widths,
        (nw, pw, window.stride(0)),
        (nc, pc, compressed.stride(0)),
        pool_rows if shared_pool else width,
        shared_pool,
        prepared_pool,
        predecode,
    )


def _prepare_attention(attention, layout, out):
    """Share the projected cache and counts directly with attention."""
    t, h, k = layout.tokens, layout.heads, layout.keys
    device = attention.window.device
    nc, pc, _ = layout.compressed
    valid = torch.empty((t, k), dtype=torch.int32, device=device)
    values = torch.empty(
        (layout.value_batches, k, D), dtype=torch.bfloat16, device=device
    )
    # Pass existing, type-matched pointers for unused JIT arguments.
    decoded = values
    if layout.predecode:
        decoded = torch.empty((nc * pc, D), dtype=torch.bfloat16, device=device)
    if layout.local:
        scores, probs = attention.sink, values
    else:
        scores = torch.empty((t, h, k), dtype=torch.float32, device=device)
        probs = torch.empty_like(scores, dtype=torch.bfloat16)
    if out is None:
        out = torch.empty((t, h, D), dtype=torch.bfloat16, device=device)
    args = (
        attention.window,
        attention.compressed,
        valid,
        decoded,
        values,
        attention.sink.reshape(-1),
        scores,
        probs,
        out,
    )
    return out, args


@cache
def _make_mega_mla_kernel(layout, routing):
    """Specialize all three stages together. Only mega_mla_kernel is launched."""
    tokens, heads, keys = layout.tokens, layout.heads, layout.keys
    window_width, compressed_width = layout.widths
    value_batches = layout.value_batches
    resolve_routes = (
        _make_routing_stage(tokens, routing) if routing is not None else None
    )
    local = layout.local
    attention = (
        _make_local_attention(tokens) if local else _make_sparse_attention(layout)
    )

    @pl.jit(
        arch="3510",
        auto_mutex=True,
        compile_timeout=300,
        tiling_key=MegaMlaProjectionTilingKey,
    )
    def mega_mla_kernel(
        hidden: pl.Tensor[[pl.DYNAMIC, H], pl.DT_BF16],
        x_mx: pl.Ptr[pl.DT_FP8E4M3FN],
        wqa: pl.Tensor[[R, H], pl.DT_FP8E4M3FN, pl.NZ],
        wqb: pl.Tensor[[pl.DYNAMIC, R], pl.DT_FP8E4M3FN, pl.NZ],
        wkv: pl.Tensor[[D, H], pl.DT_FP8E4M3FN, pl.NZ],
        scale_x: pl.Ptr[pl.DT_FP8E8M0],
        scale_qa: pl.Ptr[pl.DT_FP8E8M0],
        scale_qb: pl.Ptr[pl.DT_FP8E8M0],
        scale_kv: pl.Ptr[pl.DT_FP8E8M0],
        norm_qr: pl.Ptr[pl.DT_FP32],
        norm_kv: pl.Ptr[pl.DT_FP32],
        rope_sin: pl.Ptr[pl.DT_FP32],
        rope_cos: pl.Ptr[pl.DT_FP32],
        query: pl.Ptr[pl.DT_BF16],
        qr: pl.Ptr[pl.DT_FP8E4M3FN],
        scale_qr: pl.Ptr[pl.DT_FP8E8M0],
        projection_workspace: pl.Ptr[pl.DT_UINT8],
        window_cache: pl.Ptr[pl.DT_UINT8],
        compressed_cache: pl.Ptr[pl.DT_UINT8],
        valid_ptr: pl.Ptr[pl.DT_INT32],
        decoded: pl.Ptr[pl.DT_BF16],
        values_ptr: pl.Ptr[pl.DT_BF16],
        sinks: pl.Tensor[[heads], pl.DT_FP32],
        scores: pl.Ptr[pl.DT_FP32],
        probabilities: pl.Ptr[pl.DT_BF16],
        output: pl.Ptr[pl.DT_BF16],
        raw_wi: pl.Ptr[pl.DT_INT32],
        raw_ci: pl.Ptr[pl.DT_INT32],
        raw_slots: pl.Tensor[[tokens], pl.DT_INT32],
        cu_seqlens: pl.Ptr[pl.DT_INT32],
        used: pl.Ptr[pl.DT_INT32],
        window_table: pl.Ptr[pl.DT_INT32],
        compressed_table: pl.Ptr[pl.DT_INT32],
        window_topk: pl.Ptr[pl.DT_INT32],
        compressed_topk: pl.Ptr[pl.DT_INT32],
        window_lengths: pl.Ptr[pl.DT_INT32],
        compressed_lengths: pl.Ptr[pl.DT_INT32],
        batch_ids: pl.Ptr[pl.DT_INT32],
        active_mask: pl.Ptr[pl.DT_INT32],
        wi_ptr: pl.Ptr[pl.DT_INT32],
        ci_ptr: pl.Ptr[pl.DT_INT32],
        slots: pl.Ptr[pl.DT_INT32],
        batches: pl.Tensor[[tokens], pl.DT_INT32],
        active: pl.Tensor[[tokens], pl.DT_INT32],
        tiling: MegaMlaProjectionTiling,
    ):
        """Route requests, project Q and KV, then attend to the updated cache."""
        if resolve_routes is not None:
            metadata = (cu_seqlens, used, batch_ids, active_mask)
            window = (raw_wi, window_table, window_topk, window_lengths, wi_ptr)
            compressed = (
                raw_ci,
                compressed_table,
                compressed_topk,
                compressed_lengths,
                ci_ptr,
            )
            resolve_routes(
                raw_slots, slots, batches, active, metadata, window, compressed
            )

        scales = (scale_x, scale_qa, scale_qb, scale_kv, scale_qr)
        position = (norm_qr, norm_kv, rope_sin, rope_cos, slots, window_cache)
        scratch = (x_mx, query, qr, projection_workspace)
        pool = (compressed_cache, values_ptr, valid_ptr, wi_ptr, ci_ptr)
        tiling_keys = (Heads, DecodePool, PoolT, PoolW, PoolC)  # noqa: F821
        _projection_stage(
            hidden, wqa, wqb, wkv, scales, position, scratch, pool, tiling_keys, tiling
        )
        # Both engines must publish cache writes before reusing the projection tiles.
        with pl.section_cube():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        with pl.section_vector():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

        valid = pl.make_tensor(valid_ptr, [tokens, keys])
        values = pl.make_tensor(values_ptr, [value_batches, keys, D])
        if local:
            attention(valid, query, values, sinks, output)
        else:
            wi = pl.make_tensor(wi_ptr, [tokens, window_width])
            ci = pl.make_tensor(ci_ptr, [tokens, compressed_width])
            caches = (window_cache, compressed_cache)
            workspace = (scores, probabilities)
            attention(
                caches, wi, ci, valid, decoded, query, values, sinks, workspace, output
            )

    return mega_mla_kernel


def mega_mla(
    hidden_states,
    query_norm_weight,
    kv_norm_weight,
    query_down_proj_weight,
    kv_proj_weight,
    query_up_proj_weight,
    query_down_proj_scale,
    kv_proj_scale,
    query_up_proj_scale,
    k_cache,
    extra_k_cache,
    indices_in_kvcache,
    extra_indices_in_kvcache,
    attn_sink,
    rope_cos,
    rope_sin,
    window_cache_slots,
    *,
    out=None,
    topk_length=None,
    extra_topk_length=None,
    block_table=None,
    extra_block_table=None,
    cu_seqlens_qo=None,
    seqused_q=None,
    cache_seqlens=None,
    extra_cache_seqlens=None,
    sequence_metadata=None,
    return_sequence_metadata=False,
    grid=None,
    cmp_decode_strategy="auto",
):
    """Return BF16 attention, updating the original window cache in place."""
    projection = _ProjectionInputs(
        hidden_states,
        query_norm_weight,
        kv_norm_weight,
        query_down_proj_weight,
        kv_proj_weight,
        query_up_proj_weight,
        query_down_proj_scale,
        kv_proj_scale,
        query_up_proj_scale,
    )
    attention = _AttentionInputs(
        k_cache,
        extra_k_cache,
        indices_in_kvcache,
        extra_indices_in_kvcache,
        attn_sink,
        rope_cos,
        rope_sin,
        window_cache_slots,
    )
    route = _RoutingInputs(
        topk_length,
        extra_topk_length,
        block_table,
        extra_block_table,
        cu_seqlens_qo,
        seqused_q,
        cache_seqlens,
        extra_cache_seqlens,
        sequence_metadata,
    )
    batches = _validate_inputs(projection, attention, route, out)
    t = hidden_states.shape[0]
    grid = get_grid(hidden_states.device, grid)
    layout = _attention_layout(t, attention, cmp_decode_strategy)
    routing, metadata, routing_args = _prepare_routing(
        t, attention, route, batches, return_sequence_metadata
    )
    tiling, tiling_keys = _projection_tiling(
        hidden_states, attention, layout.prepared_pool
    )
    operands, scales, norm_rope, scratch = _prepare_projection(projection, attention)
    result, attention_args = _prepare_attention(attention, layout, out)

    mega_mla_kernel = _make_mega_mla_kernel(layout, routing)
    mega_mla_kernel[None, grid, tiling_keys](
        *operands, *scales, *norm_rope, *scratch, *attention_args, *routing_args, tiling
    )
    return (result, metadata) if return_sequence_metadata else result


def clear_caches():
    """Release retained geometry after the caller has destroyed captured graphs.

    The immutable device tiling buffers are deliberately kept until explicit
    cleanup so a graph cannot outlive an automatic LRU eviction.
    """

    for index in range(torch.npu.device_count()):
        torch.npu.synchronize(index)
    _packed_tiling.cache_clear()
    _make_mega_mla_kernel.cache_clear()


mega_mla.clear_caches = clear_caches
