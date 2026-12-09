#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""DeepSeek-V4 MixedQuantSparseFlashMla (quant_mode=1) in native PyPTO-Pro.

Replicates the AscendC ``cann_ops_transformer.mixed_quant_sparse_flash_mla``
operator (``quant_mode=1`` on Ascend 950PR / ``dav3510``) with:
  1. 2-slot Cube-Vector asynchronous pipeline (overlaps AIV Stage-A dequant
     of tile k+1 with AIC QK(k), and AIC QK(k+1) with AIV accum(k)).
  2. Contiguous 16-row DMA burst loading (`[16, 608]`) for SWA/HCA runs,
     skipping empty padded 16-row groups (`ng == 0`), and `K=64` fast PV path
     when `valid_n <= 64`.
  3. Tile-weight-balanced metadata planning for Prefill causal triangular loads.

Physical KV record format (``quant_mode=1``, 608 bytes / token, 32B aligned):
    [0:128)   : rope  - 64 x BF16  (unquantized, maps to logical [448:512))
    [128:576) : nope  - 448 x FP8_E4M3FN (7 groups of 64, maps to logical [0:448))
    [576:590) : scale - 7 x BF16   (per-token-group64 scale for nope)
    [590:608) : pad   - 18 bytes
"""

from dataclasses import dataclass, replace
import math
from typing import Optional

import torch
import torch_npu  # noqa: F401

import pypto  # noqa: F401
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.tilingkey import TilingKeyField

P = pl.PipeType

# Ascend 950PR architecture constants
AIC_CORE_MAX_NUM = 36
HEAD_DIM = 512
NOPE_HEAD_DIM = 448
ROPE_HEAD_DIM = 64
KV_RECORD_BYTES_QM1 = 608  # 128B rope + 448B fp8 nope + 14B bf16 scale + 18B pad
TILE_K = 128
HALF_TILE_K = 64
HEAD_GROUP = 64
HALF_HEAD_GROUP = 32

# AscendC smla_metadata_common.h compatible FA metadata layout (int32[1024])
FA_METADATA_SIZE = 9
METADATA_LEN = 1024

# ===========================================================================
# UB / L1 / L0 physical memory map (Ascend 950PR: UB 248 KiB, L1 512 KiB)
# ===========================================================================
# AIV UB layout (peak 244,352 B <= 253,952 B):
UB_RES0_ADDR = 0  # [32, 128] FP32 = 16,384 B (chunk 0, direct FIX target on t==0 & tot>1)
UB_RES1_ADDR = 16384  # [32, 128] FP32 = 16,384 B (chunk 1)
UB_RES2_ADDR = 32768  # [32, 128] FP32 = 16,384 B (chunk 2)
UB_RES3_ADDR = 49152  # [32, 128] FP32 = 16,384 B (chunk 3)
UB_M0_ADDR = 65536  # [1, 64] FP32 = 256 B (row_idx & 1 == 0)
UB_M1_ADDR = 65792  # [1, 64] FP32 = 256 B (row_idx & 1 == 1)
UB_L0_ADDR = 66048  # [1, 64] FP32 = 256 B (row_idx & 1 == 0)
UB_L1_ADDR = 66304  # [1, 64] FP32 = 256 B (row_idx & 1 == 1)
UB_AL0_ADDR = 66560  # [1, 64] FP32 = 256 B (step & 1 == 0)
UB_AL1_ADDR = 66816  # [1, 64] FP32 = 256 B (step & 1 == 1)
UB_TMAX_ADDR = 67072  # [1, 64] FP32 = 256 B
UB_TSUM_ADDR = 67328  # [1, 64] FP32 = 256 B
UB_SK_ADDR = 67584  # [1, 64] FP32 = 256 B
UB_LSE_ADDR = 67840  # [1, 64] FP32 = 256 B
UB_OFFS_ADDR = 68096  # [1, 64] INT64 = 512 B
UB_S0_ADDR = 68608  # [32, 128] FP32 = 16,384 B (slot 0, also aliased as [32, 64])
UB_S1_ADDR = 84992  # [32, 128] FP32 = 16,384 B (slot 1, also aliased as [32, 64])
UB_O0_ADDR = 101376  # [32, 128] FP32 = 16,384 B
UB_O1_ADDR = 117760  # [32, 128] FP32 = 16,384 B
UB_O2_ADDR = 134144  # [32, 128] FP32 = 16,384 B
UB_O3_ADDR = 150528  # [32, 128] FP32 = 16,384 B
UB_PNZ_ADDR = 166912  # [32, 128] BF16 NZ = 8,192 B (also aliased as [32, 64] NZ)
UB_RAW0_ADDR = 175104  # [16, 608] UINT8 = 9,728 B (slot 0)
UB_RAW1_ADDR = 184832  # [16, 608] UINT8 = 9,728 B (slot 1)
UB_RAW0_ROW_ADDRS = [UB_RAW0_ADDR + i * KV_RECORD_BYTES_QM1 for i in range(16)]
UB_RAW1_ROW_ADDRS = [UB_RAW1_ADDR + i * KV_RECORD_BYTES_QM1 for i in range(16)]
UB_RAW0_ROW_MUTEX = [23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23]
UB_RAW1_ROW_MUTEX = [15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15]
UB_KNZ0_ADDR = 194560  # [16, 512] BF16 NZ = 16,384 B (slot 0)
UB_KNZ1_ADDR = 210944  # [16, 512] BF16 NZ = 16,384 B (slot 1)
UB_OUT_ADDR = 227328  # [16, 512] BF16 = 16,384 B
UB_CACHED_OFFS_ADDR = 243712  # [1, 64] INT64 = 512 B
UB_MATCH_ADDR = 244224  # [1, 64] UINT16 = 128 B (end = 244,352 B <= 253,952 B)

# AIC L1 layout (total 491,520 B <= 524,288 B):
L1_Q_ADDR = 0  # [64, 512] BF16 = 65,536 B
L1_K0_ADDR = 65536  # [128, 512] BF16 (aliased as [512, 128] ZN) = 131,072 B
L1_K1_ADDR = 196608  # [128, 512] BF16 (aliased as [512, 128] ZN) = 131,072 B
L1_K2_ADDR = 327680  # [128, 512] BF16 (aliased as [512, 128] ZN) = 131,072 B
L1_P0_ADDR = 458752  # [64, 128] BF16 = 16,384 B
L1_P1_ADDR = 475136  # [64, 128] BF16 = 16,384 B

# AIC L0C layout (total 196,608 B <= 262,144 B):
L0C_S0_ADDR = 0  # [64, 128] FP32 = 32,768 B
L0C_S1_ADDR = 32768  # [64, 128] FP32 = 32,768 B
L0C_O0_ADDR = 65536  # [64, 128] FP32 = 32,768 B
L0C_O1_ADDR = 98304  # [64, 128] FP32 = 32,768 B
L0C_O2_ADDR = 131072  # [64, 128] FP32 = 32,768 B
L0C_O3_ADDR = 163840  # [64, 128] FP32 = 32,768 B


class Dsv4MqsmlaTilingKey:
    """Compile-time code-path key."""

    HAS_CMP = TilingKeyField(bits=1, values=[0, 1])
    IN_KERNEL_PA = TilingKeyField(bits=1, values=[0, 1])
    IN_KERNEL_CMP_PA = TilingKeyField(bits=1, values=[0, 1])


# ===========================================================================
# Vector functions (@pl.vector_function)
# ===========================================================================


@pl.vector_function
def zero_outc_vf(outc):
    _pall_bf16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    z = vf.full(0.0, dtype=pl.DT_BF16)
    for h in pl.range(0, 16, 1):
        mul = h * 512
        vf.store_align(outc + mul, z, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
        vf.store_align(
            outc + (mul + 128), z, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )
        vf.store_align(
            outc + (mul + 256), z, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )
        vf.store_align(
            outc + (mul + 384), z, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )


@pl.vector_function
def zero_knz_vf(knz):
    _pall_bf16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    z = vf.full(0.0, dtype=pl.DT_BF16)
    for c in pl.range(0, 64, 1):
        vf.store_align(knz + (c * 128), z, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)


@pl.vector_function
def check_cmp_match_vf(offs_u16, cached_u16, match_out, nc):
    """Compare first `nc` int64 offsets (4*nc uint16 lanes, nc <= 32) and store 0 if identical."""
    pm = vf.update_mask(nc * 4, dtype=pl.DT_UINT16)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    a = vf.load_align(offs_u16, 0)
    b = vf.load_align(cached_u16, 0)
    x = vf.xor(a, b, pm)
    mx = vf.reduce_max(x, pm)
    vf.store_align(match_out, mx, pm, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def copy_offs_u16_vf(src_u16, dst_u16):
    _pall_u16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    a = vf.load_align(src_u16, 0)
    vf.store_align(dst_u16, a, _pall_u16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def seed_vf(sk, m_buf, l_buf):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    s = vf.load_align(sk, 0)
    vf.store_align(m_buf, s, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    o = vf.full(1.0, dtype=pl.DT_FP32)
    vf.store_align(l_buf, o, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)


@pl.vector_function
def dequant_dsv4_qm1_vf(p_fp8, p_bf16, knz):
    """Dequantize 16 DSV4 quant_mode=1 records (608B each) into [16, 512] BF16 NZ.

    Uses LoadDist.BRC_B16 to broadcast per-group BF16 scales directly instead of
    vf.gather + vf.select, eliminating gather latency and simplifying Chunk 3.
    """
    _pall_e4m3 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP8E4M3FN)
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    _pall_bf16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)

    for r in pl.range(0, 16, 1):
        mul = r * 16

        # Chunk 0: nope groups 0, 1 (byte offsets 128, 192; scales at bf16 col 288, 289)
        e0 = vf.load_align(p_fp8, [r, 128], dist=pl.LoadDist.UNPK4)
        e1 = vf.load_align(p_fp8, [r, 192], dist=pl.LoadDist.UNPK4)
        s0 = vf.load_align(p_bf16, [r, 288], dist=pl.LoadDist.BRC_B16)
        s1 = vf.load_align(p_bf16, [r, 289], dist=pl.LoadDist.BRC_B16)
        f0 = vf.astype(
            e0, _pall_e4m3, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT, saturate=pl.SaturateMode.OFF
        )
        f1 = vf.astype(
            e1, _pall_e4m3, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT, saturate=pl.SaturateMode.OFF
        )
        b0 = vf.astype(f0, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        b1 = vf.astype(f1, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        b0 = vf.mul(b0, s0, _pall_bf16)
        b1 = vf.mul(b1, s1, _pall_bf16)
        prod, _ = vf.de_interleave(b0, b1)
        vf.store_align(knz + mul, prod, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=16)

        # Chunk 1: nope groups 2, 3 (byte offsets 256, 320; scales at bf16 col 290, 291)
        e0 = vf.load_align(p_fp8, [r, 256], dist=pl.LoadDist.UNPK4)
        e1 = vf.load_align(p_fp8, [r, 320], dist=pl.LoadDist.UNPK4)
        s0 = vf.load_align(p_bf16, [r, 290], dist=pl.LoadDist.BRC_B16)
        s1 = vf.load_align(p_bf16, [r, 291], dist=pl.LoadDist.BRC_B16)
        f0 = vf.astype(
            e0, _pall_e4m3, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT, saturate=pl.SaturateMode.OFF
        )
        f1 = vf.astype(
            e1, _pall_e4m3, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT, saturate=pl.SaturateMode.OFF
        )
        b0 = vf.astype(f0, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        b1 = vf.astype(f1, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        b0 = vf.mul(b0, s0, _pall_bf16)
        b1 = vf.mul(b1, s1, _pall_bf16)
        prod, _ = vf.de_interleave(b0, b1)
        vf.store_align(
            knz + (mul + 2048), prod, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=16
        )

        # Chunk 2: nope groups 4, 5 (byte offsets 384, 448; scales at bf16 col 292, 293)
        e0 = vf.load_align(p_fp8, [r, 384], dist=pl.LoadDist.UNPK4)
        e1 = vf.load_align(p_fp8, [r, 448], dist=pl.LoadDist.UNPK4)
        s0 = vf.load_align(p_bf16, [r, 292], dist=pl.LoadDist.BRC_B16)
        s1 = vf.load_align(p_bf16, [r, 293], dist=pl.LoadDist.BRC_B16)
        f0 = vf.astype(
            e0, _pall_e4m3, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT, saturate=pl.SaturateMode.OFF
        )
        f1 = vf.astype(
            e1, _pall_e4m3, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT, saturate=pl.SaturateMode.OFF
        )
        b0 = vf.astype(f0, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        b1 = vf.astype(f1, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        b0 = vf.mul(b0, s0, _pall_bf16)
        b1 = vf.mul(b1, s1, _pall_bf16)
        prod, _ = vf.de_interleave(b0, b1)
        vf.store_align(
            knz + (mul + 4096), prod, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=16
        )

        # Chunk 3: nope group 6 (byte offset 512, scale col 294) + unquantized rope (byte offset 0)
        e6 = vf.load_align(p_fp8, [r, 512], dist=pl.LoadDist.UNPK4)
        s6 = vf.load_align(p_bf16, [r, 294], dist=pl.LoadDist.BRC_B16)
        f6 = vf.astype(
            e6, _pall_e4m3, dtype=pl.DT_FP32, round_mode=pl.VFRoundMode.CAST_RINT, saturate=pl.SaturateMode.OFF
        )
        b6 = vf.astype(f6, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        b6 = vf.mul(b6, s6, _pall_bf16)
        b_rope = vf.load_align(p_bf16, [r, 0], dist=pl.LoadDist.UNPK_B16)
        out3, _ = vf.de_interleave(b6, b_rope)
        vf.store_align(
            knz + (mul + 6144), out3, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=16
        )


@pl.vector_function
def softmax_16_vf(su, pnz, tsum, tmax, m_buf, al_buf, valid_n, scale):
    """Fast online softmax for tiles with valid_n <= 16 over [32, 16] FP32 -> [32, 16] BF16 NZ."""
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    mask_first16_bf16 = vf.update_mask(16, dtype=pl.DT_BF16)
    pm1 = vf.update_mask(valid_n, dtype=pl.DT_FP32)
    ureg_m = vf.unalign_reg_for_store()
    ureg_s = vf.unalign_reg_for_store()

    for h in pl.range(0, 32, 1):
        r0 = vf.load_align(su, h * 16)
        mx = vf.reduce_max(r0, pm1)
        vf.store_unalign(tmax, mx, ureg_m, 1, post_update=True)
    vf.store_unalign_post(tmax, ureg_m, 0, post_update=True)

    mo = vf.load_align(m_buf, 0)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    tn = vf.load_align(tmax, 0)
    tn = vf.muls(tn, scale, _pall_f32)
    mn = vf.max(mo, tn, _pall_f32)
    vf.store_align(m_buf, mn, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    a = vf.exp_sub(mo, mn, _pall_f32)
    vf.store_align(al_buf, a, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    for h in pl.range(0, 32, 1):
        mb = vf.load_align(m_buf, [0, h], dist=pl.LoadDist.BRC_B32)
        r0 = vf.load_align(su, h * 16)
        r0 = vf.muls(r0, scale, _pall_f32)
        e0 = vf.exp_sub(r0, mb, pm1)
        ps = vf.reduce_sum(e0, pm1)
        vf.store_unalign(tsum, ps, ureg_s, 1, post_update=True)
        b_even = vf.astype(e0, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        pv16, _ = vf.de_interleave(b_even, b_even)
        vf.store_align(
            pnz + (h * 16), pv16, mask_first16_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=32
        )
    vf.store_unalign_post(tsum, ureg_s, 0, post_update=True)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def softmax_32_vf(su, pnz, tsum, tmax, m_buf, al_buf, valid_n, scale):
    """Fast online softmax for tiles with 16 < valid_n <= 32 over [32, 32] FP32 -> [32, 32] BF16 NZ."""
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    mask_first32_bf16 = vf.update_mask(32, dtype=pl.DT_BF16)
    pm1 = vf.update_mask(valid_n, dtype=pl.DT_FP32)
    ureg_m = vf.unalign_reg_for_store()
    ureg_s = vf.unalign_reg_for_store()

    for h in pl.range(0, 32, 1):
        r0 = vf.load_align(su, h * 32)
        mx = vf.reduce_max(r0, pm1)
        vf.store_unalign(tmax, mx, ureg_m, 1, post_update=True)
    vf.store_unalign_post(tmax, ureg_m, 0, post_update=True)

    mo = vf.load_align(m_buf, 0)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    tn = vf.load_align(tmax, 0)
    tn = vf.muls(tn, scale, _pall_f32)
    mn = vf.max(mo, tn, _pall_f32)
    vf.store_align(m_buf, mn, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    a = vf.exp_sub(mo, mn, _pall_f32)
    vf.store_align(al_buf, a, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    for h in pl.range(0, 32, 1):
        mb = vf.load_align(m_buf, [0, h], dist=pl.LoadDist.BRC_B32)
        r0 = vf.load_align(su, h * 32)
        r0 = vf.muls(r0, scale, _pall_f32)
        e0 = vf.exp_sub(r0, mb, pm1)
        ps = vf.reduce_sum(e0, pm1)
        vf.store_unalign(tsum, ps, ureg_s, 1, post_update=True)
        b_even = vf.astype(e0, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        pv32, _ = vf.de_interleave(b_even, b_even)
        vf.store_align(
            pnz + (h * 16), pv32, mask_first32_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=32
        )
    vf.store_unalign_post(tsum, ureg_s, 0, post_update=True)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def softmax_64_vf(su, pnz, tsum, tmax, m_buf, al_buf, valid_n, scale):
    """Fast online softmax for tiles with valid_n <= 64 over [32, 64] FP32 -> [32, 64] BF16 NZ."""
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    mask_first64_bf16 = vf.update_mask(64, dtype=pl.DT_BF16)
    pm1 = vf.update_mask(valid_n, dtype=pl.DT_FP32)
    ureg_m = vf.unalign_reg_for_store()
    ureg_s = vf.unalign_reg_for_store()

    for h in pl.range(0, 32, 1):
        r0 = vf.load_align(su, h * 64)
        mx = vf.reduce_max(r0, pm1)
        vf.store_unalign(tmax, mx, ureg_m, 1, post_update=True)
    vf.store_unalign_post(tmax, ureg_m, 0, post_update=True)

    mo = vf.load_align(m_buf, 0)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    tn = vf.load_align(tmax, 0)
    tn = vf.muls(tn, scale, _pall_f32)
    mn = vf.max(mo, tn, _pall_f32)
    vf.store_align(m_buf, mn, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    a = vf.exp_sub(mo, mn, _pall_f32)
    vf.store_align(al_buf, a, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    for h in pl.range(0, 32, 1):
        mb = vf.load_align(m_buf, [0, h], dist=pl.LoadDist.BRC_B32)
        r0 = vf.load_align(su, h * 64)
        r0 = vf.muls(r0, scale, _pall_f32)
        e0 = vf.exp_sub(r0, mb, pm1)
        ps = vf.reduce_sum(e0, pm1)
        vf.store_unalign(tsum, ps, ureg_s, 1, post_update=True)
        b_even = vf.astype(e0, _pall_f32, dtype=pl.DT_BF16, saturate=pl.SaturateMode.OFF)
        pv64, _ = vf.de_interleave(b_even, b_even)
        vf.store_align(
            pnz + (h * 16), pv64, mask_first64_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=32
        )
    vf.store_unalign_post(tsum, ureg_s, 0, post_update=True)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def softmax_vf(su, pnz, tsum, tmax, m_buf, al_buf, valid_n, scale, c_o):
    """Online softmax over [32, 128] FP32 scores -> [32, 128] BF16 NZ weights.

    Avoids storing scaled scores back to UB in pass 1 (since scale > 0,
    max(x * scale) == max(x) * scale) and skips masking when valid_n == 128.
    """
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    _pall_bf16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    m64 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pm_e = vf.update_mask((valid_n + 1) // 2, dtype=pl.DT_FP32)
    pm_o = vf.update_mask(c_o, dtype=pl.DT_FP32)
    ureg_m = vf.unalign_reg_for_store()
    ureg_s = vf.unalign_reg_for_store()

    if valid_n == 128:
        for h_0 in pl.range(0, 32, 1):
            mul_0 = h_0 * 128
            r01_0 = vf.load_align(su, mul_0)
            r01_1 = vf.load_align(su, (mul_0 + 64))
            tmp = vf.max(r01_0, r01_1, _pall_f32)
            mx = vf.reduce_max(tmp, _pall_f32)
            vf.store_unalign(tmax, mx, ureg_m, 1, post_update=True)
    else:
        pm2 = vf.update_mask(valid_n - 64, dtype=pl.DT_FP32)
        neg_inf = vf.full(-1e38, dtype=pl.DT_FP32)
        for h_1 in pl.range(0, 32, 1):
            mul_1 = h_1 * 128
            r01_0 = vf.load_align(su, mul_1)
            r01_1 = vf.load_align(su, (mul_1 + 64))
            r01_1_m = vf.select(r01_1, neg_inf, pm2)
            tmp = vf.max(r01_0, r01_1_m, _pall_f32)
            mx = vf.reduce_max(tmp, _pall_f32)
            vf.store_unalign(tmax, mx, ureg_m, 1, post_update=True)
    vf.store_unalign_post(tmax, ureg_m, 0, post_update=True)

    mo = vf.load_align(m_buf, 0)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    tn = vf.load_align(tmax, 0)
    tn = vf.muls(tn, scale, _pall_f32)
    mn = vf.max(mo, tn, _pall_f32)
    vf.store_align(m_buf, mn, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    a = vf.exp_sub(mo, mn, _pall_f32)
    vf.store_align(al_buf, a, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    for h in pl.range(0, 32, 1):
        mb = vf.load_align(m_buf, [0, h], dist=pl.LoadDist.BRC_B32)
        mul = h * 128
        ve, vo = vf.load_align(su, mul, dist=pl.LoadDist.DINTLV_B32)
        ve = vf.muls(ve, scale, _pall_f32)
        vo = vf.muls(vo, scale, _pall_f32)
        e_ve = vf.exp_sub(ve, mb, pm_e)
        e_vo = vf.exp_sub(vo, mb, pm_o)
        acc = vf.add(e_ve, e_vo, _pall_f32)
        ps = vf.reduce_sum(acc, m64)
        vf.store_unalign(tsum, ps, ureg_s, 1, post_update=True)
        he = vf.astype(e_ve, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        ho = vf.astype(e_vo, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(he, ho, _pall_bf16)
        mul_2 = h * 16
        vf.store_align(pnz + mul_2, pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=32)
    vf.store_unalign_post(tsum, ureg_s, 0, post_update=True)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def update_l_vf(l_buf, al_buf, tsum):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    l = vf.load_align(l_buf, 0)
    a = vf.load_align(al_buf, 0)
    ts = vf.load_align(tsum, 0)
    l = vf.mul(l, a, _pall_f32)
    l = vf.add(l, ts, _pall_f32)
    vf.store_align(l_buf, l, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)


@pl.vector_function
def accum_vf(res0, res1, res2, res3, o0, o1, o2, o3, al):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for h in pl.range(0, 32, 1):
        a = vf.load_align(al, [0, h], dist=pl.LoadDist.BRC_B32)
        mul_1 = h * 128
        for off_o in pl.range(0, 2, 1):
            d_off = off_o * 64
            r = vf.load_align(res0, mul_1 + d_off)
            oo = vf.load_align(o0, mul_1 + d_off)
            r = vf.mul_dst_add(a, oo, _pall_f32)
            vf.store_align(
                res0 + (mul_1 + d_off), r, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
            )

            r = vf.load_align(res1, mul_1 + d_off)
            oo = vf.load_align(o1, mul_1 + d_off)
            r = vf.mul_dst_add(a, oo, _pall_f32)
            vf.store_align(
                res1 + (mul_1 + d_off), r, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
            )

            r = vf.load_align(res2, mul_1 + d_off)
            oo = vf.load_align(o2, mul_1 + d_off)
            r = vf.mul_dst_add(a, oo, _pall_f32)
            vf.store_align(
                res2 + (mul_1 + d_off), r, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
            )

            r = vf.load_align(res3, mul_1 + d_off)
            oo = vf.load_align(o3, mul_1 + d_off)
            r = vf.mul_dst_add(a, oo, _pall_f32)
            vf.store_align(
                res3 + (mul_1 + d_off), r, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
            )


@pl.vector_function
def accum_last_init_half_vf(o0, o1, o2, o3, inv_buf, outc, h_off):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    _pall_bf16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    for h_loc in pl.range(0, 16, 1):
        h = h_off + h_loc
        inv = vf.load_align(inv_buf, [0, h], dist=pl.LoadDist.BRC_B32)
        mul = h * 128
        mul_out = h_loc * 512

        ee, eo = vf.load_align(o0, mul, dist=pl.LoadDist.DINTLV_B32)
        ee = vf.mul(ee, inv, _pall_f32)
        eo = vf.mul(eo, inv, _pall_f32)
        ra = vf.astype(ee, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(eo, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(outc + mul_out, pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)

        ee, eo = vf.load_align(o1, mul, dist=pl.LoadDist.DINTLV_B32)
        ee = vf.mul(ee, inv, _pall_f32)
        eo = vf.mul(eo, inv, _pall_f32)
        ra = vf.astype(ee, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(eo, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(
            outc + (mul_out + 128), pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )

        ee, eo = vf.load_align(o2, mul, dist=pl.LoadDist.DINTLV_B32)
        ee = vf.mul(ee, inv, _pall_f32)
        eo = vf.mul(eo, inv, _pall_f32)
        ra = vf.astype(ee, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(eo, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(
            outc + (mul_out + 256), pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )

        ee, eo = vf.load_align(o3, mul, dist=pl.LoadDist.DINTLV_B32)
        ee = vf.mul(ee, inv, _pall_f32)
        eo = vf.mul(eo, inv, _pall_f32)
        ra = vf.astype(ee, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(eo, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(
            outc + (mul_out + 384), pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )


@pl.vector_function
def accum_last_half_vf(res0, res1, res2, res3, o0, o1, o2, o3, al, inv_buf, outc, h_off):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    _pall_bf16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    for h_loc in pl.range(0, 16, 1):
        h = h_off + h_loc
        a = vf.load_align(al, [0, h], dist=pl.LoadDist.BRC_B32)
        inv = vf.load_align(inv_buf, [0, h], dist=pl.LoadDist.BRC_B32)
        mul_1 = h * 128
        mul_out = h_loc * 512

        re, ro = vf.load_align(res0, mul_1, dist=pl.LoadDist.DINTLV_B32)
        ee, eo = vf.load_align(o0, mul_1, dist=pl.LoadDist.DINTLV_B32)
        re = vf.mul_dst_add(a, ee, _pall_f32)
        ro = vf.mul_dst_add(a, eo, _pall_f32)
        re = vf.mul(re, inv, _pall_f32)
        ro = vf.mul(ro, inv, _pall_f32)
        ra = vf.astype(re, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(ro, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(outc + mul_out, pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)

        re, ro = vf.load_align(res1, mul_1, dist=pl.LoadDist.DINTLV_B32)
        ee, eo = vf.load_align(o1, mul_1, dist=pl.LoadDist.DINTLV_B32)
        re = vf.mul_dst_add(a, ee, _pall_f32)
        ro = vf.mul_dst_add(a, eo, _pall_f32)
        re = vf.mul(re, inv, _pall_f32)
        ro = vf.mul(ro, inv, _pall_f32)
        ra = vf.astype(re, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(ro, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(
            outc + (mul_out + 128), pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )

        re, ro = vf.load_align(res2, mul_1, dist=pl.LoadDist.DINTLV_B32)
        ee, eo = vf.load_align(o2, mul_1, dist=pl.LoadDist.DINTLV_B32)
        re = vf.mul_dst_add(a, ee, _pall_f32)
        ro = vf.mul_dst_add(a, eo, _pall_f32)
        re = vf.mul(re, inv, _pall_f32)
        ro = vf.mul(ro, inv, _pall_f32)
        ra = vf.astype(re, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(ro, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(
            outc + (mul_out + 256), pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )

        re, ro = vf.load_align(res3, mul_1, dist=pl.LoadDist.DINTLV_B32)
        ee, eo = vf.load_align(o3, mul_1, dist=pl.LoadDist.DINTLV_B32)
        re = vf.mul_dst_add(a, ee, _pall_f32)
        ro = vf.mul_dst_add(a, eo, _pall_f32)
        re = vf.mul(re, inv, _pall_f32)
        ro = vf.mul(ro, inv, _pall_f32)
        ra = vf.astype(re, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ZERO, saturate=pl.SaturateMode.OFF)
        rb = vf.astype(ro, _pall_f32, dtype=pl.DT_BF16, layout=pl.CastLayout.ONE, saturate=pl.SaturateMode.OFF)
        pv = vf.or_(ra, rb, _pall_bf16)
        vf.store_align(
            outc + (mul_out + 384), pv, _pall_bf16, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1
        )


@pl.vector_function
def lse_and_inv_vf(l_buf, m_buf, lset, inv_buf):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    one = vf.full(1.0, dtype=pl.DT_FP32)
    l = vf.load_align(l_buf, 0)
    m = vf.load_align(m_buf, 0)
    inv = vf.div(one, l, _pall_f32)
    vf.store_align(inv_buf, inv, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)
    lg = vf.ln(l, _pall_f32)
    v = vf.add(lg, m, _pall_f32)
    vf.store_align(lset, v, _pall_f32, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=1)


# ===========================================================================
# Inlined Stage-A helper for vector section
# ===========================================================================


def _load_and_dequant_tile(
    tile_idx,
    t_ori,
    n_ori,
    n_cmp,
    m,
    b_ori,
    left_ori,
    sub,
    ori_kv_ptr,
    ori_offs,
    ori_bt_ptr,
    ori_bt_stride,
    ori_block_size,
    ori_kv_stride0,
    cmp_kv,
    cmp_offs,
    k_cmp_stride,
    cmp_bt_ptr,
    cmp_bt_stride,
    cmp_block_size,
    cmp_kv_stride0,
    ub_offs,
    ub_raw_16_grp,
    ub_raw_rows0,
    ub_raw_rows1,
    ub_raw_fp8_grp,
    ub_raw_bf16_grp,
    ub_knz_grp,
    l1k_dst,
):
    """Load and dequantize this AIV's KV rows for `tile_idx` into `l1k_dst`.

    Double-buffers `ub_raw` and `ub_knz` across 16-row groups so MTE2, Vector
    dequant, and MTE3 overlap. Skips unused groups when vn <= 16 / 32 / 64.
    When IN_KERNEL_PA == 1, computes PA_BBND offsets directly from `ori_bt_ptr`
    without loading `ori_offs` from GM.
    """
    is_ori = tile_idx < t_ori
    if is_ori:
        seg = tile_idx * 128
        vn = pl.min(128, n_ori - seg)
        # Split 16-row groups evenly across both AIVs for 16 < vn <= 64
        if (sub == 0) | (vn > 16):
            row_base = sub * 64
            g_limit = 4
            if vn <= 16:
                row_base = 0
                g_limit = 1
            else:
                if vn <= 32:
                    row_base = sub * 16
                    g_limit = 1
                else:
                    if vn <= 64:
                        row_base = sub * 32
                        g_limit = 2
            aiv_valid = pl.min(g_limit * 16, pl.max(vn - row_base, 0))
            if IN_KERNEL_PA == 0:
                if aiv_valid > 0:
                    pl.load(ub_offs, ori_offs, [m, seg + row_base])
            for g in pl.range(0, g_limit, 1):
                slot = g & 1
                ub_raw_16 = ub_raw_16_grp[slot]
                ub_raw_fp8 = ub_raw_fp8_grp[slot]
                ub_raw_bf16 = ub_raw_bf16_grp[slot]
                ub_knz = ub_knz_grp[slot]
                ng = pl.min(16, pl.max(aiv_valid - g * 16, 0))
                if ng > 0:
                    if IN_KERNEL_PA == 1:
                        ori_bt_t = pl.make_tensor(ori_bt_ptr, [(b_ori + 1) * ori_bt_stride], [1])
                        l0 = left_ori + seg + row_base + g * 16
                        page0 = l0 // ori_block_size
                        off0 = l0 % ori_block_size
                        phys0 = pl.getval(ori_bt_t, b_ori * ori_bt_stride + page0)
                        if off0 + 16 <= ori_block_size:
                            base_addr = phys0 * ori_kv_stride0 + off0 * KV_RECORD_BYTES_QM1
                            blk_src = pl.make_tensor(
                                pl.addptr(ori_kv_ptr, base_addr),
                                [16, KV_RECORD_BYTES_QM1],
                                [KV_RECORD_BYTES_QM1, 1],
                            )
                            pl.load(ub_raw_16, blk_src, [0, 0])
                        else:
                            n1 = pl.min(ng, ori_block_size - off0)
                            base0 = phys0 * ori_kv_stride0 + off0 * KV_RECORD_BYTES_QM1
                            base1 = base0
                            blk_src0 = pl.make_tensor(
                                pl.addptr(ori_kv_ptr, base0),
                                [n1, KV_RECORD_BYTES_QM1],
                                [KV_RECORD_BYTES_QM1, 1],
                            )
                            pl.set_validshape(ub_raw_16, [n1, KV_RECORD_BYTES_QM1])
                            pl.load(ub_raw_16, blk_src0, [0, 0])
                            pl.set_validshape(ub_raw_16, [16, KV_RECORD_BYTES_QM1])
                            if slot == 0:
                                if n1 < ng:
                                    phys1 = pl.getval(ori_bt_t, b_ori * ori_bt_stride + page0 + 1)
                                    base1 = phys1 * ori_kv_stride0
                                    for r2 in pl.range(0, ng - n1, 1):
                                        row_src = pl.make_tensor(
                                            pl.addptr(ori_kv_ptr, base1 + r2 * KV_RECORD_BYTES_QM1),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        pl.load(ub_raw_rows0[n1 + r2], row_src, [0, 0])
                                if ng < 16:
                                    if n1 < ng:
                                        last_addr = base1 + (ng - n1 - 1) * KV_RECORD_BYTES_QM1
                                    else:
                                        last_addr = base0 + (ng - 1) * KV_RECORD_BYTES_QM1
                                    last_src = pl.make_tensor(
                                        pl.addptr(ori_kv_ptr, last_addr),
                                        [1, KV_RECORD_BYTES_QM1],
                                        [KV_RECORD_BYTES_QM1, 1],
                                    )
                                    for r_pad in pl.range(ng, 16, 1):
                                        pl.load(ub_raw_rows0[r_pad], last_src, [0, 0])
                            else:
                                if n1 < ng:
                                    phys1 = pl.getval(ori_bt_t, b_ori * ori_bt_stride + page0 + 1)
                                    base1 = phys1 * ori_kv_stride0
                                    for r2 in pl.range(0, ng - n1, 1):
                                        row_src = pl.make_tensor(
                                            pl.addptr(ori_kv_ptr, base1 + r2 * KV_RECORD_BYTES_QM1),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        pl.load(ub_raw_rows1[n1 + r2], row_src, [0, 0])
                                if ng < 16:
                                    if n1 < ng:
                                        last_addr = base1 + (ng - n1 - 1) * KV_RECORD_BYTES_QM1
                                    else:
                                        last_addr = base0 + (ng - 1) * KV_RECORD_BYTES_QM1
                                    last_src = pl.make_tensor(
                                        pl.addptr(ori_kv_ptr, last_addr),
                                        [1, KV_RECORD_BYTES_QM1],
                                        [KV_RECORD_BYTES_QM1, 1],
                                    )
                                    for r_pad in pl.range(ng, 16, 1):
                                        pl.load(ub_raw_rows1[r_pad], last_src, [0, 0])
                    else:
                        b0 = pl.getval(ub_offs, g * 16)
                        if (b0 & 1) != 0:
                            base_addr = b0 - 1
                            blk_src = pl.make_tensor(
                                pl.addptr(ori_kv_ptr, base_addr),
                                [16, KV_RECORD_BYTES_QM1],
                                [KV_RECORD_BYTES_QM1, 1],
                            )
                            pl.load(ub_raw_16, blk_src, [0, 0])
                        else:
                            if slot == 0:
                                for r in pl.range(0, ng, 1):
                                    boff = pl.getval(ub_offs, g * 16 + r)
                                    row_src = pl.make_tensor(
                                        pl.addptr(ori_kv_ptr, boff),
                                        [1, KV_RECORD_BYTES_QM1],
                                        [KV_RECORD_BYTES_QM1, 1],
                                    )
                                    pl.load(ub_raw_rows0[r], row_src, [0, 0])
                                if ng < 16:
                                    last_boff = pl.getval(ub_offs, g * 16 + ng - 1)
                                    last_src = pl.make_tensor(
                                        pl.addptr(ori_kv_ptr, last_boff),
                                        [1, KV_RECORD_BYTES_QM1],
                                        [KV_RECORD_BYTES_QM1, 1],
                                    )
                                    for r_pad in pl.range(ng, 16, 1):
                                        pl.load(ub_raw_rows0[r_pad], last_src, [0, 0])
                            else:
                                for r in pl.range(0, ng, 1):
                                    boff = pl.getval(ub_offs, g * 16 + r)
                                    row_src = pl.make_tensor(
                                        pl.addptr(ori_kv_ptr, boff),
                                        [1, KV_RECORD_BYTES_QM1],
                                        [KV_RECORD_BYTES_QM1, 1],
                                    )
                                    pl.load(ub_raw_rows1[r], row_src, [0, 0])
                                if ng < 16:
                                    last_boff = pl.getval(ub_offs, g * 16 + ng - 1)
                                    last_src = pl.make_tensor(
                                        pl.addptr(ori_kv_ptr, last_boff),
                                        [1, KV_RECORD_BYTES_QM1],
                                        [KV_RECORD_BYTES_QM1, 1],
                                    )
                                    for r_pad in pl.range(ng, 16, 1):
                                        pl.load(ub_raw_rows1[r_pad], last_src, [0, 0])
                    dequant_dsv4_qm1_vf(ub_raw_fp8, ub_raw_bf16, ub_knz)
                    pl.insert(l1k_dst, ub_knz, [row_base + g * 16, 0])
                else:
                    zero_knz_vf(ub_knz)
                    pl.insert(l1k_dst, ub_knz, [row_base + g * 16, 0])
    else:
        if HAS_CMP == 1:
            seg = (tile_idx - t_ori) * 128
            vn = pl.min(128, n_cmp - seg)
            if (sub == 0) | (vn > 16):
                row_base = sub * 64
                g_limit = 4
                if vn <= 16:
                    row_base = 0
                    g_limit = 1
                else:
                    if vn <= 32:
                        row_base = sub * 16
                        g_limit = 1
                    else:
                        if vn <= 64:
                            row_base = sub * 32
                            g_limit = 2
                aiv_valid = pl.min(g_limit * 16, pl.max(vn - row_base, 0))
                if IN_KERNEL_CMP_PA == 0:
                    if aiv_valid > 0:
                        cmp_offs_t = pl.make_tensor(cmp_offs, [m + 1, k_cmp_stride], [k_cmp_stride, 1])
                        pl.load(ub_offs, cmp_offs_t, [m, seg + row_base])
                for g in pl.range(0, g_limit, 1):
                    slot = g & 1
                    ub_raw_16 = ub_raw_16_grp[slot]
                    ub_raw_fp8 = ub_raw_fp8_grp[slot]
                    ub_raw_bf16 = ub_raw_bf16_grp[slot]
                    ub_knz = ub_knz_grp[slot]
                    ng = pl.min(16, pl.max(aiv_valid - g * 16, 0))
                    if ng > 0:
                        if IN_KERNEL_CMP_PA == 1:
                            cmp_bt_t = pl.make_tensor(cmp_bt_ptr, [(b_ori + 1) * cmp_bt_stride], [1])
                            l0 = seg + row_base + g * 16
                            page0 = l0 // cmp_block_size
                            off0 = l0 % cmp_block_size
                            phys0 = pl.getval(cmp_bt_t, b_ori * cmp_bt_stride + page0)
                            if off0 + 16 <= cmp_block_size:
                                base_addr = phys0 * cmp_kv_stride0 + off0 * KV_RECORD_BYTES_QM1
                                blk_src = pl.make_tensor(
                                    pl.addptr(cmp_kv, base_addr),
                                    [16, KV_RECORD_BYTES_QM1],
                                    [KV_RECORD_BYTES_QM1, 1],
                                )
                                pl.load(ub_raw_16, blk_src, [0, 0])
                            else:
                                n1 = pl.min(ng, cmp_block_size - off0)
                                base0 = phys0 * cmp_kv_stride0 + off0 * KV_RECORD_BYTES_QM1
                                base1 = base0
                                blk_src0 = pl.make_tensor(
                                    pl.addptr(cmp_kv, base0),
                                    [n1, KV_RECORD_BYTES_QM1],
                                    [KV_RECORD_BYTES_QM1, 1],
                                )
                                pl.set_validshape(ub_raw_16, [n1, KV_RECORD_BYTES_QM1])
                                pl.load(ub_raw_16, blk_src0, [0, 0])
                                pl.set_validshape(ub_raw_16, [16, KV_RECORD_BYTES_QM1])
                                if slot == 0:
                                    if n1 < ng:
                                        phys1 = pl.getval(cmp_bt_t, b_ori * cmp_bt_stride + page0 + 1)
                                        base1 = phys1 * cmp_kv_stride0
                                        for r2 in pl.range(0, ng - n1, 1):
                                            row_src = pl.make_tensor(
                                                pl.addptr(cmp_kv, base1 + r2 * KV_RECORD_BYTES_QM1),
                                                [1, KV_RECORD_BYTES_QM1],
                                                [KV_RECORD_BYTES_QM1, 1],
                                            )
                                            pl.load(ub_raw_rows0[n1 + r2], row_src, [0, 0])
                                    if ng < 16:
                                        if n1 < ng:
                                            last_addr = base1 + (ng - n1 - 1) * KV_RECORD_BYTES_QM1
                                        else:
                                            last_addr = base0 + (ng - 1) * KV_RECORD_BYTES_QM1
                                        last_src = pl.make_tensor(
                                            pl.addptr(cmp_kv, last_addr),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        for r_pad in pl.range(ng, 16, 1):
                                            pl.load(ub_raw_rows0[r_pad], last_src, [0, 0])
                                else:
                                    if n1 < ng:
                                        phys1 = pl.getval(cmp_bt_t, b_ori * cmp_bt_stride + page0 + 1)
                                        base1 = phys1 * cmp_kv_stride0
                                        for r2 in pl.range(0, ng - n1, 1):
                                            row_src = pl.make_tensor(
                                                pl.addptr(cmp_kv, base1 + r2 * KV_RECORD_BYTES_QM1),
                                                [1, KV_RECORD_BYTES_QM1],
                                                [KV_RECORD_BYTES_QM1, 1],
                                            )
                                            pl.load(ub_raw_rows1[n1 + r2], row_src, [0, 0])
                                    if ng < 16:
                                        if n1 < ng:
                                            last_addr = base1 + (ng - n1 - 1) * KV_RECORD_BYTES_QM1
                                        else:
                                            last_addr = base0 + (ng - 1) * KV_RECORD_BYTES_QM1
                                        last_src = pl.make_tensor(
                                            pl.addptr(cmp_kv, last_addr),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        for r_pad in pl.range(ng, 16, 1):
                                            pl.load(ub_raw_rows1[r_pad], last_src, [0, 0])
                        else:
                            b0 = pl.getval(ub_offs, g * 16)
                            if (b0 & 1) != 0:
                                base_addr = b0 - 1
                                blk_src = pl.make_tensor(
                                    pl.addptr(cmp_kv, base_addr),
                                    [16, KV_RECORD_BYTES_QM1],
                                    [KV_RECORD_BYTES_QM1, 1],
                                )
                                pl.load(ub_raw_16, blk_src, [0, 0])
                            else:
                                if slot == 0:
                                    for r in pl.range(0, ng, 1):
                                        boff = pl.getval(ub_offs, g * 16 + r)
                                        row_src = pl.make_tensor(
                                            pl.addptr(cmp_kv, boff),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        pl.load(ub_raw_rows0[r], row_src, [0, 0])
                                    if ng < 16:
                                        last_boff = pl.getval(ub_offs, g * 16 + ng - 1)
                                        last_src = pl.make_tensor(
                                            pl.addptr(cmp_kv, last_boff),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        for r_pad in pl.range(ng, 16, 1):
                                            pl.load(ub_raw_rows0[r_pad], last_src, [0, 0])
                                else:
                                    for r in pl.range(0, ng, 1):
                                        boff = pl.getval(ub_offs, g * 16 + r)
                                        row_src = pl.make_tensor(
                                            pl.addptr(cmp_kv, boff),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        pl.load(ub_raw_rows1[r], row_src, [0, 0])
                                    if ng < 16:
                                        last_boff = pl.getval(ub_offs, g * 16 + ng - 1)
                                        last_src = pl.make_tensor(
                                            pl.addptr(cmp_kv, last_boff),
                                            [1, KV_RECORD_BYTES_QM1],
                                            [KV_RECORD_BYTES_QM1, 1],
                                        )
                                        for r_pad in pl.range(ng, 16, 1):
                                            pl.load(ub_raw_rows1[r_pad], last_src, [0, 0])
                        dequant_dsv4_qm1_vf(ub_raw_fp8, ub_raw_bf16, ub_knz)
                        pl.insert(l1k_dst, ub_knz, [row_base + g * 16, 0])
                    else:
                        zero_knz_vf(ub_knz)
                        pl.insert(l1k_dst, ub_knz, [row_base + g * 16, 0])


# ===========================================================================
# Main 2-slot pipelined MIX kernel (1 AIC + 2 AIV per block, Ascend 950PR)
# ===========================================================================


@pl.jit(auto_mutex=True, tiling_key=Dsv4MqsmlaTilingKey)
def dsv4_mixed_quant_sparse_flash_mla_kernel(
    q: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    ori_kv: pl.Tensor[[pl.DYNAMIC], pl.DT_UINT8],
    ori_offs: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC], pl.DT_INT64],
    ori_lens: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
    cmp_kv: pl.Ptr[pl.DT_UINT8],
    cmp_offs: pl.Ptr[pl.DT_INT64],
    cmp_lens: pl.Ptr[pl.DT_INT32],
    sinks: pl.Tensor[[pl.DYNAMIC], pl.DT_FP32],
    metadata: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
    cu_seqlens_q: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
    out: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_BF16],
    lse: pl.Tensor[[pl.DYNAMIC, pl.DYNAMIC, pl.DYNAMIC], pl.DT_FP32],
    scale_arg: pl.DT_FP32,
    k_ori_stride: pl.DT_INT64,
    k_cmp_stride: pl.DT_INT64,
    ori_bt: pl.Ptr[pl.DT_INT32],
    ori_seq: pl.Ptr[pl.DT_INT32],
    ori_bt_stride: pl.DT_INT64,
    ori_block_size: pl.DT_INT32,
    ori_kv_stride0: pl.DT_INT64,
    ori_win_left_eff: pl.DT_INT32,
    cmp_bt: pl.Ptr[pl.DT_INT32],
    cmp_bt_stride: pl.DT_INT64,
    cmp_block_size: pl.DT_INT32,
    cmp_kv_stride0: pl.DT_INT64,
):
    with pl.section_cube():
        ub_s_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_s64_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_s32_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_s16_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_res0 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES0_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_res1 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES1_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_res2 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES2_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_res3 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES3_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_o0 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O0_ADDR],
            mutex_ids=[5],
            depth=1,
        )[0]
        ub_o1 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O1_ADDR],
            mutex_ids=[6],
            depth=1,
        )[0]
        ub_o2 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O2_ADDR],
            mutex_ids=[7],
            depth=1,
        )[0]
        ub_o3 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O3_ADDR],
            mutex_ids=[8],
            depth=1,
        )[0]

        l1q = pl.make_tile_group(
            type=pl.TileType(shape=[64, 512], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[L1_Q_ADDR],
            mutex_ids=[9],
            depth=1,
        )[0]
        l1k_grp = pl.make_tile_group(
            type=pl.TileType(shape=[128, 512], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[L1_K0_ADDR, L1_K1_ADDR, L1_K2_ADDR],
            mutex_ids=[10, 27, 30],
            depth=3,
        )
        l1k_zn_grp = pl.make_tile_group(
            type=pl.TileType(shape=[512, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
            addrs=[L1_K0_ADDR, L1_K1_ADDR, L1_K2_ADDR],
            mutex_ids=[10, 27, 30],
            depth=3,
        )
        l1p_grp = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[L1_P0_ADDR, L1_P1_ADDR],
            mutex_ids=[11, 28],
            depth=2,
        )

        l0a = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left),
            addrs=[0, 32768],
            mutex_ids=[0, 1],
            depth=2,
        )
        l0b = pl.make_tile_group(
            type=pl.TileType(shape=[128, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
            addrs=[0, 32768],
            mutex_ids=[2, 3],
            depth=2,
        )
        l0b_qk64 = pl.make_tile_group(
            type=pl.TileType(shape=[128, 64], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
            addrs=[0, 32768],
            mutex_ids=[2, 3],
            depth=2,
        )
        l0b_qk32 = pl.make_tile_group(
            type=pl.TileType(shape=[128, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
            addrs=[0, 32768],
            mutex_ids=[2, 3],
            depth=2,
        )
        l0b_qk16 = pl.make_tile_group(
            type=pl.TileType(shape=[128, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
            addrs=[0, 32768],
            mutex_ids=[2, 3],
            depth=2,
        )
        l0a_64 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 64], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left),
            addrs=[0, 32768],
            mutex_ids=[0, 1],
            depth=2,
        )
        l0b_64 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
            addrs=[0, 32768],
            mutex_ids=[2, 3],
            depth=2,
        )
        l0a_32 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left),
            addrs=[0, 32768],
            mutex_ids=[0, 1],
            depth=2,
        )
        l0b_32 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
            addrs=[0, 32768],
            mutex_ids=[2, 3],
            depth=2,
        )
        l0a_16 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left),
            addrs=[0, 32768],
            mutex_ids=[0, 1],
            depth=2,
        )
        l0b_16 = pl.make_tile_group(
            type=pl.TileType(shape=[16, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right),
            addrs=[0, 32768],
            mutex_ids=[2, 3],
            depth=2,
        )
        l0c_s_grp = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_S0_ADDR, L0C_S1_ADDR],
            mutex_ids=[12, 29],
            depth=2,
        )
        l0c_s64_grp = pl.make_tile_group(
            type=pl.TileType(shape=[64, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_S0_ADDR, L0C_S1_ADDR],
            mutex_ids=[12, 29],
            depth=2,
        )
        l0c_s32_grp = pl.make_tile_group(
            type=pl.TileType(shape=[64, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_S0_ADDR, L0C_S1_ADDR],
            mutex_ids=[12, 29],
            depth=2,
        )
        l0c_s16_grp = pl.make_tile_group(
            type=pl.TileType(shape=[64, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_S0_ADDR, L0C_S1_ADDR],
            mutex_ids=[12, 29],
            depth=2,
        )
        l0c_o0 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_O0_ADDR],
            mutex_ids=[13],
            depth=1,
        )[0]
        l0c_o1 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_O1_ADDR],
            mutex_ids=[14],
            depth=1,
        )[0]
        l0c_o2 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_O2_ADDR],
            mutex_ids=[15],
            depth=1,
        )[0]
        l0c_o3 = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc),
            addrs=[L0C_O3_ADDR],
            mutex_ids=[16],
            depth=1,
        )[0]

        blk = pl.get_block_idx()
        fa = blk * FA_METADATA_SIZE
        enable = pl.getval(metadata, fa)
        if enable != 0:
            bn2s = pl.getval(metadata, fa + 1)
            m_s = pl.getval(metadata, fa + 2)
            bn2e = pl.getval(metadata, fa + 4)
            m_e = pl.getval(metadata, fa + 5)
            m_first = pl.getval(cu_seqlens_q, bn2s) + m_s
            m_last = pl.getval(cu_seqlens_q, bn2e) + m_e
            row_count = m_last - m_first

            if HAS_CMP == 1:
                cmp_lt = pl.make_tensor(cmp_lens, [m_last], [1])

            # Pre-count total non-empty tiles across all rows assigned to this block
            total_steps = 0
            all_tot2 = HAS_CMP
            for r_scan in pl.range(0, row_count, 1):
                mm = m_first + r_scan
                no = pl.getval(ori_lens, mm)
                to = (no + 127) // 128
                tc = 0
                if HAS_CMP == 1:
                    nc = pl.getval(cmp_lt, mm)
                    tc = (nc + 127) // 128
                tot = to + tc
                if tot > 0:
                    if (to != 1) | (tc != 1):
                        all_tot2 = 0
                total_steps = total_steps + tot

            if total_steps > 0:
                # Stage-1 (QK) cursor and Stage-2 (PV) cursor
                r1 = 0
                t1 = 0
                no1 = 0
                to1 = 0
                nc1 = 0
                tot1 = 0
                found1 = 0
                while (r1 < row_count) & (found1 == 0):
                    mm = m_first + r1
                    no1 = pl.getval(ori_lens, mm)
                    to1 = (no1 + 127) // 128
                    nc1 = 0
                    tc1 = 0
                    if HAS_CMP == 1:
                        nc1 = pl.getval(cmp_lt, mm)
                        tc1 = (nc1 + 127) // 128
                    tot1 = to1 + tc1
                    if tot1 > 0:
                        found1 = 1
                    else:
                        r1 = r1 + 1

                r2 = r1
                t2 = 0
                no2 = no1
                to2 = to1
                nc2 = nc1
                tot2 = tot1

                l0_idx = 0
                prev_need_wait12 = 0
                # Prefetch first non-empty row's Q while AIV dequants clk=0
                pl.load(l1q, q, [m_first + r1, 0, 0])
                for clk in pl.range(0, total_steps + 2, 1):
                    if (clk >= 1) & (clk <= total_steps):
                        s1 = clk - 1
                        if all_tot2 == 1:
                            if (s1 & 1) == 0:
                                kslot1 = (s1 // 2) & 1
                            else:
                                kslot1 = 2
                        else:
                            kslot1 = s1 % 3
                        sslot1 = s1 & 1
                        l1k_zn_cur1 = l1k_zn_grp[kslot1]
                        l0c_s_cur1 = l0c_s_grp[sslot1]
                        l0c_s64_cur1 = l0c_s64_grp[sslot1]
                        l0c_s32_cur1 = l0c_s32_grp[sslot1]
                        l0c_s16_cur1 = l0c_s16_grp[sslot1]
                        ub_s_cur1 = ub_s_grp[sslot1]
                        ub_s64_cur1 = ub_s64_grp[sslot1]
                        ub_s32_cur1 = ub_s32_grp[sslot1]
                        ub_s16_cur1 = ub_s16_grp[sslot1]

                        if t1 < to1:
                            vn1 = pl.min(128, no1 - t1 * 128)
                        else:
                            vn1 = pl.min(128, nc1 - (t1 - to1) * 128)

                        if kslot1 == 0:
                            pl.system.wait_cross_core(
                                pipe=P.MTE1, event_id=0, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                            )
                        else:
                            if kslot1 == 1:
                                pl.system.wait_cross_core(
                                    pipe=P.MTE1, event_id=1, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                )
                            else:
                                pl.system.wait_cross_core(
                                    pipe=P.MTE1, event_id=2, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                )

                        if vn1 <= 16:
                            a0 = l0a[l0_idx & 1]
                            b0 = l0b_qk16[l0_idx & 1]
                            pl.set_validshape(l1q, [64, 128])
                            pl.move(a0, l1q, offset=[0, 0])
                            pl.set_validshape(l1q, [64, 512])
                            pl.set_validshape(l1k_zn_cur1, [128, 16])
                            pl.move(b0, l1k_zn_cur1, offset=[0, 0])
                            pl.set_validshape(l1k_zn_cur1, [512, 128])
                            pl.matmul(l0c_s16_cur1, a0, b0, phase=pl.AccPhase.Partial)
                            l0_idx = l0_idx + 1

                            a1 = l0a[l0_idx & 1]
                            b1 = l0b_qk16[l0_idx & 1]
                            pl.set_validshape(l1q, [64, 128])
                            pl.move(a1, l1q, offset=[0, 128])
                            pl.set_validshape(l1q, [64, 512])
                            pl.set_validshape(l1k_zn_cur1, [128, 16])
                            pl.move(b1, l1k_zn_cur1, offset=[128, 0])
                            pl.set_validshape(l1k_zn_cur1, [512, 128])
                            pl.matmul_acc(l0c_s16_cur1, l0c_s16_cur1, a1, b1, phase=pl.AccPhase.Partial)
                            l0_idx = l0_idx + 1

                            a2 = l0a[l0_idx & 1]
                            b2 = l0b_qk16[l0_idx & 1]
                            pl.set_validshape(l1q, [64, 128])
                            pl.move(a2, l1q, offset=[0, 256])
                            pl.set_validshape(l1q, [64, 512])
                            pl.set_validshape(l1k_zn_cur1, [128, 16])
                            pl.move(b2, l1k_zn_cur1, offset=[256, 0])
                            pl.set_validshape(l1k_zn_cur1, [512, 128])
                            pl.matmul_acc(l0c_s16_cur1, l0c_s16_cur1, a2, b2, phase=pl.AccPhase.Partial)
                            l0_idx = l0_idx + 1

                            a3 = l0a[l0_idx & 1]
                            b3 = l0b_qk16[l0_idx & 1]
                            pl.set_validshape(l1q, [64, 128])
                            pl.move(a3, l1q, offset=[0, 384])
                            pl.set_validshape(l1q, [64, 512])
                            pl.set_validshape(l1k_zn_cur1, [128, 16])
                            pl.move(b3, l1k_zn_cur1, offset=[384, 0])
                            pl.set_validshape(l1k_zn_cur1, [512, 128])
                            pl.matmul_acc(l0c_s16_cur1, l0c_s16_cur1, a3, b3, phase=pl.AccPhase.Final)
                            l0_idx = l0_idx + 1

                            if s1 >= 2:
                                if sslot1 == 0:
                                    pl.system.wait_cross_core(
                                        pipe=P.FIX, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                else:
                                    pl.system.wait_cross_core(
                                        pipe=P.FIX, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                            pl.move(
                                ub_s16_cur1, l0c_s16_cur1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                                phase=pl.STPhase.Final,
                            )
                        else:
                            if vn1 <= 32:
                                a0 = l0a[l0_idx & 1]
                                b0 = l0b_qk32[l0_idx & 1]
                                pl.set_validshape(l1q, [64, 128])
                                pl.move(a0, l1q, offset=[0, 0])
                                pl.set_validshape(l1q, [64, 512])
                                pl.set_validshape(l1k_zn_cur1, [128, 32])
                                pl.move(b0, l1k_zn_cur1, offset=[0, 0])
                                pl.set_validshape(l1k_zn_cur1, [512, 128])
                                pl.matmul(l0c_s32_cur1, a0, b0, phase=pl.AccPhase.Partial)
                                l0_idx = l0_idx + 1

                                a1 = l0a[l0_idx & 1]
                                b1 = l0b_qk32[l0_idx & 1]
                                pl.set_validshape(l1q, [64, 128])
                                pl.move(a1, l1q, offset=[0, 128])
                                pl.set_validshape(l1q, [64, 512])
                                pl.set_validshape(l1k_zn_cur1, [128, 32])
                                pl.move(b1, l1k_zn_cur1, offset=[128, 0])
                                pl.set_validshape(l1k_zn_cur1, [512, 128])
                                pl.matmul_acc(l0c_s32_cur1, l0c_s32_cur1, a1, b1, phase=pl.AccPhase.Partial)
                                l0_idx = l0_idx + 1

                                a2 = l0a[l0_idx & 1]
                                b2 = l0b_qk32[l0_idx & 1]
                                pl.set_validshape(l1q, [64, 128])
                                pl.move(a2, l1q, offset=[0, 256])
                                pl.set_validshape(l1q, [64, 512])
                                pl.set_validshape(l1k_zn_cur1, [128, 32])
                                pl.move(b2, l1k_zn_cur1, offset=[256, 0])
                                pl.set_validshape(l1k_zn_cur1, [512, 128])
                                pl.matmul_acc(l0c_s32_cur1, l0c_s32_cur1, a2, b2, phase=pl.AccPhase.Partial)
                                l0_idx = l0_idx + 1

                                a3 = l0a[l0_idx & 1]
                                b3 = l0b_qk32[l0_idx & 1]
                                pl.set_validshape(l1q, [64, 128])
                                pl.move(a3, l1q, offset=[0, 384])
                                pl.set_validshape(l1q, [64, 512])
                                pl.set_validshape(l1k_zn_cur1, [128, 32])
                                pl.move(b3, l1k_zn_cur1, offset=[384, 0])
                                pl.set_validshape(l1k_zn_cur1, [512, 128])
                                pl.matmul_acc(l0c_s32_cur1, l0c_s32_cur1, a3, b3, phase=pl.AccPhase.Final)
                                l0_idx = l0_idx + 1

                                if s1 >= 2:
                                    if sslot1 == 0:
                                        pl.system.wait_cross_core(
                                            pipe=P.FIX, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                    else:
                                        pl.system.wait_cross_core(
                                            pipe=P.FIX, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                pl.move(
                                    ub_s32_cur1, l0c_s32_cur1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                                    phase=pl.STPhase.Final,
                                )
                            else:
                                if vn1 <= 64:
                                    a0 = l0a[l0_idx & 1]
                                    b0 = l0b_qk64[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a0, l1q, offset=[0, 0])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 64])
                                    pl.move(b0, l1k_zn_cur1, offset=[0, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul(l0c_s64_cur1, a0, b0, phase=pl.AccPhase.Partial)
                                    l0_idx = l0_idx + 1

                                    a1 = l0a[l0_idx & 1]
                                    b1 = l0b_qk64[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a1, l1q, offset=[0, 128])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 64])
                                    pl.move(b1, l1k_zn_cur1, offset=[128, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul_acc(l0c_s64_cur1, l0c_s64_cur1, a1, b1, phase=pl.AccPhase.Partial)
                                    l0_idx = l0_idx + 1

                                    a2 = l0a[l0_idx & 1]
                                    b2 = l0b_qk64[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a2, l1q, offset=[0, 256])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 64])
                                    pl.move(b2, l1k_zn_cur1, offset=[256, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul_acc(l0c_s64_cur1, l0c_s64_cur1, a2, b2, phase=pl.AccPhase.Partial)
                                    l0_idx = l0_idx + 1

                                    a3 = l0a[l0_idx & 1]
                                    b3 = l0b_qk64[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a3, l1q, offset=[0, 384])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 64])
                                    pl.move(b3, l1k_zn_cur1, offset=[384, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul_acc(l0c_s64_cur1, l0c_s64_cur1, a3, b3, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    if s1 >= 2:
                                        if sslot1 == 0:
                                            pl.system.wait_cross_core(
                                                pipe=P.FIX, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                        else:
                                            pl.system.wait_cross_core(
                                                pipe=P.FIX, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                    pl.move(
                                        ub_s64_cur1, l0c_s64_cur1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                                        phase=pl.STPhase.Final,
                                    )
                                else:
                                    a0 = l0a[l0_idx & 1]
                                    b0 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a0, l1q, offset=[0, 0])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 128])
                                    pl.move(b0, l1k_zn_cur1, offset=[0, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul(l0c_s_cur1, a0, b0, phase=pl.AccPhase.Partial)
                                    l0_idx = l0_idx + 1

                                    a1 = l0a[l0_idx & 1]
                                    b1 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a1, l1q, offset=[0, 128])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 128])
                                    pl.move(b1, l1k_zn_cur1, offset=[128, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul_acc(l0c_s_cur1, l0c_s_cur1, a1, b1, phase=pl.AccPhase.Partial)
                                    l0_idx = l0_idx + 1

                                    a2 = l0a[l0_idx & 1]
                                    b2 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a2, l1q, offset=[0, 256])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 128])
                                    pl.move(b2, l1k_zn_cur1, offset=[256, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul_acc(l0c_s_cur1, l0c_s_cur1, a2, b2, phase=pl.AccPhase.Partial)
                                    l0_idx = l0_idx + 1

                                    a3 = l0a[l0_idx & 1]
                                    b3 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1q, [64, 128])
                                    pl.move(a3, l1q, offset=[0, 384])
                                    pl.set_validshape(l1q, [64, 512])
                                    pl.set_validshape(l1k_zn_cur1, [128, 128])
                                    pl.move(b3, l1k_zn_cur1, offset=[384, 0])
                                    pl.set_validshape(l1k_zn_cur1, [512, 128])
                                    pl.matmul_acc(l0c_s_cur1, l0c_s_cur1, a3, b3, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    if s1 >= 2:
                                        if sslot1 == 0:
                                            pl.system.wait_cross_core(
                                                pipe=P.FIX, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                        else:
                                            pl.system.wait_cross_core(
                                                pipe=P.FIX, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                    pl.move(
                                        ub_s_cur1, l0c_s_cur1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
                                        phase=pl.STPhase.Final,
                                    )

                        if sslot1 == 0:
                            pl.system.set_cross_core(pipe=P.FIX, event_id=6, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                        else:
                            pl.system.set_cross_core(pipe=P.FIX, event_id=7, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

                        # Advance Stage-1 cursor and immediately prefetch next row's Q (overlaps with Stage-2 PV!)
                        t1 = t1 + 1
                        if t1 >= tot1:
                            t1 = 0
                            r1 = r1 + 1
                            found1 = 0
                            while (r1 < row_count) & (found1 == 0):
                                mm = m_first + r1
                                no1 = pl.getval(ori_lens, mm)
                                to1 = (no1 + 127) // 128
                                nc1 = 0
                                tc1 = 0
                                if HAS_CMP == 1:
                                    nc1 = pl.getval(cmp_lt, mm)
                                    tc1 = (nc1 + 127) // 128
                                tot1 = to1 + tc1
                                if tot1 > 0:
                                    found1 = 1
                                else:
                                    r1 = r1 + 1
                            if found1 != 0:
                                pl.load(l1q, q, [m_first + r1, 0, 0])

                    if clk >= 2:
                        s2 = clk - 2
                        if all_tot2 == 1:
                            if (s2 & 1) == 0:
                                kslot2 = (s2 // 2) & 1
                            else:
                                kslot2 = 2
                        else:
                            kslot2 = s2 % 3
                        pslot2 = s2 & 1
                        l1k_cur2 = l1k_grp[kslot2]
                        l1p_cur2 = l1p_grp[pslot2]

                        if t2 < to2:
                            vn2 = pl.min(128, no2 - t2 * 128)
                        else:
                            vn2 = pl.min(128, nc2 - (t2 - to2) * 128)

                        if pslot2 == 0:
                            pl.system.wait_cross_core(
                                pipe=P.MTE1, event_id=8, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                            )
                        else:
                            pl.system.wait_cross_core(
                                pipe=P.MTE1, event_id=9, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                            )

                        if vn2 <= 16:
                            ap16 = l0a_16[l0_idx & 1]
                            pl.set_validshape(l1p_cur2, [64, 16])
                            pl.move(ap16, l1p_cur2, offset=[0, 0])
                            pl.set_validshape(l1p_cur2, [64, 128])

                            bv0 = l0b_16[l0_idx & 1]
                            pl.set_validshape(l1k_cur2, [16, 128])
                            pl.move(bv0, l1k_cur2, offset=[0, 0])
                            pl.set_validshape(l1k_cur2, [128, 512])
                            pl.matmul(l0c_o0, ap16, bv0, phase=pl.AccPhase.Final)
                            l0_idx = l0_idx + 1

                            bv1 = l0b_16[l0_idx & 1]
                            pl.set_validshape(l1k_cur2, [16, 128])
                            pl.move(bv1, l1k_cur2, offset=[0, 128])
                            pl.set_validshape(l1k_cur2, [128, 512])
                            pl.matmul(l0c_o1, ap16, bv1, phase=pl.AccPhase.Final)
                            l0_idx = l0_idx + 1

                            bv2 = l0b_16[l0_idx & 1]
                            pl.set_validshape(l1k_cur2, [16, 128])
                            pl.move(bv2, l1k_cur2, offset=[0, 256])
                            pl.set_validshape(l1k_cur2, [128, 512])
                            pl.matmul(l0c_o2, ap16, bv2, phase=pl.AccPhase.Final)
                            l0_idx = l0_idx + 1

                            bv3 = l0b_16[l0_idx & 1]
                            pl.set_validshape(l1k_cur2, [16, 128])
                            pl.move(bv3, l1k_cur2, offset=[0, 384])
                            pl.set_validshape(l1k_cur2, [128, 512])
                            pl.matmul(l0c_o3, ap16, bv3, phase=pl.AccPhase.Final)
                            l0_idx = l0_idx + 1
                        else:
                            if vn2 <= 32:
                                ap32 = l0a_32[l0_idx & 1]
                                pl.set_validshape(l1p_cur2, [64, 32])
                                pl.move(ap32, l1p_cur2, offset=[0, 0])
                                pl.set_validshape(l1p_cur2, [64, 128])

                                bv0 = l0b_32[l0_idx & 1]
                                pl.set_validshape(l1k_cur2, [32, 128])
                                pl.move(bv0, l1k_cur2, offset=[0, 0])
                                pl.set_validshape(l1k_cur2, [128, 512])
                                pl.matmul(l0c_o0, ap32, bv0, phase=pl.AccPhase.Final)
                                l0_idx = l0_idx + 1

                                bv1 = l0b_32[l0_idx & 1]
                                pl.set_validshape(l1k_cur2, [32, 128])
                                pl.move(bv1, l1k_cur2, offset=[0, 128])
                                pl.set_validshape(l1k_cur2, [128, 512])
                                pl.matmul(l0c_o1, ap32, bv1, phase=pl.AccPhase.Final)
                                l0_idx = l0_idx + 1

                                bv2 = l0b_32[l0_idx & 1]
                                pl.set_validshape(l1k_cur2, [32, 128])
                                pl.move(bv2, l1k_cur2, offset=[0, 256])
                                pl.set_validshape(l1k_cur2, [128, 512])
                                pl.matmul(l0c_o2, ap32, bv2, phase=pl.AccPhase.Final)
                                l0_idx = l0_idx + 1

                                bv3 = l0b_32[l0_idx & 1]
                                pl.set_validshape(l1k_cur2, [32, 128])
                                pl.move(bv3, l1k_cur2, offset=[0, 384])
                                pl.set_validshape(l1k_cur2, [128, 512])
                                pl.matmul(l0c_o3, ap32, bv3, phase=pl.AccPhase.Final)
                                l0_idx = l0_idx + 1
                            else:
                                if vn2 <= 64:
                                    ap64 = l0a_64[l0_idx & 1]
                                    pl.set_validshape(l1p_cur2, [64, 64])
                                    pl.move(ap64, l1p_cur2, offset=[0, 0])
                                    pl.set_validshape(l1p_cur2, [64, 128])

                                    bv0 = l0b_64[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [64, 128])
                                    pl.move(bv0, l1k_cur2, offset=[0, 0])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o0, ap64, bv0, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    bv1 = l0b_64[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [64, 128])
                                    pl.move(bv1, l1k_cur2, offset=[0, 128])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o1, ap64, bv1, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    bv2 = l0b_64[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [64, 128])
                                    pl.move(bv2, l1k_cur2, offset=[0, 256])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o2, ap64, bv2, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    bv3 = l0b_64[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [64, 128])
                                    pl.move(bv3, l1k_cur2, offset=[0, 384])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o3, ap64, bv3, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1
                                else:
                                    ap = l0a[l0_idx & 1]
                                    pl.move(ap, l1p_cur2, offset=[0, 0])

                                    bv0 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [128, 128])
                                    pl.move(bv0, l1k_cur2, offset=[0, 0])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o0, ap, bv0, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    bv1 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [128, 128])
                                    pl.move(bv1, l1k_cur2, offset=[0, 128])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o1, ap, bv1, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    bv2 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [128, 128])
                                    pl.move(bv2, l1k_cur2, offset=[0, 256])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o2, ap, bv2, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                                    bv3 = l0b[l0_idx & 1]
                                    pl.set_validshape(l1k_cur2, [128, 128])
                                    pl.move(bv3, l1k_cur2, offset=[0, 384])
                                    pl.set_validshape(l1k_cur2, [128, 512])
                                    pl.matmul(l0c_o3, ap, bv3, phase=pl.AccPhase.Final)
                                    l0_idx = l0_idx + 1

                        # Release l1k[kslot2]
                        if all_tot2 == 1:
                            if (s2 & 1) == 0:
                                if s2 + 4 < total_steps:
                                    if kslot2 == 0:
                                        pl.system.set_cross_core(
                                            pipe=P.MTE1, event_id=3, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                    else:
                                        pl.system.set_cross_core(
                                            pipe=P.MTE1, event_id=4, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                            else:
                                if s2 + 2 < total_steps:
                                    pl.system.set_cross_core(
                                        pipe=P.MTE1, event_id=5, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                        else:
                            if s2 + 3 < total_steps:
                                if kslot2 == 0:
                                    pl.system.set_cross_core(
                                        pipe=P.MTE1, event_id=3, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                else:
                                    if kslot2 == 1:
                                        pl.system.set_cross_core(
                                            pipe=P.MTE1, event_id=4, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                    else:
                                        pl.system.set_cross_core(
                                            pipe=P.MTE1, event_id=5, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )

                        if prev_need_wait12 != 0:
                            pl.system.wait_cross_core(
                                pipe=P.FIX, event_id=12, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                            )
                        if (t2 == 0) & (tot2 > 1):
                            # Zero-copy init: write tile 0 directly into ub_res0..3; AIV skips accum_init_vf
                            pl.move(
                                ub_res0, l0c_o0, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            pl.move(
                                ub_res1, l0c_o1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            pl.move(
                                ub_res2, l0c_o2, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            pl.move(
                                ub_res3, l0c_o3, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            prev_need_wait12 = 0
                        else:
                            pl.move(
                                ub_o0, l0c_o0, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            pl.move(
                                ub_o1, l0c_o1, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            pl.move(
                                ub_o2, l0c_o2, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            pl.move(
                                ub_o3, l0c_o3, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final
                            )
                            pl.system.set_cross_core(
                                pipe=P.FIX, event_id=11, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                            )
                            prev_need_wait12 = 1

                        # Advance Stage-2 cursor
                        t2 = t2 + 1
                        if t2 >= tot2:
                            t2 = 0
                            r2 = r2 + 1
                            found2 = 0
                            while (r2 < row_count) & (found2 == 0):
                                mm = m_first + r2
                                no2 = pl.getval(ori_lens, mm)
                                to2 = (no2 + 127) // 128
                                nc2 = 0
                                tc2 = 0
                                if HAS_CMP == 1:
                                    nc2 = pl.getval(cmp_lt, mm)
                                    tc2 = (nc2 + 127) // 128
                                tot2 = to2 + tc2
                                if tot2 > 0:
                                    found2 = 1
                                else:
                                    r2 = r2 + 1

    with pl.section_vector():
        ub_m_grp = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_M0_ADDR, UB_M1_ADDR],
            mutex_ids=[1, 12],
            depth=2,
        )
        ub_l_grp = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_L0_ADDR, UB_L1_ADDR],
            mutex_ids=[2, 13],
            depth=2,
        )
        ub_al_grp = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_AL0_ADDR, UB_AL1_ADDR],
            mutex_ids=[3, 14],
            depth=2,
        )
        ub_tmax = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_TMAX_ADDR],
            mutex_ids=[17],
            depth=1,
        )[0]
        ub_tsum = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_TSUM_ADDR],
            mutex_ids=[18],
            depth=1,
        )[0]
        ub_sk = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_SK_ADDR],
            mutex_ids=[19],
            depth=1,
        )[0]
        ub_sk32 = pl.make_tile_group(
            type=pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_SK_ADDR],
            mutex_ids=[19],
            depth=1,
        )[0]
        ub_lse = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_LSE_ADDR],
            mutex_ids=[20],
            depth=1,
        )[0]
        ub_lse32 = pl.make_tile_group(
            type=pl.TileType(shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_LSE_ADDR],
            mutex_ids=[20],
            depth=1,
        )[0]
        ub_offs = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_OFFS_ADDR],
            mutex_ids=[21],
            depth=1,
        )[0]
        ub_offs_u16 = pl.make_tile_group(
            type=pl.TileType(shape=[1, 256], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_OFFS_ADDR],
            mutex_ids=[21],
            depth=1,
        )[0]
        ub_cached_u16 = pl.make_tile_group(
            type=pl.TileType(shape=[1, 256], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_CACHED_OFFS_ADDR],
            mutex_ids=[0],
            depth=1,
        )[0]
        ub_match = pl.make_tile_group(
            type=pl.TileType(shape=[1, 64], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_MATCH_ADDR],
            mutex_ids=[9],
            depth=1,
        )[0]
        ub_s_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_s64_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_s32_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_s16_grp = pl.make_tile_group(
            type=pl.TileType(shape=[32, 16], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_S0_ADDR, UB_S1_ADDR],
            mutex_ids=[4, 26],
            depth=2,
        )
        ub_res0 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES0_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_res1 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES1_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_res2 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES2_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_res3 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RES3_ADDR],
            mutex_ids=[31],
            depth=1,
        )[0]
        ub_o0 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O0_ADDR],
            mutex_ids=[5],
            depth=1,
        )[0]
        ub_o1 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O1_ADDR],
            mutex_ids=[6],
            depth=1,
        )[0]
        ub_o2 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O2_ADDR],
            mutex_ids=[7],
            depth=1,
        )[0]
        ub_o3 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_O3_ADDR],
            mutex_ids=[8],
            depth=1,
        )[0]
        ub_pnz = pl.make_tile_group(
            type=pl.TileType(shape=[32, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ),
            addrs=[UB_PNZ_ADDR],
            mutex_ids=[22],
            depth=1,
        )[0]
        ub_pnz64 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 64], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ),
            addrs=[UB_PNZ_ADDR],
            mutex_ids=[22],
            depth=1,
        )[0]
        ub_pnz32 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 32], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ),
            addrs=[UB_PNZ_ADDR],
            mutex_ids=[22],
            depth=1,
        )[0]
        ub_pnz16 = pl.make_tile_group(
            type=pl.TileType(shape=[32, 16], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ),
            addrs=[UB_PNZ_ADDR],
            mutex_ids=[22],
            depth=1,
        )[0]

        ub_raw_16_grp = pl.make_tile_group(
            type=pl.TileType(shape=[16, KV_RECORD_BYTES_QM1], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_RAW0_ADDR, UB_RAW1_ADDR],
            mutex_ids=[23, 15],
            depth=2,
        )
        ub_raw_rows0 = pl.make_tile_group(
            type=pl.TileType(shape=[1, KV_RECORD_BYTES_QM1], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
            addrs=UB_RAW0_ROW_ADDRS,
            mutex_ids=UB_RAW0_ROW_MUTEX,
            depth=16,
        )
        ub_raw_rows1 = pl.make_tile_group(
            type=pl.TileType(shape=[1, KV_RECORD_BYTES_QM1], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
            addrs=UB_RAW1_ROW_ADDRS,
            mutex_ids=UB_RAW1_ROW_MUTEX,
            depth=16,
        )
        ub_raw_fp8_grp = pl.make_tile_group(
            type=pl.TileType(
                shape=[16, KV_RECORD_BYTES_QM1], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[UB_RAW0_ADDR, UB_RAW1_ADDR],
            mutex_ids=[23, 15],
            depth=2,
        )
        ub_raw_bf16_grp = pl.make_tile_group(
            type=pl.TileType(
                shape=[16, KV_RECORD_BYTES_QM1 // 2], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
            ),
            addrs=[UB_RAW0_ADDR, UB_RAW1_ADDR],
            mutex_ids=[23, 15],
            depth=2,
        )
        ub_knz_grp = pl.make_tile_group(
            type=pl.TileType(shape=[16, 512], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ),
            addrs=[UB_KNZ0_ADDR, UB_KNZ1_ADDR],
            mutex_ids=[24, 16],
            depth=2,
        )
        ub_out = pl.make_tile_group(
            type=pl.TileType(shape=[16, 512], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec),
            addrs=[UB_OUT_ADDR],
            mutex_ids=[25],
            depth=1,
        )[0]

        l1k_grp = pl.make_tile_group(
            type=pl.TileType(shape=[128, 512], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[L1_K0_ADDR, L1_K1_ADDR, L1_K2_ADDR],
            mutex_ids=[10, 27, 30],
            depth=3,
        )
        l1p_grp = pl.make_tile_group(
            type=pl.TileType(shape=[64, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat),
            addrs=[L1_P0_ADDR, L1_P1_ADDR],
            mutex_ids=[11, 28],
            depth=2,
        )

        blk = pl.get_block_idx() // pl.get_subblock_num()
        sub = pl.get_subblock_idx()
        fa = blk * FA_METADATA_SIZE
        enable = pl.getval(metadata, fa)
        if enable != 0:
            bn2s = pl.getval(metadata, fa + 1)
            m_s = pl.getval(metadata, fa + 2)
            bn2e = pl.getval(metadata, fa + 4)
            m_e = pl.getval(metadata, fa + 5)
            m_first = pl.getval(cu_seqlens_q, bn2s) + m_s
            m_last = pl.getval(cu_seqlens_q, bn2e) + m_e
            row_count = m_last - m_first

            pl.load(ub_sk32, sinks, [sub * 32])
            ori_kv_ptr = pl.make_ptr(ori_kv)
            if HAS_CMP == 1:
                cmp_lt = pl.make_tensor(cmp_lens, [m_last], [1])
                cmp_offs_t = pl.make_tensor(cmp_offs, [m_last, k_cmp_stride], [k_cmp_stride, 1])

            # Pre-count total non-empty tiles and immediately materialize empty rows
            total_steps = 0
            all_tot2 = HAS_CMP
            zeroed_out = 0
            for r_scan in pl.range(0, row_count, 1):
                mm = m_first + r_scan
                no = pl.getval(ori_lens, mm)
                to = (no + 127) // 128
                tc = 0
                if HAS_CMP == 1:
                    nc = pl.getval(cmp_lt, mm)
                    tc = (nc + 127) // 128
                tot = to + tc
                if tot == 0:
                    if zeroed_out == 0:
                        zero_outc_vf(ub_out)
                        zeroed_out = 1
                    pl.store(out, ub_out, [mm, sub * 32, 0])
                    pl.store(out, ub_out, [mm, sub * 32 + 16, 0])
                    pl.store(lse, ub_sk32, [0, mm, sub * 32])
                else:
                    if (to != 1) | (tc != 1):
                        all_tot2 = 0
                    total_steps = total_steps + tot

            if total_steps > 0:
                # Initialize Stage-0 (KV load), Stage-1 (Softmax), Stage-2 (Accum) cursors
                r0 = 0
                t0 = 0
                no0 = 0
                to0 = 0
                nc0 = 0
                tot0 = 0
                found0 = 0
                b0_cur = bn2s
                cu_b_end0 = pl.getval(cu_seqlens_q, bn2s + 1)
                left0 = 0
                while (r0 < row_count) & (found0 == 0):
                    mm = m_first + r0
                    no0 = pl.getval(ori_lens, mm)
                    to0 = (no0 + 127) // 128
                    nc0 = 0
                    tc0 = 0
                    if HAS_CMP == 1:
                        nc0 = pl.getval(cmp_lt, mm)
                        tc0 = (nc0 + 127) // 128
                    tot0 = to0 + tc0
                    if tot0 > 0:
                        found0 = 1
                        if IN_KERNEL_PA == 1:
                            while mm >= cu_b_end0:
                                b0_cur = b0_cur + 1
                                cu_b_end0 = pl.getval(cu_seqlens_q, b0_cur + 1)
                            if ori_win_left_eff >= 0:
                                ori_seq_t = pl.make_tensor(ori_seq, [b0_cur + 1], [1])
                                cur_kv0 = pl.getval(ori_seq_t, b0_cur)
                                thr0 = cur_kv0 - (cu_b_end0 - mm) + 1
                                left0 = pl.max(0, thr0 - ori_win_left_eff - 1)
                            else:
                                left0 = 0
                    else:
                        r0 = r0 + 1

                r1 = r0
                t1 = 0
                no1 = no0
                to1 = to0
                nc1 = nc0
                tot1 = tot0
                ord1 = 0

                r2 = r0
                t2 = 0
                no2 = no0
                to2 = to0
                nc2 = nc0
                tot2 = tot0
                ord2 = 0

                cached_nc = -1
                cached_cmp_b = -1
                has_cached_cmp = 0
                pending_ev5 = 0
                ord0 = 0
                for clk in pl.range(0, total_steps + 3, 1):
                    # Stage 0 FIRST: load + dequant KV(s0 = clk) without blocking on Cube PV/QK
                    if clk < total_steps:
                        if all_tot2 == 1:
                            if (clk & 1) == 0:
                                kslot0 = ord0 & 1
                                if clk >= 4:
                                    if kslot0 == 0:
                                        pl.system.wait_cross_core(
                                            pipe=P.MTE3, event_id=3, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                    else:
                                        pl.system.wait_cross_core(
                                            pipe=P.MTE3, event_id=4, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                _load_and_dequant_tile(
                                    t0,
                                    to0,
                                    no0,
                                    nc0,
                                    m_first + r0,
                                    b0_cur,
                                    left0,
                                    sub,
                                    ori_kv_ptr,
                                    ori_offs,
                                    ori_bt,
                                    ori_bt_stride,
                                    ori_block_size,
                                    ori_kv_stride0,
                                    cmp_kv,
                                    cmp_offs,
                                    k_cmp_stride,
                                    cmp_bt,
                                    cmp_bt_stride,
                                    cmp_block_size,
                                    cmp_kv_stride0,
                                    ub_offs,
                                    ub_raw_16_grp,
                                    ub_raw_rows0,
                                    ub_raw_rows1,
                                    ub_raw_fp8_grp,
                                    ub_raw_bf16_grp,
                                    ub_knz_grp,
                                    l1k_grp[kslot0],
                                )
                                if kslot0 == 0:
                                    pl.system.set_cross_core(
                                        pipe=P.MTE3, event_id=0, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                else:
                                    pl.system.set_cross_core(
                                        pipe=P.MTE3, event_id=1, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                            else:
                                if pending_ev5 > 0:
                                    pl.system.wait_cross_core(
                                        pipe=P.MTE3, event_id=5, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                    pending_ev5 = pending_ev5 - 1
                                match = 0
                                if HAS_CMP == 1:
                                    if IN_KERNEL_CMP_PA == 1:
                                        if (b0_cur == cached_cmp_b) & (nc0 == cached_nc):
                                            match = 1
                                    else:
                                        if nc0 <= 32:
                                            pl.load(ub_offs, cmp_offs_t, [m_first + r0, 0])
                                            if nc0 == cached_nc:
                                                check_cmp_match_vf(ub_offs_u16, ub_cached_u16, ub_match, nc0)
                                                if pl.getval(ub_match, 0) == 0:
                                                    match = 1
                                if match == 0:
                                    if has_cached_cmp != 0:
                                        pl.system.wait_cross_core(
                                            pipe=P.MTE3, event_id=5, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                    cached_nc = -1
                                    cached_cmp_b = -1
                                    if HAS_CMP == 1:
                                        if IN_KERNEL_CMP_PA == 1:
                                            cached_cmp_b = b0_cur
                                            cached_nc = nc0
                                        else:
                                            if nc0 <= 32:
                                                copy_offs_u16_vf(ub_offs_u16, ub_cached_u16)
                                                cached_nc = nc0
                                    _load_and_dequant_tile(
                                        t0,
                                        to0,
                                        no0,
                                        nc0,
                                        m_first + r0,
                                        b0_cur,
                                        left0,
                                        sub,
                                        ori_kv_ptr,
                                        ori_offs,
                                        ori_bt,
                                        ori_bt_stride,
                                        ori_block_size,
                                        ori_kv_stride0,
                                        cmp_kv,
                                        cmp_offs,
                                        k_cmp_stride,
                                        cmp_bt,
                                        cmp_bt_stride,
                                        cmp_block_size,
                                        cmp_kv_stride0,
                                        ub_offs,
                                        ub_raw_16_grp,
                                        ub_raw_rows0,
                                        ub_raw_rows1,
                                        ub_raw_fp8_grp,
                                        ub_raw_bf16_grp,
                                        ub_knz_grp,
                                        l1k_grp[2],
                                    )
                                    has_cached_cmp = 1
                                else:
                                    pending_ev5 = pending_ev5 + 1
                                pl.system.set_cross_core(
                                    pipe=P.MTE3, event_id=2, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                )
                        else:
                            kslot0 = clk % 3
                            if clk >= 3:
                                if kslot0 == 0:
                                    pl.system.wait_cross_core(
                                        pipe=P.MTE3, event_id=3, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                else:
                                    if kslot0 == 1:
                                        pl.system.wait_cross_core(
                                            pipe=P.MTE3, event_id=4, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                    else:
                                        pl.system.wait_cross_core(
                                            pipe=P.MTE3, event_id=5, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                            _load_and_dequant_tile(
                                t0,
                                to0,
                                no0,
                                nc0,
                                m_first + r0,
                                b0_cur,
                                left0,
                                sub,
                                ori_kv_ptr,
                                ori_offs,
                                ori_bt,
                                ori_bt_stride,
                                ori_block_size,
                                ori_kv_stride0,
                                cmp_kv,
                                cmp_offs,
                                k_cmp_stride,
                                cmp_bt,
                                cmp_bt_stride,
                                cmp_block_size,
                                cmp_kv_stride0,
                                ub_offs,
                                ub_raw_16_grp,
                                ub_raw_rows0,
                                ub_raw_rows1,
                                ub_raw_fp8_grp,
                                ub_raw_bf16_grp,
                                ub_knz_grp,
                                l1k_grp[kslot0],
                            )
                            if kslot0 == 0:
                                pl.system.set_cross_core(
                                    pipe=P.MTE3, event_id=0, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                )
                            else:
                                if kslot0 == 1:
                                    pl.system.set_cross_core(
                                        pipe=P.MTE3, event_id=1, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                else:
                                    pl.system.set_cross_core(
                                        pipe=P.MTE3, event_id=2, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )

                        # Advance Stage-0 cursor
                        t0 = t0 + 1
                        if t0 >= tot0:
                            t0 = 0
                            ord0 = ord0 + 1
                            r0 = r0 + 1
                            found0 = 0
                            while (r0 < row_count) & (found0 == 0):
                                mm = m_first + r0
                                no0 = pl.getval(ori_lens, mm)
                                to0 = (no0 + 127) // 128
                                nc0 = 0
                                tc0 = 0
                                if HAS_CMP == 1:
                                    nc0 = pl.getval(cmp_lt, mm)
                                    tc0 = (nc0 + 127) // 128
                                tot0 = to0 + tc0
                                if tot0 > 0:
                                    found0 = 1
                                    if IN_KERNEL_PA == 1:
                                        while mm >= cu_b_end0:
                                            b0_cur = b0_cur + 1
                                            cu_b_end0 = pl.getval(cu_seqlens_q, b0_cur + 1)
                                        if ori_win_left_eff >= 0:
                                            ori_seq_t = pl.make_tensor(ori_seq, [b0_cur + 1], [1])
                                            cur_kv0 = pl.getval(ori_seq_t, b0_cur)
                                            thr0 = cur_kv0 - (cu_b_end0 - mm) + 1
                                            left0 = pl.max(0, thr0 - ori_win_left_eff - 1)
                                        else:
                                            left0 = 0
                                else:
                                    r0 = r0 + 1

                    if clk >= 3:
                        s2 = clk - 3
                        sslot2 = s2 & 1
                        rslot2 = ord2 & 1
                        ub_m_cur2 = ub_m_grp[rslot2]
                        ub_l_cur2 = ub_l_grp[rslot2]
                        ub_al_cur2 = ub_al_grp[sslot2]
                        m2 = m_first + r2

                        is_first2 = t2 == 0
                        is_last2 = t2 == (tot2 - 1)
                        if is_first2:
                            if is_last2:
                                lse_and_inv_vf(ub_l_cur2, ub_m_cur2, ub_lse, ub_tmax)
                                pl.store(lse, ub_lse32, [0, m2, sub * 32])
                                pl.system.wait_cross_core(
                                    pipe=P.V, event_id=11, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                )
                                accum_last_init_half_vf(ub_o0, ub_o1, ub_o2, ub_o3, ub_tmax, ub_out, 0)
                                pl.store(out, ub_out, [m2, sub * 32, 0])
                                accum_last_init_half_vf(ub_o0, ub_o1, ub_o2, ub_o3, ub_tmax, ub_out, 16)
                                if s2 + 1 < total_steps:
                                    pl.system.set_cross_core(
                                        pipe=P.V, event_id=12, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                pl.store(out, ub_out, [m2, sub * 32 + 16, 0])
                        else:
                            if is_last2:
                                lse_and_inv_vf(ub_l_cur2, ub_m_cur2, ub_lse, ub_tmax)
                                pl.store(lse, ub_lse32, [0, m2, sub * 32])
                                pl.system.wait_cross_core(
                                    pipe=P.V, event_id=11, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                )
                                accum_last_half_vf(
                                    ub_res0,
                                    ub_res1,
                                    ub_res2,
                                    ub_res3,
                                    ub_o0,
                                    ub_o1,
                                    ub_o2,
                                    ub_o3,
                                    ub_al_cur2,
                                    ub_tmax,
                                    ub_out,
                                    0,
                                )
                                pl.store(out, ub_out, [m2, sub * 32, 0])
                                accum_last_half_vf(
                                    ub_res0,
                                    ub_res1,
                                    ub_res2,
                                    ub_res3,
                                    ub_o0,
                                    ub_o1,
                                    ub_o2,
                                    ub_o3,
                                    ub_al_cur2,
                                    ub_tmax,
                                    ub_out,
                                    16,
                                )
                                if s2 + 1 < total_steps:
                                    pl.system.set_cross_core(
                                        pipe=P.V, event_id=12, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                pl.store(out, ub_out, [m2, sub * 32 + 16, 0])
                            else:
                                pl.system.wait_cross_core(
                                    pipe=P.V, event_id=11, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                )
                                accum_vf(ub_res0, ub_res1, ub_res2, ub_res3, ub_o0, ub_o1, ub_o2, ub_o3, ub_al_cur2)
                                if s2 + 1 < total_steps:
                                    pl.system.set_cross_core(
                                        pipe=P.V, event_id=12, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )

                        # Advance Stage-2 cursor
                        t2 = t2 + 1
                        if t2 >= tot2:
                            t2 = 0
                            ord2 = ord2 + 1
                            r2 = r2 + 1
                            found2 = 0
                            while (r2 < row_count) & (found2 == 0):
                                mm = m_first + r2
                                no2 = pl.getval(ori_lens, mm)
                                to2 = (no2 + 127) // 128
                                nc2 = 0
                                tc2 = 0
                                if HAS_CMP == 1:
                                    nc2 = pl.getval(cmp_lt, mm)
                                    tc2 = (nc2 + 127) // 128
                                tot2 = to2 + tc2
                                if tot2 > 0:
                                    found2 = 1
                                else:
                                    r2 = r2 + 1

                    if (clk >= 1) & (clk <= total_steps):
                        s1 = clk - 1
                        sslot1 = s1 & 1
                        rslot1 = ord1 & 1
                        ub_s_cur1 = ub_s_grp[sslot1]
                        ub_s64_cur1 = ub_s64_grp[sslot1]
                        ub_s32_cur1 = ub_s32_grp[sslot1]
                        ub_s16_cur1 = ub_s16_grp[sslot1]
                        l1p_cur1 = l1p_grp[sslot1]
                        ub_m_cur1 = ub_m_grp[rslot1]
                        ub_l_cur1 = ub_l_grp[rslot1]
                        ub_al_cur1 = ub_al_grp[sslot1]

                        if t1 == 0:
                            seed_vf(ub_sk, ub_m_cur1, ub_l_cur1)

                        if sslot1 == 0:
                            pl.system.wait_cross_core(pipe=P.V, event_id=6, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                        else:
                            pl.system.wait_cross_core(pipe=P.V, event_id=7, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

                        if t1 < to1:
                            valid_n1 = pl.min(128, no1 - t1 * 128)
                        else:
                            valid_n1 = pl.min(128, nc1 - (t1 - to1) * 128)
                        if valid_n1 <= 16:
                            softmax_16_vf(
                                ub_s16_cur1, ub_pnz16, ub_tsum, ub_tmax, ub_m_cur1, ub_al_cur1, valid_n1, scale_arg
                            )
                            if s1 + 2 < total_steps:
                                if sslot1 == 0:
                                    pl.system.set_cross_core(
                                        pipe=P.V, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                                else:
                                    pl.system.set_cross_core(
                                        pipe=P.V, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                    )
                            update_l_vf(ub_l_cur1, ub_al_cur1, ub_tsum)
                            pl.insert(l1p_cur1, ub_pnz16, [sub * 32, 0])
                        else:
                            if valid_n1 <= 32:
                                softmax_32_vf(
                                    ub_s32_cur1, ub_pnz32, ub_tsum, ub_tmax, ub_m_cur1, ub_al_cur1, valid_n1, scale_arg
                                )
                                if s1 + 2 < total_steps:
                                    if sslot1 == 0:
                                        pl.system.set_cross_core(
                                            pipe=P.V, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                    else:
                                        pl.system.set_cross_core(
                                            pipe=P.V, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                        )
                                update_l_vf(ub_l_cur1, ub_al_cur1, ub_tsum)
                                pl.insert(l1p_cur1, ub_pnz32, [sub * 32, 0])
                            else:
                                if valid_n1 <= 64:
                                    softmax_64_vf(
                                        ub_s64_cur1, ub_pnz64, ub_tsum, ub_tmax, ub_m_cur1, ub_al_cur1, valid_n1,
                                        scale_arg,
                                    )
                                    if s1 + 2 < total_steps:
                                        if sslot1 == 0:
                                            pl.system.set_cross_core(
                                                pipe=P.V, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                        else:
                                            pl.system.set_cross_core(
                                                pipe=P.V, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                    update_l_vf(ub_l_cur1, ub_al_cur1, ub_tsum)
                                    pl.insert(l1p_cur1, ub_pnz64, [sub * 32, 0])
                                else:
                                    c_o1 = valid_n1 // 2
                                    softmax_vf(
                                        ub_s_cur1, ub_pnz, ub_tsum, ub_tmax, ub_m_cur1, ub_al_cur1, valid_n1, scale_arg,
                                            c_o1
                                    )
                                    if s1 + 2 < total_steps:
                                        if sslot1 == 0:
                                            pl.system.set_cross_core(
                                                pipe=P.V, event_id=13, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                        else:
                                            pl.system.set_cross_core(
                                                pipe=P.V, event_id=14, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                                            )
                                    update_l_vf(ub_l_cur1, ub_al_cur1, ub_tsum)
                                    pl.insert(l1p_cur1, ub_pnz, [sub * 32, 0])
                        if sslot1 == 0:
                            pl.system.set_cross_core(
                                pipe=P.MTE3, event_id=8, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                            )
                        else:
                            pl.system.set_cross_core(
                                pipe=P.MTE3, event_id=9, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
                            )

                        # Advance Stage-1 cursor
                        t1 = t1 + 1
                        if t1 >= tot1:
                            t1 = 0
                            ord1 = ord1 + 1
                            r1 = r1 + 1
                            found1 = 0
                            while (r1 < row_count) & (found1 == 0):
                                mm = m_first + r1
                                no1 = pl.getval(ori_lens, mm)
                                to1 = (no1 + 127) // 128
                                nc1 = 0
                                tc1 = 0
                                if HAS_CMP == 1:
                                    nc1 = pl.getval(cmp_lt, mm)
                                    tc1 = (nc1 + 127) // 128
                                tot1 = to1 + tc1
                                if tot1 > 0:
                                    found1 = 1
                                else:
                                    r1 = r1 + 1

                while pending_ev5 > 0:
                    pl.system.wait_cross_core(pipe=P.MTE3, event_id=5, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                    pending_ev5 = pending_ev5 - 1


# ===========================================================================
# Host metadata planner (tile-weight balanced) & AscendC-compatible wrapper
# ===========================================================================


def _get_cube_core_num(device=None) -> int:
    try:
        from pypto_pro.runtime.platform import get_platform_info

        info = get_platform_info()
        cores = int(getattr(info, "cube_core_num", 32))
        return max(1, min(cores, AIC_CORE_MAX_NUM))
    except Exception:
        return 32


def _resolve_cu_seqlens_q(
    cu_seqlens_q: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    batch_size: int,
    max_seqlen_q: Optional[int],
    layout_q: str,
    device,
) -> tuple[list[int], torch.Tensor]:
    if cu_seqlens_q is not None:
        cu_list = [int(x) for x in cu_seqlens_q.detach().cpu().tolist()]
        cu_dev = cu_seqlens_q.to(device=device, dtype=torch.int32).contiguous()
        return cu_list, cu_dev
    if seqused_q is not None:
        lens = [int(x) for x in seqused_q.detach().cpu().tolist()]
    elif layout_q == "BSND" and max_seqlen_q is not None:
        lens = [int(max_seqlen_q)] * int(batch_size)
    else:
        raise ValueError("cu_seqlens_q or seqused_q (or BSND max_seqlen_q) must be provided")
    cu_list = [0]
    for length in lens:
        cu_list.append(cu_list[-1] + length)
    return cu_list, torch.tensor(cu_list, dtype=torch.int32, device=device)


@dataclass(frozen=True)
class _MaskParams:
    """Mask and compressed-side settings shared by the planner and the offset-table builder."""

    cmp_ratio: int
    ori_mask_mode: int
    cmp_mask_mode: int
    ori_win_left: int
    ori_win_right: int
    has_cmp_kv: bool
    ori_topk: Optional[int]
    cmp_topk: Optional[int]


def _ceil_tiles(rows: int) -> int:
    return (rows + TILE_K - 1) // TILE_K


def _ori_tile_rows(kv_len: int, act_q: int, i_s1: int, params: _MaskParams) -> tuple[int, int]:
    """Valid ori KV rows of one query row and the number of 128-row tiles they need."""
    threshold = kv_len - act_q + i_s1 + 1
    if params.ori_mask_mode == 3:
        left, right = 0, min(max(threshold, 0), kv_len)
    elif params.ori_mask_mode == 4:
        left = 0 if params.ori_win_left == -1 else max(threshold - params.ori_win_left - 1, 0)
        right = kv_len if params.ori_win_right == -1 else min(max(threshold + params.ori_win_right, 0), kv_len)
    else:
        left, right = 0, kv_len
    n_ori = max(0, right - min(left, kv_len))
    if params.ori_topk:
        n_ori = min(n_ori, int(params.ori_topk))
    return n_ori, _ceil_tiles(n_ori)


def _cmp_tile_rows(act_q: int, i_s1: int, seq_cmp: int, restored: int, params: _MaskParams) -> tuple[int, int]:
    """Valid cmp KV rows of one query row and the number of 128-row tiles they need."""
    if not params.has_cmp_kv:
        return 0, 0
    if params.cmp_mask_mode == 3:
        thr = max(0, (restored - act_q + i_s1 + 1) // params.cmp_ratio)
    else:
        thr = seq_cmp
    n_cmp = min(thr, int(params.cmp_topk)) if params.cmp_topk else thr
    return n_cmp, _ceil_tiles(n_cmp)


def _row_cost_us(n_ori: int, t_ori: int, n_cmp: int, t_cmp: int) -> float:
    """Per-row cost in us (measured on Ascend 950PR): a row has a ~2.8 us latency floor;
    beyond that each tile costs ~0.12 us + 1.75 us * (rows / TILE_K)."""
    cost = 1.16 + 0.12 * (t_ori + t_cmp)
    if t_ori:
        cost += 1.75 * ((t_ori - 1) + (n_ori - (t_ori - 1) * TILE_K) / TILE_K)
    if t_cmp:
        cost += 1.75 * ((t_cmp - 1) + (n_cmp - (t_cmp - 1) * TILE_K) / TILE_K)
    return max(2.8, cost)


def _estimate_row_weights(
    cu_list: list[int],
    seqused_ori_kv: Optional[torch.Tensor],
    seqused_cmp_kv: Optional[torch.Tensor],
    cmp_residual_kv: Optional[torch.Tensor],
    params: _MaskParams,
) -> list[int]:
    """Estimated cost of every query row, in units of 0.01 us."""
    total_rows = cu_list[-1]
    if seqused_ori_kv is None:
        return [1] * total_rows
    seq_ori = [int(x) for x in seqused_ori_kv.detach().cpu().tolist()]
    seq_cmp = _cpu_int_list(seqused_cmp_kv)
    cmp_res = _cpu_int_list(cmp_residual_kv)

    weights = []
    for b in range(len(cu_list) - 1):
        act_q = cu_list[b + 1] - cu_list[b]
        cur_cmp = seq_cmp[b] if seq_cmp is not None else 0
        cur_restored = cur_cmp * params.cmp_ratio
        if params.has_cmp_kv and cmp_res is not None and params.cmp_mask_mode == 3 and params.cmp_ratio != 1:
            cur_restored += cmp_res[b]
        for i_s1 in range(act_q):
            n_ori, t_ori = _ori_tile_rows(seq_ori[b], act_q, i_s1, params)
            n_cmp, t_cmp = _cmp_tile_rows(act_q, i_s1, cur_cmp, cur_restored, params)
            if t_ori + t_cmp == 0:
                weights.append(1)
            else:
                weights.append(int(round(100 * _row_cost_us(n_ori, t_ori, n_cmp, t_cmp))))
    return weights


def _cpu_int_list(tensor: Optional[torch.Tensor]) -> Optional[list[int]]:
    return [int(x) for x in tensor.detach().cpu().tolist()] if tensor is not None else None


def _check_metadata_args(num_heads_q: int, num_heads_kv: int, head_dim: int, quant_mode: int) -> None:
    checks = (
        (quant_mode == 1, f"Only quant_mode=1 is supported, got {quant_mode}"),
        (num_heads_kv == 1, f"num_heads_kv must be 1, got {num_heads_kv}"),
        (head_dim == HEAD_DIM, f"head_dim must be {HEAD_DIM}, got {head_dim}"),
        (0 < num_heads_q <= 128, f"num_heads_q must be in (0, 128], got {num_heads_q}"),
    )
    for ok, message in checks:
        if not ok:
            raise ValueError(message)


def _resolve_device_and_batch(device, batch_size: Optional[int], args: dict) -> tuple:
    if device is None:
        for tensor in (args["cu_seqlens_q"], args["seqused_q"], args["seqused_ori_kv"], args["cu_seqlens_ori_kv"]):
            if tensor is not None:
                device = tensor.device
                break
    if device is None:
        device = torch.device("npu")
    if batch_size is None:
        cu = args["cu_seqlens_q"]
        if cu is not None:
            batch_size = int(cu.numel()) - 1
        elif args["seqused_q"] is not None:
            batch_size = int(args["seqused_q"].numel())
        elif args["seqused_ori_kv"] is not None:
            batch_size = int(args["seqused_ori_kv"].numel())
        else:
            batch_size = 1
    return device, batch_size


def _locate_row(cu_list: list[int], global_row: int) -> tuple[int, int]:
    """(batch index, row inside the batch) of a flattened query row."""
    if global_row >= cu_list[-1]:
        b = len(cu_list) - 2
        return b, cu_list[b + 1] - cu_list[b]
    lo, hi = 0, len(cu_list) - 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cu_list[mid] <= global_row:
            lo = mid
        else:
            hi = mid - 1
    return lo, global_row - cu_list[lo]


def _partition_rows(weights: list[int], total_rows: int, blocks: int) -> list[int]:
    """Row index where each block starts; the last block takes all remaining rows."""
    prefix = [0]
    for weight in weights:
        prefix.append(prefix[-1] + weight)
    total_weight = prefix[-1]
    starts = [0]
    for blk in range(1, blocks):
        target = (total_weight * blk) // blocks
        # First row whose prefix reaches the target, keeping >=1 row for every remaining block.
        lo, hi = starts[-1] + 1, total_rows - (blocks - blk)
        while lo < hi:
            mid = (lo + hi) // 2
            if prefix[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        starts.append(lo)
    return starts


def _write_block_descriptor(md: torch.Tensor, blk: int, cu_list: list[int], start: int, end: int) -> None:
    fa = blk * FA_METADATA_SIZE
    bn2s, ms = _locate_row(cu_list, start)
    bn2e, me = _locate_row(cu_list, end)
    md[fa] = 1
    md[fa + 1] = bn2s
    md[fa + 2] = ms
    md[fa + 4] = bn2e
    md[fa + 5] = me


def mixed_quant_sparse_flash_mla_metadata(
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    quant_mode: int = 1,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_ori_kv: Optional[torch.Tensor] = None,
    seqused_cmp_kv: Optional[torch.Tensor] = None,
    cmp_residual_kv: Optional[torch.Tensor] = None,
    ori_topk_length: Optional[torch.Tensor] = None,
    cmp_topk_length: Optional[torch.Tensor] = None,
    batch_size: Optional[int] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_ori_kv: Optional[int] = None,
    max_seqlen_cmp_kv: Optional[int] = None,
    ori_topk: Optional[int] = None,
    cmp_topk: Optional[int] = None,
    rope_head_dim: Optional[int] = 64,
    cmp_ratio: Optional[int] = 1,
    ori_mask_mode: Optional[int] = 0,
    cmp_mask_mode: Optional[int] = 0,
    ori_win_left: Optional[int] = -1,
    ori_win_right: Optional[int] = -1,
    layout_q: Optional[str] = "TND",
    layout_kv: Optional[str] = "PA_BBND",
    has_ori_kv: Optional[bool] = True,
    has_cmp_kv: Optional[bool] = False,
    device=None,
) -> torch.Tensor:
    """Build AscendC-compatible int32[1024] tile-weight-balanced FA block metadata."""
    _check_metadata_args(num_heads_q, num_heads_kv, head_dim, quant_mode)
    tensor_args = {
        "cu_seqlens_q": cu_seqlens_q,
        "seqused_q": seqused_q,
        "seqused_ori_kv": seqused_ori_kv,
        "cu_seqlens_ori_kv": cu_seqlens_ori_kv,
    }
    device, batch_size = _resolve_device_and_batch(device, batch_size, tensor_args)
    cu_list, _ = _resolve_cu_seqlens_q(cu_seqlens_q, seqused_q, batch_size, max_seqlen_q, layout_q or "TND", device)
    total_rows = cu_list[-1]
    used_blocks = min(_get_cube_core_num(device), total_rows) if total_rows > 0 else 0

    md = torch.zeros(METADATA_LEN, dtype=torch.int32)
    if used_blocks == 0:
        return md.to(device=device)
    weights = _estimate_row_weights(
        cu_list,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        _MaskParams(
            cmp_ratio=int(cmp_ratio or 1),
            ori_mask_mode=int(ori_mask_mode or 0),
            cmp_mask_mode=int(cmp_mask_mode or 0),
            ori_win_left=int(ori_win_left if ori_win_left is not None else -1),
            ori_win_right=int(ori_win_right if ori_win_right is not None else -1),
            has_cmp_kv=bool(has_cmp_kv),
            ori_topk=ori_topk,
            cmp_topk=cmp_topk,
        ),
    )
    starts = _partition_rows(weights, total_rows, used_blocks)
    for blk in range(used_blocks):
        end = starts[blk + 1] if blk + 1 < used_blocks else total_rows
        _write_block_descriptor(md, blk, cu_list, starts[blk], end)
    return md.to(device=device)


def _restore_cmp_kv_lengths(
    seqused_cmp_kv: list[int],
    cmp_ratio: int,
    cmp_residual_kv: Optional[list[int]],
    cmp_mask_mode: int,
) -> list[int]:
    if cmp_mask_mode == 0 or cmp_ratio == 1 or cmp_residual_kv is None:
        return [int(v) * cmp_ratio for v in seqused_cmp_kv]
    return [int(v) * cmp_ratio + int(r) for v, r in zip(seqused_cmp_kv, cmp_residual_kv)]


def _compute_kv_byte_offset(
    logical_idx: int,
    b: int,
    layout_kv: str,
    cu_kv: Optional[list[int]],
    block_table: Optional[list[list[int]]],
    layout: "_KvLayout",
) -> int:
    if layout_kv == "PA_BBND":
        page = logical_idx // layout.block_size
        return block_table[b][page] * layout.stride0 + (logical_idx % layout.block_size) * layout.stride1
    if layout_kv == "BSND":
        return b * layout.stride0 + logical_idx * layout.stride1
    return (cu_kv[b] + logical_idx) * layout.stride0


def _sparse_valid_ids(row_idx: list[int], topk: Optional[int], index_lo: int, index_hi: int) -> list[int]:
    """Sparse indices of one row that fall into [lo, hi), stopping at the first -1."""
    valid = min(len(row_idx), index_hi)
    if topk is not None:
        valid = min(topk, valid)
    ids = []
    for j in range(max(0, valid)):
        cid = int(row_idx[j])
        if cid == -1:
            break
        if index_lo <= cid < index_hi:
            ids.append(cid)
    return ids


def _side_valid_ids(side: "_SideInputs", act_q: int, i_s1: int, kv_len: int, restored: int, row: int) -> list[int]:
    """Valid logical KV indices of one query row on one side."""
    if not side.is_cmp:
        kv_len, threshold = kv_len, kv_len - act_q + i_s1 + 1
        if side.mask_mode == 3:
            left, right = 0, min(max(threshold, 0), kv_len)
        elif side.mask_mode == 4:
            left = 0 if side.win_left == -1 else max(threshold - side.win_left - 1, 0)
            right = kv_len if side.win_right == -1 else min(max(threshold + side.win_right, 0), kv_len)
        else:
            left, right = 0, kv_len
        left = min(left, kv_len)
    else:
        cmp_act = restored // side.cmp_ratio
        if side.mask_mode == 3:
            thr = (restored - act_q + i_s1 + 1) // side.cmp_ratio
        else:
            thr = cmp_act
        left, right = 0, max(0, min(thr, cmp_act))
    if side.row_indices is None:
        return list(range(left, right)) if left < right else []
    topk = side.row_topk_lengths[row] if side.row_topk_lengths is not None else None
    return _sparse_valid_ids(side.row_indices[row], topk, left, right)


def _tag_contiguous_groups(offs: list[int]) -> None:
    """Tag every full 16-row contiguous group with LSB=1 for single-DMA [16, 608] burst load."""
    for j in range(0, len(offs) - 15, 16):
        base = offs[j]
        if all(offs[j + k] == base + k * KV_RECORD_BYTES_QM1 for k in range(1, 16)):
            offs[j] = base | 1


def _pack_offset_table(per_row_offs: list[list[int]], total_rows: int) -> tuple[torch.Tensor, int]:
    max_len = max(len(offs) for offs in per_row_offs) if per_row_offs else 0
    padded_k = max(TILE_K, _ceil_tiles(max_len) * TILE_K)
    offs_cpu = torch.zeros((max(1, total_rows), padded_k), dtype=torch.int64)
    for r, offs in enumerate(per_row_offs):
        if offs:
            offs_cpu[r,: len(offs)] = torch.tensor(offs, dtype=torch.int64)
    return offs_cpu, padded_k


@dataclass(frozen=True)
class _KvLayout:
    block_size: int
    stride0: int
    stride1: int


@dataclass(frozen=True)
class _SideInputs:
    """One KV side of a call: the pool, how to reach its rows, and which rows each query uses."""

    kv: torch.Tensor
    layout_kv: str
    layout_q: str
    cu_q: list[int]
    seqused_q: list[int]
    seqused_kv: list[int]
    cu_kv: Optional[list[int]]
    block_table: Optional[torch.Tensor]
    sparse_indices: Optional[torch.Tensor]
    topk_length: Optional[torch.Tensor]
    mask_mode: int
    win_left: int
    win_right: int
    is_cmp: bool
    cmp_ratio: int
    cmp_residual_kv: Optional[list[int]]
    # Derived host-side rows, filled by _prepare_side_inputs().
    layout: _KvLayout = None
    bt_list: Optional[list[list[int]]] = None
    row_indices: Optional[list[list[int]]] = None
    row_topk_lengths: Optional[list[int]] = None


def _kv_layout(kv: torch.Tensor, layout_kv: str) -> _KvLayout:
    if layout_kv == "PA_BBND":
        return _KvLayout(int(kv.shape[1]), int(kv.stride(0)), int(kv.stride(1)))
    if layout_kv == "BSND":
        return _KvLayout(1, int(kv.stride(0)), int(kv.stride(1)))
    return _KvLayout(1, int(kv.stride(0)), int(kv.stride(0)))


def _rows_per_query(tensor: torch.Tensor, layout_q: str, seqused_q: list[int]) -> list:
    """Row values of a [T, 1, ...] (TND) or [B, S, 1, ...] (BSND) tensor, one entry per query row."""
    if layout_q == "BSND":
        return [tensor[b, s, 0] for b, length in enumerate(seqused_q) for s in range(length)]
    return [tensor[t, 0] for t in range(sum(seqused_q))]


def _prepare_side_inputs(side: _SideInputs) -> _SideInputs:
    layout = _kv_layout(side.kv, side.layout_kv)
    bt_list = side.block_table.detach().cpu().tolist() if side.block_table is not None else None
    row_indices = row_topk = None
    if side.sparse_indices is not None:
        sparse_rows = _rows_per_query(side.sparse_indices.detach().cpu(), side.layout_q, side.seqused_q)
        row_indices = [row.tolist() for row in sparse_rows]
    if side.topk_length is not None:
        row_topk = [int(row) for row in _rows_per_query(side.topk_length.detach().cpu(), side.layout_q, side.seqused_q)]
    return replace(side, layout=layout, bt_list=bt_list, row_indices=row_indices, row_topk_lengths=row_topk)


def _build_side_offset_table(side: _SideInputs, device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Resolve per-query valid KV byte offsets, tagging contiguous 16-row groups with LSB=1."""
    side = _prepare_side_inputs(side)
    total_rows = side.cu_q[-1]
    restored_cmp = (
        _restore_cmp_kv_lengths(side.seqused_kv, side.cmp_ratio, side.cmp_residual_kv, side.mask_mode)
        if side.is_cmp
        else None
    )
    per_row_offs = []
    per_row_lens = []
    row_cursor = 0
    for b, act_q in enumerate(side.seqused_q):
        kv_len = side.seqused_kv[b]
        restored = restored_cmp[b] if side.is_cmp else kv_len
        for i_s1 in range(act_q):
            valid = _side_valid_ids(side, act_q, i_s1, kv_len, restored, row_cursor)
            offs = [
                _compute_kv_byte_offset(idx, b, side.layout_kv, side.cu_kv, side.bt_list, side.layout)
                for idx in valid
            ]
            _tag_contiguous_groups(offs)
            per_row_offs.append(offs)
            per_row_lens.append(len(offs))
            row_cursor += 1
    offs_cpu, padded_k = _pack_offset_table(per_row_offs, total_rows)
    lens_dev = torch.tensor(per_row_lens, dtype=torch.int32, device=device)
    return offs_cpu.to(device=device), lens_dev, padded_k


def _extract_kv_lengths(
    kv: torch.Tensor,
    layout_kv: str,
    seqused_kv: Optional[torch.Tensor],
    cu_seqlens_kv: Optional[torch.Tensor],
    batch_size: int,
) -> tuple[list[int], Optional[list[int]]]:
    if seqused_kv is not None:
        lens = [int(x) for x in seqused_kv.detach().cpu().tolist()]
        cu_list = _cpu_int_list(cu_seqlens_kv)
        return lens, cu_list
    if cu_seqlens_kv is not None:
        cu_list = [int(x) for x in cu_seqlens_kv.detach().cpu().tolist()]
        return [cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1)], cu_list
    if layout_kv == "BSND":
        return [int(kv.shape[1])] * batch_size, None
    raise ValueError("seqused_*_kv or cu_seqlens_*_kv must be provided for TND/PA_BBND KV")


def _flatten_kv_uint8(kv: torch.Tensor) -> torch.Tensor:
    kv_u8 = kv.view(torch.uint8)
    max_off = 1
    for sz, st in zip(kv_u8.shape, kv_u8.stride()):
        if sz > 0:
            max_off += (sz - 1) * st
    if kv_u8.is_contiguous():
        return kv_u8.reshape(-1)
    base_off = kv_u8.storage_offset()
    flat = torch.empty(0, dtype=torch.uint8, device=kv.device)
    flat.set_(kv_u8.untyped_storage(), base_off, (max_off,), (1,))
    return flat


def _planned_blocks(metadata: torch.Tensor) -> int:
    md_cpu = metadata.detach().cpu()
    used = 0
    for blk in range(AIC_CORE_MAX_NUM):
        if int(md_cpu[blk * FA_METADATA_SIZE]) != 0:
            used = blk + 1
    return used


def _check_op_args(q: torch.Tensor, quant_mode: int, ori_kv: Optional[torch.Tensor], cmp_kv: Optional[torch.Tensor],
                   rope_head_dim: Optional[int]) -> None:
    trailing = (1, KV_RECORD_BYTES_QM1)
    checks = (
        (quant_mode == 1, f"Only quant_mode=1 is supported, got {quant_mode}"),
        (ori_kv is not None, "ori_kv is required"),
        (q.dtype == torch.bfloat16, f"quant_mode=1 requires BF16 q, got {q.dtype}"),
        (q.shape[-1] == HEAD_DIM, f"q head_dim must be {HEAD_DIM}, got {q.shape[-1]}"),
        (
            ori_kv is not None and tuple(ori_kv.shape[-2:]) == trailing,
            f"quant_mode=1 requires ori_kv trailing dims (1, {KV_RECORD_BYTES_QM1}), got "
            f"{tuple(ori_kv.shape) if ori_kv is not None else None}",
        ),
        (
            cmp_kv is None or tuple(cmp_kv.shape[-2:]) == trailing,
            f"quant_mode=1 requires cmp_kv trailing dims (1, {KV_RECORD_BYTES_QM1}), got "
            f"{tuple(cmp_kv.shape) if cmp_kv is not None else None}",
        ),
        (
            rope_head_dim is None or int(rope_head_dim) == ROPE_HEAD_DIM,
            f"rope_head_dim must be {ROPE_HEAD_DIM}, got {rope_head_dim}",
        ),
    )
    for ok, message in checks:
        if not ok:
            raise ValueError(message)


@dataclass
class _QueryLayout:
    """Query tensors flattened to TND plus their batch bookkeeping."""

    q_tnd: torch.Tensor
    num_heads: int
    num_tokens: int
    num_batch: int
    seq_q: list
    cu_q: list
    cu_q_dev: torch.Tensor


def _prefix_sums(lengths: list[int]) -> list[int]:
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return cu


def _flatten_q(q: torch.Tensor, layout_q: str, cu_seqlens_q: Optional[torch.Tensor], seqused_q: Optional[torch.Tensor],
               device) -> _QueryLayout:
    """View Q as [T, H, 512]; BSND rows past the per-batch length are dropped."""
    num_heads = q.shape[-2]
    if layout_q == "BSND":
        num_batch, seq_len = q.shape[0], q.shape[1]
        seq_q = _cpu_int_list(seqused_q) or [seq_len] * num_batch
        cu_q = _prefix_sums(seq_q)
        if all(length == seq_len for length in seq_q):
            q_tnd = q.contiguous().view(num_batch * seq_len, num_heads, HEAD_DIM)
        else:
            parts = [q[b,: seq_q[b]] for b in range(num_batch) if seq_q[b] > 0]
            q_tnd = (
                torch.cat(parts, dim=0).contiguous()
                if parts
                else torch.empty((0, num_heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
            )
        return _QueryLayout(q_tnd, num_heads, cu_q[-1], num_batch, seq_q, cu_q,
                            torch.tensor(cu_q, dtype=torch.int32, device=device))
    if layout_q != "TND":
        raise ValueError(f"Unsupported layout_q={layout_q}")
    if cu_seqlens_q is not None:
        cu_q = [int(x) for x in cu_seqlens_q.detach().cpu().tolist()]
        seq_q = [cu_q[i + 1] - cu_q[i] for i in range(len(cu_q) - 1)]
    else:
        seq_q = _cpu_int_list(seqused_q) or [q.shape[0]]
        cu_q = _prefix_sums(seq_q)
    cu_q_dev = torch.tensor(cu_q, dtype=torch.int32, device=device)
    if cu_seqlens_q is not None:
        cu_q_dev = cu_seqlens_q.to(device=device, dtype=torch.int32).contiguous()
    return _QueryLayout(q.contiguous(), num_heads, cu_q[-1], len(seq_q), seq_q, cu_q, cu_q_dev)


def _resolve_sinks(sinks: Optional[torch.Tensor], num_heads: int, device) -> torch.Tensor:
    if sinks is None:
        return torch.full((num_heads,), -1e38, dtype=torch.float32, device=device)
    sinks_f32 = sinks.reshape(-1).to(device=device, dtype=torch.float32).contiguous()
    if sinks_f32.numel() != num_heads:
        raise ValueError(f"sinks length {sinks_f32.numel()} != num_heads {num_heads}")
    return sinks_f32


@dataclass(frozen=True)
class _SideLaunch:
    """Kernel arguments of one KV side: flattened pool, row offsets or lengths, and page-table access."""

    kv_flat: Optional[torch.Tensor]
    offs: Optional[torch.Tensor]
    lens: Optional[torch.Tensor]
    stride: int
    bt_dev: Optional[torch.Tensor]
    seq_dev: Optional[torch.Tensor]
    bt_stride: int
    block_size: int
    kv_stride0: int
    win_left_eff: int

    def data_args(self) -> tuple:
        """Flattened pool, row offsets and row lengths (kernel arguments 2-4 of the side)."""
        return self.kv_flat, self.offs, self.lens

    def ori_table_args(self) -> tuple:
        """Block table, per-batch lengths and the page geometry (the ori side's trailing kernel arguments)."""
        return self.bt_dev, self.seq_dev, self.bt_stride, self.block_size, self.kv_stride0

    def cmp_table_args(self) -> tuple:
        """Block table and the page geometry (the cmp side's trailing kernel arguments)."""
        return self.bt_dev, self.bt_stride, self.block_size, self.kv_stride0


def _side_inputs(side_kwargs: dict, layout_kv: str, layout_q: str, query: _QueryLayout, is_cmp: bool) -> _SideInputs:
    lengths = _extract_kv_lengths(
        side_kwargs["kv"], layout_kv, side_kwargs["seqused_kv"], side_kwargs["cu_seqlens_kv"], query.num_batch
    )
    return _SideInputs(
        kv=side_kwargs["kv"],
        layout_kv=layout_kv,
        layout_q=layout_q,
        cu_q=query.cu_q,
        seqused_q=query.seq_q,
        seqused_kv=lengths[0],
        cu_kv=lengths[1],
        block_table=side_kwargs["block_table"],
        sparse_indices=side_kwargs["sparse_indices"],
        topk_length=side_kwargs["topk_length"],
        mask_mode=side_kwargs["mask_mode"],
        win_left=side_kwargs["win_left"],
        win_right=side_kwargs["win_right"],
        is_cmp=is_cmp,
        cmp_ratio=side_kwargs["cmp_ratio"],
        cmp_residual_kv=_cpu_int_list(side_kwargs["cmp_residual_kv"]),
    )


def _in_kernel_pa_rows(side: _SideInputs) -> list[int]:
    """Per-query row counts handed to the kernel when it resolves the page table itself."""
    restored_cmp = (
        _restore_cmp_kv_lengths(side.seqused_kv, side.cmp_ratio, side.cmp_residual_kv, side.mask_mode)
        if side.is_cmp
        else None
    )
    lens = []
    for b, act_q in enumerate(side.seqused_q):
        kv_len = side.seqused_kv[b]
        for i_s1 in range(act_q):
            if side.is_cmp:
                cmp_act = restored_cmp[b] // side.cmp_ratio
                if side.mask_mode == 3:
                    thr = (restored_cmp[b] - act_q + i_s1 + 1) // side.cmp_ratio
                else:
                    thr = cmp_act
                lens.append(max(0, min(thr, cmp_act)))
            else:
                threshold = kv_len - act_q + i_s1 + 1
                if side.mask_mode == 3:
                    left, right = 0, min(max(threshold, 0), kv_len)
                elif side.mask_mode == 4:
                    left = 0 if side.win_left == -1 else max(threshold - side.win_left - 1, 0)
                    right = min(max(threshold, 0), kv_len)
                else:
                    left, right = 0, kv_len
                lens.append(max(0, right - min(left, kv_len)))
    return lens


def _use_in_kernel_pa(side: Optional[_SideInputs]) -> bool:
    if side is None or side.layout_kv != "PA_BBND":
        return False
    allowed_modes = (0, 3) if side.is_cmp else (0, 3, 4)
    if side.sparse_indices is not None or side.topk_length is not None or side.block_table is None:
        return False
    if side.mask_mode not in allowed_modes:
        return False
    return side.is_cmp or side.mask_mode != 4 or side.win_right == 0


def _build_side(side: Optional[_SideInputs], device) -> _SideLaunch:
    """Kernel arguments of one KV side, or the neutral arguments when the side is absent."""
    if side is None:
        return _SideLaunch(None, None, None, 0, None, None, 0, 1, 0, -1)
    kv_flat = _flatten_kv_uint8(side.kv)
    if _use_in_kernel_pa(side):
        bt_dev = side.block_table.to(device=device, dtype=torch.int32).contiguous()
        win_left_eff = int(side.win_left) if (not side.is_cmp and side.mask_mode == 4 and side.win_left >= 0) else -1
        return _SideLaunch(
            kv_flat=kv_flat,
            offs=torch.empty((1, 1), dtype=torch.int64, device=device),
            lens=torch.tensor(_in_kernel_pa_rows(side), dtype=torch.int32, device=device),
            stride=1,
            bt_dev=bt_dev,
            seq_dev=torch.tensor(side.seqused_kv, dtype=torch.int32, device=device),
            bt_stride=int(bt_dev.shape[1]),
            block_size=int(side.kv.shape[1]),
            kv_stride0=int(side.kv.stride(0)),
            win_left_eff=win_left_eff,
        )
    offs, lens, stride = _build_side_offset_table(side, device)
    return _SideLaunch(kv_flat, offs, lens, stride, None, None, 0, 1, 0, -1)


def _head_group_inputs(query: _QueryLayout, sinks: torch.Tensor, h_start: int, device) -> tuple:
    """Q and sinks of one 64-head group, zero-padded to 64 heads, plus the group's output buffers."""
    h_cnt = min(h_start + HEAD_GROUP, query.num_heads) - h_start
    if h_cnt == HEAD_GROUP:
        q_chunk = query.q_tnd[:, h_start: h_start + h_cnt, :].contiguous()
        sk_chunk = sinks[h_start: h_start + h_cnt].contiguous()
    else:
        q_chunk = torch.zeros((query.num_tokens, HEAD_GROUP, HEAD_DIM), dtype=torch.bfloat16, device=device)
        q_chunk[:, :h_cnt, :] = query.q_tnd[:, h_start: h_start + h_cnt, :]
        sk_chunk = torch.zeros((HEAD_GROUP,), dtype=torch.float32, device=device)
        sk_chunk[:h_cnt] = sinks[h_start: h_start + h_cnt]
    out_chunk = torch.empty((query.num_tokens, HEAD_GROUP, HEAD_DIM), dtype=torch.bfloat16, device=device)
    lse_chunk = torch.empty((1, query.num_tokens, HEAD_GROUP), dtype=torch.float32, device=device)
    return h_cnt, q_chunk, sk_chunk, out_chunk, lse_chunk


def _launch_head_groups(query: _QueryLayout, sinks: torch.Tensor, block_dim: int, key: dict, sides: "_KernelSides",
                        metadata: torch.Tensor, scale: float, device) -> tuple:
    """Run the kernel once per 64-head group and gather the outputs."""
    out_tnd = torch.empty((query.num_tokens, query.num_heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
    lse_tnd = torch.empty((1, query.num_tokens, query.num_heads), dtype=torch.float32, device=device)
    for h_start in range(0, query.num_heads, HEAD_GROUP):
        h_cnt, q_chunk, sk_chunk, out_chunk, lse_chunk = _head_group_inputs(query, sinks, h_start, device)
        dsv4_mixed_quant_sparse_flash_mla_kernel[None, block_dim, key](
            q_chunk,
            *sides.ori.data_args(),
            *sides.cmp.data_args(),
            sk_chunk,
            metadata,
            query.cu_q_dev,
            out_chunk,
            lse_chunk,
            scale,
            sides.ori.stride,
            sides.cmp.stride,
            *sides.ori.ori_table_args(),
            sides.ori.win_left_eff,
            *sides.cmp.cmp_table_args(),
        )
        out_tnd[:, h_start: h_start + h_cnt, :] = out_chunk[:, :h_cnt, :]
        lse_tnd[:, :, h_start: h_start + h_cnt] = lse_chunk[:, :, :h_cnt]
    return out_tnd, lse_tnd


@dataclass(frozen=True)
class _KernelSides:
    ori: _SideLaunch
    cmp: _SideLaunch


def _bsnd_outputs(q: torch.Tensor, query: _QueryLayout, out_tnd: torch.Tensor, lse_tnd: torch.Tensor, device) -> tuple:
    num_batch, seq_len = q.shape[0], q.shape[1]
    out_final = torch.zeros((num_batch, seq_len, query.num_heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
    lse_final = torch.zeros((num_batch, 1, seq_len, query.num_heads), dtype=torch.float32, device=device)
    for b, length in enumerate(query.seq_q):
        if length > 0:
            s0 = query.cu_q[b]
            out_final[b, :length] = out_tnd[s0: s0 + length]
            lse_final[b, 0, :length] = lse_tnd[0, s0: s0 + length]
    return out_final, lse_final


def mixed_quant_sparse_flash_mla(
    q: torch.Tensor,
    quant_mode: int = 1,
    *,
    ori_kv: Optional[torch.Tensor] = None,
    cmp_kv: Optional[torch.Tensor] = None,
    ori_sparse_indices: Optional[torch.Tensor] = None,
    cmp_sparse_indices: Optional[torch.Tensor] = None,
    ori_block_table: Optional[torch.Tensor] = None,
    cmp_block_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_ori_kv: Optional[torch.Tensor] = None,
    cu_seqlens_cmp_kv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_ori_kv: Optional[torch.Tensor] = None,
    seqused_cmp_kv: Optional[torch.Tensor] = None,
    cmp_residual_kv: Optional[torch.Tensor] = None,
    ori_topk_length: Optional[torch.Tensor] = None,
    cmp_topk_length: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    metadata: Optional[torch.Tensor] = None,
    rope_head_dim: Optional[int] = 64,
    softmax_scale: Optional[float] = None,
    cmp_ratio: int = 1,
    ori_mask_mode: int = 0,
    cmp_mask_mode: int = 0,
    ori_win_left: int = -1,
    ori_win_right: int = -1,
    layout_q: str = "TND",
    layout_kv: str = "PA_BBND",
    topk_value_mode: int = 1,
    return_softmax_lse: bool = False,
    key_dtype=None,
    value_dtype=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AscendC-compatible PyPTO-Pro DeepSeek-V4 MixedQuantSparseFlashMla (quant_mode=1)."""
    _check_op_args(q, quant_mode, ori_kv, cmp_kv, rope_head_dim)
    device = q.device
    scale = float(1.0 / math.sqrt(HEAD_DIM) if softmax_scale is None else softmax_scale)
    query = _flatten_q(q, layout_q, cu_seqlens_q, seqused_q, device)
    if not (0 < query.num_heads <= 128):
        raise ValueError(f"q_n must be in (0, 128], got {query.num_heads}")
    sinks_f32 = _resolve_sinks(sinks, query.num_heads, device)
    if metadata is None:
        metadata = mixed_quant_sparse_flash_mla_metadata(
            query.num_heads,
            1,
            HEAD_DIM,
            quant_mode=quant_mode,
            cu_seqlens_q=query.cu_q_dev,
            seqused_ori_kv=seqused_ori_kv,
            seqused_cmp_kv=seqused_cmp_kv,
            cmp_residual_kv=cmp_residual_kv,
            ori_topk=ori_sparse_indices.shape[-1] if ori_sparse_indices is not None else None,
            cmp_topk=cmp_sparse_indices.shape[-1] if cmp_sparse_indices is not None else None,
            batch_size=query.num_batch,
            cmp_ratio=cmp_ratio,
            ori_mask_mode=ori_mask_mode,
            cmp_mask_mode=cmp_mask_mode,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            layout_q="TND",
            layout_kv=layout_kv,
            has_ori_kv=True,
            has_cmp_kv=cmp_kv is not None,
            device=device,
        )
    ori_side = _side_inputs(
        dict(kv=ori_kv, seqused_kv=seqused_ori_kv, cu_seqlens_kv=cu_seqlens_ori_kv, block_table=ori_block_table,
             sparse_indices=ori_sparse_indices, topk_length=ori_topk_length, mask_mode=ori_mask_mode,
             win_left=ori_win_left, win_right=ori_win_right, cmp_ratio=1, cmp_residual_kv=None),
        layout_kv, layout_q, query, False,
    )
    cmp_side = None
    if cmp_kv is not None:
        cmp_side = _side_inputs(
            dict(kv=cmp_kv, seqused_kv=seqused_cmp_kv, cu_seqlens_kv=cu_seqlens_cmp_kv, block_table=cmp_block_table,
                 sparse_indices=cmp_sparse_indices, topk_length=cmp_topk_length, mask_mode=cmp_mask_mode,
                 win_left=-1, win_right=-1, cmp_ratio=int(cmp_ratio), cmp_residual_kv=cmp_residual_kv),
            layout_kv, layout_q, query, True,
        )
    sides = _KernelSides(_build_side(ori_side, device), _build_side(cmp_side, device))
    block_dim = _planned_blocks(metadata)
    out_tnd = torch.empty((query.num_tokens, query.num_heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
    lse_tnd = torch.empty((1, query.num_tokens, query.num_heads), dtype=torch.float32, device=device)
    if query.num_tokens > 0 and block_dim > 0:
        key = {
            "HAS_CMP": int(cmp_side is not None),
            "IN_KERNEL_PA": int(_use_in_kernel_pa(ori_side)),
            "IN_KERNEL_CMP_PA": int(_use_in_kernel_pa(cmp_side)),
        }
        out_tnd, lse_tnd = _launch_head_groups(query, sinks_f32, block_dim, key, sides, metadata, scale, device)
    if layout_q == "BSND":
        out_final, lse_final = _bsnd_outputs(q, query, out_tnd, lse_tnd, device)
    else:
        out_final, lse_final = out_tnd, lse_tnd
    if not return_softmax_lse:
        lse_final = torch.empty((0,), dtype=torch.float32, device=device)
    return out_final, lse_final
