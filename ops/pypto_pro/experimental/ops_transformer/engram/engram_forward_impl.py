#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PyPTO-Pro engram_forward kernel implementation.

Forward of the Engram Gated Memory operator.

Single-kernel CV design: the cube section computes the shared value projection
and per-head key projections and stores them straight into the BF16 key/value
caches; the vector section consumes those BF16 tiles and computes RMS-normalized
scores, signed-sqrt gates, and the gated value output. Per-head cross-core events
pipeline the cube and vector sections while ACK events provide backpressure when
event IDs are reused.

7-step forward (per head mh):
  Step1  value = embeddings @ W_v
  Step2  key   = embeddings @ W_k[mh]
  Step3  compute RMS(key) and RMS(hidden_states[:, mh, :])
  Step4  nKey = key * rsqrt(mean(key²) + eps) * key_gamma[mh]
         nQuery = hidden_states[:, mh, :] * rsqrt(mean(hidden_states²) + eps)
                  * query_gamma[mh]
  Step5  score = (nKey · nQuery) * (1 / √H)
  Step6  gate = sigmoid(sign(score) * √max(abs(score), clamp))
  Step7  value_out = cast_bf16(gate * value)

Numerics (aligned with the pypto tensor version and the golden reference):
the matmul accumulates in FP32 on L0C and the terminal fixpipe store converts
FP32→BF16 in-line (fixpipe F322BF16, round-to-nearest-even on A5, matching
torch's bf16 conversion). This is the "matmul output stays BF16" contract: the
vector section loads the BF16 cache and widens it to FP32 once (CAST_NONE)
before any vector math, so the vector side no longer narrows anything.
key/value caches are stored as BF16; score/gate caches stay FP32.

Inference shortcut (TilingKey CacheMode=0, wrapper return_cache=False): the
score/gate cache stores are compiled out, and the gated value output is fused
into the per-head vector loop (gate stays on-core instead of round-tripping
through GM). The BF16 key/value caches are still written: they are the mandatory
cube→vec relay, allocated at full length by the wrapper but not returned.

BF16 inputs are cast to FP32 at the vector computation boundary. The host
wrapper flattens [B, S] to [B*S], launches the kernel, and reshapes outputs
back to the model layout.
"""

import math
import os

import torch

import pypto_pro.language as pl
from pypto_pro.runtime.platform import get_platform_info
from pypto_pro.runtime.tilingkey import TilingKeyField

# ── H ∈ [H_MIN, H_MAX] 且需 64 对齐 ──
H_MIN = 256
H_MAX = 16384
H_FULL_MAX = 6144
H_CHUNK = 1024


class EngramTilingKey:
    CMode = TilingKeyField(bits=1, values=[0, 1])  # 0 -> 128, 1 -> 64
    # CacheMode: 1 -> 训练, 写出 4 个 cache (score/gate FP32 + key/value BF16),
    CacheMode = TilingKeyField(bits=1, values=[0, 1])
    # DeMode: 0 -> De <= DE_MAX(1280), emb 宽 tile 整块常驻 L1;
    #         1 -> De > DE_MAX: emb 按 emb_seg 分段, N-tile 内按段重载.
    DeMode = TilingKeyField(bits=1, values=[0, 1])
    # NMode: 0 -> 只沿 M-tile 分核; 1 -> 512<bs<=2048 把 (输出, N 组, M-tile)
    #        展开后按核轮转, cube 末尾用 NBS_READY + AIV_ONLY 屏障与 vec 对齐.
    NMode = TilingKeyField(bits=1, values=[0, 1])
    # HMode: 0 -> 整 H 单 tile (H<=H_FULL_MAX); 1 -> 按 H_CHUNK(1024) 分块.
    HMode = TilingKeyField(bits=1, values=[0, 1])


# ════════════════════════════════════════════════
# Layer B: Compile-time constants
# ════════════════════════════════════════════════
TILE_K = 128
TILE_N = 128
# cube M-tile 由 CMode 在 kernel 内选档: 0 -> 128, 1 -> 64.
TILE_M_BY_CMODE = (128, 64)
# N 维(H 输出列)分组系数: 一次 A(emb) 数据驻留服务 N_GROUP 个 N tile
# (L0C 四槽 acc, 尾组按 n_h_tiles 掩码). NMode=1 的 DeMode 0/1 两臂共用, 与 De 无关.
N_GROUP = 4

LANES_FP32 = 64
SCORE_COLS = 64
K_READY_IDS = (0, 1)
ACK_IDS = (2, 3)
NBS_READY_ID = 0

# ════════════════════════════════════════════════
# UB 静态编址
# ════════════════════════════════════════════════
_FWD_ROW_SLOT = 48 * 1024                # fixed FP32 row-tile slot
_FWD_ROW_ELEMS = _FWD_ROW_SLOT // 4      # 12288 elements
_FWD_ROW_CAP = 8

VA_FWD_PROJ_F32 = 0x00000
VA_FWD_VALUE_F32 = 0x00000     # alias -> proj_f32 (F1)
VA_FWD_QUERY_F32 = 0x0C000
VA_FWD_VOUT_F32 = 0x18000
VA_FWD_PROJ_F16 = 0x18000      # alias -> vout_f32
VA_FWD_QUERY_F16 = 0x24000
VA_FWD_VALUE_F16 = 0x24000     # alias -> query_f16
VA_FWD_VOUT_F16 = 0x24000      # alias -> query_f16
VA_FWD_KGAMMA_F32 = 0x2A000
VA_FWD_QGAMMA_F32 = 0x30000
VA_FWD_GAMMA_F16 = 0x36000
VA_FWD_SCOUT_F32 = 0x39000
VA_FWD_GAOUT_F32 = 0x39800
VA_FWD_KEY_SQ_ACC = 0x3A000
VA_FWD_QUERY_SQ_ACC = 0x3A800
VA_FWD_SCORE_ACC = 0x3B000
VA_FWD_KEY_RMS = 0x3B800
VA_FWD_QUERY_RMS = 0x3C000
LA_EMB = 0x00000     # DeMode=0: emb [tile_m,DE_MAX]; DeMode=1: emb 双 buffer slot 0
# DeMode=1 emb 双 buffer 槽 1: CMode=0 落第二 L1 bank, CMode=1 与槽 0 连续.
LA_EMB_SLOT2_CM0 = 0x40000
LA_EMB_SLOT2_CM1 = 0x28000
LA_W_MULTI = (0x50000, 0x60000, 0x70000)     # DeMode=0 或 CMode=1 (emb 之后)
LA_W_DE1 = (0x20000, 0x60000, 0x30000)       # DeMode=1 且 CMode=0: bank0/bank1/bank0 轮转
DE_MAX = 1280        # supports De up to 1280 (covers 512/640/1024/1280)
EMB_SEG_CM0 = 512    # DeMode=1 且 CMode=0 的 emb 分段列宽
NUM_SUBCORES = 2     # AIV block 子核数 (sub_idx 0/1)
# wrapper 侧 CMode/NMode 选档阈值 (bs = B*S)
CMODE_LARGE_BS = 2048   # bs > 该值 -> CMode=0 (TILE_M=128), M 分核
NMODE_MIN_BS = 512      # bs > 该值 -> CMode=0 + NMode=1 (TILE_M=128, N 分核)
KW = 256             # 右矩阵一次 load 的 K 行数 (2 个子块); [256,128] BF16 = 64KB/buffer

# L0A/L0B/L0C
L0A_BASE = 0x0000
L0B_BASE = 0x0000
L0C_BASE = 0x0000


# ════════════════════════════════════════════════
# Layer C2: VF — reduce key_sq / query_sq over the full-H tile
# ════════════════════════════════════════════════

@pl.vector_function
def vf_accum_sq(
    proj_f32,              # [TILE_M_VEC, H_TILE] FP32 (BF16 key cache CAST_NONE widen)
    query_f32,             # [TILE_M_VEC, H_TILE] FP32 (query)
    key_sq_acc,            # [TILE_M_VEC, SCORE_COLS] FP32 out: Σ key²
    query_sq_acc,          # [TILE_M_VEC, SCORE_COLS] FP32 out: Σ query²
    n_rows,
    n_cols,                # 有效列宽 (= H; 整 H 单 tile, 行 stride 即 n_cols)
    n_stride,
):
    """整 H 单 tile: 逐行归约出 Σkey² / Σquery², 无跨 tile 累加."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32

    for m in pl.range(0, n_rows):
        base = m * n_stride
        key_sq_sum = vf.full(0.0, preg, dtype=pl.DT_FP32)
        query_sq_sum = vf.full(0.0, preg, dtype=pl.DT_FP32)

        for r in pl.range(0, n_regs):
            off = base + r * LANES_FP32
            kreg = vf.load_align(proj_f32, off)
            sq = vf.mul(kreg, kreg, preg)
            part = vf.reduce_sum(sq, preg, merge_mode=pl.MergeMode.ZEROING)
            key_sq_sum = vf.add(key_sq_sum, part, preg)
            qreg = vf.load_align(query_f32, off)
            sq = vf.mul(qreg, qreg, preg)
            part = vf.reduce_sum(sq, preg, merge_mode=pl.MergeMode.ZEROING)
            query_sq_sum = vf.add(query_sq_sum, part, preg)

        vf.store_align(key_sq_acc + m * SCORE_COLS, key_sq_sum, preg)
        vf.store_align(query_sq_acc + m * SCORE_COLS, query_sq_sum, preg)


# ════════════════════════════════════════════════
# Layer C3: VF — compute RMS from accumulated square sums
# ════════════════════════════════════════════════

@pl.vector_function
def vf_accum_sq_acc(
    proj_f32, query_f32, key_sq_acc, query_sq_acc, n_rows, n_cols,
    n_stride,
):
    """逐行把本块 Σkey² / Σquery² 累加进累加器 (用于 H 分块的后续块)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        base = m * n_stride
        key_sq_sum = vf.load_align(key_sq_acc, m * SCORE_COLS)
        query_sq_sum = vf.load_align(query_sq_acc, m * SCORE_COLS)
        for r in pl.range(0, n_regs):
            off = base + r * LANES_FP32
            kreg = vf.load_align(proj_f32, off)
            sq = vf.mul(kreg, kreg, preg)
            part = vf.reduce_sum(sq, preg, merge_mode=pl.MergeMode.ZEROING)
            key_sq_sum = vf.add(key_sq_sum, part, preg)
            qreg = vf.load_align(query_f32, off)
            sq = vf.mul(qreg, qreg, preg)
            part = vf.reduce_sum(sq, preg, merge_mode=pl.MergeMode.ZEROING)
            query_sq_sum = vf.add(query_sq_sum, part, preg)
        vf.store_align(key_sq_acc + m * SCORE_COLS, key_sq_sum, preg)
        vf.store_align(query_sq_acc + m * SCORE_COLS, query_sq_sum, preg)


@pl.vector_function
def vf_compute_rms(
    key_sq_acc, query_sq_acc,
    key_rms_out, query_rms_out,
    n_rows, inv_h, eps,
):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    eps_reg = vf.full(eps, preg, dtype=pl.DT_FP32)
    inv_h_reg = vf.full(inv_h, preg, dtype=pl.DT_FP32)
    one_reg = vf.full(1.0, preg, dtype=pl.DT_FP32)

    for m in pl.range(0, n_rows):
        ks = vf.load_align(key_sq_acc, m * SCORE_COLS)
        mean_k = vf.mul(ks, inv_h_reg, preg)
        mean_k_eps = vf.add(mean_k, eps_reg, preg)
        sqrt_k = vf.sqrt(mean_k_eps, preg)
        rms_k = vf.div(one_reg, sqrt_k, preg)
        vf.store_align(key_rms_out + m * SCORE_COLS, rms_k, preg)

        qs = vf.load_align(query_sq_acc, m * SCORE_COLS)
        mean_q = vf.mul(qs, inv_h_reg, preg)
        mean_q_eps = vf.add(mean_q, eps_reg, preg)
        sqrt_q = vf.sqrt(mean_q_eps, preg)
        rms_q = vf.div(one_reg, sqrt_q, preg)
        vf.store_align(query_rms_out + m * SCORE_COLS, rms_q, preg)


# ════════════════════════════════════════════════
# Layer C4: VF — score dot product over the full-H tile
# ════════════════════════════════════════════════

@pl.vector_function
def vf_score_dot(
    proj_f32, query_f32, kgamma_f32, qgamma_f32,
    key_rms, query_rms, score_acc,
    n_rows, n_cols,
    n_stride,
):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32

    for m in pl.range(0, n_rows):
        base = m * n_stride
        kr = vf.load_align(key_rms, m * SCORE_COLS)
        qr = vf.load_align(query_rms, m * SCORE_COLS)
        kr_brc = vf.full(kr, preg)
        qr_brc = vf.full(qr, preg)
        score_sum = vf.full(0.0, preg, dtype=pl.DT_FP32)

        for r in pl.range(0, n_regs):
            off = base + r * LANES_FP32
            kreg = vf.load_align(proj_f32, off)
            gk = vf.load_align(kgamma_f32, r * LANES_FP32)
            nk = vf.mul(kreg, kr_brc, preg)
            nk = vf.mul(nk, gk, preg)
            qreg = vf.load_align(query_f32, off)
            gq = vf.load_align(qgamma_f32, r * LANES_FP32)
            nq = vf.mul(qreg, qr_brc, preg)
            nq = vf.mul(nq, gq, preg)
            dq = vf.mul(nk, nq, preg)
            part = vf.reduce_sum(dq, preg, merge_mode=pl.MergeMode.ZEROING)
            score_sum = vf.add(score_sum, part, preg)

        vf.store_align(score_acc + m * SCORE_COLS, score_sum, preg)


# ════════════════════════════════════════════════
# Layer C5: VF — gate finalization
# ════════════════════════════════════════════════

@pl.vector_function
def vf_score_dot_acc(
    proj_f32, query_f32, kgamma_f32, qgamma_f32,
    key_rms, query_rms, score_acc,
    n_rows, n_cols,
    n_stride,
):
    """逐行把本块 score 点积累加进 score_acc (用于 H 分块的后续块)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        base = m * n_stride
        kr = vf.load_align(key_rms, m * SCORE_COLS)
        qr = vf.load_align(query_rms, m * SCORE_COLS)
        kr_brc = vf.full(kr, preg)
        qr_brc = vf.full(qr, preg)
        score_sum = vf.load_align(score_acc, m * SCORE_COLS)
        for r in pl.range(0, n_regs):
            off = base + r * LANES_FP32
            kreg = vf.load_align(proj_f32, off)
            gk = vf.load_align(kgamma_f32, r * LANES_FP32)
            nk = vf.mul(kreg, kr_brc, preg)
            nk = vf.mul(nk, gk, preg)
            qreg = vf.load_align(query_f32, off)
            gq = vf.load_align(qgamma_f32, r * LANES_FP32)
            nq = vf.mul(qreg, qr_brc, preg)
            nq = vf.mul(nq, gq, preg)
            dq = vf.mul(nk, nq, preg)
            part = vf.reduce_sum(dq, preg, merge_mode=pl.MergeMode.ZEROING)
            score_sum = vf.add(score_sum, part, preg)
        vf_store = score_acc + m * SCORE_COLS
        vf.store_align(vf_store, score_sum, preg)


@pl.vector_function
def vf_compute_gate(
    score_acc, scout_f32, gaout_f32, n_rows, inv_sqrt_h, clamp_value,
):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one_reg = vf.full(1.0, preg, dtype=pl.DT_FP32)
    zero_reg = vf.full(0.0, preg, dtype=pl.DT_FP32)
    neg_one_reg = vf.full(-1.0, preg, dtype=pl.DT_FP32)
    clamp_reg = vf.full(clamp_value, preg, dtype=pl.DT_FP32)
    inv_sqrt_h_reg = vf.full(inv_sqrt_h, preg, dtype=pl.DT_FP32)

    for m in pl.range(0, n_rows):
        score_sum = vf.load_align(score_acc, m * SCORE_COLS)
        score = vf.mul(score_sum, inv_sqrt_h_reg, preg)
        vf.store_align(scout_f32 + m * SCORE_COLS, score, preg)

        score_brc = vf.full(score, preg)
        abs_s = vf.abs(score_brc, preg)
        clamped = vf.max(abs_s, clamp_reg, preg)
        sqrt_s = vf.sqrt(clamped, preg)
        pos_mask = vf.gt(score_brc, 0.0, preg)
        neg_mask = vf.lt(score_brc, 0.0, preg)
        sign_r = vf.select(one_reg, zero_reg, pos_mask)
        sign_r = vf.select(neg_one_reg, sign_r, neg_mask)
        raw_gate = vf.mul(sqrt_s, sign_r, preg)
        ex = vf.exp_sub(zero_reg, raw_gate, preg)
        denom = vf.adds(ex, 1.0, preg)
        gate = vf.div(one_reg, denom, preg)
        vf.store_align(gaout_f32 + m * SCORE_COLS, gate, preg)


# ════════════════════════════════════════════════
# Layer C5b: VF — broadcast multiply gate * value
# ════════════════════════════════════════════════

@pl.vector_function
def vf_bcast_mul(
    value_f32, gate_f32, vout_f32, n_rows, n_cols,
    n_stride,
):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32

    for m in pl.range(0, n_rows):
        base = m * n_stride
        gate = vf.load_align(gate_f32, m * SCORE_COLS)
        gate_brc = vf.full(gate, preg)
        for r in pl.range(0, n_regs):
            off = base + r * LANES_FP32
            vreg = vf.load_align(value_f32, off)
            vout_reg = vf.mul(vreg, gate_brc, preg)
            vf.store_align(vout_f32 + off, vout_reg, preg)


# ════════════════════════════════════════════════
# Layer C6: Cube-section inline helpers
# ════════════════════════════════════════════════

def cube_k_step(ac, a_left_grp, b_right_grp, emb_wide, w_l1,
                valid_m, k_off_base, k_move_base, n_k_seg, valid_n):
    """一个 K 段: 对 n_k_seg 个 [valid_m, TILE_K] x [TILE_K, TILE_N] 子块累加.

    ac 的 valid shape 由调用点每单元设一次 (形状 K 方向不变), helper 内只按子块设
    L0A/L0B 的源窗口. DeMode=1 时 A 在重载段内的列偏移是 kw_start, K 的全局偏移
    是 de_off + kw_start; DeMode=0 两基址都传 kw_start.
    """
    for ks in pl.range(0, n_k_seg):
        k_off_local = ks * TILE_K
        k_off = k_off_base + k_off_local
        k_move = k_move_base + k_off_local
        al = a_left_grp.next()
        br = b_right_grp.next()
        pl.set_validshape(al, [valid_m, TILE_K])
        pl.set_validshape(br, [TILE_K, valid_n])
        pl.move(al, emb_wide, offset=[0, k_move])
        pl.move(br, w_l1, offset=[k_off_local, 0])
        if k_off == 0:
            pl.matmul(ac, al, br)
        else:
            pl.matmul_acc(ac, ac, al, br)


# ════════════════════════════════════════════════
# Layer D: engram_forward_kernel — CV 并行 (cube section + vec section 并发)
# ════════════════════════════════════════════════

def _stage_fwd_proj_query(proj_f16_grp, proj_f32_grp, query_f16_grp, query_f32_grp,
                          key_cache_out, hidden_states,
                          row_vm, mh, h_off, valid_mv, cols):
    """按 H 块 load key/query 并升 FP32, 返回 FP32 驻留 tile."""
    proj_f16 = proj_f16_grp.current()
    pl.set_validshape(proj_f16, [valid_mv, cols])
    pl.load(proj_f16, key_cache_out, [row_vm, mh, h_off], order=[0, 2])
    proj_f32 = proj_f32_grp.current()
    pl.set_validshape(proj_f32, [valid_mv, cols])
    pl.cast(proj_f32, proj_f16, mode=pl.RoundMode.CAST_NONE)
    query_f16 = query_f16_grp.current()
    pl.set_validshape(query_f16, [valid_mv, cols])
    pl.load(query_f16, hidden_states, [row_vm, mh, h_off], order=[0, 2])
    query_f32 = query_f32_grp.current()
    pl.set_validshape(query_f32, [valid_mv, cols])
    pl.cast(query_f32, query_f16, mode=pl.RoundMode.CAST_NONE)
    return proj_f32, query_f32


@pl.jit(auto_mutex=True, tiling_key=EngramTilingKey)
def engram_forward_kernel(
    hidden_states: pl.Tensor[[pl.DYNAMIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    embeddings: pl.Tensor[[pl.DYNAMIC, pl.STATIC], pl.DT_BF16],
    key_proj_weights: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    value_proj_weights: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_BF16],
    key_gamma: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_BF16],
    query_gamma: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_BF16],
    value_out: pl.Tensor[[pl.DYNAMIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    score_back: pl.Tensor[[pl.DYNAMIC, pl.STATIC, SCORE_COLS], pl.DT_FP32],
    gate_back: pl.Tensor[[pl.DYNAMIC, pl.STATIC, SCORE_COLS], pl.DT_FP32],
    key_cache_out: pl.Tensor[[pl.DYNAMIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    value_cache_out: pl.Tensor[[pl.DYNAMIC, pl.STATIC], pl.DT_BF16],
    # attrs (runtime scalars, aligned with the pypto tensor-version API)
    clamp_value: pl.DT_FP32,
    eps: pl.DT_FP32,
    inv_h: pl.DT_FP32,
    inv_sqrt_h: pl.DT_FP32,
):
    """engram CV 并行 + BF16 cache 中转 + sub_idx split kernel (v2).

    cube section 与 vec section 在同一 block 的两个核上并发执行:
      - cube: 大 TILE_M matmul (L0C 全 FP32 累加) -> pl.store 到 BF16 key/value
              cache (fixpipe F322BF16 随路转换, RNE) -> set K_READY[mh%2]
      - vec:  wait K_READY[mh%2] -> load BF16 key/value cache + hidden -> CAST_NONE
              升 FP32 -> per-head 4 phase VF
    per-head 乒乓握手 (K_READY{0,1} / ACK{0,1}) 驱动流水; ACK 背压防事件二次 set 合并.
    """
    bs = embeddings.shape[0]
    de = embeddings.shape[-1]
    h = hidden_states.shape[-1]
    m_h = hidden_states.shape[1]
    n_h_tiles = (h + TILE_N - 1) // TILE_N

    # ── TilingKey: HMode = 0 整 H 单 tile (H<=6144 且 H%64==0) / 1 按 1024 分块 ──
    # HMode=0: h_chunk=H; HMode=1: h_chunk=1024, 尾块由 cols/valid_shape 收窄 (cols 为 64 的倍数)。
    h_chunk = h
    if HMode == 1:
        h_chunk = H_CHUNK
    tile_m_vec = _FWD_ROW_ELEMS // h_chunk
    tile_m_vec = _FWD_ROW_CAP if tile_m_vec > _FWD_ROW_CAP else tile_m_vec
    tile_m_vec = 1 if tile_m_vec < 1 else tile_m_vec
    h_tile = h_chunk

    # ── TilingKey: CMode selects tile_m at compile time ──
    tile_m = TILE_M_BY_CMODE[CMode]

    emb_seg = EMB_SEG_CM0 if CMode == 0 else DE_MAX

    emb_slot2 = LA_EMB_SLOT2_CM0 if CMode == 0 else LA_EMB_SLOT2_CM1

    num_cores = pl.get_block_num()
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    sub_idx = pl.get_subblock_idx()
    n_bs_tiles = (bs + tile_m - 1) // tile_m

    # ═════════ CUBE SECTION ═════════
    # emb L1 tile (cube 只读):
    #   DeMode=0: [tile_m, DE_MAX] 单 buffer, 每 M-tile load 一次, offset move 复用.
    #   DeMode=1: [tile_m, emb_seg] 双 buffer 轮转; 下一段 load 与当前段 matmul 重叠.
    emb_buf_w = DE_MAX if DeMode == 0 else emb_seg
    tt_emb_wide = pl.TileType(shape=[tile_m, emb_buf_w], dtype=pl.DT_BF16,
                              target_memory=pl.MemorySpace.Mat, valid_shape=[-1, -1], compact=1)
    tt_w_l1 = pl.TileType(shape=[KW, TILE_N], dtype=pl.DT_BF16,
                          target_memory=pl.MemorySpace.Mat, valid_shape=[-1, -1], compact=1)
    emb_wide_grp = pl.make_tile_group(
        type=tt_emb_wide,
        addrs=LA_EMB if DeMode == 0 else [LA_EMB, emb_slot2],
        mutex_ids=[0] if DeMode == 0 else [0, 1])

    w_l1_grp = pl.make_tile_group(
        type=tt_w_l1,
        addrs=LA_W_MULTI if DeMode == 0 or CMode == 1 else LA_W_DE1,
        mutex_ids=[2, 3, 10])

    tt_left = pl.TileType(shape=[tile_m, TILE_K], dtype=pl.DT_BF16,
                          target_memory=pl.MemorySpace.Left, valid_shape=[-1, -1], compact=1)
    tt_right = pl.TileType(shape=[TILE_K, TILE_N], dtype=pl.DT_BF16,
                           target_memory=pl.MemorySpace.Right, valid_shape=[-1, -1], compact=1)
    tt_acc = pl.TileType(shape=[tile_m, TILE_N], dtype=pl.DT_FP32,
                         target_memory=pl.MemorySpace.Acc, fractal=1024,
                         valid_shape=[-1, -1], compact=1)
    a_left_grp = pl.make_tile_group(type=tt_left, addrs=L0A_BASE, mutex_ids=[4, 5])
    b_right_grp = pl.make_tile_group(type=tt_right, addrs=L0B_BASE, mutex_ids=[6, 7])
    # 4 槽: DeMode=0 按 next() 轮转; DeMode=1 用 [j] 固定槽做 N 组共享.
    acc_grp = pl.make_tile_group(type=tt_acc, addrs=L0C_BASE, mutex_ids=[8, 9, 18, 19])


    with pl.section_cube():
        pl.system.set_mm_layout_transform(enabled=True)

        if NMode == 1:
            # ── N 分核路径 (512<bs<=2048, DeMode 0/1 通用) ──
            n_ngrp = (n_h_tiles + N_GROUP - 1) // N_GROUP
            cells = n_ngrp * n_bs_tiles          # (n_grp, mi) 二维单元
            units = (m_h + 1) * cells           # oh=0 -> value, oh=1..m_h -> head oh-1
            if DeMode == 0:
                # De<=1280: emb [tile_m, DE_MAX] 单槽常驻
                mi_res = core_id % n_bs_tiles
                row_off_res = mi_res * tile_m
                valid_m_res = pl.min(tile_m, bs - row_off_res)
                emb_wide = emb_wide_grp.current()
                pl.set_validshape(emb_wide, [valid_m_res, de])
                pl.load(emb_wide, embeddings, [row_off_res, 0])
                pl.set_validshape(emb_wide, [valid_m_res, TILE_K])
            for u in pl.range(core_id, units, num_cores):
                oh = u // cells
                rem = u - oh * cells
                n_grp = rem // n_bs_tiles
                mi = rem - n_grp * n_bs_tiles
                row_off = mi * tile_m
                valid_m = pl.min(tile_m, bs - row_off)
                if DeMode == 0:
                    # DeMode=0: emb 常驻 (循环前已整块 load), 整块 de 一次展开
                    for kw_start in pl.range(0, de, KW):
                        kw_rows = pl.min(KW, de - kw_start)
                        n_k_seg = kw_rows // TILE_K
                        for j in pl.range(0, N_GROUP):
                            if n_grp * N_GROUP + j < n_h_tiles:
                                col_off_n = (n_grp * N_GROUP + j) * TILE_N
                                valid_n = pl.min(TILE_N, h - col_off_n)
                                if oh == 0:
                                    w_l1 = w_l1_grp.next()
                                    pl.set_validshape(w_l1, [kw_rows, valid_n])
                                    pl.load(w_l1, value_proj_weights,
                                            [kw_start, col_off_n])
                                else:
                                    w_l1 = w_l1_grp.next()
                                    pl.set_validshape(w_l1, [kw_rows, valid_n])
                                    pl.load(w_l1, key_proj_weights,
                                            [oh - 1, kw_start, col_off_n], order=[1, 2])
                                ac = acc_grp[j]
                                pl.set_validshape(ac, [valid_m, valid_n])
                                cube_k_step(ac, a_left_grp, b_right_grp,
                                            emb_wide, w_l1, valid_m,
                                            kw_start, kw_start, n_k_seg, valid_n)
                else:
                    # De=6144/4096: emb 按 emb_seg 分段 + 双 buffer 轮转
                    for de_off in pl.range(0, de, emb_seg):
                        de_rows = pl.min(emb_seg, de - de_off)
                        emb_wide = emb_wide_grp.next()
                        pl.set_validshape(emb_wide, [valid_m, de_rows])
                        pl.load(emb_wide, embeddings, [row_off, de_off])
                        pl.set_validshape(emb_wide, [valid_m, TILE_K])
                        for kw_start in pl.range(0, de_rows, KW):
                            kw_rows = pl.min(KW, de_rows - kw_start)
                            n_k_seg = kw_rows // TILE_K
                            for j in pl.range(0, N_GROUP):
                                if n_grp * N_GROUP + j < n_h_tiles:
                                    col_off_n = (n_grp * N_GROUP + j) * TILE_N
                                    valid_n = pl.min(TILE_N, h - col_off_n)
                                    if oh == 0:
                                        w_l1 = w_l1_grp.next()
                                        pl.set_validshape(w_l1, [kw_rows, valid_n])
                                        pl.load(w_l1, value_proj_weights,
                                                [de_off + kw_start, col_off_n])
                                    else:
                                        w_l1 = w_l1_grp.next()
                                        pl.set_validshape(w_l1, [kw_rows, valid_n])
                                        pl.load(w_l1, key_proj_weights,
                                                [oh - 1, de_off + kw_start, col_off_n],
                                                order=[1, 2])
                                    ac = acc_grp[j]
                                    pl.set_validshape(ac, [valid_m, valid_n])
                                    cube_k_step(ac, a_left_grp, b_right_grp,
                                                emb_wide, w_l1, valid_m,
                                                de_off + kw_start, kw_start, n_k_seg, valid_n)
                for j in pl.range(0, N_GROUP):
                    if n_grp * N_GROUP + j < n_h_tiles:
                        col_off_n = (n_grp * N_GROUP + j) * TILE_N
                        valid_n = pl.min(TILE_N, h - col_off_n)
                        ac = acc_grp[j]
                        pl.set_validshape(ac, [valid_m, valid_n])
                        # L0C FP32 acc -> BF16 GM: fixpipe F322BF16 随路转换 (RNE),
                        if oh == 0:
                            pl.store(value_cache_out, ac, [row_off, col_off_n])
                        else:
                            pl.store(key_cache_out, ac, [row_off, oh - 1, col_off_n],
                                     order=[0, 2])
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX, event_id=NBS_READY_ID,
                sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
        else:
            # 每 core 按 stride 取 M-tile
            for mi in pl.range(core_id, n_bs_tiles, num_cores):
                row_off = mi * tile_m
                valid_m = pl.min(tile_m, bs - row_off)

                if DeMode == 0:
                    emb_wide = emb_wide_grp.current()
                    pl.set_validshape(emb_wide, [valid_m, de])
                    pl.load(emb_wide, embeddings, [row_off, 0])
                    pl.set_validshape(emb_wide, [valid_m, TILE_K])   # 收窄读窗口到子块大小, 配合 offset

                    # ── Value projection (共享, 每 M-tile 一次; 先于 key, 故 vec 见 K_READY[0] 时已就绪) ──
                    for n_idx in pl.range(0, n_h_tiles):
                        col_off_n = n_idx * TILE_N
                        valid_n = pl.min(TILE_N, h - col_off_n)
                        ac = acc_grp.next()
                        pl.set_validshape(ac, [valid_m, valid_n])
                        # 右矩阵 [KW,128] 三缓冲: 每段一次 load 2 个 K 子块, 段内 offset move; next() 轮转 buffer 保重叠
                        for kw_start in pl.range(0, de, KW):
                            kw_rows = pl.min(KW, de - kw_start)
                            wv_l1 = w_l1_grp.next()
                            pl.set_validshape(wv_l1, [kw_rows, valid_n])
                            pl.load(wv_l1, value_proj_weights, [kw_start, col_off_n])
                            n_k_seg = kw_rows // TILE_K
                            cube_k_step(ac, a_left_grp, b_right_grp, emb_wide, wv_l1,
                                        valid_m, kw_start, kw_start, n_k_seg, valid_n)
                        # L0C FP32 acc -> BF16 GM: fixpipe F322BF16 随路转换 (RNE).
                        pl.store(value_cache_out, ac, [row_off, col_off_n])

                    # ── Key projection (per head) + per-head K_READY 信号 ──
                    for mh in pl.range(0, m_h):
                        for n_idx in pl.range(0, n_h_tiles):
                            col_off_n = n_idx * TILE_N
                            valid_n = pl.min(TILE_N, h - col_off_n)
                            ac = acc_grp.next()
                            pl.set_validshape(ac, [valid_m, valid_n])
                            # 右矩阵 [KW,128] 三缓冲: 每段一次 load 2 个 K 子块, 段内 offset move
                            for kw_start in pl.range(0, de, KW):
                                kw_rows = pl.min(KW, de - kw_start)
                                wk_l1 = w_l1_grp.next()
                                pl.set_validshape(wk_l1, [kw_rows, valid_n])
                                pl.load(wk_l1, key_proj_weights,
                                        [mh, kw_start, col_off_n], order=[1, 2])
                                n_k_seg = kw_rows // TILE_K
                                cube_k_step(ac, a_left_grp, b_right_grp,
                                            emb_wide, wk_l1, valid_m,
                                            kw_start, kw_start, n_k_seg, valid_n)
                            pl.store(key_cache_out, ac, [row_off, mh, col_off_n], order=[0, 2])

                        if not (mi == core_id and mh < 2):
                            pl.system.wait_cross_core(
                                pipe=pl.PipeType.FIX, event_id=ACK_IDS[mh % 2],
                                sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

                        # head mh 的 key cache (BF16) 全 N-tile 已落 GM -> 通知 vec.
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX, event_id=K_READY_IDS[mh % 2],
                            sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                else:
                    # ── DeMode=1: N 组 = N_GROUP(4), 一次 emb 段 load 服务 4 个 N tile ──
                    for n_grp in pl.range(0, n_h_tiles, N_GROUP):
                        for de_off in pl.range(0, de, emb_seg):
                            de_rows = pl.min(emb_seg, de - de_off)
                            emb_wide = emb_wide_grp.next()
                            pl.set_validshape(emb_wide, [valid_m, de_rows])
                            pl.load(emb_wide, embeddings, [row_off, de_off])
                            pl.set_validshape(emb_wide, [valid_m, TILE_K])
                            for kw_start in pl.range(0, de_rows, KW):
                                kw_rows = pl.min(KW, de_rows - kw_start)
                                n_k_seg = kw_rows // TILE_K
                                for j in pl.range(0, N_GROUP):
                                    if n_grp + j < n_h_tiles:
                                        col_off_n = (n_grp + j) * TILE_N
                                        valid_n = pl.min(TILE_N, h - col_off_n)
                                        wv_l1 = w_l1_grp.next()
                                        pl.set_validshape(wv_l1, [kw_rows, valid_n])
                                        pl.load(wv_l1, value_proj_weights,
                                                [de_off + kw_start, col_off_n])
                                        ac = acc_grp[j]
                                        pl.set_validshape(ac, [valid_m, valid_n])
                                        cube_k_step(ac, a_left_grp, b_right_grp,
                                                    emb_wide, wv_l1, valid_m,
                                                    de_off + kw_start, kw_start, n_k_seg, valid_n)
                        for j in pl.range(0, N_GROUP):
                            if n_grp + j < n_h_tiles:
                                col_off_n = (n_grp + j) * TILE_N
                                valid_n = pl.min(TILE_N, h - col_off_n)
                                ac = acc_grp[j]
                                pl.set_validshape(ac, [valid_m, valid_n])
                                pl.store(value_cache_out, ac, [row_off, col_off_n])

                    for mh in pl.range(0, m_h):
                        for n_grp in pl.range(0, n_h_tiles, N_GROUP):
                            for de_off in pl.range(0, de, emb_seg):
                                de_rows = pl.min(emb_seg, de - de_off)
                                emb_wide = emb_wide_grp.next()
                                pl.set_validshape(emb_wide, [valid_m, de_rows])
                                pl.load(emb_wide, embeddings, [row_off, de_off])
                                pl.set_validshape(emb_wide, [valid_m, TILE_K])
                                for kw_start in pl.range(0, de_rows, KW):
                                    kw_rows = pl.min(KW, de_rows - kw_start)
                                    n_k_seg = kw_rows // TILE_K
                                    for j in pl.range(0, N_GROUP):
                                        if n_grp + j < n_h_tiles:
                                            col_off_n = (n_grp + j) * TILE_N
                                            valid_n = pl.min(TILE_N, h - col_off_n)
                                            wk_l1 = w_l1_grp.next()
                                            pl.set_validshape(wk_l1, [kw_rows, valid_n])
                                            pl.load(wk_l1, key_proj_weights,
                                                    [mh, de_off + kw_start, col_off_n],
                                                    order=[1, 2])
                                            ac = acc_grp[j]
                                            pl.set_validshape(ac, [valid_m, valid_n])
                                            cube_k_step(ac, a_left_grp, b_right_grp,
                                                        emb_wide, wk_l1, valid_m,
                                                        de_off + kw_start, kw_start, n_k_seg, valid_n)
                            for j in pl.range(0, N_GROUP):
                                if n_grp + j < n_h_tiles:
                                    col_off_n = (n_grp + j) * TILE_N
                                    valid_n = pl.min(TILE_N, h - col_off_n)
                                    ac = acc_grp[j]
                                    pl.set_validshape(ac, [valid_m, valid_n])
                                    pl.store(key_cache_out, ac, [row_off, mh, col_off_n], order=[0, 2])

                        if not (mi == core_id and mh < 2):
                            pl.system.wait_cross_core(
                                pipe=pl.PipeType.FIX, event_id=ACK_IDS[mh % 2],
                                sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                        pl.system.set_cross_core(
                            pipe=pl.PipeType.FIX, event_id=K_READY_IDS[mh % 2],
                            sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
        pl.system.set_mm_layout_transform(enabled=False)

    # ═════════ VECTOR SECTION (与 cube 并发) ═════════
    tt_mv_f16 = pl.TileType(shape=[tile_m_vec, h_tile], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1], compact=1)
    tt_1d_f16 = pl.TileType(shape=[1, h_tile], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1], compact=1)
    tt_mv_f32 = pl.TileType(shape=[tile_m_vec, h_tile], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1], compact=1)
    tt_1d_f32 = pl.TileType(shape=[1, h_tile], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1], compact=1)
    tt_mv64_f32 = pl.TileType(shape=[tile_m_vec, SCORE_COLS], dtype=pl.DT_FP32,
                              target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1], compact=1)

    # ── Vector section tile groups: addresses are fixed slot constants ──
    # BF16 tiles (hidden_states/gamma remain BF16, vout final output BF16)
    query_f16_grp = pl.make_tile_group(type=tt_mv_f16,
                    addrs=VA_FWD_QUERY_F16,
                    mutex_ids=[11])
    gamma_f16_grp = pl.make_tile_group(type=tt_1d_f16,
                     addrs=VA_FWD_GAMMA_F16,
                     mutex_ids=[14])
    vout_f16_grp = pl.make_tile_group(type=tt_mv_f16,
                    addrs=VA_FWD_QUERY_F16,
                    mutex_ids=[11])  # 与 query_f16 共用槽

    # FP32 tiles (BF16 cache load 的 CAST_NONE 升精度目标; 向量计算全程 FP32)
    proj_f32_grp = pl.make_tile_group(type=tt_mv_f32,
                    addrs=VA_FWD_PROJ_F32,
                    mutex_ids=[21])
    query_f32_grp = pl.make_tile_group(type=tt_mv_f32,
                     addrs=VA_FWD_QUERY_F32,
                     mutex_ids=[22])
    value_f32_grp = pl.make_tile_group(type=tt_mv_f32,
                    addrs=VA_FWD_VALUE_F32,
                    mutex_ids=[21])   # 与 proj_f32 共槽 (F1)
    vout_f32_grp = pl.make_tile_group(type=tt_mv_f32,
                    addrs=VA_FWD_VOUT_F32,
                    mutex_ids=[25])
    scout_f32_grp = pl.make_tile_group(type=tt_mv64_f32,
                     addrs=VA_FWD_SCOUT_F32,
                     mutex_ids=[29])
    gaout_f32_grp = pl.make_tile_group(type=tt_mv64_f32,
                     addrs=VA_FWD_GAOUT_F32,
                     mutex_ids=[30])
    kgamma_f32_grp = pl.make_tile_group(type=tt_1d_f32,
                      addrs=VA_FWD_KGAMMA_F32,
                      mutex_ids=[31])
    qgamma_f32_grp = pl.make_tile_group(type=tt_1d_f32,
                      addrs=VA_FWD_QGAMMA_F32,
                      mutex_ids=[13])
    proj_f16_grp = pl.make_tile_group(type=tt_mv_f16,
                    addrs=VA_FWD_PROJ_F16,
                    mutex_ids=[25])
    value_f16_grp = pl.make_tile_group(type=tt_mv_f16,
                     addrs=VA_FWD_VALUE_F16,
                     mutex_ids=[11])
    key_sq_acc_grp = pl.make_tile_group(type=tt_mv64_f32,
                      addrs=VA_FWD_KEY_SQ_ACC,
                      mutex_ids=[15])
    query_sq_acc_grp = pl.make_tile_group(type=tt_mv64_f32,
                        addrs=VA_FWD_QUERY_SQ_ACC,
                        mutex_ids=[16])
    score_acc_grp = pl.make_tile_group(type=tt_mv64_f32,
                     addrs=VA_FWD_SCORE_ACC,
                     mutex_ids=[17])
    key_rms_grp = pl.make_tile_group(type=tt_mv64_f32,
                   addrs=VA_FWD_KEY_RMS,
                   mutex_ids=[26])
    query_rms_grp = pl.make_tile_group(type=tt_mv64_f32,
                     addrs=VA_FWD_QUERY_RMS,
                     mutex_ids=[27])

    with pl.section_vector():
        if NMode == 1:
            pl.system.wait_cross_core(
                pipe=pl.PipeType.MTE2, event_id=NBS_READY_ID,
                sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            mi_begin, mi_step = core_id % n_bs_tiles, n_bs_tiles
            h_begin, h_step = core_id // n_bs_tiles, num_cores // n_bs_tiles
        else:
            mi_begin, mi_step = core_id, num_cores
            h_begin, h_step = 0, 1
        for mi in pl.range(mi_begin, n_bs_tiles, mi_step):
            row_off = mi * tile_m
            for mh in pl.range(h_begin, m_h, h_step):
                if NMode == 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE2, event_id=K_READY_IDS[mh % 2],
                        sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

                # ── 单块 (H<=H_FULL_MAX): gamma 每 head 预载一次, 供全部 vm 段/Pass 复用 ──
                if HMode == 0:
                    gamma_f16 = gamma_f16_grp.current()
                    pl.set_validshape(gamma_f16, [1, h])
                    pl.load(gamma_f16, key_gamma, [mh, 0])
                    kgamma_f32 = kgamma_f32_grp.current()
                    pl.set_validshape(kgamma_f32, [1, h])
                    pl.cast(kgamma_f32, gamma_f16, mode=pl.RoundMode.CAST_NONE)
                    pl.load(gamma_f16, query_gamma, [mh, 0])
                    qgamma_f32 = qgamma_f32_grp.current()
                    pl.set_validshape(qgamma_f32, [1, h])
                    pl.cast(qgamma_f32, gamma_f16, mode=pl.RoundMode.CAST_NONE)

                # vector 处理行数限制在本 M-tile 的有效行数
                valid_m = pl.min(tile_m, bs - row_off)
                # ── H 循环: H<=H_FULL_MAX 时 h_chunk=h 只跑一轮; H>H_FULL_MAX 按 1024 分块 ──
                for vm_start in pl.range(sub_idx * tile_m_vec, tile_m, NUM_SUBCORES * tile_m_vec):
                    valid_mv = pl.min(tile_m_vec, valid_m - vm_start)
                    if valid_mv <= 0:
                        continue
                    row_vm = row_off + vm_start
                    key_sq_acc = key_sq_acc_grp.current()
                    pl.set_validshape(key_sq_acc, [valid_mv, SCORE_COLS])
                    query_sq_acc = query_sq_acc_grp.current()
                    pl.set_validshape(query_sq_acc, [valid_mv, SCORE_COLS])
                    score_acc = score_acc_grp.current()
                    pl.set_validshape(score_acc, [valid_mv, SCORE_COLS])

                    # 预先取 tile 句柄 (parser 作用域要求; 不切时 Pass 1 数据留在同一 tile)
                    proj_f32 = proj_f32_grp.current()
                    query_f32 = query_f32_grp.current()
                    # ── Pass 1: 逐 H 块 Σx² (首块直写, 后续块累加) ──
                    for h_off in pl.range(0, h, h_chunk):
                        cols = pl.min(h_chunk, h - h_off)
                        proj_f32, query_f32 = _stage_fwd_proj_query(
                            proj_f16_grp, proj_f32_grp, query_f16_grp, query_f32_grp,
                            key_cache_out, hidden_states,
                            row_vm, mh, h_off, valid_mv, cols)
                        if h_off == 0:
                            vf_accum_sq(proj_f32, query_f32,
                                        key_sq_acc, query_sq_acc, valid_mv, cols, h_chunk)
                        else:
                            vf_accum_sq_acc(proj_f32, query_f32,
                                            key_sq_acc, query_sq_acc, valid_mv, cols, h_chunk)

                    # ── Phase 2: 由平方和算 rms ──
                    key_rms = key_rms_grp.current()
                    pl.set_validshape(key_rms, [valid_mv, SCORE_COLS])
                    query_rms = query_rms_grp.current()
                    pl.set_validshape(query_rms, [valid_mv, SCORE_COLS])
                    vf_compute_rms(key_sq_acc, query_sq_acc, key_rms, query_rms,
                                   valid_mv, inv_h, eps)

                    # ── Pass 3: 逐 H 块 score 点积 (首块直写, 后续块累加) ──
                    for h_off in pl.range(0, h, h_chunk):
                        cols = pl.min(h_chunk, h - h_off)
                        if HMode != 0:
                            proj_f32, query_f32 = _stage_fwd_proj_query(
                                proj_f16_grp, proj_f32_grp, query_f16_grp, query_f32_grp,
                                key_cache_out, hidden_states,
                                row_vm, mh, h_off, valid_mv, cols)
                            gamma_f16 = gamma_f16_grp.current()
                            pl.set_validshape(gamma_f16, [1, cols])
                            pl.load(gamma_f16, key_gamma, [mh, h_off])
                            kgamma_f32 = kgamma_f32_grp.current()
                            pl.set_validshape(kgamma_f32, [1, cols])
                            pl.cast(kgamma_f32, gamma_f16, mode=pl.RoundMode.CAST_NONE)
                            pl.load(gamma_f16, query_gamma, [mh, h_off])
                            qgamma_f32 = qgamma_f32_grp.current()
                            pl.set_validshape(qgamma_f32, [1, cols])
                            pl.cast(qgamma_f32, gamma_f16, mode=pl.RoundMode.CAST_NONE)
                        if h_off == 0:
                            vf_score_dot(proj_f32, query_f32, kgamma_f32, qgamma_f32,
                                         key_rms, query_rms, score_acc, valid_mv, cols, h_chunk)
                        else:
                            vf_score_dot_acc(proj_f32, query_f32, kgamma_f32, qgamma_f32,
                                             key_rms, query_rms, score_acc, valid_mv, cols, h_chunk)

                    scout_f32 = scout_f32_grp.current()
                    pl.set_validshape(scout_f32, [valid_mv, SCORE_COLS])
                    gaout_f32 = gaout_f32_grp.current()
                    pl.set_validshape(gaout_f32, [valid_mv, SCORE_COLS])
                    vf_compute_gate(score_acc, scout_f32, gaout_f32,
                                    valid_mv, inv_sqrt_h, clamp_value)

                    if CacheMode == 1:
                        pl.store(score_back, scout_f32, [row_vm, mh, 0], order=[0, 2])
                        pl.store(gate_back, gaout_f32, [row_vm, mh, 0], order=[0, 2])
                    else:
                        # ── Pass 4: 逐 H 块 value * gate 输出 (H 切片不相交, 直接写) ──
                        for h_off in pl.range(0, h, h_chunk):
                            cols = pl.min(h_chunk, h - h_off)
                            value_f16 = value_f16_grp.current()
                            pl.set_validshape(value_f16, [valid_mv, cols])
                            pl.load(value_f16, value_cache_out, [row_vm, h_off])
                            value_f32 = value_f32_grp.current()
                            pl.set_validshape(value_f32, [valid_mv, cols])
                            pl.cast(value_f32, value_f16, mode=pl.RoundMode.CAST_NONE)
                            vout_f32 = vout_f32_grp.current()
                            pl.set_validshape(vout_f32, [valid_mv, cols])
                            vf_bcast_mul(value_f32, gaout_f32, vout_f32, valid_mv, cols, h_chunk)
                            vout_f16 = vout_f16_grp.current()
                            pl.set_validshape(vout_f16, [valid_mv, cols])
                            pl.cast(vout_f16, vout_f32, mode=pl.RoundMode.CAST_ROUND)
                            pl.store(value_out, vout_f16, [row_vm, mh, h_off], order=[0, 2])

                if NMode == 0:
                    # head mh 全部 vm_start 处理完 -> set ACK 释放同槽, 允许 cube 推进下一轮 (背压)
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.MTE3, event_id=ACK_IDS[mh % 2],
                        sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

        # ── 第三阶段 output (仅 CacheMode=1): gate 经 GM 回读 ──
        if CacheMode == 1:
            if NMode == 1:
                pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            for mi in pl.range(core_id, n_bs_tiles, num_cores):
                row_off = mi * tile_m
                # vector 处理行数限制在本 M-tile 的有效行数
                valid_m = pl.min(tile_m, bs - row_off)
                for vm_start in pl.range(sub_idx * tile_m_vec, tile_m, NUM_SUBCORES * tile_m_vec):
                    valid_mv = pl.min(tile_m_vec, valid_m - vm_start)
                    if valid_mv <= 0:
                        continue
                    row_vm = row_off + vm_start
                    # value 每个 H 块只 load 一次, 跨全部 head 复用 (与 baseline 一致);
                    # gaout 是 [valid_mv,64] 小 tile, 按 (块, head) 加载
                    for h_off in pl.range(0, h, h_chunk):
                        cols = pl.min(h_chunk, h - h_off)
                        value_f16 = value_f16_grp.current()
                        pl.set_validshape(value_f16, [valid_mv, cols])
                        pl.load(value_f16, value_cache_out, [row_vm, h_off])
                        value_f32 = value_f32_grp.current()
                        pl.set_validshape(value_f32, [valid_mv, cols])
                        pl.cast(value_f32, value_f16, mode=pl.RoundMode.CAST_NONE)
                        for mh in pl.range(0, m_h):
                            gaout_f32 = gaout_f32_grp.current()
                            pl.set_validshape(gaout_f32, [valid_mv, SCORE_COLS])
                            pl.load(gaout_f32, gate_back, [row_vm, mh, 0], order=[0, 2])
                            vout_f32 = vout_f32_grp.current()
                            pl.set_validshape(vout_f32, [valid_mv, cols])
                            vf_bcast_mul(value_f32, gaout_f32, vout_f32, valid_mv, cols, h_chunk)
                            vout_f16 = vout_f16_grp.current()
                            pl.set_validshape(vout_f16, [valid_mv, cols])
                            pl.cast(vout_f16, vout_f32, mode=pl.RoundMode.CAST_ROUND)
                            pl.store(value_out, vout_f16, [row_vm, mh, h_off], order=[0, 2])


_DUMP_HOOK_PATCHED = False


def _skip_exception_dump_meta() -> None:
    """Disable the per-launch exception-dump metadata rebuild.

    pypto_pro re-encodes the whole launch ABI (tensor pointers, dtypes, shapes,
    block dim and scalar args) on every launch so a post-mortem dump can be
    reproduced offline. It costs about 1 ms per call and never influences the
    launch itself, so it is skipped by default; set ``ENGRAM_KEEP_DUMP_META=1``
    to keep the framework artifacts for debugging.
    """
    global _DUMP_HOOK_PATCHED
    if _DUMP_HOOK_PATCHED:
        return
    if os.environ.get("ENGRAM_KEEP_DUMP_META") == "1":
        return
    _DUMP_HOOK_PATCHED = True
    try:
        from pypto_pro.runtime import exception_dump
    except ImportError:
        return
    exception_dump.set_dump_info = lambda *args, **kwargs: None


def engram_forward_wrapper(
    hidden_states,        # [B, S, m_h, H] bf16
    embeddings,           # [B, S, De]     bf16
    key_proj_weights,     # [m_h, De, H]   bf16
    value_proj_weights,   # [De, H]        bf16
    key_gamma,            # [m_h, H]       bf16
    query_gamma,          # [m_h, H]       bf16
    clamp_value=1e-6,
    eps=1e-6,
    return_cache=True,
):
    """Host wrapper.

    Args:
      return_cache: 训练场景 True (默认), 写出 4 个 cache 并返回
        (score FP32, key/value BF16, gate FP32); 推理场景 False, 通过
        TilingKey CacheMode=0 把 score/gate cache 写出编译掉。key/value 的
        BF16 cache 仍是 cube→vec 的必要中转 (kernel 恒写, wrapper 按全长分配),
        但不返回; 返回签名不变、4 个 cache 以 None 占位, 调用方无需分支解包。

    Returns:
      (value_out[B,S,m_h,H] BF16, score[B,S,m_h] FP32, key[B,S,m_h,H] BF16,
       value[B,S,H] BF16, gate[B,S,m_h] FP32)
    """
    _skip_exception_dump_meta()
    # ── 输入校验：不支持空 tensor 与非连续输入 ──
    for name, t in (("hidden_states", hidden_states),
                    ("embeddings", embeddings),
                    ("key_proj_weights", key_proj_weights),
                    ("value_proj_weights", value_proj_weights),
                    ("key_gamma", key_gamma),
                    ("query_gamma", query_gamma)):
        if t.numel() == 0:
            raise ValueError(f"engram_forward: input '{name}' must not be empty, got shape {tuple(t.shape)}")
        if not t.is_contiguous():
            raise ValueError(f"engram_forward: input '{name}' must be contiguous, got shape {tuple(t.shape)}")

    b, s, m_h, h = hidden_states.shape
    bs = b * s
    de = embeddings.shape[-1]
    device = hidden_states.device

    # ── H/M/De 为 STATIC 维（编译期常量）──
    if h < H_MIN or h > H_MAX or h % 64 != 0:
        raise ValueError(
            f"engram_forward: H must be a multiple of 64 in [{H_MIN}, {H_MAX}], got H={h}")
    if de % 128 != 0:
        raise ValueError(f"engram_forward: De must be a multiple of 128, got De={de}")
    de_mode = 0 if de <= DE_MAX else 1

    # ── TilingKey CMode/NMode: bs 降序三档 ──
    #   bs > 2048        -> TILE_M=128, M 分核 (n_bs_tiles>=17, 已铺满核)
    #   512 < bs <= 2048 -> TILE_M=128, N 分核 (5..16 tiles, 用 head 维填满 32 核)
    #   bs <= 512        -> TILE_M=64,  N 分核 (小 BS 沿 head 维点亮核)
    if bs > CMODE_LARGE_BS:
        cmode, n_mode = 0, 0
    elif bs > NMODE_MIN_BS:
        cmode, n_mode = 0, 1
    else:
        cmode, n_mode = 1, 1
    tile_m = TILE_M_BY_CMODE[cmode]
    cache_mode = 1 if return_cache else 0
    # HMode: 0 -> 整 H 单 tile (H<=H_FULL_MAX); 1 -> 按 H_CHUNK 分块 (尾块支持)
    h_mode = 0 if h <= H_FULL_MAX else 1
    tiling_key = {"CMode": cmode, "CacheMode": cache_mode,
                  "DeMode": de_mode, "NMode": n_mode, "HMode": h_mode}

    hs_bs = hidden_states.reshape(bs, m_h, h).contiguous()
    emb_bs = embeddings.reshape(bs, de).contiguous()

    value_out = torch.empty((bs, m_h, h), dtype=torch.bfloat16, device=device)
    # key/value BF16 cache 同时是 cube→vec 中转; 推理时全长分配但不返回.
    key_cache_out = torch.empty((bs, m_h, h), dtype=torch.bfloat16, device=device)
    value_cache_out = torch.empty((bs, h), dtype=torch.bfloat16, device=device)
    if return_cache:
        score_back = torch.empty((bs, m_h, SCORE_COLS), dtype=torch.float32, device=device)
        gate_back = torch.empty((bs, m_h, SCORE_COLS), dtype=torch.float32, device=device)
    else:
        score_back = torch.empty(1, 1, SCORE_COLS, dtype=torch.float32, device=device)
        gate_back = torch.empty(1, 1, SCORE_COLS, dtype=torch.float32, device=device)

    if n_mode == 1:
        # N 分核: 单元总数 (输出 oh x N 组 x M-tile) 决定核数, 每核至少 1 个单元.
        n_ngrp = (h // TILE_N + N_GROUP - 1) // N_GROUP
        n_bs_tiles = (bs + tile_m - 1) // tile_m
        cells = n_ngrp * n_bs_tiles
        num_cores = min(get_platform_info().core_num, (m_h + 1) * cells)
        # vec 侧 (mi,mh) 映射要求 num_cores 是 n_bs_tiles 的倍数
        num_cores -= num_cores % n_bs_tiles
        if num_cores < n_bs_tiles:
            raise ValueError(
                f"engram_forward: NMode=1 core rounding left num_cores={num_cores} "
                f"< n_bs_tiles={n_bs_tiles}; vec (mi, head) mapping needs a positive "
                f"multiple of n_bs_tiles (bs={bs}, H={h}, m_h={m_h})")
    else:
        num_cores = min(get_platform_info().core_num, (bs + tile_m - 1) // tile_m)
    if num_cores < 1:
        num_cores = 1

    engram_forward_kernel[None, num_cores, tiling_key](
        hs_bs, emb_bs, key_proj_weights, value_proj_weights,
        key_gamma, query_gamma,
        value_out, score_back, gate_back,
        key_cache_out, value_cache_out,
        clamp_value, eps,
        1.0 / h, 1.0 / math.sqrt(h),
    )

    value_out = value_out.reshape(b, s, m_h, h)
    if not return_cache:
        # 推理: 返回签名与训练一致, 4 个 cache 以 None 占位
        return value_out, None, None, None, None
    score_back = score_back[:, :, 0:1].reshape(b, s, m_h).contiguous()
    key_cache_out = key_cache_out.reshape(b, s, m_h, h)
    value_cache_out = value_cache_out.reshape(b, s, h)
    gate_back = gate_back[:, :, 0:1].reshape(b, s, m_h).contiguous()
    return value_out, score_back, key_cache_out, value_cache_out, gate_back
