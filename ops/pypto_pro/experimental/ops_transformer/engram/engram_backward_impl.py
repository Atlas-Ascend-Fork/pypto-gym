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
"""PyPTO-Pro engram_backward kernel implementation.

Backward of the Engram Gated Memory operator.

Single-kernel design: a vector section (produces grad_value_ws / grad_key_ws
plus grad_hidden_states and the per-subblock grad_γ FP32 workspace) feeds a
cube section (Nest1 grad_emb + Nest2 grad_W_v + Nest3 grad_W_k). BF16
activation inputs are cast to FP32 once at the computation boundary; all RMS /
gate / scaled-dot math runs in FP32 inside VF helpers. Final output stores
are low precision (BF16).

7-step backward (per head mh, reversed Step7->Step1):
  Step7  grad_gates[mh]=Σ_h(go·value); grad_value=Σ_bs(go·gates)
  Step6  linear_bw(grad_value, E, W_v)  -> grad_emb_v, grad_W_v
  Step5  grad_score   = signed_sqrt_gate_bw(grad_gate, score, gate)
  Step4  grad_nKey    = grad_score·(1/√H)·nQuery ; grad_nQuery symmetric
  Step3  (grad_hidden_mh, grad_γ_q) = rms_norm_bw(grad_nQuery, hidden, γ_q)
  Step2  (grad_key_mh,  grad_γ_k) = rms_norm_bw(grad_nKey, key, γ_k)
  Step1  linear_bw(grad_key_mh, E, W_k[mh]) -> grad_emb_k, grad_W_k[mh]
  Sum:   grad_emb = grad_emb_v + Σ_mh grad_emb_k
"""

import os

import torch

import pypto_pro.language as pl
from pypto_pro.runtime.platform import get_platform_info
from pypto_pro.runtime.tilingkey import TilingKeyField

# ── H ∈ [H_MIN, H_MAX] 且需 64 对齐 ──
H_MIN = 256
H_MAX = 16384
# H<=H_FULL_MAX 且 H%64==0 走整 H 单 tile; 否则按 H_CHUNK 分块 (尾块 validshape 收窄).
H_FULL_MAX = 6144
H_CHUNK = 1024


class EngramTilingKey:
    BSMode = TilingKeyField(bits=2, values=[0, 1, 2, 3])  # V_TILE = 128/64/32/16
    # HMode: 0 -> 整 H 单 tile (H<=H_FULL_MAX); 1 -> 按 H_CHUNK(1024) 分块.
    HMode = TilingKeyField(bits=1, values=[0, 1])


# Compile-time constants.
V_TILE_BS0 = 128           # BSMode 0: BS >= 8192
V_TILE_BS1 = 64            # BSMode 1: BS >= 4096
V_TILE_BS2 = 32            # BSMode 2: BS >= 2048
V_TILE_BS3 = 16            # BSMode 3: small BS
LANES_FP32 = 64          # VF FP32 register width

# Cube tile: BF16 [128,128] = 32KB fits L0A/L0B double-buffer.
TILE_K = 128
TILE_N = 128
NUM_SUBCORES = 2         # AIV block has 2 subblocks (sub_idx 0/1)
NUM_VEC_WORKERS = 64     # 32 AI cores x 2 AIV subblocks
# score/gate 每行的标量列数 (存成 [rows, SCORE_COLS], 取 lane 0).
SCORE_COLS = 64

# BSMode → (vector BS-row tile, mode): 取第一个满足 BS >= 阈值的档位.
V_TILE_BY_BSMODE = (V_TILE_BS0, V_TILE_BS1, V_TILE_BS2, V_TILE_BS3)
BS_MODE_TABLE = ((V_TILE_BS0 * NUM_VEC_WORKERS, V_TILE_BS0, 0),
                 (V_TILE_BS1 * NUM_VEC_WORKERS, V_TILE_BS1, 1),
                 (V_TILE_BS2 * NUM_VEC_WORKERS, V_TILE_BS2, 2),
                 (0, V_TILE_BS3, 3))

# H 泛化: H ∈ [H_MIN, H_MAX], 无对齐要求; UB 布局为固定 slot, 与 H 无关。
GATE_EPS = 1.0e-12       # signed_sqrt_gate denominator guard (aligns golden)

# ════════════════════════════════════════════════
# UB 静态编址
# ════════════════════════════════════════════════
_BWD_B_SLOT = 32 * 1024
_BWD_B_ELEMS = _BWD_B_SLOT // 4          # 8192 elements
_BWD_B_CAP = 4
_BWD_A_SLOT = 48 * 1024
_BWD_A_ELEMS = _BWD_A_SLOT // 4          # 12288 elements
_BWD_A_CAP = 8

VA_BWD_B_GOUT32 = 0x00000
VA_BWD_B_PTNR32 = 0x08000
VA_BWD_B_XCACHE32 = 0x10000
VA_BWD_B_GBUF16 = 0x10000      # alias -> xcache32
VA_BWD_B_GN32 = 0x18000
VA_BWD_B_PTNR16 = 0x18000      # alias -> gn32 (B1)
VA_BWD_B_GAMMA16 = 0x18000     # alias -> gn32 (B2)
VA_BWD_B_GAMMA32 = 0x20000
VA_BWD_B_GGAMQ_ACC32 = 0x20000 # alias -> gamma32 (B4)
VA_BWD_B_GAMMA32_K = 0x26000
VA_BWD_B_GGAMQ32 = 0x2C000
VA_BWD_B_GGAMK32 = 0x32000
VA_BWD_B_RSQ32 = 0x38000
VA_BWD_B_RINV32 = 0x38400
VA_BWD_B_RMEAN32 = 0x38800
VA_BWD_B_RMEANQ32 = 0x38C00
VA_BWD_B_GSCORE32 = 0x39000
VA_BWD_A_PA_GO32 = 0x00000
VA_BWD_A_PA_VAL32 = 0x0C000
VA_BWD_A_PA_GV32 = 0x18000
VA_BWD_A_PA_GO16 = 0x24000
VA_BWD_A_PA_GV16 = 0x2A000
VA_BWD_A_PA_GATE32 = 0x30000
VA_BWD_A_PA_SCORE32 = 0x30800
VA_BWD_A_PA_GG32 = 0x31000
VA_BWD_A_PA_GS32 = 0x31800
LA_L1_A_BASE = 0x00000   # a_l1 slot0 (bank0); slot1 at +LA_L1_BANK
LA_L1_B_BASE = 0x10000   # b_l1 slot0 (bank0); slot1 at +LA_L1_BANK
LA_L1_B_WIDE = 0x20000   # wide B [128,256] BF16 = 64KB, bank0
LA_L1_B_WIDE_2 = 0x60000 # wide B slot1, bank1
LA_L1_B_WIDE_3 = 0x30000 # wide B slot2, bank0
LA_L1_B_WIDE_4 = 0x70000 # wide B slot3, bank1
LA_L1_BANK = 0x40000     # second L1 bank base
LA_L1_SLOT_STRIDE = 0x8000   # 32KB = [128,128] BF16
# L0A/L0B double-buffered 32KB slots; L0C four 64KB accumulator slots.
L0A_BASE = 0x0000
L0B_BASE = 0x0000
L0C_BASE = 0x00000
L0_SLOT_STRIDE = 0x8000      # 32KB = [128,128] BF16
L0C_SLOT_STRIDE = 0x10000    # 64KB = [128,128] FP32

# Cross-core event id 规划。
EVENT_GV_WAVE_BASE = 0               # grad_value_ws wave-ready pair {0,1}
EVENT_GK_BASE = 2                    # per-head grad_key_ws ready pair {2,3}
EVENT_GK_ACK_BASE = 4                # cube->vec per-head backpressure pair {4,5}
EVENT_GV_ACK_BASE = 6                # cube->vec wave backpressure pair {6,7}


# ═══════════════════════════════════════════════════════════════════
# Layer C: VF helpers — ALL FP32 in/out (NO vf.astype)
# ═══════════════════════════════════════════════════════════════════

@pl.vector_function
def vf_zero_2d(tile, n_rows, n_cols, n_stride):
    """Zero a [n_rows, n_cols] FP32 tile (行 stride == n_cols)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    zero = vf.full(0.0, preg, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        for r in pl.range(0, n_regs):
            vf.store_align(tile + m * n_stride + r * LANES_FP32, zero, preg)


@pl.vector_function
def vf_zero_1d(tile, n_cols):
    """Zero a [1, n_cols] FP32 tile."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    zero = vf.full(0.0, preg, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for r in pl.range(0, n_regs):
        vf.store_align(tile + r * LANES_FP32, zero, preg)


@pl.vector_function
def vf_grad_value_accum(
    go_f32,            # [TILE_BS_VEC, H_TILE] FP32  单 head 的 grad_output
    gate_f32,          # [TILE_BS_VEC, 64]      FP32  gate (每行一个标量, lane 0)
    gv_acc,            # [TILE_BS_VEC, H_TILE] FP32 in/out  grad_value 累加器
    n_rows, n_cols, n_stride,
):
    """Step7a^{-1}.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        gate_reg = vf.load_align(gate_f32, m * SCORE_COLS)
        gate_b = vf.full(gate_reg, preg)
        for r in pl.range(0, n_regs):
            off = m * n_stride + r * LANES_FP32
            g = vf.load_align(go_f32, off)
            a = vf.load_align(gv_acc, off)
            prod = vf.mul(g, gate_b, preg)
            res = vf.add(a, prod, preg)
            vf.store_align(gv_acc + off, res, preg)


@pl.vector_function
def vf_grad_gate_accum(
    go_f32,            # [TILE_BS_VEC, H_TILE] FP32  单 head 的 grad_output
    val_f32,           # [TILE_BS_VEC, H_TILE] FP32  value (全 head 共享)
    gg_acc,            # [TILE_BS_VEC, 64] FP32 in/out  grad_gate 累加器
    n_rows, n_cols, n_stride,
):
    """Step7b^{-1}.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        gg = vf.load_align(gg_acc, m * SCORE_COLS)
        for r in pl.range(0, n_regs):
            off = m * n_stride + r * LANES_FP32
            g = vf.load_align(go_f32, off)
            v = vf.load_align(val_f32, off)
            prod = vf.mul(g, v, preg)
            part = vf.reduce_sum(prod, preg, merge_mode=pl.MergeMode.ZEROING)
            gg = vf.add(gg, part, preg)
        vf.store_align(gg_acc + m * SCORE_COLS, gg, preg)


@pl.vector_function
def vf_gate_bw(
    gg_f32,            # [TILE_BS_VEC, 64] FP32  grad_gate (每行一个标量)
    score_f32,         # [TILE_BS_VEC, 64] FP32  score (每行一个标量)
    gate_f32,          # [TILE_BS_VEC, 64] FP32  gate g (每行一个标量)
    gs_out,            # [TILE_BS_VEC, 64] FP32 输出  grad_score
    n_rows,
    clamp_value,
):
    """Step5^{-1}: signed_sqrt_gate backward.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    clamp_reg = vf.full(clamp_value, preg, dtype=pl.DT_FP32)
    eps_reg = vf.full(GATE_EPS, preg, dtype=pl.DT_FP32)
    two_reg = vf.full(2.0, preg, dtype=pl.DT_FP32)
    zero_reg = vf.full(0.0, preg, dtype=pl.DT_FP32)
    one_reg = vf.full(1.0, preg, dtype=pl.DT_FP32)

    for m in pl.range(0, n_rows):
        gg = vf.load_align(gg_f32, m * SCORE_COLS)
        gg_b = vf.full(gg, preg)
        sc = vf.load_align(score_f32, m * SCORE_COLS)
        sc_b = vf.full(sc, preg)
        gt = vf.load_align(gate_f32, m * SCORE_COLS)
        gt_b = vf.full(gt, preg)
        g_sq = vf.mul(gt_b, gt_b, preg)
        sig_grad = vf.sub(gt_b, g_sq, preg)
        abs_s = vf.abs(sc_b, preg)
        mask_gt = vf.gt(abs_s, clamp_reg, preg)
        mask = vf.select(one_reg, zero_reg, mask_gt)
        clamped = vf.max(abs_s, clamp_reg, preg)
        sqrt_abs = vf.sqrt(clamped, preg)
        denom = vf.mul(two_reg, sqrt_abs, preg)
        denom = vf.add(denom, eps_reg, preg)
        logits_grad = vf.div(mask, denom, preg)
        result = vf.mul(gg_b, sig_grad, preg)
        result = vf.mul(result, logits_grad, preg)
        vf.store_align(gs_out + m * SCORE_COLS, result, preg)


@pl.vector_function
def vf_scaled_dot(
    gs_f32,            # [TILE_BS_VEC, 64]      FP32  grad_score (每行一个标量)
    partner_f32,       # [TILE_BS_VEC, H_TILE] FP32  the "other" normed vector
    out_f32,           # [TILE_BS_VEC, H_TILE] FP32 输出  result
    n_rows, n_cols, h_value, n_stride,
):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    h_reg = vf.full(h_value, preg, dtype=pl.DT_FP32)
    sqrt_h = vf.sqrt(h_reg, preg)
    for m in pl.range(0, n_rows):
        gs = vf.load_align(gs_f32, m * SCORE_COLS)
        gs_b = vf.full(gs, preg)
        gs_scaled = vf.div(gs_b, sqrt_h, preg)
        for r in pl.range(0, n_regs):
            off = m * n_stride + r * LANES_FP32
            p = vf.load_align(partner_f32, off)
            res = vf.mul(gs_scaled, p, preg)
            vf.store_align(out_f32 + off, res, preg)


@pl.vector_function
def vf_accum_sq_acc(x_f32, acc, n_rows, n_cols, n_stride):
    """逐行把本块 Σx² 累加进 [n_rows,64] 累加器 (调用方在首块前清零)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        base = m * n_stride
        s = vf.load_align(acc, m * SCORE_COLS)
        for r in pl.range(0, n_regs):
            off = base + r * LANES_FP32
            x = vf.load_align(x_f32, off)
            sq = vf.mul(x, x, preg)
            part = vf.reduce_sum(sq, preg, merge_mode=pl.MergeMode.ZEROING)
            s = vf.add(s, part, preg)
        vf.store_align(acc + m * SCORE_COLS, s, preg)


@pl.vector_function
def vf_finalize_inv_rms(rms_acc, n_rows, h_value, eps):
    """把 [n_rows,64] 的 Σx² 收尾成 inv_rms = 1/sqrt(Σ/H + eps)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    h_reg = vf.full(h_value, preg, dtype=pl.DT_FP32)
    eps_reg = vf.full(eps, preg, dtype=pl.DT_FP32)
    one_reg = vf.full(1.0, preg, dtype=pl.DT_FP32)
    for m in pl.range(0, n_rows):
        acc = vf.load_align(rms_acc, m * SCORE_COLS)
        mean = vf.div(acc, h_reg, preg)
        mean_eps = vf.add(mean, eps_reg, preg)
        sqrt_v = vf.sqrt(mean_eps, preg)
        inv = vf.div(one_reg, sqrt_v, preg)
        vf.store_align(rms_acc + m * SCORE_COLS, inv, preg)


# ── rms_norm_backward (3-pass, 整 H 单 tile 内完成归约) ──
@pl.vector_function
def vf_compute_inv_rms(
    x_f32,              # [TILE_BS_VEC, H_TILE] FP32  x (key 或 hidden)
    rms_out,            # [TILE_BS_VEC, 64] FP32 输出  inv_rms = 1/sqrt(mean(x²)+eps)
    n_rows, n_cols,
    h_value, eps,
):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    h_reg = vf.full(h_value, preg, dtype=pl.DT_FP32)
    eps_reg = vf.full(eps, preg, dtype=pl.DT_FP32)
    one_reg = vf.full(1.0, preg, dtype=pl.DT_FP32)
    for m in pl.range(0, n_rows):
        acc = vf.full(0.0, preg, dtype=pl.DT_FP32)
        for r in pl.range(0, n_regs):
            off = m * n_cols + r * LANES_FP32
            x = vf.load_align(x_f32, off)
            sq = vf.mul(x, x, preg)
            part = vf.reduce_sum(sq, preg, merge_mode=pl.MergeMode.ZEROING)
            acc = vf.add(acc, part, preg)
        mean = vf.div(acc, h_reg, preg)
        mean_eps = vf.add(mean, eps_reg, preg)
        sqrt_v = vf.sqrt(mean_eps, preg)
        inv_rms = vf.div(one_reg, sqrt_v, preg)
        vf.store_align(rms_out + m * SCORE_COLS, inv_rms, preg)


@pl.vector_function
def vf_rmsnorm_fwd(x_f32, gam_f32, rms_f32, out_f32, n_rows, n_cols, n_stride):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        rms = vf.load_align(rms_f32, m * SCORE_COLS)
        rms_b = vf.full(rms, preg)
        for r in pl.range(0, n_regs):
            off = m * n_stride + r * LANES_FP32
            x = vf.load_align(x_f32, off)
            gam = vf.load_align(gam_f32, r * LANES_FP32)
            normed = vf.mul(x, rms_b, preg)
            out = vf.mul(normed, gam, preg)
            vf.store_align(out_f32 + off, out, preg)


@pl.vector_function
def vf_rmsbw_rmean(
    gx_f32,            # [TILE_BS_VEC, H_TILE] FP32  grad_xhat (= grad_n)
    x_f32,             # [TILE_BS_VEC, H_TILE] FP32  x
    gam_f32,           # [1, H_TILE] FP32  gamma
    rms_f32,           # [TILE_BS_VEC, 64] FP32  每行 inv_rms
    rmean_acc,         # [TILE_BS_VEC, 64] FP32 in/out  rmean 累加器
    gg_acc,            # [1, H_TILE] FP32 in/out  grad_gamma 分块累加
    n_rows, n_cols, n_stride,
):
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        # 下一行的 gg 读依赖本行的 gg 写 (同一地址), 需显式 VST->VLD 屏障
        vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
        rms = vf.load_align(rms_f32, m * SCORE_COLS)
        rms_b = vf.full(rms, preg)
        rmean = vf.load_align(rmean_acc, m * SCORE_COLS)
        for r in pl.range(0, n_regs):
            off = m * n_stride + r * LANES_FP32
            x = vf.load_align(x_f32, off)
            n_reg = vf.mul(x, rms_b, preg)
            gx = vf.load_align(gx_f32, off)
            gam = vf.load_align(gam_f32, r * LANES_FP32)
            grad_n = vf.mul(gx, gam, preg)
            dn = vf.mul(grad_n, n_reg, preg)
            part = vf.reduce_sum(dn, preg, merge_mode=pl.MergeMode.ZEROING)
            rmean = vf.add(rmean, part, preg)
            dg = vf.mul(gx, n_reg, preg)
            prev_gg = vf.load_align(gg_acc, r * LANES_FP32)
            new_gg = vf.add(prev_gg, dg, preg)
            vf.store_align(gg_acc + r * LANES_FP32, new_gg, preg)
        vf.store_align(rmean_acc + m * SCORE_COLS, rmean, preg)


@pl.vector_function
def vf_rmsbw_rmean_finalize(rmean_acc, n_rows, h_value):
    """Finalize rmean by dividing the FP32 sum by the exact integer H.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    h_reg = vf.full(h_value, preg, dtype=pl.DT_FP32)
    for m in pl.range(0, n_rows):
        val = vf.load_align(rmean_acc, m * SCORE_COLS)
        val = vf.div(val, h_reg, preg)
        vf.store_align(rmean_acc + m * SCORE_COLS, val, preg)


@pl.vector_function
def vf_rmsbw_gradx(
    gx_f32,            # [TILE_BS_VEC, H_TILE] FP32  grad_xhat
    x_f32,             # [TILE_BS_VEC, H_TILE] FP32  x
    gam_f32,           # [1, H_TILE] FP32  gamma
    rms_f32,           # [TILE_BS_VEC, 64] FP32  inv_rms (来自正向 cache)
    rmean_f32,         # [TILE_BS_VEC, 64] FP32  rmean (均值)
    gx_out_f32,        # [TILE_BS_VEC, H_TILE] FP32 输出  grad_x
    n_rows, n_cols, n_stride,
):
    """rms_bw Pass 3: rms_f32 stores inv_rms (1/rms).
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    n_regs = (n_cols + LANES_FP32 - 1) // LANES_FP32
    for m in pl.range(0, n_rows):
        rms = vf.load_align(rms_f32, m * SCORE_COLS)
        rms_b = vf.full(rms, preg)
        rmean = vf.load_align(rmean_f32, m * SCORE_COLS)
        rmean_b = vf.full(rmean, preg)
        for r in pl.range(0, n_regs):
            off = m * n_stride + r * LANES_FP32
            x = vf.load_align(x_f32, off)
            n_reg = vf.mul(x, rms_b, preg)
            gx = vf.load_align(gx_f32, off)
            gam = vf.load_align(gam_f32, r * LANES_FP32)
            grad_n = vf.mul(gx, gam, preg)
            n_rmean = vf.mul(n_reg, rmean_b, preg)
            diff = vf.sub(grad_n, n_rmean, preg)
            grad_x = vf.mul(diff, rms_b, preg)
            vf.store_align(gx_out_f32 + off, grad_x, preg)


def _gate_bw_store(gg32, gate32, score32_grp, gs32_grp,
                   scores, gscore_ws, bs_off, mh, valid_bsv, clamp_value):
    """load score -> gate_bw -> store grad_score; 复用调用方已驻留的 grad_gate/gate tile."""
    pa_score32 = score32_grp.current()
    pl.set_validshape(pa_score32, [valid_bsv, SCORE_COLS])
    pl.load(pa_score32, scores, [bs_off, mh, 0], order=[0, 2])
    pa_gs32 = gs32_grp.current()
    pl.set_validshape(pa_gs32, [valid_bsv, SCORE_COLS])
    vf_gate_bw(gg32, pa_score32, gate32, pa_gs32, valid_bsv, clamp_value)
    pl.store(gscore_ws, pa_gs32, [bs_off, mh, 0], order=[0, 2])


# ═══════════════════════════════════════════════════════════════════
# Layer D: engram_backward_kernel
# ═══════════════════════════════════════════════════════════════════

@pl.jit(auto_mutex=True, tiling_key=EngramTilingKey)
def engram_backward_kernel(
    grad_output: pl.Tensor[[pl.DYNAMIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    hidden_states: pl.Tensor[[pl.DYNAMIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    embeddings: pl.Tensor[[pl.DYNAMIC, pl.STATIC], pl.DT_BF16],
    key_gamma: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_BF16],
    query_gamma: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_BF16],
    scores: pl.Tensor[[pl.DYNAMIC, pl.STATIC, SCORE_COLS], pl.DT_FP32],
    gates: pl.Tensor[[pl.DYNAMIC, pl.STATIC, SCORE_COLS], pl.DT_FP32],
    keys: pl.Tensor[[pl.DYNAMIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    value: pl.Tensor[[pl.DYNAMIC, pl.STATIC], pl.DT_BF16],
    value_proj_weights: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_BF16],          # [De, H]
    key_proj_weights: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_BF16], # [m_h, De, H]
    grad_value_ws: pl.Tensor[[pl.DYNAMIC, pl.STATIC], pl.DT_BF16],
    grad_key_ws: pl.Tensor[[pl.STATIC, pl.DYNAMIC, pl.STATIC], pl.DT_BF16],
    gscore_ws: pl.Tensor[[pl.DYNAMIC, pl.STATIC, SCORE_COLS], pl.DT_FP32],
    grad_qgamma_acc: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32],
    grad_kgamma_acc: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_FP32],
    grad_emb_acc: pl.Tensor[[pl.DYNAMIC, pl.STATIC], pl.DT_FP32],
    grad_hidden_states: pl.Tensor[[pl.DYNAMIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    grad_key_proj_weights: pl.Tensor[[pl.STATIC, pl.STATIC, pl.STATIC], pl.DT_BF16],
    grad_value_proj_weights: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_BF16],
    # attrs (runtime scalars, aligned with the pypto tensor-version API)
    clamp_value: pl.DT_FP32,
    eps: pl.DT_FP32,
):
    """Single kernel: vector section (produces grad_value_ws/grad_key_ws +
    grad_hidden + grad_γ) then cube section (consumes ws, produces grad_emb +
    grad_W). BF16 activation inputs are cast once at the computation boundary;
    grad_value_ws and grad_key_ws feed legal FP32 Cube paths directly.
    Final output stores are low precision.
    """
    bs = grad_output.shape[0]
    m_h = grad_output.shape[1]  # STATIC (compile-time constant)
    h = grad_output.shape[2]    # STATIC (compile-time constant)
    de = embeddings.shape[1]    # STATIC (compile-time constant)

    # H 由静态 shape 签名绑定；Phase A/B 地址为固定常量。
    h_chunk = h
    if HMode == 1:
        h_chunk = H_CHUNK
    tile_bs_vec = _BWD_B_ELEMS // h_chunk
    tile_bs_vec = _BWD_B_CAP if tile_bs_vec > _BWD_B_CAP else tile_bs_vec
    tile_bs_vec = 1 if tile_bs_vec < 1 else tile_bs_vec
    tile_bs_vec_a = _BWD_A_ELEMS // h_chunk
    tile_bs_vec_a = _BWD_A_CAP if tile_bs_vec_a > _BWD_A_CAP else tile_bs_vec_a
    tile_bs_vec_a = 1 if tile_bs_vec_a < 1 else tile_bs_vec_a
    h_tile = h_chunk

    v_tile = V_TILE_BY_BSMODE[BSMode]
    n_kh = (h + TILE_K - 1) // TILE_K  # K=H slice count (Nest1 reduces over H)
    n_kbs = (bs + TILE_K - 1) // TILE_K  # K=BS slice count (Nest2/3 reduce over BS)
    n_de = (de + TILE_N - 1) // TILE_N      # De output tile count (STATIC De)
    n_h_tiles = (h + TILE_N - 1) // TILE_N  # H output tile count (Nest2/3 N=H)
    n_bs_tiles = (bs + TILE_N - 1) // TILE_N  # cube BS output tile count (Nest1 M=BS)
    n_bs_vec_tiles = (bs + v_tile - 1) // v_tile  # vector worker tile count (>=NUM_VEC_WORKERS fills workers)
    num_cores = pl.get_block_num()
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    sub_idx = pl.get_subblock_idx()         # 0 or 1 within this AI Core
    total_subblocks = num_cores * NUM_SUBCORES
    worker_id = core_id * NUM_SUBCORES + sub_idx   # global vector-subblock index
    iters_per_core = (n_bs_tiles + num_cores - 1) // num_cores      # per-core BS-tile iterations (cube)
    iters_per_subblock = (n_bs_vec_tiles + total_subblocks - 1) // total_subblocks  # per-worker

    # ═══════════════════════════════════════════════════════════════
    # VECTOR SECTION (runs first; produces grad_value_ws / grad_key_ws)
    # ═══════════════════════════════════════════════════════════════
    tt_mv16 = pl.TileType(shape=[tile_bs_vec, h_tile], dtype=pl.DT_BF16,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_mv32 = pl.TileType(shape=[tile_bs_vec, h_tile], dtype=pl.DT_FP32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_score32 = pl.TileType(shape=[tile_bs_vec, SCORE_COLS], dtype=pl.DT_FP32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_gamma16 = pl.TileType(shape=[1, h_tile], dtype=pl.DT_BF16,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_gamma32 = pl.TileType(shape=[1, h_tile], dtype=pl.DT_FP32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])

    # (A) group -- addresses are fixed slot constants.
    gout32_grp = pl.make_tile_group(
        type=tt_mv32,
        addrs=VA_BWD_B_GOUT32,
        mutex_ids=[1])
    ptnr16_grp = pl.make_tile_group(
        type=tt_mv16,
        addrs=VA_BWD_B_PTNR16,
        mutex_ids=[17])   # 与 gn32 共槽 (B1)
    ptnr32_grp = pl.make_tile_group(
        type=tt_mv32,
        addrs=VA_BWD_B_PTNR32,
        mutex_ids=[3])
    gn32_grp = pl.make_tile_group(
        type=tt_mv32,
        addrs=VA_BWD_B_GN32,
        mutex_ids=[17])
    gbuf16_grp = pl.make_tile_group(
        type=tt_mv16,
        addrs=VA_BWD_B_GBUF16,
        mutex_ids=[4])
    # (B) group -- [rows,64]/[1,H] fixed slot constants.
    gscore_grp = pl.make_tile_group(
        type=tt_score32,
        addrs=VA_BWD_B_GSCORE32,
        mutex_ids=[10])
    rsq_grp = pl.make_tile_group(
        type=tt_score32,
        addrs=VA_BWD_B_RSQ32,
        mutex_ids=[11])
    rinv_grp = pl.make_tile_group(
        type=tt_score32,
        addrs=VA_BWD_B_RINV32,
        mutex_ids=[12])
    rmean_grp = pl.make_tile_group(
        type=tt_score32,
        addrs=VA_BWD_B_RMEAN32,
        mutex_ids=[13])
    rmeanq_grp = pl.make_tile_group(
        type=tt_score32,
        addrs=VA_BWD_B_RMEANQ32,
        mutex_ids=[6])
    gamma16_grp = pl.make_tile_group(
        type=tt_gamma16,
        addrs=VA_BWD_B_GAMMA16,
        mutex_ids=[17])   # 与 gn32 共槽 (B2)
    gamma32_grp = pl.make_tile_group(
        type=tt_gamma32,
        addrs=VA_BWD_B_GAMMA32,
        mutex_ids=[15])
    gamma32_k_grp = pl.make_tile_group(
        type=tt_gamma32,
        addrs=VA_BWD_B_GAMMA32_K,
        mutex_ids=[21])
    ggamq_grp = pl.make_tile_group(
        type=tt_gamma32,
        addrs=VA_BWD_B_GGAMQ32,
        mutex_ids=[16])
    ggamk_grp = pl.make_tile_group(
        type=tt_gamma32,
        addrs=VA_BWD_B_GGAMK32,
        mutex_ids=[18])
    ggamq_acc_grp = pl.make_tile_group(
        type=tt_gamma32,
        addrs=VA_BWD_B_GGAMQ_ACC32,
        mutex_ids=[15])   # 与 gamma32 共槽 (B4)
    xcache_grp = pl.make_tile_group(
        type=tt_mv32,
        addrs=VA_BWD_B_XCACHE32,
        mutex_ids=[4])

    tt_pa16 = pl.TileType(shape=[tile_bs_vec_a, h_tile], dtype=pl.DT_BF16,
                          target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_pa32 = pl.TileType(shape=[tile_bs_vec_a, h_tile], dtype=pl.DT_FP32,
                          target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_pa_sc = pl.TileType(shape=[tile_bs_vec_a, SCORE_COLS], dtype=pl.DT_FP32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    pa_go16_grp = pl.make_tile_group(
        type=tt_pa16,
        addrs=VA_BWD_A_PA_GO16,
        mutex_ids=[22])
    pa_go32_grp = pl.make_tile_group(
        type=tt_pa32,
        addrs=VA_BWD_A_PA_GO32,
        mutex_ids=[23])
    pa_val32_grp = pl.make_tile_group(
        type=tt_pa32,
        addrs=VA_BWD_A_PA_VAL32,
        mutex_ids=[28])
    pa_gv32_grp = pl.make_tile_group(
        type=tt_pa32,
        addrs=VA_BWD_A_PA_GV32,
        mutex_ids=[24])
    pa_gv16_grp = pl.make_tile_group(
        type=tt_pa16,
        addrs=VA_BWD_A_PA_GV16,
        mutex_ids=[25])
    pa_gate32_grp = pl.make_tile_group(
        type=tt_pa_sc,
        addrs=VA_BWD_A_PA_GATE32,
        mutex_ids=[26])
    pa_score32_grp = pl.make_tile_group(
        type=tt_pa_sc,
        addrs=VA_BWD_A_PA_SCORE32,
        mutex_ids=[29])
    pa_gg32_grp = pl.make_tile_group(
        type=tt_pa_sc,
        addrs=VA_BWD_A_PA_GG32,
        mutex_ids=[30])
    pa_gs32_grp = pl.make_tile_group(
        type=tt_pa_sc,
        addrs=VA_BWD_A_PA_GS32,
        mutex_ids=[31])

    with pl.section_vector():
        # ── Phase A waves (wave-major row ownership) ──
        wave_span = num_cores * TILE_N
        n_waves = (bs + wave_span - 1) // wave_span
        share_w = wave_span // total_subblocks
        for wave_idx in pl.range(0, n_waves):
            row_base = wave_idx * wave_span + worker_id * share_w
            my_rows = pl.min(share_w, bs - row_base)
            if my_rows > 0:
                for bs_start in pl.range(0, my_rows, tile_bs_vec_a):
                    valid_bsv = pl.min(tile_bs_vec_a, my_rows - bs_start)
                    bs_off = row_base + bs_start
                    # ── H 循环: grad_value 块内按 head 累加; grad_gate 分块累加进 gscore_ws ──
                    for h_off in pl.range(0, h, h_chunk):
                        cols = pl.min(h_chunk, h - h_off)
                        pa_go16 = pa_go16_grp.current()
                        pl.set_validshape(pa_go16, [valid_bsv, cols])
                        pl.load(pa_go16, value, [bs_off, h_off])
                        pa_val32 = pa_val32_grp.current()
                        pl.set_validshape(pa_val32, [valid_bsv, cols])
                        pl.cast(pa_val32, pa_go16, mode=pl.RoundMode.CAST_NONE)

                        gv = pa_gv32_grp.current()
                        pl.set_validshape(gv, [valid_bsv, cols])
                        vf_zero_2d(gv, valid_bsv, cols, h_chunk)
                        for mh in pl.range(0, m_h):
                            pa_go16 = pa_go16_grp.current()
                            pl.set_validshape(pa_go16, [valid_bsv, cols])
                            pl.load(pa_go16, grad_output,
                                    [bs_off, mh, h_off], order=[0, 2])
                            pa_go32 = pa_go32_grp.current()
                            pl.set_validshape(pa_go32, [valid_bsv, cols])
                            pl.cast(pa_go32, pa_go16, mode=pl.RoundMode.CAST_NONE)
                            pa_gate32 = pa_gate32_grp.current()
                            pl.set_validshape(pa_gate32, [valid_bsv, SCORE_COLS])
                            pl.load(pa_gate32, gates, [bs_off, mh, 0], order=[0, 2])
                            vf_grad_value_accum(pa_go32, pa_gate32, gv, valid_bsv, cols, h_chunk)

                            # grad_gate: 单块 (H<=H_FULL_MAX) 直接在本迭代转 grad_score,
                            # 省掉 gg 的 GM 往返与 gates 重载; 分块时部分和先落 gscore_ws
                            pa_gg32 = pa_gg32_grp.current()
                            pl.set_validshape(pa_gg32, [valid_bsv, SCORE_COLS])
                            vf_zero_2d(pa_gg32, valid_bsv, SCORE_COLS, SCORE_COLS)
                            vf_grad_gate_accum(pa_go32, pa_val32, pa_gg32,
                                               valid_bsv, cols, h_chunk)
                            if HMode == 0:
                                _gate_bw_store(pa_gg32, pa_gate32, pa_score32_grp,
                                               pa_gs32_grp, scores, gscore_ws,
                                               bs_off, mh, valid_bsv, clamp_value)
                            elif h_off == 0:
                                pl.store(gscore_ws, pa_gg32, [bs_off, mh, 0], order=[0, 2])
                            else:
                                pl.store(gscore_ws, pa_gg32, [bs_off, mh, 0], order=[0, 2],
                                         atomic=pl.AtomicType.AtomicAdd)

                        pa_gv16 = pa_gv16_grp.current()
                        pl.set_validshape(pa_gv16, [valid_bsv, cols])
                        pl.cast(pa_gv16, gv, mode=pl.RoundMode.CAST_ROUND)  # FP32 -> BF16
                        pl.store(grad_value_ws, pa_gv16, [bs_off, h_off])

                    # ── grad_gate -> grad_score (gate_bw): 仅分块路径需要 (单块已在上方融合) ──
                    if HMode != 0:
                        for mh in pl.range(0, m_h):
                            pa_gg32 = pa_gg32_grp.current()
                            pl.set_validshape(pa_gg32, [valid_bsv, SCORE_COLS])
                            pl.load(pa_gg32, gscore_ws, [bs_off, mh, 0], order=[0, 2])
                            pa_gate32 = pa_gate32_grp.current()
                            pl.set_validshape(pa_gate32, [valid_bsv, SCORE_COLS])
                            pl.load(pa_gate32, gates, [bs_off, mh, 0], order=[0, 2])
                            _gate_bw_store(pa_gg32, pa_gate32, pa_score32_grp,
                                           pa_gs32_grp, scores, gscore_ws,
                                           bs_off, mh, valid_bsv, clamp_value)

            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            if wave_idx >= 2:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE3,
                    event_id=EVENT_GV_ACK_BASE + (wave_idx % 2),
                    sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE3,
                event_id=EVENT_GV_WAVE_BASE + (wave_idx % 2),
                sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

        # ===== Phase B fused pass: gscore_ws → KEY + QUERY in ONE loop =====
        for mh in pl.range(0, m_h):
            for tile_idx in pl.range(0, iters_per_subblock):
                bsi = worker_id + tile_idx * total_subblocks
                if bsi < n_bs_vec_tiles:
                    row_off = bsi * v_tile
                    bs_tile_rows = pl.min(v_tile, bs - row_off)
                    # 单块: gamma 与 γ 累加器、keys/hidden 句柄每 (mh,tile) 预置一次,
                    # 跨全部 bs 段复用; 分块时改在 Pass2/Pass3 内按 H 块加载/累加
                    gamma16 = gamma16_grp.current()
                    gamma32 = gamma32_grp.current()
                    gamma32_k = gamma32_k_grp.current()
                    ggam_k = ggamk_grp.current()
                    ggam_q = ggamq_grp.current()
                    if HMode == 0:
                        pl.set_validshape(gamma16, [1, h])
                        pl.load(gamma16, query_gamma, [mh, 0])
                        pl.set_validshape(gamma32, [1, h])
                        pl.cast(gamma32, gamma16, mode=pl.RoundMode.CAST_NONE)
                        pl.load(gamma16, key_gamma, [mh, 0])
                        pl.set_validshape(gamma32_k, [1, h])
                        pl.cast(gamma32_k, gamma16, mode=pl.RoundMode.CAST_NONE)
                        pl.set_validshape(ggam_k, [1, h])
                        vf_zero_1d(ggam_k, h)
                        pl.set_validshape(ggam_q, [1, h])
                        vf_zero_1d(ggam_q, h)
                    keys32 = ptnr32_grp.current()
                    hidden32 = xcache_grp.current()
                    for bs_start in pl.range(0, bs_tile_rows, tile_bs_vec):
                        valid_bsv = pl.min(tile_bs_vec, bs_tile_rows - bs_start)
                        bs_off = row_off + bs_start
                        gslot = worker_id
                        # ── grad_score loaded ONCE, shared by both chains ──
                        gs = gscore_grp.current()
                        pl.set_validshape(gs, [valid_bsv, SCORE_COLS])
                        pl.load(gs, gscore_ws, [bs_off, mh, 0], order=[0, 2])
                        rms = rinv_grp.current()
                        pl.set_validshape(rms, [valid_bsv, SCORE_COLS])
                        partner_sq = rsq_grp.current()
                        pl.set_validshape(partner_sq, [valid_bsv, SCORE_COLS])
                        vf_zero_2d(rms, valid_bsv, SCORE_COLS, SCORE_COLS)
                        vf_zero_2d(partner_sq, valid_bsv, SCORE_COLS, SCORE_COLS)

                        # ── Pass 1: Σx² 跨 H 块累加 -> inv_rms ──
                        for h_off in pl.range(0, h, h_chunk):
                            cols = pl.min(h_chunk, h - h_off)
                            ptnr16 = ptnr16_grp.current()
                            pl.set_validshape(ptnr16, [valid_bsv, cols])
                            pl.load(ptnr16, keys, [bs_off, mh, h_off], order=[0, 2])
                            keys32 = ptnr32_grp.current()
                            pl.set_validshape(keys32, [valid_bsv, cols])
                            pl.cast(keys32, ptnr16, mode=pl.RoundMode.CAST_NONE)
                            vf_accum_sq_acc(keys32, rms, valid_bsv, cols, h_chunk)
                            pl.load(ptnr16, hidden_states,
                                    [bs_off, mh, h_off], order=[0, 2])
                            hidden32 = xcache_grp.current()
                            pl.set_validshape(hidden32, [valid_bsv, cols])
                            pl.cast(hidden32, ptnr16, mode=pl.RoundMode.CAST_NONE)
                            vf_accum_sq_acc(hidden32, partner_sq, valid_bsv, cols, h_chunk)
                        vf_finalize_inv_rms(rms, valid_bsv, h, eps)
                        vf_finalize_inv_rms(partner_sq, valid_bsv, h, eps)

                        # ── Pass 2: rmean + γ 梯度 (γ 首块直写, 后续原子累加) ──
                        rmean_k = rmean_grp.current()
                        pl.set_validshape(rmean_k, [valid_bsv, SCORE_COLS])
                        vf_zero_2d(rmean_k, valid_bsv, SCORE_COLS, SCORE_COLS)
                        rmean_q = rmeanq_grp.current()
                        pl.set_validshape(rmean_q, [valid_bsv, SCORE_COLS])
                        vf_zero_2d(rmean_q, valid_bsv, SCORE_COLS, SCORE_COLS)
                        for h_off in pl.range(0, h, h_chunk):
                            cols = pl.min(h_chunk, h - h_off)
                            # 单块: keys/hidden 复用 Pass1 驻留结果, gamma 复用预载, 不重载
                            if HMode != 0:
                                ptnr16 = ptnr16_grp.current()
                                pl.set_validshape(ptnr16, [valid_bsv, cols])
                                pl.load(ptnr16, keys, [bs_off, mh, h_off], order=[0, 2])
                                keys32 = ptnr32_grp.current()
                                pl.set_validshape(keys32, [valid_bsv, cols])
                                pl.cast(keys32, ptnr16, mode=pl.RoundMode.CAST_NONE)
                                pl.load(ptnr16, hidden_states,
                                        [bs_off, mh, h_off], order=[0, 2])
                                hidden32 = xcache_grp.current()
                                pl.set_validshape(hidden32, [valid_bsv, cols])
                                pl.cast(hidden32, ptnr16, mode=pl.RoundMode.CAST_NONE)
                                gamma16 = gamma16_grp.current()
                                pl.set_validshape(gamma16, [1, cols])
                                gamma32 = gamma32_grp.current()
                                pl.set_validshape(gamma32, [1, cols])
                                pl.load(gamma16, query_gamma, [mh, h_off])
                                pl.cast(gamma32, gamma16, mode=pl.RoundMode.CAST_NONE)
                                gamma32_k = gamma32_k_grp.current()
                                pl.set_validshape(gamma32_k, [1, cols])
                                pl.load(gamma16, key_gamma, [mh, h_off])
                                pl.cast(gamma32_k, gamma16, mode=pl.RoundMode.CAST_NONE)

                            gx_k = gn32_grp.current()
                            pl.set_validshape(gx_k, [valid_bsv, cols])
                            vf_rmsnorm_fwd(hidden32, gamma32, partner_sq, gx_k,
                                           valid_bsv, cols, h_chunk)
                            vf_scaled_dot(gs, gx_k, gx_k, valid_bsv, cols, h, h_chunk)
                            ggam_k = ggamk_grp.current()
                            if HMode != 0:
                                pl.set_validshape(ggam_k, [1, cols])
                                vf_zero_1d(ggam_k, h_chunk)
                            vf_rmsbw_rmean(gx_k, keys32, gamma32_k, rms, rmean_k,
                                           ggam_k, valid_bsv, cols, h_chunk)
                            gx_q = gout32_grp.current()
                            pl.set_validshape(gx_q, [valid_bsv, cols])
                            vf_rmsnorm_fwd(keys32, gamma32_k, rms, gx_q,
                                           valid_bsv, cols, h_chunk)
                            vf_scaled_dot(gs, gx_q, gx_q, valid_bsv, cols, h, h_chunk)
                            ggam_q = ggamq_grp.current()
                            if HMode != 0:
                                pl.set_validshape(ggam_q, [1, cols])
                                vf_zero_1d(ggam_q, h_chunk)
                            vf_rmsbw_rmean(gx_q, hidden32, gamma32, partner_sq,
                                           rmean_q, ggam_q, valid_bsv, cols, h_chunk)
                            if HMode != 0:
                                # 满宽 (h_chunk) 存取: γ 累加器 H 维已按 1024 补齐, 尾列零填充
                                pl.set_validshape(ggam_q, [1, h_chunk])
                                pl.set_validshape(ggam_k, [1, h_chunk])
                                if bsi == worker_id and bs_start == 0:
                                    pl.store(grad_qgamma_acc, ggam_q,
                                             [gslot, mh, h_off], order=[1, 2])
                                    pl.store(grad_kgamma_acc, ggam_k,
                                             [gslot, mh, h_off], order=[1, 2])
                                else:
                                    pl.store(grad_qgamma_acc, ggam_q,
                                             [gslot, mh, h_off], order=[1, 2],
                                             atomic=pl.AtomicType.AtomicAdd)
                                    pl.store(grad_kgamma_acc, ggam_k,
                                             [gslot, mh, h_off], order=[1, 2],
                                             atomic=pl.AtomicType.AtomicAdd)
                        vf_rmsbw_rmean_finalize(rmean_k, valid_bsv, h)
                        vf_rmsbw_rmean_finalize(rmean_q, valid_bsv, h)

                        # ── Pass 3: grad_x 按块计算并落盘 ──
                        for h_off in pl.range(0, h, h_chunk):
                            cols = pl.min(h_chunk, h - h_off)
                            # 单块: 继续复用 Pass1/预载驻留的 keys/hidden/gamma
                            if HMode != 0:
                                ptnr16 = ptnr16_grp.current()
                                pl.set_validshape(ptnr16, [valid_bsv, cols])
                                pl.load(ptnr16, keys, [bs_off, mh, h_off], order=[0, 2])
                                keys32 = ptnr32_grp.current()
                                pl.set_validshape(keys32, [valid_bsv, cols])
                                pl.cast(keys32, ptnr16, mode=pl.RoundMode.CAST_NONE)
                                pl.load(ptnr16, hidden_states,
                                        [bs_off, mh, h_off], order=[0, 2])
                                hidden32 = xcache_grp.current()
                                pl.set_validshape(hidden32, [valid_bsv, cols])
                                pl.cast(hidden32, ptnr16, mode=pl.RoundMode.CAST_NONE)
                                gamma16 = gamma16_grp.current()
                                pl.set_validshape(gamma16, [1, cols])
                                gamma32 = gamma32_grp.current()
                                pl.set_validshape(gamma32, [1, cols])
                                pl.load(gamma16, query_gamma, [mh, h_off])
                                pl.cast(gamma32, gamma16, mode=pl.RoundMode.CAST_NONE)
                                gamma32_k = gamma32_k_grp.current()
                                pl.set_validshape(gamma32_k, [1, cols])
                                pl.load(gamma16, key_gamma, [mh, h_off])
                                pl.cast(gamma32_k, gamma16, mode=pl.RoundMode.CAST_NONE)

                            # current() 不推进游标: 单块时 gx_k/gx_q 复用 Pass 2 驻留
                            # 结果, 不重算 rmsnorm/scaled_dot; 分块时整 H 的 gx 放不进
                            # UB, 必须按块重算 (HMode != 0 分支).
                            gx_k = gn32_grp.current()
                            pl.set_validshape(gx_k, [valid_bsv, cols])
                            if HMode != 0:
                                vf_rmsnorm_fwd(hidden32, gamma32, partner_sq, gx_k,
                                               valid_bsv, cols, h_chunk)
                                vf_scaled_dot(gs, gx_k, gx_k, valid_bsv, cols, h, h_chunk)
                            vf_rmsbw_gradx(gx_k, keys32, gamma32_k, rms, rmean_k,
                                           gx_k, valid_bsv, cols, h_chunk)
                            gx_q = gout32_grp.current()
                            pl.set_validshape(gx_q, [valid_bsv, cols])
                            if HMode != 0:
                                vf_rmsnorm_fwd(keys32, gamma32_k, rms, gx_q,
                                               valid_bsv, cols, h_chunk)
                                vf_scaled_dot(gs, gx_q, gx_q, valid_bsv, cols, h, h_chunk)
                            vf_rmsbw_gradx(gx_q, hidden32, gamma32, partner_sq,
                                           rmean_q, gx_q, valid_bsv, cols, h_chunk)
                            gh16 = gbuf16_grp.current()
                            pl.set_validshape(gh16, [valid_bsv, cols])
                            pl.cast(gh16, gx_q, mode=pl.RoundMode.CAST_ROUND)
                            pl.store(grad_hidden_states, gh16,
                                     [bs_off, mh, h_off], order=[0, 2])
                            gk16 = gbuf16_grp.current()
                            pl.set_validshape(gk16, [valid_bsv, cols])
                            pl.cast(gk16, gx_k, mode=pl.RoundMode.CAST_ROUND)
                            pl.store(grad_key_ws, gk16,
                                     [mh, bs_off, h_off], order=[1, 2])

                    # 单块: UB 跨 bs 段累加完成, 每 (mh, tile) 每张量一次 RMW
                    if HMode == 0:
                        gamma_acc = ggamq_acc_grp.current()
                        pl.set_validshape(gamma_acc, [1, h])
                        pl.load(gamma_acc, grad_qgamma_acc, [worker_id, mh, 0], order=[1, 2])
                        pl.add(gamma_acc, gamma_acc, ggam_q)
                        pl.store(grad_qgamma_acc, gamma_acc, [worker_id, mh, 0], order=[1, 2])
                        pl.load(gamma_acc, grad_kgamma_acc, [worker_id, mh, 0], order=[1, 2])
                        pl.add(gamma_acc, gamma_acc, ggam_k)
                        pl.store(grad_kgamma_acc, gamma_acc, [worker_id, mh, 0], order=[1, 2])

            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            if mh >= 2:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE3,
                    event_id=EVENT_GK_ACK_BASE + (mh % 2),
                    sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
            pl.system.set_cross_core(
                pipe=pl.PipeType.MTE3,
                event_id=EVENT_GK_BASE + (mh % 2),
                sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

    # ═══════════════════════════════════════════════════════════════
    # CUBE SECTION (consumes grad_value_ws / grad_key_ws; weight/emb transposed on load)
    # Cube tile: BF16 [128,128,128] (A/B/L0A/L0B BF16, L0C accumulator FP32).
    tt_a_l1 = pl.TileType(shape=[TILE_N, TILE_K], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NZ,
                            valid_shape=[-1, -1], compact=1)
    tt_b_l1 = pl.TileType(shape=[TILE_K, TILE_N], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NZ,
                            valid_shape=[-1, -1], compact=1)
    # Wide RIGHT tile: one GM->L1 load covers two adjacent 128-column outputs.
    tt_b_wide = pl.TileType(shape=[TILE_K, 2 * TILE_N], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Mat, layout=pl.NZ,
                            valid_shape=[-1, -1], compact=1)
    tt_a_l0 = pl.TileType(shape=[TILE_N, TILE_K], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Left, layout=pl.NZ,
                            valid_shape=[-1, -1], compact=1)
    tt_b_l0 = pl.TileType(shape=[TILE_K, TILE_N], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Right, layout=pl.ZN,
                            valid_shape=[-1, -1], compact=1)
    tt_acc = pl.TileType(shape=[TILE_N, TILE_N], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Acc, fractal=1024,
                            layout=pl.NZ, valid_shape=[-1, -1], compact=1)

    a_l1_grp = pl.make_tile_group(type=tt_a_l1,
                                  addrs=[LA_L1_A_BASE,
                                         LA_L1_A_BASE + LA_L1_BANK,
                                         LA_L1_A_BASE + LA_L1_SLOT_STRIDE,
                                         LA_L1_A_BASE + LA_L1_BANK + LA_L1_SLOT_STRIDE],
                                  mutex_ids=[10, 11, 27, 28])
    b_l1_grp = pl.make_tile_group(type=tt_b_l1,
                                  addrs=[LA_L1_B_BASE,
                                         LA_L1_B_BASE + LA_L1_BANK,
                                         LA_L1_B_BASE + LA_L1_SLOT_STRIDE,
                                         LA_L1_B_BASE + LA_L1_BANK + LA_L1_SLOT_STRIDE],
                                  mutex_ids=[12, 13, 29, 30])
    b_wide_grp = pl.make_tile_group(type=tt_b_wide,
                                    addrs=[LA_L1_B_WIDE, LA_L1_B_WIDE_2,
                                           LA_L1_B_WIDE_3, LA_L1_B_WIDE_4],
                                    mutex_ids=[8, 9, 20, 5])
    a_l0_grp = pl.make_tile_group(
        type=tt_a_l0, addrs=[L0A_BASE, L0A_BASE + L0_SLOT_STRIDE], mutex_ids=[14, 15])
    b_l0_grp = pl.make_tile_group(
        type=tt_b_l0, addrs=[L0B_BASE, L0B_BASE + L0_SLOT_STRIDE], mutex_ids=[16, 17])
    acc_grp = pl.make_tile_group(
        type=tt_acc,
        addrs=[L0C_BASE, L0C_BASE + L0C_SLOT_STRIDE,
               L0C_BASE + 2 * L0C_SLOT_STRIDE, L0C_BASE + 3 * L0C_SLOT_STRIDE],
        mutex_ids=[18, 21, 22, 23])

    n_h_pairs = (n_h_tiles + 1) // 2

    with pl.section_cube():
        pl.system.set_mm_layout_transform(enabled=True)
        # Number of guarded 4-slot De groups (last group may be short).
        n_de_groups = (n_de + 3) // 4
        n_oh = m_h + 1
        for oh in pl.range(0, n_oh):
            if oh > 0:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.MTE2,
                    event_id=EVENT_GK_BASE + ((oh - 1) % 2),
                    sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                pl.system.set_cross_core(
                    pipe=pl.PipeType.FIX,
                    event_id=EVENT_GK_ACK_BASE + ((oh - 1) % 2),
                    sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)

            # value: grad_value_ws @ value_proj_weights^T; key head m: grad_key_ws[m] @ key_proj_weights[m]^T
            for tile_idx in pl.range(0, iters_per_core):
                if oh == 0:
                    pl.system.wait_cross_core(
                        pipe=pl.PipeType.MTE2,
                        event_id=EVENT_GV_WAVE_BASE + (tile_idx % 2),
                        sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                    pl.system.set_cross_core(
                        pipe=pl.PipeType.FIX,
                        event_id=EVENT_GV_ACK_BASE + (tile_idx % 2),
                        sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
                bsi = core_id + tile_idx * num_cores
                if bsi < n_bs_tiles:
                    row_off = bsi * TILE_N
                    valid_bs = pl.min(TILE_N, bs - row_off)
                    for grp_idx in pl.range(0, n_de_groups):
                        n_valid = pl.min(4, n_de - grp_idx * 4)
                        for j in pl.range(0, 4):
                            if j < n_valid:
                                ac = acc_grp[j]
                                col_j = (grp_idx * 4 + j) * TILE_N
                                valid_n_j = pl.max(0, pl.min(TILE_N, de - col_j))
                                pl.set_validshape(ac, [valid_bs, valid_n_j])
                        for k_idx in pl.range(0, n_kh):
                            k_off = k_idx * TILE_K
                            valid_k = pl.min(TILE_K, h - k_off)
                            # LEFT: loaded once for all four outputs.
                            left = a_l1_grp.next()
                            pl.set_validshape(left, [valid_bs, valid_k])
                            if oh == 0:
                                pl.load(left, grad_value_ws, [row_off, k_off])
                            else:
                                pl.load(left, grad_key_ws,
                                        [oh - 1, row_off, k_off], order=[1, 2])
                            al = a_l0_grp.next()
                            pl.set_validshape(al, [valid_bs, valid_k])
                            pl.move(al, left)
                            for pair in pl.range(0, 2):
                                pair_col = (grp_idx * 4 + pair * 2) * TILE_N
                                pair_valid = pl.max(0, pl.min(2 * TILE_N,
                                                             de - pair_col))
                                if pair_valid > 0:
                                    right = b_wide_grp.next()
                                    pl.set_validshape(right, [valid_k, pair_valid])
                                    if oh == 0:
                                        # Wv is [De,H]; descending order loads [H,De] (DN) on the fly
                                        pl.load(right, value_proj_weights,
                                                [pair_col, k_off], order=[1, 0])
                                    else:
                                        # Wk is [m_h,De,H]; order [2,1] loads [H,De] (DN) directly
                                        pl.load(right, key_proj_weights,
                                                [oh - 1, pair_col, k_off],
                                                order=[2, 1])
                                    for jj in pl.range(0, 2):
                                        j = pair * 2 + jj
                                        if j < n_valid:
                                            ac = acc_grp[j]
                                            col_j = (grp_idx * 4 + j) * TILE_N
                                            valid_n_j = pl.max(
                                                0, pl.min(TILE_N, de - col_j))
                                            br = b_l0_grp.next()
                                            pl.set_validshape(br, [valid_k, valid_n_j])
                                            br_off = jj * TILE_N
                                            pl.move(br, right, offset=[0, br_off])
                                            if k_idx == 0:
                                                pl.matmul(ac, al, br)
                                            else:
                                                pl.matmul_acc(ac, ac, al, br)
                        for j in pl.range(0, 4):
                            if j < n_valid:
                                ac = acc_grp[j]
                                col_j = (grp_idx * 4 + j) * TILE_N
                                pl.store(grad_emb_acc, ac, [row_off, col_j],
                                         atomic=pl.AtomicType.AtomicAdd)

            total_w = n_de * n_h_pairs
            iters_w = (total_w + num_cores - 1) // num_cores
            for w_idx in pl.range(0, iters_w):
                flat = core_id + w_idx * num_cores
                if flat < total_w:
                    de_idx = flat // n_h_pairs
                    hp_idx = flat % n_h_pairs
                    de_off = de_idx * TILE_N
                    h0 = (hp_idx * 2) * TILE_N
                    h1 = h0 + TILE_N
                    valid_de = pl.min(TILE_N, de - de_off)
                    valid_h0 = pl.min(TILE_N, h - h0)
                    valid_h1 = pl.max(0, pl.min(TILE_N, h - h1))
                    ac0 = acc_grp.next()
                    ac1 = acc_grp.next()
                    pl.set_validshape(ac0, [valid_de, valid_h0])
                    if valid_h1 > 0:
                        pl.set_validshape(ac1, [valid_de, valid_h1])
                    for k_idx in pl.range(0, n_kbs):
                        k_off = k_idx * TILE_K
                        valid_k = pl.min(TILE_K, bs - k_off)
                        # LEFT: loaded once, shared by both H tiles.
                        left = a_l1_grp.next()
                        pl.set_validshape(left, [valid_de, valid_k])
                        # E is [BS,De]; descending order loads [De,BS] (DN) on the fly
                        pl.load(left, embeddings, [k_off, de_off], order=[1, 0])
                        al = a_l0_grp.next()
                        pl.set_validshape(al, [valid_de, valid_k])
                        pl.move(al, left)
                        # RIGHT: one wide [K,256] L1 load feeds B0/B1.
                        right = b_wide_grp.next()
                        pl.set_validshape(right, [valid_k, valid_h0 + valid_h1])
                        if oh == 0:
                            pl.load(right, grad_value_ws, [k_off, h0])
                        else:
                            pl.load(right, grad_key_ws, [oh - 1, k_off, h0],
                                    order=[1, 2])
                        br0 = b_l0_grp.next()
                        pl.set_validshape(br0, [valid_k, valid_h0])
                        pl.move(br0, right, offset=[0, 0])
                        if k_idx == 0:
                            pl.matmul(ac0, al, br0)
                        else:
                            pl.matmul_acc(ac0, ac0, al, br0)
                        br1 = b_l0_grp.next()
                        if valid_h1 > 0:
                            pl.set_validshape(br1, [valid_k, valid_h1])
                            pl.move(br1, right, offset=[0, TILE_N])
                            if k_idx == 0:
                                pl.matmul(ac1, al, br1)
                            else:
                                pl.matmul_acc(ac1, ac1, al, br1)
                    if oh == 0:
                        pl.store(grad_value_proj_weights, ac0, [de_off, h0])
                        if valid_h1 > 0:
                            pl.store(grad_value_proj_weights, ac1, [de_off, h1])
                    else:
                        pl.store(grad_key_proj_weights, ac0,
                                 [oh - 1, de_off, h0], order=[1, 2])
                        if valid_h1 > 0:
                            pl.store(grad_key_proj_weights, ac1,
                                     [oh - 1, de_off, h1], order=[1, 2])
        pl.system.set_mm_layout_transform(enabled=False)
        # grad_emb_acc is final (Nest1 value + per-head key atomic-add). Host casts it -> BF16.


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


# ═══════════════════════════════════════════════════════════════════
# Layer E: Host wrapper
# ═══════════════════════════════════════════════════════════════════

def engram_backward_wrapper(
    grad_output,        # [B, S, m_h, H] BF16
    hidden_states,      # [B, S, m_h, H] BF16
    embeddings,         # [B, S, De]     BF16
    key_proj_weights,   # [m_h, De, H]   BF16  (host-pre-transposed below)
    value_proj_weights, # [De, H]        BF16  (host-pre-transposed below)
    key_gamma,          # [m_h, H]       BF16
    query_gamma,        # [m_h, H]       BF16
    scores,             # [B, S, m_h, 1] FP32
    gates,              # [B, S, m_h, 1] FP32
    keys,               # [B, S, m_h, H] BF16 cache; cast to FP32 in kernel
    value,              # [B, S, H]      BF16 cache; cast to FP32 in kernel
    clamp_value=1e-6,
    eps=1e-6,
):
    """Host wrapper. Mirrors forward's reshape + launch + reshape-back, and
    additionally:
      * host pre-transposes W_v, W_k, E (no is_transpose / layout=ZN in kernel)
      * pads scores/gates scalar dim 1->SCORE_COLS (PyPTO tile load does not broadcast 1)
      * pre-zeros FP32 grad_γ GM workspaces (FP32 tile RMW targets):
        grad_{q,k}gamma_acc are per-AIV-worker slots [num_cores*2, m_h, H];
        every worker RMWs only its own slot (gslot == worker_id), so the
        gamma path needs no inter-worker sync; host reduces with sum(dim=0)
        and casts to BF16 after launch
      * pre-zeros FP32 grad_emb GM accumulator [bs, De] (cube atomicAdd
        target: Nest1 value + per-head key); host casts it to BF16
        grad_embeddings after launch. grad_W_v / grad_W_k need neither
        pre-zero nor FP32 staging: cube stores them to BF16 directly and
        each output tile is single-writer (one core owns the full-K chain)
      * keeps only scores/gates in FP32 cache form; other cache tensors stay BF16.
      * returns low-precision final gradients.
    """
    _skip_exception_dump_meta()
    # ── 输入校验：不支持空 tensor 与非连续输入 ──
    for name, t in (("grad_output", grad_output),
                    ("hidden_states", hidden_states),
                    ("embeddings", embeddings),
                    ("key_proj_weights", key_proj_weights),
                    ("value_proj_weights", value_proj_weights),
                    ("key_gamma", key_gamma),
                    ("query_gamma", query_gamma),
                    ("scores", scores),
                    ("gates", gates),
                    ("keys", keys),
                    ("value", value)):
        if t.numel() == 0:
            raise ValueError(f"engram_backward: input '{name}' must not be empty, got shape {tuple(t.shape)}")
        if not t.is_contiguous():
            raise ValueError(f"engram_backward: input '{name}' must be contiguous, got shape {tuple(t.shape)}")

    if scores.dtype != torch.float32 or gates.dtype != torch.float32:
        raise TypeError(
            "engram_backward_wrapper expects scores and gates to be torch.float32"
        )
    b, s, m_h, h = grad_output.shape
    bs = b * s
    de = embeddings.shape[-1]
    device = grad_output.device
    dtype = grad_output.dtype

    # ── H/M/De 为 STATIC 维（编译期常量）──
    if h < H_MIN or h > H_MAX or h % 64 != 0:
        raise ValueError(
            f"engram_backward: H must be a multiple of 64 in [{H_MIN}, {H_MAX}], got H={h}")
    if de % 128 != 0:
        raise ValueError(f"engram_backward: De must be a multiple of 128, got De={de}")
    # BSMode: largest V_TILE that fills all NUM_VEC_WORKERS vector workers
    v_tile, bsmode = next((vt, mode) for th, vt, mode in BS_MODE_TABLE if bs >= th)
    # HMode: 0 -> 整 H 单 tile (H<=H_FULL_MAX); 1 -> 按 H_CHUNK 分块 (尾块支持).
    h_mode = 0 if h <= H_FULL_MAX else 1
    tiling_key = {"BSMode": bsmode, "HMode": h_mode}

    # ── Host reshape: merge B·S -> BS ──
    go_bs = grad_output.reshape(bs, m_h, h).contiguous()
    hid_bs = hidden_states.reshape(bs, m_h, h).contiguous()
    emb_bs = embeddings.reshape(bs, de).contiguous()
    keys_bs = keys.reshape(bs, m_h, h).contiguous()
    val_bs = value.reshape(bs, h).contiguous()
    # Pad scores/gates 1->SCORE_COLS (forward stores score_back/gate_back as [.,.,SCORE_COLS]).
    sc_bs = scores.reshape(bs, m_h, 1).expand(-1, -1, SCORE_COLS).contiguous()
    gt_bs = gates.reshape(bs, m_h, 1).expand(-1, -1, SCORE_COLS).contiguous()

    # 权重/emb 不再 host 侧转置：kernel 用降序 order 在 GM->L1 load 时随路转（DN）
    # ── BF16 cube-operand workspaces (vector produces FP32, casts to BF16 on store) ──
    grad_value_ws = torch.empty((bs, h), dtype=torch.bfloat16, device=device)
    grad_key_ws = torch.empty((m_h, bs, h), dtype=torch.bfloat16, device=device)

    num_cores = get_platform_info().core_num


    # 分块时 γ 累加器 H 维补齐到 H_CHUNK 的倍数 (尾块按满宽零填充存取)
    h_acc = h if h_mode == 0 else ((h + H_CHUNK - 1) // H_CHUNK) * H_CHUNK
    acc_shape = (num_cores * 2, m_h, h_acc)
    grad_qgamma_acc = torch.zeros(acc_shape, dtype=torch.float32,
                                  device=device)  # B-query split
    grad_kgamma_acc = torch.zeros(acc_shape, dtype=torch.float32,
                                  device=device)  # B-key split
    grad_emb_acc = torch.zeros((bs, de), dtype=torch.float32, device=device)
    gscore_ws = torch.empty((bs, m_h, SCORE_COLS), dtype=torch.float32, device=device)
    grad_hidden_states = torch.empty((bs, m_h, h), dtype=dtype, device=device)
    grad_key_proj_weights = torch.empty((m_h, de, h), dtype=dtype, device=device)
    grad_value_proj_weights = torch.empty((de, h), dtype=dtype, device=device)

    engram_backward_kernel[None, num_cores, tiling_key](
        go_bs, hid_bs, emb_bs,
        key_gamma, query_gamma,
        sc_bs, gt_bs, keys_bs, val_bs,
        value_proj_weights, key_proj_weights,
        grad_value_ws, grad_key_ws, gscore_ws,
        grad_qgamma_acc, grad_kgamma_acc, grad_emb_acc,
        grad_hidden_states, grad_key_proj_weights, grad_value_proj_weights,
        clamp_value, eps,
    )

    grad_embeddings = grad_emb_acc.to(dtype)
    grad_kgamma_out = grad_kgamma_acc.sum(dim=0)[..., :h].to(dtype)
    grad_qgamma_out = grad_qgamma_acc.sum(dim=0)[..., :h].to(dtype)

    grad_hidden_states = grad_hidden_states.reshape(b, s, m_h, h)
    grad_embeddings = grad_embeddings.reshape(b, s, de)
    grad_key_proj_weights = grad_key_proj_weights.reshape(m_h, de, h)
    return (
        grad_hidden_states,
        grad_embeddings,
        grad_key_proj_weights,
        grad_value_proj_weights,
        grad_kgamma_out,
        grad_qgamma_out,
    )
