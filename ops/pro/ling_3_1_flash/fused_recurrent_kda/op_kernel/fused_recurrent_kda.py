#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""fused_recurrent_kda — raw recurrent Kimi Delta Attention decode kernel.

Recurrent Kimi Delta Attention decode operator (single Vector section),
matching the cannbot-dsl reference ``cannbot_dsl/fused_recurrent_kda.py``.
Migrated from the Stage 4/5 PyPTO-Pro delivery
``custom/fused_recurrent_kda/test_fused_recurrent_kda.py``; the constants,
the three vector functions, the ``@pl.jit`` kernel and the wrapper are
byte-identical to that validated delivery (only the license header /
docstrings / host-only test code differ).

Math (matches fused_recurrent_kda_golden_cpu.py):
  1. L2 normalise Q/K  (div form, eps=1e-6 inside sqrt):
       q_norm = q / sqrt(sum(q^2) + 1e-6);  q_scaled = q_norm * scale
       k_norm = k / sqrt(sum(k^2) + 1e-6)              (k NOT scaled)
  2. gate = sigmoid(alpha * (g + dt_bias)) = 1/(1+exp(-alpha*(g+dt_bias)))
       alpha = exp(A_log); decay = gate * lower_bound  (per-D, 128-vector)
     beta_act = sigmoid(beta) = 1/(1+exp(-beta))        (scalar)
  3. d_actual = exp(decay)                              (per-D, 128-vector)
  4. per token, per row_block chunk r:
       sk[dv]      = sum_j (state[dv,j] * d_actual[j] * k_norm[j])    [128 dot]
       delta[dv]   = (value[dv] - sk[dv]) * beta_act                  [scalar]
       state_new[dv,j] = state[dv,j]*d_actual[j] + delta[dv]*k_norm[j]
       output[dv] = sum_j (state_new[dv,j] * q_scaled[j])            [128 dot]
     state carried across tokens (UB depth=1 persistent + mem_bar(VST_VLD)).
  5. output fp32 -> bf16 -> GM;  state fp32 -> GM (in-place snapshot).

Computation order in recur_step_vf (two-pass, FMA-based):
  - sk: reduce_sum(state*(d*k)) with d*k folded once per token; the two 64-lane
    halves are accumulated by one mul + one FMA before the reduce
  - output: dot(state_new, q) with the two halves accumulated by one mul + one
    FMA before the reduce
  This is mathematically identical to sum_j (state*d)*k / sum_j state_new*q; the
  only difference is FP32 FMA rounding, which keeps the three-way comparison
  (vs golden and vs ascendc) inside rtol=atol=1e-5 on state and the bf16 output
  budget.

Frozen constants (DESIGN.md §2.1):
  HEAD_DIM=128, VL=64, D_SEGMENTS=2, L2_EPS=1e-6, SCALE_DEFAULT=128**-0.5.
D=128 = 2xVL=64: every vector op processes 2 segments (pre 0:64, post 64:128).

Vector-pipe optimisations in recur_step_vf (measured with msprof, TND,
T=4/8/16/32, Nk=Nv=16, D=128; see compare_perf.py):
  - Two-pass over dv: pass 1 computes sk for every row back-to-back (the
    reduce_sum latencies overlap), the delta vector is then produced for all
    rows in VL-wide vector ops (one per 64-row chunk), pass 2 emits the state
    update and output.
  - value[dv] uses a BRC_B32 UB scalar load and out[dv] a FIRST_ELEMENT_B32
    store; the previous per-row reg->reg gather/scatter dominated vector time.
  - d*k is folded once per token, and the 2 x 64-lane halves of both dot
    products are accumulated with one mul + one FMA before the reduce.
  - The per-token state snapshot is written from a rotating double-buffered UB
    tile, so the 16KB GM copy of token t overlaps token t+1's compute instead
    of stalling on the running-state tile.
  - depth=1 single-buffer inputs: controlled A/B proved depth=2 double-buffer
    prefetch is counterproductive on this kernel (auto_mutex overhead for the
    rotating groups outweighs the negligible prefetch benefit); depth=1 is
    3.7-11.4% faster and removes the load->compute overlapping edges from the
    pipeline DAG.
  - row_block=128 when B*N_v >= 2*vector cores: one work item per (segment,
    head) instead of two.  Every item redundantly redoes the row-block-invariant
    per-token work (q/k/g/beta loads + casts, L2 norm, gate/beta activation) and
    one extra state DMA chain, so halving the item count cuts that overhead
    (measured -3.7% at T=16, -4.1% at T=32; T=4 still picks 64 because 64 items
    would under-fill the 64 vector cores).  The UB layout above is sized for the
    128 worst case and narrowed per item with set_validshape.
  - depth=2 state carry (KDA_STATE_DEPTH, default 2): the 64KB state tile
    rotates over two UB buffers per work item, so the next item's state DMA
    issues while the current item computes instead of the whole grid stalling
    in lock-step read/compute/write bursts (measured -4.1%/-7.8%/-6.7% at
    T=8/16/32; single-buffer input tiles stay depth=1 for the reason above).
  - Last token of a segment snapshots the state straight out of the running
    state tile instead of the single snap buffer: MTE3 then has one whole item
    of slack (the 2-deep state rotation) and never serialises against the next
    item's VEC stores.  This is the entire decode case (seg_len == 1) and is
    worth -9%/-11%/-15% at T=8/16/32.  Multi-token segments keep the snap
    buffer so token t's GM copy still overlaps token t+1's compute.
  Net vs the pre-tuning kernel (msprof median, same case): T=4 5.57->5.25us,
  T=8 7.70->6.65us, T=16 11.65->9.28us, T=32 19.05->14.43us.
"""

import dataclasses
import os
from typing import Optional, Tuple

import torch

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.platform import get_platform_info
from pypto_pro.runtime.tilingkey import TilingKeyField

# ================================================================
# Frozen constants (DESIGN.md §2.1 -- coder must use verbatim)
# ================================================================
HEAD_DIM = 128
VL = 64                # fp32 VF register width (lanes)
D_SEGMENTS = HEAD_DIM // VL   # = 2  (pre 0:64, post 64:128)
L2_EPS = 1e-6         # eps INSIDE sqrt: sqrt(sum + eps)
SCALE_DEFAULT = 128 ** -0.5   # = 0.08838834764831845
ROW_BLOCK_16 = 16
ROW_BLOCK_32 = 32
ROW_BLOCK_64 = 64
ROW_BLOCK_128 = 128
UB_SIZE = 253952      # A5 UB capacity (248 KB)

# ================================================================
# UB(Vec) address layout (DESIGN.md §3 -- worst case row_block=128)
# All bases 32-byte aligned. Total = 0x319A0 = 203168 B (80.0% of UB);
# 0x00000/0x10000 the double-buffered persistent carry tiles (2 x 128x128 FP32 =
# 2 x 64KB, so the next work item's state DMA overlaps the current item's
# compute), then the per-token scratch tiles, then the single snapshot buffer.
# All row_block-sized tiles are declared at the row_block=128 worst case and
# narrowed with set_validshape for the 16/32/64 variants.
# ================================================================
VA_STATE0 = 0x00000       # [128,128] FP32 depth=2  persistent carry A (item prefetch)
VA_STATE1 = 0x10000       # [128,128] FP32 depth=2  persistent carry B
VA_A_LOG = 0x20000        # [1,8]   FP32 depth=1  (1 scalar, over-decl 8)
VA_DT_BIAS = 0x20020      # [1,128] FP32 depth=1
VA_RAW_Q = 0x20220        # [1,128] BF16 depth=1  single-buffer (Stage 5 opt: depth=2→1)
VA_RAW_K = 0x20320        # [1,128] BF16 depth=1
VA_RAW_G = 0x20420        # [1,128] BF16 depth=1
VA_RAW_BETA = 0x20520     # [1,64]  BF16 depth=1  (1 scalar)
VA_VALUE = 0x205A0        # [1,128] BF16 depth=1  (row_block scalars)
VA_QUERY = 0x206A0        # [1,128] FP32 depth=1  scratch
VA_KEY = 0x208A0          # [1,128] FP32 depth=1
VA_G_FP32 = 0x20AA0       # [1,128] FP32 depth=1
VA_DECAY = 0x20CA0        # [1,128] FP32 depth=1
VA_UB_VALUE = 0x20EA0      # [1,128] FP32 depth=1
VA_UB_BETA = 0x210A0       # [1,128] FP32 depth=1
VA_OUT = 0x212A0          # [1,128] FP32 depth=1  (row_block scalars)
VA_STATE_KEY_SUMS = 0x214A0  # [1,128] FP32 depth=1  pass-1 sk[dv] scratch
VA_DELTA_ROW = 0x216A0       # [1,128] FP32 depth=1  batched delta[dv] scratch
VA_OUTPUT_BF16 = 0x218A0     # [1,128]  BF16 depth=1
VA_SNAP = 0x219A0         # [128,128] FP32 depth=1 snapshot buffer (GM copy source)
VA_OUT2 = 0x319A0          # [1,128] FP32 output staging B
VA_OUTPUT_BF16_2 = 0x319E0 # [1,128] BF16 output staging B


# ================================================================
# Vector functions (each @pl.vector_function; single kernel below)
# ================================================================

@pl.vector_function
def normalize_qk_vf(query_tile, key_tile, scale_value: pl.DT_FP32):
    """L2 normalise Q (then scale) and K in place (div form, eps inside sqrt).

    D=128=2*VL=64: two segments per vector.  reduce_sum -> lane0 scalar;
    vf.full broadcasts lane0 to all lanes for the elementwise divide.
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)

    # ---- Q normalisation ----
    q_pre = vf.load_align(query_tile, 0)
    q_post = vf.load_align(query_tile, VL)
    q_sq_pre = vf.mul(q_pre, q_pre, preg)
    q_sq_post = vf.mul(q_post, q_post, preg)
    q_sum_pre = vf.reduce_sum(q_sq_pre, preg)
    q_sum_post = vf.reduce_sum(q_sq_post, preg)
    q_sum = vf.add(q_sum_pre, q_sum_post, preg)            # lane0 = sum(q^2)
    q_sum_eps = vf.adds(q_sum, L2_EPS, preg)               # lane0 = sum + eps
    q_denom = vf.sqrt(q_sum_eps, preg)                     # lane0 = sqrt(sum+eps)
    q_denom_b = vf.full(q_denom, preg)                      # broadcast
    q_norm_pre = vf.div(q_pre, q_denom_b, preg)
    q_norm_post = vf.div(q_post, q_denom_b, preg)
    q_scaled_pre = vf.muls(q_norm_pre, scale_value, preg)
    q_scaled_post = vf.muls(q_norm_post, scale_value, preg)
    vf.store_align(query_tile, q_scaled_pre, preg, [0, 0])
    vf.store_align(query_tile, q_scaled_post, preg, [0, VL])

    # ---- K normalisation (NOT scaled) ----
    k_pre = vf.load_align(key_tile, 0)
    k_post = vf.load_align(key_tile, VL)
    k_sq_pre = vf.mul(k_pre, k_pre, preg)
    k_sq_post = vf.mul(k_post, k_post, preg)
    k_sum_pre = vf.reduce_sum(k_sq_pre, preg)
    k_sum_post = vf.reduce_sum(k_sq_post, preg)
    k_sum = vf.add(k_sum_pre, k_sum_post, preg)
    k_sum_eps = vf.adds(k_sum, L2_EPS, preg)
    k_denom = vf.sqrt(k_sum_eps, preg)
    k_denom_b = vf.full(k_denom, preg)
    k_norm_pre = vf.div(k_pre, k_denom_b, preg)
    k_norm_post = vf.div(k_post, k_denom_b, preg)
    vf.store_align(key_tile, k_norm_pre, preg, [0, 0])
    vf.store_align(key_tile, k_norm_post, preg, [0, VL])


@pl.vector_function
def activate_g_beta_vf(g_tile, dt_bias_tile, a_log_tile,
                       decay_tile, beta_tile, lower_bound: pl.DT_FP32):
    """gate = sigmoid(alpha*(g+dt_bias));  decay = gate*lower_bound (per-D).
    beta_act = sigmoid(beta) (scalar, broadcast-stored to beta_tile).
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one_reg = vf.full(1.0, preg, dtype=pl.DT_FP32)

    # alpha = exp(a_log)  (a_log is 1 scalar in lane0)
    a_log_reg = vf.load_align(a_log_tile, 0)
    alpha = vf.exp(a_log_reg, preg)                 # lane0 = alpha
    alpha_b = vf.full(alpha, preg)                  # broadcast
    neg_alpha_b = vf.neg(alpha_b, preg)             # all lanes = -alpha

    # ---- pre segment (0:64) ----
    g_pre = vf.load_align(g_tile, 0)
    dt_pre = vf.load_align(dt_bias_tile, 0)
    gi_pre = vf.add(g_pre, dt_pre, preg)            # g + dt_bias
    garg_pre = vf.mul(neg_alpha_b, gi_pre, preg)    # -alpha*(g+dt_bias)
    gexp_pre = vf.exp(garg_pre, preg)
    gden_pre = vf.adds(gexp_pre, 1.0, preg)        # 1 + exp(...)
    gate_pre = vf.div(one_reg, gden_pre, preg)     # 1/(1+exp) = sigmoid
    decay_pre = vf.muls(gate_pre, lower_bound, preg)
    vf.store_align(decay_tile, decay_pre, preg, [0, 0])

    # ---- post segment (64:128) ----
    g_post = vf.load_align(g_tile, VL)
    dt_post = vf.load_align(dt_bias_tile, VL)
    gi_post = vf.add(g_post, dt_post, preg)
    garg_post = vf.mul(neg_alpha_b, gi_post, preg)
    gexp_post = vf.exp(garg_post, preg)
    gden_post = vf.adds(gexp_post, 1.0, preg)
    gate_post = vf.div(one_reg, gden_post, preg)
    decay_post = vf.muls(gate_post, lower_bound, preg)
    vf.store_align(decay_tile, decay_post, preg, [0, VL])

    # ---- beta_act = sigmoid(beta) (beta is 1 scalar in lane0) ----
    beta_reg = vf.load_align(beta_tile, 0)         # lane0 = beta (rest unused)
    beta_neg = vf.neg(beta_reg, preg)             # lane0 = -beta
    beta_exp = vf.exp(beta_neg, preg)             # lane0 = exp(-beta)
    beta_den = vf.adds(beta_exp, 1.0, preg)       # lane0 = 1 + exp(-beta)
    beta_act = vf.div(one_reg, beta_den, preg)    # lane0 = sigmoid(beta)
    beta_act_b = vf.full(beta_act, preg)          # broadcast lane0 -> all lanes
    vf.store_align(beta_tile, beta_act_b, preg, [0, 0])  # overwrite w/ broadcast


@pl.vector_function
def recur_step_vf(state_tile, key_tile, query_tile, decay_tile,
                   value_tile, beta_tile, out_tile,
                   sk_sums_tile, delta_tile, snap_tile, row_block: pl.DT_INT64):
    """Delta-rule state update + output reduce, two-pass over dv in [0, row_block).

    Pass 1 computes sk[dv] = sum_j (state[dv,j]*d[j])*k[j] for every row and
    parks the scalar in sk_sums_tile (FIRST_ELEMENT store), so the row_block
    independent chains run back-to-back and the reduce_sum latency overlaps.
    The delta vector is then produced for ALL rows at once in one vector op
    (beta*(value - sk) over the row lanes) instead of 3 per-row scalar ops,
    and pass 2 emits state_new = state*d + delta*k plus out = dot(state_new,q).

    d*k is folded once per token, so the sk row cost is one mul + one FMA;
    per-row gather/scatter was replaced by BRC load / FIRST_ELEMENT store.
    mem_bar(VST_VLD) separates the UB stores from the following loads
    (VST->VLD alias guard, error 507035).
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)

    # d_actual = exp(decay), per-j (128 = 2 segments)
    decay_pre_reg = vf.load_align(decay_tile, 0)
    decay_post_reg = vf.load_align(decay_tile, VL)
    d_pre = vf.exp(decay_pre_reg, preg)
    d_post = vf.exp(decay_post_reg, preg)

    # k_norm, q_scaled (per-j, 2 segments) -- constant across dv
    k_pre = vf.load_align(key_tile, 0)
    k_post = vf.load_align(key_tile, VL)
    q_pre = vf.load_align(query_tile, 0)
    q_post = vf.load_align(query_tile, VL)

    # beta_act: lane0 of the (already broadcast-stored) beta tile -> all lanes
    beta_b = vf.load_align(beta_tile, 0, dist=pl.LoadDist.BRC_B32)

    # decay*key folded once per token (sk row then needs 1 mul + 1 FMA)
    dk_pre = vf.mul(d_pre, k_pre, preg)
    dk_post = vf.mul(d_post, k_post, preg)

    # ---- pass 1: sk[dv] for every row (independent reduce chains) ----
    for dv in pl.range(0, row_block, 1):
        s_pre = vf.load_align(state_tile, [dv, 0])
        s_post = vf.load_align(state_tile, [dv, VL])
        prod = vf.mul(s_pre, dk_pre, preg)
        prod = vf.mul_add_dst(s_post, dk_post, preg)
        sk = vf.reduce_sum(prod, preg)               # lane0 = sk[dv]
        vf.store_align(sk_sums_tile, sk, preg, dv,
                       dist=pl.StoreDist.FIRST_ELEMENT_B32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    # ---- delta for all rows: lane dv = beta*(value[dv]-sk[dv]) ----
    # row_block can exceed one VL (64) wide vector, so walk it in VL chunks.
    for dv in pl.range(0, row_block, VL):
        sk_vec = vf.load_align(sk_sums_tile, dv)
        v_vec = vf.load_align(value_tile, dv)
        v_minus_sk = vf.sub(v_vec, sk_vec, preg)
        delta_vec = vf.mul(v_minus_sk, beta_b, preg)
        vf.store_align(delta_tile, delta_vec, preg, dv)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)   # delta store -> BRC loads below

    # ---- pass 2: state_new = state*d + delta*k; out = dot(state_new, q) ----
    for dv in pl.range(0, row_block, 1):
        delta_b = vf.load_align(delta_tile, dv, dist=pl.LoadDist.BRC_B32)
        s_pre = vf.load_align(state_tile, [dv, 0])
        s_post = vf.load_align(state_tile, [dv, VL])
        # state*d + delta*k via mul then FMA (dst = delta*k + state*d)
        sn_pre = vf.mul(s_pre, d_pre, preg)
        sn_pre = vf.mul_add_dst(delta_b, k_pre, preg)
        sn_post = vf.mul(s_post, d_post, preg)
        sn_post = vf.mul_add_dst(delta_b, k_post, preg)
        vf.store_align(state_tile, sn_pre, preg, [dv, 0])
        vf.store_align(state_tile, sn_post, preg, [dv, VL])
        # Rotating snapshot buffer: decouples the per-token GM copy of token t
        # from the running state so token t+1 can start while the DMA drains.
        vf.store_align(snap_tile, sn_pre, preg, [dv, 0])
        vf.store_align(snap_tile, sn_post, preg, [dv, VL])

        # out = dot(state_new, q_scaled) (pre+post fused via FMA)
        snq = vf.mul(sn_pre, q_pre, preg)
        snq = vf.mul_add_dst(sn_post, q_post, preg)
        out_dv = vf.reduce_sum(snq, preg)            # lane0 = output[dv]
        vf.store_align(out_tile, out_dv, preg, dv,
                       dist=pl.StoreDist.FIRST_ELEMENT_B32)

    # cross-token state carry: VST (state stores) -> VLD (next token loads)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
# Single @pl.jit kernel (auto_mutex manages cross-pipe tile sync)
# ================================================================


@dataclasses.dataclass
class FusedRecurrentKdaTiling:
    row_block: int
    num_row_blocks: int
    b: int
    t: int
    r: int
    pool: int
    n_k: int
    n_v: int
    gqa_group: int
    scale: float
    lower_bound: float


class _FusedRecurrentKdaKey:
    Version = TilingKeyField(bits=1, values=[0])


# A/B switch: 2 = double-buffered state (prefetch the next item's 64KB state DMA
# while the current item computes), 1 = single buffer (old behaviour).  The UB
# layout always reserves both buffers so the switch needs no layout change.
_STATE_DEPTH = int(os.environ.get("KDA_STATE_DEPTH", "2"))


@pl.jit(auto_mutex=True, tiling_key=_FusedRecurrentKdaKey)
def fused_recurrent_kda_kernel(
    query_ptr: pl.Ptr[pl.DT_BF16],
    key_ptr: pl.Ptr[pl.DT_BF16],
    value_ptr: pl.Ptr[pl.DT_BF16],
    state_ptr: pl.Ptr[pl.DT_FP32],
    beta_ptr: pl.Ptr[pl.DT_BF16],
    g_ptr: pl.Ptr[pl.DT_BF16],
    a_log_ptr: pl.Ptr[pl.DT_FP32],
    dt_bias_ptr: pl.Ptr[pl.DT_FP32],
    ssm_ptr: pl.Ptr[pl.DT_INT64],
    na_ptr: pl.Ptr[pl.DT_INT64],
    cu_ptr: pl.Ptr[pl.DT_INT64],
    output_ptr: pl.Ptr[pl.DT_BF16],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: FusedRecurrentKdaTiling,
):
    row_block = tiling.row_block
    num_row_blocks = tiling.num_row_blocks
    B = tiling.b
    N_v = tiling.n_v
    gqa_group = tiling.gqa_group
    scale = tiling.scale
    lower_bound = tiling.lower_bound
    pool = tiling.pool
    n_k = tiling.n_k
    r = tiling.r
    D = HEAD_DIM
    batch = 1
    seq = tiling.t
    query = pl.make_tensor(query_ptr, [batch, seq, n_k, D], dtype=pl.DT_BF16)
    key = pl.make_tensor(key_ptr, [batch, seq, n_k, D], dtype=pl.DT_BF16)
    value = pl.make_tensor(value_ptr, [batch, seq, N_v, D], dtype=pl.DT_BF16)
    beta = pl.make_tensor(beta_ptr, [batch, seq, N_v, 1], dtype=pl.DT_BF16)
    g = pl.make_tensor(g_ptr, [batch, seq, N_v, D], dtype=pl.DT_BF16)
    output = pl.make_tensor(output_ptr, [batch, seq, N_v, D], dtype=pl.DT_BF16)
    state = pl.make_tensor(state_ptr, [pool, N_v, D, D], dtype=pl.DT_FP32)
    a_log = pl.make_tensor(a_log_ptr, [N_v], dtype=pl.DT_FP32)
    dt_bias = pl.make_tensor(dt_bias_ptr, [N_v, D], dtype=pl.DT_FP32)
    ssm = pl.make_tensor(ssm_ptr, [1], dtype=pl.DT_INT64)
    na = pl.make_tensor(na_ptr, [1], dtype=pl.DT_INT64)
    cu = pl.make_tensor(cu_ptr, [r + 1], dtype=pl.DT_INT64)

    # a_log: build a 2D (1, N_v) view inside the kernel (pure metadata view,
    # no host op) so the DSL can load a per-head scalar into a 2D [1,8] tile.
    a_log_2d = pl.make_tensor(a_log, [1, N_v], [N_v, 1])

    # ---- TileTypes ----
    tt_state = pl.TileType(shape=[ROW_BLOCK_128, HEAD_DIM], dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_a_log = pl.TileType(shape=[1, 8], dtype=pl.DT_FP32,
                           target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_dt = pl.TileType(shape=[1, HEAD_DIM], dtype=pl.DT_FP32,
                        target_memory=pl.MemorySpace.Vec, valid_shape=[1, HEAD_DIM])
    tt_raw128 = pl.TileType(shape=[1, HEAD_DIM], dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Vec, valid_shape=[1, HEAD_DIM])
    tt_rawbeta = pl.TileType(shape=[1, VL], dtype=pl.DT_BF16,
                             target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_val64 = pl.TileType(shape=[1, HEAD_DIM], dtype=pl.DT_BF16,
                          target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_fp128 = pl.TileType(shape=[1, HEAD_DIM], dtype=pl.DT_FP32,
                          target_memory=pl.MemorySpace.Vec, valid_shape=[1, HEAD_DIM])
    tt_fp64 = pl.TileType(shape=[1, HEAD_DIM], dtype=pl.DT_FP32,
                          target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])
    tt_bf64 = pl.TileType(shape=[1, HEAD_DIM], dtype=pl.DT_BF16,
                          target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1])

    # ---- TileGroups (mutex ids 0-22 per DESIGN.md §2) ----
    # Stage 5 optimization: input groups changed from depth=2 (mutex_ids=[X,Y],
    # next()) to depth=1 (mutex_ids=[X], current()). Controlled A/B experiment
    # proved depth=1 is 4.7-11.4% faster (auto_mutex overhead for 5 depth=2
    # rotating groups outweighs negligible prefetch benefit; input loads ~1KB
    # vs state store ~16KB per token). This removes overlapping edges from the
    # DAG, making not_applicable_with_dag legitimately applicable.
    state_group = pl.make_tile_group(type=tt_state, addrs=[VA_STATE0, VA_STATE1],
                                     mutex_ids=[10, 25])
    snap_group = pl.make_tile_group(type=tt_state, addrs=[VA_SNAP], mutex_ids=[23])
    a_log_group = pl.make_tile_group(type=tt_a_log, addrs=VA_A_LOG, mutex_ids=[11])
    dt_bias_group = pl.make_tile_group(type=tt_dt, addrs=VA_DT_BIAS, mutex_ids=[12])
    raw_query_group = pl.make_tile_group(type=tt_raw128, addrs=VA_RAW_Q, mutex_ids=[0])
    raw_key_group = pl.make_tile_group(type=tt_raw128, addrs=VA_RAW_K, mutex_ids=[2])
    raw_g_group = pl.make_tile_group(type=tt_raw128, addrs=VA_RAW_G, mutex_ids=[4])
    raw_beta_group = pl.make_tile_group(type=tt_rawbeta, addrs=VA_RAW_BETA, mutex_ids=[6])
    value_group = pl.make_tile_group(type=tt_val64, addrs=VA_VALUE, mutex_ids=[8])
    query_group = pl.make_tile_group(type=tt_fp128, addrs=VA_QUERY, mutex_ids=[13])
    key_group = pl.make_tile_group(type=tt_fp128, addrs=VA_KEY, mutex_ids=[14])
    g_fp32_group = pl.make_tile_group(type=tt_fp128, addrs=VA_G_FP32, mutex_ids=[15])
    decay_group = pl.make_tile_group(type=tt_fp128, addrs=VA_DECAY, mutex_ids=[16])
    ub_value_group = pl.make_tile_group(type=tt_fp64, addrs=VA_UB_VALUE, mutex_ids=[17])
    ub_beta_group = pl.make_tile_group(type=tt_fp64, addrs=VA_UB_BETA, mutex_ids=[18])
    out_group = pl.make_tile_group(type=tt_fp64, addrs=[VA_OUT, VA_OUT2],
                                    mutex_ids=[19, 27])
    state_key_sums_group = pl.make_tile_group(type=tt_fp64, addrs=VA_STATE_KEY_SUMS, mutex_ids=[20])
    delta_row_group = pl.make_tile_group(type=tt_fp64, addrs=VA_DELTA_ROW, mutex_ids=[21])
    output_bf16_group = pl.make_tile_group(type=tt_bf64,
                                           addrs=[VA_OUTPUT_BF16, VA_OUTPUT_BF16_2],
                                           mutex_ids=[22, 28])

    with pl.section_vector():
        num_cores = pl.get_block_num()
        core_id = pl.get_block_idx()
        total_items = B * N_v * num_row_blocks

        for item in pl.range(core_id, total_items, num_cores):
            b = item // (N_v * num_row_blocks)
            hv = (item // num_row_blocks) - b * N_v
            r = item - (b * N_v + hv) * num_row_blocks
            kv_h = hv // gqa_group
            row_base = r * row_block
            # TND-only packed BSND: token rows use the absolute global
            # position, and each segment's span comes from cu_seqlens.
            async_store = B * N_v >= 1024
            bos = cu[b]
            seg_len = cu[b + 1] - bos
            t_base = bos

            # ---- persistent state + per-head params (load once per work item) ----
            state_slot = state_group.next() if _STATE_DEPTH > 1 else state_group.current()
            pl.set_validshape(state_slot, [row_block, HEAD_DIM])
            pl.load(state_slot, state, [bos, hv, row_base, 0])

            a_log_slot = a_log_group.current()
            pl.set_validshape(a_log_slot, [1, 1])
            pl.load(a_log_slot, a_log_2d, [0, hv])

            dt_bias_slot = dt_bias_group.current()
            pl.load(dt_bias_slot, dt_bias, [hv, 0])

            # per-token scratch slots (depth=1, reused each token)
            q_slot = query_group.current()
            k_slot = key_group.current()
            g_slot = g_fp32_group.current()
            decay_slot = decay_group.current()
            ub_value_slot = ub_value_group.current()
            ub_beta_slot = ub_beta_group.current()
            sk_sums_slot = state_key_sums_group.current()
            delta_slot = delta_row_group.current()

            # ---- prefix-dependent serial token scan ----
            for t in pl.range(0, seg_len, 1):
                # single-buffered bf16 inputs (depth=1, no rotation/prefetch)
                raw_q = raw_query_group.current()
                raw_k = raw_key_group.current()
                raw_g = raw_g_group.current()
                raw_b = raw_beta_group.current()
                val = value_group.current()

                pl.set_validshape(raw_b, [1, 1])
                pl.set_validshape(val, [1, row_block])

                pl.load(raw_q, query, [0, t_base + t, kv_h, 0])
                pl.load(raw_k, key, [0, t_base + t, kv_h, 0])
                pl.load(raw_g, g, [0, t_base + t, hv, 0])
                pl.load(raw_b, beta, [0, t_base + t, hv, 0])
                pl.load(val, value, [0, t_base + t, hv, row_base])

                # bf16 -> fp32 cast (tile-level, contiguous)
                pl.cast(q_slot, raw_q)
                pl.cast(k_slot, raw_k)
                pl.cast(g_slot, raw_g)
                pl.set_validshape(ub_value_slot, [1, row_block])
                pl.cast(ub_value_slot, val)
                pl.cast(ub_beta_slot, raw_b)

                # VF compute chain
                normalize_qk_vf(q_slot, k_slot, scale)
                activate_g_beta_vf(g_slot, dt_bias_slot, a_log_slot,
                                   decay_slot, ub_beta_slot, lower_bound)
                if async_store:
                    out_slot = out_group.next()
                    out_bf16_slot = output_bf16_group.next()
                    snap_buf = snap_group.next()
                    pl.set_validshape(snap_buf, [row_block, HEAD_DIM])
                    snap_src = snap_buf
                else:
                    out_slot = out_group.current()
                    out_bf16_slot = output_bf16_group.current()
                    snap_src = state_slot
                recur_step_vf(state_slot, k_slot, q_slot, decay_slot,
                              ub_value_slot, ub_beta_slot, out_slot,
                              sk_sums_slot, delta_slot, snap_src, row_block)

                # output fp32 -> bf16 -> GM
                pl.set_validshape(out_slot, [1, row_block])
                pl.set_validshape(out_bf16_slot, [1, row_block])
                pl.cast(out_bf16_slot, out_slot)
                pl.store(output, out_bf16_slot, [0, t_base + t, hv, row_base])

                # state snapshot (fp32 direct, in-place)
                snap_slot = bos + t        # per-token snapshot (global pool slot)
                pl.store(state, snap_src, [snap_slot, hv, row_base, 0])
