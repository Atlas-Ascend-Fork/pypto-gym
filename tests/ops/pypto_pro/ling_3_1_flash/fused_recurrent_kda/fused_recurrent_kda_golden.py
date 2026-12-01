#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyPTO-Pro fused_recurrent_kda CPU golden reference (higher precision).

Pure-CPU FP32 reference for fused_recurrent_kda, with the same math as the
kernel and pure FP32 computation:

  - No torch_npu import, no NPU device logic
  - bf16 inputs cast to fp32 at the start; all computation in fp32
  - Output cast back to bf16 at the end (matching the reference's output dtype,
    enabling the three-way comparison at atol=rtol=1e-5)
  - State stays fp32 (matching the reference's state dtype)

Math is identical to the NPU golden and the cannbot-dsl reference:
  - L2 normalisation: q / sqrt(sum(q^2) + 1e-6)  (div form, eps inside sqrt)
  - sigmoid: 1/(1+exp(-x))  (via exp + adds + div, no torch.sigmoid shortcut)
  - Sequential token scan (prefix-dependent), state carried across tokens
  - State pool gather/scatter via ssm/na index tensors

Reduction order aligned to NPU VF pattern (VL=64 two-segment):
  - L2 norm sum: sum(pre) + sum(post)  [reduce then add, matching vreduce_sum+vadd]
  - sk dot product: sum(pre + post)     [add then reduce, matching vadd+vreduce_sum]
  - output dot product: sum(pre + post) [add then reduce, matching vadd+vreduce_sum]
This alignment is essential for the SPEC-frozen three-way comparison at 1e-5;
without it, CPU pairwise reduction vs NPU hardware reduction diverge by 1 bf16 ULP.
"""

from typing import Optional, Tuple

import torch

_HEAD_DIM = 128
_L2_EPS = 1e-6
_VL = 64  # NPU vector lane width; two-segment reduction matches VF reduce_sum pattern


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    """sigmoid 1/(1+exp(-x)), matching the reference's exp + adds(1) + div chain."""
    return 1.0 / (1.0 + torch.exp(-x))


def fused_recurrent_kda_golden_cpu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    state: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: Optional[float],
    a_log_v: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    layout_qkv: str,
    *,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU higher-precision golden reference for fused_recurrent_kda.

    Computes the recurrent KDA decode on CPU with all-fp32 arithmetic and
    updates ``state`` in place.  bf16 inputs are cast to fp32 at the start;
    the output is cast back to bf16 (matching the reference output dtype)
    and the state remains fp32.

    Args:
        query: (B,S,N_kv,D) BSND or (B,N_kv,S,D) BNSD, bf16.
        key:   same shape/dtype as query.
        value: (B,S,N_v,D) BSND or (B,N_v,S,D) BNSD, bf16.
        state: (pool,N_v,128,128), fp32 -- persistent recurrent state, updated in place.
        beta:  (B,S,N_v,1) BSND or (B,N_v,S,1) BNSD, bf16.
        g:     same layout/dtype as value.
        scale: float or None (None -> D**-0.5 = 0.08838834764831845).
        A_log: (N_v,), fp32 -- per-head log gain.
        dt_bias: (N_v,128), fp32 -- per-head per-dim bias.
        lower_bound: float in [-5, 0].
        layout_qkv: "BSND" or "BNSD".
        ssm_state_indices: optional (B*S,) int32 state-pool index map.
        num_accepted_tokens: optional (B,) int32 per-batch accepted token count.

    Returns:
        (state, output) -- state is the in-place-updated input (fp32);
        output is bf16 with the same layout as the inputs.
    """
    if not (layout_qkv in ("BSND", "BNSD")):
        raise AssertionError(f"layout_qkv must be BSND or BNSD, got {layout_qkv!r}")

    if cu_seqlens is not None:
        return _fused_recurrent_varlen_cpu(
            query, key, value, state, beta, g, scale, a_log_v, dt_bias,
            lower_bound, layout_qkv, cu_seqlens)

    device = state.device  # CPU

    # Build BNSD logical views (axis reorder only)
    if layout_qkv == "BSND":
        q_view = query.permute(0, 2, 1, 3)
        k_view = key.permute(0, 2, 1, 3)
        v_view = value.permute(0, 2, 1, 3)
        g_view = g.permute(0, 2, 1, 3)
        beta_view = beta.permute(0, 2, 1, 3)
    else:
        q_view = query
        k_view = key
        v_view = value
        g_view = g
        beta_view = beta

    batch, num_kv_heads, seq_length, dim_size = q_view.shape
    num_value_heads_v = v_view.shape[1]
    gqa_group = num_value_heads_v // num_kv_heads
    if not (num_value_heads_v % num_kv_heads == 0):
        raise AssertionError(f"GQA: N_v ({num_value_heads_v}) must be divisible by N_kv ({num_kv_heads})")
    if not (dim_size == _HEAD_DIM):
        raise AssertionError(f"only D={_HEAD_DIM} is supported, got D={dim_size}")

    scale_value = float(scale) if scale is not None else dim_size ** -0.5

    if ssm_state_indices is None:
        ssm = torch.arange(batch * seq_length, dtype=torch.int64, device=device)
    else:
        ssm = ssm_state_indices.to(torch.int64)
    if num_accepted_tokens is None:
        na = torch.ones(batch, dtype=torch.int64, device=device)
    else:
        na = num_accepted_tokens.to(torch.int64)

    if layout_qkv == "BSND":
        output = torch.zeros(batch, seq_length, num_value_heads_v, dim_size, dtype=torch.bfloat16, device=device)
    else:
        output = torch.zeros(batch, num_value_heads_v, seq_length, dim_size, dtype=torch.bfloat16, device=device)

    # GQA expansion
    if gqa_group > 1:
        q_exp = q_view.repeat_interleave(gqa_group, dim=1)
        k_exp = k_view.repeat_interleave(gqa_group, dim=1)
    else:
        q_exp = q_view
        k_exp = k_view

    # Cast all inputs to fp32
    q_f32 = q_exp.float()
    k_f32 = k_exp.float()
    v_f32 = v_view.float()
    g_f32 = g_view.float()
    beta_f32 = beta_view[..., 0].float()
    a_log_f32 = a_log_v.float()
    dt_bias_f32 = dt_bias.float()

    # L2 normalise (div form, eps inside sqrt -- matching reference)
    # Two-segment reduction aligned to NPU VF: reduce_sum(pre) + reduce_sum(post)
    q_sq = (q_f32[..., :_VL] * q_f32[..., :_VL]).sum(dim=-1, keepdim=True) + \
           (q_f32[..., _VL:] * q_f32[..., _VL:]).sum(dim=-1, keepdim=True)
    k_sq = (k_f32[..., :_VL] * k_f32[..., :_VL]).sum(dim=-1, keepdim=True) + \
           (k_f32[..., _VL:] * k_f32[..., _VL:]).sum(dim=-1, keepdim=True)
    q_scaled = (q_f32 / torch.sqrt(q_sq + _L2_EPS)) * scale_value
    k_norm = k_f32 / torch.sqrt(k_sq + _L2_EPS)

    # Activate gates (all fp32)
    alpha = torch.exp(a_log_f32)
    gate_input = g_f32 + dt_bias_f32.unsqueeze(0).unsqueeze(2)
    gate = _sigmoid(alpha.reshape(1, -1, 1, 1) * gate_input)
    decay = gate * float(lower_bound)
    d_actual = torch.exp(decay)

    beta_act = _sigmoid(beta_f32)

    # Sequential token scan
    base = torch.arange(batch, device=device) * seq_length
    init_idx = ssm[base + na - 1]
    state_work = state[init_idx, :, :, :].clone()

    for t in range(seq_length):
        k_t = k_norm[:, :, t, :]
        q_t = q_scaled[:, :, t, :]
        d_t = d_actual[:, :, t, :]
        v_t = v_f32[:, :, t, :]
        bt = beta_act[:, :, t]

        # Two-segment reduction aligned to NPU VF: reduce_sum(pre + post)
        _prod = state_work * d_t.unsqueeze(2) * k_t.unsqueeze(2)
        sk = (_prod[..., :_VL] + _prod[..., _VL:]).sum(dim=-1)  # (B, N_v, D)

        delta = (v_t - sk) * bt.unsqueeze(-1)                              # (B, N_v, D)

        state_new = state_work * d_t.unsqueeze(2) + delta.unsqueeze(-1) * k_t.unsqueeze(2)

        # Two-segment reduction aligned to NPU VF: reduce_sum(pre + post)
        _snq = state_new * q_t.unsqueeze(2)
        out_t = (_snq[..., :_VL] + _snq[..., _VL:]).sum(dim=-1)     # (B, N_v, D)

        state_work = state_new

        if layout_qkv == "BSND":
            output[:, t, :, :] = out_t.to(torch.bfloat16)
        else:
            output[:, :, t, :] = out_t.to(torch.bfloat16)

        snap_idx = ssm[base + t]
        state[snap_idx, :, :, :] = state_work

    return state, output


def _fused_recurrent_varlen_cpu(query, key, value, state, beta, g, scale,
                                a_log_v2, dt_bias, lower_bound, layout_qkv,
                                cu_seqlens):
    """TND varlen reference: per-sequence fixed-length runs, state per sequence.

    Sequences are independent (state pool slot == sequence index, updated in
    place); the packed output keeps the input layout.
    """
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"cu_seqlens must be int32/int64, got {cu_seqlens.dtype}")
    if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be 1-D [N+1] with N >= 1")
    if query.shape[0] != 1:
        raise ValueError(f"varlen requires packed batch size 1, got B={query.shape[0]}")
    cu_list = cu_seqlens.tolist()
    if cu_list[0] != 0:
        raise ValueError("cu_seqlens[0] must be 0")
    if any(b < a for a, b in zip(cu_list, cu_list[1:])):
        raise ValueError("cu_seqlens must be non-decreasing")
    token_count = query.shape[1] if layout_qkv == "BSND" else query.shape[2]
    if cu_list[-1] != token_count:
        raise ValueError(f"cu_seqlens[-1] must equal T={token_count}, got {cu_list[-1]}")
    num_seqs = len(cu_list) - 1
    num_value_heads_v_v = value.shape[2] if layout_qkv == "BSND" else value.shape[1]
    dim_size_v = query.shape[-1]
    # Same per-token snapshot pool as the fixed path: sequence i reads its
    # incoming state from slot cu[i] and writes state[cu[i]:cu[i+1]].
    if not (state.shape[0] >= token_count):
        raise AssertionError(f"state pool must hold per-token slots (>= T={token_count})")
    if not (tuple(state.shape[1:]) == (num_value_heads_v_v, _HEAD_DIM, _HEAD_DIM)):
        raise AssertionError(
            f"state must be (pool,{num_value_heads_v_v},{_HEAD_DIM},{_HEAD_DIM}), got {tuple(state.shape)}")

    def sl(t, lo, hi):
        return t[:, lo:hi] if layout_qkv == "BSND" else t[:, :, lo:hi]

    if layout_qkv == "BSND":
        output = torch.zeros(1, token_count, num_value_heads_v_v, dim_size_v, dtype=torch.bfloat16, device=state.device)
    else:
        output = torch.zeros(1, num_value_heads_v_v, token_count, dim_size_v, dtype=torch.bfloat16, device=state.device)

    for i in range(num_seqs):
        bos, eos = cu_list[i], cu_list[i + 1]
        if eos <= bos:
            raise ValueError(f"sequence {i} is empty")
        _, out_i = fused_recurrent_kda_golden_cpu(
            sl(query, bos, eos), sl(key, bos, eos), sl(value, bos, eos),
            state[bos:eos], sl(beta, bos, eos), sl(g, bos, eos),
            scale, a_log_v2, dt_bias, lower_bound, layout_qkv)
        if layout_qkv == "BSND":
            output[:, bos:eos] = out_i
        else:
            output[:, :, bos:eos] = out_i
    return state, output
