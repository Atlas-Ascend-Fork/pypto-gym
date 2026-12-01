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

"""PyPTO-Pro flash_kda CPU golden reference (higher precision, pure torch).

Pure-CPU FP32 reference with the same mathematical steps and the same documented bf16
narrow-intermediate quantization points (Qd/Kr/Mqk/W/Upre/U).
Properties:
  - pure CPU, no torch_npu, no device selection;
  - bf16 inputs are promoted to fp32 for computation;
  - outputs are returned in FP32 (out is NOT cast back to bf16; final_state is fp32);
  - math semantics are identical.

Golden operation inventory (canonical BSND physical order (B,S,H,D); BNSD is the same
logical tensor with (head, seq) swapped):
  1. gate[b,hv,t,d] = lower_bound * sigmoid(exp(a_log[hv]) * (g[b,t,hv,d] + dt_bias[hv,d]))
  2. cs[b,hv,c,l,d] = chunk-local cumsum over l in [0,64) of gate (resets per chunk), fp32
  3. qn/kn row-L2 div normalize (denom sqrt(sum x^2)+1e-6, fp32 accum, stored bf16)
  4. Qd = bf16(qn*exp(cs)*scale)                  (key head hk = hv // (Nv//Nk))
  5. Kr = bf16(kn*exp(cs[C-1]-cs))
  6. gam = exp(cs[C-1])  (fp32, may underflow to 0)
  7. beta_s = sigmoid(beta)
  8. strictly-lower KKT T[r,l] = sum_d kn[r]*kn[l]*exp(cs[r]-cs[l]) (r>l), built with the
     reference block-relative per-D operands (all exp args <= 0, overflow-safe)
  9. Inv = (I + T_beta)^{-1} via 64-term Neumann series, T_beta = row-beta-weighted T
 10. W = bf16(Inv @ (-beta_s * kn*exp(cs)))       (K side -beta)
 11. Upre = bf16(Inv @ (beta_s * v))              (V side +beta)
 12. Mqk = bf16(causal incl-diag scale*qn*kn*exp(cs[r]-cs[l]))
 13. U = bf16(Upre + W@S)                   (U is (C,V))
 14. O = Qd@S + Mqk@U (fp32 acc); out stays fp32 in this CPU reference
 15. S <- gam*S + Kr^T@U (fp32 (K,V) rows=key cols=value; equivalent to SPEC's literal
     "gam*S + U^T@Kr" transposed to the canonical KDA orientation of
     ref_kda.naive_chunk_kda; update after output; gam per-K dim)

Semantic source: SPEC machine contract + precision red lines and reference
  /home/daiyuwen/code/cann-recipes-infer/ops/cannbot_dsl/flash_kda.py
  (flash_kda() L2072, _run_stage1_body() L1306, _run_stage2_body() L1694).
This file is pure torch; it does NOT import cannbotdsl.
"""

import torch

# ─────────────────────────────────────────────
# CPU Golden 参考实现（更高精度）
# ─────────────────────────────────────────────

_CHUNK = 64          # CHUNK_SIZE (frozen)
_HEAD_DIM = 128      # Dk = Dv = 128 (frozen)
_L2_EPS = 1e-6       # l2 eps (frozen)


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    """Quantize an fp32 tensor to bf16 and promote back to fp32 representation."""
    return x.to(torch.bfloat16).to(torch.float32)


def flash_kda_golden_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    layout_qkv: str,
    cu_seqlens=None,
):
    """FlashKDA forward (Flash Kimi Delta Attention) high-precision CPU reference.

    Args:
        q: query, bf16, BSND (B,S,Nk,D) or BNSD (B,Nk,S,D).
        k: key, bf16, same shape/layout as q.
        v: value, bf16, BSND (B,S,Nv,D) or BNSD (B,Nv,S,D).
        g: raw gate input, bf16, same shape/layout as v.
        beta: raw beta logits, bf16, BSND (B,S,Nv) or BNSD (B,Nv,S).
        scale: float scaling factor.
        initial_state: caller-owned persistent state, fp32 (B,Nv,D,D).
        a_log: per-value-head log-gain, fp32 (Nv,).
        dt_bias: per-head bias, fp32 (Nv,D).
        lower_bound: float in [-5, 0].
        layout_qkv: "BSND" or "BNSD" (physical axis order; semantics identical).
        cu_seqlens: must be None (variable-length not supported).

    Returns:
        (out, final_state): out FP32 same layout as inputs (BSND (B,S,Nv,D) /
        BNSD (B,Nv,S,D)); final_state fp32 (B,Nv,D,D), fresh tensor.
    """
    if not (layout_qkv in ("BSND", "BNSD")):
        raise AssertionError(f"layout_qkv must be BSND or BNSD, got {layout_qkv!r}")

    # Normalize to canonical BSND (B, S, H, D) semantics; BNSD only changes axis order.
    if layout_qkv == "BNSD":
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        g = g.transpose(1, 2)
        beta = beta.transpose(1, 2)

    batch_v, seq_len_v, num_key_heads, head_dim = q.shape
    num_value_heads = v.shape[2]
    chunk_size = _CHUNK
    if not (head_dim == _HEAD_DIM):
        raise AssertionError(f"flash_kda supports only D={_HEAD_DIM}, got {head_dim}")
    if not (num_value_heads % num_key_heads == 0):
        raise AssertionError(f"GQA requires Nv % Nk == 0, got Nv={num_value_heads}, Nk={num_key_heads}")

    scale = float(scale)
    lower_bound = float(lower_bound)

    if cu_seqlens is not None:
        return _golden_varlen_bsnd(q, k, v, g, beta, scale, initial_state,
                                   a_log, dt_bias, lower_bound, cu_seqlens)

    if not (seq_len_v % chunk_size == 0):
        raise AssertionError(f"S must be a multiple of {chunk_size}")

    # ---- fp32 arithmetic domain (inputs may be bf16; promoted here) ----
    q32 = q.to(torch.float32)
    k32 = k.to(torch.float32)
    v32 = v.to(torch.float32)
    g32 = g.to(torch.float32)
    beta32 = beta.to(torch.float32)
    a_log32 = a_log.to(torch.float32)
    dt_bias32 = dt_bias.to(torch.float32)

    out, final_state = _golden_fixed_core(
        q32, k32, v32, g32, beta32, scale, initial_state, a_log32,
        dt_bias32, lower_bound)
    if layout_qkv == "BNSD":
        out = out.transpose(1, 2).contiguous()
    return out, final_state


def _golden_varlen_bsnd(q, k, v, g, beta, scale, initial_state, a_log,
                        dt_bias, lower_bound, cu_seqlens):
    """TND varlen reference: per-sequence fixed-length core over padded segments.

    Mirrors the kernel varlen trick: each segment is zero-padded to a multiple
    of 64 except raw g, whose pad rows are set to -inf so the activated gate is
    exactly 0 (chunk cumsum stays flat and the state/gamma math is untouched);
    the padded output rows are exactly zero and are sliced away.
    """
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"cu_seqlens must be int32/int64, got {cu_seqlens.dtype}")
    if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be 1-D [N+1] with N >= 1")
    cu_list = cu_seqlens.tolist()
    if cu_list[0] != 0:
        raise ValueError("cu_seqlens[0] must be 0")
    if any(b < a_ for a_, b in zip(cu_list, cu_list[1:])):
        raise ValueError("cu_seqlens must be non-decreasing")
    token_count = q.shape[1]
    if cu_list[-1] != token_count:
        raise ValueError(f"cu_seqlens[-1] must equal T={token_count}, got {cu_list[-1]}")
    num_seqs = len(cu_list) - 1
    num_value_heads_v = v.shape[2]
    head_dim_v = q.shape[3]
    if initial_state is not None:
        if not (tuple(initial_state.shape) == (num_seqs, num_value_heads_v, head_dim_v, head_dim_v)):
            raise AssertionError(f"initial_state must be (N,{num_value_heads_v},{head_dim_v},{head_dim_v}) for varlen")
        if not (initial_state.dtype == torch.float32):
            raise AssertionError("")

    out = torch.empty(1, token_count, num_value_heads_v, head_dim_v, dtype=torch.float32)
    st_in = (torch.zeros(num_seqs, num_value_heads_v, head_dim_v, head_dim_v, dtype=torch.float32)
             if initial_state is None else initial_state.to(torch.float32).clone())
    final_state = torch.empty(num_seqs, num_value_heads_v, head_dim_v, head_dim_v, dtype=torch.float32)

    neg_inf = float("-inf")
    for n in range(num_seqs):
        bos, eos = cu_list[n], cu_list[n + 1]
        slen = eos - bos
        padded_len = ((slen + _CHUNK - 1) // _CHUNK) * _CHUNK

        def _pad(t, fill, padded_len_v=padded_len, slen=slen, bos=bos, eos=eos):
            p = torch.full((1, padded_len_v) + tuple(t.shape[2:]), fill, dtype=torch.float32)
            p[:, :slen] = t[:, bos:eos].to(torch.float32)
            return p

        q32 = _pad(q, 0.0)
        k32 = _pad(k, 0.0)
        v32 = _pad(v, 0.0)
        g32 = _pad(g, neg_inf)
        beta32 = _pad(beta, 0.0)
        o_n, fs_n = _golden_fixed_core(
            q32, k32, v32, g32, beta32, scale, st_in[n:n + 1],
            a_log.to(torch.float32), dt_bias.to(torch.float32), lower_bound)
        out[0, bos:eos] = o_n[0, :slen]
        final_state[n] = fs_n[0]
    return out, final_state


def _golden_fixed_core(q32, k32, v32, g32, beta32, scale, initial_state,
                       a_log32, dt_bias32, lower_bound):
    """Fixed-length BSND fp32 core: q/k/v/g/beta [1,S,H,D] fp32, S % 64 == 0.

    Returns (out fp32 [1,S,Nv,D], final_state fp32 [1,Nv,D,D])."""
    batch_v2, seq_len_v2, num_key_heads_v, head_dim_v2 = q32.shape
    num_value_heads_v2 = v32.shape[2]
    chunk_size_v = _CHUNK
    if not (head_dim_v2 == _HEAD_DIM):
        raise AssertionError(f"flash_kda supports only D={_HEAD_DIM}, got {head_dim_v2}")
    if not (seq_len_v2 % chunk_size_v == 0):
        raise AssertionError(f"S must be a multiple of {chunk_size_v}")
    if not (num_value_heads_v2 % num_key_heads_v == 0):
        raise AssertionError(f"GQA requires Nv % Nk == 0, got Nv={num_value_heads_v2}, Nk={num_key_heads_v}")
    nc = seq_len_v2 // chunk_size_v

    scale = float(scale)
    lower_bound = float(lower_bound)

    # (1) gate activation (fp32)
    gate = lower_bound * torch.sigmoid(
        torch.exp(a_log32.reshape(1, 1, num_value_heads_v2, 1)) * \
                  (g32 + dt_bias32.reshape(1, 1, num_value_heads_v2, head_dim_v2))
    )  # (B,S,Nv,D), values in [lower_bound, 0]

    # (2) chunk-local cumulative sum over l (resets every C rows), fp32
    # NOTE: (B,S,Nv,D) -> (B,Nv,S,D) -> (B,Nv,nc,C,D); a plain reshape would reorder
    # the (seq, head) axes whenever Nv > 1.
    gate_c = gate.permute(0, 2, 1, 3).reshape(batch_v2, num_value_heads_v2, nc, chunk_size_v, head_dim_v2)
    cs = torch.cumsum(gate_c, dim=3)  # (B,Nv,nc,C,D)

    # (3) row-L2 normalize q/k: div form, fp32 accumulate, result stored bf16
    qn32 = q32 / (q32.square().sum(-1, keepdim=True).sqrt() + _L2_EPS)
    kn32 = k32 / (k32.square().sum(-1, keepdim=True).sqrt() + _L2_EPS)
    qn = _bf16_round(qn32)  # (B,S,Nk,D)
    kn = _bf16_round(kn32)  # (B,S,Nk,D)

    # GQA: value head hv shares key head hk = hv // (Nv//Nk)
    heads_per_key_head = num_value_heads_v2 // num_key_heads_v
    hk_idx = torch.arange(num_value_heads_v2) // heads_per_key_head
    qn_v = qn[:, :, hk_idx, :].permute(0, 2, 1, 3).reshape(batch_v2, num_value_heads_v2, nc, chunk_size_v, head_dim_v2)
    kn_v = kn[:, :, hk_idx, :].permute(0, 2, 1, 3).reshape(batch_v2, num_value_heads_v2, nc, chunk_size_v, head_dim_v2)
    v_c = v32.permute(0, 2, 1, 3).reshape(batch_v2, num_value_heads_v2, nc, chunk_size_v, head_dim_v2)

    beta_s = torch.sigmoid(beta32).permute(0, 2, 1).reshape(
        batch_v2, num_value_heads_v2, nc, chunk_size_v, 1)  # (B,Nv,nc,C,1)

    # (4) Qd / (5) Kr / (6) gamma
    qd = _bf16_round(qn_v * torch.exp(cs) * scale)                    # (B,Nv,nc,C,D)
    cs_last = cs[:, :, :, -1:, :]
    kr = _bf16_round(kn_v * torch.exp(cs_last - cs))                  # (B,Nv,nc,C,D)
    gam = torch.exp(cs_last).squeeze(3)                               # (B,Nv,nc,D)

    # (8) KKT with the reference block-relative per-D operands (overflow-safe)
    kkt_full = torch.zeros((batch_v2, num_value_heads_v2, nc, chunk_size_v, chunk_size_v), dtype=torch.float32)
    mqk_full = torch.zeros_like(kkt_full)
    row_block = chunk_size_v // 4                                # 16
    for rb in range(4):
        r0 = rb * row_block
        ref = cs[:, :, :, r0, :]                      # (B,Nv,nc,D) row-block base
        cmax = r0 + row_block                         # only lower blocks are materialized
        l_op = (kn_v[:, :, :, r0:r0 + row_block]
                * torch.exp(cs[:, :, :, r0:r0 + row_block] - ref.unsqueeze(3)))   # <= |kn|
        r_op = (kn_v[:, :, :, :cmax]
                * torch.exp(ref.unsqueeze(3) - cs[:, :, :, :cmax]))               # <= |kn|
        kkt_full[:, :, :, r0:r0 + row_block, :cmax] = torch.matmul(
            l_op, r_op.transpose(-1, -2))
        lq_op = (qn_v[:, :, :, r0:r0 + row_block]
                 * torch.exp(cs[:, :, :, r0:r0 + row_block] - ref.unsqueeze(3))
                 * scale)
        mqk_full[:, :, :, r0:r0 + row_block, :cmax] = torch.matmul(
            lq_op, r_op.transpose(-1, -2))
    strict_lower = torch.tril(torch.ones(chunk_size_v, chunk_size_v, dtype=torch.bool), diagonal=-1)
    t_mat = kkt_full.masked_fill(~strict_lower, 0.0)
    # reference realization: inverse uses the row-beta-weighted strictly-lower matrix
    t_beta = t_mat * beta_s

    # (9) Inv = (I + T_beta)^{-1} realized as 64-term Neumann series sum_{k=0..63} (-T_beta)^k
    p = -t_beta
    inv = torch.eye(chunk_size_v, dtype=p.dtype).reshape(1, 1, 1, chunk_size_v, chunk_size_v).expand_as(p)
    acc = p
    for _ in range(63):
        inv = inv + acc
        acc = torch.matmul(acc, p)

    # (10) W (K side -beta) / (11) Upre (V side +beta)
    d_left = kn_v * torch.exp(cs)                    # decayed K (forward), safe (cs <= 0)
    w = _bf16_round(torch.matmul(inv, (-beta_s) * d_left))     # (B,Nv,nc,C,D)
    upre = _bf16_round(torch.matmul(inv, beta_s * v_c))        # (B,Nv,nc,C,D)

    # (12) Mqk: causal incl. diagonal, scale * qn*kn*exp(cs[r]-cs[l])
    causal = torch.tril(torch.ones(chunk_size_v, chunk_size_v, dtype=torch.bool), diagonal=0)
    mqk = _bf16_round(mqk_full.masked_fill(~causal, 0.0))      # (B,Nv,nc,C,C)

    # ---- Stage-2 chunked recurrent state passing (fp32 state) ----
    # State orientation follows the canonical KDA reference ref_kda.naive_chunk_kda:
    # S <- gam*S + Kr^T @ U  (SPEC's literal "U^T @ Kr" transposed to (K,V)).
    state = initial_state.to(torch.float32).clone()            # (B,Nv,K,V) fp32
    out_c = torch.empty((batch_v2, num_value_heads_v2, nc, chunk_size_v, head_dim_v2), dtype=torch.float32)
    for c in range(nc):
        u = _bf16_round(upre[:, :, c] + torch.matmul(w[:, :, c], state))
        # (14) O = Qd@S + Mqk@U (fp32 acc); CPU golden keeps O in fp32 (no final bf16 cast)
        o = torch.matmul(qd[:, :, c], state) + torch.matmul(mqk[:, :, c], u)
        out_c[:, :, c] = o
        # (15) S <- gam*S + Kr^T@U (gamma per-K-dim decay, fp32; update after output)
        delta = torch.matmul(kr[:, :, c].transpose(-1, -2), u)
        state = gam[:, :, c, :, None] * state + delta

    # ---- output assembly: BSND physical (B,S,Nv,D) ----
    out_bsnd = out_c.permute(0, 2, 3, 1, 4).reshape(batch_v2, seq_len_v2, num_value_heads_v2, head_dim_v2).contiguous()
    final_state = state.contiguous()
    return out_bsnd, final_state
