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

"""FlashKda（融合 TND varlen，单次 launch）典型精度验收。

调用入口统一通过 ``tests/common/op_caller.get_op_caller`` 选择：

* ``--mode jit``    —— dev ``flash_kda_impl.flash_kda_wrapper``；
* ``--mode aclnn``  —— 编译出的 ``aclnn_bridge_flash_kda``；
* ``--mode torch``  —— 已安装 run 包的 ``pypto_gym.flash_kda``。

保留 3 个典型精度用例：tail/GQA、R 上限、packed BSND 混合尾段，均与
CPU FP32 参考实现对拍，并检查输出前后 guard 区。

    pytest ops/pro/ling_3_1_flash/flash_kda/tests/test_flash_kda.py --mode torch -q
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch_npu  # Register the NPU backend.

from op_caller import get_op_caller

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_flash_kda = get_op_caller(
    "flash_kda",
    jit_module="ops.pypto_pro.ling_3_1_flash.flash_kda.flash_kda_impl",
    jit_attr="flash_kda_wrapper",
)

pytestmark = pytest.mark.soc('950')

HEAD_D = 128


def _build_varlen_inputs(segs, n_k, n_v, seed=0, lb=-5.0, state_scale=0.1):
    """Packed TND input pack on CPU: [1,T,H,D] bf16 + cu int64 + states [N,Nv,D,D]."""
    torch.manual_seed(seed)
    D = HEAD_D
    T = sum(segs)
    N = len(segs)
    q = (torch.randn(1, T, n_k, D, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    k = (torch.randn(1, T, n_k, D, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    v = (torch.randn(1, T, n_v, D, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    g = torch.randn(1, T, n_v, D, dtype=torch.float32).to(torch.bfloat16)
    beta = (torch.randn(1, T, n_v, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(segs), dim=0).tolist()),
                      dtype=torch.int64)
    initial_state = torch.randn(N, n_v, D, D, dtype=torch.float32) * state_scale
    a_log = torch.randn(n_v, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(n_v, D, dtype=torch.float32) * 0.1
    args = [q, k, v, g, beta, cu, initial_state, a_log, dt_bias]
    kwargs = {"scale": D ** -0.5, "lower_bound": lb}
    return args, kwargs


# CPU reference; its state uses [K,V] order.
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
        cu_seqlens: optional packed sequence boundaries.

    Returns:
        (out, final_state): out FP32 same layout as inputs (BSND (B,S,Nv,D) /
        BNSD (B,Nv,S,D)); final_state fp32 (B,Nv,D,D), fresh tensor.
    """
    assert layout_qkv in ("BSND", "BNSD"), f"layout_qkv must be BSND or BNSD, got {layout_qkv!r}"

    # Normalize to canonical BSND (B, S, H, D) semantics; BNSD only changes axis order.
    if layout_qkv == "BNSD":
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        g = g.transpose(1, 2)
        beta = beta.transpose(1, 2)

    B, S, Nk, D = q.shape
    Nv = v.shape[2]
    C = _CHUNK
    assert D == _HEAD_DIM, f"flash_kda supports only D={_HEAD_DIM}, got {D}"
    assert Nv % Nk == 0, f"GQA requires Nv % Nk == 0, got Nv={Nv}, Nk={Nk}"

    scale = float(scale)
    lower_bound = float(lower_bound)

    if cu_seqlens is not None:
        return _golden_varlen_bsnd(q, k, v, g, beta, scale, initial_state,
                                   a_log, dt_bias, lower_bound, cu_seqlens)

    assert S % C == 0, f"S must be a multiple of {C}"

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
    T = q.shape[1]
    if cu_list[-1] != T:
        raise ValueError(f"cu_seqlens[-1] must equal T={T}, got {cu_list[-1]}")
    N = len(cu_list) - 1
    Nv = v.shape[2]
    D = q.shape[3]
    if initial_state is not None:
        assert tuple(initial_state.shape) == (N, Nv, D, D), \
            f"initial_state must be (N,{Nv},{D},{D}) for varlen"
        assert initial_state.dtype == torch.float32

    out = torch.empty(1, T, Nv, D, dtype=torch.float32)
    st_in = (torch.zeros(N, Nv, D, D, dtype=torch.float32)
             if initial_state is None else initial_state.to(torch.float32).clone())
    final_state = torch.empty(N, Nv, D, D, dtype=torch.float32)

    neg_inf = float("-inf")
    for n in range(N):
        bos, eos = cu_list[n], cu_list[n + 1]
        slen = eos - bos
        padded_len_v = ((slen + _CHUNK - 1) // _CHUNK) * _CHUNK

        def _pad(t, fill, padded_len, start, stop):
            p = torch.full((1, padded_len) + tuple(t.shape[2:]), fill,
                           dtype=torch.float32)
            p[:, :stop - start] = t[:, start:stop].to(torch.float32)
            return p

        q32 = _pad(q, 0.0, padded_len_v, bos, eos)
        k32 = _pad(k, 0.0, padded_len_v, bos, eos)
        v32 = _pad(v, 0.0, padded_len_v, bos, eos)
        g32 = _pad(g, neg_inf, padded_len_v, bos, eos)
        beta32 = _pad(beta, 0.0, padded_len_v, bos, eos)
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
    B, S, Nk, D = q32.shape
    Nv = v32.shape[2]
    C = _CHUNK
    assert D == _HEAD_DIM, f"flash_kda supports only D={_HEAD_DIM}, got {D}"
    assert S % C == 0, f"S must be a multiple of {C}"
    assert Nv % Nk == 0, f"GQA requires Nv % Nk == 0, got Nv={Nv}, Nk={Nk}"
    nc = S // C

    scale = float(scale)
    lower_bound = float(lower_bound)

    # (1) gate activation (fp32)
    gate = lower_bound * torch.sigmoid(
        torch.exp(a_log32.reshape(1, 1, Nv, 1)) *
        (g32 + dt_bias32.reshape(1, 1, Nv, D))
    )  # (B,S,Nv,D), values in [lower_bound, 0]

    # (2) chunk-local cumulative sum over l (resets every C rows), fp32
    # NOTE: (B,S,Nv,D) -> (B,Nv,S,D) -> (B,Nv,nc,C,D); a plain reshape would reorder
    # the (seq, head) axes whenever Nv > 1.
    gate_c = gate.permute(0, 2, 1, 3).reshape(B, Nv, nc, C, D)
    cs = torch.cumsum(gate_c, dim=3)  # (B,Nv,nc,C,D)

    # (3) row-L2 normalize q/k: div form, fp32 accumulate, result stored bf16
    qn32 = q32 / (q32.square().sum(-1, keepdim=True).sqrt() + _L2_EPS)
    kn32 = k32 / (k32.square().sum(-1, keepdim=True).sqrt() + _L2_EPS)
    qn = _bf16_round(qn32)  # (B,S,Nk,D)
    kn = _bf16_round(kn32)  # (B,S,Nk,D)

    # GQA: value head hv shares key head hk = hv // (Nv//Nk)
    heads_per_key_head = Nv // Nk
    hk_idx = torch.arange(Nv) // heads_per_key_head
    qn_v = qn[:, :, hk_idx, :].permute(0, 2, 1, 3).reshape(B, Nv, nc, C, D)
    kn_v = kn[:, :, hk_idx, :].permute(0, 2, 1, 3).reshape(B, Nv, nc, C, D)
    v_c = v32.permute(0, 2, 1, 3).reshape(B, Nv, nc, C, D)

    # (7) beta_s = sigmoid(beta) (fp32)
    beta_s = torch.sigmoid(beta32).permute(0, 2, 1).reshape(
        B, Nv, nc, C, 1)  # (B,Nv,nc,C,1)

    # (4) Qd / (5) Kr / (6) gamma
    qd = _bf16_round(qn_v * torch.exp(cs) * scale)                    # (B,Nv,nc,C,D)
    cs_last = cs[:, :, :, -1:, :]
    kr = _bf16_round(kn_v * torch.exp(cs_last - cs))                  # (B,Nv,nc,C,D)
    gam = torch.exp(cs_last).squeeze(3)                               # (B,Nv,nc,D)

    # (8) KKT with the reference block-relative per-D operands (overflow-safe)
    kkt_full = torch.zeros((B, Nv, nc, C, C), dtype=torch.float32)
    mqk_full = torch.zeros_like(kkt_full)
    row_block = C // 4                                # 16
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
    strict_lower = torch.tril(torch.ones(C, C, dtype=torch.bool), diagonal=-1)
    t_mat = kkt_full.masked_fill(~strict_lower, 0.0)
    # reference realization: inverse uses the row-beta-weighted strictly-lower matrix
    t_beta = t_mat * beta_s

    # (9) Inv = (I + T_beta)^{-1} realized as 64-term Neumann series sum_{k=0..63} (-T_beta)^k
    p = -t_beta
    inv = torch.eye(C, dtype=p.dtype).reshape(1, 1, 1, C, C).expand_as(p)
    acc = p
    for _ in range(63):
        inv = inv + acc
        acc = torch.matmul(acc, p)

    # (10) W (K side -beta) / (11) Upre (V side +beta)
    d_left = kn_v * torch.exp(cs)                    # decayed K (forward), safe (cs <= 0)
    w = _bf16_round(torch.matmul(inv, (-beta_s) * d_left))     # (B,Nv,nc,C,D)
    upre = _bf16_round(torch.matmul(inv, beta_s * v_c))        # (B,Nv,nc,C,D)

    # (12) Mqk: causal incl. diagonal, scale * qn*kn*exp(cs[r]-cs[l])
    causal = torch.tril(torch.ones(C, C, dtype=torch.bool), diagonal=0)
    mqk = _bf16_round(mqk_full.masked_fill(~causal, 0.0))      # (B,Nv,nc,C,C)

    # ---- Stage-2 chunked recurrent state passing (fp32 state) ----
    # State orientation follows the canonical KDA reference ref_kda.naive_chunk_kda:
    # state S[K, V] with rows = key dim, cols = value dim. Update:
    # S <- gam*S + Kr^T @ U  (SPEC's literal "U^T @ Kr" transposed to (K,V)).
    state = initial_state.to(torch.float32).clone()            # (B,Nv,K,V) fp32
    out_c = torch.empty((B, Nv, nc, C, D), dtype=torch.float32)
    for c in range(nc):
        # (13) U = Upre + W@S (bf16-rounded); U is (C, V)
        u = _bf16_round(upre[:, :, c] + torch.matmul(w[:, :, c], state))
        # (14) O = Qd@S + Mqk@U (fp32 acc); CPU golden keeps O in fp32 (no final bf16 cast)
        o = torch.matmul(qd[:, :, c], state) + torch.matmul(mqk[:, :, c], u)
        out_c[:, :, c] = o
        # (15) S <- gam*S + Kr^T@U (gamma per-K-dim decay, fp32; update after output)
        delta = torch.matmul(kr[:, :, c].transpose(-1, -2), u)
        state = gam[:, :, c, :, None] * state + delta

    # ---- output assembly: BSND physical (B,S,Nv,D) ----
    out_bsnd = out_c.permute(0, 2, 3, 1, 4).reshape(B, S, Nv, D).contiguous()
    final_state = state.contiguous()
    return out_bsnd, final_state


# (segs, nk, nv)：每条用例一个完整融合算子调用。
CASES = [
    pytest.param([100, 128, 64, 92], 2, 4, id='tail_chunks_gqa'),
]

# 典型泛化用例：R 上限 64、单 token 段。
GENERALIZATION = [
    pytest.param([1] * 64, 1, 2, torch.int64, -5.0,
                 id='r_max_64_single_token'),
]


def guarded(shape, dtype, device):
    """Allocate with 128-element guard bands on both ends (OOB-write tripwire)."""
    base = torch.full((math.prod(shape) + 256,), 37, dtype=dtype, device=device)
    return base[128:-128].view(shape), base


def check_guards(bases):
    for base in bases:
        assert bool((base[:128] == 37).all()), 'prefix guard overwritten'
        assert bool((base[-128:] == 37).all()), 'suffix guard overwritten'


def guarded_pack(args_cpu, device):
    """Allocate the fixture pack (q,k,v,g,beta,cu,initial,a_log,dt_bias) with guards."""
    T = args_cpu[0].shape[1]
    nk = args_cpu[0].shape[2]
    nv = args_cpu[2].shape[2]
    R = args_cpu[5].numel() - 1
    shapes = [(1, T, nk, HEAD_D), (1, T, nk, HEAD_D), (1, T, nv, HEAD_D),
              (1, T, nv, HEAD_D), (1, T, nv), (R + 1,), (R, nv, HEAD_D, HEAD_D),
              (nv,), (nv, HEAD_D)]
    pairs = [guarded(shape, src.dtype, device) for shape, src in zip(shapes, args_cpu)]
    for view, src in zip((pair[0] for pair in pairs), args_cpu):
        view.copy_(src)
    tensors = [pair[0] for pair in pairs]
    return tensors, [pair[1] for pair in pairs]


def _cpu_golden(args, kwargs, use_state=True):
    initial_kv = args[6].transpose(-1, -2) if use_state else None
    return flash_kda_golden_cpu(
        *args[:5], kwargs["scale"], initial_kv, args[7], args[8],
        kwargs["lower_bound"], "BSND", cu_seqlens=args[5])


@pytest.mark.parametrize('segs,nk,nv', CASES)
def test_fused_tnd_precision(segs, nk, nv, device):
    args_cpu, kwargs = _build_varlen_inputs(segs, nk, nv, seed=7)
    lower_bound = kwargs["lower_bound"]
    scale = kwargs["scale"]

    tensors, bases = guarded_pack(args_cpu, device)
    q, k, v, g, beta, cu, initial, a_log, dt_bias = tensors

    golden = _cpu_golden(args_cpu, kwargs)

    outputs = _flash_kda(q, k, v, g, beta, scale, initial, a_log, dt_bias,
                         lower_bound, cu_seqlens=cu)
    torch.npu.synchronize()

    check_guards(bases)
    _assert_precision_cpu_golden(outputs, golden)


@pytest.mark.parametrize('segs,nk,nv,cu_dtype,lb', GENERALIZATION)
def test_fused_tnd_generalization(segs, nk, nv, cu_dtype, lb, device):
    args_cpu, kwargs = _build_varlen_inputs(segs, nk, nv, seed=7, lb=lb)
    lower_bound = kwargs["lower_bound"]
    scale = kwargs["scale"]

    tensors, bases = guarded_pack(args_cpu, device)
    q, k, v, g, beta, cu, initial, a_log, dt_bias = tensors
    golden = _cpu_golden(args_cpu, kwargs)
    outputs = _flash_kda(q, k, v, g, beta, scale, initial, a_log, dt_bias,
                         lower_bound, cu_seqlens=cu.to(cu_dtype))
    torch.npu.synchronize()

    check_guards(bases)
    state_tol = _TOL_BF16 if lb == 0.0 else _TOL_FP32
    _assert_precision_cpu_golden(outputs, golden, state_tol=state_tol)


# CPU 参考精度预算：每个输出至少 99% 的元素满足指定容差。
# lb=0 无衰减时初态不消失，final_state 使用与 bf16 中间操作数一致的预算。
_TOL_BF16 = (0.0078125, 1e-3)
_TOL_FP32 = (1e-3, 1e-4)


def _assert_precision_cpu_golden(binary_out, golden, label="", state_tol=_TOL_FP32):
    """binary vs 文件内的 CPU FP32 参考实现。

    final_state 按 SPEC 语义是 [Dv,Dk]，golden 返回 [K,V] 方向，故与转置后
    的 golden 比较；初态同理由用例侧转置后喂给二进制（见用例体）。"""
    out_act, state_act = binary_out
    segments = (
        ("out", out_act, golden[0], *_TOL_BF16),
        ("final_state", state_act, golden[1].transpose(-1, -2), *state_tol),
    )
    for name, a, g, rtol, atol in segments:
        a = a.float().cpu()
        g = g.float().cpu()
        assert a.shape == g.shape, \
            f"[{label}] {name}: shape {tuple(a.shape)} != {tuple(g.shape)}"
        diff = (a - g).abs()
        element_ok = diff <= atol + rtol * g.abs()
        ratio = element_ok.float().mean().item()
        assert ratio >= 0.99, (
            f"精度不达标 [{label}]: {name}: matched_ratio={ratio:.6f} < 0.99 "
            f"within atol={atol:g},rtol={rtol:g} "
            f"(fail_elements={int((~element_ok).sum())}, "
            f"max_abs_diff={diff.max().item():.4e})")


# 典型输入：packed BSND，多段混合尾段，对拍 CPU 参考实现。
VARLEN_SPECS = [
    pytest.param('bsnd_rand16',
                 [117, 56, 20, 32, 98, 119, 87, 31, 126, 22, 34, 57, 150, 7,
                  12, 58], 16, 16, -5.0, 103, torch.int64, True,
                 id='bsnd_rand16'),
]


@pytest.mark.parametrize('case_id,segs,nk,nv,lb,seed,cu_dtype,use_state',
                         VARLEN_SPECS)
def test_fused_tnd_matrix(case_id, segs, nk, nv, lb, seed, cu_dtype, use_state,
                          device):
    args_cpu, kwargs = _build_varlen_inputs(segs, nk, nv, seed=seed, lb=lb)
    scale = kwargs["scale"]
    args = [a.to(device) for a in args_cpu]
    cu = args[5].to(cu_dtype)
    init = args[6] if use_state else None
    golden = _cpu_golden(args_cpu, kwargs, use_state)
    binary = _flash_kda(*args[:5], scale, init, args[7], args[8], lb, cu_seqlens=cu)
    torch.npu.synchronize()
    # Without decay the initial state persists; use the bf16 operand budget.
    state_tol = _TOL_BF16 if lb == 0.0 else _TOL_FP32
    _assert_precision_cpu_golden(binary, golden, label=case_id, state_tol=state_tol)
