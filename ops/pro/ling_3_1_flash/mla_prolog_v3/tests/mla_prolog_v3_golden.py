# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic BF16 inputs and an independent CPU reference for MLA prolog."""

from functools import lru_cache

import torch


NH = 128
HE = 7168
HCQ = 1536
HCKV = 512
D = 128
DR = 64


@lru_cache(maxsize=1)
def _make_weights():
    rng = torch.Generator().manual_seed(42)
    shapes = ((HE, HCQ), (HCQ, NH * (D + DR)), (NH, D, HCKV), (HE, HCKV + DR))
    return tuple(torch.rand(shape, generator=rng).mul_(0.1).sub_(0.05).bfloat16() for shape in shapes)


def make_inputs(token_shape, cache_mode):
    rng = torch.Generator().manual_seed(7)
    tokens = torch.Size(token_shape).numel()
    token_x = torch.rand((*token_shape, HE), generator=rng).mul_(2).sub_(1).bfloat16()
    gamma_cq = torch.rand(HCQ, generator=rng).add_(0.5).bfloat16()
    gamma_ckv = torch.rand(HCKV, generator=rng).add_(0.5).bfloat16()
    theta = torch.rand((*token_shape, DR // 2), generator=rng).mul_(2).sub_(1).mul_(torch.pi)
    theta = torch.cat((theta, theta), dim=-1)

    capacity = (tokens // 16 + 2) * 16
    if cache_mode == "PA_BSND":
        slots = torch.randperm(capacity, generator=rng)[:tokens]
        cache_index = slots.reshape(token_shape)
        cache_shape = (capacity // 16, 16, 1)
    else:
        slots = torch.arange(tokens, dtype=torch.int64)
        cache_index = None
        cache_shape = (capacity, 1) if cache_mode == "BSND" else (capacity,)
    caches = tuple(torch.full((*cache_shape, width), -13, dtype=torch.bfloat16)
                   for width in (HCKV, DR))
    args = (token_x, *_make_weights(), gamma_cq, gamma_ckv, theta.sin().bfloat16(),
            theta.cos().bfloat16(), *caches, cache_index)
    return args, slots


def rope(x, sin, cos):
    """Rotate adjacent input pairs and return split-half output order."""
    even = x[..., 0::2]
    odd = x[..., 1::2]
    sin_lo, sin_hi = sin.chunk(2, dim=-1)
    cos_lo, cos_hi = cos.chunk(2, dim=-1)
    return torch.cat((even * cos_lo - odd * sin_lo, odd * cos_hi + even * sin_hi), dim=-1)


def _rms_norm(x, gamma, epsilon, scale):
    mean_square = x.square().mean(dim=-1, keepdim=True)
    return x / torch.sqrt(mean_square + epsilon) * gamma.float() * scale


def golden(args, *, rmsnorm_epsilon_cq=1e-5, rmsnorm_epsilon_ckv=1e-5,
           qc_qr_scale=1.0, kc_scale=1.0):
    x, dq, up, uk, dkvkr, gamma_cq, gamma_ckv, sin, cos, *_ = args
    cq = _rms_norm(x.float() @ dq.float(), gamma_cq, rmsnorm_epsilon_cq, qc_qr_scale).bfloat16()
    qcqr = (cq.float() @ up.float()).unflatten(-1, (NH, D + DR))
    qc, qr = qcqr.split((D, DR), dim=-1)
    query = torch.einsum("...hd,hdk->...hk", qc.bfloat16().float(), uk.float())
    query_rope = rope(qr, sin.float().unsqueeze(-2), cos.float().unsqueeze(-2))
    kv, kr = (x.float() @ dkvkr.float()).split((HCKV, DR), dim=-1)
    kv = _rms_norm(kv, gamma_ckv, rmsnorm_epsilon_ckv, kc_scale)
    kr = rope(kr, sin.float(), cos.float())
    return query.bfloat16(), query_rope.bfloat16(), cq, kv.bfloat16(), kr.bfloat16()
