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

"""Torch frontend for the precompiled FusedRecurrentKda binary.

3-D TND input is normalised here: q/k [T,Nk,D], v/g [T,Nv,D], beta [T,Nv]
is packed to the kernel's 4-D BSND ABI and the output is restored to rank 3.
"""
import torch


def fused_recurrent_kda(query, key, value, state, beta, g, scale, a_log, dt_bias,
                        lower_bound, layout="BSND", cu_seqlens=None):
    if cu_seqlens is None:
        raise ValueError("packed TND delivery requires cu_seqlens")
    if layout not in ("TND", "BSND"):
        raise ValueError(f"layout must be BSND or TND, got {layout!r}")
    out_3d = False
    if query.dim() == 3:
        if key.dim() != 3 or value.dim() != 3 or g.dim() != 3:
            raise ValueError("3-D TND requires rank-3 q/k/v/g")
        if beta.dim() not in (2, 3):
            raise ValueError("3-D TND requires rank-2/3 beta")
        if beta.dim() == 2:
            beta = beta.unsqueeze(0).unsqueeze(-1)
        else:
            if beta.shape[-1] != 1:
                raise ValueError("rank-3 TND beta must have last dim 1")
            beta = beta.unsqueeze(0)
        query = query.unsqueeze(0)
        key = key.unsqueeze(0)
        value = value.unsqueeze(0)
        g = g.unsqueeze(0)
        out_3d = True
    state, output = torch.ops.pypto_gym.fused_recurrent_kda(
        query, key, value, state, beta, g, scale, a_log, dt_bias,
        lower_bound, "BSND", cu_seqlens)
    if out_3d:
        output = output.squeeze(0)
    return state, output
