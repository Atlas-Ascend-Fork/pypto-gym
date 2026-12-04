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

"""Torch frontend for the precompiled FlashKda binary (fused TND varlen).

入参与 dev ``flash_kda_wrapper`` 一一对应（仅 ``layout_qkv`` 固定 "BSND"），
并复刻其三项 host 侧便利语义：

* ``cu_seqlens`` 自动转到算子设备并统一为 int64（int32 输入就地转换）；
* ``initial_state=None`` 自动零初始化（[R,Nv,D,D] 零种子）；
* TND 3-D 形态（``q`` 等 rank-3）自动打包为 ``[1,T,H,D]``——TND 与 packed
  BSND+cu 走同一 kernel，位等价。
"""
import torch


def flash_kda(q, k, v, g, beta, scale, initial_state, a_log, dt_bias,
              lower_bound, layout_qkv="BSND", cu_seqlens=None):
    if layout_qkv != "BSND":
        raise ValueError("flash_kda binary delivery supports layout_qkv='BSND' only")
    if cu_seqlens is None:
        raise ValueError("flash_kda binary delivery requires cu_seqlens")
    if q.dim() == 3:                       # TND 3-D 形态：打包为 [1,T,H,D]
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
    cu_seqlens = cu_seqlens.to(device=q.device, dtype=torch.int64)
    if initial_state is None:              # wrapper None 语义：零种子
        initial_state = torch.zeros(cu_seqlens.numel() - 1, g.shape[2],
                                    g.shape[3], g.shape[3],
                                    dtype=torch.float32, device=q.device)
    return torch.ops.pypto_gym.flash_kda(q, k, v, g, beta, initial_state, a_log,
                                         dt_bias, cu_seqlens, scale, lower_bound)
