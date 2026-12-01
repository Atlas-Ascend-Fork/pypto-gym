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

"""Minimal flash_kda delivery test: TND case.

Compares the PyPTO-Pro flash_kda TND wrapper against the pure-torch FP32 CPU
golden.
"""

import os
import sys

import pytest
import torch
import torch_npu

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_REPO_ROOT = _THIS_DIR
while not os.path.isdir(os.path.join(_REPO_ROOT, "src")):
    _PARENT = os.path.dirname(_REPO_ROOT)
    if _PARENT == _REPO_ROOT:
        break
    _REPO_ROOT = _PARENT
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from flash_kda_golden import flash_kda_golden_cpu

from ops.pypto_pro.ling_3_1_flash.flash_kda.flash_kda_impl import (
    flash_kda_wrapper,
)

_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
torch.npu.set_device(_DEVICE_ID)
DEV = torch.device(f"npu:{_DEVICE_ID}")
D = 128
SCALE = D ** -0.5
LOWER_BOUND = -5.0


def _check(actual, expected, rtol, atol, name):
    a = actual.float().cpu()
    g = expected.float().cpu()
    if not (a.shape == g.shape):
        raise AssertionError(f"{name}: shape {tuple(a.shape)} != {tuple(g.shape)}")
    diff = (a - g).abs()
    ok = diff <= atol + rtol * g.abs()
    ratio = ok.float().mean().item()
    if not (ratio >= 0.99):
        raise AssertionError(f"{name}: matched_ratio={ratio:.6f} < 0.99 "
        f"(max_abs={diff.max().item():.3e}, rtol={rtol:g}, atol={atol:g})")


def _tnd_inputs(segs=(63, 65), num_key_heads_v=1, num_value_heads_v=2, seed=7):
    torch.manual_seed(seed)
    token_count = sum(segs)
    num_seqs = len(segs)
    q = (torch.randn(1, token_count, num_key_heads_v, D) * 0.1).to(torch.bfloat16)
    k = (torch.randn(1, token_count, num_key_heads_v, D) * 0.1).to(torch.bfloat16)
    v = (torch.randn(1, token_count, num_value_heads_v, D) * 0.1).to(torch.bfloat16)
    g = (torch.randn(1, token_count, num_value_heads_v, D) * 1.0).to(torch.bfloat16)
    beta = (torch.randn(1, token_count, num_value_heads_v) * 0.5).to(torch.bfloat16)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(segs), 0).tolist()),
                      dtype=torch.int64)
    state = torch.randn(num_seqs, num_value_heads_v, D, D, dtype=torch.float32) * 0.1
    a_log = torch.randn(num_value_heads_v, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(num_value_heads_v, D, dtype=torch.float32) * 0.1
    inputs = (q, k, v, g, beta, cu, state, a_log, dt_bias)
    return inputs


@pytest.mark.soc("950")
def test_flash_kda_tnd():
    q, k, v, g, beta, cu, state, a_log, dt_bias = _tnd_inputs()
    golden = flash_kda_golden_cpu(
        q, k, v, g, beta, SCALE, state, a_log, dt_bias, LOWER_BOUND, "BSND",
        cu_seqlens=cu)
    out = flash_kda_wrapper(
        q[0].to(DEV), k[0].to(DEV), v[0].to(DEV), g[0].to(DEV), beta[0].to(DEV),
        SCALE, state.transpose(-1, -2).to(DEV), a_log.to(DEV), dt_bias.to(DEV),
        LOWER_BOUND, layout_qkv="TND", cu_seqlens=cu.to(DEV))
    torch.npu.synchronize()
    _check(out[0].squeeze(0), golden[0][0], 2 ** -7, 1e-3, "flash_kda TND out")
    _check(out[1], golden[1].transpose(-1, -2), 1e-3, 1e-4, "flash_kda TND state")
