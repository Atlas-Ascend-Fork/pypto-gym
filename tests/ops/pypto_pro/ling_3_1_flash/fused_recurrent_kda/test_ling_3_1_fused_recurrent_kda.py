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

"""Minimal fused_recurrent_kda delivery test: BSND snapshot.

The BSND case compares the snapshot kernel against the CPU FP32 golden.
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

from ling_3_1_fused_recurrent_kda_golden import (
    fused_recurrent_kda_golden_cpu,
)

from ops.pypto_pro.ling_3_1_flash.fused_recurrent_kda.fused_recurrent_kda_impl import (
    fused_recurrent_kda_wrapper,
)

_DEVICE_ID = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
DEV = torch.device(f"npu:{_DEVICE_ID}")
D = 128
SCALE = D ** -0.5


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


def _dense_inputs(batch=1, seq_len=4, num_key_heads=1, num_value_heads=2, lb=-1.0, seed=42):
    torch.manual_seed(seed)
    q = (torch.randn(batch, seq_len, num_key_heads, D) * 1.0).to(torch.bfloat16)
    k = (torch.randn(batch, seq_len, num_key_heads, D) * 1.0).to(torch.bfloat16)
    v = (torch.randn(batch, seq_len, num_value_heads, D) * 1.0).to(torch.bfloat16)
    g = (torch.randn(batch, seq_len, num_value_heads, D) * 1.0).to(torch.bfloat16)
    beta = (torch.randn(batch, seq_len, num_value_heads, 1) * 1.0).to(torch.bfloat16)
    state = torch.randn(batch * seq_len, num_value_heads, D, D, dtype=torch.float32) * 0.1
    a_log = (torch.randn(num_value_heads, dtype=torch.float32) * 0.5).clamp(-5.0, 5.0)
    dt_bias = torch.randn(num_value_heads, D, dtype=torch.float32) * 0.5
    inputs = (q, k, v, state, beta, g, a_log, dt_bias, lb)
    return inputs


@pytest.mark.soc("950")
def test_fused_recurrent_kda_bsnd():
    torch.npu.set_device(_DEVICE_ID)
    q, k, v, state, beta, g, a_log, dt_bias, lb = _dense_inputs()
    cpu_state, cpu_out = fused_recurrent_kda_golden_cpu(
        q, k, v, state.clone(), beta, g, SCALE, a_log, dt_bias, lb, "BSND")
    np_state, np_out = fused_recurrent_kda_wrapper(
        q.to(DEV), k.to(DEV), v.to(DEV), state.clone().to(DEV), beta.to(DEV),
        g.to(DEV), SCALE, a_log.to(DEV), dt_bias.to(DEV), lb, "BSND")
    torch.npu.synchronize()
    _check(np_out, cpu_out, 2 ** -7, 1e-3, "fused_recurrent_kda BSND out")
    _check(np_state, cpu_state, 1e-5, 1e-5, "fused_recurrent_kda BSND state")
