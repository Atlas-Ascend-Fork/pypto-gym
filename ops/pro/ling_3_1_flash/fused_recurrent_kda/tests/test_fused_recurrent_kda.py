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

"""FusedRecurrentKda binary precision test against the CPU FP32 golden."""

import os
import sys
from pathlib import Path

import pytest
import torch
import torch_npu

from op_caller import get_mode, get_op_caller

_REPO_ROOT = Path(__file__).resolve().parents[5]
_GOLDEN_DIR = _REPO_ROOT / "tests/ops/pypto_pro/ling_3_1_flash/fused_recurrent_kda"
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_GOLDEN_DIR))
from ling_3_1_fused_recurrent_kda_golden import fused_recurrent_kda_golden_cpu

DEVICE = torch.device(f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}")
D = 128
SCALE = D ** -0.5
LOWER_BOUND = -5.0


def _op():
    if get_mode() == "jit":
        pytest.skip("fused_recurrent_kda binary tests require --mode torch or --mode aclnn")
    return get_op_caller("fused_recurrent_kda")


def _make_tnd(segs, nk, nv):
    torch.manual_seed(0)
    t = sum(segs)
    q = torch.randn(1, t, nk, D).to(torch.bfloat16)
    k = torch.randn(1, t, nk, D).to(torch.bfloat16)
    v = torch.randn(1, t, nv, D).to(torch.bfloat16)
    beta = torch.randn(1, t, nv, 1).to(torch.bfloat16)
    g = torch.randn(1, t, nv, D).to(torch.bfloat16)
    state = torch.randn(t, nv, D, D, dtype=torch.float32) * 0.1
    a_log = (torch.randn(nv, dtype=torch.float32) * 0.5).clamp(-5, 5)
    dt_bias = torch.randn(nv, D, dtype=torch.float32) * 0.5
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(segs), 0).tolist()),
                      dtype=torch.int64)
    return q, k, v, state, beta, g, a_log, dt_bias, cu


def _check(actual, expected, kind):
    if kind == "state":
        torch.testing.assert_close(actual.float().cpu(), expected.float(),
                                   rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(actual.float().cpu(), expected.float(),
                                   rtol=2 ** -7, atol=1e-3)


@pytest.mark.soc("950")
def test_tnd_precision():
    op = _op()
    q, k, v, state, beta, g, a_log, dt_bias, cu = _make_tnd([3, 5, 8], 1, 4)
    golden_state, golden_out = fused_recurrent_kda_golden_cpu(
        q, k, v, state.clone(), beta, g, SCALE, a_log, dt_bias, LOWER_BOUND, "BSND",
        cu_seqlens=cu)
    actual_state, actual_out = op(
        q.to(DEVICE), k.to(DEVICE), v.to(DEVICE), state.clone().to(DEVICE),
        beta.to(DEVICE), g.to(DEVICE), SCALE, a_log.to(DEVICE),
        dt_bias.to(DEVICE), LOWER_BOUND, "BSND", cu_seqlens=cu.to(DEVICE))
    _check(actual_out, golden_out, "out")
    _check(actual_state, golden_state, "state")


@pytest.mark.soc("950")
def test_tnd_3d_frontend():
    op = _op()
    q, k, v, state, beta, g, a_log, dt_bias, cu = _make_tnd([3, 5, 8], 1, 4)
    golden_state, golden_out = fused_recurrent_kda_golden_cpu(
        q, k, v, state.clone(), beta, g, SCALE, a_log, dt_bias, LOWER_BOUND, "BSND",
        cu_seqlens=cu)
    actual_state, actual_out = op(
        q[0].to(DEVICE), k[0].to(DEVICE), v[0].to(DEVICE), state.clone().to(DEVICE),
        beta[0].squeeze(-1).to(DEVICE), g[0].to(DEVICE), SCALE, a_log.to(DEVICE),
        dt_bias.to(DEVICE), LOWER_BOUND, "TND", cu_seqlens=cu.to(DEVICE))
    assert actual_out.shape == (q.shape[1], 4, D)
    _check(actual_out, golden_out[0], "out")
    _check(actual_state, golden_state, "state")
