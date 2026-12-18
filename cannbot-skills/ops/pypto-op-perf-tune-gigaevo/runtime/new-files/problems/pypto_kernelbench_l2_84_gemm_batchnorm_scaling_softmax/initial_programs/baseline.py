# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""FP32 Linear, training BatchNorm, scalar scale, Softmax; tile-only seed.
"""
import os

import pypto
import torch
import torch_npu  # noqa: F401

global_run_mode = pypto.RunMode.NPU
_M = 64
_K = 256
_N = 256
CUBE_M_L0 = 32
CUBE_M_L1 = 64
CUBE_K_L0 = 32
CUBE_K_L1 = 64
CUBE_N_L0 = 64
CUBE_N_L1 = 64
LINEAR_VEC_M = 4
LINEAR_VEC_N = 64
BN_VEC_M = 64
BN_VEC_N = 32
SOFTMAX_VEC_M = 4
SOFTMAX_VEC_N = 64


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def full_chain_kernel(
    x: pypto.Tensor([_M, _K], pypto.DT_FP32),
    weight: pypto.Tensor([_N, _K], pypto.DT_FP32),
    bias: pypto.Tensor([_N], pypto.DT_FP32),
    gamma: pypto.Tensor([_N], pypto.DT_FP32),
    beta: pypto.Tensor([_N], pypto.DT_FP32),
    scale: pypto.Tensor([1], pypto.DT_FP32),
    scratch: pypto.Tensor([_M, _N], pypto.DT_FP32),
    out: pypto.Tensor([_M, _N], pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([CUBE_M_L0, CUBE_M_L1], [CUBE_K_L0, CUBE_K_L1], [CUBE_N_L0, CUBE_N_L1])
    product = pypto.matmul(x, weight, pypto.DT_FP32, b_trans=True)
    pypto.set_pass_options(sg_set_scope=1)
    pypto.set_vec_tile_shapes(LINEAR_VEC_M, LINEAR_VEC_N)
    linear = pypto.add(product, pypto.reshape(bias, [1, _N]))
    pypto.set_vec_tile_shapes(BN_VEC_N, BN_VEC_M)
    linear_t = pypto.transpose(linear, 0, 1)
    mean_t = pypto.mul(pypto.sum(linear_t, -1, keepdim=True), 1.0 / _M)
    centered_t = pypto.sub(linear_t, mean_t)
    variance_t = pypto.mul(pypto.sum(pypto.mul(centered_t, centered_t), -1, keepdim=True), 1.0 / _M)
    normalized_t = pypto.div(centered_t, pypto.sqrt(pypto.add(variance_t, 1e-5)))
    affine_t = pypto.add(pypto.mul(normalized_t, pypto.reshape(gamma, [_N, 1])), pypto.reshape(beta, [_N, 1]))
    scaled_t = pypto.mul(affine_t, pypto.reshape(scale, [1, 1]))
    pypto.set_vec_tile_shapes(BN_VEC_M, BN_VEC_N)
    scaled = pypto.transpose(scaled_t, 0, 1)
    pypto.assemble(scaled, [0, 0], scratch)
    pypto.set_pass_options(sg_set_scope=2)
    pypto.set_vec_tile_shapes(SOFTMAX_VEC_M, SOFTMAX_VEC_N)
    stable = pypto.sub(scratch, pypto.amax(scratch, -1, keepdim=True))
    exponential = pypto.exp(stable)
    result = pypto.div(exponential, pypto.sum(exponential, -1, keepdim=True))
    out[:] = result


def entrypoint():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"

    def make_inputs():
        gen = torch.Generator(device=device).manual_seed(84)
        return {
            "x": torch.rand((_M, _K), dtype=torch.float32, device=device, generator=gen),
            "weight": torch.empty((_N, _K), dtype=torch.float32, device=device).uniform_(
                -0.03125, 0.03125, generator=gen
            ),
            "bias": torch.empty((_N,), dtype=torch.float32, device=device).uniform_(-0.03125, 0.03125, generator=gen),
            "gamma": torch.ones((_N,), dtype=torch.float32, device=device),
            "beta": torch.zeros((_N,), dtype=torch.float32, device=device),
            "scale": torch.ones((1,), dtype=torch.float32, device=device),
            "scratch": torch.empty((_M, _N), dtype=torch.float32, device=device),
            "out": torch.empty((_M, _N), dtype=torch.float32, device=device),
        }

    def call_kernel(inputs):
        full_chain_kernel(
            inputs['x'], inputs['weight'], inputs['bias'], inputs['gamma'], inputs['beta'],
            inputs['scale'], inputs['scratch'], inputs['out']
        )
        torch.npu.synchronize()
        return inputs['out']
    return make_inputs, call_kernel
