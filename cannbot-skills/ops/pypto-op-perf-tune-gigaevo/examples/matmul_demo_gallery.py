# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""PyPTO matmul demo gallery — 5 kernels in one module, no factory, no golden,
hardcoded 2x2 toy `expected` tensors, argv-peek run_mode capture. Exercises
every fallback path in the skill's extraction step.
"""

# NOTE: do NOT add `from __future__ import annotations` here. PyPTO's frontend
# recognises a Tensor parameter by checking the ANNOTATION OBJECT for `to_tensor`.
# With that import the annotation is stored as a str, which has no such method, so
# every tensor param is reclassified as a plain param and the call fails with
# "Non-tensor parameter 'x' must not be a torch.Tensor" (F00003) before the kernel
# runs. `compile(..., dont_inherit=True)` does not help: it only stops the executor's
# own future flags being inherited, it cannot cancel a declaration written in this file.

import argparse
import sys

import pypto
import torch
import torch_npu  # noqa: F401


def _peek_run_mode_from_argv() -> pypto.RunMode:
    """run_mode is captured at @jit decoration time, so we must peek argv
    before any kernel is defined."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["npu", "sim"], default="npu")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return pypto.RunMode.NPU if args.mode == "npu" else pypto.RunMode.SIM


global_run_mode = _peek_run_mode_from_argv()


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def matmul_kernel(
    a: pypto.Tensor([], pypto.DT_FP32),
    b: pypto.Tensor([], pypto.DT_FP32),
    out: pypto.Tensor([], pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([32, 32], [64, 64], [64, 64])
    out[:] = pypto.matmul(a, b, pypto.DT_FP32)


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def matmul_batch_kernel(
    a: pypto.Tensor([], pypto.DT_FP32),
    b: pypto.Tensor([], pypto.DT_FP32),
    out: pypto.Tensor([], pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([16, 16], [32, 32], [32, 32])
    out[:] = pypto.matmul(a, b, pypto.DT_FP32)


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def matmul_broadcast_kernel(
    a: pypto.Tensor([], pypto.DT_FP32),
    b: pypto.Tensor([], pypto.DT_FP32),
    out: pypto.Tensor([], pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([16, 16], [32, 32], [32, 32])
    out[:] = pypto.matmul(a, b, pypto.DT_FP32)


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def matmul_trans_right_kernel(
    a: pypto.Tensor([], pypto.DT_FP32),
    b: pypto.Tensor([], pypto.DT_FP32),
    out: pypto.Tensor([], pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([16, 16], [32, 32], [32, 32])
    out[:] = pypto.matmul(a, b, pypto.DT_FP32, b_trans=True)


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def matmul_bias_kernel(
    a: pypto.Tensor([], pypto.DT_FP32),
    b: pypto.Tensor([], pypto.DT_FP32),
    bias: pypto.Tensor([], pypto.DT_FP32),
    out: pypto.Tensor([], pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([16, 16], [32, 32], [32, 32])
    out[:] = pypto.matmul(a, b, pypto.DT_FP32, extend_params={"bias_tensor": bias})


def test_matmul():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="npu:0")
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device="npu:0")
    out = torch.empty_like(a)
    matmul_kernel(a, b, out)
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]], device="npu:0")
    if not torch.allclose(out, expected, atol=1e-3, rtol=5e-3):
        raise RuntimeError("matmul kernel output does not match the torch golden")


if __name__ == "__main__":
    test_matmul()
