# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""PyPTO GELU op — shapes are argparse defaults, golden is an inline lambda
to `compare(...)`. Exercises the skill's shape-from-argparse fallback and
tolerance-from-call-site fallback.
"""

# NOTE: do NOT add `from __future__ import annotations` here. PyPTO's frontend
# recognises a Tensor parameter by checking the ANNOTATION OBJECT for `to_tensor`.
# With that import the annotation is stored as a str, which has no such method, so
# every tensor param is reclassified as a plain param and the call fails with
# "Non-tensor parameter 'x' must not be a torch.Tensor" (F00003) before the kernel
# runs. `compile(..., dont_inherit=True)` does not help: it only stops the executor's
# own future flags being inherited, it cannot cancel a declaration written in this file.

import argparse

import pypto
import torch
import torch_npu  # noqa: F401

global_run_mode = pypto.RunMode.NPU


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def gelu_kernel(
    x: pypto.Tensor([], pypto.DT_FP32),
    out: pypto.Tensor([], pypto.DT_FP32),
):
    # pypto.gelu does NOT exist — express GELU with real ops (sigmoid approximation).
    out[:] = pypto.mul(x, pypto.sigmoid(pypto.mul(x, 1.702)))


def compare(actual, expected, atol=2e-3, rtol=1e-3):
    return torch.allclose(actual, expected, atol=atol, rtol=rtol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dim", type=int, default=4096)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    torch.npu.set_device(args.device_id)
    device = f"npu:{args.device_id}"
    x = torch.randn(args.batch, args.dim, device=device)
    out = torch.empty_like(x)
    # One Vec tile per OUTPUT DIMENSION, and the output here is 2-D. With none set the
    # compiler sees rank 0 against output rank 2 and fails in MULS with
    # "Tile shape size 0 is not matched the output shape size 2" (PASS_INNER_ERROR /
    # F4FFFF). Tiling one row at a time keeps the live buffers small; the right
    # tile is a function of the shape, dtype and the target's UB, so validate it
    # per target rather than copying these numbers.
    pypto.set_vec_tile_shapes(1, args.dim)
    gelu_kernel(x, out)
    # golden matches the kernel's sigmoid-approximation form (exact GELU needs erf/tanh,
    # which pypto does not expose)
    expected = x * torch.sigmoid(x * 1.702)
    if not compare(out, expected, atol=2e-3, rtol=1e-3):
        raise RuntimeError("GELU kernel output does not match the torch golden")


if __name__ == "__main__":
    main()
