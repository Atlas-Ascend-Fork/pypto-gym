# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Canonical PyPTO attention op spec — clean factory pattern, module-level
constants, top-level golden. The cleanest shape the skill must handle.

SPEC-ONLY: there is no `main()`. This file exists to exercise shape/golden/tolerance
extraction, not to run as a script.

The kernel body deliberately sets NO tiles. A 4-D (BATCH, HEADS, SEQ, DIM)
attention needs a Cube tile for each matmul and the Vec tile RE-SET before
`mul`/`softmax` and again after the second matmul; legal values depend on the
shape, dtype and the target's UB, so the scaffolder must derive them (see
`references/pypto-guidance.md` rules #4 and #5, and the
`cube_tile`/`vec_tile` legalizers). Calling this factory's kernel without setting tiles
fails with an all-zero Cube tile, so the scaffolder must set them for the shape it is
actually targeting; a fixed set written here would be wrong for every other shape.
"""

# NOTE: do NOT add `from __future__ import annotations` here. PyPTO's frontend
# recognises a Tensor parameter by checking the ANNOTATION OBJECT for `to_tensor`.
# With that import the annotation is stored as a str, which has no such method, so
# every tensor param is reclassified as a plain param and the call fails with
# "Non-tensor parameter 'x' must not be a torch.Tensor" (F00003) before the kernel
# runs. `compile(..., dont_inherit=True)` does not help: it only stops the executor's
# own future flags being inherited, it cannot cancel a declaration written in this file.

import math

import pypto
import torch
import torch_npu  # noqa: F401

# Module-level canonical shape — what the skill extracts as the fallback-0 shape.
BATCH = 2
HEADS = 8
SEQ = 1024
DIM = 128
SCALE = 1.0 / math.sqrt(DIM)   # scaled dot-product attention factor
DTYPE = torch.float16

# Tolerances
ATOL = 1e-2
RTOL = 5e-3

DEVICE_ID = 0
global_run_mode = pypto.RunMode.NPU


def attention_kernel_factory():
    """Return the @jit-decorated kernel; the skill extracts the decorated inner.
    """

    @pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
    def attention_kernel(
        q: pypto.Tensor([], pypto.DT_FP16),
        k: pypto.Tensor([], pypto.DT_FP16),
        v: pypto.Tensor([], pypto.DT_FP16),
        out: pypto.Tensor([], pypto.DT_FP16),
    ):
        # Placeholder body — the skill's golden table maps any kernel taking
        # (q, k, v, out) to scaled_dot_product_attention.
        # scaled dot-product attention: softmax(QK^T / sqrt(D)) V — the
        # 1/sqrt(D) scale is part of the op definition and MUST match the golden
        # (F.scaled_dot_product_attention), otherwise the baseline correctness
        # gate fails on semantics, not on numerics.
        scores = pypto.matmul(q, k, pypto.DT_FP16, b_trans=True)
        scores = pypto.mul(scores, SCALE)        # SCALE = 1/sqrt(DIM)
        weights = pypto.softmax(scores, dim=-1)  # dim is REQUIRED by pypto.softmax
        out[:] = pypto.matmul(weights, v, pypto.DT_FP16)

    return attention_kernel


def attention_golden(q, k, v):
    """Top-level golden — the skill prefers this over the synthesized table."""
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)
