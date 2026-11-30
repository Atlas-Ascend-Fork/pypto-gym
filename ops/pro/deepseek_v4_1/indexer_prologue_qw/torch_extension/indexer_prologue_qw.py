# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Public Torch frontend for the precompiled IndexerPrologueQw operator."""
import math

import torch

SOFTMAX_SCALE = 0.08838834764831845


def indexer_prologue_qw(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                        softmax_scale=SOFTMAX_SCALE):
    """Return ``(q, descale_q, w)`` for the fused indexer prologue.

    Runs the installed ACLNN binary on the current NPU stream; the three
    outputs are allocated internally. ``x`` is BF16 ``[>=T,5120]`` (extra rows
    are ignored), ``qr`` is E4M3/uint8 ``[T,1280]``, ``wqb``/``ww`` are
    FRACTAL_NZ weights, ``descale_*`` are E8M0/uint8 block scales and
    ``rope_sin``/``rope_cos`` are FP32 ``[T,64]`` tables. The operator provides
    forward computation only.
    """
    if (isinstance(softmax_scale, bool) or
            not isinstance(softmax_scale, (int, float)) or
            not math.isfinite(softmax_scale)):
        raise ValueError('softmax_scale must be a finite scalar')
    return torch.ops.pypto_gym.indexer_prologue_qw.default(
        x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
        softmax_scale=float(softmax_scale))
