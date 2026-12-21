# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared kernel sources for guided-search tests."""

from __future__ import annotations

ROW_IMPL = """\
import pypto

X_TILE = 64


@pypto.frontend.jit(runtime_options={"run_mode": 1})
def toy_wrapper(x, w, bias, out):
    bias_2d = pypto.reshape(bias, [1, 8], inplace=True)
    for t in pypto.loop(16, name="t_loop", unroll_list=[1]):
        pypto.set_pass_options(sg_set_scope=1)
        pypto.set_vec_tile_shapes(1, X_TILE)
        x_row = pypto.view(x, [1, 64], [t, 0], valid_shape=[1, 64])
        xf = pypto.cast(x_row, pypto.DT_FP32)
        pypto.set_pass_options(sg_set_scope=-1)
        pypto.set_cube_tile_shapes([16, 16], [64, 64], [64, 64])
        y = pypto.matmul(xf, w, pypto.DT_FP32)
        y3 = pypto.reshape(y, [1, 2, 4])  # [1, 2, 4]
        y2 = pypto.reshape(y3, [1, 8])
        pypto.assemble(pypto.add(y2, bias_2d), [t, 0], out)
"""
