# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify
# it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file
# except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF
# ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
# FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text
# of the License.
"""Single-launch strict/trusted MoonEP plan for one rank.

The local expert histogram supplies the only row of the demand matrix.
Workspace and public outputs are packed tensors; views are rebuilt
inside the launch.
"""

import pypto_pro.language as pl

from moonep_plan_flow import run_local_plan


@pl.jit(arch="3510", auto_mutex=False, schedmode=1)
def moonep_local_latest_kernel(
    me: pl.DT_INT64,
    workspace: pl.Tensor[[pl.STATIC], pl.DT_INT32],
    tpe: pl.Tensor[[pl.STATIC], pl.DT_INT32],
    topk: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_INT32],
    public: pl.Tensor[[pl.STATIC], pl.DT_INT32],
    padded_dem: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_INT32],
    workers: pl.DT_INT64, epoch: pl.DT_INT64, strict_mode: pl.DT_INT64,
):
    with pl.section_vector():
        run_local_plan(
            me, workspace, tpe, topk, public, padded_dem, workers, epoch,
            strict_mode,
        )
