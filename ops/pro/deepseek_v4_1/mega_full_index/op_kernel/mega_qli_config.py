# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile-time geometry shared by Full Index scoring and selection."""

import pypto_pro.language as pl

OPERATION = 0
TILE_N = 128
SHARD_CAPACITY = 4096
FIXED_TOPK = 0
MASK_MODE = 3
RATIO_MODE = 0
F4, E8, BF, F32 = (pl.DT_FP4E2M1, pl.DT_FP8E8M0, pl.DT_BF16, pl.DT_FP32)
I32, U16, U32 = (pl.DT_INT32, pl.DT_UINT16, pl.DT_UINT32)
CANDIDATES_NEG_INF = float("-inf")
CANDIDATES_POS_INF = float("inf")
STREAMING_SELECTION_CHUNK = 8192
GENERIC_MQ = 8
GENERIC_MM = 256
GENERIC_HALF = 128
GENERIC_VEC_N = 128
GEN_ROWS_PER_AIV = GENERIC_MQ // 2
GENERIC_SELECTION_BASE = (
    4 * GENERIC_HALF * GENERIC_VEC_N
    + GEN_ROWS_PER_AIV * 32 * 4
    + 2 * GEN_ROWS_PER_AIV * GENERIC_VEC_N * 2
    + GEN_ROWS_PER_AIV * 32 * 2
)
GENERIC_FORWARD_IDS = [0, 1]
GENERIC_BACKWARD_IDS = [0, 1]
PAGED_PAGE_SIZE = 128
PAGED_TILE_N = 256
PAGED_TOPK = 512
PAGED_HANDOVER_DEPTH = 2
PAGED_VG_IDS = [24, 25]
PAGED_FORWARD_IDS = [0, 1]
PAGED_BACKWARD_IDS = [2, 3]
PAGED_MQ = 6
PAGED_MM = 192
PAGED_HALF = 96
PAGED_KR = 128
PAGED_KN = 256
