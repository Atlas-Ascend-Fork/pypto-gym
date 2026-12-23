# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile-time Q/W projection and quantization geometry."""

BASE_M = 128
D = 128
DR = 64
N_HEADS = 32
DIM = 5120
QLORA = 1280
VL = 64
MX_GROUP = 32
GROUPS = D // MX_GROUP
ROWS_VEC = BASE_M // 2
ENC_REGS = (ROWS_VEC * GROUPS + VL - 1) // VL
AMAX_LEN = ENC_REGS * VL
K0 = 256
NK = QLORA // K0
KW = 256
NWIN = QLORA // KW
STEP_K = KW // K0
SK0 = K0 // MX_GROUP
SQ_ALL = QLORA // MX_GROUP
WK0 = 128
NWK = DIM // WK0
WSW = 320
WSUB = 80
ROWS_RED = 2
SPLIT_T_TILES = 32
SPLIT_W_TILES = 12
HB_K = 16
HPB_K = N_HEADS // HB_K
T_MAX = 262144
FRACTAL_NZ = 29
SOFTMAX_SCALE = 0.08838834764831845
E8M0_BIAS = 127
E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
LUT_LEN = 1088
LUT_REGS = (LUT_LEN + VL - 1) // VL
LUT_SHIFT = 20
DEEP_WQB = 1
WQB_L2_BYPASS = 1
