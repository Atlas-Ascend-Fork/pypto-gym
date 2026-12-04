/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_RECURRENT_KDA_TILING_H_
#define FUSED_RECURRENT_KDA_TILING_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedRecurrentKdaTilingData)
TILING_DATA_FIELD_DEF(int64_t, row_block)
TILING_DATA_FIELD_DEF(int64_t, num_row_blocks)
TILING_DATA_FIELD_DEF(int64_t, b)
TILING_DATA_FIELD_DEF(int64_t, t)
TILING_DATA_FIELD_DEF(int64_t, r)
TILING_DATA_FIELD_DEF(int64_t, pool)
TILING_DATA_FIELD_DEF(int64_t, n_k)
TILING_DATA_FIELD_DEF(int64_t, n_v)
TILING_DATA_FIELD_DEF(int64_t, gqa_group)
TILING_DATA_FIELD_DEF(float, scale)
TILING_DATA_FIELD_DEF(float, lower_bound)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(FusedRecurrentKda, FusedRecurrentKdaTilingData)

} // namespace optiling

#endif // FUSED_RECURRENT_KDA_TILING_H_
