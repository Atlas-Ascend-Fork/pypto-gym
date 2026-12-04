/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_recurrent_kda_infershape.cpp
 * \brief FusedRecurrentKda InferShape / InferDataType.
 *
 * The decode output has exactly the value tensor shape in both dense (BSND/BNSD)
 * and packed TND layouts.
 */

#include <register/op_impl_registry.h>
#include "op_common/log/log.h"

using namespace ge;

namespace ops {
constexpr uint32_t VALUE_INDEX = 2;

static ge::graphStatus InferShapeFusedRecurrentKda(gert::InferShapeContext *context)
{
    OP_CHECK_IF(context == nullptr,
                OP_LOGE("FusedRecurrentKda", "InferShapeContext is nullptr!"), return ge::GRAPH_FAILED);
    const gert::Shape *valueShape = context->GetInputShape(VALUE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueShape);
    gert::Shape *outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *valueShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedRecurrentKda(gert::InferDataTypeContext *context)
{
    OP_CHECK_IF(context == nullptr,
                OP_LOGE("FusedRecurrentKda", "InferDataTypeContext is nullptr!"), return ge::GRAPH_FAILED);
    const auto *valueDesc = context->GetInputDesc(VALUE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDesc);
    context->SetOutputDataType(0, valueDesc->GetDataType());
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedRecurrentKda)
    .InferShape(InferShapeFusedRecurrentKda)
    .InferDataType(InferDataTypeFusedRecurrentKda);
} // namespace ops
