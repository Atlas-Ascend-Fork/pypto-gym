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
 * \file flash_kda_infershape.cpp
 * \brief FlashKda InferShape / InferDataType (fused TND varlen).
 *
 * The kernel pads every sequence to 64-token chunks on-chip, so the public
 * outputs keep the true token count T (the padded worst case P lives only in
 * the internal workspace).
 */

#include <register/op_impl_registry.h>
#include "op_common/log/log.h"

using namespace ge;

namespace ops {
constexpr uint32_t CU_INDEX = 8;
constexpr uint32_t G_INDEX = 3;
constexpr uint32_t INIT_INDEX = 5;

static ge::graphStatus InferShapeFlashKda(gert::InferShapeContext *context)
{
    OP_CHECK_IF(context == nullptr,
                OP_LOGE("FlashKda", "InferShapeContext is nullptr!"), return ge::GRAPH_FAILED);
    const gert::Shape *gShape = context->GetInputShape(G_INDEX);
    const gert::Shape *cuShape = context->GetInputShape(CU_INDEX);
    const gert::Shape *initShape = context->GetInputShape(INIT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cuShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, initShape);
    OP_CHECK_IF(gShape->GetDimNum() != 4 || cuShape->GetDimNum() != 1 || initShape->GetDimNum() != 4,
                OP_LOGE(context->GetNodeName(), "TND requires rank-4 g/initial_state and rank-1 cu."),
                return ge::GRAPH_FAILED);
    const int64_t t = gShape->GetDim(1);
    const int64_t nv = gShape->GetDim(2);
    const int64_t d = gShape->GetDim(3);
    const int64_t cuDim = cuShape->GetDim(0);
    if (cuDim >= 0 && cuDim < 2) {
        OP_LOGE(context->GetNodeName(), "cu_seqlens must have at least 2 elements.");
        return ge::GRAPH_FAILED;
    }
    const int64_t r = (cuDim < 0) ? -1 : cuDim - 1;

    gert::Shape *out = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, out);
    out->SetDimNum(4);
    out->SetDim(0, 1);
    out->SetDim(1, t);
    out->SetDim(2, nv);
    out->SetDim(3, d);

    gert::Shape *finalState = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, finalState);
    finalState->SetDimNum(4);
    finalState->SetDim(0, r);
    finalState->SetDim(1, nv);
    finalState->SetDim(2, d);
    finalState->SetDim(3, d);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFlashKda(gert::InferDataTypeContext *context)
{
    OP_CHECK_IF(context == nullptr,
                OP_LOGE("FlashKda", "InferDataTypeContext is nullptr!"), return ge::GRAPH_FAILED);
    const auto *qDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, qDesc);
    context->SetOutputDataType(0, qDesc->GetDataType());
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FlashKda)
    .InferShape(InferShapeFlashKda)
    .InferDataType(InferDataTypeFlashKda);
} // namespace ops
