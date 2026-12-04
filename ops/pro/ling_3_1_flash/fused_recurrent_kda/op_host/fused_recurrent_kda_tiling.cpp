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
 * \file fused_recurrent_kda_tiling.cpp
 * \brief FusedRecurrentKda decode host tiling.
 */

#include "fused_recurrent_kda_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#ifndef OP_LOGE
#include <cstdio>
#define OP_LOGE(nodeName, fmt, ...) \
  do { \
    (void)(nodeName); \
    std::printf(fmt "\n", ##__VA_ARGS__); \
  } while (0)
#endif

namespace optiling {

constexpr int64_t HEAD_DIM = 128;
constexpr int64_t ROW_BLOCK_16 = 16;
constexpr int64_t ROW_BLOCK_32 = 32;
constexpr int64_t ROW_BLOCK_64 = 64;
constexpr int64_t ROW_BLOCK_128 = 128;
constexpr size_t ROUTING_WORKSPACE_BYTES = 1024;

enum InputIndex {
    QUERY = 0,
    KEY,
    VALUE,
    STATE,
    BETA,
    G,
    A_LOG,
    DT_BIAS,
    SSM,
    NA,
    CU,
};

enum AttrIndex {
    LAYOUT = 0,
    SCALE,
    LOWER_BOUND,
    USE_P1,
    TND,
};

static bool CheckShape(const gert::StorageShape *shape, const std::vector<int64_t> &dims)
{
    if (shape == nullptr) {
        return false;
    }
    const auto &storage = shape->GetStorageShape();
    if (dims.size() != storage.GetDimNum()) {
        return false;
    }
    int64_t i = 0;
    for (int64_t dim : dims) {
        if (storage.GetDim(i) != dim) {
            return false;
        }
        ++i;
    }
    return true;
}

static int64_t GetRowBlock(int64_t b, int64_t nv, int64_t cores)
{
    const char *env = std::getenv("KDA_ROW_BLOCK");
    if (env != nullptr) {
        const int64_t rb = std::strtoll(env, nullptr, 10);
        if (rb == ROW_BLOCK_16 || rb == ROW_BLOCK_32 || rb == ROW_BLOCK_64 ||
            rb == ROW_BLOCK_128) {
            return rb;
        }
    }
    if (b * nv >= 2 * cores) {
        return ROW_BLOCK_128;
    }
    return (b * nv > 16) ? ROW_BLOCK_64 : ROW_BLOCK_32;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        OP_LOGE("FusedRecurrentKda", "tiling context is null.");
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    const char *layout = attrs == nullptr ? nullptr : attrs->GetStr(LAYOUT);
    const std::string layoutStr = layout == nullptr ? "BSND" : layout;
    if (layoutStr != "BSND") {
        OP_LOGE(context->GetNodeName(), "layout must be BSND for packed TND, got '%s'.", layoutStr.c_str());
        return ge::GRAPH_FAILED;
    }
    const float *scalePtr = attrs == nullptr ? nullptr : attrs->GetFloat(SCALE);
    const float scale = scalePtr == nullptr ? 0.08838834764831845F : *scalePtr;
    const float *lowerBoundPtr = attrs == nullptr ? nullptr : attrs->GetFloat(LOWER_BOUND);
    const float lowerBound = lowerBoundPtr == nullptr ? -5.0F : *lowerBoundPtr;
    const int64_t *useP1Ptr = attrs == nullptr ? nullptr : attrs->GetInt(USE_P1);
    const int64_t useP1 = useP1Ptr == nullptr ? 0 : *useP1Ptr;
    const int64_t *tndPtr = attrs == nullptr ? nullptr : attrs->GetInt(TND);
    const int64_t tnd = tndPtr == nullptr ? 1 : *tndPtr;
    if (tnd != 1) {
        OP_LOGE(context->GetNodeName(), "this binary delivery supports packed TND only; tnd=%ld.", tnd);
        return ge::GRAPH_FAILED;
    }
    if (useP1 != 0) {
        OP_LOGE(context->GetNodeName(),
                "use_p1=%ld is not supported by this delivery; only P0 is available.", useP1);
        return ge::GRAPH_FAILED;
    }

    auto checkInputDtype = [context](const char *name, size_t index, ge::DataType expected) {
        const auto *desc = context->GetInputDesc(index);
        if (desc == nullptr) {
            OP_LOGE(context->GetNodeName(), "input '%s' desc is null.", name);
            return false;
        }
        if (desc->GetDataType() != expected) {
            OP_LOGE(context->GetNodeName(), "input '%s' dtype mismatch: got %d, expected %d.",
                    name, static_cast<int>(desc->GetDataType()), static_cast<int>(expected));
            return false;
        }
        return true;
    };
    auto checkOutputDtype = [context](const char *name, size_t index, ge::DataType expected) {
        const auto *desc = context->GetOutputDesc(index);
        if (desc == nullptr) {
            OP_LOGE(context->GetNodeName(), "output '%s' desc is null.", name);
            return false;
        }
        if (desc->GetDataType() != expected) {
            OP_LOGE(context->GetNodeName(), "output '%s' dtype mismatch: got %d, expected %d.",
                    name, static_cast<int>(desc->GetDataType()), static_cast<int>(expected));
            return false;
        }
        return true;
    };
    if (!checkOutputDtype("output", 0, ge::DT_BF16)) {
        return ge::GRAPH_FAILED;
    }
    if (!checkInputDtype("query", QUERY, ge::DT_BF16) ||
        !checkInputDtype("key", KEY, ge::DT_BF16) ||
        !checkInputDtype("value", VALUE, ge::DT_BF16) ||
        !checkInputDtype("state", STATE, ge::DT_FLOAT) ||
        !checkInputDtype("beta", BETA, ge::DT_BF16) ||
        !checkInputDtype("g", G, ge::DT_BF16) ||
        !checkInputDtype("a_log", A_LOG, ge::DT_FLOAT) ||
        !checkInputDtype("dt_bias", DT_BIAS, ge::DT_FLOAT) ||
        !checkInputDtype("ssm", SSM, ge::DT_INT64) ||
        !checkInputDtype("na", NA, ge::DT_INT64) ||
        !checkInputDtype("cu_seqlens", CU, ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }

    const auto *queryShape = context->GetInputShape(QUERY);
    const auto *valueShape = context->GetInputShape(VALUE);
    const auto *stateShape = context->GetInputShape(STATE);
    const auto *cuShape = context->GetInputShape(CU);
    if (queryShape == nullptr || valueShape == nullptr || stateShape == nullptr || cuShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "query/value/state/cu shape is null.");
        return ge::GRAPH_FAILED;
    }
    const auto &qs = queryShape->GetStorageShape();
    const auto &vs = valueShape->GetStorageShape();
    const auto &ss = stateShape->GetStorageShape();
    const auto &cs = cuShape->GetStorageShape();
    if (qs.GetDimNum() != 4 || vs.GetDimNum() != 4 || ss.GetDimNum() != 4 || cs.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "query/value/state must be rank-4 and cu rank-1.");
        return ge::GRAPH_FAILED;
    }

    const int64_t t = qs.GetDim(1);
    const int64_t nk = qs.GetDim(2);
    const int64_t nv = vs.GetDim(2);
    const int64_t d = qs.GetDim(3);
    const int64_t r = cs.GetDim(0) - 1;
    const int64_t pool = ss.GetDim(0);
    if (d != HEAD_DIM || nk < 1 || nv < 1 || nv % nk != 0 || t < 1 || r < 1 || pool < t) {
        OP_LOGE(context->GetNodeName(),
                "invalid TND geometry T=%ld R=%ld Nkv=%ld Nv=%ld D=%ld pool=%ld.",
                t, r, nk, nv, d, pool);
        return ge::GRAPH_FAILED;
    }
    const int64_t gqaGroup = nv / nk;
    const std::vector<int64_t> qShape{1, t, nk, d};
    const std::vector<int64_t> vShape{1, t, nv, d};
    const std::vector<int64_t> bShape{1, t, nv, 1};
    if (!CheckShape(queryShape, qShape) || !CheckShape(context->GetInputShape(KEY), qShape) ||
        !CheckShape(valueShape, vShape) || !CheckShape(context->GetInputShape(BETA), bShape) ||
        !CheckShape(context->GetInputShape(G), vShape) ||
        !CheckShape(context->GetInputShape(A_LOG), {nv}) ||
        !CheckShape(context->GetInputShape(DT_BIAS), {nv, d}) ||
        !CheckShape(context->GetInputShape(SSM), {1}) ||
        !CheckShape(context->GetInputShape(NA), {1}) ||
        !CheckShape(cuShape, {r + 1}) ||
        !CheckShape(stateShape, {pool, nv, d, d})) {
        OP_LOGE(context->GetNodeName(), "input shape does not match the decode contract.");
        return ge::GRAPH_FAILED;
    }
    if (!CheckShape(context->GetOutputShape(0), vShape)) {
        OP_LOGE(context->GetNodeName(), "output shape does not match the decode contract.");
        return ge::GRAPH_FAILED;
    }

    auto *platformInfoPtr = const_cast<fe::PlatFormInfos *>(context->GetPlatformInfo());
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "platformInfo is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const uint32_t aivNum = platformInfo.GetCoreNumAiv();
    if (aivNum == 0) {
        OP_LOGE(context->GetNodeName(), "platform AIV core count is 0.");
        return ge::GRAPH_FAILED;
    }
    const int64_t rowBlock = GetRowBlock(r, nv, static_cast<int64_t>(aivNum));
    if (rowBlock <= 0) {
        OP_LOGE(context->GetNodeName(), "invalid row block: %ld.", rowBlock);
        return ge::GRAPH_FAILED;
    }
    const int64_t numRowBlocks = HEAD_DIM / rowBlock;
    int64_t cores = static_cast<int64_t>(aivNum);
    const int64_t works = r * nv * numRowBlocks;
    if (works < cores) {
        cores = works;
    }
    if (cores < 1) {
        OP_LOGE(context->GetNodeName(), "invalid block dim: %ld.", cores);
        return ge::GRAPH_FAILED;
    }

    FusedRecurrentKdaTilingData tiling;
    tiling.set_row_block(rowBlock);
    tiling.set_num_row_blocks(numRowBlocks);
    tiling.set_b(r);
    tiling.set_t(t);
    tiling.set_r(r);
    tiling.set_pool(pool);
    tiling.set_n_k(nk);
    tiling.set_n_v(nv);
    tiling.set_gqa_group(gqaGroup);
    tiling.set_scale(scale);
    tiling.set_lower_bound(lowerBound);

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        OP_LOGE(context->GetNodeName(), "workspace is null.");
        return ge::GRAPH_FAILED;
    }
    workspace[0] = ROUTING_WORKSPACE_BYTES;

    auto *rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr) {
        OP_LOGE(context->GetNodeName(), "raw tiling data is null.");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(0);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(static_cast<uint32_t>(cores));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedRecurrentKda)
    .Tiling(TilingFunc);

} // namespace optiling
