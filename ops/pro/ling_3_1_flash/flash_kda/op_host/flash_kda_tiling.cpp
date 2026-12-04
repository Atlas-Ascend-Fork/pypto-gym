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
 * \file flash_kda_tiling.cpp
 * \brief FlashKda host tiling (fused TND varlen, single AICore launch).
 *
 * The launch grid serves both kernel halves: stage1 tasks (real chunk count
 * x Nv) and stage2 tasks (R x Nv x 128/DV); the grid is the larger of the two,
 * and idle cores still participate in the inter-stage sync_all(MIX) barrier.
 * The workspace holds the stage1 scratch (qn/kn/v_beta) AND the stage1->stage2
 * GM intermediates (qd/kr/w/upre/gam/mqk); the layout mirrors the kernel's
 * offset math exactly.
 */

#include "flash_kda_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstdint>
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

constexpr int64_t HEAD_D = 128;
constexpr int64_t CHUNK_C = 64;
constexpr int64_t NK_MAX = 64;
constexpr int64_t NV_MAX = 96;
constexpr int64_t B_MAX = 64;

enum InputIndex { Q = 0, K, V, G, BETA, INITIAL_STATE, A_LOG, DT_BIAS, CU };

static bool CheckShape(const gert::StorageShape *shape, const std::vector<int64_t> &dims)
{
    if (shape == nullptr) {
        return false;
    }
    const auto &storage = shape->GetStorageShape();
    if (storage.GetDimNum() != dims.size()) {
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

static int64_t Stage2TndVRows(int64_t totalHeads, int64_t cubeCores)
{
    if (totalHeads >= 2 * cubeCores) {
        return 128;
    }
    return (totalHeads * 8 <= cubeCores) ? 16 : 64;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        OP_LOGE("FlashKda", "tiling context is null.");
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    // 属性顺序与 def 一致：scale 在前（index 0）、lower_bound 在后（index 1）。
    const float *scalePtr = attrs == nullptr ? nullptr : attrs->GetFloat(0);
    const float scale = scalePtr == nullptr ? 0.08838834764831845F : *scalePtr;
    const float *lowerBoundPtr = attrs == nullptr ? nullptr : attrs->GetFloat(1);
    const float lowerBound = lowerBoundPtr == nullptr ? -5.0F : *lowerBoundPtr;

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
    if (!checkInputDtype("q", Q, ge::DT_BF16) || !checkInputDtype("k", K, ge::DT_BF16) ||
        !checkInputDtype("v", V, ge::DT_BF16) || !checkInputDtype("g", G, ge::DT_BF16) ||
        !checkInputDtype("beta", BETA, ge::DT_BF16) ||
        !checkInputDtype("initial_state", INITIAL_STATE, ge::DT_FLOAT) ||
        !checkInputDtype("a_log", A_LOG, ge::DT_FLOAT) || !checkInputDtype("dt_bias", DT_BIAS, ge::DT_FLOAT) ||
        !checkInputDtype("cu_seqlens", CU, ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }

    const auto *qShape = context->GetInputShape(Q);
    const auto *gShape = context->GetInputShape(G);
    const auto *cuShape = context->GetInputShape(CU);
    if (qShape == nullptr || gShape == nullptr || cuShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "q/g/cu shape is null.");
        return ge::GRAPH_FAILED;
    }
    const auto &qs = qShape->GetStorageShape();
    const auto &gs = gShape->GetStorageShape();
    const auto &cs = cuShape->GetStorageShape();
    if (qs.GetDimNum() != 4 || gs.GetDimNum() != 4 || cs.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "TND requires rank-4 q/g and rank-1 cu_seqlens.");
        return ge::GRAPH_FAILED;
    }
    const int64_t t = gs.GetDim(1);
    const int64_t nk = qs.GetDim(2);
    const int64_t nv = gs.GetDim(2);
    const int64_t d = qs.GetDim(3);
    const int64_t r = cs.GetDim(0) - 1;
    if (d != HEAD_D || nk < 1 || nk > NK_MAX || nv < 1 || nv > NV_MAX || nv % nk != 0 ||
        r < 1 || r > B_MAX || t < 1) {
        OP_LOGE(context->GetNodeName(), "invalid geometry T=%ld Nk=%ld Nv=%ld D=%ld R=%ld.",
                t, nk, nv, d, r);
        return ge::GRAPH_FAILED;
    }
    const int64_t j = t / CHUNK_C + r;
    const int64_t p = j * CHUNK_C;
    if (!CheckShape(qShape, {1, t, nk, d}) || !CheckShape(context->GetInputShape(K), {1, t, nk, d}) ||
        !CheckShape(gShape, {1, t, nv, d}) || !CheckShape(context->GetInputShape(V), {1, t, nv, d}) ||
        !CheckShape(context->GetInputShape(BETA), {1, t, nv}) ||
        !CheckShape(context->GetInputShape(A_LOG), {nv}) ||
        !CheckShape(context->GetInputShape(DT_BIAS), {nv, d}) ||
        !CheckShape(context->GetInputShape(INITIAL_STATE), {r, nv, d, d})) {
        OP_LOGE(context->GetNodeName(), "input shape does not match the FlashKda TND contract.");
        return ge::GRAPH_FAILED;
    }

    auto *platformInfoPtr = const_cast<fe::PlatFormInfos *>(context->GetPlatformInfo());
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "platformInfo is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const uint32_t aicNum = platformInfo.GetCoreNumAic();
    if (aicNum == 0) {
        OP_LOGE(context->GetNodeName(), "platform AIC core count is 0.");
        return ge::GRAPH_FAILED;
    }

    // Stage2 DV slice width (tiling key selects the compiled binary variant).
    const int64_t vRows = Stage2TndVRows(r * nv, static_cast<int64_t>(aicNum));
    const int64_t tilingKey = (vRows == 16) ? 0 : ((vRows == 64) ? 1 : 2);

    int64_t cores = static_cast<int64_t>(aicNum);
    const int64_t stage1Works = nv * j;
    const int64_t stage2Works = r * nv * (HEAD_D / vRows);
    const int64_t works = std::max(stage1Works, stage2Works);
    if (works < cores) {
        cores = works;
    }
    if (cores < 1) {
        OP_LOGE(context->GetNodeName(), "invalid block dim: %ld.", cores);
        return ge::GRAPH_FAILED;
    }

    FlashKdaTilingData tiling;
    tiling.set_b(1);
    tiling.set_t(t);
    tiling.set_p(p);
    tiling.set_nk(nk);
    tiling.set_nv(nv);
    tiling.set_r(r);
    tiling.set_lower_bound(lowerBound);
    tiling.set_scale(scale);

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        OP_LOGE(context->GetNodeName(), "workspace is null.");
        return ge::GRAPH_FAILED;
    }
    // Layout mirrors the kernel's offset math (ops/pro/.../op_kernel/flash_kda.py):
    //   [0)                          qn  (bf16 nk*p*128)
    //   [wsNk)                       kn  (bf16 nk*p*128)
    //   [0 if nv==nk else 2*wsNk)    v_beta   (bf16 nv*p*128)
    //   [+wsNv)                      v_beta_lo (bf16 nv*p*128)
    //   [wsScratch)                  qd/kr/w  (bf16 p*nv*128 each)
    //   [wsScratch+3*wsNv)           upre     (fp32 nv*128*p)
    //   [+wsUpre)                    gam      (fp32 nv*j*128)
    //   [+wsGam)                     mqk      (bf16 nv*j*64*64)
    // With nv==nk the v_beta pair aliases qn/kn: each chunk region of qn/kn is
    // GM-touched only by its own work (M1 store then M3 load on the same AIV),
    // and the aliasing M5 store happens one work iteration later on that core,
    // so the reuse needs no extra sync (nq>1 shares regions across cores).
    const int64_t wsNk = nk * p * HEAD_D * 2;
    const int64_t wsNv = nv * p * HEAD_D * 2;
    const int64_t wsScratch = 2 * wsNk + ((nv == nk) ? 0 : 2 * wsNv);
    const int64_t wsQdKrW = 3 * wsNv;
    const int64_t wsUpre = nv * HEAD_D * p * 4;
    const int64_t wsGam = nv * j * HEAD_D * 4;
    const int64_t wsMqk = nv * j * CHUNK_C * CHUNK_C * 2;
    workspace[0] = static_cast<size_t>(wsScratch + wsQdKrW + wsUpre + wsGam + wsMqk);

    auto *rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr) {
        OP_LOGE(context->GetNodeName(), "raw tiling data is null.");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(static_cast<uint64_t>(tilingKey));
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(static_cast<uint32_t>(cores));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FlashKda)
    .Tiling(TilingFunc);

} // namespace optiling
