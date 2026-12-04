/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gym_aclnn.h"
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <tuple>
#include <vector>

namespace {
using Result = std::tuple<at::Tensor, at::Tensor>;

// 入参与 dev ``flash_kda_wrapper`` 一一对应（q,k,v,g,beta,scale,initial_state,
// a_log,dt_bias,lower_bound[,layout_qkv],cu）；仅 layout_qkv 固定 "BSND" 不入
// C++ 签名，由 Python 前端校验。
static Result Allocate(const at::Tensor &cu, const at::Tensor &q, const at::Tensor &g) {
  const int64_t t = g.size(1);
  const int64_t nv = g.size(2);
  const int64_t d = g.size(3);
  const int64_t r = cu.numel() - 1;
  return std::make_tuple(
      at::empty({1, t, nv, d}, q.options().dtype(at::kBFloat16)),
      at::empty({r, nv, d, d}, q.options().dtype(at::kFloat)));
}

Result FlashKda(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                const at::Tensor &g, const at::Tensor &beta,
                const at::Tensor &initial_state, const at::Tensor &a_log,
                const at::Tensor &dt_bias, const at::Tensor &cu,
                double scale, double lower_bound) {
  TORCH_CHECK(q.device().is_privateuseone(), "flash_kda requires NPU tensors");
  const c10::OptionalDeviceGuard guard(q.device());
  auto [out, final_state] = Allocate(cu, q, g);
  std::vector<at::Tensor> tensors = {q, k, v, g, beta, initial_state, a_log,
                                     dt_bias, cu, out, final_state};
  gym_torch::Enqueue(
      "aclnnFlashKda", tensors,
      [scale, lower_bound](const std::vector<gym_torch::TensorInfo> &values, auto stream) {
        using GetWorkspace = aclnnStatus (*)(
            const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, double, double, const aclTensor *, const aclTensor *,
            uint64_t *, aclOpExecutor **);
        static const auto get_workspace =
            gym_torch::Symbol<GetWorkspace>("aclnnFlashKdaGetWorkspaceSize");
        static const auto execute = gym_torch::Symbol<gym_torch::Execute>("aclnnFlashKda");
        std::vector<gym_torch::TensorHandle> handles;
        handles.reserve(values.size());
        for (const auto &value : values) handles.push_back(gym_torch::Tensor(value));
        uint64_t bytes = 0;
        aclOpExecutor *executor = nullptr;
        const auto status = get_workspace(
            handles[0].get(), handles[1].get(), handles[2].get(), handles[3].get(),
            handles[4].get(), handles[5].get(), handles[6].get(), handles[7].get(),
            handles[8].get(), scale, lower_bound, handles[9].get(), handles[10].get(),
            &bytes, &executor);
        TORCH_CHECK(status == 0, "aclnnFlashKdaGetWorkspaceSize failed, status=",
                    status, ": ", aclGetRecentErrMsg());
        gym_torch::ExecuteOp(execute, bytes, executor, stream);
        return 0;
      });
  return std::make_tuple(out, final_state);
}

Result Meta(const at::Tensor &, const at::Tensor &, const at::Tensor &,
            const at::Tensor &g, const at::Tensor &, const at::Tensor &,
            const at::Tensor &, const at::Tensor &, const at::Tensor &cu,
            double, double) {
  return Allocate(cu, g, g);
}
} // namespace

TORCH_LIBRARY_FRAGMENT(pypto_gym, m) {
  m.def("flash_kda(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
        "Tensor initial_state, Tensor a_log, Tensor dt_bias, Tensor cu_seqlens, "
        "float scale=0.08838834764831845, float lower_bound=-5.0) -> "
        "(Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(pypto_gym, PrivateUse1, m) {
  m.impl("flash_kda", TORCH_FN(FlashKda));
}
TORCH_LIBRARY_IMPL(pypto_gym, Meta, m) { m.impl("flash_kda", TORCH_FN(Meta)); }
