/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include <optional>
#include <tuple>
#include <vector>

namespace {
using Result = std::tuple<at::Tensor, at::Tensor>;

Result FusedRecurrentKda(const at::Tensor &query, const at::Tensor &key,
                         const at::Tensor &value, const at::Tensor &state,
                         const at::Tensor &beta, const at::Tensor &g, double scale,
                         const at::Tensor &a_log, const at::Tensor &dt_bias,
                         double lower_bound, std::string layout,
                         std::optional<at::Tensor> cu_seqlens) {
  TORCH_CHECK(query.device().is_privateuseone(), "fused_recurrent_kda requires NPU tensors");
  TORCH_CHECK(layout == "BSND", "packed TND delivery supports layout BSND only");
  TORCH_CHECK(cu_seqlens.has_value(), "packed TND delivery requires cu_seqlens");
  const c10::OptionalDeviceGuard guard(query.device());
  const int64_t tokens = query.size(1);
  const int64_t nv = value.size(2);
  const int64_t d = query.size(3);
  at::Tensor cu = cu_seqlens->to(query.device(), at::kLong).contiguous();
  const auto long_opts = at::TensorOptions().dtype(at::kLong).device(query.device());
  auto ssm = at::empty({1}, long_opts);
  auto na = at::empty({1}, long_opts);
  const std::vector<int64_t> out_shape{1, tokens, nv, d};
  auto out = at::empty(out_shape, query.options().dtype(at::kBFloat16));
  std::vector<at::Tensor> tensors = {query, key, value, state, beta, g, a_log,
                                     dt_bias, ssm, na, cu, out};
  gym_torch::Enqueue(
      "aclnnFusedRecurrentKda", tensors,
      [layout, scale, lower_bound](const std::vector<gym_torch::TensorInfo> &values,
                                        auto stream) {
        using GetWorkspace = aclnnStatus (*)(
            const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
            const aclTensor *, const aclTensor *, const aclTensor *, char *, double,
            double, int64_t, int64_t, const aclTensor *, uint64_t *, aclOpExecutor **);
        static const auto get_workspace =
            gym_torch::Symbol<GetWorkspace>("aclnnFusedRecurrentKdaGetWorkspaceSize");
        static const auto execute = gym_torch::Symbol<gym_torch::Execute>("aclnnFusedRecurrentKda");
        std::vector<gym_torch::TensorHandle> handles;
        handles.reserve(values.size());
        for (const auto &value : values) handles.push_back(gym_torch::Tensor(value));
        std::string layout_value = layout;
        uint64_t bytes = 0;
        aclOpExecutor *executor = nullptr;
        const auto status = get_workspace(
            handles[0].get(), handles[1].get(), handles[2].get(), handles[3].get(),
            handles[4].get(), handles[5].get(), handles[6].get(), handles[7].get(),
            handles[8].get(), handles[9].get(), handles[10].get(), layout_value.data(),
            scale, lower_bound, 0, 1, handles[11].get(), &bytes, &executor);
        TORCH_CHECK(status == 0, "aclnnFusedRecurrentKdaGetWorkspaceSize failed, status=",
                    status, ": ", aclGetRecentErrMsg());
        gym_torch::ExecuteOp(execute, bytes, executor, stream);
        return 0;
      });
  return std::make_tuple(state, out);
}

Result Meta(const at::Tensor &query, const at::Tensor &, const at::Tensor &value,
            const at::Tensor &state, const at::Tensor &, const at::Tensor &,
            double, const at::Tensor &, const at::Tensor &, double, std::string layout,
            std::optional<at::Tensor> cu_seqlens) {
  (void)layout;
  (void)cu_seqlens;
  const int64_t tokens = query.size(1);
  const int64_t nv = value.size(2);
  const int64_t d = query.size(3);
  const std::vector<int64_t> out_shape{1, tokens, nv, d};
  return std::make_tuple(state, at::empty(out_shape, query.options().dtype(at::kBFloat16)));
}
} // namespace

TORCH_LIBRARY_FRAGMENT(pypto_gym, m) {
  m.def("fused_recurrent_kda(Tensor query, Tensor key, Tensor value, Tensor state, "
        "Tensor beta, Tensor g, float scale, Tensor a_log, Tensor dt_bias, "
        "float lower_bound, str layout=\"BSND\", Tensor? cu_seqlens=None) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(pypto_gym, PrivateUse1, m) {
  m.impl("fused_recurrent_kda", TORCH_FN(FusedRecurrentKda));
}
TORCH_LIBRARY_IMPL(pypto_gym, Meta, m) { m.impl("fused_recurrent_kda", TORCH_FN(Meta)); }
