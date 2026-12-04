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
 * \file aclnn_bridge_fused_recurrent_kda.cpp
 * \brief pybind11 bridge: aclnn FusedRecurrentKda decode -> torch.Tensor interface.
 */

#include "aclnn_bridge_common.h"

#include <optional>
#include <tuple>
#include <vector>

namespace {

using gym_test_bridge::destroy_acl_tensor;
using gym_test_bridge::get_current_npu_stream;
using gym_test_bridge::get_opapi_func;
using gym_test_bridge::make_acl_tensor;

typedef aclnnStatus (*GetWsFunc)(
    const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *,
    char *, double, double, int64_t, int64_t,
    const aclTensor *, uint64_t *, aclOpExecutor **);
typedef aclnnStatus (*OpFunc)(void *, uint64_t, aclOpExecutor *, aclrtStream);

} // namespace

PYBIND11_MODULE(aclnn_bridge_fused_recurrent_kda, m) {
    m.def("fused_recurrent_kda",
          [](torch::Tensor query, torch::Tensor key, torch::Tensor value,
             torch::Tensor state, torch::Tensor beta, torch::Tensor g,
             c10::optional<double> scale, torch::Tensor a_log, torch::Tensor dt_bias,
             double lower_bound, const std::string &layout_qkv,
             c10::optional<torch::Tensor> ssm_state_indices,
             c10::optional<torch::Tensor> num_accepted_tokens,
             c10::optional<torch::Tensor> cu_seqlens) {
              static auto get_ws = reinterpret_cast<GetWsFunc>(
                  get_opapi_func("aclnnFusedRecurrentKdaGetWorkspaceSize"));
              static auto op = reinterpret_cast<OpFunc>(
                  get_opapi_func("aclnnFusedRecurrentKda"));

              const bool out3d = query.dim() == 3;
              if (out3d) {
                  TORCH_CHECK(layout_qkv == "TND", "3-D input requires layout_qkv='TND'");
                  TORCH_CHECK(key.dim() == 3 && value.dim() == 3 && g.dim() == 3,
                              "3-D TND requires rank-3 q/k/v/g");
                  TORCH_CHECK(beta.dim() == 2 || beta.dim() == 3,
                              "3-D TND requires rank-2/3 beta");
                  if (beta.dim() == 2) {
                      beta = beta.unsqueeze(0).unsqueeze(-1);
                  } else {
                      TORCH_CHECK(beta.size(-1) == 1, "rank-3 TND beta must have last dim 1");
                      beta = beta.unsqueeze(0);
                  }
                  query = query.unsqueeze(0);
                  key = key.unsqueeze(0);
                  value = value.unsqueeze(0);
                  g = g.unsqueeze(0);
              }

              const bool bnsd = layout_qkv == "BNSD";
              const int64_t b = query.size(0);
              const int64_t nv = bnsd ? value.size(1) : value.size(2);
              const int64_t d = query.size(3);
              const int64_t tnd = cu_seqlens.has_value() ? 1 : 0;
              const int64_t tokens = tnd ? (bnsd ? query.size(2) : query.size(1))
                                         : b * (bnsd ? query.size(2) : query.size(1));
              const int64_t s = bnsd ? query.size(2) : query.size(1);

              torch::Tensor cu;
              if (tnd) {
                  cu = cu_seqlens->to(torch::kLong).contiguous();
              } else {
                  auto cpuCu = torch::arange(0, (b + 1) * s, s,
                                             torch::TensorOptions().dtype(torch::kLong));
                  cu = cpuCu.to(query.device());
              }
              TORCH_CHECK(cu.defined() && cu.size(0) >= 2,
                          "cu_seqlens must contain at least 2 elements");

              TORCH_CHECK(!ssm_state_indices.has_value() && !num_accepted_tokens.has_value(),
                          "P1 ssm/na is not supported by this binary delivery; use P0");
              auto longOpts = torch::TensorOptions().dtype(torch::kLong).device(query.device());
              torch::Tensor ssm = torch::empty({1}, longOpts);
              torch::Tensor na = torch::empty({1}, longOpts);
              const int64_t useP1 = 0;

              if (tnd) {
                  auto cuHost = cu.to(torch::kCPU);
                  auto cuAcc = cuHost.accessor<int64_t, 1>();
                  TORCH_CHECK(cuAcc[0] == 0, "cu_seqlens[0] must be 0");
                  for (int64_t i = 1; i < cuAcc.size(0); ++i) {
                      TORCH_CHECK(cuAcc[i] > cuAcc[i - 1],
                                  "cu_seqlens must be strictly increasing");
                  }
                  TORCH_CHECK(cuAcc[cuAcc.size(0) - 1] == tokens,
                              "cu_seqlens[-1] must equal T");
              }

              std::vector<int64_t> outShape;
              if (tnd) {
                  outShape = bnsd ? std::vector<int64_t>{1, nv, tokens, d}
                                  : std::vector<int64_t>{1, tokens, nv, d};
              } else {
                  outShape = bnsd ? std::vector<int64_t>{b, nv, s, d}
                                  : std::vector<int64_t>{b, s, nv, d};
              }
              auto output = torch::empty(outShape, query.options());

              aclTensor *a_q = make_acl_tensor(query);
              aclTensor *a_k = make_acl_tensor(key);
              aclTensor *a_v = make_acl_tensor(value);
              aclTensor *a_state = make_acl_tensor(state);
              aclTensor *a_beta = make_acl_tensor(beta);
              aclTensor *a_g = make_acl_tensor(g);
              aclTensor *a_al = make_acl_tensor(a_log);
              aclTensor *a_dt = make_acl_tensor(dt_bias);
              aclTensor *a_ssm = make_acl_tensor(ssm);
              aclTensor *a_na = make_acl_tensor(na);
              aclTensor *a_cu = make_acl_tensor(cu);
              aclTensor *a_out = make_acl_tensor(output);
              TORCH_CHECK(a_q && a_k && a_v && a_state && a_beta && a_g && a_al && a_dt &&
                          a_ssm && a_na && a_cu && a_out,
                          "null aclTensor descriptor");

              std::string layout_value = "BSND";
              const double scale_value = scale.has_value() ? *scale : 0.08838834764831845;
              uint64_t ws = 0;
              aclOpExecutor *exec = nullptr;
              aclnnStatus status = get_ws(
                  a_q, a_k, a_v, a_state, a_beta, a_g, a_al, a_dt,
                  a_ssm, a_na, a_cu,
                  layout_value.data(), scale_value, lower_bound, useP1, tnd,
                  a_out, &ws, &exec);
              if (status == 0) {
                  at::Tensor workspace;
                  void *ws_addr = nullptr;
                  if (ws != 0) {
                      workspace = at::empty({static_cast<int64_t>(ws)},
                                            at::TensorOptions().dtype(at::kByte).device(query.device()));
                      ws_addr = workspace.data_ptr();
                  }
                  status = op(ws_addr, ws, exec, get_current_npu_stream());
              }
              for (aclTensor *x : {a_q, a_k, a_v, a_state, a_beta, a_g, a_al, a_dt,
                                   a_ssm, a_na, a_cu, a_out}) {
                  destroy_acl_tensor(x);
              }
              TORCH_CHECK(status == 0, "aclnnFusedRecurrentKda call failed, status=", status);
              if (out3d) {
                  output = output.squeeze(0);
              }
              return std::make_tuple(state, output);
          },
          pybind11::arg("query"), pybind11::arg("key"), pybind11::arg("value"),
          pybind11::arg("state"), pybind11::arg("beta"), pybind11::arg("g"),
          pybind11::arg("scale"), pybind11::arg("a_log"), pybind11::arg("dt_bias"),
          pybind11::arg("lower_bound"), pybind11::arg("layout_qkv"),
          pybind11::arg("ssm_state_indices") = pybind11::none(),
          pybind11::arg("num_accepted_tokens") = pybind11::none(),
          pybind11::arg("cu_seqlens") = pybind11::none());
}
