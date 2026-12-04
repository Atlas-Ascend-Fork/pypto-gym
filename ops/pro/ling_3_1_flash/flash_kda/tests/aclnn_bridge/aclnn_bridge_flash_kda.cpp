/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_bridge_common.h"

#include <tuple>

namespace {
using gym_test_bridge::destroy_acl_tensor;
using gym_test_bridge::get_current_npu_stream;
using gym_test_bridge::get_opapi_func;
using gym_test_bridge::make_acl_tensor;

typedef aclnnStatus (*GetWsFunc)(
    const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
    const aclTensor *, double, double, const aclTensor *, const aclTensor *,
    uint64_t *, aclOpExecutor **);
typedef aclnnStatus (*OpFunc)(void *, uint64_t, aclOpExecutor *, aclrtStream);
} // namespace

PYBIND11_MODULE(aclnn_bridge_flash_kda, m) {
    m.def("flash_kda",
          [](torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
             torch::Tensor beta, double scale, torch::Tensor initial_state,
             torch::Tensor a_log, torch::Tensor dt_bias, double lower_bound,
             torch::Tensor cu_seqlens) {
              static auto get_ws = reinterpret_cast<GetWsFunc>(
                  get_opapi_func("aclnnFlashKdaGetWorkspaceSize"));
              static auto op = reinterpret_cast<OpFunc>(get_opapi_func("aclnnFlashKda"));

              const int64_t t = g.size(1);
              const int64_t nv = g.size(2);
              const int64_t d = g.size(3);
              const int64_t r = cu_seqlens.size(0) - 1;

              auto out = torch::empty({1, t, nv, d}, q.options());
              auto final_state =
                  torch::empty({r, nv, d, d}, q.options().dtype(torch::kFloat32));

              aclTensor *a_q = make_acl_tensor(q);
              aclTensor *a_k = make_acl_tensor(k);
              aclTensor *a_v = make_acl_tensor(v);
              aclTensor *a_g = make_acl_tensor(g);
              aclTensor *a_beta = make_acl_tensor(beta);
              aclTensor *a_init = make_acl_tensor(initial_state);
              aclTensor *a_alog = make_acl_tensor(a_log);
              aclTensor *a_dtbias = make_acl_tensor(dt_bias);
              aclTensor *a_cu = make_acl_tensor(cu_seqlens);
              aclTensor *a_out = make_acl_tensor(out);
              aclTensor *a_final = make_acl_tensor(final_state);
              if (!(a_q && a_k && a_v && a_g && a_beta && a_init && a_alog &&
                    a_dtbias && a_cu && a_out && a_final)) {
                  for (aclTensor *x : {a_q, a_k, a_v, a_g, a_beta, a_init, a_alog,
                                       a_dtbias, a_cu, a_out, a_final}) {
                      destroy_acl_tensor(x);
                  }
                  TORCH_CHECK(false, "null aclTensor descriptor");
              }

              uint64_t ws = 0;
              aclOpExecutor *exec = nullptr;
              aclnnStatus status =
                  get_ws(a_q, a_k, a_v, a_g, a_beta, a_init, a_alog, a_dtbias, a_cu,
                         scale, lower_bound, a_out, a_final, &ws, &exec);
              if (status == 0) {
                  at::Tensor workspace;
                  void *ws_addr = nullptr;
                  if (ws != 0) {
                      workspace = at::empty({static_cast<int64_t>(ws)},
                                            at::TensorOptions().dtype(at::kByte).device(q.device()));
                      ws_addr = workspace.data_ptr();
                  }
                  status = op(ws_addr, ws, exec, get_current_npu_stream());
              }
              for (aclTensor *x : {a_q, a_k, a_v, a_g, a_beta, a_init, a_alog,
                                   a_dtbias, a_cu, a_out, a_final}) {
                  destroy_acl_tensor(x);
              }
              TORCH_CHECK(status == 0, "aclnnFlashKda call failed, status=", status);
              return std::make_tuple(out, final_state);
          },
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
          pybind11::arg("g"), pybind11::arg("beta"),
          pybind11::arg("scale") = 0.08838834764831845,
          pybind11::arg("initial_state"),
          pybind11::arg("a_log"), pybind11::arg("dt_bias"),
          pybind11::arg("lower_bound") = -5.0,
          pybind11::arg("cu_seqlens"));
}
