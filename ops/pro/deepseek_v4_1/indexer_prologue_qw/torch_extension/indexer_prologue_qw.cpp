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
#include <ATen/core/grad_mode.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <torch/library.h>
#include <tuple>
#include <vector>

namespace {
using Result = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

constexpr int64_t kDim = 5120;
constexpr int64_t kQLora = 1280;
constexpr int64_t kHeads = 32;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kRopeDim = 64;
constexpr int64_t kQN = 4096;
constexpr int64_t kScalePairs = 20;
constexpr int64_t kMaxTokens = 262144;
constexpr int64_t kFractalNz = 29;

static bool IsE4M3OrByte(const at::Tensor &tensor) {
  return tensor.scalar_type() == at::ScalarType::Float8_e4m3fn ||
         tensor.scalar_type() == at::kByte;
}

static bool IsScaleType(const at::Tensor &tensor) {
  return tensor.scalar_type() == at::ScalarType::Float8_e8m0fnu ||
         tensor.scalar_type() == at::kByte;
}

static at::Tensor AsE4M3(const at::Tensor &tensor) {
  return tensor.scalar_type() == at::kByte
             ? tensor.view(at::ScalarType::Float8_e4m3fn)
             : tensor;
}

static at::Tensor AsE8M0(const at::Tensor &tensor) {
  return tensor.scalar_type() == at::kByte
             ? tensor.view(at::ScalarType::Float8_e8m0fnu)
             : tensor;
}

static void CheckPlain(const at::Tensor &tensor, const at::Tensor &reference,
                       const char *name) {
  TORCH_CHECK(tensor.device() == reference.device(), name,
              " must be on the same NPU device as qr");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  gym_torch::CheckPlainStorage(tensor, name);
}

static void CheckNZ(const at::Tensor &tensor, const at::Tensor &reference,
                    const std::vector<int64_t> &shape, const char *name) {
  TORCH_CHECK(tensor.device() == reference.device(), name,
              " must be on the same NPU device as qr");
  TORCH_CHECK(tensor.device().is_privateuseone(), name,
              " must be an NPU tensor");
  TORCH_CHECK(tensor.sizes().vec() == shape, name, " has an invalid shape");
  const auto format = at_npu::native::get_npu_format(tensor);
  TORCH_CHECK(format == kFractalNz, name,
              " must use FRACTAL_NZ storage; got NPU format ", format);
}

static void CheckNoGrad(const std::vector<at::Tensor> &inputs) {
  for (const auto &value : inputs)
    TORCH_CHECK(!at::GradMode::is_enabled() || !value.requires_grad(),
                "IndexerPrologueQw provides forward computation only; use "
                "torch.no_grad() for inference");
}

static void Validate(const at::Tensor &x, const at::Tensor &qr,
                     const at::Tensor &wqb, const at::Tensor &ww,
                     const at::Tensor &descale_qr,
                     const at::Tensor &descale_wqb,
                     const at::Tensor &rope_sin,
                     const at::Tensor &rope_cos, int64_t t) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kDim &&
                  x.scalar_type() == at::kBFloat16,
              "x must be a [>=T,", kDim, "] BF16 tensor");
  CheckPlain(x, qr, "x");
  TORCH_CHECK(x.size(0) >= t, "x must have at least T=", t,
              " rows; extra rows are ignored");

  TORCH_CHECK(qr.dim() == 2 && qr.size(1) == kQLora, "qr must be a [T,",
              kQLora, "] tensor");
  TORCH_CHECK(IsE4M3OrByte(qr), "qr must be E4M3 or uint8");
  CheckPlain(qr, qr, "qr");

  TORCH_CHECK(IsE4M3OrByte(wqb), "wqb must be E4M3 or uint8");
  CheckNZ(wqb, qr, {kQN, kQLora}, "wqb");

  TORCH_CHECK(ww.scalar_type() == at::kBFloat16, "ww must be BF16");
  CheckNZ(ww, qr, {kHeads, kDim}, "ww");

  TORCH_CHECK(descale_qr.dim() == 3 && descale_qr.size(0) == t &&
                  descale_qr.size(1) == kScalePairs &&
                  descale_qr.size(2) == 2,
              "descale_qr must be [T,", kScalePairs, ",2]");
  TORCH_CHECK(IsScaleType(descale_qr), "descale_qr must be E8M0 or uint8");
  CheckPlain(descale_qr, qr, "descale_qr");

  TORCH_CHECK(descale_wqb.dim() == 3 && descale_wqb.size(0) == kQN &&
                  descale_wqb.size(1) == kScalePairs &&
                  descale_wqb.size(2) == 2,
              "descale_wqb must be [", kQN, ",", kScalePairs, ",2]");
  TORCH_CHECK(IsScaleType(descale_wqb), "descale_wqb must be E8M0 or uint8");
  CheckPlain(descale_wqb, qr, "descale_wqb");

  TORCH_CHECK(rope_sin.dim() == 2 && rope_sin.size(0) == t &&
                  rope_sin.size(1) == kRopeDim &&
                  rope_sin.scalar_type() == at::kFloat,
              "rope_sin must be a [T,", kRopeDim, "] FP32 tensor");
  CheckPlain(rope_sin, qr, "rope_sin");
  TORCH_CHECK(rope_cos.dim() == 2 && rope_cos.size(0) == t &&
                  rope_cos.size(1) == kRopeDim &&
                  rope_cos.scalar_type() == at::kFloat,
              "rope_cos must be a [T,", kRopeDim, "] FP32 tensor");
  CheckPlain(rope_cos, qr, "rope_cos");
}

static void EnqueueIndexerPrologueQw(const std::vector<at::Tensor> &tensors,
                                     double softmax_scale) {
  using GetWorkspace = aclnnStatus (*)(
      const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
      const aclTensor *, const aclTensor *, const aclTensor *, const aclTensor *,
      double, const aclTensor *, const aclTensor *, const aclTensor *,
      uint64_t *, aclOpExecutor **);
  static const auto get_workspace = gym_torch::Symbol<GetWorkspace>(
      "aclnnIndexerPrologueQwGetWorkspaceSize");
  static const auto execute =
      gym_torch::Symbol<gym_torch::Execute>("aclnnIndexerPrologueQw");
  gym_torch::Enqueue(
      "aclnnIndexerPrologueQw", tensors,
      [softmax_scale](const std::vector<gym_torch::TensorInfo> &values,
                      auto stream) {
        std::vector<gym_torch::TensorHandle> handles;
        handles.reserve(values.size());
        for (const auto &value : values)
          handles.push_back(gym_torch::Tensor(value));
        uint64_t bytes = 0;
        aclOpExecutor *executor = nullptr;
        const auto status = get_workspace(
            handles[0].get(), handles[1].get(), handles[2].get(),
            handles[3].get(), handles[4].get(), handles[5].get(),
            handles[6].get(), handles[7].get(), softmax_scale,
            handles[8].get(), handles[9].get(), handles[10].get(), &bytes,
            &executor);
        TORCH_CHECK(status == 0,
                    "aclnnIndexerPrologueQwGetWorkspaceSize failed, status=",
                    status, ": ", aclGetRecentErrMsg());
        gym_torch::ExecuteOp(execute, bytes, executor, stream);
        return 0;
      });
}

static Result Run(const at::Tensor &x, const at::Tensor &qr,
                  const at::Tensor &wqb, const at::Tensor &ww,
                  const at::Tensor &descale_qr,
                  const at::Tensor &descale_wqb, const at::Tensor &rope_sin,
                  const at::Tensor &rope_cos, double softmax_scale) {
  TORCH_CHECK(qr.dim() == 2 && qr.device().is_privateuseone(),
              "qr must be a rank-2 NPU tensor [T,", kQLora, "]");
  const int64_t t = qr.size(0);
  TORCH_CHECK(t >= 1 && t <= kMaxTokens, "T must be in [1,", kMaxTokens, "]");
  TORCH_CHECK(std::isfinite(softmax_scale),
              "softmax_scale must be a finite scalar");
  const c10::OptionalDeviceGuard guard(qr.device());

  Validate(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, t);
  CheckNoGrad({x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos});

  const auto qr_arg = AsE4M3(qr);
  const auto wqb_arg = AsE4M3(wqb);
  const auto descale_qr_arg = AsE8M0(descale_qr);
  const auto descale_wqb_arg = AsE8M0(descale_wqb);

  auto q = at::empty({t, kHeads, kHeadDim / 2}, x.options().dtype(at::kByte));
  auto descale_q =
      at::empty({t, kHeads, 2, 2}, x.options().dtype(at::kByte));
  descale_q = at_npu::native::npu_format_cast(descale_q, ACL_FORMAT_ND);
  auto w = at::empty({t, kHeads}, x.options().dtype(at::kFloat));
  gym_torch::CheckPlainStorage(q, "q");
  gym_torch::CheckPlainStorage(descale_q, "descale_q");
  gym_torch::CheckPlainStorage(w, "w");

  std::vector<at::Tensor> tensors = {x,           qr_arg,        wqb_arg,
                                     ww,          descale_qr_arg,
                                     descale_wqb_arg, rope_sin,
                                     rope_cos,    q,             descale_q,
                                     w};
  EnqueueIndexerPrologueQw(tensors, softmax_scale);
  return {q, descale_q, w};
}

static Result Meta(const at::Tensor &x, const at::Tensor &qr,
                   const at::Tensor &wqb, const at::Tensor &ww,
                   const at::Tensor &descale_qr,
                   const at::Tensor &descale_wqb, const at::Tensor &rope_sin,
                   const at::Tensor &rope_cos, double softmax_scale) {
  TORCH_CHECK(qr.dim() == 2 && qr.size(1) == kQLora, "qr must be a [T,",
              kQLora, "] tensor");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kDim,
              "x must be a [>=T,", kDim, "] tensor");
  (void)wqb;
  (void)ww;
  (void)descale_qr;
  (void)descale_wqb;
  (void)rope_sin;
  (void)rope_cos;
  (void)softmax_scale;
  const auto t = qr.sym_size(0);
  return {at::empty_symint({t, kHeads, kHeadDim / 2},
                           qr.options().dtype(at::kByte)),
          at::empty_symint({t, kHeads, 2, 2}, qr.options().dtype(at::kByte)),
          at::empty_symint({t, kHeads}, qr.options().dtype(at::kFloat))};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(pypto_gym, m) {
  m.def("indexer_prologue_qw(Tensor x, Tensor qr, Tensor wqb, Tensor ww, "
        "Tensor descale_qr, Tensor descale_wqb, Tensor rope_sin, "
        "Tensor rope_cos, *, float softmax_scale=0.08838834764831845) -> "
        "(Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(pypto_gym, PrivateUse1, m) {
  m.impl("indexer_prologue_qw", TORCH_FN(Run));
}
TORCH_LIBRARY_IMPL(pypto_gym, Meta, m) {
  m.impl("indexer_prologue_qw", TORCH_FN(Meta));
}
