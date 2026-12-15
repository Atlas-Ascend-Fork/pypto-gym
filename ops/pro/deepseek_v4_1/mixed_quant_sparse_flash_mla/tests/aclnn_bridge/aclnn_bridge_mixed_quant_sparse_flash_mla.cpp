/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

/*!
 * \file aclnn_bridge_mixed_quant_sparse_flash_mla.cpp
 * \brief
 *
 * pybind11 桥: 将 aclnn C++ 接口转为 Python 可调用的 torch.Tensor 接口.
 *
 * 运行时通过 dlopen/dlsym 从 libcust_opapi.so(ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH)查找 aclnn 符号,
 * 运行时按动态库符号查找链加载 aclnn 入口(dlopen/dlsym).
 *
 * 公共层(torch<->aclnn 转换/符号加载)见 tests/ops/pro/aclnn_bridge_common/aclnn_bridge_common.h.
 *
 * 编译: ENABLE_TESTS=ON 时由 CMake 链编译为 aclnn_bridge_mixed_quant_sparse_flash_mla.so
 *       → build/<soc>/tests/
 * 消费: pytest --mode aclnn → 根 conftest.py 注入 sys.path →
 *       op_caller.get_op_caller("mixed_quant_sparse_flash_mla")
 *
 * jit/aclnn 入口签名一致约定: `metadata` / `tiling_device` 作为普通输入张量传给
 * aclnn 接口; `block_dim` / `fd_enable` 由框架 host tiling 决定, 参数被接受但忽略,
 * 其余参数语义与 jit 入口一一对应.
 *
 * 注意: 本桥的 C 函数指针签名必须与自动生成头
 * build/<soc>/autogen/aclnn_mixed_quant_sparse_flash_mla.h 严格一致. 当前接口中
 * `cu_seqlens_q` / `*_topk_length` 已改为 aclTensor, 且 `metadata` 后新增必选
 * `tiling_device`. 头文件变化时需同步本文件的 typedef 与调用实参顺序.
 */

#include "aclnn_bridge_common.h"

namespace {

using gym_test_bridge::destroy_acl_tensor;
using gym_test_bridge::get_current_npu_stream;
using gym_test_bridge::get_opapi_func;
using gym_test_bridge::make_acl_tensor;

// 形参顺序 = 自动生成头 aclnn_mixed_quant_sparse_flash_mla.h
// (ValueDepend 输入在当前接口中是 aclTensor, metadata 后紧跟必选 tiling_device).
typedef aclnnStatus (*aclnnMixedQuantSparseFlashMlaGetWorkspaceSizeFunc)(
    const aclTensor *q,
    const aclTensor *ori_kv,
    const aclTensor *ori_sparse_indices,
    const aclTensor *ori_block_table,
    const aclTensor *ori_topk_length,
    const aclTensor *sinks,
    const aclTensor *cmp_kv,
    const aclTensor *cmp_sparse_indices,
    const aclTensor *cmp_block_table,
    const aclTensor *cmp_topk_length,
    const aclTensor *cu_seqlens_q,
    const aclTensor *metadata,
    const aclTensor *tiling_device,
    char *layout_q,
    char *layout_kv,
    double softmax_scale,
    const aclTensor *out,
    const aclTensor *lse,
    uint64_t *workspace_size,
    aclOpExecutor **executor);
typedef aclnnStatus (*aclnnMixedQuantSparseFlashMlaFunc)(
    void *, uint64_t, aclOpExecutor *, aclrtStream);

} // namespace

PYBIND11_MODULE(aclnn_bridge_mixed_quant_sparse_flash_mla, m) {
    m.doc() = "pypto-gym pybind11 test bridge: aclnn C++ -> Python";

    m.def("mixed_quant_sparse_flash_mla",
          [](torch::Tensor q,
             torch::Tensor ori_kv,
             torch::Tensor ori_sparse_indices,
             torch::Tensor ori_block_table,
             torch::Tensor cu_seqlens_q,
             torch::Tensor sinks,
             c10::optional<torch::Tensor> metadata,
             c10::optional<torch::Tensor> tiling_device,
             int64_t quant_mode,
             c10::optional<double> softmax_scale,
             c10::optional<torch::Tensor> cmp_kv,
             c10::optional<torch::Tensor> cmp_sparse_indices,
             c10::optional<torch::Tensor> cmp_block_table,
             c10::optional<torch::Tensor> ori_topk_length,
             c10::optional<torch::Tensor> cmp_topk_length,
             c10::optional<torch::Tensor> seqused_q,
             c10::optional<torch::Tensor> seqused_ori_kv,
             c10::optional<torch::Tensor> seqused_cmp_kv,
             const std::string &layout_q,
             const std::string &layout_kv,
             bool return_softmax_lse,
             c10::optional<torch::Tensor> out,
             c10::optional<torch::Tensor> lse,
             c10::optional<int64_t> block_dim,
             c10::optional<int64_t> fd_enable) {
              (void)seqused_q;
              (void)seqused_ori_kv;
              (void)seqused_cmp_kv;
              (void)block_dim;
              (void)fd_enable;
              TORCH_CHECK(quant_mode == 1, "aclnn: only quant_mode=1 is supported");
              TORCH_CHECK(metadata.has_value() && metadata->defined(),
                          "aclnn: metadata is required");
              TORCH_CHECK(tiling_device.has_value() && tiling_device->defined(),
                          "aclnn: tiling_device is required");
              TORCH_CHECK(layout_q == "TND" && layout_kv == "PA_BBND",
                          "aclnn: only layout_q='TND', layout_kv='PA_BBND' are supported");

              static auto get_ws_size = reinterpret_cast<aclnnMixedQuantSparseFlashMlaGetWorkspaceSizeFunc>(
                  get_opapi_func("aclnnMixedQuantSparseFlashMlaGetWorkspaceSize"));
              static auto aclnn_op = reinterpret_cast<aclnnMixedQuantSparseFlashMlaFunc>(
                  get_opapi_func("aclnnMixedQuantSparseFlashMla"));

              torch::Tensor out_t = out.has_value() && out->defined()
                  ? *out
                  : torch::empty(q.sizes(), q.options().dtype(at::kBFloat16));
              torch::Tensor lse_t = lse.has_value() && lse->defined()
                  ? *lse
                  : torch::empty({1, q.size(0), q.size(1)}, q.options().dtype(at::kFloat));

              double scale_v = softmax_scale.has_value() ? *softmax_scale : 0.0;
              std::string layout_q_value = layout_q;
              std::string layout_kv_value = layout_kv;

              // 当前接口中所有输入(含 ValueDepend 的 cu_seqlens_q / *_topk_length
              // 与必选 tiling_device)都是 aclTensor; 可选输入缺省时 make_acl_tensor
              // 返回 nullptr.
              aclTensor *q_t = make_acl_tensor(q);
              aclTensor *ori_kv_t = make_acl_tensor(ori_kv);
              aclTensor *ori_sparse_indices_t = make_acl_tensor(ori_sparse_indices);
              aclTensor *ori_block_table_t = make_acl_tensor(ori_block_table);
              aclTensor *ori_len_t = make_acl_tensor(ori_topk_length);
              aclTensor *sinks_t = make_acl_tensor(sinks);
              aclTensor *cmp_kv_t = make_acl_tensor(cmp_kv);
              aclTensor *cmp_sparse_indices_t = make_acl_tensor(cmp_sparse_indices);
              aclTensor *cmp_block_table_t = make_acl_tensor(cmp_block_table);
              aclTensor *cmp_len_t = make_acl_tensor(cmp_topk_length);
              aclTensor *cu_t = make_acl_tensor(cu_seqlens_q);
              aclTensor *metadata_t = make_acl_tensor(*metadata);
              aclTensor *tiling_device_t = make_acl_tensor(tiling_device);
              aclTensor *out_acl = make_acl_tensor(out_t);
              aclTensor *lse_acl = make_acl_tensor(lse_t);
              std::vector<aclTensor *> acl_tensors = {
                  q_t, ori_kv_t, ori_sparse_indices_t, ori_block_table_t,
                  ori_len_t, sinks_t, cmp_kv_t, cmp_sparse_indices_t,
                  cmp_block_table_t, cmp_len_t, cu_t, metadata_t,
                  tiling_device_t, out_acl, lse_acl};

              uint64_t workspace_size = 0;
              aclOpExecutor *executor = nullptr;
              aclnnStatus status = get_ws_size(
                  q_t, ori_kv_t, ori_sparse_indices_t, ori_block_table_t,
                  ori_len_t, sinks_t,
                  cmp_kv_t, cmp_sparse_indices_t, cmp_block_table_t,
                  cmp_len_t,
                  cu_t, metadata_t, tiling_device_t,
                  layout_q_value.data(), layout_kv_value.data(), scale_v,
                  out_acl, lse_acl,
                  &workspace_size, &executor);

              if (status == 0) {
                  at::Tensor workspace;
                  void *workspace_addr = nullptr;
                  if (workspace_size != 0) {
                      workspace = at::empty(
                          {static_cast<int64_t>(workspace_size)},
                          at::TensorOptions().dtype(at::kByte).device(q.device()));
                      workspace_addr = workspace.data_ptr();
                  }
                  aclrtStream stream = get_current_npu_stream();
                  status = aclnn_op(workspace_addr, workspace_size, executor, stream);
              }

              for (auto *tensor : acl_tensors) {
                  destroy_acl_tensor(tensor);
              }
              TORCH_CHECK(status == 0, "aclnnMixedQuantSparseFlashMla call failed, status=", status);

              pybind11::dict result;
              result["out"] = out_t;
              result["lse"] = lse_t;
              return result;
          },
          pybind11::arg("q"),
          pybind11::arg("ori_kv"),
          pybind11::arg("ori_sparse_indices"),
          pybind11::arg("ori_block_table"),
          pybind11::arg("cu_seqlens_q"),
          pybind11::arg("sinks"),
          pybind11::arg("metadata") = pybind11::none(),
          pybind11::arg("tiling_device") = pybind11::none(),
          pybind11::arg("quant_mode") = 1,
          pybind11::arg("softmax_scale") = pybind11::none(),
          pybind11::arg("cmp_kv") = pybind11::none(),
          pybind11::arg("cmp_sparse_indices") = pybind11::none(),
          pybind11::arg("cmp_block_table") = pybind11::none(),
          pybind11::arg("ori_topk_length") = pybind11::none(),
          pybind11::arg("cmp_topk_length") = pybind11::none(),
          pybind11::arg("seqused_q") = pybind11::none(),
          pybind11::arg("seqused_ori_kv") = pybind11::none(),
          pybind11::arg("seqused_cmp_kv") = pybind11::none(),
          pybind11::arg("layout_q") = "TND",
          pybind11::arg("layout_kv") = "PA_BBND",
          pybind11::arg("return_softmax_lse") = false,
          pybind11::arg("out") = pybind11::none(),
          pybind11::arg("lse") = pybind11::none(),
          pybind11::arg("block_dim") = pybind11::none(),
          pybind11::arg("fd_enable") = pybind11::none(),
          "aclnnMixedQuantSparseFlashMla wrapper (torch.Tensor interface)");
}