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
 * \file aclnn_bridge_flex_attention.h
 * \brief
 *
 * pybind11 bridge exposing the ACLNN C++ interface through a Python-callable torch.Tensor interface.
 *
 * Use dlopen/dlsym to resolve ACLNN symbols from libcust_opapi.so at runtime.
 * Search ASCEND_CUSTOM_OPP_PATH or LD_LIBRARY_PATH.
 * Load ACLNN entry points at runtime using the shared-library symbol search order and dlopen/dlsym.
 *
 * See tests/ops/pro/aclnn_bridge_common/aclnn_bridge_common.h for Torch/ACLNN conversions and symbol loading.
 *
 * With ENABLE_TESTS=ON, CMake builds aclnn_bridge_flex_attention.so into build/<soc>/tests/.
 * In pytest --mode aclnn, the root conftest.py sets sys.path for
 * op_caller.get_op_caller("flex_attention").
 *//**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_bridge_flex_common.h
 * \brief
 *
 * Shared ACLNN test bridge support for Torch/ACLNN type conversion and runtime symbol loading.
 *
 * Used only with ENABLE_TESTS=ON and omitted from wheel and .run packages.
 * Load ACLNN entry points at runtime using the shared-library symbol search order and dlopen/dlsym.
 *
 * See tests/ops/pro/aclnn_bridge_common/aclnn_bridge_common.h for Torch/ACLNN conversions and symbol loading.
 *
 * The operator's pybind11 bridge under tests/ includes this header and links the aclnn_bridge_common CMake target.
 * The header-only implementation uses inline functions and function-local static caches.
 * Each operator module builds independently with no shared-library link dependency.
 */

#ifndef PYPTO_GYM_ACLNN_BRIDGE_COMMON_H
#define PYPTO_GYM_ACLNN_BRIDGE_COMMON_H

#include <torch/extension.h>
#include <aclnn/acl_meta.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace gym_test_bridge {

// Search ASCEND_CUSTOM_OPP_PATH first, then LD_LIBRARY_PATH.
inline void *load_opapi_lib() {
    static void *handle = []() -> void * {
        const char *custom_opp = std::getenv("ASCEND_CUSTOM_OPP_PATH");
        if (custom_opp != nullptr) {
            const std::string lib_path =
                std::string(custom_opp) + "/op_api/lib/libcust_opapi.so";
            void *lib = dlopen(lib_path.c_str(), RTLD_LAZY);
            if (lib != nullptr) {
                return lib;
            }
        }
        return dlopen("libcust_opapi.so", RTLD_LAZY);
    }();
    return handle;
}

inline void *get_opapi_func(const char *name) {
    void *lib = load_opapi_lib();
    TORCH_CHECK(lib != nullptr, "libcust_opapi.so not found; "
                "install .run first and source <vendor>/bin/set_env.bash "
                "or export ASCEND_CUSTOM_OPP_PATH=<vendor_path>");
    void *func = dlsym(lib, name);
    TORCH_CHECK(func != nullptr, "dlsym ", name, " from libcust_opapi.so failed");
    return func;
}

// libnnopbase.so, a runtime dependency of libcust_opapi.so, provides aclCreateTensor and aclDestroyTensor.
inline void *get_acl_meta_func(const char *name) {
    struct Cache {
        void *create_tensor = nullptr;
        void *destroy_tensor = nullptr;
        void *create_int_array = nullptr;
        void *destroy_int_array = nullptr;
    };
    static Cache cache;
    const std::string func_name(name);
    void *&entry = (func_name == "aclCreateTensor") ? cache.create_tensor
                 : (func_name == "aclDestroyTensor") ? cache.destroy_tensor
                 : (func_name == "aclCreateIntArray") ? cache.create_int_array
                 : cache.destroy_int_array;
    if (entry != nullptr) {
        return entry;
    }
    void *lib = dlopen("libnnopbase.so", RTLD_LAZY | RTLD_GLOBAL);
    if (lib == nullptr) {
        void *cust = load_opapi_lib();
        TORCH_CHECK(cust != nullptr, "libcust_opapi.so not found");
        lib = dlopen("libnnopbase.so", RTLD_LAZY | RTLD_GLOBAL);
    }
    TORCH_CHECK(lib != nullptr, "dlopen libnnopbase.so failed: ", dlerror());
    entry = dlsym(lib, name);
    TORCH_CHECK(entry != nullptr, "dlsym ", name, " from libnnopbase.so failed");
    return entry;
}

inline aclDataType to_acl_dtype(at::ScalarType dtype) {
    switch (dtype) {
        case at::ScalarType::Half: return ACL_FLOAT16;
        case at::ScalarType::BFloat16: return ACL_BF16;
        case at::ScalarType::Float: return ACL_FLOAT;
        case at::ScalarType::Int: return ACL_INT32;
        case at::ScalarType::Long: return ACL_INT64;
        case at::ScalarType::UInt32: return ACL_UINT32;
        case at::ScalarType::Byte: return ACL_UINT8;
        case at::ScalarType::Char: return ACL_INT8;
        case at::ScalarType::Short: return ACL_INT16;
        case at::ScalarType::Bool: return ACL_BOOL;
        case at::ScalarType::Float8_e4m3fn: return ACL_FLOAT8_E4M3FN;
        case at::ScalarType::Float8_e5m2: return ACL_FLOAT8_E5M2;
        default:
            TORCH_CHECK(false, "unsupported tensor dtype for aclTensor: ", c10::toString(dtype));
    }
    return ACL_DT_UNDEFINED;
}

inline aclTensor *make_acl_tensor(const c10::optional<torch::Tensor> &opt_tensor) {
    if (!opt_tensor.has_value() || !opt_tensor->defined()) {
        return nullptr;
    }
    const torch::Tensor &tensor = *opt_tensor;
    TORCH_CHECK(tensor.itemsize() > 0, "tensor itemsize must be non-zero");
    auto create_tensor = reinterpret_cast<aclTensor *(*)(const int64_t *, uint64_t, aclDataType,
                                                         const int64_t *, int64_t, aclFormat,
                                                         const int64_t *, uint64_t, void *)>(
        get_acl_meta_func("aclCreateTensor"));

    const auto sizes = tensor.sizes();
    const auto strides = tensor.strides();
    std::vector<int64_t> storage_dims = {
        static_cast<int64_t>(tensor.storage().nbytes() / tensor.itemsize())};
    // All registered operator inputs and outputs use FORMAT_ND, so tensor rank cannot determine NCL or NCHW layout.
    return create_tensor(sizes.data(), static_cast<uint64_t>(sizes.size()),
                         to_acl_dtype(tensor.scalar_type()), strides.data(),
                         tensor.storage_offset(), ACL_FORMAT_ND, storage_dims.data(),
                         static_cast<uint64_t>(storage_dims.size()),
                         const_cast<void *>(tensor.storage().data()));
}

// Host tiling consumes ValueDepend inputs. The default op_build interface represents them as aclIntArray
// (host values). nnopbase supports host placement only for array inputs, so materialize a host copy here.
inline aclIntArray *make_acl_int_array(const c10::optional<torch::Tensor> &opt_tensor,
                                       std::vector<torch::Tensor> &keepalive) {
    if (!opt_tensor.has_value() || !opt_tensor->defined()) {
        return nullptr;
    }
    TORCH_CHECK(opt_tensor->scalar_type() == at::kLong, "ValueDepend array input must be int64");
    keepalive.push_back(opt_tensor->to(at::kCPU).contiguous());
    const torch::Tensor &host = keepalive.back();
    auto create_int_array = reinterpret_cast<aclIntArray *(*)(const int64_t *, uint64_t)>(
        get_acl_meta_func("aclCreateIntArray"));
    return create_int_array(host.data_ptr<int64_t>(), static_cast<uint64_t>(host.numel()));
}

inline void destroy_acl_tensor(aclTensor *tensor) {
    if (tensor == nullptr) {
        return;
    }
    auto destroy_tensor = reinterpret_cast<aclnnStatus (*)(const aclTensor *)>(
        get_acl_meta_func("aclDestroyTensor"));
    destroy_tensor(tensor);
}

inline void destroy_acl_int_array(aclIntArray *array) {
    if (array == nullptr) {
        return;
    }
    auto destroy_array = reinterpret_cast<aclnnStatus (*)(const aclIntArray *)>(
        get_acl_meta_func("aclDestroyIntArray"));
    destroy_array(array);
}

inline aclrtStream get_current_npu_stream() {
    // Get the current torch_npu stream from Python to avoid a direct dependency on torch_npu C++ headers or libraries.
    pybind11::object stream_obj =
        pybind11::module_::import("torch_npu").attr("npu").attr("current_stream")();
    int64_t raw_stream = stream_obj.attr("npu_stream").cast<int64_t>();
    return reinterpret_cast<aclrtStream>(raw_stream);
}

} // namespace gym_test_bridge

#endif // PYPTO_GYM_ACLNN_BRIDGE_COMMON_H
