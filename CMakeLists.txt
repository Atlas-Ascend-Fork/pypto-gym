# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.18.4)

# 必须在 project() 命令之前执行
option(ENABLE_FEATURE_PACKING_WHL_INTO_RUN "Wrap an existing wheel in a CPack package (run/deb/rpm)" OFF)
set(VENDOR_NAME             "pypto_gym"     CACHE STRING "vendor name inside the wheel")
set(PACKAGE_TYPE            "run"           CACHE STRING "CPack package type: run/rpm/deb/all")
set(ASCEND_COMPUTE_UNIT     "ascend950"     CACHE STRING "soc that need to be compiled")

include(cmake/prepare_3rd.cmake)

project(pypto_gym
        LANGUAGES C CXX
        VERSION 1.0.0
)
init_cann_project()
add_cann_target_options()

if (ENABLE_FEATURE_PACKING_WHL_INTO_RUN)
    # cpack 版本
    include(version.cmake)
    add_cann_version_info_targets()
    # cpack 打包流程
    include(cmake/package.cmake)
    set_cann_cpack_config(${VENDOR_NAME} COMPUTE_UNIT "${ASCEND_COMPUTE_UNIT}"
                          OUTPUT "${RUN_OUTPUT_DIR}" PACKAGE_TYPE "${PACKAGE_TYPE}")
    return()
endif()


########################################################################################################################
# 基础配置
########################################################################################################################

# 路径配置
get_filename_component(PYPTO_GYM_SRC_DIR        "${CMAKE_CURRENT_SOURCE_DIR}"      REALPATH)

# 公开编译开关(build)
set(ASCEND_OP_NAME                "ALL"            CACHE STRING "operators that need to be compiled")
option(ENABLE_OPS_HOST            "Build ops host."                 ON)
option(ENABLE_OPS_KERNEL          "Build ops kernel."               ON)
option(ENABLE_ASAN                "Enable AddressSanitizer (host side)." OFF)
option(ENABLE_UBSAN               "Enable UndefinedBehaviorSanitizer (host side)." OFF)

# 公开编译开关(tests)
option(ENABLE_TORCH_BINDINGS "Install Torch binding sources for runtime JIT." ON)
option(ENABLE_TESTS "Enable tests" OFF)  # 算子级 dispatcher 据此派发 tests/ 目录; 亦为 config.cmake 预留 XSAN 块的激活条件

# 缺省编译配置, 编译函数, 反射载体 stub
include(cmake/config.cmake)
include(cmake/func.cmake)
include(cmake/obj_func.cmake)
include(cmake/aicpu.cmake)

########################################################################################################################
# 编译流程
########################################################################################################################

# 测试侧 CMake 目标入口(仅 ENABLE_TESTS 时引入):
#       1. 需先于算子目录创建, 供算子 tests target link 其中定义的目标.
#       2. 逐级 add_subdirectory(tests/ops/pro/aclnn), 后续测试侧目标在对应层级扩展.
#       3. torch 依赖已在 cmake/config.cmake(根作用域)查找, imported target 对算子 tests 子目录可见.
if (ENABLE_TESTS)
    add_subdirectory(tests)
endif()
if (NOT PREPARE_BUILD)
    add_subdirectory(python)
endif()

# 算子接入: 发现 ops/{pro,tensor} 树, add 算子级目录(dispatcher 派发 op_host/tests).
# 算子侧只做"申报"(宏登记源到全局属性), 目标创建在接入后的 custom_build.cmake 读回完成.
gym_op_discovery(OP_LIST OP_DIR_LIST)
foreach(_op_dir ${OP_DIR_LIST})
    add_subdirectory(${_op_dir})
endforeach()
if (NOT PREPARE_BUILD)
    gym_finalize_torch_bindings()
endif()

# AICPU kernel 汇总: 所有算子接入后链接单一 .so 并合并 opInfo json(仅存在 aicpu kernel 时生效)
if (NOT PREPARE_BUILD)
    gym_finalize_aicpu_kernels()
endif()

# 读回算子登记, 创建 host 侧目标(三 .so/核对程序)与 kernel 编译链
include(cmake/custom_build.cmake)       # TODO 看看能不能去掉
