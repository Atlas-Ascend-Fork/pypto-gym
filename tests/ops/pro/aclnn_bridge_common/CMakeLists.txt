# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Shared Pro ACLNN bridge support: a header-only INTERFACE target and helpers for building operator bridges.
# The root CMakeLists brings this directory in through add_subdirectory when ENABLE_TESTS is set.
# Reuse the Torch variables and imported target found at the root scope by cmake/config.cmake.

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
add_library(aclnn_bridge_common INTERFACE)
target_include_directories(aclnn_bridge_common
        INTERFACE
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${TORCH_INCLUDE_DIRS}
                ${Python3_INCLUDE_DIRS}
                ${ASCEND_CANN_PACKAGE_PATH}/include
)
target_link_libraries(aclnn_bridge_common
        INTERFACE
                ${TORCH_LIBRARIES}
                ${TORCH_PYTHON_LIB}
                dl
)

# Create an operator ACLNN bridge with aclnn_bridge_<op> as the source basename, target, artifact, and module name.
# Call from the operator's tests/aclnn_bridge/CMakeLists.txt, with that directory as CMAKE_CURRENT_SOURCE_DIR.
function(gym_add_aclnn_bridge op_name)
    set(_bridge_target "aclnn_bridge_${op_name}")
    set(_bridge_source "${CMAKE_CURRENT_SOURCE_DIR}/aclnn_bridge_${op_name}.cpp")
    if (NOT EXISTS "${_bridge_source}")
        message(FATAL_ERROR "aclnn bridge source not found: ${_bridge_source}")
    endif()
    add_library(${_bridge_target} SHARED EXCLUDE_FROM_ALL "${_bridge_source}")
    set_target_properties(${_bridge_target} PROPERTIES
            PREFIX ""
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
    target_link_libraries(${_bridge_target} PRIVATE aclnn_bridge_common)
    add_dependencies(gym_test_bridges ${_bridge_target})
    message(STATUS "aclnn bridge: ${_bridge_source} -> ${CMAKE_BINARY_DIR}/tests/${_bridge_target}.so")
endfunction()
