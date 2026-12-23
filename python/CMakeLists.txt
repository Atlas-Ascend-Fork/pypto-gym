# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.

# Runtime-JIT delivery (decision 28): no binding compilation here and no
# torch/torch_npu build dependency. The payload ships the binding C++ sources
# (_csrc/) plus the Python entry package; pypto_gym._jit compiles the binding
# on first call against the user's actual torch/torch_npu (no rpath/RUNPATH
# involved, decision 29).
#
# Python sources are staged by setuptools build_py; CMake only installs the
# non-Python payload. The editable wheel imports Python files from source.
install(FILES pypto_gym/_bindings/csrc/gym_aclnn.h
    DESTINATION ${GYM_PY_ENTRY_DEST}/_bindings/csrc
    COMPONENT ${VENDOR_NAME})

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/build_info.json"
    "{\"soc_version\": \"${ASCEND_COMPUTE_UNIT}\"}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/build_info.json"
    DESTINATION ${GYM_VENDOR_DEST}
    COMPONENT ${VENDOR_NAME})

function(gym_add_torch_binding op_name)
    foreach(_extra ${ARGN})
        install(FILES "${_extra}"
            DESTINATION ${GYM_PY_ENTRY_DEST}/_bindings/csrc
            COMPONENT ${VENDOR_NAME})
    endforeach()
    install(FILES "${op_name}.cpp"
        DESTINATION ${GYM_PY_ENTRY_DEST}/_bindings/csrc
        COMPONENT ${VENDOR_NAME})
    install(FILES "${op_name}.py"
        DESTINATION ${GYM_PY_ENTRY_DEST}/_bindings/frontends
        COMPONENT ${VENDOR_NAME})
    # torchair GE/aclgraph 转换器注册模块(参考 ops-transformer graph_convert_* 模式);
    # 仅当算子提供该文件时随前端一并安装, 前端在模块尾部尝试导入(缺失即 no-op)。
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/graph_convert_${op_name}.py")
        install(FILES "graph_convert_${op_name}.py"
            DESTINATION ${GYM_PY_ENTRY_DEST}/_bindings/frontends
            COMPONENT ${VENDOR_NAME})
    endif()
    set_property(GLOBAL APPEND PROPERTY GYM_TORCH_OPS ${op_name})
endfunction()

function(gym_finalize_torch_bindings)
    get_property(_ops GLOBAL PROPERTY GYM_TORCH_OPS)
    if (NOT _ops)
        file(REMOVE "${CMAKE_BINARY_DIR}/torch_extension/operators.json")
        message(STATUS "Selected operators are delivered through ACLNN")
        return()
    endif()
    list(REMOVE_DUPLICATES _ops)
    list(JOIN _ops "\", \"" _ops_json)
    file(WRITE "${CMAKE_BINARY_DIR}/torch_extension/operators.json" "[\"${_ops_json}\"]\n")
    install(FILES "${CMAKE_BINARY_DIR}/torch_extension/operators.json"
        DESTINATION ${GYM_PY_ENTRY_DEST}/_bindings
        COMPONENT ${VENDOR_NAME})
endfunction()
