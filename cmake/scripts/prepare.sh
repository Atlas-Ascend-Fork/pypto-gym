#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 二次构建入口: 主 configure 期由 cmake/config.cmake 调用,
# 以 PREPARE_BUILD=ON 再跑一次 cmake 并 make prepare_build, 产出 autogen 与 impl.
# 准备阶段不编译 Torch 绑定，显式关闭以避免使用主构建的默认开启值。

set -euo pipefail

die() {
    echo "prepare.sh: $*" >&2
    exit 1
}

# 带值选项校验: 调用方传入自身 $# 与待消费的值(${2-}), 缺值或误吞后续选项时立即失败,
# 避免 shift 2 失败后循环继续(参数耗尽时会原地死循环)。
require_value() {
    local option="$1"
    local arg_count="$2"
    local value="${3-}"
    if [[ "${arg_count}" -lt 2 ]]; then
        die "option '${option}' requires a value"
    fi
    if [[ "${value}" == -* ]]; then
        die "option '${option}' requires a value, got option '${value}'"
    fi
}

CPU_NUM=$(grep -c "^processor" /proc/cpuinfo) || CPU_NUM=1
JOB_NUM="-j$((CPU_NUM * 2))"

while [[ $# -gt 0 ]]; do
    case "$1" in
    -s) require_value "$1" "$#" "${2-}"; PATH_TO_SOURCE="$2"; shift 2 ;;
    -b) require_value "$1" "$#" "${2-}"; PATH_TO_BUILD="$2"; shift 2 ;;
    -p) require_value "$1" "$#" "${2-}"; ASCEND_CANN_PACKAGE_PATH="$2"; shift 2 ;;
    --autogen-dir) require_value "$1" "$#" "${2-}"; ASCEND_AUTOGEN_DIR="$2"; shift 2 ;;
    --binary-out-dir) require_value "$1" "$#" "${2-}"; ASCEND_BINARY_OUT_DIR="$2"; shift 2 ;;
    --impl-out-dir) require_value "$1" "$#" "${2-}"; ASCEND_IMPL_OUT_DIR="$2"; shift 2 ;;
    --op-build-tool) require_value "$1" "$#" "${2-}"; OP_BUILD_TOOL="$2"; shift 2 ;;
    --ascend-cmake-dir) require_value "$1" "$#" "${2-}"; ASCEND_CMAKE_DIR="$2"; shift 2 ;;
    --ascend-compute_unit) require_value "$1" "$#" "${2-}"; ASCEND_COMPUTE_UNIT="$2"; shift 2 ;;
    --ascend-op_name) require_value "$1" "$#" "${2-}"; ASCEND_OP_NAME="$2"; shift 2 ;;
    --python3) require_value "$1" "$#" "${2-}"; PYTHON3_EXECUTABLE="$2"; shift 2 ;;
    *) die "unknown arg: $1" ;;
    esac
done

[[ -n "${PATH_TO_SOURCE:-}" ]] || die "missing required option: -s <source-dir>"
[[ -n "${PATH_TO_BUILD:-}" ]] || die "missing required option: -b <build-dir>"
[[ -d "${PATH_TO_SOURCE}" ]] || die "source directory not found: ${PATH_TO_SOURCE}"

convert_string() { echo "${1:-}" | sed 's/::/;/g'; }

CONVERT_ASCEND_COMPUTE_UNIT="$(convert_string "${ASCEND_COMPUTE_UNIT:-}")"
CONVERT_ASCEND_OP_NAME="$(convert_string "${ASCEND_OP_NAME:-}")"

# 规范化路径后校验构建目录: 禁止删除根目录、非目录路径, 以及会连带删除源码树的目录.
PATH_TO_SOURCE="$(cd "${PATH_TO_SOURCE}" && pwd -P)"
if [[ ! -d "${PATH_TO_BUILD}" && ( -e "${PATH_TO_BUILD}" || -L "${PATH_TO_BUILD}" ) ]]; then
    die "build path exists but is not a directory: ${PATH_TO_BUILD}"
fi
mkdir -p "${PATH_TO_BUILD}"
PATH_TO_BUILD="$(cd "${PATH_TO_BUILD}" && pwd -P)"
if [[ "${PATH_TO_BUILD}" == //* ]]; then
    PATH_TO_BUILD="/${PATH_TO_BUILD#//}"
fi
if [[ "${PATH_TO_BUILD}" == "/" || "${PATH_TO_SOURCE}" == "${PATH_TO_BUILD}" ||
      "${PATH_TO_SOURCE}" == "${PATH_TO_BUILD}/"* ]]; then
    die "refusing to remove build directory '${PATH_TO_BUILD}' that contains source '${PATH_TO_SOURCE}'"
fi

rm -rf "${PATH_TO_BUILD}"
mkdir -p "${PATH_TO_BUILD}"
cd "${PATH_TO_BUILD}"

# 透传主 configure 解析的 Python3, 保证二次构建与入口(build_ci.py)使用同一解释器;
# 未提供时保持原有 find_package(Python3) 自发现行为(独立手工调用场景).
CMAKE_ARGS=(
    -DBUILD_OPEN_PROJECT=ON
    -DPREPARE_BUILD=ON
    -DENABLE_TORCH_BINDINGS=OFF
    "-DCUSTOM_ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-}"
    "-DASCEND_AUTOGEN_DIR=${ASCEND_AUTOGEN_DIR:-}"
    "-DASCEND_BINARY_OUT_DIR=${ASCEND_BINARY_OUT_DIR:-}"
    "-DASCEND_IMPL_OUT_DIR=${ASCEND_IMPL_OUT_DIR:-}"
    "-DOP_BUILD_TOOL=${OP_BUILD_TOOL:-}"
    "-DASCEND_CMAKE_DIR=${ASCEND_CMAKE_DIR:-}"
    "-DASCEND_COMPUTE_UNIT=${CONVERT_ASCEND_COMPUTE_UNIT}"
    "-DASCEND_OP_NAME=${CONVERT_ASCEND_OP_NAME}"
)
if [[ -n "${PYTHON3_EXECUTABLE:-}" ]]; then
    CMAKE_ARGS+=("-DPython3_EXECUTABLE=${PYTHON3_EXECUTABLE}")
fi

cmake "${PATH_TO_SOURCE}" "${CMAKE_ARGS[@]}"

make "${JOB_NUM}" prepare_build
