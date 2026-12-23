#!/bin/sh
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -e

# 安全守卫（按检视意见重构）：防线一 系统目录黑名单（精确+前缀） → 防线二 家目录（getent 兜底，解析失败时告警并跳过） → 防线三 深度 ≥2 → 防线四 专属安装标记（share/info/pypto_gym），全部通过才允许删除
target_dir="$(pwd -P)"
# 防线一：系统关键目录黑名单（精确 + 前缀匹配；/usr /var /opt 仅拦根本身，其子路径可为合法安装位）
case "${target_dir}" in
    ""|"/"|"/etc"|"/etc/"*|"/boot"|"/boot/"*|"/dev"|"/dev/"*|"/proc"|"/proc/"*|"/sys"|"/sys/"*\
    |"/bin"|"/bin/"*|"/sbin"|"/sbin/"*|"/lib"|"/lib/"*|"/lib64"|"/lib64/"*|"/srv"|"/srv/"*\
    |"/run"|"/run/"*|"/mnt"|"/mnt/"*|"/media"|"/media/"*|"/usr"|"/var"|"/opt"|"/root"|"/home")
        echo "[cleanup] 拒绝危险删除目标: \"${target_dir}\"" >&2
        exit 1
        ;;
esac
# 防线二：用户家目录（精确匹配）。HOME 未设置、为空或不可用时不依赖 cd "${HOME}"
# （cd "" 在 bash 中会成功，home_dir 会被误解析为当前目录，导致守卫失效误拒），改用
# getent passwd 兜底解析真实家目录；两路都取不到时告警并跳过家目录校验，由系统目录
# 黑名单、路径深度和安装标记继续兜底，避免精简容器中随机 UID 导致清理钩子永久失败
home_dir=""
if [ -n "${HOME:-}" ] && [ -d "${HOME}" ]; then
    home_dir="$(cd "${HOME}" 2>/dev/null && pwd -P)" || home_dir=""
fi
if [ -z "${home_dir}" ] && command -v getent >/dev/null 2>&1; then
    account_home="$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)" || account_home=""
    if [ -n "${account_home}" ] && [ -d "${account_home}" ]; then
        home_dir="$(cd "${account_home}" 2>/dev/null && pwd -P)" || home_dir=""
    fi
fi
if [ -z "${home_dir}" ]; then
    echo "[cleanup] 警告: 无法确定用户家目录（HOME 未设置/不可用且 passwd 解析失败），跳过家目录校验" >&2
elif [ "${target_dir}" = "${home_dir}" ]; then
    echo "[cleanup] 拒绝危险删除目标: \"${target_dir}\"（用户家目录）" >&2
    exit 1
fi
# 防线三：路径深度校验（少于 2 层的目录不允许递归删除）
depth=$(printf '%s' "${target_dir#/}" | awk -F/ '{print NF}')
if [ "${depth}" -lt 2 ]; then
    echo "[cleanup] 拒绝危险删除目标: \"${target_dir}\"（路径层级过浅）" >&2
    exit 1
fi
# 防线四：安装标记校验——目标目录内必须存在 PyPTO_GYM 专属安装目录 share/info/pypto_gym，否则拒绝删除
if [ ! -d "${target_dir}/share/info/pypto_gym" ]; then
    echo "[cleanup] 拒绝删除: \"${target_dir}\" 未发现 PyPTO_GYM 安装目录（share/info/pypto_gym）" >&2
    exit 1
fi
echo "[cleanup] 将递归删除安装目录: \"${target_dir}\""
rm -rf -- "${target_dir}"
