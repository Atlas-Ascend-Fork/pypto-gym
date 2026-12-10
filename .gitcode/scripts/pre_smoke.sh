#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

log() {
  echo "===================================================================="
  echo "$(date '+%Y%m%d.%H%M%S') : $*"
  echo "===================================================================="
}

# 结果检查: 退出码非 0 或日志中含 FAILED/ERROR 均判失败
check_result() {
  local rc="$1" log_file="$2" label="$3"
  if [ "${rc}" -ne 0 ]; then
    echo "$(date +%Y%m%d.%H%M%S) : ${label} failed, exit code ${rc}"
    exit 1
  fi
  if grep -E '(^|[[:space:]])(FAILED|ERRORS?)([[:space:]]|$)|[0-9]+ (failed|errors?)\b' "${log_file}"; then
    echo "$(date +%Y%m%d.%H%M%S) : ${label} failed"
    exit 1
  fi
}

# PTO-ISA .run 安装包下载域名白名单(CWE-494): 仅允许从发布方受控站点下载可执行安装包,
# 白名单外地址一律拒绝下载执行, 防止任意 URL 指向被投毒/被篡改的安装包。
# 校验逻辑收敛在本脚本(pypto_gym_smoke.sh 可能被外部篡改, 不承担安全校验职责)
PTO_ISA_URL_DOMAIN_WHITELIST=(
    "ascend-ci.obs.cn-north-4.myhuaweicloud.com"
)

check_pto_isa_url() {
  local url="$1"
  local host
  local allowed
  if [[ "$url" != https://* ]]; then
    echo "$(date +%Y%m%d.%H%M%S) : PTO_ISA_URL must use https scheme, refuse to download: $url"
    exit 1
  fi
  host="${url#https://}"
  host="${host%%/*}"      # 去掉 path
  host="${host#*@}"       # 去掉 userinfo
  host="${host%%:*}"      # 去掉 port
  host="${host,,}"        # 域名比较统一小写
  for allowed in "${PTO_ISA_URL_DOMAIN_WHITELIST[@]}"; do
    if [ "$host" = "$allowed" ] || [[ "$host" == *."$allowed" ]]; then
      echo "[INFO] pto-isa url host '$host' passed download domain whitelist"
      return 0
    fi
  done
  echo "$(date +%Y%m%d.%H%M%S) : PTO_ISA_URL host '$host' is not in the download domain whitelist: ${PTO_ISA_URL_DOMAIN_WHITELIST[*]}"
  exit 1
}

# PYPTO_RUN_URL 下载域名白名单(CWE-494): 与 PTO-ISA 相同策略, 仅允许从受控站点下载.
PYPTO_RUN_URL_DOMAIN_WHITELIST=(
    "ascend-ci.obs.cn-north-4.myhuaweicloud.com"
)

check_pypto_run_url() {
  local url="$1"
  local host
  local allowed
  if [[ "$url" != https://* ]]; then
    echo "$(date +%Y%m%d.%H%M%S) : PYPTO_RUN_URL must use https scheme, refuse to download: $url"
    exit 1
  fi
  host="${url#https://}"
  host="${host%%/*}"      # 去掉 path
  host="${host#*@}"       # 去掉 userinfo
  host="${host%%:*}"      # 去掉 port
  host="${host,,}"        # 域名比较统一小写
  for allowed in "${PYPTO_RUN_URL_DOMAIN_WHITELIST[@]}"; do
    if [ "$host" = "$allowed" ] || [[ "$host" == *."$allowed" ]]; then
      echo "[INFO] pypto run url host '$host' passed download domain whitelist"
      return 0
    fi
  done
  echo "$(date +%Y%m%d.%H%M%S) : PYPTO_RUN_URL host '$host' is not in the download domain whitelist: ${PYPTO_RUN_URL_DOMAIN_WHITELIST[*]}"
  exit 1
}

export ASCEND_GLOBAL_LOG_LEVEL=2
export ASCEND_SLOG_PRINT_TO_STDOUT=0
source /usr/local/Ascend/cann/set_env.sh
pip3 install psutil

log "init test case, please wait ..."
rm -rf /root/ascend/log

# ==============================
# 运行冒烟测试
# pto-isa 包架构由 export 控制: PTO_ISA_ARCH=aarch64(默认)/x86_64;
# PTO_ISA_URL 可直接覆盖完整下载地址(优先级高于 PTO_ISA_ARCH), 域名必须在白名单内;
# 下载与校验全部收敛在本脚本: 域名白名单 -> wget -> 内嵌完整性校验(.run --check),
# 校验通过后把本地包路径传给 smoke 脚本安装, smoke 脚本只安装本地包, 不再自行下载
# ==============================
case "${PTO_ISA_ARCH:-aarch64}" in
    arm|aarch64)      pto_arch="aarch64" ;;
    x86|x86_64|amd64) pto_arch="x86_64" ;;
    *) echo "invalid PTO_ISA_ARCH=${PTO_ISA_ARCH} (expected aarch64/arm or x86_64/x86)"; exit 1 ;;
esac
pto_url="${PTO_ISA_URL:-https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/pto-isa/daily/cann-pto-isa_linux-${pto_arch}.run}"
echo "[INFO] pto-isa package url: ${pto_url}"

# ==============================
# 下载并校验 pto-isa 安装包(CWE-494): 任一步失败直接终止(fail-closed)
# ==============================
PTO_ISA_PKG_DIR="${WORKSPACE}/pto_isa_pkg"
mkdir -p "${PTO_ISA_PKG_DIR}"
pto_pkg="${PTO_ISA_PKG_DIR}/cann-pto-isa_linux-${pto_arch}.run"
check_pto_isa_url "${pto_url}"
rm -f "${pto_pkg}"
if ! wget -O "${pto_pkg}" "${pto_url}"; then
    echo "$(date +%Y%m%d.%H%M%S) : pto-isa package download failed: ${pto_url}"
    exit 1
fi
if ! bash "${pto_pkg}" --check; then
    echo "$(date +%Y%m%d.%H%M%S) : pto-isa package integrity check failed, package may be corrupted or tampered: ${pto_pkg}"
    rm -f "${pto_pkg}"
    exit 1
fi
echo "[INFO] pto-isa package downloaded and integrity-verified: ${pto_pkg}"

# ==============================
# 下载 pypto run 包(CWE-494): 与 PTO-ISA 一致, 下载与域名校验收敛在本脚本,
# 传给 smoke 的是本地包路径; smoke 不再接受 URL / 自行下载.
# ==============================
PYPTO_RUN_PKG=""
if [ -n "${PYPTO_RUN_URL:-}" ]; then
    check_pypto_run_url "${PYPTO_RUN_URL}"
    PYPTO_RUN_PKG_DIR="${WORKSPACE}/pypto_run_pkg"
    mkdir -p "${PYPTO_RUN_PKG_DIR}"
    PYPTO_RUN_PKG="${PYPTO_RUN_PKG_DIR}/pypto_run.tar.gz"
    rm -f "${PYPTO_RUN_PKG}"
    if ! wget -O "${PYPTO_RUN_PKG}" "${PYPTO_RUN_URL}"; then
        echo "$(date +%Y%m%d.%H%M%S) : pypto run package download failed: ${PYPTO_RUN_URL}"
        exit 1
    fi
    if [ ! -s "${PYPTO_RUN_PKG}" ]; then
        echo "$(date +%Y%m%d.%H%M%S) : pypto run package is empty: ${PYPTO_RUN_PKG}"
        exit 1
    fi
    echo "[INFO] pypto run package downloaded: ${PYPTO_RUN_PKG}"
fi

log "start run test case, please wait ..."
echo "==============start smoke testing================="
# PYPTO_RUN_URL: compile.sh(stage2) 已编好的 pypto run 包下载地址, 由 workflow run:| 导出
#   (x86 -> pypto_run_x86.tar.gz / aarch64 -> pypto_run_arm.tar.gz);
#   非空时由本脚本校验域名并下载, 传给 smoke 本地包路径; 为空时 smoke 回退 clone+build.
smoke_args=(--src "${WORKSPACE}" --pto_isa_pkg "${pto_pkg}" --src_target_branch master
    --f "${WORKSPACE}/pr_filelist.txt" --ci)
if [ -n "${PYPTO_RUN_PKG}" ]; then
    smoke_args+=(--pypto_run_pkg "${PYPTO_RUN_PKG}")
fi
bash pypto_gym_smoke.sh "${smoke_args[@]}" 2>&1 | tee -a ./run_test.log
smoke_rc=${PIPESTATUS[0]}

# ==============================
# 打包 log 并上传
# ==============================
mkdir -p /root/ascend
slog_name="slog.tar.gz"
tar -zcf "${slog_name}" -C /root/ascend log

# upload plog
# if python3 /home/upload.py --bucket-name "ascend-ci" --action upload  --local-file "slog.tar.gz" --obs-object-key "${repo_name}/package/${pr_id}/${slog_name}"; then
#   echo "::set-output var=plog_url:https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/${repo_name}/package/${pr_id}/slog.tar.gz"
# fi

log "checking NPU status ..."
mkdir -p ./npu_log
npu-smi info 2>&1 | tee ./npu_log/npu_info.log

check_result "${smoke_rc}" "./run_test.log" "run test case (smoke)"

# ==============================
# gym ST 看护(aclnn 模式): build_ci.py --stest
# 仅 950(A5) 卡执行, 开关与 pypto_gym_smoke.sh 冒烟一致: export GYM_SMOKE_SOC
#   950/ascend950      执行 stest
#   910/ascend910/未设置  跳过(gym ST 用例及 950 run 包仅适配 A5)
# 可调: GYM_STEST_TIMEOUT(build_ci.py 总超时秒数, 默认 2700)
#       GYM_STEST_FILTER(pytest -k 过滤表达式, 空=全量)
# 注意: 流水 step 的 timeout-minutes 需覆盖 冒烟+gym构建+ST 总耗时
# ==============================
case "${GYM_SMOKE_SOC:-910}" in
    950|ascend950|950pr|950PR) ;;
    910|ascend910)
      log "run gym stest skipped (GYM_SMOKE_SOC=${GYM_SMOKE_SOC:-910})"
      exit 0 ;;
    *) echo "invalid GYM_SMOKE_SOC=${GYM_SMOKE_SOC} (expected 910/ascend910 or 950/ascend950)"; exit 1 ;;
esac

# Python 解释器锁定(/opt/conda/bin/python3 优先, 回退 PATH 中 python3)并导出给 cmake:
# 避免子 configure find_package 误选其它 python, 导致 pybind 测试桥与运行解释器版本错配
GYM_PYTHON3=/opt/conda/bin/python3
[ -x "${GYM_PYTHON3}" ] || GYM_PYTHON3=$(command -v python3)
if [ -z "${GYM_PYTHON3}" ] || [ ! -x "${GYM_PYTHON3}" ]; then
    echo "$(date +%Y%m%d.%H%M%S) : gym stest python3 not found or not executable"
    exit 1
fi
if ! "${GYM_PYTHON3}" -c 'import torch, torch_npu' >/dev/null 2>&1; then
    echo "$(date +%Y%m%d.%H%M%S) : torch/torch_npu import failed under ${GYM_PYTHON3} ($("${GYM_PYTHON3}" -V 2>&1))"
    exit 1
fi
export Python3_EXECUTABLE="${GYM_PYTHON3}"
export Python3_ROOT_DIR="$(dirname "$(dirname "${GYM_PYTHON3}")")"
log "gym stest python check ok: ${GYM_PYTHON3} ($("${GYM_PYTHON3}" -V 2>&1)), Python3_ROOT_DIR=${Python3_ROOT_DIR}"

STEST_ARG="--stest"
[ -n "${GYM_STEST_FILTER}" ] && STEST_ARG="--stest=${GYM_STEST_FILTER}"

cd "${WORKSPACE}" || exit 1
# gym run 包复用 compile 产物: 下载 build_whl_run_<arch>.tar.gz 解出 .run 传给
# --stest-pkg, stest 只做轻量 aclnn bridges 构建 + 装包(跳过 gym 内核编译风暴);
# GYM_PKG_URL 为空时回退原全量构建流程
STEST_PKG=""
if [ -n "${GYM_PKG_URL}" ]; then
    rm -rf "${WORKSPACE}/gym_pkg" && mkdir -p "${WORKSPACE}/gym_pkg"
    if wget -q -O "${WORKSPACE}/gym_pkg/gym_bundle.tar.gz" "${GYM_PKG_URL}"; then
        tar -zxf "${WORKSPACE}/gym_pkg/gym_bundle.tar.gz" -C "${WORKSPACE}/gym_pkg"
        STEST_PKG=$(find "${WORKSPACE}/gym_pkg" -type f -name "cann-*pypto_gym*.run" -print -quit)
    fi
    if [ -z "${STEST_PKG}" ]; then
        echo "$(date +%Y%m%d.%H%M%S) : gym package download/extract failed from ${GYM_PKG_URL}"
        exit 1
    fi
    echo "$(date +%Y%m%d.%H%M%S) : gym stest reuses prebuilt package: ${STEST_PKG}"
fi
STEST_PKG_ARG=""
[ -n "${STEST_PKG}" ] && STEST_PKG_ARG="--stest-pkg ${STEST_PKG}"

# 三方库不传 cann_3rd_lib_path, 与 compile.sh(stage2) 一致, 由 prepare_3rd.cmake 回退 FetchContent
"${GYM_PYTHON3}" build_ci.py --pkg-type run "${STEST_ARG}" ${STEST_PKG_ARG} --timeout "${GYM_STEST_TIMEOUT:-2700}" 2>&1 | tee -a ./run_stest.log
stest_rc=${PIPESTATUS[0]}
check_result "${stest_rc}" "./run_stest.log" "run gym stest"
echo "$(date +%Y%m%d.%H%M%S) : run gym stest success"
