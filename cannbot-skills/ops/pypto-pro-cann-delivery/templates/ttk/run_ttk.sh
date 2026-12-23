#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Run the installed operator package through TTK ACLNN/GEIR and gate on
# per-case precision_status.
set -euo pipefail

RUN_ACLNN="${RUN_ACLNN-1}"
RUN_GEIR="${RUN_GEIR-1}"
case "$RUN_ACLNN:$RUN_GEIR" in
    1:1|1:0|0:1) ;;
    *)
        echo "RUN_ACLNN 和 RUN_GEIR 只能为 0 或 1，且至少启用一路" >&2
        exit 2
        ;;
esac

SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TTK_REPO="${TTK_REPO:?set TTK_REPO to the ops-test-kit checkout}"
CUSTOM_OPP="${CUSTOM_OPP:?set CUSTOM_OPP to <install_prefix>/vendors/<vendor>}"
DEVICES="${DEVICES:-0}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
OUT="${OUT:-${SUITE_DIR}/results/$(date +%Y%m%d_%H%M%S)_$$}"
PY="${PYTHON:-python3}"
DEPS="${TTK_DEPS:-}"          # optional extra Python deps (e.g. decorator/scipy)
SEED="${SEED:-}"              # optional fixed --seed for reproducible inputs
RUN_VALIDATE="${RUN_VALIDATE:-0}"

if [[ "$RUN_GEIR" == "1" ]]; then
    read -r -a geir_args <<< "${GEIR_ARGS:-}"
    for option in "${geir_args[@]}"; do
        name="${option%%=*}"
        # TTK's argparse also accepts unambiguous long option prefixes.
        if [[ "$name" == --?* && --no-prof == "$name"* ]]; then
            echo "GEIR 验收须上板，禁止使用 --no-prof 及其缩写" >&2
            exit 2
        fi
        if [[ "$name" == --?* && --manual-data-dirs == "$name"* ]]; then
            echo "use bundled CSV manual binaries for verified GEIR runs" >&2
            exit 2
        fi
    done
fi

if [[ ! -f "$TTK_REPO/ttk/__main__.py" ]]; then
    echo "TTK_REPO must contain ttk/__main__.py: $TTK_REPO" >&2
    exit 2
fi
if [[ ! -d "$CUSTOM_OPP" ]]; then
    echo "CUSTOM_OPP does not exist: $CUSTOM_OPP" >&2
    exit 2
fi
for required in golden.py check_golden_equivalence.py check_ttk_results.py; do
    if [[ ! -f "$SUITE_DIR/$required" ]]; then
        echo "suite is incomplete: missing $required" >&2
        exit 2
    fi
done

TTK_REPO="$(cd "$TTK_REPO" && pwd)"
CUSTOM_OPP="$(cd "$CUSTOM_OPP" && pwd)"
if [[ -n "$DEPS" ]]; then
    DEPS="$(cd "$DEPS" && pwd)"
fi

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
OUT_LOCK="$OUT/.ttk-run-lock"
if ! mkdir "$OUT_LOCK"; then
    echo "result directory is already in use: $OUT" >&2
    exit 2
fi
trap 'rmdir -- "$OUT_LOCK"' EXIT
existing="$(find "$OUT" -mindepth 1 -maxdepth 1 ! -name .ttk-run-lock -print -quit)"
if [[ -n "$existing" ]]; then
    echo "result directory must be empty: $OUT" >&2
    exit 2
fi
{
    echo "TTK_REPO=$TTK_REPO"
    echo "CUSTOM_OPP=$CUSTOM_OPP"
    echo "DEVICES=$DEVICES"
    echo "CANN_ENV=$CANN_ENV"
    echo "OUT=$OUT"
    echo "RUN_ACLNN=$RUN_ACLNN"
    echo "RUN_GEIR=$RUN_GEIR"
    echo "PY=$PY"
    echo "TTK_DEPS=${DEPS:-<none>}"
    echo "SEED=${SEED:-<none>}"
    echo "RUN_VALIDATE=$RUN_VALIDATE"
} | tee "$OUT/env.log"

if [[ -f "$CANN_ENV" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "$CANN_ENV"
    set -u
else
    echo "warning: CANN_ENV not found: $CANN_ENV" >&2
fi
if [[ -z "${CUSTOM_OPP_SET_ENV:-}" && -f "$CUSTOM_OPP/bin/set_env.bash" ]]; then
    CUSTOM_OPP_SET_ENV="$CUSTOM_OPP/bin/set_env.bash"
fi
if [[ -n "${CUSTOM_OPP_SET_ENV:-}" ]]; then
    if [[ -f "$CUSTOM_OPP_SET_ENV" ]]; then
        set +u
        # shellcheck disable=SC1090
        source "$CUSTOM_OPP_SET_ENV"
        set -u
    else
        echo "warning: CUSTOM_OPP_SET_ENV not found: $CUSTOM_OPP_SET_ENV" >&2
    fi
fi

export ASCEND_CUSTOM_OPP_PATH="$CUSTOM_OPP"
unset TTK_OP_API_HEADER_PATH TTK_OP_API_SO_PATH
export PYTHONDONTWRITEBYTECODE=1
# warmup 按当前目录写入 kernel_meta，TTK 按 Python 包的父目录读取。
# 仅复制运行所需源码，让本轮工作目录、编译目录和 GEIR 缓存根一致。
sources=(ttk)
if [[ -d "$TTK_REPO/csrc" ]]; then
    sources+=(csrc)
fi
tar -C "$TTK_REPO" --exclude=__pycache__ --exclude='*.pyc' --exclude=build -cf - "${sources[@]}" |
    tar -C "$OUT" -xf -
export PYTHONPATH="$OUT${DEPS:+:$DEPS}${PYTHONPATH:+:$PYTHONPATH}"
{
    echo "ASCEND_OPP_PATH=${ASCEND_OPP_PATH:-}"
    echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
} | tee -a "$OUT/env.log"
printf '%s\n' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | tee "$OUT/ld_library_path.txt" >/dev/null

# Both the CPU gate and TTK resolve relative manual paths from this directory.
if [[ -d "$SUITE_DIR/assets" ]]; then
    ln -s "$SUITE_DIR/assets" "$OUT/assets"
fi
cd "$OUT"
if [[ -f "$SUITE_DIR/device_cores.json" || -f "$SUITE_DIR/device_cores.py" ]]; then
    "$PY" "$SUITE_DIR/device_cores.py" "$DEVICES" --check "$SUITE_DIR/device_cores.json" \
        | tee "$OUT/device_cores.log"
fi
TORCH_DEVICE_BACKEND_AUTOLOAD=0 RUN_ACLNN="$RUN_ACLNN" RUN_GEIR="$RUN_GEIR" \
    "$PY" "$SUITE_DIR/check_golden_equivalence.py" 2>&1 | tee "$OUT/golden_equivalence.log"

"$PY" -m ttk info 2>&1 | tee "$OUT/ttk_info.log"

SEED_ARGS=()
if [[ -n "$SEED" ]]; then
    SEED_ARGS+=(--seed "$SEED")
fi

run_ttk() {
    local subcommand="$1"
    shift
    echo "+ $PY -m ttk $subcommand $*" | tee -a "$OUT/commands.log"
    "$PY" -m ttk "$subcommand" "$@" 2>&1 | tee -a "$OUT/${subcommand}.log"
}

CHECK_ARGS=()

if [[ "$RUN_ACLNN" == "1" ]]; then
    if [[ "$RUN_VALIDATE" == "1" ]]; then
        "$PY" -m ttk aclnn -i "$SUITE_DIR/cases_aclnn.csv" \
            --plugin "$SUITE_DIR/golden.py" --devices "$DEVICES" --validate \
            2>&1 | tee -a "$OUT/aclnn.log"
    fi
    run_ttk aclnn -i "$SUITE_DIR/cases_aclnn.csv" \
        --plugin "$SUITE_DIR/golden.py" --devices "$DEVICES" "${SEED_ARGS[@]}" \
        -o "$OUT/aclnn_result.csv"
    CHECK_ARGS+=(--check "$SUITE_DIR/cases_aclnn.csv" "$OUT/aclnn_result.csv")
fi

if [[ "$RUN_GEIR" == "1" ]]; then
    geir_args+=(-i "$SUITE_DIR/cases_geir.csv" --plugin "$SUITE_DIR/golden.py"
                --devices "$DEVICES" "${SEED_ARGS[@]}" -b)
    # 复用当前 TTK 的参数解析器，保留 -d 默认同时启用静态模式的语义。
    modes="$("$PY" - "${geir_args[@]}" <<'PY'
import argparse
import sys

from ttk.cli.bridge import parse_cli_bool
from ttk.cli.geir import register_geir_command

parser = register_geir_command(argparse.ArgumentParser().add_subparsers())
args = parser.parse_args()
enabled = []
if args.const is None or parse_cli_bool(args.const):
    enabled.append("cst")
if args.dynamic is not None and parse_cli_bool(args.dynamic):
    enabled.append("dyn")
if not enabled or args.no_prof:
    parser.error("GEIR 真机验收至少启用一种模式，禁止 --no-prof")
sys.stdout.write(" ".join(enabled))
PY
)"
    case "$modes" in
        cst|dyn|"cst dyn") ;;
        *) echo "无法确定 GEIR 执行模式" >&2; exit 2 ;;
    esac
    result="$OUT/geir_result.csv"
    read -r -a selected_modes <<< "$modes"
    for mode in "${selected_modes[@]}"; do
        switches=(-c=true -d=false)
        if [[ "$mode" == "dyn" ]]; then
            switches=(-c=false -d=true)
        fi
        run_ttk geir "${geir_args[@]}" "${switches[@]}" -o "$result"
        CHECK_ARGS+=(--geir "$mode" "$SUITE_DIR/cases_geir.csv" "$result")
        result="$OUT/geir_dynamic_result.csv"
    done
fi

"$PY" "$SUITE_DIR/check_ttk_results.py" "${CHECK_ARGS[@]}" | tee "$OUT/check.log"
echo "TTK acceptance passed. Evidence: $OUT"
