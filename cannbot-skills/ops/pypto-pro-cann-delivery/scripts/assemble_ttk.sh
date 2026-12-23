#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# 在本次生成的套件中装配通用入口，保留算子适配区、CSV 和原测试资产。
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
suite="$(cd "${1:?请指定本次生成的 ttk 目录}" && pwd)"
template="$root/templates/ttk"
gate=check_golden_equivalence.py
for file in "$gate" golden.py; do
    [[ -f "$suite/$file" ]] || { echo "缺少 $suite/$file" >&2; exit 1; }
done
# 与真机使用同一份 TTK 插件加载器，兼容显式注册和按类名发现。
PYTHONPATH="${TTK_REPO:+$TTK_REPO:}${TTK_DEPS:+$TTK_DEPS:}${PYTHONPATH:-}" \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${PYTHON:-python3}" -B - "$suite" <<'PY'
import ast
import csv
import json
import logging
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from ttk.core_modules.common.plugin.spec_loader import SpecLoader

suite = Path(sys.argv[1])
vendor = os.environ.get("CUSTOM_OPP")
loader = SpecLoader([str(suite / "golden.py")])


@lru_cache(maxsize=None)
def aclnn_signature(api):
    """只读取本次安装包生成的 C 声明，排除注释里重复列出的 Ref。"""
    include = Path(vendor) / "op_api/include/aclnnop"
    signature = re.compile(r"\b" + re.escape(api) + r"GetWorkspaceSize\s*\(([^()]*)\)\s*;")
    for header in include.glob("*.h"):
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", header.read_text(encoding="utf-8"), flags=re.S)
        match = signature.search(code)
        if not match:
            continue
        params = match.group(1).split(",")
        if len(params) < 2 or "uint64_t" not in params[-2] or "aclOpExecutor" not in params[-1]:
            sys.exit(f"请核对 {header} 中 {api} 的 workspace 和 executor 形参")
        names = set()
        slots = {"Tensor": 0, "Scalar": 0}
        for param in params[:-2]:
            kind = re.search(r"\bacl(Tensor|Scalar)(?:List)?\b", param)
            if kind:
                slots[kind.group(1)] += 1
                continue
            name = re.search(r"(\w+)\s*$", param)
            if not name:
                sys.exit(f"无法识别 {header} 中的形参 {param!r}")
            names.add(name.group(1))
        return names, slots
    sys.exit(f"在 {include} 找不到 {api}GetWorkspaceSize 声明，请核对 CUSTOM_OPP")


def check_signature(row, api):
    expected, slots = aclnn_signature(api)
    for kind, field in (("Tensor", "tensor_view_shapes"), ("Scalar", "scalar_dtypes")):
        values = ast.literal_eval((row.get(field) or "").strip() or "()")
        if not isinstance(values, (tuple, list)) or len(values) != slots[kind]:
            sys.exit(f"{row['testcase_name']} 的 {field} 应按安装头填写 {slots[kind]} 个形参槽")
    fields = (row.get("attributes") or "").strip() or "{}"
    try:
        attrs = ast.literal_eval(fields)
    except (SyntaxError, ValueError):
        attrs = json.loads(fields)
    if not isinstance(attrs, dict):
        sys.exit(f"{row['testcase_name']} 的 attributes 须为字典")
    if attrs.keys() != expected:
        sys.exit(f"{row['testcase_name']} 的 ACLNN 属性名与安装头不符，"
                 f"缺少 {sorted(expected - attrs.keys())}，多出 {sorted(attrs.keys() - expected)}")


def check_strides(shape, strides, name):
    if strides is None:
        return
    if not isinstance(shape, (tuple, list)) or not isinstance(strides, (tuple, list)) or len(shape) != len(strides):
        sys.exit(f"{name} 的视图形状和步长维数不匹配，请按原测试实际视图重新取值")
    for size, step in zip(shape, strides):
        if isinstance(size, (tuple, list)) or size is None:
            check_strides(size, step, name)


for lane, field in (("aclnn", "api_name"), ("geir", "op_name")):
    path = suite / f"cases_{lane}.csv"
    if not path.is_file():
        continue
    if lane == "aclnn" and not vendor:
        logging.warning("未设置 CUSTOM_OPP，尚未核对 ACLNN 安装头，交付前须指定安装目录重新装配")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("is_enabled") or "").strip().lower() in {"0", "false", "off", "no"}:
                continue
            name = (row.get(field) or "").strip()
            if not name or loader.load(name) is None:
                sys.exit(f"{path.name} 的 {field}={name!r} 无法由 TTK 加载，请检查插件注册与依赖")
            if lane == "aclnn":
                if vendor:
                    check_signature(row, name)
                # 整列留空或空元组表示未指定步长，由 TTK 构造连续视图。
                strides = ast.literal_eval((row.get("tensor_view_strides") or "").strip() or "()")
                if strides:
                    check_strides(ast.literal_eval(row["tensor_view_shapes"]), strides, row.get("testcase_name"))
PY

for marker in 'OPERATOR ADAPTER' 'generic framework'; do
    grep -Eq "^# =+ $marker" "$suite/$gate" || { echo "缺少 $marker 标记" >&2; exit 1; }
done
cmp <(sed '/^# .*OPERATOR ADAPTER/,$d' "$template/$gate") \
    <(sed '/^# .*OPERATOR ADAPTER/,$d' "$suite/$gate")
cmp <(sed -n '/^# .*generic framework/,$p' "$template/$gate") \
    <(sed -n '/^# .*generic framework/,$p' "$suite/$gate")
install -m 755 "$template/run_ttk.sh" "$suite/run_ttk.sh"
install -m 755 "$root/scripts/check_ttk_results.py" "$suite/check_ttk_results.py"
cmp "$template/run_ttk.sh" "$suite/run_ttk.sh"
cmp "$root/scripts/check_ttk_results.py" "$suite/check_ttk_results.py"
echo "通用入口与检查器已装配，尚未执行全量验收"
