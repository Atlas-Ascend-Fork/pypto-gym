# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""按照安装头和图原型初始化一个新 TTK 套件。用例、输入和判据仍由原测试决定。"""

import argparse
import json
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "ttk"
ACLNN_HEADER = (
    "testcase_name,api_name,tensor_view_shapes,tensor_dtypes,tensor_formats,scalar_dtypes,"
    "scalar_data_ranges,attributes,input_data_ranges,precision_tolerances,absolute_precision,"
    "output_tensor_indexes,output_inplace_indexes,soc_series,remark"
)
GEIR_HEADER = (
    "testcase_name,op_name,input_shapes,input_dtypes,output_shapes,output_dtypes,attributes,"
    "input_data_ranges,precision_tolerances,absolute_precision,soc_series,dyn_input_shapes,"
    "output_inplace_indexes,remark"
)


def _write_new(path, contents):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path, help="新建或空的 ttk 目录")
    parser.add_argument("--api-name", help="安装头中去掉 GetWorkspaceSize 后的 ACLNN 接口名")
    parser.add_argument("--op-name", help="GEIR 图原型对应的 op_name")
    args = parser.parse_args()
    if not (args.api_name or args.op_name):
        parser.error("至少指定一个入口")
    if args.api_name == args.op_name:
        parser.error("两个入口的注册键相同，无法区分 TestSpec")
    suite = args.suite
    suite.mkdir(parents=True, exist_ok=True)
    if any(suite.iterdir()):
        parser.error(f"{suite} 非空，不能覆盖已有套件")

    # 模板类名通用，生成显式注册字典供 TTK 优先匹配真实入口。
    registry = {}
    if args.api_name:
        registry[args.api_name] = "AclnnTestSpec"
        _write_new(suite / "cases_aclnn.csv", ACLNN_HEADER + "\n")
    if args.op_name:
        registry[args.op_name] = "GeirTestSpec"
        _write_new(suite / "cases_geir.csv", GEIR_HEADER + "\n")
    plugin = (TEMPLATE / "golden.py").read_text(encoding="utf-8")
    _write_new(suite / "golden.py", plugin + "\n\n__spec__ = " + json.dumps(registry, indent=4) + "\n")

    gate = "check_golden_equivalence.py"
    _write_new(suite / gate, (TEMPLATE / gate).read_text(encoding="utf-8"))
    (suite / "assets").mkdir()


if __name__ == "__main__":
    main()
