# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""按目标设备查询或核对预生成调度计划使用的核数。只在设备机运行。"""

import argparse
import json
import sys
from pathlib import Path


def query(device):
    import acl

    # CANN acl_rt.h 的 ACL_DEV_ATTR_CUBE_CORE_NUM / ACL_DEV_ATTR_VECTOR_CORE_NUM。
    attrs = {"cube_cores": 102, "vector_cores": 201}
    counts = {}
    for name, attr in attrs.items():
        value, status = acl.rt.get_device_info(device, attr)
        if status != 0 or value <= 0:
            raise RuntimeError(f"设备 {device} 查询 {name} 失败，返回码 {status}，值 {value}")
        counts[name] = value
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", help="目标设备编号，多个编号用逗号分隔")
    parser.add_argument("--check", type=Path, help="与生成调度计划时保存的 JSON 对照")
    args = parser.parse_args()
    expected = json.loads(args.check.read_text(encoding="utf-8")) if args.check else None
    for device in args.devices.split(","):
        actual = query(int(device))
        if expected is None and not args.check:
            expected = actual
        if actual != expected:
            parser.error(f"设备 {device} 的核数为 {actual}，计划依据为 {expected}。请重建计划及两路 CSV")
    # 标准输出直接重定向到 device_cores.json，不能带日志前缀。
    json.dump(expected, sys.stdout)


if __name__ == "__main__":
    main()
