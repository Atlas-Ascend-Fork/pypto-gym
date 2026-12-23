#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check TTK result CSV files against their case CSV files.

Usage:
    check_ttk_results.py \
        --check cases_aclnn.csv results/aclnn_result.csv \
        --check cases_geir.csv results/geir_result.csv

Exit code is 0 only when every enabled case has a complete PASS result
with precision evidence.
"""

import argparse
import ast
import csv
import logging
import sys
from pathlib import Path

FALSE_VALUES = {"0", "false", "no", "off"}
NON_EXECUTION_PRECISIONS = {
    "MANUAL_DATA_PREPARED",
    "SUPPRESSED",
    "NO_PROF",
    "CST_OFF",
    "DYN_OFF",
    "BIN_OFF",
    "STC_OFF",
    "DYN_UNSUPPORTED",
    "CST_UNSUPPORTED",
    "BIN_UNSUPPORTED",
    "STC_UNSUPPORTED",
    "EMPTY",
    "NONE",
    "GOLDEN_FAILURE",
    "COMPARE_FAILURE",
    "NO_OUTPUT",
    "EXEC_FAILURE",
}


def _checked_rows(path, reader):
    header = reader.fieldnames
    if not header:
        raise ValueError(f"{path}: missing CSV header")
    if len(header) != len(set(header)):
        raise ValueError(f"{path}: duplicate CSV column names")
    rows = []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{path}:{reader.line_num}: CSV row does not match the header")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def _read_csv(path):
    try:
        with Path(path).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, strict=True)
            return _checked_rows(path, reader)
    except OSError as exc:
        raise ValueError(f"{path}: cannot read: {exc}") from exc
    except csv.Error as exc:
        raise ValueError(f"{path}:{reader.line_num}: invalid CSV: {exc}") from exc


def _indexes(row, field):
    values = ast.literal_eval((row.get(field) or "").strip() or "()")
    if values is None:
        return ()
    if isinstance(values, int):
        values = (values,)
    if not isinstance(values, (list, tuple)) or any(type(i) is not int or i < 0 for i in values):
        raise ValueError(f"{field} 应为非负整数序号")
    return values


def _tensor_count(shape):
    # TensorList 形参按成员计数，普通张量（包括标量）只占一项。
    if shape is not None and any(isinstance(dim, (tuple, list)) for dim in shape):
        return len(shape)
    return 1


def _output_count(row):
    """按用例显式声明计数，离线复查结果无需导入 TTK 或插件。"""
    aclnn = "api_name" in row
    indexes = _indexes(row, "output_tensor_indexes") if aclnn else ()
    if aclnn and not indexes:
        return None  # 旧用例由安装头推断输出，不能按全部张量槽计数
    text = (row.get("tensor_view_shapes" if aclnn else "output_shapes") or "").strip()
    shapes = ast.literal_eval(text) if text.startswith(("(", "[")) else ()
    if not shapes:
        return len(indexes) or None
    if all(isinstance(dim, int) for dim in shapes):
        shapes = (shapes,)
    if aclnn:
        return sum(_tensor_count(shapes[i]) for i in indexes)
    # GEIR 将所有数据相关形状合并成一个额外的元数据输出。
    metadata = 1 if _indexes(row, "output_shape_unknown_indexes") else 0
    return sum(map(_tensor_count, shapes)) + metadata


def _enabled_cases(path):
    rows = _read_csv(path)
    op_columns = [field for field in ("api_name", "op_name") if field in rows[0]]
    if len(op_columns) != 1:
        raise ValueError(f"{path}: expected exactly one of api_name or op_name")
    op_column = op_columns[0]
    cases = {}
    for lineno, row in enumerate(rows, start=2):
        if (row.get("is_enabled") or "").strip().lower() in FALSE_VALUES:
            continue
        name = (row.get("testcase_name") or "").strip()
        if not name:
            raise ValueError(f"{path}:{lineno}: testcase_name is empty")
        if name in cases:
            raise ValueError(f"{path}:{lineno}: duplicate testcase_name {name!r}")
        identifier = (row[op_column] or "").strip()
        if not identifier:
            raise ValueError(f"{path}:{lineno}: {op_column} is empty")
        try:
            cases[name] = (identifier, _output_count(row))
        except (ValueError, SyntaxError, TypeError, IndexError) as exc:
            raise ValueError(f"{path}:{lineno}: {name} 的输出声明无效，{exc}") from exc
    if not cases:
        raise ValueError(f"{path}: no enabled cases")
    return op_column, cases


def _has_precision(value):
    return all(part.strip() and part.strip() not in NON_EXECUTION_PRECISIONS
               for part in value.upper().split(","))


def _check_geir_mode(row, name, mode):
    # 双模式结果的汇总 PASS 只保证至少一路通过，不能用它证明两路都通过。
    suffix = "bin_precision" if "cst_bin_precision" in row or "dyn_bin_precision" in row else "precision"
    columns = {key: f"{key}_{suffix}" for key in ("cst", "dyn")}
    if mode and suffix != "bin_precision":
        raise ValueError(f"{name}: 缺少 GEIR 离线二进制模式的精度列")
    if not mode and not any(field in row for field in columns.values()):
        return
    active = [key for key, field in columns.items() if row.get(field, "").strip() != f"{key.upper()}_OFF"]
    if len(active) != 1 or (mode and mode != active[0]):
        raise ValueError(f"{name}: GEIR 模式与预期不符，请将静态和动态分开执行并验收")
    field = columns[active[0]]
    precision = row.get(field, "").strip().upper()
    if not _has_precision(precision) or precision != row["precision"].strip().upper():
        raise ValueError(f"{name}: {field} 缺少逐输出精度结果或与汇总不一致")


def _result_statuses(path, op_column, mode):
    rows = _read_csv(path)
    for field in ("testcase_name", op_column, "precision_status", "precision"):
        if field not in rows[0]:
            raise ValueError(f"{path}: missing {field} column")
    statuses = {}
    for lineno, row in enumerate(rows, start=2):
        name = (row.get("testcase_name") or "").strip()
        if not name:
            raise ValueError(f"{path}:{lineno}: testcase_name is empty")
        if name in statuses:
            raise ValueError(f"{path}:{lineno}: duplicate result row for {name!r}")
        status = (row.get("precision_status") or "").strip().upper()
        precision = (row.get("precision") or "").strip().upper()
        if op_column == "op_name":
            _check_geir_mode(row, name, mode)
        statuses[name] = (row[op_column].strip(), status, precision)
    if not statuses:
        raise ValueError(f"{path}: no result rows")
    return statuses


def _check_pair(case_file, result_file, mode=None):
    op_column, expected = _enabled_cases(case_file)
    if mode and op_column != "op_name":
        raise ValueError(f"{case_file}: GEIR 用例缺少 op_name")
    actual = _result_statuses(result_file, op_column, mode)

    failures = []
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if missing:
        failures.append(f"missing result rows: {', '.join(missing)}")
    if extra:
        failures.append(f"unexpected result rows: {', '.join(extra)}")

    for name in sorted(expected.keys() & actual.keys()):
        identifier, count = expected[name]
        received, status, precision = actual[name]
        if received != identifier:
            failures.append(f"wrong {op_column}: {name}: {received!r} != {identifier!r}")
        if status == "PASS" and count is not None:
            recorded = len(precision.split(","))
            if recorded != count:
                failures.append(f"{name} 声明 {count} 个输出，实际有 {recorded} 项精度")

    bad = sorted(
        (name, status, precision)
        for name, (_, status, precision) in actual.items()
        if status != "PASS" or not _has_precision(precision)
    )
    if bad:
        failures.append(
            "non-executed or non-PASS result: "
            + ", ".join(
                f"{name}=status:{status or '<empty>'},precision:{precision or '<empty>'}"
                for name, status, precision in bad
            )
        )

    if failures:
        return False, f"{case_file} -> {result_file}: " + "; ".join(failures)
    return True, f"{case_file} -> {result_file}: {len(expected)}/{len(expected)} PASS"


def main():
    parser = argparse.ArgumentParser(
        description="Verify TTK result CSV coverage and precision_status."
    )
    parser.add_argument(
        "--check",
        nargs=2,
        action="append",
        metavar=("CASES", "RESULT"),
        help="case CSV and its TTK result CSV (repeat for each path)",
    )
    parser.add_argument("--geir", nargs=3, action="append", metavar=("MODE", "CASES", "RESULT"),
                        help="verify a single GEIR mode (cst or dyn) and its result CSV")
    args = parser.parse_args()
    checks = [(None, *pair) for pair in args.check or []] + (args.geir or [])
    if not checks or any(mode not in (None, "cst", "dyn") for mode, *_ in checks):
        parser.error("provide --check CASES RESULT or --geir {cst,dyn} CASES RESULT")

    failed = False
    for mode, case_file, result_file in checks:
        try:
            ok, message = _check_pair(case_file, result_file, mode)
        except ValueError as exc:
            ok, message = False, str(exc)
        if ok:
            logging.info("[OK]   %s", message)
        else:
            logging.error("[FAIL] %s", message)
        failed = failed or not ok

    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
