# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""在 Host 上验证交付模板的输入、参考输出和通路选择。"""

import ast
import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


TEMPLATE = Path(__file__).resolve().parents[2] / "cannbot-skills/ops/pypto-pro-cann-delivery/templates/ttk"


def write_case(path, **row):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["testcase_name", *row])
        writer.writeheader()
        writer.writerow({"testcase_name": "case", **row})


@pytest.fixture(name="gate")
def load_gate(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("ttk_gate", TEMPLATE / "check_golden_equivalence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CASES_ACLNN = tmp_path / "cases_aclnn.csv"
    module.CASES_GEIR = tmp_path / "cases_geir.csv"
    monkeypatch.delenv("RUN_ACLNN", raising=False)
    monkeypatch.delenv("RUN_GEIR", raising=False)
    monkeypatch.setattr(module, "_verify_assets", Mock(return_value=0))
    return module


@pytest.fixture(name="basic_gate")
def configure_simple_types(gate, monkeypatch):
    # 不依赖外部 TTK 的单测只使用逐槽完整类型，广播与别名另用真实解析器验收。
    def explicit_types(text, _shapes):
        return ast.literal_eval(text)

    monkeypatch.setattr(gate, "_parse_dtypes", explicit_types)
    return gate


@pytest.fixture(name="results")
def load_results():
    path = TEMPLATE.parents[1] / "scripts/check_ttk_results.py"
    spec = importlib.util.spec_from_file_location("ttk_results", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("value", [7, 0, 1])
def test_input_hook_must_produce_the_original_data(basic_gate, value, monkeypatch, caplog):
    gate = basic_gate
    original = np.full((2, 5), value, dtype=np.int64)[:, 3::-2]

    def make_test_case(_aclnn_row, _geir_row):
        return [original], [2 * original]

    def aclnn_args(_row, inputs, _expected):
        return (inputs[0], None), {}, inputs

    gate.make_test_case = make_test_case
    gate.aclnn_args = aclnn_args
    write_case(gate.CASES_ACLNN, api_name="api", tensor_view_shapes=((2, 2), (2, 2)),
               tensor_dtypes=("int64", "int64"), output_tensor_indexes=(1,))
    write_case(gate.CASES_GEIR, op_name="op", input_shapes=((2, 2),), input_dtypes=("int64",))

    def passthrough(x, *args, **kwargs):
        assert not np.shares_memory(x, original)
        assert (x.shape, x.dtype, x.strides) == (original.shape, original.dtype, original.strides)
        return [x]

    def generate(x, *args, **kwargs):
        x.fill(value)
        return None if args else [x]  # ACLNN 原地写入，GEIR 返回数组

    def golden(x, *args, **kwargs):
        return [2 * x]

    spec = SimpleNamespace(customize_inputs=passthrough, golden=golden)
    loader = SimpleNamespace(load={"api": spec, "op": spec}.get)
    monkeypatch.setattr(gate, "_spec_loader", Mock(return_value=loader))
    assert gate.main() == 1
    assert "ACLNN input[0]" in caplog.text
    assert "GEIR input[0]" in caplog.text
    spec.customize_inputs = generate
    assert gate.main() == 0
    np.testing.assert_array_equal(original, value)


def test_integer_comparison_never_rounds_via_float(gate):
    want = np.array([2**53 + 1], dtype=np.int64)
    for dtype in (np.float64, np.uint64):
        assert gate.compare_outputs("case", "GEIR", [np.array([2**53], dtype=dtype)], [want])
    assert not gate.compare_outputs("case", "GEIR", [want.astype(np.uint64)], [want])
    assert gate.compare_outputs("case", "GEIR", [np.array([256])], [np.array([0], dtype=np.uint8)])
    assert not gate.compare_outputs("case", "GEIR", [np.array([1.0000001])], [np.array([1.0], dtype=np.float32)])


@pytest.mark.parametrize("aclnn,geir", [("1", "true"), ("typo", "1"), ("0", "0"), ("", "1")])
def test_invalid_switches_stop_both_entry_points(gate, monkeypatch, caplog, aclnn, geir):
    flags = {"RUN_ACLNN": aclnn, "RUN_GEIR": geir}
    for key, value in flags.items():
        monkeypatch.setenv(key, value)
    assert gate.main() == 1
    assert "RUN_ACLNN" in caplog.text and "RUN_GEIR" in caplog.text
    result = subprocess.run(
        [str(TEMPLATE / "run_ttk.sh")],
        env={"PATH": os.defpath, **flags},
        shell=False,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2
    assert b"RUN_ACLNN" in result.stderr and b"RUN_GEIR" in result.stderr


@pytest.mark.parametrize("aclnn,geir", [("1", "0"), ("0", "1"), ("1", "1")])
def test_enabled_lanes(gate, monkeypatch, aclnn, geir):
    for name, flag, path in (("RUN_ACLNN", aclnn, gate.CASES_ACLNN), ("RUN_GEIR", geir, gate.CASES_GEIR)):
        monkeypatch.setenv(name, flag)
        if flag == "1":
            write_case(path)
    check_case = Mock(return_value=0)
    monkeypatch.setattr(gate, "_spec_loader", Mock(return_value=None))
    monkeypatch.setattr(gate, "_check_case", check_case)
    assert gate.main() == 0
    row = {"testcase_name": "case"}
    check_case.assert_called_once_with(None, "case", row if aclnn == "1" else None, row if geir == "1" else None, False)


def test_attributes_accept_json_and_python_dictionaries(gate):
    for text in ('{"keepDim": true}', "{'keepDim': True}"):
        _, attrs = gate.geir_args({"attributes": text}, [])
        assert attrs["keepDim"] is True
    assert gate.geir_args({"attributes": " "}, []) == ((), {})
    with pytest.raises(ValueError, match="attributes"):
        gate.geir_args({"attributes": "[true]"}, [])


@pytest.mark.parametrize("first,tail", [(7, 0), (7, 1), (0, 1)])
def test_partial_input_write_is_rejected(basic_gate, first, tail, monkeypatch, caplog):
    gate = basic_gate
    data = np.array([first, tail], dtype=np.int64)
    gate.make_test_case = Mock(return_value=([data], [data]))
    write_case(gate.CASES_ACLNN, api_name="api", tensor_view_shapes=((2,), (2,)),
               tensor_dtypes=("int64", "int64"), output_tensor_indexes=(1,))
    write_case(gate.CASES_GEIR, op_name="op", input_shapes=((2,),), input_dtypes=("int64",))

    def aclnn_args(_row, inputs, _expected):
        return (inputs[0], None), {}, inputs

    def partial(x, *args, **kwargs):
        x[0] = first
        return None if args else [x]

    gate.aclnn_args = aclnn_args
    spec = SimpleNamespace(customize_inputs=partial, golden=Mock(return_value=[data]))
    loader = SimpleNamespace(load={"api": spec, "op": spec}.get)
    monkeypatch.setattr(gate, "_spec_loader", Mock(return_value=loader))
    assert gate.main() == 1
    assert "ACLNN input[0]" in caplog.text and "GEIR input[0]" in caplog.text
    spec.golden.assert_not_called()


def test_each_row_selects_its_own_plugin(basic_gate, monkeypatch, caplog):
    gate = basic_gate
    monkeypatch.setenv("RUN_ACLNN", "0")
    data = np.array([7], dtype=np.int64)
    gate.make_test_case = Mock(return_value=([data], [data]))
    gate.CASES_GEIR.write_text(
        "testcase_name,op_name,input_shapes,input_dtypes\n"
        "a,first,\"((1,),)\",\"('int64',)\"\n"
        "b,second,\"((1,),)\",\"('int64',)\"\n", encoding="utf-8",
    )
    first = SimpleNamespace(customize_inputs=Mock(return_value=[data]), golden=Mock(return_value=[data]))
    second = SimpleNamespace(customize_inputs=Mock(return_value=[data]), golden=Mock(return_value=[data + 1]))
    registry = {"first": first, "second": second}
    monkeypatch.setattr(gate, "_spec_loader", Mock(return_value=SimpleNamespace(load=registry.get)))
    assert gate.main() == 1
    first.golden.assert_called_once()
    second.golden.assert_called_once()
    assert "b: GEIR golden[0]" in caplog.text
    del registry["second"]
    assert gate.main() == 1
    assert "op_name='second'" in caplog.text


def test_custom_compare_must_reject_each_incorrect_output(basic_gate, monkeypatch, caplog):
    gate = basic_gate
    monkeypatch.setenv("RUN_ACLNN", "0")
    data = np.array([7], dtype=np.int64)
    gate.make_test_case = Mock(return_value=([data], [data, data]))
    write_case(gate.CASES_GEIR, op_name="op", input_shapes=((1,),), input_dtypes=("int64",),
               output_shapes=((1,), (1,)), output_dtypes=("int64", "int64"))
    seen = []

    def compare(first, second, ref_first, ref_second):
        seen.append((first.item(), second.item()))
        return [{"pass": np.array_equal(value, ref), "precision": 100}
                for value, ref in ((first, ref_first), (second, ref_second))]

    def set_rejected_output(_row, _index, device):
        device[0] = 8

    spec = SimpleNamespace(customize_inputs=Mock(return_value=[data]), golden=Mock(return_value=[data, data]),
                           compare=Mock(return_value=[{"pass": True, "precision": 100}] * 2))
    monkeypatch.setattr(gate, "_spec_loader", Mock(return_value=SimpleNamespace(load={"op": spec}.get)))
    assert gate.main() == 1
    assert "compare[0] 未验证" in caplog.text
    gate.set_rejected_output = set_rejected_output
    assert gate.main() == 1
    assert "compare[0] 错误接受" in caplog.text
    spec.compare = compare
    assert gate.main() == 0
    assert seen == [(7, 7), (8, 7), (7, 8)]
    assert data.item() == 7


@pytest.mark.parametrize("option", ["--no-prof", "--no-pro", "--no-p", "--manual-data-dirs=elsewhere"])
def test_geir_rejects_unverified_runs(tmp_path, option):
    result = subprocess.run(
        [str(TEMPLATE / "run_ttk.sh")],
        env={"PATH": os.defpath, "GEIR_ARGS": option, "TTK_REPO": str(tmp_path), "CUSTOM_OPP": str(tmp_path)},
        shell=False,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2
    assert b"GEIR" in result.stderr


@pytest.mark.parametrize("precision,code", [
    ("NO_PROF", 1), ("100%,SUPPRESSED", 1), ("100%,  ", 1), ("100%,100%", 0),
    ("100%, DYN_UNSUPPORTED", 1), ("BIN_OFF", 1),
])
def test_result_requires_evidence_for_every_output(results, tmp_path, monkeypatch, precision, code):
    cases, actual = tmp_path / "cases.csv", tmp_path / "actual.csv"
    write_case(cases, op_name="op")
    write_case(actual, op_name="op", precision_status="PASS", precision=precision)
    monkeypatch.setattr(sys, "argv", ["check", "--check", str(cases), str(actual)])
    assert results.main() == code


@pytest.mark.parametrize("identifier,layout", [
    ({"api_name": "api"}, {"tensor_view_shapes": ((1,), (1,), (1,)), "output_tensor_indexes": (0, 2),
                           "output_inplace_indexes": (0,)}),
    ({"api_name": "api"}, {"tensor_view_shapes": ((2,), ((1,), (1,))), "output_tensor_indexes": (1,)}),
    ({"op_name": "op"}, {"output_shapes": ((), (2,)), "output_dtypes": ("int64",)}),
    ({"op_name": "op"}, {"output_shapes": (((1,), (2,)),)}),
    ({"op_name": "op"}, {"output_shapes": ((2,),), "output_shape_unknown_indexes": (0,)}),
])
def test_result_count_matches_declared_outputs(results, tmp_path, monkeypatch, identifier, layout):
    cases, actual = tmp_path / "cases.csv", tmp_path / "actual.csv"
    write_case(cases, **identifier, **layout)
    monkeypatch.setattr(sys, "argv", ["check", "--check", str(cases), str(actual)])
    for precision, code in [("100%", 1), ("100%,100%,100%", 1), ("100%,99.9%", 0)]:
        write_case(actual, **identifier, precision_status="PASS", precision=precision)
        assert results.main() == code


def test_geir_acceptance_requires_separate_mode_results(results, tmp_path, monkeypatch):
    cases, static, dynamic = (tmp_path / name for name in ("cases.csv", "static.csv", "dynamic.csv"))
    write_case(cases, op_name="op")
    summary = {"op_name": "op", "precision_status": "PASS", "precision": "100%"}
    write_case(static, **summary, cst_bin_precision="100%", dyn_bin_precision="DYN_OFF")
    monkeypatch.setattr(sys, "argv", ["check", "--geir", "cst", str(cases), str(static),
                                     "--geir", "dyn", str(cases), str(dynamic)])
    write_case(dynamic, **summary, cst_bin_precision="100%", dyn_bin_precision="DYN_OFF")
    assert results.main() == 1
    write_case(dynamic, **summary, cst_bin_precision="100%", dyn_bin_precision="0%")
    assert results.main() == 1
    write_case(dynamic, **summary, cst_bin_precision="CST_OFF", dyn_bin_precision="NO_PROF")
    assert results.main() == 1
    write_case(dynamic, **summary, cst_bin_precision="CST_OFF", dyn_bin_precision="0%")
    assert results.main() == 1
    write_case(dynamic, **summary, cst_bin_precision="CST_OFF", dyn_bin_precision="100%")
    assert results.main() == 0


def test_ttk_class_registration_and_dtype_broadcast(gate, tmp_path, monkeypatch):
    pytest.importorskip("ttk.core_modules.common.plugin.spec_loader", reason="需要本轮 ops-test-kit")
    monkeypatch.setenv("RUN_ACLNN", "0")
    gate.TTK_PLUGIN = tmp_path / "golden.py"
    gate.TTK_PLUGIN.write_text(
        "class AddPairTestSpec:\n"
        "    def customize_inputs(x, y, **kwargs):\n"
        "        x.fill(7)\n"
        "        y.fill(1)\n"
        "        return [x, y]\n"
        "    def golden(x, y, **kwargs):\n"
        "        return [x + y]\n", encoding="utf-8",
    )
    x = np.array([7], dtype=np.float32)
    y = np.array([1], dtype=np.float32)
    gate.make_test_case = Mock(return_value=([x, y], [x + y]))
    write_case(gate.CASES_GEIR, op_name="add_pair", input_shapes=((1,), (1,)), input_dtypes=("fp32",),
               output_shapes=((1,),), output_dtypes=("float32",))
    assert gate.main() == 0
    assert gate.main(promote=True) == 0
