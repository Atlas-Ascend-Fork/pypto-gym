#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only gate: TTK golden/inputs and the Python test must agree.

Copy into `<op>/ttk/check_golden_equivalence.py` and edit ONLY the
`OPERATOR ADAPTER` block below.  Run it from `run_ttk.sh` before the device
runs, and also standalone on a CPU-only host.

It proves, for every enabled case:
  * every bundled asset matches the source digest recorded in `asset_sha256.json`;
  * the ACLNN and GEIR `customize_inputs` produce exactly the Python test
    inputs (same seed / accepted distribution) **and input-slot dtype**;
  * the ACLNN and GEIR `golden` produce the Python test reference result.

The dtype check matters for GEIR: it interprets input bytes by the CSV
`input_dtypes`, so a bf16-declared slot returned as `float32` silently feeds
wrong values (ACLNN still passes because it uses torch bf16).  Return
`ml_dtypes.bfloat16` (or the matching low-precision numpy dtype) instead.
"""

import argparse
import ast
import csv
import hashlib
import inspect
import json
import logging
import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ModuleNotFoundError as import_error:
    if import_error.name != "torch":
        raise
    torch = None  # 纯 NumPy 的 GEIR 套件也能独立运行

SUITE = Path(__file__).resolve().parent
CASES_ACLNN = SUITE / "cases_aclnn.csv"
CASES_GEIR = SUITE / "cases_geir.csv"
TTK_PLUGIN = SUITE / "golden.py"
ASSET_MANIFEST = SUITE / "asset_sha256.json"
FALSE_VALUES = {"0", "false", "no", "off"}

# ======================== OPERATOR ADAPTER (edit this block) ========================
ATOL = 1e-6
RTOL = 1e-6


def make_test_case(aclnn_row, geir_row):
    """Return (inputs, expected).

    `inputs`  : sequence of numpy arrays in non-output-tensor order.
                GEIR TensorList inputs may be flat or grouped by C/OpDef slot.
    `expected`: 原测试的全部参考输出。两路输出不同时用 expected_for 分别映射。
    `aclnn_row`/`geir_row` are the two CSV rows for this case name (use the
    GEIR row for input_shapes and the ACLNN row for tensor_view_shapes).
    A disabled pathway is passed as None.
    从原测试的参数、种子和随包 CPU 资产独立构造预期值。禁止调用待验
    golden.py 的输入或参考函数生成基准，否则两边的相同错误会被掩盖。
    按原 wrapper 将输入映射到接口要求的布局，检查形状和数据顺序。
    计算参考输出时仍使用原测试的逻辑形状。
    Torch 输入和参考结果可逐槽调用 _as_numpy_tensor(value)，保留 BF16 和 FP8 位模式。
    判断类型可用 _dtype_name(value)。torch.dtype 没有 NumPy 的 .name 属性。
    """
    raise NotImplementedError


def aclnn_expected_inputs(row, inputs):
    """按安装头的张量槽顺序返回原测试的预期输入。inputs 已展平。

    若 GEIR 输入在 ACLNN 中变为 aclIntArray 等属性，先将原始值与
    _attrs(row) 对应项逐值核对，再从张量槽中移除。保留可选空槽和 Ref。
    """
    return inputs


def expected_for(pathway, expected):
    """按该通路公开的输出槽返回原测试的参考值，默认两路相同。

    仅当安装头和图原型的输出不同才做映射。例如 ACLNN 返回状态和结果，
    GEIR 只暴露结果，则只在 GEIR 返回 expected[1:]。保留各自全部公开输出。
    """
    return expected


def expected_byte_differences(row):
    """仅用于原测试断言字节差异数恰好为 N 的用例。

    按原测试的实际断言、循环和参数表返回 {展平后的输出序号: N}，包括 N=0。
    其他用例返回 {}。不要从插件的判定结果反推 N，不改变 CPU 参考值。
    """
    return {}


def set_rejected_output(row, index, device):
    """对非字节计数的自定义 compare，按原判据原地修改第 index 个输出的独立设备副本。

    只改有效区域，保持形状和类型。精确判等的 int64 可将 [7] 改为 [8]，
    有容差的输出须构造越界值。无法构造时保留报错，不得跳过该输出。
    """
    raise NotImplementedError(f"compare[{index}] 未验证，请按原判据提供应拒绝的样本")


def aclnn_args(row, inputs, expected):
    """Return (args, kwargs, input_slots) for the ACLNN plugin.

    Build `args` in C header order, with pure outputs represented by None if
    the framework allocates them. Include non-positional attributes in
    `kwargs`. Return `input_slots` as the flat input tensor references in
    `args`, in declaration order, including optional None slots and in-place
    *Ref slots but excluding pure outputs, scalars and attributes. Keep the
    references shared so write-back is visible in the subsequent golden call.
    非手动通路收到的是独立占位缓冲区，不能依赖其内容推导属性或输入。
    从 CSV 取属性，由 customize_inputs 完整生成输入。固定数据用手动文件。
    If a manual binary initializes a pure output, also return a fourth value
    containing all flattened tensor references, including those outputs.
    例如头文件的业务参数是 (x, scale, out)，则 args 为
    (x, attrs["scale"], None)，input_slots 为 [x]。纯输出占位不能
    挪到属性前面。逐位核对两个插件函数与此处的参数顺序。
    """
    raise NotImplementedError


def geir_args(row, inputs):
    """Return (args, kwargs) for the GEIR golden (inputs + attribute kwargs)."""
    return tuple(inputs), _attrs(row)


def compare_outputs(name, pathway, actual, expected):
    """Return output mismatch messages using the original test's comparator.

    Use this default for elementwise tolerance. For another precision rule,
    call the bundled original checker and report its failures here.
    ACLNN 的实际值可能已是 torch.Tensor，GEIR 通常返回 NumPy。
    若原判据接收 Tensor，使用 check_output(_as_cpu_tensor(got), _as_cpu_tensor(want))。
    不要把 BF16 Tensor 直接传给 np.asarray 或 np.ascontiguousarray。
    """
    return [
        issue for index, (got, want) in enumerate(zip(actual, expected))
        if (issue := _compare(f"{name}: {pathway} golden[{index}]", got, want))
    ]


# ============================== generic framework =================================

def _spec_loader():
    from ttk.core_modules.common.plugin.spec_loader import SpecLoader

    return SpecLoader([str(TTK_PLUGIN)])


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_assets():
    assets_dir = SUITE / "assets"
    checksums = json.loads(ASSET_MANIFEST.read_text(encoding="utf-8"))
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError(f"{ASSET_MANIFEST}: expected a nonempty asset checksum mapping")
    if assets_dir.is_symlink():
        raise ValueError(f"{assets_dir}: expected a regular directory")
    files = {}
    for path in sorted(assets_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"{path}: bundled assets must be regular files or directories")
        if path.is_file():
            relative_path = path.relative_to(assets_dir).as_posix()
            if relative_path not in checksums:
                raise ValueError(f"{ASSET_MANIFEST}: unlisted bundled asset: {relative_path}")
            files[relative_path] = path
        elif not path.is_dir():
            raise ValueError(f"{path}: bundled assets must be regular files or directories")
    for relative_path, expected in checksums.items():
        if relative_path not in files:
            raise ValueError(f"{ASSET_MANIFEST}: listed asset missing from assets/: {relative_path}")
        path = files[relative_path]
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"{path}: SHA-256 {actual} != source SHA-256 {expected}")
    return len(checksums)


def _enabled_rows(path):
    rows = []
    names = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if (row.get("is_enabled") or "").strip().lower() in FALSE_VALUES:
                continue
            name = row.get("testcase_name")
            if not name or not name.strip() or name in names:
                raise ValueError(f"{path}: 用例名为空或重复 {name!r}")
            names.add(name)
            if "".join((row.get("absolute_precision") or "").split()) in ("()", "[]"):
                raise ValueError(
                    f"{path}: {row.get('testcase_name')}: absolute_precision 不能为零长度序列，"
                    "请按输出槽填写，或在使用插件判据时按当前 TTK 的约定留空"
                )
            rows.append(row)
    return rows


def _attrs(row):
    fields = (row.get("attributes") or "").strip() or "{}"
    try:
        attrs = ast.literal_eval(fields)
    except (SyntaxError, ValueError):
        attrs = json.loads(fields)
    if not isinstance(attrs, dict):
        raise ValueError("attributes 须为字典")
    return attrs


def _as_cpu_tensor(value):
    """供原测试的 Torch 判据使用，保留 BF16、FP8 位模式和零维形状。"""
    if value is None:
        return None
    if torch is None:
        raise ImportError("使用 Torch 精度判据需要安装 torch")
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    array = np.array(value, copy=True, order="C")
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    if array.dtype.name.startswith("float8_"):
        return torch.from_numpy(array.view(np.uint8)).view(getattr(torch, _dtype_name(array)))
    return torch.from_numpy(array)


def _as_numpy_tensor(value):
    """把单个 CPU 参考张量转为独立的 NumPy 数组，保留可选空槽和标量形状。"""
    if value is None:
        return None
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous()
        name = _dtype_name(value)
        if name == "bfloat16" or name.startswith("float8_"):
            import ml_dtypes

            storage = torch.int16 if name == "bfloat16" else torch.uint8
            return value.view(storage).numpy().copy().view(getattr(ml_dtypes, name))
        value = value.numpy()
    return np.array(value, copy=True, order="C")


def _comparison_array(value, exact_input):
    """低精度输入按存储位比较，逐元素容差判定使用 FP32 数值。"""
    name = _dtype_name(value) or ""
    low = name == "bfloat16" or name.startswith("float8_")
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if low:
            storage = torch.int16 if name == "bfloat16" else torch.uint8
            value = value.view(storage) if exact_input else value.float()
        return value.numpy()
    array = np.asarray(value)
    if not low:
        return array
    storage = np.int16 if name == "bfloat16" else np.uint8
    return array.view(storage) if exact_input else array.astype(np.float32)


def _canonical_dtype(name):
    # TTK 和 en_dtypes 采用前者，Torch 和 ml_dtypes 采用后者。
    return "float8_e8m0fnu" if name == "float8_e8m0" else name


def _dtype_name(value):
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return None
    name = getattr(dtype, "name", None)
    if not isinstance(name, str) or not name:
        name = str(dtype).split(".")[-1]
    return _canonical_dtype(name)


def _check_integer_output(got, want):
    """在整数域比较，避免浮点或混合有符号、无符号类型舍入大整数。"""
    if not np.issubdtype(got.dtype, np.integer):
        raise AssertionError(f"整数参考值不能与 {got.dtype} 输出比较")
    if got.dtype != want.dtype and got.size:
        limits = np.iinfo(want.dtype)
        if int(got.min()) < limits.min or int(got.max()) > limits.max:
            raise AssertionError(f"输出值超出 {want.dtype} 的表示范围")
        got = got.astype(want.dtype)
    np.testing.assert_array_equal(got, want)


def _compare(label, got, want, exact_input=False):
    # dtype is authoritative for input slots.  Do not apply it to outputs: a
    # test reference may legitimately be float64 while the TTK golden follows
    # the CSV output dtype (e.g. float32), and the values are still equal.
    if got is None or want is None:
        return None if got is want else f"[FAIL] {label}: optional slot presence differs"
    if exact_input:
        got_dtype = _dtype_name(got)
        want_dtype = _dtype_name(want)
        if got_dtype != want_dtype:
            return f"[FAIL] {label}: dtype {got_dtype} != {want_dtype}"
    got = _comparison_array(got, exact_input)
    want = _comparison_array(want, exact_input)
    if got.shape != want.shape:
        return f"[FAIL] {label}: shape {got.shape} != {want.shape}"
    try:
        if exact_input:
            np.testing.assert_array_equal(got, want)
        elif np.issubdtype(want.dtype, np.integer):
            _check_integer_output(got, want)
        else:
            np.testing.assert_allclose(got, want, rtol=RTOL, atol=ATOL)
    except AssertionError as exc:
        return f"[FAIL] {label}: {exc}"
    return None


def _flatten_slots(value):
    if isinstance(value, (tuple, list)):
        for element in value:
            yield from _flatten_slots(element)
    else:
        yield value


def _is_tensor_shape(shape):
    return shape is None or all(isinstance(dim, int) for dim in shape)


def _flatten_shapes(shapes):
    for shape in shapes:
        if _is_tensor_shape(shape):
            yield None if shape is None else tuple(shape)
        else:
            yield from _flatten_shapes(shape)


def _nest_slots(shapes, values):
    return [next(values) if _is_tensor_shape(shape) else _nest_slots(shape, values)
            for shape in shapes]


def _parse_dtypes(text, shapes):
    """使用当前 TTK 的列解析、别名与 TensorList 广播规则，保留形参分组。"""
    from ttk.core_modules.common.testcase.field_parser import scalar_nested
    from ttk.utilities.container import flatten_by_distribution, infer_list_distribution_from_nesting
    from ttk.utilities.container import nest_by_distribution
    from ttk.utilities.dtypes import map_dtypes, normalize_dtype

    types = scalar_nested(text, str)
    if not shapes:
        # 仅有输出类型声明时，保留原始类型名供输出检查，不推测广播槽数。
        return types
    types = map_dtypes(types, normalize_dtype)
    distribution = infer_list_distribution_from_nesting(shapes)
    return tuple(nest_by_distribution(flatten_by_distribution(types, distribution), distribution))


def _csv_literal(row, field):
    text = (row.get(field) or "").strip()
    shapes = {"tensor_dtypes": "tensor_view_shapes", "input_dtypes": "input_shapes", "output_dtypes": "output_shapes"}
    if text and field in shapes:
        return _parse_dtypes(text, _csv_literal(row, shapes[field]))
    return ast.literal_eval(text) if text else ()


def _apply_aclnn_inputs(result, input_slots):
    if result is None:
        return
    replacements = list(_flatten_slots(result))
    if len(replacements) != len(input_slots):
        raise ValueError(f"returned {len(replacements)} slots, expected {len(input_slots)}")
    for index, (slot, value) in enumerate(zip(input_slots, replacements)):
        if value is None:
            continue
        _copy_aclnn_slot(slot, value, index)


def _copy_aclnn_slot(slot, value, index):
    if slot is None:
        raise ValueError(f"cannot write absent ACLNN tensor slot {index}")
    if slot.shape != getattr(value, "shape", None) or _dtype_name(slot) != _dtype_name(value):
        raise ValueError(f"ACLNN tensor slot {index}: replacement shape or dtype does not match")
    if hasattr(slot, "copy_"):
        slot.copy_(value)
    else:
        slot[...] = value


def _input_issues(label, got, expected):
    if len(got) != len(expected):
        return [f"[FAIL] {label}: returned {len(got)} slots, expected {len(expected)}"]
    return [message for idx, (value, want) in enumerate(zip(got, expected))
            if (message := _compare(f"{label} input[{idx}]", value, want, exact_input=True))]


def _declared_slot_issues(label, inputs, shapes, dtypes):
    if len(inputs) != len(shapes) or len(inputs) != len(dtypes):
        return [f"[FAIL] {label}: slot count does not match CSV shapes and dtypes"]
    problems = []
    for index, (value, shape, dtype) in enumerate(zip(inputs, shapes, dtypes)):
        actual_shape = None if value is None else value.shape
        if actual_shape != shape:
            problems.append(f"[FAIL] {label} slot {index} shape {actual_shape} != {shape}")
        if value is not None:
            actual_dtype = _dtype_name(value)
            # Torch slots can use dtypes that NumPy has not registered.
            try:
                declared_dtype = np.dtype(dtype).name if dtype is not None else None
            except TypeError:
                declared_dtype = dtype
            declared_dtype = _canonical_dtype(declared_dtype)
            if actual_dtype != declared_dtype:
                problems.append(f"[FAIL] {label} slot {index} dtype {actual_dtype} != {dtype}")
    return problems


def _aclnn_layout(row):
    view_shapes = _csv_literal(row, "tensor_view_shapes")
    shapes = []
    groups = []
    for group in view_shapes:
        members = list(_flatten_shapes((group,)))
        groups.append(range(len(shapes), len(shapes) + len(members)))
        shapes.extend(members)
    dtypes = list(_flatten_slots(_csv_literal(row, "tensor_dtypes")))
    if len(shapes) != len(dtypes):
        raise ValueError("CSV tensor_view_shapes and tensor_dtypes have different slot counts")
    outputs = _csv_literal(row, "output_tensor_indexes")
    inplace = set(_csv_literal(row, "output_inplace_indexes"))
    if not inplace <= set(outputs) or not set(outputs) <= set(range(len(groups))):
        raise ValueError("invalid CSV ACLNN output parameter indexes")
    pure_outputs = {slot for index in set(outputs) - inplace for slot in groups[index]}
    input_indexes = [index for index in range(len(shapes)) if index not in pure_outputs]
    return shapes, dtypes, input_indexes, [groups[index][0] for index in outputs]


def _manual_paths(row, field):
    text = (row.get(field) or "").strip()
    if not text:
        return []
    try:
        paths = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        paths = text
    return list(_flatten_slots(paths)) if paths else []


def _read_manual_slots(paths, shapes, dtypes):
    from ttk.core_modules.common.dump.manual_data import load_csv_slots
    from ttk.utilities.dtypes import resolve_numpy_dtypes

    if len(shapes) != len(dtypes) or len(paths) > len(shapes):
        raise ValueError("manual binary slots do not match CSV shapes and dtypes")
    assets = SUITE / "assets"
    files = []
    for path in paths:
        if path is None or path == "None":
            files.append(None)
            continue
        source = Path(path).resolve()
        if not source.is_file() or assets not in source.parents:
            raise ValueError(f"manual binary must be a bundled file under assets/: {path!r}")
        files.append(source)
    files.extend([None] * (len(shapes) - len(files)))
    return load_csv_slots(files, resolve_numpy_dtypes(dtypes), shapes)


def _aclnn_view_metadata(row, field, flatten, count):
    values = list(flatten(_csv_literal(row, field)))
    if len(values) > count:
        raise ValueError(f"{field} has more entries than the ACLNN tensor slots")
    return values + [None] * (count - len(values))


def _replace_aclnn_references(value, replacements):
    if isinstance(value, (list, tuple)):
        return type(value)(_replace_aclnn_references(item, replacements) for item in value)
    return replacements.get(id(value), value)


def _manual_view(value, shape, dtype, stride, offset, slot):
    from ttk.core_modules.common.testcase.tensor import make_storage_view
    from ttk.utilities.dtypes import numpy_to_torch_tensor

    view = make_storage_view(value, shape, stride, offset)
    if not hasattr(slot, "copy_"):
        return view
    tensor = numpy_to_torch_tensor(value, is_complex32="complex32" in str(dtype))
    if tensor.dim() == 0 and shape == ():
        return tensor
    element_strides = tuple(step // value.itemsize for step in view.strides)
    return tensor.as_strided(shape, element_strides, offset or 0)


def _load_aclnn_inputs(row, paths, shapes, dtypes, input_indexes, input_slots, tensor_slots):
    count = len(shapes)
    storage = _aclnn_view_metadata(row, "tensor_storage_shapes", _flatten_shapes, count)
    strides = _aclnn_view_metadata(row, "tensor_view_strides", _flatten_shapes, count)
    offsets = _aclnn_view_metadata(row, "tensor_view_offsets", _flatten_slots, count)
    storage_shapes = [physical or shape for shape, physical in zip(shapes, storage)]
    values = _read_manual_slots(paths, storage_shapes, dtypes)
    inputs_by_index = dict(zip(input_indexes, input_slots))
    if tensor_slots is not None:
        if len(tensor_slots) != count or any(
            tensor_slots[index] is not slot for index, slot in inputs_by_index.items()
        ):
            raise ValueError("ACLNN all-tensor references do not match the input references")
        slots_by_index = dict(enumerate(tensor_slots))
    else:
        slots_by_index = inputs_by_index

    replacements = {}
    for index, (value, shape, dtype, stride, offset) in enumerate(zip(values, shapes, dtypes, strides, offsets)):
        if value is None:
            if index in inputs_by_index and shape is not None and -1 not in shape:
                raise ValueError(f"missing ACLNN manual input for tensor slot {index}")
            continue
        if shape is None or -1 in shape:
            raise ValueError(f"ACLNN manual binary cannot initialize optional or dynamic slot {index}")
        if index not in slots_by_index:
            raise ValueError("aclnn_args must return all tensor references for manual pure outputs")
        slot = slots_by_index[index]
        if slot is None or id(slot) in replacements:
            raise ValueError(f"ACLNN manual slot {index} requires a distinct tensor reference")
        replacements[id(slot)] = _manual_view(value, shape, dtype, stride, offset, slot)
    return replacements


def _aclnn_golden(row, golden, args, kwargs, shapes, dtypes, output_indexes):
    manual = _manual_paths(row, "manual_golden_binaries")
    if manual:
        results = _read_manual_slots(
            manual, [shapes[i] for i in output_indexes], [dtypes[i] for i in output_indexes],
        )
        if all(value is not None for value in results):
            return results

    if golden is None:
        raise ValueError("ACLNN output requires a golden hook or a CSV manual golden binary")
    produced = golden(*args, **kwargs)
    if not manual:
        return produced
    auto = list(_flatten_slots(produced))
    if any(value is None and index >= len(auto) for index, value in enumerate(results)):
        raise ValueError("ACLNN golden hook omitted an output without a manual file")
    return [auto[index] if value is None else value for index, value in enumerate(results)]


def _reshape_output(value, shape, index):
    if value is None or shape is None or shape == getattr(value, "shape", None):
        return value
    if any(dim < 0 for dim in shape):
        actual = value.shape
        if len(actual) != len(shape) or any(d >= 0 and d != a for d, a in zip(shape, actual)):
            raise ValueError(f"输出 {index} 的形状 {actual} 与动态声明 {shape} 不符")
        return value
    if np.prod(value.shape) == 0:
        # 仅为设备探针分配占位，比较器仍收到原测试的空参考。
        if torch is not None and isinstance(value, torch.Tensor):
            return value.new_zeros(shape)
        return np.zeros(shape, dtype=value.dtype)
    try:
        return value.reshape(shape)
    except (ValueError, RuntimeError, AttributeError) as exc:
        raise ValueError(f"输出 {index} 无法映射为 CSV 形状 {shape}，请核对布局") from exc


def _device_views(row, refs):
    """模拟设备输出形状。只变更探针的视图，保留插件参考值的原始布局。"""
    if "tensor_view_shapes" in row:
        shapes = _csv_literal(row, "tensor_view_shapes")
        shapes = [shapes[i] for i in _csv_literal(row, "output_tensor_indexes")]
    else:
        shapes = _csv_literal(row, "output_shapes")
    if not shapes:
        return [deepcopy(value) for value in refs]
    flat = list(_flatten_slots(refs))
    declared = list(_flatten_shapes(shapes))
    if len(flat) != len(declared):
        raise ValueError("参考输出数量与 CSV 输出槽数不一致")
    outputs = []
    for index, (value, shape) in enumerate(zip(flat, declared)):
        value = _reshape_output(value, shape, index)
        if torch is not None and isinstance(value, torch.Tensor):
            outputs.append(value.detach().contiguous().clone())
        elif isinstance(value, np.ndarray):
            outputs.append(value.copy(order="C"))
        else:
            outputs.append(deepcopy(value))
    return _nest_slots(shapes, iter(outputs))


def _flip_bytes(value, count):
    """在独立的设备探针上逐字节翻转最低位，不改 golden 和实际设备结果。"""
    if torch is not None and isinstance(value, torch.Tensor):
        raw = value.reshape(-1).view(torch.uint8)
    else:
        raw = value.reshape(-1).view(np.uint8)
    if type(count) is not int or count < 0 or count > len(raw):
        raise ValueError(f"预期差异字节数 {count!r} 超出输出范围")
    raw[:count] ^= 1
    return len(raw)


def _check_default_tolerance(spec, row):
    # TTK 可能为留空的 CSV 列填默认值，按输出覆盖 TestSpec 中的 atol。
    tolerance = getattr(spec, "tolerance", None)
    if not isinstance(tolerance, dict) or (row.get("absolute_precision") or "").strip():
        return
    if "tensor_dtypes" in row:
        types = _csv_literal(row, "tensor_dtypes")
        outputs = [types[i] for i in _csv_literal(row, "output_tensor_indexes")]
    else:
        outputs = _csv_literal(row, "output_dtypes")
    for dtype in _flatten_slots(outputs):
        rule = tolerance.get(dtype)
        if (isinstance(rule, dict) and rule.get("standard") in ("isclose", "close")
                and rule.get("atol") is not None):
            raise ValueError(f"{dtype} 指定了 atol，须逐输出填写 absolute_precision "
                             "或在 TestSpec.compare 实现原判据，避免 TTK 默认值覆盖")


def _check_verdicts(result, total, changes, reject):
    items = list(_flatten_slots(result))
    if len(items) != total:
        raise ValueError("compare 返回的判定数与输出数不符")
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not {"pass", "precision"} <= item.keys():
            raise ValueError(f"compare[{index}] 缺少 pass 或 precision")
        if not isinstance(item["pass"], (bool, np.bool_)):
            raise ValueError(f"compare[{index}] 的 pass 必须是布尔值")
        if index == reject and item["pass"]:
            detail = f"{changes[index]} 个差异字节" if index in changes else "越界样本"
            raise ValueError(f"compare[{index}] 错误接受了{detail}")
        if index != reject and not item["pass"]:
            detail = item.get("error_info") or item["precision"]
            raise ValueError(f"compare[{index}] 拒绝正确值，请核对设备视图和原测试断言。{str(detail)[:240]}")


def _compare_args(spec, device, refs):
    args = [*device, *deepcopy(refs)]
    pre_compare = getattr(spec, "pre_compare", None)
    if pre_compare is None:
        return args
    transformed = pre_compare(*args)
    if transformed is None:
        return args
    if len(transformed) != len(args):
        raise ValueError("pre_compare 改变了输出参数数量")
    return transformed


def _check_custom_compare(spec, row, inputs, output):
    """按通路模拟设备视图，独立验证逐输出判据。"""
    compare = getattr(spec, "compare", None)
    # 兼容未定义此钩子的旧适配区。
    counts = expected_byte_differences(row) if "expected_byte_differences" in globals() else {}
    if compare is None:
        if counts:
            raise ValueError("指定了字节差异数，须在 TestSpec.compare 实现原判据")
        _check_default_tolerance(spec, row)
        return
    refs = list(output) if isinstance(output, (tuple, list)) else [output]
    kwargs = {}
    if "compare_context" in inspect.signature(compare).parameters:
        kwargs["compare_context"] = SimpleNamespace(
            testcase_name=row["testcase_name"], api_name=row.get("api_name") or row.get("op_name"),
            input_tensors=inputs, input_scalars=(), attributes=_attrs(row), csv_fields=row,
        )
    total = sum(1 for _ in _flatten_slots(refs))
    if not isinstance(counts, dict) or any(type(i) is not int or not 0 <= i < total for i in counts):
        raise ValueError("预期差异字节数的输出序号无效")

    def probe(changes, reject=None):
        device = _device_views(row, refs)
        slots = list(_flatten_slots(device))
        sizes = {i: _flip_bytes(slots[i], n) for i, n in changes.items()}
        if reject is not None and reject not in changes:
            if "set_rejected_output" not in globals():
                raise ValueError(f"compare[{reject}] 未验证，请在适配区实现 set_rejected_output")
            sample = slots[reject]
            if sample is None or not hasattr(sample, "shape"):
                raise ValueError(f"compare[{reject}] 未验证，缺少设备输出样本")
            shape, dtype = tuple(sample.shape), sample.dtype
            set_rejected_output(row, reject, sample)
            if tuple(sample.shape) != shape or sample.dtype != dtype:
                raise ValueError(f"compare[{reject}] 反例必须保留输出形状和类型")
        args = _compare_args(spec, device, refs)
        _check_verdicts(compare(*args, **kwargs), total, changes, reject)
        return sizes

    sizes = probe(counts)
    for index in range(total):
        if index not in counts:
            probe(counts, reject=index)
            continue
        count = counts[index]
        for wrong in sorted({0, count - 1, count + 1} - {count}):
            if 0 <= wrong <= sizes[index]:
                probe({**counts, index: wrong}, reject=index)


def _promoted_geir(row, args, kwargs):
    """用 TTK 的 GEIR 上下文处理复数、低精度输入和保留二进制比较的输出。"""
    from ttk.core_modules.kernel.golden import _golden_mode
    from ttk.core_modules.kernel.testcase import TestcaseKernel

    case = TestcaseKernel()
    case.input_arrays = tuple(args)
    case.input_shapes = _csv_literal(row, "input_shapes")
    case.output_shapes = _csv_literal(row, "output_shapes")
    case.input_dtypes = _csv_literal(row, "input_dtypes")
    case.output_dtypes = _csv_literal(row, "output_dtypes")
    original = case.output_dtypes
    with _golden_mode("Promote", case):
        return case.input_arrays, dict(kwargs, input_dtypes=case.input_dtypes,
                                       output_dtypes=case.output_dtypes, original_output_dtypes=original)


def _promoted_aclnn(row, args, kwargs, slots, indexes):
    """按 C 形参替换输入，调用 TTK 的视图转换，保留纯输出的类型和位置。"""
    from ttk.core_modules.aclnn.golden import _promote_numpy, _promote_tensor
    from ttk.utilities import DTYPE_PROMOTE_MAP, str_to_torch_dtype

    shapes = _csv_literal(row, "tensor_view_shapes")
    dtypes = list(_flatten_slots(_csv_literal(row, "tensor_dtypes")))
    replacements = {}
    for index, value in zip(indexes, slots):
        target = DTYPE_PROMOTE_MAP.get(dtypes[index])
        if value is None or not target:
            continue
        if torch is not None and isinstance(value, torch.Tensor):
            converted = _promote_tensor(value, str_to_torch_dtype(target))
        else:
            converted = _promote_numpy(value, target)
        dtypes[index] = target
        replacements[id(value)] = converted
    metadata = tuple(_nest_slots(shapes, iter(dtypes)))
    return _replace_aclnn_references(args, replacements), dict(kwargs, tensor_dtypes=metadata)


def _input_buffer(value):
    """独立分配插件入参，保留嵌套、可选槽、类型和视图布局，不复制原测试数据。"""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return type(value)(_input_buffer(item) for item in value)
    if torch is not None and isinstance(value, torch.Tensor):
        size = value.untyped_storage().nbytes() // value.element_size()
        storage = value.new_zeros((size,))
        return storage.as_strided(value.shape, value.stride(), value.storage_offset())

    array = np.asarray(value)
    # zeros_like 会压紧切片。保留底层数组的偏移，外部缓冲区则按字节步长计算跨度。
    if isinstance(array.base, np.ndarray) and array.base.flags.forc:
        offset = array.ctypes.data - array.base.ctypes.data
        size = array.base.nbytes
    else:
        spans = [(n - 1) * step for n, step in zip(array.shape, array.strides) if n]
        offset = -sum(min(span, 0) for span in spans)
        size = array.itemsize + sum(map(abs, spans))
    storage = np.zeros(size, dtype=np.uint8)
    return np.ndarray(array.shape, array.dtype, buffer=storage, offset=offset, strides=array.strides)


def _prime_inputs(slots, expected, fill):
    """用两种初值分别校验，避免插件遗漏的元素恰好等于某次预填值。"""
    if len(slots) != len(expected):
        raise ValueError("插件输入槽数与预期不符")
    for slot in slots:
        if slot is None:
            continue
        if torch is not None and isinstance(slot, torch.Tensor):
            slot.fill_(fill)
        else:
            slot.fill(fill)


def _check_aclnn(spec, row, inputs, expected, promote, fill):
    name = row["testcase_name"]
    label = f"{name}: ACLNN"
    shapes, dtypes, input_indexes, output_indexes = _aclnn_layout(row)
    manual = _manual_paths(row, "manual_tensor_binaries")
    args, kwargs, slots, *all_slots = aclnn_args(
        row, deepcopy(inputs) if manual else _input_buffer(inputs), deepcopy(expected),
    )
    if len(slots) != len(input_indexes) or len(all_slots) > 1:
        raise ValueError("aclnn_args tensor references do not match CSV input slots")
    kwargs = dict(kwargs, testcase_name=name)
    customize = getattr(spec, "customize_inputs", None)
    expected_slots = aclnn_expected_inputs(row, list(_flatten_slots(inputs)))
    if manual:
        tensor_slots = all_slots[0] if all_slots else None
        replacements = _load_aclnn_inputs(row, manual, shapes, dtypes, input_indexes, slots, tensor_slots)
        args = _replace_aclnn_references(args, replacements)
        slots = _replace_aclnn_references(slots, replacements)
    else:
        _prime_inputs(slots, expected_slots, fill)
    if customize is not None:
        _apply_aclnn_inputs(customize(*args, **kwargs), slots)
    elif not manual:
        raise ValueError("ACLNN input requires a customize_inputs hook or CSV manual binaries")

    issues = _input_issues(label, slots, expected_slots)
    issues.extend(_declared_slot_issues(
        label, slots, [shapes[i] for i in input_indexes], [dtypes[i] for i in input_indexes],
    ))
    if issues or fill == 0:
        return issues, None
    if promote:
        args, kwargs = _promoted_aclnn(row, args, kwargs, slots, input_indexes)
    output = _aclnn_golden(row, getattr(spec, "golden", None), args, kwargs,
                           shapes, dtypes, output_indexes)
    _check_custom_compare(spec, row, slots, output)
    return [], output


def _call_geir_golden(golden, inputs, kwargs):
    try:
        parameters = inspect.signature(golden).parameters
    except (TypeError, ValueError):
        parameters = {}
    if not any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        keyword_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        kwargs = {
            name: kwargs[name] for name, param in parameters.items()
            if name in kwargs and param.kind in keyword_kinds
        }
    return golden(*inputs, **kwargs)


def _check_geir_inputs(spec, row, inputs, fill):
    label = f'{row["testcase_name"]}: GEIR'
    shapes = _csv_literal(row, "input_shapes")
    flat_shapes = list(_flatten_shapes(shapes))
    dtypes = list(_flatten_slots(_csv_literal(row, "input_dtypes")))
    if len(inputs) != len(flat_shapes) or len(inputs) != len(dtypes):
        return [f"[FAIL] {label}: slot count does not match CSV shapes and dtypes"], None, {}

    manual = _manual_paths(row, "manual_input_binaries")
    if manual:
        # TTK materializes a declared scalar as a one-element buffer for this loader.
        inputs = [value.reshape(1) if shape == () and getattr(value, "shape", None) == () else value
                  for value, shape in zip(inputs, flat_shapes)]
        flat_shapes = [(1,) if shape == () else shape for shape in flat_shapes]
        actual = _read_manual_slots(manual, flat_shapes, dtypes)
        _, kwargs = geir_args(row, _nest_slots(shapes, iter(actual)))
    else:
        init = _nest_slots(shapes, map(_input_buffer, inputs))
        args, kwargs = geir_args(row, init)
        _prime_inputs(list(_flatten_slots(args)), inputs, fill)
        kwargs = dict(kwargs, testcase_name=row["testcase_name"])
        actual = list(_flatten_slots(spec.customize_inputs(*args, **kwargs)))

    issues = _input_issues(label, actual, inputs)
    issues.extend(_declared_slot_issues(label, actual, flat_shapes, dtypes))
    return issues, None if issues else _nest_slots(shapes, iter(actual)), kwargs


def _geir_golden(spec, row, inputs, kwargs, promote=False):
    manual = _manual_paths(row, "manual_golden_binaries")
    if manual:
        shapes = list(_flatten_shapes(_csv_literal(row, "output_shapes")))
        dtypes = list(_flatten_slots(_csv_literal(row, "output_dtypes")))
        return _read_manual_slots(manual, shapes, dtypes)
    kwargs = dict(kwargs, testcase_name=row["testcase_name"])
    if promote:
        inputs, kwargs = _promoted_geir(row, inputs, kwargs)
    output = _call_geir_golden(spec.golden, inputs, kwargs)
    declared = list(_flatten_slots(_csv_literal(row, "output_dtypes")))
    if declared:
        values = list(_flatten_slots(output))
        if len(values) != len(declared):
            raise ValueError("GEIR 参考输出数量与 CSV 的 output_dtypes 不一致")
        # 允许高精度参考值。FP8 的原始字节必须先恢复成声明的浮点视图。
        for index, (dtype, value) in enumerate(zip(declared, values)):
            if str(dtype).startswith("float8_") and _dtype_name(value) in ("int8", "uint8"):
                raise ValueError(f"GEIR 输出 {index} 声明为 {dtype}，参考值仍是整数字节")
    return output


def _selected_cases(case):
    aclnn = os.environ.get("RUN_ACLNN", "1")
    geir = os.environ.get("RUN_GEIR", "1")
    if (aclnn, geir) not in {("1", "1"), ("1", "0"), ("0", "1")}:
        raise ValueError("RUN_ACLNN 和 RUN_GEIR 只能为 0 或 1，且至少启用一路")
    aclnn_rows = {r["testcase_name"]: r for r in _enabled_rows(CASES_ACLNN)} if aclnn == "1" else {}
    geir_rows = {r["testcase_name"]: r for r in _enabled_rows(CASES_GEIR)} if geir == "1" else {}
    if aclnn == geir == "1" and aclnn_rows.keys() != geir_rows.keys():
        raise ValueError("ACLNN/GEIR enabled case sets differ")
    names = sorted(aclnn_rows.keys() | geir_rows.keys())
    if not names:
        raise ValueError("no enabled cases")
    if case is not None:
        if case not in names:
            raise ValueError(f"未找到启用的用例 {case!r}")
        names = [case]
    return [(name, aclnn_rows.get(name), geir_rows.get(name)) for name in names]


def _check_geir(spec, row, inputs, promote, fill):
    problems, actual, kwargs = _check_geir_inputs(spec, row, list(_flatten_slots(inputs)), fill)
    if problems or fill == 0:
        return problems, None
    output = _geir_golden(spec, row, actual, kwargs, promote)
    _check_custom_compare(spec, row, None, output)
    return [], output


def _check_lane(loader, label, row, inputs, expected, promote):
    aclnn = label == "ACLNN"
    field = "api_name" if aclnn else "op_name"
    key = (row.get(field) or "").strip()
    spec = loader.load(key) if key else None
    if spec is None:
        raise ValueError(f"TTK 未找到 {field}={key!r} 对应的 TestSpec")
    manual = _manual_paths(row, "manual_tensor_binaries" if aclnn else "manual_input_binaries")
    # 文件输入只加载一次。其余用例先验证零初值，通过后用全新缓冲区复验并计算参考值。
    for fill in ((1,) if manual else (0, 1)):
        if aclnn:
            issues, output = _check_aclnn(spec, row, inputs, expected, promote, fill)
        else:
            issues, output = _check_geir(spec, row, inputs, promote, fill)
        if issues:
            return issues, None
    return [], output


def _output_issues(name, label, output, expected):
    expected_slots = list(_flatten_slots(expected_for(label, expected)))
    got = list(_flatten_slots(output))
    if len(got) != len(expected_slots):
        return [f"[FAIL] {name}: {label} golden returned {len(got)} outputs, expected {len(expected_slots)}"]
    return compare_outputs(name, label, got, expected_slots)


def _check_case(loader, name, aclnn_row, geir_row, promote):
    try:
        inputs, expected = make_test_case(aclnn_row, geir_row)
    except Exception:
        logging.error("[FAIL] %s: 无法从原测试构造输入和参考值", name)
        raise

    outputs = []
    problems = []
    for label, row in (("ACLNN", aclnn_row), ("GEIR", geir_row)):
        if row is None:
            continue
        try:
            issues, output = _check_lane(loader, label, row, inputs, expected, promote)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError, LookupError, AttributeError) as exc:
            problems.append(f"[FAIL] {name}: {label}: {exc}")
            continue
        if issues:
            problems.extend(issues)
        else:
            outputs.append((label, output))

    for label, output in outputs:
        problems.extend(_output_issues(name, label, output, expected))
    for problem in problems:
        logging.error("%s", problem)
    if not problems:
        logging.info("[OK] %s: selected TTK inputs and golden == Python test", name)
    return len(problems)


def main(case=None, promote=False):
    try:
        cases = _selected_cases(case)
    except (OSError, ValueError) as exc:
        logging.error("[FAIL] %s", exc)
        return 1
    try:
        asset_count = _verify_assets()
    except (OSError, ValueError) as exc:
        logging.error("[FAIL] cannot verify bundled test assets: %s", exc)
        return 1

    try:
        loader = _spec_loader()
    except ImportError as exc:
        logging.error("[FAIL] 无法加载 TTK，请核对 PYTHONPATH 与依赖。%s", exc)
        return 1
    failures = 0
    for name, aclnn_row, geir_row in cases:
        failures += _check_case(loader, name, aclnn_row, geir_row, promote)
    if failures:
        logging.error("[FAIL] %d mismatch(es) over %d cases", failures, len(cases))
        return 1
    if case is not None:
        mode = "Promote" if promote else "原始类型"
        logging.info("[单例自检] %s %s 通过，尚未完成全量验收", case, mode)
        return 0
    logging.info("[OK] %d cases; %d bundled asset SHA-256 checks passed", len(cases), asset_count)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="核对 TTK 输入、参考值与比较器", allow_abbrev=False)
    parser.add_argument("--case", help="仅调试指定用例，不能代替全量检查")
    selected = parser.parse_args().case
    status = main(selected)
    if selected is not None and status == 0:
        logging.info("[单例自检] 按 TTK 的 Promote 映射复查参考函数")
        status = main(selected, promote=True)
    sys.exit(status)
