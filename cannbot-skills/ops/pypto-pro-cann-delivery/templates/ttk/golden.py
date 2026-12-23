# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""TTK 测试插件模板。先用 scripts/init_ttk.py 按实际入口生成注册字典。
同时按原测试填写 check_golden_equivalence.py 中独立的算子适配区。

Rules
-----
* `golden` runs on CPU.  Never call the installed ACLNN/GEIR operator and never
  create NPU tensors here.
* Copy the operator test's CPU reference to `ttk/assets/` verbatim, import that
  copy, and keep the tolerance identical to the Python test / precision Skill.
* 原测试有特殊判据时，两个 TestSpec 都要实现 compare，按用例和输出
  复用原判据。仅在 CPU 门禁中实现 compare_outputs 不会影响真机判定。
  在 CPU 适配区为非字节计数的输出实现 set_rejected_output，逐项验证误判。
  逐项读取实际断言和参数表，若某行要求恰好 N 个不同字节，比较真实差异数与 N，
  并在 CPU 适配区填写 expected_byte_differences。不要用注释覆盖实际断言。
  参考输出的维度须与 CSV 设备视图逐槽对应。仅展平时可恢复原逻辑形状，
  涉及转置、填充时按原布局转换后再判定。不得改动实际输出或参考内容。
  双输出示例，建议两路共用同一个静态方法，judge 返回含 pass 和 precision 的字典。

    def compare(out0, out1, ref0, ref1, *, compare_context=None, **kwargs):
        return [judge(out0, ref0), judge(out1, ref1)]

  N 个输出按前后两组配对，使用 zip(args[:n], args[n:])，禁止按奇偶位配对。
  当判据依赖输入时，按 compare_context.testcase_name 用原测试的种子和模式
  重建输入，或读取随包固定数据。GEIR 比较时 input_tensors 可能为 None。
  缺少必需数据应报错，禁止退回普通容差或跳过特殊判据。
  按输出区分必须写零和允许忽略的尾部。参考中的未初始化字节不能用作期望值，
  也不能先清零设备输出再做检查。输入返回前逐槽核对 wrapper 最终布局和 CSV。
* ACLNN positional args are exactly the C parameters of
  `aclnnXxxGetWorkspaceSize`, in header order (tensors, scalars and attributes
  interleaved).
    - CSV 仅把 aclScalar 和 aclScalarList 指针计入 scalar_dtypes。普通 C 数值按形参名写在
      attributes 中，调用 golden 时仍保留头文件中的位置。
    - A pure output tensor is a positional argument too (the framework
      pre-allocates it); ignore it in the golden.
    - An in-place `*Ref` output appears **once** (there is no separate output
      argument); return the updated ref tensor as the output.
* GEIR receives only the inputs positionally; attributes are keyword-only.
* `customize_inputs` dtypes must equal the CSV `input_dtypes` for every slot.
  GEIR interprets bytes by the declared dtype: bf16 declared but float32
  returned silently feeds wrong values (ACLNN still passes because it uses
  torch bf16).  Use `ml_dtypes.bfloat16` (not `astype(np.float32)`) for bf16
  slots, and keep the CPU equivalence gate's per-slot dtype check.
* `customize_inputs` must return the exact data the Python test uses (normally
  by calling the test asset's `make_inputs` with the same seed / case spec).
  For ACLNN the return sequence covers input tensor slots only (pure outputs
  excluded); for GEIR it covers every input array.
"""

import importlib.util
import sys
from pathlib import Path

import torch

# 按原测试实际导入的文件名加载随包 CPU 参考。副本的 SHA-256 由门禁核对。
_ASSET = Path(__file__).resolve().parent / "assets" / "gen_golden.py"
_SPEC = importlib.util.spec_from_file_location("ttk_golden_asset", _ASSET)
TEST = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = TEST
_SPEC.loader.exec_module(TEST)


class AclnnTestSpec:
    """ACLNN: C-header-order positional args; ref output appears once."""

    tolerance = {
        "float32": {"standard": "isclose", "rtol": 1e-6, "atol": 1e-6},
    }

    @staticmethod
    def customize_inputs(x, y, out, rows, testcase_name=None, **kwargs):
        """按原测试的输入生成逻辑返回张量，排除纯输出槽。"""
        raise NotImplementedError("请按原测试实现 ACLNN 输入生成")

    @staticmethod
    def golden(x: torch.Tensor, y: torch.Tensor, out, rows, **kwargs):
        """按 output_tensor_indexes 顺序返回 CPU 张量，Ref 槽返回更新值。"""
        # Promote 可能同时改变输入及 tensor_dtypes。按用例原始类型恢复后再读取原始字节。
        raise NotImplementedError("请按原测试实现 ACLNN 参考输出")


class GeirTestSpec:
    """GEIR: input numpy arrays positionally, attributes as keywords."""

    tolerance = {
        "float32": {"standard": "isclose", "rtol": 1e-6, "atol": 1e-6},
    }

    @staticmethod
    def customize_inputs(x, y, **kwargs):
        """返回与原测试一致的 NumPy 数组，逐槽匹配 CSV 中的类型。"""
        raise NotImplementedError("请按原测试实现 GEIR 输入生成")

    @staticmethod
    def golden(x, y, **kwargs):
        """按图原型的输出顺序逐槽返回 NumPy 数组。"""
        raise NotImplementedError("请按原测试实现 GEIR 参考输出")
