#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host argument construction checks; no PyPTO compilation or device launch."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


SCRIPT = Path(__file__).resolve().parents[2] / "tools/verify_codegen.py"
SPEC = importlib.util.spec_from_file_location("verify_codegen", SCRIPT)
VERIFY_CODEGEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY_CODEGEN)


def annotated_kernel(annotations):
    def kernel():
        pass

    kernel.__annotations__ = annotations
    return SimpleNamespace(_func=kernel)


class MakeArgsTest(unittest.TestCase):
    def test_tensor_rank_dtype_and_cpu_storage(self):
        cases = (
            ("Tensor[[[1, DYNAMIC, DYNAMIC]], fp16]", (1, 8, 32), torch.float16),
            ("Tensor[[[1, DYNAMIC, DYNAMIC, DYNAMIC]], fp32]", (1, 1, 8, 32), torch.float32),
            ("Tensor[[[1, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC]], bfloat16]", (1, 1, 1, 8, 32), torch.bfloat16),
            ("Tensor[[[DYNAMIC, DYNAMIC, DYNAMIC]], fp16]", (1, 8, 32), torch.float16),
            ("Tensor[[[DYNAMIC, DYNAMIC]], fp32]", (8, 32), torch.float32),
            ("Tensor[[[1, DYNAMIC]], bfloat16]", (1, 32), torch.bfloat16),
            ("Tensor[[[DYNAMIC]], int32]", (32,), torch.int32),
        )
        for annotation, expected_shape, expected_dtype in cases:
            with self.subTest(annotation=annotation):
                result = VERIFY_CODEGEN.make_args(annotated_kernel({"x": annotation}), rows=8, cols=32)
                self.assertEqual(len(result), 1)
                tensor = result[0]
                self.assertEqual(tuple(tensor.shape), expected_shape)
                self.assertEqual(tensor.dtype, expected_dtype)
                self.assertEqual(tensor.device.type, "cpu")
                self.assertEqual(torch.count_nonzero(tensor).item(), 0)

    def test_parameter_order_scalars_and_return_annotation(self):
        kernel = annotated_kernel(
            {
                "x": "Tensor[[[1, DYNAMIC, DYNAMIC]], fp16]",
                "eps": "fp32",
                "count": "int64",
                "return": "None",
            }
        )
        args = VERIFY_CODEGEN.make_args(kernel, rows=4, cols=16)
        self.assertEqual(len(args), 3)
        self.assertEqual(tuple(args[0].shape), (1, 4, 16))
        self.assertEqual(args[1:], [1e-6, 1])

    def test_pointer_argument_is_preserved(self):
        args = VERIFY_CODEGEN.make_args(annotated_kernel({"p": "Ptr[int8]"}), rows=4, cols=16)
        self.assertEqual(tuple(args[0].shape), (16,))
        self.assertEqual(args[0].dtype, torch.int8)

    def test_unreadable_annotation_remains_a_named_error(self):
        with self.assertRaisesRegex(VERIFY_CODEGEN.VerifyError, "parameter 'x': no dtype"):
            VERIFY_CODEGEN.make_args(annotated_kernel({"x": "Tensor[[[1, DYNAMIC]], unsupported]"}), 8, 32)


if __name__ == "__main__":
    unittest.main()
