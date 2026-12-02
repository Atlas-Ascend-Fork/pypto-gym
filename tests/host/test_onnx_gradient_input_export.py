# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import numpy as np
import pytest
import torch

from host_support import CONVERT, module


@pytest.mark.parametrize("container", ["single", "tuple", "dict"])
def test_input_conversion_does_not_require_disabling_grad(container):
    compare = module(CONVERT / "compare.py")
    tensor = torch.tensor([1.0, 2.0], requires_grad=True)
    sample = (
        {"x": tensor}
        if container == "dict"
        else (tensor,)
        if container == "tuple"
        else tensor
    )
    output = getattr(compare, "_to_numpy_args")(sample)
    np.testing.assert_array_equal(output[0], [1, 2])
    assert tensor.requires_grad and tensor.grad is None


def test_plain_integer_inputs_preserve_dtype():
    compare = module(CONVERT / "compare.py")
    output = getattr(compare, "_to_numpy_args")(torch.tensor([7], dtype=torch.int64))
    assert output[0].dtype == np.int64
