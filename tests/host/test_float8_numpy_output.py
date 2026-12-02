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

from host_support import CONVERT, definitions


@pytest.mark.parametrize("filename", ["compare.py", "port.py"])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    ],
)
def test_float8_real_cpu_outputs_export_as_float32(filename, dtype):
    tensor = torch.tensor([0.0, 1.0, -2.0]).to(dtype)
    function = definitions(CONVERT / filename, ["_to_numpy_safe"], torch=torch)[
        "_to_numpy_safe"
    ]
    output = function(tensor)
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, [0, 1, -2])


def test_integer_output_dtype_is_preserved():
    function = definitions(CONVERT / "compare.py", ["_to_numpy_safe"], torch=torch)[
        "_to_numpy_safe"
    ]
    assert function(torch.tensor([3], dtype=torch.int64)).dtype == np.int64
