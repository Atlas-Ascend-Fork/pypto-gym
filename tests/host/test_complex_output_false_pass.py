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

from host_support import CONVERT, module


@pytest.mark.parametrize("a,b", [(1 + 2j, 1 + 3j), (1, 1 + 3j)])
def test_complex_output_must_not_be_silently_projected(a, b):
    compare = module(CONVERT / "compare.py")
    with pytest.raises(TypeError, match="complex"):
        compare.diff(np.array([a]), np.array([b]))


def test_real_output_diff_remains_usable():
    compare = module(CONVERT / "compare.py")
    assert compare.diff(np.array([1.0]), np.array([1.0]))["allclose"]
