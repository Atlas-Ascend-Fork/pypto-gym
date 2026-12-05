# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-only tests for the complete NumPy comparison helper."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


SOURCE = (
    Path(__file__).resolve().parents[2] / "ops/pypto_tensor/common_utils/np_compare.py"
)
SPEC = importlib.util.spec_from_file_location("gym_np_compare", SOURCE)
COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE)


@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 3, 2), (0, 0)])
def test_equal_empty_arrays_pass(shape):
    expected = np.empty(shape, dtype=np.float32)
    assert COMPARE.detailed_allclose_manual(expected, expected.copy(), "empty")


def test_equal_nonempty_arrays_pass():
    expected = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert COMPARE.detailed_allclose_manual(expected, expected.copy(), "equal")


def test_unequal_nonempty_arrays_still_fail():
    with pytest.raises(AssertionError):
        COMPARE.detailed_allclose_manual(np.array([1.0]), np.array([2.0]), "unequal")


def test_empty_shape_mismatch_still_returns_false():
    assert not COMPARE.detailed_allclose_manual(
        np.empty((0,)), np.empty((0, 2)), "shape"
    )
