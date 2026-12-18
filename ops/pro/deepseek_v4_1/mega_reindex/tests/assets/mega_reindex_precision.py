# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch


def assert_indices(actual, expected, workspace):
    """Check the output contract even when Python optimizations are enabled."""
    if actual.data_ptr() != workspace.indices.data_ptr():
        raise AssertionError("indices must alias the workspace")
    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} vs {expected.shape}")
    if actual.dtype != torch.int32 or expected.dtype != torch.int32:
        raise AssertionError("indices must be int32")
    if actual.stride() != expected.stride():
        raise AssertionError(f"stride mismatch: {actual.stride()} vs {expected.stride()}")
    if not torch.equal(actual.cpu(), expected):
        raise AssertionError("index mismatch")
