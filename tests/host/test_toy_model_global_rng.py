# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import pytest
import torch

from host_support import CONVERT, module


@pytest.mark.parametrize("name", ["toy_topk_moe", "toy_soft_moe", "toy_switch_moe"])
def test_toy_builder_is_repeatable_without_resetting_caller_rng(name):
    loaded = module(CONVERT / "toy_moe.py")
    torch.random.default_generator.manual_seed(37)
    state = torch.random.get_rng_state().clone()
    first, sample = loaded.build_toy(name)
    assert torch.equal(torch.random.get_rng_state(), state)
    second, other = loaded.build_toy(name)
    assert torch.equal(sample, other)
    assert all(
        torch.equal(value, second.state_dict()[key])
        for key, value in first.state_dict().items()
    )
    assert first(sample).shape == (2, 10)
