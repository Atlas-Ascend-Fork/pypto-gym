# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tile-literal identifier resolution and 2-argument vec calls."""

from __future__ import annotations

import pytest

from helpers import vec_patch_spec
from config_search.tune_task.patching.patch import patch_impl_source


def test_patch_vec_identifier_args_resolved_and_arity_preserved():
    """set_vec_tile_shapes(VEC_M, VEC_N): identifiers resolve to module
    integer constants, the call is patched IN PLACE, and its 2-arg arity is
    preserved (no phantom batch dim inserted).
    """
    spec = vec_patch_spec()
    src = (
        "VEC_M = 16\n"
        "VEC_N = 64\n"
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f():\n"
        "    pypto.set_vec_tile_shapes(VEC_M, VEC_N)\n"
    )
    cfg = {**spec.baseline_config, "vec_m": 32, "vec_n": 128}
    out = patch_impl_source(src, cfg, spec)
    assert "pypto.set_vec_tile_shapes(32, 128)" in out
    assert "(VEC_M, VEC_N)" not in out


def test_patch_vec_unaddressable_args_with_knob_raises():
    """A vec knob on a call whose arguments cannot be addressed one by one
    (``*shape``) must fail loudly (no silent skip).
    """
    spec = vec_patch_spec()
    src = (
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f(shape):\n"
        "    pypto.set_vec_tile_shapes(*shape)\n"
    )
    with pytest.raises(RuntimeError):
        patch_impl_source(src, {**spec.baseline_config, "vec_n": 128}, spec)
