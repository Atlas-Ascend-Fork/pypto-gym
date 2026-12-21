# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Source patching of each site type on synthetic sources."""

from __future__ import annotations

import pytest

from helpers import cube_kernel, make_kernel, nbuffer_kernel, vec_kernel
from config_search.tune_task.patching.patch import patch_impl_source


NBUFFER_SRC = '@pypto.frontend.jit(pass_options={"vec_nbuffer_setting": {-2: 1, -1: 8}})\ndef f():\n    pass\n'


def test_patch_cube_site():
    """Patch cube site."""
    spec = cube_kernel()
    src = (
        "import pypto\n"
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f():\n"
        "    pypto.set_cube_tile_shapes([128,128],[128,128],[128,128])\n"
    )
    out = patch_impl_source(src, {"cube_kL1": 512, "enable_split_k": True}, spec)
    assert "set_cube_tile_shapes([128, 128], [128, 512], [128, 128], enable_split_k=True)" in out


def test_patch_vec_site():
    """Patch vec site."""
    spec = vec_kernel()
    src = (
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f():\n"
        "    pypto.set_cube_tile_shapes([128,128],[128,128],[128,128])\n"
        "    pypto.set_vec_tile_shapes(8, 16, 64)\n"
    )
    cfg = {**spec.baseline_config, "vec_n": 128}
    out = patch_impl_source(src, cfg, spec)
    assert "set_vec_tile_shapes(8, 16, 128)" in out


def test_patch_loop_unroll_site():
    """Patch loop unroll site."""
    spec = make_kernel(name="swi_glu")
    src = (
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f():\n"
        "    for i in pypto.loop(8192, idx_name='m'):\n"
        "        pass\n"
    )
    cfg = {**spec.baseline_config, "unroll_list": [64, 16, 4, 1]}
    out = patch_impl_source(src, cfg, spec)
    assert "pypto.loop(8192, idx_name='m', unroll_list=[64, 16, 4, 1])" in out


def test_patch_stitch_site():
    """Patch stitch site."""
    spec = make_kernel(name="swi_glu")
    src = "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\ndef f():\n    pass\n"
    out = patch_impl_source(src, {"stitch_function_max_num": 128}, spec)
    assert '"stitch_function_max_num": 128' in out
    assert "'run_mode': global_run_mode" in out
    out2 = patch_impl_source(src, {"stitch_function_max_num": None}, spec)
    assert "stitch_function_max_num" not in out2


def test_patch_stitch_preserves_other_runtime_options():
    """Patch stitch preserves other runtime options."""
    spec = make_kernel(name="swi_glu")
    src = (
        "@pypto.frontend.jit(runtime_options={"
        "'run_mode': global_run_mode, "
        "'max_workspace_kb': 2048})\n"
        "def f():\n    pass\n"
    )
    out = patch_impl_source(src, {"stitch_function_max_num": 128}, spec)
    assert "'max_workspace_kb': 2048" in out
    assert '"stitch_function_max_num": 128' in out
    out_none = patch_impl_source(src, {"stitch_function_max_num": None}, spec)
    assert "stitch_function_max_num" not in out_none
    assert "'max_workspace_kb': 2048" in out_none


def test_patch_device_sched_mode():
    """Patch device sched mode."""
    spec = make_kernel(name="swi_glu")
    src = "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\ndef f():\n    pass\n"
    out = patch_impl_source(src, {"device_sched_mode": 1}, spec)
    assert '"device_sched_mode": 1' in out
    assert "'run_mode': global_run_mode" in out
    out_none = patch_impl_source(src, {"device_sched_mode": None}, spec)
    assert "device_sched_mode" not in out_none


def test_patch_vec_nbuffer_site():
    """vec_nbuffer patch replaces the numeric -1 literal in a
    pass_options={"vec_nbuffer_setting": {-2: 1, -1: N}} literal (double-quoted
    key, matching the real inplace_add_rms_norm impl).
    """
    spec = nbuffer_kernel()
    src = (
        '@pypto.frontend.jit(\n'
        '    pass_options={"vec_nbuffer_setting": {-2: 1, -1: 8}}\n'
        ')\n'
        'def f():\n    pass\n'
    )
    cfg = {**spec.baseline_config, "vec_nbuffer": 4}
    out = patch_impl_source(src, cfg, spec)
    assert '"vec_nbuffer_setting": {-2: 1, -1: 4}' in out


def test_patch_vec_nbuffer_none_is_noop():
    """Patch vec nbuffer none is noop."""
    spec = nbuffer_kernel()
    src = NBUFFER_SRC
    out = patch_impl_source(src, {**spec.baseline_config, "vec_nbuffer": None}, spec)
    assert "-1: 8" in out  # unchanged


def test_patch_idempotent_when_baseline():
    """Patch idempotent when baseline."""
    spec = make_kernel(name="swi_glu")
    src = (
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "for i in pypto.loop(8192, idx_name='m'):\n    pass\n"
    )
    out = patch_impl_source(src, spec.baseline_config, spec)
    # baseline unroll_list is None -> no unroll injected; stitch None -> no stitch knob
    assert "unroll_list" not in out
    assert "stitch_function_max_num" not in out


def test_patch_unroll_none_strips_impl_list():
    """L1 default unroll_list=None must not leave the impl's explicit list."""
    spec = make_kernel(name="swi_glu")
    src = (
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f():\n"
        "    for i in pypto.loop(B, name='b_loop', unroll_list=[1]):\n"
        "        pass\n"
    )
    out = patch_impl_source(src, {**spec.baseline_config, "unroll_list": None}, spec)
    assert "unroll_list" not in out
    assert "pypto.loop(B, name='b_loop')" in out
    out2 = patch_impl_source(src, {**spec.baseline_config, "unroll_list": [16, 4, 1]}, spec)
    assert "unroll_list=[16, 4, 1]" in out2


def test_patch_cube_missing_match_raises():
    """Patch cube missing match raises."""
    spec = cube_kernel()
    with pytest.raises(RuntimeError):
        patch_impl_source("no tile call here", {"cube_kL1": 256, "enable_split_k": False}, spec)


def test_patch_vec_nbuffer_missing_literal_is_inserted():
    """A missing vec_nbuffer_setting is materialized then patched."""
    spec = nbuffer_kernel()
    src = "@pypto.frontend.jit()\ndef f():\n    pass\n"
    out = patch_impl_source(src, {**spec.baseline_config, "vec_nbuffer": 2}, spec)
    assert '"vec_nbuffer_setting": {-2: 1, -1: 2}' in out


def test_patch_vec_nbuffer_docstring_mention_does_not_block():
    """A mention of vec_nbuffer_setting in a docstring must not block insertion."""
    spec = nbuffer_kernel()
    src = (
        '"""BASELINE scope: no perf knobs (no vec_nbuffer_setting,\n'
        'device_sched_mode, unroll_list tuning here)."""\n'
        "@pypto.frontend.jit()\n"
        "def f():\n    pass\n"
    )
    out = patch_impl_source(src, {**spec.baseline_config, "vec_nbuffer": 2}, spec)
    assert '"vec_nbuffer_setting": {-2: 1, -1: 2}' in out


def test_patch_vec_nbuffer_existing_literal_not_duplicated():
    """A real patchable literal is patched in place, never duplicated."""
    spec = nbuffer_kernel()
    src = NBUFFER_SRC
    out = patch_impl_source(src, {**spec.baseline_config, "vec_nbuffer": 2}, spec)
    assert out.count('"vec_nbuffer_setting"') == 1
    assert '"vec_nbuffer_setting": {-2: 1, -1: 2}' in out


def test_patch_cube_independent_callsites():
    """Patch cube independent callsites."""
    spec = cube_kernel()
    src = (
        "import pypto\n"
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f():\n"
        "    pypto.set_cube_tile_shapes([128,128],[128,128],[128,128])\n"
        "    pypto.set_cube_tile_shapes([128,128],[128,256],[128,128])\n"
    )
    out = patch_impl_source(
        src,
        {
            "cube_kL1@0": 256,
            "enable_split_k@0": False,
            "cube_kL1@1": 512,
            "enable_split_k@1": True,
            "cube_mL0@0": 256,
            "cube_mL0@1": 128,
        },
        spec,
    )
    assert "set_cube_tile_shapes([256, 128], [128, 256], [128, 128])" in out
    assert "set_cube_tile_shapes([128, 128], [128, 512], [128, 128], enable_split_k=True)" in out
    # Unsuffixed names still broadcast to every Cube call.
    broadcast = patch_impl_source(src, {"cube_kL1": 512, "enable_split_k": False}, spec)
    assert broadcast.count("[128, 512]") == 2


def test_patch_loop_independent_callsites():
    """Patch loop independent callsites."""
    spec = make_kernel(name="swi_glu")
    src = (
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f():\n"
        "    for i in pypto.loop(8192, idx_name='m'):\n"
        "        pass\n"
        "    for j in pypto.loop(64, idx_name='n'):\n"
        "        pass\n"
    )
    out = patch_impl_source(
        src,
        {
            "unroll_list@0": [64, 16, 4, 1],
            "unroll_list@1": [8, 1],
        },
        spec,
    )
    assert "idx_name='m', unroll_list=[64, 16, 4, 1]" in out
    assert "idx_name='n', unroll_list=[8, 1]" in out


def test_materialize_inserts_runtime_options_on_bare_jit():
    """Materialize inserts runtime options on bare jit."""
    spec = make_kernel(name="swi_glu")
    src = "@pypto.frontend.jit()\ndef f():\n    pass\n"
    out = patch_impl_source(src, {"stitch_function_max_num": 128}, spec)
    assert "runtime_options={" in out
    assert '"stitch_function_max_num": 128' in out
