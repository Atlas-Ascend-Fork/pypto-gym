# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Materialisation of implicit tile setters and call-site counting."""

from __future__ import annotations


from helpers import cube_kernel, vec_kernel
from config_search.tune_task.patching.patch import patch_impl_source


def test_materialize_clones_shared_cube_setter_per_matmul():
    """Materialize clones shared cube setter per matmul."""
    from config_search.tune_task.patching.materialize import materialize_implicit_options as materialize_options

    spec = cube_kernel()
    src = (
        "import pypto\n"
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        "def f(a, b, c, d):\n"
        "    pypto.set_cube_tile_shapes([16, 16], [64, 256], [128, 128])\n"
        "    y1 = pypto.matmul(a, b)\n"
        "    y2 = pypto.matmul(c, d)\n"
        "    return y1, y2\n"
    )
    out = materialize_options(src, spec)
    assert out.count("set_cube_tile_shapes") == 2
    assert out.count("[16, 16], [64, 256], [128, 128]") == 2
    patched = patch_impl_source(
        src,
        {
            "cube_kL1@0": 128,
            "cube_kL1@1": 512,
            "enable_split_k@0": False,
            "enable_split_k@1": False,
        },
        spec,
    )
    assert "[16, 16], [64, 128], [128, 128]" in patched
    assert "[16, 16], [64, 512], [128, 128]" in patched


def test_materialize_inserts_vec_setter_when_missing():
    """Materialize inserts vec setter when missing."""
    from config_search.tune_task.patching.materialize import materialize_implicit_options as materialize_options

    spec = vec_kernel()
    src = (
        "import pypto\n"
        "@pypto.frontend.jit(runtime_options={'run_mode': 1})\n"
        "def f(x):\n"
        "    pypto.set_cube_tile_shapes([128,128],[128,128],[128,128])\n"
        "    return x\n"
    )
    out = materialize_options(src, spec)
    assert "set_vec_tile_shapes(" in out
    assert out.count("set_vec_tile_shapes") == 1
    patched = patch_impl_source(src, {**spec.baseline_config, "vec_n": 128}, spec)
    assert "set_vec_tile_shapes(" in patched


def test_materialize_vec_skips_nested_view_inside_reshape():
    """glm_attention-style ``reshape(view(...))`` must stay parseable."""
    from config_search.tune_task.patching.materialize import materialize_implicit_options as materialize_options
    from config_search.tune_task.patching.patch import patch_impl_source as patch_source

    spec = vec_kernel(materialize_vec=True)
    src = (
        "import pypto\n"
        "@pypto.frontend.jit(runtime_options={'run_mode': 1})\n"
        "def f(q, k):\n"
        "    nq, d, s2 = 12, 128, 8192\n"
        "    pypto.set_cube_tile_shapes([16, 16], [128, 128], [128, 128])\n"
        "    qi = pypto.reshape(\n"
        "        pypto.view(q, [1, nq, d], [0, 0, 0], valid_shape=[1, nq, d]), [nq, d])\n"
        "    kj = pypto.reshape(\n"
        "        pypto.view(k, [1, s2, d], [0, 0, 0], valid_shape=[1, s2, d]), [s2, d])\n"
        "    return qi\n"
    )
    out = materialize_options(src, spec)
    compile(out, "<vec_nested>", "exec")
    patched = patch_source(out, spec.baseline_config, spec)
    compile(patched, "<vec_nested_patched>", "exec")
    for line in patched.splitlines():
        if "set_vec_tile_shapes" in line:
            assert not line.startswith("            pypto.set_vec_tile_shapes"), line
