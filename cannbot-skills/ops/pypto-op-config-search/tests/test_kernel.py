# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU tests for kernel triple validation."""

from __future__ import annotations

import pytest

from helpers import TOY_GOLDEN, TOY_IMPL, TOY_TEST, write_toy_triple
from config_search.kernel import TripleError, load_kernel


def test_load_kernel_happy_path(tmp_path):
    """Load kernel happy path."""
    impl, golden, test = write_toy_triple(tmp_path)
    k = load_kernel(impl, golden, test)
    assert k.name == "toy"
    assert k.wrapper_name == "toy_wrapper"
    assert k.golden_name == "toy_golden"
    assert k.make_inputs_name == "make_inputs"
    assert k.atol == 1e-3
    assert k.rtol == 1e-3
    assert k.patch_sites["loop_unroll"] is True
    assert k.patch_sites["stitch"] is True
    assert k.patch_sites["device_sched"] is True


def test_rejects_mismatched_names(tmp_path):
    """Rejects mismatched names."""
    impl = tmp_path / "foo_impl.py"
    golden = tmp_path / "bar_golden.py"
    test = tmp_path / "test_foo.py"
    impl.write_text(TOY_IMPL.replace("toy_wrapper", "foo_wrapper"), encoding="utf-8")
    golden.write_text(TOY_GOLDEN.replace("toy_golden", "foo_golden"), encoding="utf-8")
    test.write_text(TOY_TEST, encoding="utf-8")
    with pytest.raises(TripleError, match="does not match"):
        load_kernel(impl, golden, test)


def test_rejects_make_inputs_with_extra_args(tmp_path):
    """Rejects make inputs with extra args."""
    impl, golden, test = write_toy_triple(tmp_path)
    test.write_text(
        TOY_TEST.replace(
            "def make_inputs(device):",
            "def make_inputs(shape, seed, device):",
        ),
        encoding="utf-8",
    )
    with pytest.raises(TripleError, match="fixed-shape hook"):
        load_kernel(impl, golden, test)


def test_rejects_missing_atol(tmp_path):
    """Rejects missing atol."""
    impl, golden, test = write_toy_triple(tmp_path)
    test.write_text(
        TOY_TEST.replace("ATOL = 1e-3\nRTOL = 1e-3\n", ""),
        encoding="utf-8",
    )
    with pytest.raises(TripleError, match="ATOL"):
        load_kernel(impl, golden, test)


def test_accepts_underscore_make_inputs(tmp_path):
    """Accepts underscore make inputs."""
    impl, golden, test = write_toy_triple(tmp_path)
    test.write_text(
        TOY_TEST.replace("def make_inputs(device):", "def _make_inputs(device):"),
        encoding="utf-8",
    )
    k = load_kernel(impl, golden, test)
    assert k.make_inputs_name == "_make_inputs"


def test_per_output_atol_keywords(tmp_path):
    """Per output atol keywords."""
    impl, golden, test = write_toy_triple(tmp_path)
    test.write_text(
        """
import torch
from toy_impl import toy_wrapper
from toy_golden import toy_golden

def make_inputs(device):
    x = torch.randn(2, 2, device=device)
    return (x,), {}

def main():
    torch.allclose(a, b, atol=2e-2)
    torch.allclose(c, d, atol=5e-3)
""",
        encoding="utf-8",
    )
    k = load_kernel(impl, golden, test)
    assert k.atol == pytest.approx(2e-2)
    assert len(k.output_tols) == 2
