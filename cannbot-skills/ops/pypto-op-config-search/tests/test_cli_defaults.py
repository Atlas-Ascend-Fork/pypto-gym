# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A normal invocation uses the complete benchmarked search without a selector."""

from __future__ import annotations

import os

import pytest

from helpers import run_cli_script, write_toy_triple
from config_search import cli
from config_search.search_space import OPTION_LEVEL_FULL


@pytest.mark.parametrize("overrides", [[], ["--budget", "8", "--joint-tile-pairs", "0"]])
def test_default_cli_enables_the_complete_search(tmp_path, monkeypatch, overrides):
    """Default CLI enables the complete search."""
    for name in os.environ:
        if name.startswith("PYPTO_OP_CONFIG_SEARCH_"):
            monkeypatch.delenv(name)
    impl, golden, test = write_toy_triple(tmp_path)
    seen = []
    monkeypatch.setattr(cli, "run_task", seen.append)
    assert (
        cli.main(
            [
                "tune",
                "--impl",
                str(impl),
                "--golden",
                str(golden),
                "--test",
                str(test),
                "--output-dir",
                str(tmp_path / "out"),
                *overrides,
            ]
        )
        == 0
    )
    (tc,) = seen
    check_budget_and_timeouts(tc, bool(overrides))
    check_search_features(tc)


def check_budget_and_timeouts(tc, custom):
    """Budget, timeouts and guided settings of the default (or overridden) invocation."""
    assert tc.option_level == OPTION_LEVEL_FULL
    assert tc.budget == (8 if custom else 200)
    assert tc.method_timeout_s == 86400
    assert tc.worker_timeout_s == 300
    assert tc.heuristic_tiles is False
    assert tc.guided_search and tc.guided_max_sweeps == 1
    assert tc.guided_share == 0.8 and tc.refine_start == 0.85
    assert tc.joint_tile_pairs == (0 if custom else 3)


def check_search_features(tc):
    """Late re-tries, finalists, delivery test and failure handling are on by default."""
    assert tc.late_retry_max == 6
    assert tc.finalist_top_k == 3 and tc.finalist_noisy_extra == 2
    assert tc.delivery_test and tc.oom_precheck
    assert not tc.cube_joint_tiles


def test_cli_help_describes_config_search():
    """The tune help succeeds and documents the shipped defaults."""
    proc = run_cli_script("tune", "--help")
    assert proc.returncode == 0
    text = proc.stdout
    assert "--joint-tile-pairs" in text
    assert "--option-level" not in text
    assert "default 200" in text and "default 86400" in text
