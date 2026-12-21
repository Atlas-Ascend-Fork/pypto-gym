# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Skill-root and gym-repo path helpers. Python never reads Markdown references."""

from __future__ import annotations

from pathlib import Path


def skill_root() -> Path:
    """``cannbot-skills/ops/pypto-op-config-search``."""
    # paths.py lives at scripts/config_search/paths.py
    return Path(__file__).resolve().parents[2]


def gym_repo_root() -> Path:
    """Checkout that contains ``cannbot-skills/`` (``skill_root/../../..``).

    Used only to locate the sibling ``pypto-op-perf-tune/perf-analyzer``
    script. This skill does not read kernels or TaskSpecs from the gym.
    """
    return skill_root().parents[2]


def scripts_dir() -> Path:
    """Directory that must be on ``PYTHONPATH`` so ``config_search`` imports."""
    return skill_root() / "scripts"


def perf_analyzer_script() -> Path:
    """Return the path of the perf-tune skill's ``analyze_perf.py``."""
    return (
        gym_repo_root()
        / "cannbot-skills"
        / "ops"
        / "pypto-op-perf-tune"
        / "perf-analyzer"
        / "scripts"
        / "analyze_perf.py"
    )
