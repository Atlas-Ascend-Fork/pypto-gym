# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Put ``scripts/`` on ``sys.path`` so tests import ``config_search``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_TESTS = Path(__file__).resolve().parent
for _p in (_SCRIPTS, _TESTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


@pytest.fixture
def hardware():
    """Synthetic device used by the CPU-only search tests."""
    from config_search.hw_profile import HardwareProfile

    return HardwareProfile("Ascend910B4", 192 * 1024, 64 * 1024, 64 * 1024, 128 * 1024, 20)


@pytest.fixture(autouse=True)
def cpu_device_probe(monkeypatch, hardware):
    """Keep the search and pool validation real while substituting the device I/O."""
    monkeypatch.setattr("config_search.hw_profile.query_device", lambda device, python: hardware)
