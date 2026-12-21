#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Stable entry for the pypto-op-config-search skill.

Run from anywhere after putting this ``scripts/`` directory on ``PYTHONPATH``.
``check`` / ``inspect-space`` may be foreground. Long ``tune`` must go through
``launch_tune.sh`` (setsid) so an agent Shell timeout cannot kill Optuna::

    python cannbot-skills/ops/pypto-op-config-search/scripts/config_search.py \\
        check --impl k_impl.py --golden k_golden.py --test test_k.py
    cannbot-skills/ops/pypto-op-config-search/scripts/launch_tune.sh \\
        --impl k_impl.py --golden k_golden.py --test test_k.py \\
        --output-dir ./tune_out
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


def main() -> None:
    """Run the ``config_search`` CLI and end the process with its exit code."""
    importlib.import_module("config_search.cli").run()


if __name__ == "__main__":
    main()
