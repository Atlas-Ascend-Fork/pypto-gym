# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Baseline no-regression gate and final config pick."""

from __future__ import annotations

import math
from typing import Any


def pick_best_config(
    optuna_r: dict[str, Any],
    *,
    baseline_span: float | None = None,
    baseline_config: dict | None = None,
) -> dict | None:
    """Pick the search's best valid config unless it regresses the baseline.

    When ``baseline_span`` is provided, a slower candidate is rejected and
    ``baseline_config`` is returned (no-regression promotion gate).
    """
    best = (optuna_r or {}).get("best")
    span = best["device_span_us"] if best else None
    cfg = best["config"] if best else None
    if not (span and cfg):
        return baseline_config if baseline_span is not None else None
    if baseline_span is not None and math.isfinite(float(baseline_span)) and span > baseline_span:
        return baseline_config
    return cfg
