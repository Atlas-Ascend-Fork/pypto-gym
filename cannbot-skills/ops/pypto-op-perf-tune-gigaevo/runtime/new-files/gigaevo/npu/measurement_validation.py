# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Separate unavailable device timing from measured kernel correctness.
"""

from __future__ import annotations

from collections.abc import Mapping
import math


class DeviceTimingUnavailable(RuntimeError):
    """No usable latency exists; do not ingest a candidate fitness outcome.
    """


def _usable_span(value) -> bool:
    """A finite positive number; a bool is not one, whatever Python says about it being an int.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return math.isfinite(value) and value > 0


def require_device_timing(metrics: Mapping) -> None:
    if not _usable_span(metrics.get("device_span_us")):
        raise DeviceTimingUnavailable(
            "No usable device_span_us. Stop without recording candidate fitness; "
            "recover profiling and resume the saved candidate. Missing timing "
            "does not establish kernel invalidity."
        )
