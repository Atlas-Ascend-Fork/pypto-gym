# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Choosing the config to deliver from the search result."""

from __future__ import annotations

from config_search.promotion import pick_best_config as _pick_best_config


def test_pick_best_config_handles_missing():
    """Pick best config handles missing."""
    ob = {"best": {"config": {"k": 1}, "device_span_us": 100.0}}
    assert _pick_best_config(ob) == {"k": 1}
    assert _pick_best_config({}) is None
    assert _pick_best_config({"best": None}) is None
    assert _pick_best_config({"best": None}, baseline_span=10.0, baseline_config={"b": 0}) == {"b": 0}


def test_pick_best_config_keeps_baseline_on_regression():
    """Pick best config keeps baseline on regression."""
    ob = {"best": {"config": {"k": 1}, "device_span_us": 560.0}}
    base = {"unroll_list": None}
    assert _pick_best_config(ob, baseline_span=500.0, baseline_config=base) == base
    assert _pick_best_config(ob, baseline_span=600.0, baseline_config=base) == {"k": 1}
