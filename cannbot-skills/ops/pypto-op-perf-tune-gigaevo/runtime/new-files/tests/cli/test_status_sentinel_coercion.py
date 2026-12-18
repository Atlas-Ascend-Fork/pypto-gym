# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""A metrics.yaml sentinel written `1.0e7` loads as a STRING under YAML 1.1, so the
float value never equalled it and the sentinel printed as a real measurement.
"""

from __future__ import annotations

from gigaevo.cli.status import _format_metric_value


def test_string_sentinel_from_yaml_is_still_recognised():
    specs = {"aic_span_us": {"sentinel_value": "1.0e7", "decimals": 2}}
    assert _format_metric_value(1.0e7, "aic_span_us", specs) == "N/A"


def test_numeric_sentinel_still_recognised():
    specs = {"aic_span_us": {"sentinel_value": 1.0e7, "decimals": 2}}
    assert _format_metric_value(1.0e7, "aic_span_us", specs) == "N/A"


def test_ordinary_value_is_formatted_not_suppressed():
    specs = {"aic_span_us": {"sentinel_value": "1.0e7", "decimals": 2}}
    assert _format_metric_value(123.456, "aic_span_us", specs) == "123.46"


def test_unparseable_sentinel_does_not_crash():
    specs = {"m": {"sentinel_value": "not-a-number", "decimals": 1}}
    assert _format_metric_value(1.0, "m", specs) == "1.0"
