# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import pytest

from host_support import FUSED, module


@pytest.mark.parametrize("count", [5, 6, 7, 8, 12])
def test_five_available_anchors_produce_four_nonempty_segments(count):
    loaded = module(FUSED / "analyze_msprof_taskwait.py")
    rows = []
    for _ in range(count):
        rows.extend(
            [
                {"OP Type": "FlashAttentionScore"},
                {"OP Type": "Add", "Task Wait Time(us)": "2", "Task Duration(us)": "3"},
            ]
        )
    segments = getattr(loaded, "_analyse_single_layer_delay")(rows, "")
    assert len(segments) == 4
    assert all(s["tasks"] == 1 and s["dur"] == 3 for s in segments)


def test_fewer_than_five_anchors_still_skip():
    loaded = module(FUSED / "analyze_msprof_taskwait.py")
    assert (
        getattr(loaded, "_analyse_single_layer_delay")(
            [{"OP Type": "FlashAttentionScore"}] * 4, ""
        )
        == []
    )
