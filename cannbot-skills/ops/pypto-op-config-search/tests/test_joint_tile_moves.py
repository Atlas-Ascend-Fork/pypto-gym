# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""guided moves that step two ``*_TILE`` constants together (CPU only)."""

from __future__ import annotations

import math

from guided_drivers import drive_status
from config_search.guided_search import build_coordinates, GuidedSearch


BS = [16, 8, 32, 4, 64]  # Current value first in both grids.
D = [1280, 640, 2560, 320, 5120]


def test_the_guided_search_finds_a_pair_that_loses_one_at_a_time():
    """Only the diagonal step improves the synthetic objective."""
    space = {"tile_const@0": BS, "tile_const@1": D}
    base = {"tile_const@0": 16, "tile_const@1": 1280}
    table = {
        (16, 1280): 100.0,
        (32, 1280): 180.0,
        (16, 2560): 130.0,
        (8, 1280): 110.0,
        (16, 640): 120.0,
        (32, 2560): 90.0,
        (8, 640): 150.0,
        (32, 640): 190.0,
        (8, 2560): 140.0,
        (64, 5120): math.inf,
    }

    def f(c):
        """Return the synthetic cost for this pair of tile values."""
        return table.get((c["tile_const@0"], c["tile_const@1"]), 999.0), "ok"

    for pairs, want in ((0, (16, 1280)), (3, (32, 2560))):
        gs = GuidedSearch(
            space, base, build_coordinates(space, base, joint_tile_pairs=pairs), budget=100, share=1.0, max_sweeps=1
        )
        drive_status(gs, f, base)
        assert (gs.best_cfg["tile_const@0"], gs.best_cfg["tile_const@1"]) == want
    accepted = [m for m in gs.moves if m.accepted]
    assert accepted[0].coord == "tile pair tile_const@0+tile_const@1"
    assert accepted[0].change == {"tile_const@0": 32, "tile_const@1": 2560}
