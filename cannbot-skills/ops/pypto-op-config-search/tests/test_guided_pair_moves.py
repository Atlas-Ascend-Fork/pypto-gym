# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-knob Vector moves (CPU only)."""

from __future__ import annotations


from config_search.guided_search import two_knob_runs, TwoKnobVecCoord, VecSite
from config_search.search_space import IMPL_VALUE


def _lightning_sites():
    # Site 0 is explicit (1, 1, 64, 64); sites 3 and 4 are transposes ('impl', full row 128);
    # site 5 is 'impl' after them
    """VecSites of the lightning-indexer layout."""
    def mk(i, fr):
        """Build one VecSite for the lightning-indexer layout."""
        return VecSite(
            index=i,
            knobs={0: f"vec_batch@{i}", 1: f"vec_m@{i}", 2: f"vec_n@{i}"},
            arity=4,
            extents=[1, 64, 64, 128] if fr else [1, 8, 64, 64],
            full_row=f"vec_full_row@{i}" if fr else None,
            row=128 if fr else None,
        )

    return [mk(0, False), mk(3, True), mk(4, True), mk(5, False)]


def _lightning_space():
    """Search space of the lightning-indexer layout."""
    grid = [1, 4, 8, 16, 32, 64, 128]
    space = {}
    for i in (0, 3, 4, 5):
        for ax in ("vec_batch", "vec_m"):
            space[f"{ax}@{i}"] = ([IMPL_VALUE] if i else []) + grid
        space[f"vec_n@{i}"] = ([IMPL_VALUE] if i else []) + [32, 64, 128]
    for i in (3, 4):
        space[f"vec_full_row@{i}"] = [None, True]
    return space


def test_two_knob_move_sets_both_transposes_and_restores_the_tile_after():
    """Two knob move sets both transposes and restores the tile after."""
    space = _lightning_space()
    run, nxt, before = two_knob_runs(_lightning_sites())[0]
    c = TwoKnobVecCoord(run=run, space=space, restore=nxt, before=before)
    cfg = {k: v[0] for k, v in space.items()}
    cfg.update({"vec_batch@0": 1, "vec_m@0": 1, "vec_n@0": 64, "vec_full_row@3": None, "vec_full_row@4": None})
    alts = c.directions(cfg)
    first = alts[0]
    assert first["vec_full_row@3"] is True and first["vec_full_row@4"] is True
    assert (first["vec_batch@5"], first["vec_m@5"], first["vec_n@5"]) == (1, 1, 64)  # restore
    eight = [a for a in alts if a.get("vec_m@3") == 8]
    assert eight and eight[0]["vec_m@4"] == 8  # Update both transposes together.
    assert all(a.get("vec_m@3", 0) <= 64 for a in alts)  # never past the traced extent
    cfg["vec_full_row@3"] = True
    assert c.directions(cfg) == []  # full row already on
