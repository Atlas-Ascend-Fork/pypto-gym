# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify
# it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file
# except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF
# ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
# FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text
# of the License.
# _build_pfx_row reference from user-provided standalone snapshot; VF
# context and decorator removed.


def _write_owners(expert, gm_order, ord_rank_row, world_size):
    for owner in range_constexpr(world_size):
        ord_rank_row[dtypes.int64(0), dtypes.int64(owner)] = dtypes.int32(-1)
    for rank in range_constexpr(world_size):
        owner = simt.l2cache_load(
            gm_order.ptr((dtypes.int64(expert), dtypes.int64(rank)))
        )
        if owner >= dtypes.int32(1):
            ord_rank_row[dtypes.int64(0), dtypes.int64(owner - 1)] = (
                dtypes.int32(rank)
            )


def _add_registered(acc, seen_me, rank, me, expert, gm_dem):
    if rank == me:
        return acc, dtypes.int32(1)
    extra = simt.l2cache_load(
        gm_dem.ptr((dtypes.int64(rank), dtypes.int64(expert)))
    )
    return acc + extra, seen_me


def _prefix_registered(expert, gm_dem, ord_rank_row, me, world_size):
    acc = dtypes.int32(0)
    seen_me = dtypes.int32(0)
    for owner in range_constexpr(world_size):
        rank = ord_rank_row[dtypes.int64(0), dtypes.int64(owner)]
        if rank >= dtypes.int32(0):
            if seen_me == dtypes.int32(0):
                acc, seen_me = _add_registered(
                    acc, seen_me, rank, me, expert, gm_dem
                )
    return acc, seen_me


def _add_home_gap(acc, expert, rank, gm_order, gm_dem):
    owner = simt.l2cache_load(
        gm_order.ptr((dtypes.int64(expert), dtypes.int64(rank)))
    )
    if owner == dtypes.int32(0):
        extra = simt.l2cache_load(
            gm_dem.ptr((dtypes.int64(rank), dtypes.int64(expert)))
        )
        acc = acc + extra
    return acc


def _prefix_gap(acc, seen_me, expert, gm_order, gm_dem, me, world_size):
    for rank in range_constexpr(world_size):
        if seen_me == dtypes.int32(0):
            if rank == me:
                seen_me = dtypes.int32(1)
            else:
                acc = _add_home_gap(acc, expert, rank, gm_order, gm_dem)
    return acc


def _write_counts(pcnt_row, gm_counts, expert, chunks, acc):
    running = dtypes.int32(0)
    for chunk in range_constexpr(chunks):
        pcnt_row[dtypes.int64(0), dtypes.int64(chunk)] = acc + running
        running = running + simt.l2cache_load(
            gm_counts.ptr((dtypes.int64(chunk), dtypes.int64(expert)))
        )


def _write_ends(ord_rank_row, ord_end_row, gm_rem, expert, world_size):
    acc = dtypes.int32(0)
    for owner in range_constexpr(world_size):
        rank = ord_rank_row[dtypes.int64(0), dtypes.int64(owner)]
        if rank >= dtypes.int32(0):
            extra = simt.l2cache_load(
                gm_rem.ptr((dtypes.int64(expert), dtypes.int64(rank)))
            )
            acc = acc + extra
        ord_end_row[dtypes.int64(0), dtypes.int64(owner)] = acc


def _build_pfx_row(
    self,
    expert,
    gm_dem,
    gm_counts,
    gm_rem,
    gm_order,
    gm_vid,
    pcnt_row,
    ord_rank_row,
    ord_end_row,
):
    world_size = getattr(self, "_r")
    me = getattr(self, "_me")
    chunks = getattr(self, "_num_chunks")
    vid = simt.l2cache_load(gm_vid.ptr((dtypes.int64(expert),)))
    if vid < dtypes.int32(0):
        _write_owners(expert, gm_order, ord_rank_row, world_size)
        acc, seen_me = _prefix_registered(
            expert, gm_dem, ord_rank_row, me, world_size
        )
        acc = _prefix_gap(
            acc, seen_me, expert, gm_order, gm_dem, me, world_size
        )
        _write_counts(pcnt_row, gm_counts, expert, chunks, acc)
        _write_ends(ord_rank_row, ord_end_row, gm_rem, expert, world_size)
