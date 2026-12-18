# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Stable TopK and candidate order restoration."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from ._union import NATIVE_CACHE_BYTES, NATIVE_LENGTH, NATIVE_REMAP_OFF, NATIVE_SCORE
from ._score import (
    _filter_request_keys,
    _find_threshold,
    _keys_and_high_histogram,
    _request_sorted_indices,
    _request_ties,
    _stable_select,
    _store_selection,
    _write_union_selection,
    collect_equal_indices_vf,
    find_high_bin_and_histograms_low,
)
from ._pages import _native_restore_score_keys, _pair_restore_scores
from ._tiles import _ub_bf16_tiles, _ub_uint16_tiles, _ub_uint32_tiles, _ub_uint8_tiles

if TYPE_CHECKING:
    from ._tiling import UnionCacheMode


def _restore_union_row(cache, buffers, mask_ptr, rows):
    request_meta = pl.addptr(cache.union_snapshot, NATIVE_CACHE_BYTES)
    request_union_geometry = pl.make_tensor(pl.make_ptr(pl.addptr(request_meta, NATIVE_LENGTH), pl.DT_INT32), [16, 64])
    request_request = buffers.request_row // 6
    request_member = buffers.request_row % 6
    request_high_half = request_member >= 3
    request_always = request_union_geometry[request_request, 1]
    request_lo_tiles = request_union_geometry[request_request, 2]
    request_hi_tiles = request_union_geometry[request_request, 3]
    request_private_tiles = request_union_geometry[request_request, 5 + 2 * request_member]
    request_half_tiles = request_hi_tiles if request_high_half else request_lo_tiles
    request_used_tiles = request_always + request_half_tiles + request_private_tiles
    request_union_key_tile = pl.make_tile(
        pl.TileType(shape=[1, 40960], dtype=pl.DT_UINT16, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Vec),
        addr=131072,
    )
    request_remap = pl.make_tile(
        pl.TileType(shape=[1, 2048], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=69632
    )
    request_row_mask = pl.make_tile(
        pl.TileType(shape=[1, 2048], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec), addr=73728
    )
    pl.set_validshape(request_union_key_tile, [1, request_used_tiles * 512])
    pl.load(
        request_union_key_tile,
        pl.make_tensor(pl.make_ptr(pl.addptr(cache.union_ws, NATIVE_SCORE), pl.DT_UINT16), [96, 65536]),
        [buffers.request_row, 0],
    )
    pl.load(
        request_remap,
        pl.make_tensor(pl.make_ptr(pl.addptr(cache.union_snapshot, NATIVE_REMAP_OFF), pl.DT_UINT16), [96, 2048]),
        [buffers.request_row, 0],
    )
    pl.load(buffers.request_ids, buffers.logical_view, [buffers.request_row, 0])
    pl.load(request_row_mask, pl.make_tensor(mask_ptr, [rows, 2048]), [buffers.request_row, 0])
    pl.system.bar_all()
    _native_restore_score_keys(
        buffers.request_st, request_union_key_tile, request_remap, request_row_mask, buffers.request_kt,
        buffers.request_ht,
    )
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
    pl.store(buffers.request_score_view, buffers.request_st, [buffers.request_row, 0])


def _select_request_row(buffers, cache, mask_ptr, rows, topk):
    request_st = buffers.request_st_group.current()
    request_kt = buffers.request_kt_group.current()
    request_ht = buffers.request_ht_group.current()
    request_lt = buffers.request_lt_group.current()
    request_it = buffers.request_it_group.current()
    request_nt = buffers.request_nt_group.current()
    request_tt = buffers.request_tt_group.current()
    request_gathered = buffers.request_gathered_group.current()
    request_result = buffers.request_result_group.current()
    request_span = 16384
    pl.set_validshape(request_st, [1, request_span])
    if UnionCacheMode != 0:
        _restore_union_row(
            cache,
            pl.make_tuple(
                request_row=buffers.request_row, request_ids=buffers.request_ids, logical_view=buffers.logical_view,
                request_st=request_st, request_kt=request_kt, request_ht=request_ht,
                request_score_view=buffers.request_score_view,
            ),
            mask_ptr,
            rows,
        )

    find_high_bin_and_histograms_low(
        request_lt, request_it, request_ht, request_kt, request_ht, request_nt, request_span - topk + 1,
        request_span // 256, 0,
    )

    _find_threshold(request_tt, request_lt, request_it, request_ht, request_nt, 1)
    _filter_request_keys(request_kt, request_tt, request_gathered)
    _request_ties(request_gathered, request_result)
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=2)
    request_tie_rank = pl.min(511, pl.getval(request_nt, 0))
    request_cutoff = pl.getval(request_result, request_tie_rank) & 32767
    keep_count = pl.min(16384, pl.getval(request_it, 0))
    _request_sorted_indices(request_gathered, request_result, request_cutoff, keep_count)
    _write_union_selection(request_result, buffers.request_ids, buffers.request_indices)
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=3)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=3)
    pl.store(buffers.selected_view, buffers.request_indices, [buffers.request_row, 0])
    if UnionCacheMode != 0:
        pl.system.bar_all()


def _select_requests(cand, indices, score_ptr, rows, width, union_snapshot, union_ws, mask_ptr, topk):
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    request_st_group = _ub_bf16_tiles(1, 16384, 0, 1)
    request_kt_group = _ub_uint16_tiles(1, 16384, 32768, 1)
    request_ht_group = _ub_uint32_tiles(1, 256, 65536, 1)
    request_lt_group = _ub_uint32_tiles(1, 256, 66560, 1)
    request_it_group = _ub_uint32_tiles(1, 128, 67584, 1)
    request_nt_group = _ub_uint32_tiles(1, 128, 68096, 1)
    request_tt_group = _ub_uint16_tiles(1, 128, 68608, 1)
    request_gathered_group = pl.make_tile_group(
        type=pl.TileType(shape=[1, 16384], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addrs=0x18000,
        mutex_ids=None, depth=1,
    )
    request_result_group = pl.make_tile_group(
        type=pl.TileType(shape=[1, 16384], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addrs=0x20000,
        mutex_ids=None, depth=1,
    )
    request_ids = pl.make_tile(
        pl.TileType(shape=[1, 2048], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=77824
    )
    request_indices = pl.make_tile(
        pl.TileType(shape=[1, 512], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=86016
    )
    logical_view = pl.make_tensor(pl.make_ptr(cand, pl.DT_UINT32), [96, 2048])
    selected_view = pl.make_tensor(pl.make_ptr(indices, pl.DT_UINT32), [96, 512])
    request_score_view = pl.make_tensor(score_ptr, [rows, width])
    for request_row in pl.range(pl.get_block_idx(), rows, pl.get_block_num() * pl.get_subblock_num()):
        _select_request_row(
            pl.make_tuple(
                request_st_group=request_st_group, request_kt_group=request_kt_group,
                request_ht_group=request_ht_group, request_lt_group=request_lt_group,
                request_it_group=request_it_group, request_nt_group=request_nt_group,
                request_tt_group=request_tt_group, request_gathered_group=request_gathered_group,
                request_result_group=request_result_group, request_row=request_row, request_ids=request_ids,
                logical_view=logical_view, request_score_view=request_score_view, request_indices=request_indices,
                selected_view=selected_view,
            ),
            pl.make_tuple(union_snapshot=union_snapshot, union_ws=union_ws),
            mask_ptr,
            rows,
            topk,
        )


def _select_candidate_row(buffers, shape_args, selection, row, output, pair):
    st = buffers.st_group.current()
    kt = buffers.kt_group.current()
    ht = buffers.ht_group.current()
    lt = buffers.lt_group.current()
    it = buffers.it_group.current()
    nt = buffers.nt_group.current()
    tt = buffers.tt_group.current()
    gathered = buffers.gathered_group.current()
    result = buffers.result_group.current()
    span = shape_args.width
    if shape_args.compact != 0:
        candidate_count = pl.make_tensor(selection.counts, [shape_args.rows])[row]
        if candidate_count < 0 or candidate_count > 2048:
            candidate_count = 0
        span = ((pl.max(candidate_count * 8, output.topk) + 255) // 256) * 256
    pl.set_validshape(st, [1, span])
    if pair.pair_active:
        union_score_group = _ub_uint16_tiles(1, 32768, 131072, 1)
        union_score = union_score_group.current()
        slots_group = _ub_uint16_tiles(1, 2048, 69632, 1)
        slots = slots_group.current()
        row_mask_group = _ub_uint8_tiles(1, 2048, 73728, 1)
        row_mask = row_mask_group.current()
        union_view = pl.make_tensor(pl.make_ptr(pair.pair_scores, pl.DT_UINT16), [shape_args.rows, 32768])
        n = pl.make_tensor(pair.pair_lengths, [48])[row // 2]
        pl.set_validshape(union_score, [1, (n + 31) // 32 * 256])
        pl.load(union_score, union_view, [row, 0])
        pl.load(slots, pl.make_tensor(pair.pair_slots, [shape_args.rows, 2048]), [row, 0])
        pl.load(row_mask, pl.make_tensor(selection.mask_ptr, [shape_args.rows, 2048]), [row, 0])
        _pair_restore_scores(st, union_score, slots, row_mask)
        pl.store(buffers.score_view, st, [row, 0])
    else:
        pl.load(st, buffers.score_view, [row, 0])
    _keys_and_high_histogram(st, kt, ht, span)
    find_high_bin_and_histograms_low(lt, it, ht, kt, ht, nt, span - output.topk + 1, span // 256, 0)
    _find_threshold(tt, lt, it, ht, nt, 0)
    collect_equal_indices_vf(gathered, kt, tt, 0, span // 128, 0)
    tie_rank = pl.getval(nt, 0)
    cutoff = pl.getval(gathered, tie_rank)
    _stable_select(kt, tt, result, cutoff, span, output.topk)
    _store_selection[256](
        result, pl.make_tensor(pl.addptr(output.indices, row * output.topk), [16384]),
        pl.make_tensor(pl.addptr(selection.mapping, row * 2049), [2049]), output.topk, shape_args.compact,
    )


def _select_candidates(output, shape_args, selection, pair):
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    st_group = _ub_bf16_tiles(1, 16384, 0, 1)
    kt_group = _ub_uint16_tiles(1, 16384, 32768, 1)
    ht_group = _ub_uint32_tiles(1, 256, 65536, 1)
    lt_group = _ub_uint32_tiles(1, 256, 66560, 1)
    it_group = _ub_uint32_tiles(1, 128, 67584, 1)
    nt_group = _ub_uint32_tiles(1, 128, 68096, 1)
    tt_group = _ub_uint16_tiles(1, 128, 68608, 1)
    gathered_group = _ub_uint16_tiles(1, 16384, 98304, 1)
    result_group = _ub_uint16_tiles(1, 16384, 131072, 1)
    score_view = pl.make_tensor(output.score_ptr, [shape_args.rows, shape_args.width])
    for row in pl.range(pl.get_block_idx(), shape_args.rows, pl.get_block_num() * pl.get_subblock_num()):
        _select_candidate_row(
            pl.make_tuple(
                st_group=st_group, kt_group=kt_group, ht_group=ht_group, lt_group=lt_group, it_group=it_group,
                nt_group=nt_group, tt_group=tt_group, gathered_group=gathered_group, result_group=result_group,
                score_view=score_view,
            ),
            shape_args,
            selection,
            row,
            output,
            pair,
        )


def _select_topk(pair, selection, output, shape, cache):
    if UnionCacheMode != 0 and pair.request_active:
        with pl.section_vector():
            _select_requests(
                selection.cand, output.indices, output.score_ptr, shape.rows, shape.width, cache.union_snapshot,
                cache.union_ws, selection.mask_ptr, output.topk,
            )

    else:
        with pl.section_vector():
            _select_candidates(output, shape, selection, pair)
