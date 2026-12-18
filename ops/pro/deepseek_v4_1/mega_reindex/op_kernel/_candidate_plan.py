# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Request and pair validation and per-row mask planning."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from ._union import NATIVE_BLK, NATIVE_CACHE_BYTES, NATIVE_LENGTH, NATIVE_MASK, NATIVE_TILE_MASK, _build_native_union
from ._pages import (
    _address_rows,
    _candidate_mask,
    _dense_visibility,
    _stage_visibility,
    _check_batch_candidates,
    _check_full_candidate_row,
    _empty_pair_length,
    _export_full_candidate_row,
    _export_sorted_candidate_metadata,
    _full_candidate_mask,
    _long_mask,
    _match_prior_slots,
    _plan_partial_reuse,
    _prepare_cached_pa_addresses,
    _publish_geometry,
    _select_layout,
    _validate_cached_pa_addresses,
    _validate_geometry,
    _zero_mask,
    build_union,
    export_union,
)
from ._tiles import _ub_int32_tiles, _ub_uint32_tiles, _ub_uint8_tiles

if TYPE_CHECKING:
    from ._tiling import CachePA, GroupScore, SharedCache, UnionCacheMode


def _publish_pair_mode(sizes):
    if pl.get_block_idx() == 0:
        selected = 1
        for group in pl.range(48):
            size = sizes[group]
            if size <= 2048 or size > 2752:
                selected = 0
        # Publish the scalar cache line before the MIX rendezvous.
        sizes[48] = selected
        pl.system.dcci(sizes, 48, cache_line=pl.CacheLine.SINGLE_CACHE_LINE)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _prepare_distinct_row(shape_args, selection, row, buffers, cache, limit):
    prepared = False
    cached_table = _ub_int32_tiles(1, 1024, 32768, 1)
    cached_plan = _ub_uint32_tiles(1, 2048, 0, 1)
    verdict_tile = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x9000
    )
    local_cand = buffers.cand_group.current()
    local_table = cached_table.current()
    local_plan = cached_plan.current()
    pl.load(local_cand, buffers.cand_rows, [row, 0])
    pl.load(
        local_table,
        pl.make_tensor(selection.table_ptr, [shape_args.rows // shape_args.seq, shape_args.pages]),
        [shape_args.batch, 0],
    )
    pl.system.bar_all()
    _prepare_cached_pa_addresses(
        local_cand, local_table, local_plan, pl.astype(shape_args.page_stride // 8, pl.DT_INT64),
        shape_args.pool,
    )
    _check_full_candidate_row(local_cand, local_plan, verdict_tile, pl.astype(limit // 8, pl.DT_INT64))
    pl.system.bar_all()
    if pl.getval(verdict_tile, 0) != 0:
        _export_full_candidate_row[256](
            local_cand, pl.make_tensor(pl.addptr(selection.mapping, row * 2049), [2049]),
            pl.make_tensor(pl.addptr(selection.linear_flags, row), [1]),
            pl.make_tensor(pl.addptr(selection.visible_ptr, row), [1]),
        )
        local_mask = buffers.mask_group.current()
        _full_candidate_mask(local_mask)
        pl.store(buffers.mask_rows, local_mask, [row, 0])
        if cache.use_prior == 0:
            pl.store(pl.make_tensor(cache.plan_ptr, [shape_args.rows, 2048]), local_plan, [row, 0])
        else:
            pl.load(buffers.scratch[0:1, 0:2048], buffers.cand_rows, [row, 0])
        prepared = True
    return prepared


def _plan_compact_row(shape_args, selection, row, cache, batch, scratch, cand_group, cand_rows, mask_group, mask_rows):
    prepared = _try_full_row(
        pl.make_tuple(
            pages=shape_args.pages, rows=shape_args.rows, seq=shape_args.seq, batch=batch,
            page_stride=shape_args.page_stride, pool=shape_args.pool,
        ),
        selection,
        row,
        pl.make_tuple(
            cand_rows=cand_rows, cand_group=cand_group, mask_group=mask_group, mask_rows=mask_rows,
            scratch=scratch,
        ),
        cache,
    )
    if not prepared:
        _prepare_masked_row(
            selection,
            row,
            pl.make_tuple(
                batch=batch, seq=shape_args.seq, pages=shape_args.pages, page=shape_args.page,
                rows=shape_args.rows, page_stride=shape_args.page_stride, pool=shape_args.pool,
            ),
            scratch,
            cache,
        )


def _check_request_rows(aiv, usedq, usedk, cuq, counts, cand, table_ptr, pool, pair_lengths):
    if aiv >= 24 and aiv < 56:
        half_request = aiv - 24
        batch_id = half_request // 2
        check_ids = pl.make_tile(
            pl.TileType(shape=[1, 6144], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0
        )
        check_table = pl.make_tile(
            pl.TileType(shape=[1, 1024], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=24576
        )
        check_result = pl.make_tile(
            pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=28672
        )
        seq_q = pl.make_tensor(usedq, [16])
        seq_k = pl.make_tensor(usedk, [16])
        starts = pl.make_tensor(cuq, [17])
        lengths = pl.make_tensor(counts, [96])
        success = 0
        full_batch = seq_q[batch_id] == 6 and seq_k[batch_id] == 131072
        aligned = starts[batch_id] == batch_id * 6 and starts[batch_id + 1] == batch_id * 6 + 6
        full_rows = (
            lengths[half_request * 3] == 2048
            and lengths[half_request * 3 + 1] == 2048
            and lengths[half_request * 3 + 2] == 2048
        )
        if full_batch and aligned and full_rows:
            pl.load(check_ids, pl.make_tensor(pl.make_ptr(cand, pl.DT_UINT32), [32, 6144]), [half_request, 0])
            pl.load(check_table, pl.make_tensor(table_ptr, [16, 8192]), [batch_id, 0])
            pl.system.bar_all()
            _validate_geometry[256](check_ids, check_table, check_result, pool, 6144)
            pl.system.bar_all()
            bad = 0
            for i in pl.range(8):
                bad = bad + pl.getval(check_result, i)
            if bad == 0:
                success = 1
        _publish_geometry[32](pl.make_tensor(pl.addptr(pair_lengths, half_request), [1]), success)
        pl.system.bar_all()


def _prepare_requests(usedq, usedk, cuq, counts, cand, table_ptr, pool, pair_lengths, union_snapshot):
    aiv = pl.get_block_idx()
    _check_request_rows(aiv, usedq, usedk, cuq, counts, cand, table_ptr, pool, pair_lengths)
    _build_native_union(
        pl.make_ptr(cand, pl.DT_UINT8), pl.make_ptr(counts, pl.DT_UINT8),
        pl.addptr(union_snapshot, NATIVE_CACHE_BYTES), 16, 96, 131072, NATIVE_BLK, NATIVE_MASK, NATIVE_TILE_MASK,
        NATIVE_LENGTH,
    )
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    if aiv == 0:
        _select_layout[32](
            pl.make_tensor(pair_lengths, [49]),
            pl.make_tensor(
                pl.make_ptr(pl.addptr(union_snapshot, NATIVE_CACHE_BYTES + NATIVE_LENGTH), pl.DT_INT32), [1024]
            ),
        )
        pl.system.bar_all()
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _build_valid_pair(buffers, selection, pool, pair_args):
    pl.load(
        buffers.local_candidates, pl.make_tensor(pl.make_ptr(selection.cand, pl.DT_UINT32), [48, 4096]),
        [buffers.pair, 0],
    )
    pl.load(buffers.local_table, pl.make_tensor(selection.table_ptr, [16, 8192]), [buffers.pair // 3, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
    _validate_geometry[256](buffers.local_candidates, buffers.local_table, buffers.verdict, pool, 4096)
    pl.system.bar_all()
    invalid = 0
    for lane_word in pl.range(8):
        invalid = invalid + pl.getval(buffers.verdict, lane_word)
    if invalid == 0:
        build_union(buffers.local_candidates, buffers.inv_a, buffers.inv_b, buffers.logical_ids)
        export_union[128](
            buffers.logical_ids, buffers.inv_a, buffers.inv_b, buffers.local_table,
            pl.make_tensor(pl.addptr(pair_args.pair_addresses, buffers.pair * 4096), [4096]),
            pl.make_tensor(pl.addptr(pair_args.pair_slots, buffers.pair * 4096), [2048]),
            pl.make_tensor(pl.addptr(pair_args.pair_slots, buffers.pair * 4096 + 2048), [2048]),
            pl.make_tensor(pl.addptr(pair_args.pair_lengths, buffers.pair), [1]),
        )
    else:
        _empty_pair_length[32](pl.make_tensor(pl.addptr(pair_args.pair_lengths, buffers.pair), [1]))


def _prepare_pairs(counts, usedq, usedk, cuq, pair_lengths, cand, table_ptr, pool, pair_addresses, pair_slots):
    local_candidates = pl.make_tile(
        pl.TileType(shape=[1, 4096], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0
    )
    local_table = pl.make_tile(
        pl.TileType(shape=[1, 1024], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=16384
    )
    inv_a = pl.make_tile(
        pl.TileType(shape=[1, 16384], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=20480
    )
    inv_b = pl.make_tile(
        pl.TileType(shape=[1, 16384], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=86016
    )
    logical_ids = pl.make_tile(
        pl.TileType(shape=[1, 4096], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=151552
    )
    verdict = pl.make_tile(pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=168000)
    row_count = pl.make_tensor(counts, [96])
    seq_q = pl.make_tensor(usedq, [16])
    seq_k = pl.make_tensor(usedk, [16])
    cu_q = pl.make_tensor(cuq, [17])
    sizes = pl.make_tensor(pair_lengths, [49])
    for pair in pl.range(pl.get_block_idx(), 48, pl.get_block_num() * pl.get_subblock_num()):
        batch = pair // 3
        row = pair * 2
        live = seq_k[batch]
        full_pair = row_count[row] == 2048 and row_count[row + 1] == 2048
        valid_length = seq_q[batch] == 6 and 6 <= live and live <= 131072
        aligned = cu_q[batch] == batch * 6 and cu_q[batch + 1] == (batch + 1) * 6
        if full_pair and valid_length and aligned:
            _build_valid_pair(
                pl.make_tuple(
                    local_candidates=local_candidates, pair=pair, local_table=local_table, verdict=verdict,
                    inv_a=inv_a, inv_b=inv_b, logical_ids=logical_ids,
                ),
                pl.make_tuple(cand=cand, table_ptr=table_ptr),
                pool,
                pl.make_tuple(pair_addresses=pair_addresses, pair_slots=pair_slots, pair_lengths=pair_lengths),
            )
        else:
            _empty_pair_length[32](pl.make_tensor(pl.addptr(pair_lengths, pair), [1]))
    pl.system.bar_all()
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    _publish_pair_mode(sizes)


def _try_full_row(shape_args, selection, row, buffers, cache):
    prepared = False
    if GroupScore == 1 and shape_args.pages >= 1024:
        current_count = pl.make_tensor(selection.counts, [shape_args.rows])
        used = pl.make_tensor(selection.usedq, [shape_args.rows // shape_args.seq])
        lengths = pl.make_tensor(selection.usedk, [shape_args.rows // shape_args.seq])
        offsets = pl.make_tensor(selection.cuq, [shape_args.rows // shape_args.seq + 1])
        limit = lengths[shape_args.batch] - used[shape_args.batch] + row % shape_args.seq + 1
        full = current_count[row] == 2048 and 0 < limit and lengths[shape_args.batch] <= 131072
        live_query = row % shape_args.seq < used[shape_args.batch] and used[shape_args.batch] <= shape_args.seq
        aligned = (
            offsets[shape_args.batch] == shape_args.batch * shape_args.seq
            and offsets[shape_args.batch + 1] == (shape_args.batch + 1) * shape_args.seq
        )
        if full and live_query and aligned:
            other = row ^ 1
            distinct = current_count[other] != 2048
            if not distinct:
                distinct = (
                    buffers.cand_rows[row, 0] != buffers.cand_rows[other, 0]
                    or buffers.cand_rows[row, 1024] != buffers.cand_rows[other, 1024]
                    or buffers.cand_rows[row, 2047] != buffers.cand_rows[other, 2047]
                )
            if distinct:
                prepared = _prepare_distinct_row(shape_args, selection, row, buffers, cache, limit)
    return prepared


def _prepare_address_row(cache, selection, shape_args, scratch, row):
    if GroupScore == 1 and cache.use_prior == 0:
        # Batch table rows preserve their physical pitch. Only columns used
        # by the current sequence take space in UB.
        lengths = pl.make_tensor(selection.usedk, [shape_args.rows // shape_args.seq])
        if shape_args.pages >= 1024 and lengths[shape_args.batch] <= 131072:
            table_tile = _ub_int32_tiles(1, 1024, 32768, 1)
            plan_tile = _ub_uint32_tiles(1, 2048, 0, 1)
            invalid_tile = pl.make_tile(
                pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x9000
            )
            table_row = table_tile.current()
            plan_row = plan_tile.current()
            pl.load(
                table_row,
                pl.make_tensor(selection.table_ptr, [shape_args.rows // shape_args.seq, shape_args.pages]),
                [shape_args.batch, 0],
            )
            pl.system.bar_all()
            _prepare_cached_pa_addresses(
                scratch, table_row, plan_row, pl.astype(shape_args.page_stride // 8, pl.DT_INT64), shape_args.pool
            )
            pl.system.bar_all()
            _validate_cached_pa_addresses[256](
                plan_row, pl.make_tensor(pl.addptr(selection.mask_ptr, row * 2048), [2048]),
                pl.make_tensor(pl.addptr(selection.linear_flags, row), [1]), invalid_tile,
            )
            pl.store(pl.make_tensor(cache.plan_ptr, [shape_args.rows, 2048]), plan_row, [row, 0])
            pl.system.bar_all()
        else:
            _address_rows[256](
                scratch,
                pl.make_tensor(pl.addptr(selection.table_ptr, shape_args.batch * shape_args.pages), [65544]),
                pl.make_tensor(pl.addptr(cache.plan_ptr, row * 2048), [2048]),
                pl.astype(shape_args.page_stride // 8, pl.DT_UINT32), shape_args.pool, shape_args.pages * 16,
                pl.make_tensor(pl.addptr(selection.linear_flags, row), [1]),
                pl.make_tensor(pl.addptr(selection.mask_ptr, row * 2048), [2048]),
            )


def _prepare_masked_row(selection, row, shape, scratch, cache):
    _stage_visibility[32](
        pl.make_tensor(pl.addptr(selection.cuq, shape.batch), [2]),
        pl.make_tensor(pl.addptr(selection.usedq, shape.batch), [1]),
        pl.make_tensor(pl.addptr(selection.usedk, shape.batch), [1]),
        shape.batch, shape.seq, row % shape.seq, shape.pages * shape.page, scratch,
    )
    pl.system.bar_all()
    _long_mask[256](
        pl.make_tensor(pl.addptr(selection.cand, row * 2048), [2048]),
        pl.make_tensor(pl.addptr(selection.cand, (row ^ 1) * 2048), [2048]),
        pl.make_tensor(pl.addptr(selection.counts, row), [1]),
        pl.make_tensor(pl.addptr(selection.counts, row ^ 1), [1]),
        pl.make_tensor(pl.addptr(selection.mask_ptr, row * 2048), [2048]),
        pl.make_tensor(pl.addptr(selection.visible_ptr, row), [1]),
        pl.make_tensor(pl.addptr(selection.mapping, row * 2049), [2049]), scratch,
        pl.make_tensor(pl.addptr(selection.linear_flags, row), [1]),
        shape.pages * shape.page,
    )
    _prepare_address_row(cache, selection, shape, scratch, row)


def _match_prior_row(row, buffers, cache, selection, shape_args):
    old_owner = row
    partner = row ^ 1
    old_shared = buffers.previous_map[row, 2048] != 0 and buffers.previous_map[partner, 2048] != 0
    if old_shared:
        old_owner = row - row % 2
    if SharedCache == 1 and not cache.prior_nz and buffers.previous_common[row // 6] != 0:
        old_owner = row // 6 * 6 + 4
    prior = buffers.map_group.current()
    prior_mask = pl.make_tensor(pl.addptr(cache.prior_mask_ptr, old_owner * 2048), [2048])
    partner_mask = pl.make_tensor(pl.addptr(cache.prior_mask_ptr, (old_owner ^ 1) * 2048), [2048])
    pl.load(prior, buffers.previous_map, [old_owner, 0])
    pl.system.bar_all()
    lookup = pl.make_tile(pl.TileType(shape=[1, 16384], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=0)
    # The cached table and verdict are dead by the time the prior map is loaded.
    matches = pl.make_tile(
        pl.TileType(shape=[1, 2048], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0x9000
    )
    _match_prior_slots[256](buffers.scratch, prior, prior_mask, partner_mask, old_owner, old_shared, lookup, matches)
    pl.system.bar_all()
    _plan_partial_reuse[256](
        buffers.scratch, matches, pl.make_tensor(pl.addptr(cache.plan_ptr, row * 2048), [2048]),
        pl.make_tensor(pl.addptr(selection.table_ptr, shape_args.batch * shape_args.pages), [65544]),
        shape_args.pool, pl.astype(shape_args.page_stride // 8, pl.DT_UINT32),
        pl.make_tensor(pl.addptr(selection.linear_flags, row), [1]),
        pl.make_tensor(pl.addptr(selection.mask_ptr, row * 2048), [2048]),
        pl.make_tensor(pl.addptr(cache.reused_ptr, row * 2048), [2048]),
        pl.astype(pl.make_tensor(selection.mapping, [shape_args.rows, 2049])[row, 2048] == 0, pl.DT_INT32),
    )


def _prepare_dense_row(buffers, row, shape, selection):
    cand_tile = buffers.cand_group.current()
    mask_tile = buffers.mask_group.current()
    pl.load(cand_tile, buffers.cand_rows, [row, 0])
    pl.set_validshape(mask_tile, [1, shape.width // 8])
    _zero_mask(mask_tile)
    _candidate_mask[256](
        cand_tile, pl.make_tensor(pl.addptr(selection.counts, row), [1]), mask_tile, shape.length,
    )
    _dense_visibility[32](
        pl.make_tensor(pl.addptr(selection.cuq, shape.batch), [2]),
        pl.make_tensor(pl.addptr(selection.cuk, shape.batch), [2]),
        pl.make_tensor(pl.addptr(selection.usedq, shape.batch), [1]),
        pl.make_tensor(pl.addptr(selection.usedk, shape.batch), [1]),
        pl.make_tensor(pl.addptr(selection.visible_ptr, row), [1]), shape.batch, row % shape.seq, shape.seq,
        shape.length, shape.page,
    )
    pl.store(buffers.mask_rows, mask_tile, [row, 0])


def _prepare_candidates(selection, shape_args, cache):
    cand_group = _ub_int32_tiles(1, 2048, 114688, 1)
    mask_group = _ub_uint8_tiles(1, 2048, 122880, 1)
    cand_rows = pl.make_tensor(selection.cand, [shape_args.rows, 2048])
    mask_rows = pl.make_tensor(selection.mask_ptr, [shape_args.rows, shape_args.width // 8])
    if CachePA == 1:
        previous_map = pl.make_tensor(cache.prior_map_ptr, [shape_args.rows, 2049])
        previous_common = pl.make_tensor(pl.addptr(cache.prior_flags_ptr, shape_args.rows), [16])
        map_group = _ub_int32_tiles(1, 2048, 81920, 1)
    for row in pl.range(pl.get_block_idx(), shape_args.rows, pl.get_block_num() * pl.get_subblock_num()):
        batch = row // shape_args.seq
        if shape_args.compact != 0:
            scratch = pl.make_tile(
                pl.TileType(shape=[1, 2112], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x11000
            )
            _plan_compact_row(
                shape_args, selection, row, cache, batch, scratch, cand_group, cand_rows, mask_group, mask_rows
            )
            if CachePA == 1 and cache.use_prior != 0:
                _match_prior_row(
                    row,
                    pl.make_tuple(
                        previous_map=previous_map, previous_common=previous_common, map_group=map_group, scratch=scratch
                    ),
                    cache,
                    selection,
                    pl.make_tuple(
                        batch=batch, pages=shape_args.pages, pool=shape_args.pool,
                        page_stride=shape_args.page_stride, rows=shape_args.rows,
                    ),
                )
        else:
            _prepare_dense_row(
                pl.make_tuple(cand_group=cand_group, mask_group=mask_group, cand_rows=cand_rows, mask_rows=mask_rows),
                row,
                pl.make_tuple(
                    width=shape_args.width, batch=batch, seq=shape_args.seq, length=shape_args.length,
                    page=shape_args.page,
                ),
                selection,
            )


def _check_shared_batch(linear_flags, rows, cand, counts, usedq, usedk, cuq, pages, page):
    common = pl.make_tensor(pl.addptr(linear_flags, rows), [16])
    batch_scratch = pl.make_tile(
        pl.TileType(shape=[1, 16], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x11000
    )
    for batch in pl.range(pl.get_block_idx(), rows // 6, pl.get_block_num() * pl.get_subblock_num()):
        _check_batch_candidates[256](
            pl.make_tensor(pl.addptr(cand, batch * 6 * 2048), [6 * 2048]),
            pl.make_tensor(pl.addptr(counts, batch * 6), [6]), pl.make_tensor(usedq, [16]),
            pl.make_tensor(usedk, [16]), pl.make_tensor(pl.addptr(cuq, batch), [2]), batch_scratch, common, batch,
            pages * page,
        )


def _export_row_metadata(rows, cand, usedq, usedk, linear_flags, mapping, mask_ptr, visible_ptr):
    for row in pl.range(pl.get_block_idx(), rows, pl.get_block_num() * pl.get_subblock_num()):
        batch = row // 6
        _export_sorted_candidate_metadata[256](
            pl.make_tensor(pl.addptr(cand, row * 2048), [2048]), pl.make_tensor(pl.addptr(usedq, batch), [1]),
            pl.make_tensor(pl.addptr(usedk, batch), [1]), pl.make_tensor(pl.addptr(linear_flags, row), [1]),
            pl.make_tensor(pl.addptr(mapping, row * 2049), [2049]),
            pl.make_tensor(pl.addptr(mask_ptr, row * 2048), [2048]),
            pl.make_tensor(pl.addptr(visible_ptr, row), [1]), row % 6,
        )


def _schedule_union(usedq, usedk, cuq, counts, cand, table_ptr, pool, pair_lengths, union_snapshot):
    if UnionCacheMode == 1:
        with pl.section_vector():
            _prepare_requests(usedq, usedk, cuq, counts, cand, table_ptr, pool, pair_lengths, union_snapshot)
        with pl.section_cube():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _schedule_pairs(reuse_pa, selection, pair, pool):
    if reuse_pa == 0:
        with pl.section_vector():
            _prepare_pairs(
                selection.counts, selection.usedq, selection.usedk, selection.cuq, pair.pair_lengths,
                selection.cand, selection.table_ptr, pool, pair.pair_addresses, pair.pair_slots,
            )
        with pl.section_cube():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _build_masks(pair, cache, selection, shape):
    fallback_layout = not pair.request_active and not pair.pair_active
    need_gather = fallback_layout and (CachePA == 0 or cache.reuse_pa == 0)
    if need_gather:
        _prepare_candidates(selection, shape, cache)
    grouped_pages = shape.compact != 0 and shape.page == 128 and shape.rows == 96
    if need_gather and grouped_pages and shape.seq == 6:
        _check_shared_batch(
            selection.linear_flags, shape.rows, selection.cand, selection.counts, selection.usedq, selection.usedk,
            selection.cuq, shape.pages, shape.page,
        )
    if (pair.pair_active or pair.request_active) and cache.reuse_pa == 0:
        _export_row_metadata(
            shape.rows, selection.cand, selection.usedq, selection.usedk, selection.linear_flags, selection.mapping,
            selection.mask_ptr, selection.visible_ptr,
        )
    return need_gather
