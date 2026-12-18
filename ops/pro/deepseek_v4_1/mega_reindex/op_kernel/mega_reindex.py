# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public tensor contract and launch adapter for the native PyPTO-Pro MIX kernel."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import pypto_pro.language as pl
import torch
import torch_npu

from ._tiling import _ReindexTiling
from ._stream import _reduce_short_rows, _score_stream_cube, _stream_panel
from ._candidate_plan import _build_masks, _schedule_pairs, _schedule_union
from ._gather import _gather_keys
from ._query import _normalize_rows, _prepare_union_scores, _project_queries, _rotate_pack, _score_requests
from ._selection import _select_topk
from ._union import NATIVE_CACHE_BYTES, NATIVE_REMAP_BYTES, NATIVE_REMAP_OFF, _native_layout
from ._projection import _head_projection, _project_a, _quant_fp8, _quantize_input_vf
from ._score import (
    _clear_compact_tail,
    _compact_tile_count,
    _dot_compute_resident_query,
    _dot_consume,
    _dot_consume_masked,
    _dot_heads,
    _dot_produce,
)
from ._pages import _encode_prior_copy_lengths
from ._tiles import (
    _acc_fp32_tiles,
    _l0a_fp4_tiles,
    _l0a_scale_tiles,
    _l0b_fp4_tiles,
    _l0b_scale_tiles,
    _l1_fp4_tiles,
    _l1_scale_nn_tiles,
    _l1_scale_zz_tiles,
    _ub_bf16_tiles,
    _ub_uint32_tiles,
    _ub_uint8_tiles,
)

if TYPE_CHECKING:
    from ._tiling import CachePA, GroupScore, PairUnion, ProjectionRows, ShortKV, UnionCacheMode


def _quantize_activation(x, xq, xs, rows):
    input_group = _ub_bf16_tiles(1, 1024, 98304, 1)
    payload_group = _ub_uint8_tiles(1, 1024, 100352, 1)
    scale_group = _ub_uint8_tiles(1, 32, 101376, 1)
    exponent_words = pl.make_tile(
        pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x18D00
    )
    input_view = pl.make_tensor(x, [rows * 5, 1024])
    payload_view = pl.make_tensor(xq, [rows * 5, 1024])
    scale_view = pl.make_tensor(xs, [rows * 5, 32])
    for tile in pl.range(pl.get_block_idx(), rows * 5, pl.get_block_num() * pl.get_subblock_num()):
        data = input_group.current()
        payload = payload_group.current()
        scales = scale_group.current()
        pl.load(data, input_view, [tile, 0])
        _quantize_input_vf(data, payload, exponent_words, scales)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=2)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=2)
        if pl.getval(exponent_words, 63) >= 2139095040:
            _quant_fp8[256](data, payload, scales)
        pl.store(payload_view, payload, [tile, 0])
        pl.store(scale_view, scales, [tile, 0])
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _start_first_projection(buffers, rows):
    if UnionCacheMode == 1:
        with pl.section_vector():
            _quantize_activation(buffers.x, buffers.xq, buffers.xs, rows)

        with pl.section_cube():
            _head_projection(buffers.x_bf, buffers.ww, buffers.raw, rows)
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
            _project_a(buffers.a, buffers.wqa, buffers.sa, buffers.swa, buffers.qa, rows, 5120, 1280)


def _plan_active_layout(records, storage, pool):
    request_active = False
    _schedule_union(
        records.usedq, records.usedk, records.cuq, records.counts, records.cand, storage.table_ptr, pool,
        records.pair_lengths, storage.union_snapshot,
    )
    if UnionCacheMode != 0:
        selected_layout = pl.make_tensor(records.pair_lengths, [49])
        pl.system.dcci(selected_layout, 48, cache_line=pl.CacheLine.SINGLE_CACHE_LINE)
        request_active = selected_layout[48] == 2
    pair_active = False
    if PairUnion == 1:
        _schedule_pairs(
            storage.reuse_pa,
            pl.make_tuple(
                counts=records.counts, usedq=records.usedq, usedk=records.usedk, cuq=records.cuq, cand=records.cand,
                table_ptr=storage.table_ptr,
            ),
            records,
            pool,
        )
        active_flag = pl.make_tensor(records.pair_lengths, [49])
        pl.system.dcci(active_flag, 48, cache_line=pl.CacheLine.SINGLE_CACHE_LINE)
        pair_active = active_flag[48] == 1
    prior_nz = False
    old_is_request = False
    if CachePA == 1 and storage.use_prior == 2:
        old_layout = pl.make_tensor(records.pair_lengths, [49])
        pl.system.dcci(old_layout, 48, cache_line=pl.CacheLine.SINGLE_CACHE_LINE)
        prior_nz = old_layout[48] != 0
        old_is_request = old_layout[48] == 2
    return request_active, pair_active, prior_nz, old_is_request


def _prepare_candidate_keys(buffers, records, storage, extent):
    need_gather = _build_masks(
        pl.make_tuple(request_active=buffers.request_active, pair_active=records.pair_active),
        storage,
        pl.make_tuple(
            cand=records.cand, mask_ptr=storage.mask_ptr, counts=records.counts, usedq=records.usedq,
            usedk=records.usedk, cuq=records.cuq, table_ptr=storage.table_ptr, mapping=records.mapping,
            linear_flags=records.linear_flags, visible_ptr=storage.visible_ptr, cuk=records.cuk,
        ),
        extent,
    )
    if UnionCacheMode != 1:
        _quantize_activation(buffers.x, buffers.xq, buffers.xs, extent.rows)

    if UnionCacheMode == 1 and not buffers.request_active:
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    _gather_keys(
        records,
        pl.make_tuple(
            reuse_pa=storage.reuse_pa, prior_nz=storage.prior_nz, use_prior=storage.use_prior,
            prior_key_ptr=storage.prior_key_ptr, prior_scale_ptr=storage.prior_scale_ptr, plan_ptr=storage.plan_ptr,
            reused_ptr=storage.reused_ptr, old_is_request=buffers.old_is_request,
            union_snapshot=storage.union_snapshot,
        ),
        storage,
        pl.make_tuple(
            packed=buffers.packed, table_ptr=storage.table_ptr, usedk=records.usedk,
            linear_flags=records.linear_flags, counts=records.counts, mapping=records.mapping,
            mask_ptr=storage.mask_ptr,
        ),
        need_gather,
        extent,
    )
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _prepare_vector_inputs(buffers, records, storage, extent, weights):
    _prepare_candidate_keys(buffers, records, storage, extent)
    _normalize_rows(
        extent.rows, storage.raw_ptr, weights, buffers.scale, buffers.gamma, storage.qr_ptr, buffers.rq, buffers.qa,
        buffers.eps, buffers.rs,
    )
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    _prepare_union_scores(buffers.request_active, storage.union_snapshot, extent.rows, storage.table_ptr, records.cand)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    _rotate_pack(storage.proj_ptr, extent.rows, buffers.rope, buffers.q, buffers.qs)
    if UnionCacheMode != 2 or not buffers.request_active:
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _prepare_cube_inputs(buffers, rows, reuse_pa):
    _project_queries(buffers, rows, buffers.request_active, reuse_pa)


def _clear_score_tails(score_ptr, rows, width, count_view):
    clear_group = _ub_bf16_tiles(1, 2048, 118784, 1)
    clear = clear_group.current()
    _clear_compact_tail(clear)
    clear_view = pl.make_tensor(score_ptr, [rows, width])
    for task in pl.range(pl.get_block_idx(), rows * (width // 2048), pl.get_block_num() * pl.get_subblock_num()):
        row = task // (width // 2048)
        col = task % (width // 2048) * 2048
        begin = pl.max(col, _compact_tile_count(count_view[row]) * 256)
        size = col + 2048 - begin
        if size > 0:
            pl.set_validshape(clear, [1, size])
            pl.store(clear_view, clear, [row, begin])


def _all_batches_shared(pair_active, shared_batches):
    all_common = False
    if GroupScore == 1 and not pair_active:
        all_common = True
        for batch_check in pl.range(16):
            if shared_batches[batch_check] == 0:
                all_common = False
    return all_common


def _produce_pair_tile(buffers, length, matrix, slot_id, key_ptr):
    _dot_compute_resident_query(
        buffers.col,
        buffers.row,
        length,
        pl.make_tuple(key=matrix.keys, ks=matrix.key_scales),
        pl.make_tuple(
            query_l0=matrix.query_l0, query_scale_l0=matrix.query_scale_l0, bx=matrix.compact_keys,
            bsx=matrix.compact_key_scales, lb=matrix.compact_right, pb=matrix.compact_right_scale,
            acc=matrix.compact_acc,
        ),
        matrix.compact_dots,
        pl.make_tuple(slot_id=slot_id, key_slot=slot_id),
        True,
        key_ptr,
        True,
    )


def _consume_pair_tile(vrow, col, pair_scores, compact_dots, wt, block_mask, compact_scores, slot_id):
    _dot_consume_masked(
        vrow, col, 32768, pair_scores,
        pl.make_tuple(shared=compact_dots, wt=wt, block_mask=block_mask, result_group=compact_scores), slot_id,
        True, True,
    )


def _score_pair_slice(matrix, buffers, state, length, key_ptr, pair_scores, slot_id):
    with pl.section_cube():
        left = matrix.ax.current()
        a_scale = matrix.asx.current()
        query_l0 = matrix.la.current()
        query_scale_l0 = matrix.pa.current()
        pl.load(left, matrix.query, [buffers.row * 32, 0])
        pl.load(a_scale, matrix.query_scales, [buffers.row * 32, 0, 0], order=[0, 1])
        pl.move(query_l0, left)
        pl.move(query_scale_l0, a_scale)
    with pl.section_vector():
        vrow = buffers.row + pl.get_subblock_idx()
        wt = state.score_weight_group.current()
        block_mask = state.score_mask_group.current()
        pl.load(wt, pl.make_tensor(pl.addptr(state.weights, vrow * 32), [1, 32]), [0, 0])
    for tile in pl.range(buffers.start, buffers.stop):
        col = tile * 256
        with pl.section_cube():
            _produce_pair_tile(
                pl.make_tuple(col=col, row=buffers.row),
                length,
                pl.make_tuple(
                    keys=matrix.keys, key_scales=matrix.key_scales, query_l0=query_l0,
                    query_scale_l0=query_scale_l0, compact_keys=matrix.compact_keys,
                    compact_key_scales=matrix.compact_key_scales, compact_right=matrix.compact_right,
                    compact_right_scale=matrix.compact_right_scale, compact_acc=matrix.compact_acc,
                    compact_dots=matrix.compact_dots,
                ),
                slot_id,
                key_ptr,
            )
        with pl.section_vector():
            _consume_pair_tile(
                vrow, col, pair_scores, matrix.compact_dots, wt, block_mask, matrix.compact_scores, slot_id
            )
        slot_id = 1 - slot_id
    return slot_id


def _score_pair_union(records, state, matrix, length, key_ptr, slot_id):
    union_lengths = pl.make_tensor(records.pair_lengths, [48])
    # Use actual panel counts to give each core a contiguous interval.
    total = 0
    for pair_i in pl.range(48):
        total = total + (union_lengths[pair_i] + 31) // 32
    first = state.core * total // pl.get_block_num()
    last = (state.core + 1) * total // pl.get_block_num()
    cursor = 0
    for pair in pl.range(48):
        row = pair * 2
        count = (union_lengths[pair] + 31) // 32
        start = pl.max(0, first - cursor)
        stop = pl.min(count, last - cursor)
        cursor = cursor + count
        if start < stop:
            slot_id = _score_pair_slice(
                matrix, pl.make_tuple(row=row, start=start, stop=stop), state, length, key_ptr, records.pair_scores,
                slot_id,
            )


def _choose_key_slot(row, tile, reuse, first_tiles, slot_id, keep_keys):
    key_row = row
    local_tile = tile
    if not reuse and tile >= first_tiles:
        key_row = row + 1
        local_tile = tile - first_tiles
    k_row = key_row
    k_slot = slot_id
    load_key = True
    if keep_keys:
        k_row = row // 6 * 6 + 4
        k_slot = slot_id
        if pl.get_block_num() == 32:
            k_slot = tile // 32
        load_key = pl.get_block_num() != 32 or row % 6 == 0
    col = local_tile * 256
    return key_row, k_row, k_slot, load_key, col


def _produce_shared_tile(buffers, matrix, length, slot_id, key_ptr):
    _dot_compute_resident_query(
        buffers.col,
        matrix.k_row,
        length,
        pl.make_tuple(key=matrix.keys, ks=matrix.key_scales),
        pl.make_tuple(
            query_l0=matrix.query_l0, query_scale_l0=matrix.query_scale_l0, bx=matrix.compact_keys,
            bsx=matrix.compact_key_scales, lb=matrix.compact_right, pb=matrix.compact_right_scale,
            acc=matrix.compact_acc,
        ),
        matrix.compact_dots,
        pl.make_tuple(slot_id=slot_id, key_slot=matrix.k_slot),
        buffers.load_key,
        key_ptr,
        False,
    )


def _consume_shared_tile(buffers, state, matrix, width, score_ptr):
    active = buffers.reuse or state.vrow == matrix.key_row
    _dot_consume_masked(
        state.vrow,
        buffers.col,
        width,
        score_ptr,
        pl.make_tuple(
            shared=matrix.compact_dots, wt=buffers.wt, block_mask=buffers.block_mask, result_group=matrix.compact_scores
        ),
        state.slot_id,
        active,
        state.keep_keys,
    )


def _load_shared_query(ax, asx, la, pa, start, tile_count, query, row, query_scales):
    left = ax.current()
    a_scale = asx.current()
    query_l0 = la.current()
    query_scale_l0 = pa.current()
    if start < tile_count:
        pl.load(left, query, [row * 32, 0])
        pl.load(a_scale, query_scales, [row * 32, 0, 0], order=[0, 1])
        # The pair's queries stay resident while its K tiles change.
        pl.move(query_l0, left)
        pl.move(query_scale_l0, a_scale)
    return query_l0, query_scale_l0


def _load_shared_weights(
    row, score_weight_group, score_mask_group, start, tile_count, weights, mask_ptr, width, keep_keys
):
    vrow = row + pl.get_subblock_idx()
    wt = score_weight_group.current()
    block_mask = score_mask_group.current()
    if start < tile_count:
        weight_row = pl.make_tensor(pl.addptr(weights, vrow * 32), [1, 32])
        mask_row = pl.make_tensor(pl.addptr(mask_ptr, vrow * (width // 8)), [1, 2048])
        pl.load(wt, weight_row, [0, 0])
        if not keep_keys:
            pl.load(block_mask, mask_row, [0, 0])
        pl.system.bar_all()
    return vrow, wt, block_mask


def _score_shared_row(records, row, state, matrix, storage, extent, prefix, slot_id):
    first_tiles = _compact_tile_count(records.count_view[row])
    second_tiles = _compact_tile_count(records.count_view[row + 1])
    reuse = records.maps[row, 2048] != 0 and records.maps[row + 1, 2048] != 0
    tile_count = first_tiles + second_tiles
    if reuse:
        tile_count = first_tiles
    start = (state.core + pl.get_block_num() - prefix) % pl.get_block_num()
    with pl.section_cube():
        query_l0, query_scale_l0 = _load_shared_query(
            matrix.ax, matrix.asx, matrix.la, matrix.pa, start, tile_count, matrix.query, row, matrix.query_scales
        )
    keep_keys = False
    if GroupScore == 1:
        keep_keys = reuse and records.shared_batches[row // 6] != 0
    with pl.section_vector():
        vrow, wt, block_mask = _load_shared_weights(
            row, state.score_weight_group, state.score_mask_group, start, tile_count, state.weights,
            storage.mask_ptr, extent.width, keep_keys,
        )
    for tile in pl.range(start, tile_count, pl.get_block_num()):
        key_row, k_row, k_slot, load_key, col = _choose_key_slot(row, tile, reuse, first_tiles, slot_id, keep_keys)
        with pl.section_cube():
            _produce_shared_tile(
                pl.make_tuple(col=col, load_key=load_key),
                pl.make_tuple(
                    k_row=k_row, keys=matrix.keys, key_scales=matrix.key_scales, query_l0=query_l0,
                    query_scale_l0=query_scale_l0, compact_keys=matrix.compact_keys,
                    compact_key_scales=matrix.compact_key_scales, compact_right=matrix.compact_right,
                    compact_right_scale=matrix.compact_right_scale, compact_acc=matrix.compact_acc,
                    compact_dots=matrix.compact_dots, k_slot=k_slot,
                ),
                extent.length,
                slot_id,
                storage.key_ptr,
            )
        with pl.section_vector():
            _consume_shared_tile(
                pl.make_tuple(reuse=reuse, col=col, wt=wt, block_mask=block_mask),
                pl.make_tuple(vrow=vrow, slot_id=slot_id, keep_keys=keep_keys),
                pl.make_tuple(key_row=key_row, compact_dots=matrix.compact_dots, compact_scores=matrix.compact_scores),
                extent.width, storage.score_ptr,
            )
        slot_id = 1 - slot_id
    prefix = (prefix + tile_count) % pl.get_block_num()
    return prefix, slot_id


def _score_shared_pairs(extent, records, state, matrix, storage, slot_id):
    prefix = 0
    for row in pl.range(0, extent.rows, 2):
        prefix, slot_id = _score_shared_row(records, row, state, matrix, storage, extent, prefix, slot_id)


def _select_source_row(single, maps, shared_batches):
    src_row = single
    even = single - single % 2
    if maps[even, 2048] != 0 and maps[even + 1, 2048] != 0:
        src_row = even
        if GroupScore == 1 and shared_batches[single // 6] != 0:
            src_row = single // 6 * 6 + 4
    return src_row, even


def _load_row_query(wide_ax, wide_asx, wide_la, wide_pa, query, single, query_scales):
    lq = wide_ax.current()
    ls = wide_asx.current()
    q0 = wide_la.current()
    s0 = wide_pa.current()
    pl.load(lq, query, [single * 32, 0])
    pl.load(ls, query_scales, [single * 32, 0, 0], order=[0, 1])
    pl.move(q0, lq)
    pl.move(s0, ls)
    return q0, s0


def _load_row_weights(score_weight_group, score_mask_group, weights, single, mask_ptr):
    wt = score_weight_group.current()
    block_mask = score_mask_group.current()
    pl.load(wt, pl.make_tensor(pl.addptr(weights, single * 32), [1, 32]), [0, 0])
    pl.load(block_mask, pl.make_tensor(pl.addptr(mask_ptr, single * 2048), [1, 2048]), [0, 0])
    pl.system.bar_all()
    return wt, block_mask


def _stream_enabled(reuse_pa, prior_nz, pipe_flags, single, maps, even):
    stream_k = False
    if GroupScore == 1:
        stream_k = (
            reuse_pa == 0
            and not prior_nz
            and pipe_flags[single] >= 2
            and (maps[even, 2048] == 0 or maps[even + 1, 2048] == 0)
        )
    return stream_k


def _prepare_stream(stream_k, addr_tile, pipe_plan, single, use_prior):
    if stream_k:
        pl.load(addr_tile, pipe_plan, [single, 0])
        pl.system.bar_all()
        if CachePA == 1 and use_prior != 0:
            _encode_prior_copy_lengths(addr_tile)
            pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=2)
            pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=2)


def _publish_stream_panel(
    tick, pipe_raw, use_prior, addr_tile, packed, prior_key_ptr, prior_scale_ptr, pipe_data, single, pipe_scales
):
    _stream_panel(
        tick, pipe_raw, use_prior, addr_tile, packed, prior_key_ptr, prior_scale_ptr, pipe_data, single,
        pipe_scales,
    )
    if tick % 2 == 0:
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=7)
    else:
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=8)


def _consume_stream_panel(
    tick, ntiles, single, width, score_ptr, compact_dots, wt, block_mask, compact_scores, vector_slot
):
    tile = tick - 1
    col = tile * 512
    active_tile = tile * 2 + pl.get_subblock_idx() < ntiles
    _dot_consume_masked(
        single, col + pl.get_subblock_idx() * 256, width, score_ptr,
        pl.make_tuple(shared=compact_dots, wt=wt, block_mask=block_mask, result_group=compact_scores), vector_slot,
        active_tile, False,
    )
    vector_slot = 1 - vector_slot
    return vector_slot


def _issue_stream_cube(state, buffers, matrix, length, reuse_pa):
    _score_stream_cube(
        pl.make_tuple(
            slot_id=state.slot_id, start=buffers.start, stop=buffers.stop, stream_k=state.stream_k,
            src_row=buffers.src_row, q0=buffers.q0, s0=buffers.s0, wide_keys=matrix.wide_keys,
            wide_key_scales=matrix.wide_key_scales, wide_right=matrix.wide_right,
            wide_right_scale=matrix.wide_right_scale, wide_acc=matrix.wide_acc, compact_dots=matrix.compact_dots,
        ),
        length,
        matrix,
        reuse_pa,
    )


def _stream_vector(state, buffers, storage, width, matrix):
    vector_slot = state.slot_id
    for tick in pl.range(buffers.start, buffers.stop + 1):
        if GroupScore == 1 and state.stream_k and tick < buffers.stop:
            _publish_stream_panel(
                tick, buffers.pipe_raw, storage.use_prior, buffers.addr_tile, buffers.packed, storage.prior_key_ptr,
                storage.prior_scale_ptr, buffers.pipe_data, buffers.single, buffers.pipe_scales,
            )
        if tick > buffers.start:
            vector_slot = _consume_stream_panel(
                tick, buffers.ntiles, buffers.single, width, storage.score_ptr, matrix.compact_dots, buffers.wt,
                buffers.block_mask, matrix.compact_scores, vector_slot,
            )


def _score_independent_row(records, buffers, matrix, state, storage, extent, slot_id):
    ntiles = _compact_tile_count(records.count_view[buffers.single])
    start = pl.max(0, buffers.begin_panel - buffers.single * 32)
    stop = pl.min((ntiles + 1) // 2, buffers.end_panel - buffers.single * 32)
    src_row, even = _select_source_row(buffers.single, records.maps, records.shared_batches)
    with pl.section_cube():
        q0, s0 = _load_row_query(
            matrix.wide_ax, matrix.wide_asx, matrix.wide_la, matrix.wide_pa, matrix.query, buffers.single,
            matrix.query_scales,
        )
    with pl.section_vector():
        wt, block_mask = _load_row_weights(
            state.score_weight_group, state.score_mask_group, state.weights, buffers.single, storage.mask_ptr
        )
    stream_k = _stream_enabled(
        storage.reuse_pa, storage.prior_nz, buffers.pipe_flags, buffers.single, records.maps, even
    )
    with pl.section_vector():
        addr_tile = buffers.pipe_addresses.current()
        if GroupScore == 1:
            _prepare_stream(stream_k, addr_tile, buffers.pipe_plan, buffers.single, storage.use_prior)
    # Cube consumes the compact panels in its own loop.
    with pl.section_cube():
        _issue_stream_cube(
            pl.make_tuple(slot_id=slot_id, stream_k=stream_k),
            pl.make_tuple(start=start, stop=stop, src_row=src_row, q0=q0, s0=s0), matrix, extent.length,
            storage.reuse_pa,
        )
    with pl.section_vector():
        _stream_vector(
            pl.make_tuple(slot_id=slot_id, stream_k=stream_k),
            pl.make_tuple(
                start=start, stop=stop, pipe_raw=buffers.pipe_raw, addr_tile=addr_tile, packed=buffers.packed,
                pipe_data=buffers.pipe_data, single=buffers.single, pipe_scales=buffers.pipe_scales, ntiles=ntiles,
                wt=wt, block_mask=block_mask,
            ),
            storage,
            extent.width,
            matrix,
        )
    slot_id = (slot_id + pl.max(0, stop - start)) % 2
    return slot_id


def _score_independent_rows(records, extent, storage, state, packed, matrix, slot_id):
    pipe_flags = pl.make_tensor(records.linear_flags, [extent.rows])
    pipe_data = pl.make_tensor(storage.key_ptr, [extent.rows * 2048, 512])
    pipe_scales = pl.make_tensor(storage.ks_ptr, [extent.rows * 2048, 32])
    pipe_plan = pl.make_tensor(storage.plan_ptr, [extent.rows, 2048])
    pipe_addresses = _ub_uint32_tiles(1, 2048, 16384, 1)
    pipe_raw = pl.make_tile_group(
        type=pl.TileType(shape=[32, 544], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
        addrs=[0x9800, 0xFC00], depth=2, mutex_ids=None,
    )
    # Keep a contiguous interval of panels on each core.
    begin_panel = state.core * (extent.rows * 32) // pl.get_block_num()
    end_panel = (state.core + 1) * (extent.rows * 32) // pl.get_block_num()
    for single in pl.range(begin_panel // 32, (end_panel + 31) // 32):
        slot_id = _score_independent_row(
            records,
            pl.make_tuple(
                single=single, begin_panel=begin_panel, end_panel=end_panel, pipe_flags=pipe_flags,
                pipe_addresses=pipe_addresses, pipe_plan=pipe_plan, pipe_raw=pipe_raw, packed=packed,
                pipe_data=pipe_data, pipe_scales=pipe_scales,
            ),
            matrix,
            state,
            storage,
            extent,
            slot_id,
        )


def _dispatch_compact_scores(records, state, matrix, extent, storage, buffers):
    if records.pair_active:
        _score_pair_union(records, state, matrix, extent.length, storage.key_ptr, state.slot_id)
    elif buffers.all_common:
        _score_shared_pairs(extent, records, state, matrix, storage, state.slot_id)
    else:
        _score_independent_rows(records, extent, storage, state, buffers.packed, matrix, state.slot_id)


def _make_compact_dots():
    compact_dots = pl.make_tile_group(
        type=pl.TileType(shape=[32, 256], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec, layout=pl.ND),
        addrs=0x28000, depth=2, mutex_ids="auto", fwd_ids=[0, 1], bwd_ids=[2, 3],
    )
    return compact_dots


def _compact_scores(records, extent, storage, state, matrix, packed):
    count_view = pl.make_tensor(records.counts, [extent.rows])
    maps = pl.make_tensor(records.mapping, [extent.rows, 2049])
    wide_ax = _l1_fp4_tiles(32, 128, 176128, 1)
    wide_asx = _l1_scale_zz_tiles(32, 4, 180224, 1)
    wide_la = _l0a_fp4_tiles(32, 128, 0, 1)
    wide_pa = _l0a_scale_tiles(32, 4, 0, 1)
    wide_keys = _l1_fp4_tiles(512, 128, 98304, 2)
    wide_key_scales = _l1_scale_nn_tiles(4, 512, 163840, 2)
    wide_right = _l0b_fp4_tiles(128, 512, 0, 2)
    wide_right_scale = _l0b_scale_tiles(4, 512, [0, 2048], 2)
    wide_acc = _acc_fp32_tiles(32, 512, 0, 2)
    compact_keys = _l1_fp4_tiles(256, 128, 16384, 2)
    compact_key_scales = _l1_scale_nn_tiles(4, 256, 53248, 2)
    compact_right = _l0b_fp4_tiles(128, 256, [0, 32768], 2)
    compact_right_scale = _l0b_scale_tiles(4, 256, [0, 2048], 2)
    compact_acc = _acc_fp32_tiles(64, 256, 0, 2)
    compact_dots = _make_compact_dots()
    compact_scores = _ub_bf16_tiles(1, 256, 114816, 2)
    score_mask_group = _ub_uint8_tiles(1, 2048, 115968, 1)
    with pl.section_vector():
        _clear_score_tails(storage.score_ptr, extent.rows, extent.width, count_view)
    shared_batches = pl.make_tensor(pl.addptr(records.linear_flags, extent.rows), [16])

    all_common = _all_batches_shared(records.pair_active, shared_batches)

    _dispatch_compact_scores(
        pl.make_tuple(
            pair_active=records.pair_active, pair_lengths=records.pair_lengths, pair_scores=records.pair_scores,
            count_view=count_view, maps=maps, shared_batches=shared_batches, linear_flags=records.linear_flags,
        ),
        pl.make_tuple(
            core=state.core, score_weight_group=state.score_weight_group, score_mask_group=score_mask_group,
            weights=state.weights, slot_id=state.slot_id,
        ),
        pl.make_tuple(
            ax=matrix.ax, asx=matrix.asx, la=matrix.la, pa=matrix.pa, query=matrix.query,
            query_scales=matrix.query_scales, keys=matrix.keys, key_scales=matrix.key_scales,
            compact_keys=compact_keys, compact_key_scales=compact_key_scales, compact_right=compact_right,
            compact_right_scale=compact_right_scale, compact_acc=compact_acc, compact_dots=compact_dots,
            compact_scores=compact_scores, wide_ax=wide_ax, wide_asx=wide_asx, wide_la=wide_la, wide_pa=wide_pa,
            wide_keys=wide_keys, wide_key_scales=wide_key_scales, wide_right=wide_right,
            wide_right_scale=wide_right_scale, wide_acc=wide_acc,
        ),
        extent,
        storage,
        pl.make_tuple(all_common=all_common, packed=packed),
    )


def _score_dense_pairs(state, extent, matrix, storage, slot_id):
    for tile in pl.range(state.core, (extent.rows // 2) * (extent.width // 128), pl.get_block_num()):
        row_pair = tile // (extent.width // 128)
        row = row_pair * 2
        col = tile % (extent.width // 128) * 128
        with pl.section_cube():
            _dot_produce(
                row,
                col,
                row // extent.seq,
                extent.length,
                pl.make_tuple(
                    query=matrix.query, query_scales=matrix.query_scales, key=matrix.keys, ks=matrix.key_scales
                ),
                matrix,
                matrix,
                state.shared,
                slot_id,
            )
        with pl.section_vector():
            vrow = row + pl.get_subblock_idx()
            _dot_consume(
                vrow,
                col,
                pl.make_tuple(width=extent.width, mstride=extent.width // 8, compact=extent.compact),
                pl.make_tuple(
                    weights=state.weights, score_ptr=storage.score_ptr, mask_ptr=storage.mask_ptr,
                    visible_ptr=storage.visible_ptr,
                ),
                pl.make_tuple(
                    shared=state.shared, weight_group=state.score_weight_group, result_group=state.score_out_group
                ),
                slot_id,
                True,
            )
        slot_id = 1 - slot_id


def _score_aligned_pairs(extent, state, matrix, storage, records, packed):
    with pl.section_cube():
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=3)
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=5)
    slot_id = 0
    if ShortKV == 1 or extent.compact == 0:
        _score_dense_pairs(state, extent, matrix, storage, slot_id)
    else:
        _compact_scores(
            records,
            extent,
            storage,
            pl.make_tuple(
                core=state.core, score_weight_group=state.score_weight_group, weights=state.weights, slot_id=slot_id
            ),
            matrix,
            packed,
        )
    with pl.section_cube():
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=3)
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=5)
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _left_right_inputs():
    if ShortKV == 1:
        ax = _l1_fp4_tiles(64, 128, 0, 1)
        bx = _l1_fp4_tiles(128, 128, 16384, 1)
        asx = _l1_scale_zz_tiles(64, 4, 49152, 1)
        bsx = _l1_scale_nn_tiles(4, 128, 53248, 1)
    else:
        ax = _l1_fp4_tiles(64, 128, 0, 1)
        bx = _l1_fp4_tiles(128, 128, 16384, 2)
        asx = _l1_scale_zz_tiles(64, 4, 49152, 1)
        bsx = _l1_scale_nn_tiles(4, 128, 53248, 2)
    return ax, bx, asx, bsx


def _dot_accumulators():
    if ShortKV == 1:
        la = _l0a_fp4_tiles(64, 128, 0, 1)
        lb = _l0b_fp4_tiles(128, 128, 0, 1)
        pa = _l0a_scale_tiles(64, 4, 0, 1)
        pb = _l0b_scale_tiles(4, 128, 0, 1)
        acc = _acc_fp32_tiles(64, 128, 0, 1)
    else:
        la = _l0a_fp4_tiles(64, 128, 0, 1)
        lb = _l0b_fp4_tiles(128, 128, [0, 32768] if ProjectionRows == 96 else 0, 2)
        pa = _l0a_scale_tiles(64, 4, 0, 1)
        pb = _l0b_scale_tiles(4, 128, [0, 2048] if ProjectionRows == 96 else [0, 512], 2)
        acc = _acc_fp32_tiles(64, 128, 0, 2)
    return la, lb, pa, pb, acc


def _score_unaligned(matrix, dots, counts, extent, storage, weights):
    with pl.section_cube():
        _dot_heads(
            matrix.query,
            matrix.query_scales,
            matrix.keys,
            matrix.key_scales,
            dots,
            pl.make_tensor(counts, [extent.rows]),
            pl.make_tuple(
                rows=extent.rows, seq=matrix.key_seq, length=extent.length, width=extent.width, compact=extent.compact
            ),
        )
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        _reduce_short_rows(
            storage.dots_ptr, extent.rows, extent.width, weights, counts, storage.score_ptr, storage.mask_ptr,
            extent.length, extent.compact, storage.visible_ptr,
        )


def _score_fallback(buffers, extent, storage, weights, records):
    query = pl.make_tensor(
        pl.make_ptr(buffers.q, pl.DT_FP4E2M1), [extent.rows * 32, 128], [128, 1], dtype=pl.DT_FP4E2M1
    )
    query_scales = pl.make_tensor(pl.make_ptr(buffers.qs, pl.DT_FP8E8M0), [extent.rows * 32, 2, 2])
    key_seq = extent.seq
    if extent.compact != 0:
        key_seq = 1
    keys = pl.make_tensor(
        pl.make_ptr(storage.key_ptr, pl.DT_FP4E2M1), [(extent.rows // key_seq) * extent.length, 128], [128, 1],
        dtype=pl.DT_FP4E2M1,
    )
    key_scales = pl.make_tensor(
        pl.make_ptr(storage.ks_ptr, pl.DT_FP8E8M0), [(extent.rows // key_seq) * extent.length, 2, 2]
    )
    dots = pl.make_tensor(storage.dots_ptr, [extent.rows * extent.width // 128 * 32, 128])
    ax, bx, asx, bsx = _left_right_inputs()
    la, lb, pa, pb, acc = _dot_accumulators()
    shared = pl.make_tile_group(
        type=pl.TileType(shape=[32, 128], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec, layout=pl.ND),
        addrs=0x14000, depth=2, mutex_ids="auto", fwd_ids=[0, 1], bwd_ids=[2, 3],
    )
    score_weight_group = _ub_bf16_tiles(1, 32, 114688, 1)
    score_out_group = _ub_bf16_tiles(1, 128, 114816, 2)
    core = pl.get_block_idx() // pl.get_subblock_num()
    if extent.seq % 2 == 0 and extent.length == extent.width:
        _score_aligned_pairs(
            extent,
            pl.make_tuple(
                core=core, shared=shared, weights=weights, score_weight_group=score_weight_group,
                score_out_group=score_out_group,
            ),
            pl.make_tuple(
                query=query, query_scales=query_scales, keys=keys, key_scales=key_scales, ax=ax, bx=bx, asx=asx,
                bsx=bsx, la=la, lb=lb, pa=pa, pb=pb, acc=acc,
            ),
            storage,
            records,
            buffers.packed,
        )
    else:
        _score_unaligned(
            pl.make_tuple(query=query, query_scales=query_scales, keys=keys, key_scales=key_scales, key_seq=key_seq),
            dots, records.counts, extent, storage, weights,
        )


def _finish_selection(buffers, records, storage, extent):
    _select_topk(
        pl.make_tuple(
            request_active=buffers.request_active, pair_active=records.pair_active, pair_scores=records.pair_scores,
            pair_lengths=records.pair_lengths, pair_slots=records.pair_slots,
        ),
        pl.make_tuple(cand=records.cand, mask_ptr=storage.mask_ptr, counts=records.counts, mapping=records.mapping),
        pl.make_tuple(indices=buffers.indices, score_ptr=storage.score_ptr, topk=buffers.topk),
        extent,
        storage,
    )


def _prepare_reindex(buffers, extent, records, storage, weights):
    _start_first_projection(buffers, extent.rows)

    request_active, pair_active, prior_nz, old_is_request = _plan_active_layout(records, storage, extent.pool)
    with pl.section_vector():
        _prepare_vector_inputs(
            pl.make_tuple(
                request_active=request_active, x=buffers.x, xq=buffers.xq, xs=buffers.xs,
                old_is_request=old_is_request, packed=buffers.packed, scale=buffers.scale, gamma=buffers.gamma,
                rq=buffers.rq, qa=buffers.qa, eps=buffers.eps, rs=buffers.rs, rope=buffers.rope, q=buffers.q,
                qs=buffers.qs,
            ),
            pl.make_tuple(
                pair_active=pair_active, cand=records.cand, counts=records.counts, usedq=records.usedq,
                usedk=records.usedk, cuq=records.cuq, mapping=records.mapping, linear_flags=records.linear_flags,
                cuk=records.cuk, pair_addresses=records.pair_addresses, pair_lengths=records.pair_lengths,
                pair_slots=records.pair_slots,
            ),
            pl.make_tuple(
                reuse_pa=storage.reuse_pa, prior_map_ptr=storage.prior_map_ptr,
                prior_flags_ptr=storage.prior_flags_ptr, use_prior=storage.use_prior, plan_ptr=storage.plan_ptr,
                prior_nz=prior_nz, prior_mask_ptr=storage.prior_mask_ptr, reused_ptr=storage.reused_ptr,
                mask_ptr=storage.mask_ptr, table_ptr=storage.table_ptr, visible_ptr=storage.visible_ptr,
                prior_key_ptr=storage.prior_key_ptr, prior_scale_ptr=storage.prior_scale_ptr,
                union_snapshot=storage.union_snapshot, key_ptr=storage.key_ptr, ks_ptr=storage.ks_ptr,
                raw_ptr=storage.raw_ptr, qr_ptr=storage.qr_ptr, proj_ptr=storage.proj_ptr,
            ),
            extent,
            weights,
        )
    with pl.section_cube():
        _prepare_cube_inputs(
            pl.make_tuple(
                a=buffers.a, wqa=buffers.wqa, sa=buffers.sa, swa=buffers.swa, qa=buffers.qa, x_bf=buffers.x_bf,
                ww=buffers.ww, raw=buffers.raw, rq8=buffers.rq8, wqb=buffers.wqb, rs8=buffers.rs8, swb=buffers.swb,
                projected=buffers.projected, request_active=request_active,
            ),
            extent.rows,
            storage.reuse_pa,
        )
    return request_active, pair_active, prior_nz


class _AddressList(NamedTuple):
    """The list descriptor stores addresses only; aliases reuse one slot."""
    linear_flags: torch.Tensor
    x: torch.Tensor
    xq: torch.Tensor
    xs: torch.Tensor
    a: torch.Tensor
    sa: torch.Tensor
    swa: torch.Tensor
    qa: torch.Tensor
    gamma: torch.Tensor
    qr_ptr: torch.Tensor
    rq: torch.Tensor
    rs: torch.Tensor
    rq8: torch.Tensor
    rs8: torch.Tensor
    swb: torch.Tensor
    projected: torch.Tensor
    rope: torch.Tensor
    q: torch.Tensor
    qs: torch.Tensor
    raw: torch.Tensor
    weights: torch.Tensor
    key_ptr: torch.Tensor
    ks_ptr: torch.Tensor
    dots_ptr: torch.Tensor
    mask_ptr: torch.Tensor
    visible_ptr: torch.Tensor
    score_ptr: torch.Tensor
    cand: torch.Tensor
    counts: torch.Tensor
    cuq: torch.Tensor
    cuk: torch.Tensor
    usedq: torch.Tensor
    usedk: torch.Tensor
    indices: torch.Tensor
    mapping: torch.Tensor
    packed: torch.Tensor
    table_ptr: torch.Tensor
    prior_key_ptr: torch.Tensor
    prior_scale_ptr: torch.Tensor
    prior_map_ptr: torch.Tensor
    prior_mask_ptr: torch.Tensor
    reused_ptr: torch.Tensor
    plan_ptr: torch.Tensor
    prior_flags_ptr: torch.Tensor
    pair_addresses: torch.Tensor
    pair_slots: torch.Tensor
    pair_lengths: torch.Tensor
    pair_scores: torch.Tensor
    union_snapshot: torch.Tensor
    union_ws: torch.Tensor


_SLOT = {name: index for index, name in enumerate(_AddressList._fields)}


def _records_views(desc):
    usedq = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["usedq"]), pl.DT_INT32)
    usedk = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["usedk"]), pl.DT_INT32)
    cuq = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["cuq"]), pl.DT_INT32)
    counts = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["counts"]), pl.DT_INT32)
    cand = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["cand"]), pl.DT_INT32)
    pair_lengths = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["pair_lengths"]), pl.DT_INT32)
    pair_addresses = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["pair_addresses"]), pl.DT_INT32)
    pair_slots = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["pair_slots"]), pl.DT_UINT16)
    mapping = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["mapping"]), pl.DT_INT32)
    linear_flags = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["linear_flags"]), pl.DT_INT32)
    cuk = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["cuk"]), pl.DT_INT32)
    pair_scores = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["pair_scores"]), pl.DT_BF16)
    indices = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["indices"]), pl.DT_INT32)
    return pl.make_tuple(
        usedq=usedq, usedk=usedk, cuq=cuq, counts=counts, cand=cand, pair_lengths=pair_lengths,
        pair_addresses=pair_addresses, pair_slots=pair_slots, mapping=mapping, linear_flags=linear_flags,
        cuk=cuk, pair_scores=pair_scores, indices=indices,
    )


def _storage_views(desc, reuse_pa, use_prior):
    table_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["table_ptr"]), pl.DT_INT32)
    union_snapshot = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["union_snapshot"]), pl.DT_UINT8)
    prior_map_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["prior_map_ptr"]), pl.DT_INT32)
    prior_flags_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["prior_flags_ptr"]), pl.DT_INT32)
    plan_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["plan_ptr"]), pl.DT_UINT32)
    prior_mask_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["prior_mask_ptr"]), pl.DT_UINT8)
    reused_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["reused_ptr"]), pl.DT_UINT8)
    mask_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["mask_ptr"]), pl.DT_UINT8)
    visible_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["visible_ptr"]), pl.DT_INT32)
    prior_key_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["prior_key_ptr"]), pl.DT_UINT8)
    prior_scale_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["prior_scale_ptr"]), pl.DT_UINT8)
    key_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["key_ptr"]), pl.DT_UINT8)
    ks_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["ks_ptr"]), pl.DT_UINT8)
    raw_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["raw"]), pl.DT_FP32)
    qr_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["qr_ptr"]), pl.DT_BF16)
    proj_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["projected"]), pl.DT_BF16)
    union_ws = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["union_ws"]), pl.DT_UINT8)
    dots_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["dots_ptr"]), pl.DT_BF16)
    score_ptr = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["score_ptr"]), pl.DT_BF16)
    return pl.make_tuple(
        table_ptr=table_ptr, union_snapshot=union_snapshot, reuse_pa=reuse_pa, use_prior=use_prior,
        prior_map_ptr=prior_map_ptr, prior_flags_ptr=prior_flags_ptr, plan_ptr=plan_ptr,
        prior_mask_ptr=prior_mask_ptr, reused_ptr=reused_ptr, mask_ptr=mask_ptr, visible_ptr=visible_ptr,
        prior_key_ptr=prior_key_ptr, prior_scale_ptr=prior_scale_ptr, key_ptr=key_ptr, ks_ptr=ks_ptr,
        raw_ptr=raw_ptr, qr_ptr=qr_ptr, proj_ptr=proj_ptr, union_ws=union_ws, dots_ptr=dots_ptr,
        score_ptr=score_ptr,
    )


def _extent_views(geometry, page_stride):
    length = pl.astype(geometry[0], pl.DT_INT32)
    width = pl.astype(geometry[1], pl.DT_INT32)
    seq = pl.astype(geometry[2], pl.DT_INT32)
    compact = pl.astype(geometry[3], pl.DT_INT32)
    topk = pl.astype(geometry[4], pl.DT_INT32)
    page = pl.astype(geometry[5], pl.DT_INT32)
    pages = pl.astype(geometry[6], pl.DT_INT32)
    pool = pl.astype(geometry[7], pl.DT_INT32)
    rows = pl.astype(geometry[8], pl.DT_INT32)
    gather_aligned = pl.astype(geometry[9], pl.DT_INT32)
    return pl.make_tuple(
        rows=rows, pool=pool, width=width, seq=seq, compact=compact, pages=pages, page_stride=page_stride,
        page=page, length=length, gather_aligned=gather_aligned, topk=topk,
    )


def _run_reindex(projection, extent, records, storage, weights):
    request_active, pair_active, prior_nz = _prepare_reindex(projection, extent, records, storage, weights)
    if UnionCacheMode != 0 and request_active:
        _score_requests(
            projection.q, projection.packed, weights, projection.qs, records.usedk, storage.table_ptr,
            storage.union_snapshot, storage.union_ws,
        )
    else:
        _score_fallback(
            pl.make_tuple(q=projection.q, qs=projection.qs, packed=projection.packed),
            pl.make_tuple(
                rows=extent.rows, seq=extent.seq, compact=extent.compact, length=extent.length, width=extent.width
            ),
            pl.make_tuple(
                key_ptr=storage.key_ptr, ks_ptr=storage.ks_ptr, dots_ptr=storage.dots_ptr,
                score_ptr=storage.score_ptr, mask_ptr=storage.mask_ptr, visible_ptr=storage.visible_ptr,
                plan_ptr=storage.plan_ptr, reuse_pa=storage.reuse_pa, prior_nz=prior_nz,
                use_prior=storage.use_prior, prior_key_ptr=storage.prior_key_ptr,
                prior_scale_ptr=storage.prior_scale_ptr,
            ),
            weights,
            pl.make_tuple(
                counts=records.counts, mapping=records.mapping, linear_flags=records.linear_flags,
                pair_active=pair_active, pair_lengths=records.pair_lengths,
                pair_scores=records.pair_scores,
            ),
        )
    _finish_selection(
        pl.make_tuple(request_active=request_active, indices=records.indices, topk=extent.topk),
        pl.make_tuple(
            pair_active=pair_active, pair_scores=records.pair_scores, pair_lengths=records.pair_lengths,
            pair_slots=records.pair_slots, cand=records.cand, counts=records.counts,
            mapping=records.mapping,
        ),
        pl.make_tuple(
            mask_ptr=storage.mask_ptr, score_ptr=storage.score_ptr, union_snapshot=storage.union_snapshot,
            union_ws=storage.union_ws,
        ),
        pl.make_tuple(rows=extent.rows, width=extent.width, compact=extent.compact),
    )


@pl.jit(arch="3510", auto_mutex=True, tiling_key=_ReindexTiling)
def mega_reindex_kernel(
    desc: pl.Ptr[pl.DT_INT64],
    geometry: pl.Tensor[[10], pl.DT_INT32],
    wqa: pl.Tensor[[5120, 1280], pl.DT_FP8E4M3FN, pl.NZ],
    wqb: pl.Tensor[[4096, 1280], pl.DT_FP8E4M3FN, pl.NZ],
    ww: pl.Tensor[[32, 5120], pl.DT_BF16, pl.NZ],
    scale: pl.DT_FP32,
    eps: pl.DT_FP32,
    page_stride: pl.DT_INT64,
    reuse_pa: pl.DT_INT64,
    use_prior: pl.DT_INT64,
):
    extent = _extent_views(geometry, page_stride)
    rows = extent.rows
    weights = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["weights"]), pl.DT_BF16)
    x = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["x"]), pl.DT_BF16)
    xq = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["xq"]), pl.DT_UINT8)
    xs = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["xs"]), pl.DT_UINT8)
    x_bf = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["x"]), [rows, 5120], dtype=pl.DT_BF16)
    raw = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["raw"]), [rows, 32], dtype=pl.DT_FP32)
    a = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["a"]), [rows, 5120], dtype=pl.DT_FP8E4M3FN)
    sa = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["sa"]), [rows, 80, 2], dtype=pl.DT_FP8E8M0)
    swa = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["swa"]), [80, 1280, 2], dtype=pl.DT_FP8E8M0)
    qa = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["qa"]), [rows, 1280], dtype=pl.DT_BF16)
    packed = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["packed"]), pl.DT_UINT8)
    gamma = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["gamma"]), pl.DT_BF16)
    rq = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["rq"]), pl.DT_UINT8)
    rs = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["rs"]), pl.DT_UINT8)
    rope = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["rope"]), pl.DT_FP32)
    q = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["q"]), pl.DT_UINT8)
    qs = pl.make_ptr(pl.dynamic_input_ptr(desc, _SLOT["qs"]), pl.DT_UINT8)
    rq8 = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["rq8"]), [rows, 1280], dtype=pl.DT_FP8E4M3FN)
    rs8 = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["rs8"]), [rows, 20, 2], dtype=pl.DT_FP8E8M0)
    swb = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["swb"]), [4096, 20, 2], dtype=pl.DT_FP8E8M0)
    projected = pl.make_tensor(pl.dynamic_input_ptr(desc, _SLOT["projected"]), [rows, 4096], dtype=pl.DT_BF16)
    records = _records_views(desc)
    storage = _storage_views(desc, reuse_pa, use_prior)
    _run_reindex(
        pl.make_tuple(
            x=x, xq=xq, xs=xs, x_bf=x_bf, ww=ww, raw=raw, a=a, wqa=wqa, sa=sa, swa=swa, qa=qa,
            packed=packed, scale=scale, gamma=gamma, rq=rq, eps=eps, rs=rs, rope=rope, q=q, qs=qs,
            rq8=rq8, wqb=wqb, rs8=rs8, swb=swb, projected=projected,
        ),
        extent,
        records,
        storage,
        weights,
    )


HIDDEN_SIZE = 5120
Q_LORA_RANK = 1280
NUM_HEADS = 32
HEAD_DIM = 128
QUERY_DIM = NUM_HEADS * HEAD_DIM
PACKED_HEAD_DIM = HEAD_DIM // 2
# MX scale layout: two group-32 E8M0 bytes per pair.
MX_GROUP_SIZE = 32
MX_SCALE_PAIR = 2
MX_PAIR_ELEMENTS = MX_GROUP_SIZE * MX_SCALE_PAIR
INPUT_SCALE_PAIRS = HIDDEN_SIZE // MX_PAIR_ELEMENTS
QUERY_SCALE_PAIRS = Q_LORA_RANK // MX_PAIR_ELEMENTS
HEAD_SCALE_GROUPS = HEAD_DIM // MX_GROUP_SIZE
# Scheduling and supported-size limits.
PROJECTION_CORE_WEIGHTS = (27, 5)
VECTOR_SUBBLOCKS = 2
INPUT_QUANT_TILE = 1024
SIMT_THREADS = 256
SCORE_TILE_TOKENS = 256
TOPK_ALIGNMENT = 64
MAX_KV_LENGTH = 16384
# Candidate blocks and PA cache storage.
CANDIDATE_BLOCK_SIZE = 8
CANDIDATE_CAPACITY = 2048
PA_KEY_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * PACKED_HEAD_DIM
PA_SCALE_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * HEAD_SCALE_GROUPS
PA_RECORD_BYTES = PA_KEY_BLOCK_BYTES + PA_SCALE_BLOCK_BYTES
PA_PAGE_ALIGNMENT = 16
MAX_PA_PAGE_SIZE = 1024
FRACTAL_NZ = 29
INT32_BYTES = torch.iinfo(torch.int32).bits // 8
BF16_NEG_INF_BITS = 0xFF80
SCALE_DTYPE = torch.float8_e8m0fnu
SCALE_DTYPES = (SCALE_DTYPE, torch.uint8)


def check(tensor, name, shape, dtype, device):
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name}: expected {tuple(shape)}, got {tuple(tensor.shape)}")
    if tensor.dtype not in (dtype if isinstance(dtype, tuple) else (dtype,)):
        raise TypeError(f"{name}: expected {dtype}, got {tensor.dtype}")
    if tensor.device != device or device.type != "npu":
        raise ValueError(f"{name}: all tensors must be on the same NPU")
    if not tensor.is_contiguous():
        raise ValueError(f"{name}: contiguous storage required")


def check_nz(tensor, name):
    if torch_npu.get_npu_format(tensor) != FRACTAL_NZ:
        raise ValueError(f"{name}: preprocessed FRACTAL_NZ (format 29) required")


def signature(args):
    return tuple(
        ("tensor", tuple(x.shape), x.dtype, tuple(x.stride())) if isinstance(x, torch.Tensor) else ("int64",)
        for x in args
    )


class FrontWorkspace:
    """Caller-owned storage; reuse on one stream, separately per concurrent call."""

    def __init__(self, rows, device):
        if not isinstance(rows, int) or rows < 1:
            raise ValueError("T must be positive")
        self.rows, self.device = rows, torch.device(device)

        def alloc(shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device=device)

        self.xq = alloc((rows, HIDDEN_SIZE), torch.uint8)
        self.xs = alloc((rows, INPUT_SCALE_PAIRS, 2), torch.uint8)
        self.qa = alloc((rows, Q_LORA_RANK))
        self.qr = alloc((rows, Q_LORA_RANK))
        self.rq = alloc((rows, Q_LORA_RANK), torch.uint8)
        self.rs = alloc((rows, QUERY_SCALE_PAIRS, 2), torch.uint8)
        self.w = alloc((rows, NUM_HEADS))
        self.w_raw = alloc((rows, NUM_HEADS), torch.float32)
        self.bias = alloc((0,), torch.float32)


def prepare_weight_nz(ww):
    """Convert unscaled NPU BF16 WW[32,5120] to FRACTAL_NZ (format 29).

    Logical shape and values are preserved. Run once at weight load time;
    already-prepared NZ weights can be passed directly to indexer_front.
    """
    if tuple(ww.shape) != (NUM_HEADS, HIDDEN_SIZE) or ww.dtype != torch.bfloat16:
        raise ValueError("ww must be BF16 [32,5120]")
    if ww.device.type != "npu":
        raise ValueError("ww must be on NPU")
    return torch_npu.npu_format_cast(ww.contiguous(), FRACTAL_NZ)


def prepare_wqa_nz(weight_nk, scale_ngp):
    """ND WQA[N,K]/scale[N,K/64,2] -> NZ WQA[K,N]/ND scale[K/64,N,2]."""
    if tuple(weight_nk.shape) != (Q_LORA_RANK, HIDDEN_SIZE) or tuple(scale_ngp.shape) != (
        Q_LORA_RANK, INPUT_SCALE_PAIRS, 2,
    ):
        raise ValueError("expected WQA [1280,5120] and scale [1280,80,2]")
    # Keep FP8 dtype during format conversion; byte-typed NZ roundtrips in
    # this torch_npu build do not reliably preserve arbitrary bit patterns.
    weight_kn = weight_nk.view(torch.float8_e4m3fn).transpose(0, 1).contiguous()
    return (
        torch_npu.npu_format_cast(weight_kn, FRACTAL_NZ),
        scale_ngp.view(torch.uint8).transpose(0, 1).contiguous().view(SCALE_DTYPE),
    )


def prepare_wqb_nz(weight_nk, scale_ngp):
    """ND WQB[N,K] -> NZ WQB[N,K]; ND scale[N,K/64,2] stays unchanged."""
    if tuple(weight_nk.shape) != (QUERY_DIM, Q_LORA_RANK) or tuple(scale_ngp.shape) != (
        QUERY_DIM, QUERY_SCALE_PAIRS, 2,
    ):
        raise ValueError("expected WQB [4096,1280] and scale [4096,20,2]")
    return (
        torch_npu.npu_format_cast(weight_nk.view(torch.float8_e4m3fn).contiguous(), FRACTAL_NZ),
        scale_ngp.view(torch.uint8).contiguous().view(SCALE_DTYPE),
    )


@dataclass(frozen=True)
class _PACacheSnapshot:
    revision: int
    stream: object
    tensors: tuple[torch.Tensor, ...]
    versions: tuple[int | None, ...]
    shared: bool
    # Includes the device layout word written with the current PA snapshot.
    pair_buffers: tuple[torch.Tensor, ...] | None

    def matches(self, revision, stream, tensors, versions):
        return (
            self.revision == revision
            and self.stream == stream
            and all(old is new for old, new in zip(self.tensors, tensors))
            and self.versions == versions
        )


class MegaReindexTailWorkspace:
    """Workspace with logical kv_s and candidate-bounded storage_kv_s for long PA."""

    def __init__(self, rows, kv_s, device, *, topk=512):
        self.rows, self.kv_s, self.topk = rows, kv_s, topk
        self.device = torch.device(device)
        # Long PA addresses logical KV through the candidate table; only the
        # bounded candidate set needs score/mask storage. Keep kv_s unchanged.
        self.storage_kv_s = min(kv_s, MAX_KV_LENGTH)
        self.padded = (self.storage_kv_s + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS

        def alloc(shape, dtype):
            return torch.empty(shape, device=device, dtype=dtype)

        self.q = alloc((rows, NUM_HEADS, PACKED_HEAD_DIM), torch.uint8)
        self.q_scale = alloc((rows, NUM_HEADS, HEAD_SCALE_GROUPS // MX_SCALE_PAIR, MX_SCALE_PAIR), torch.uint8)
        self.score = alloc((rows, self.padded), torch.bfloat16)
        self.indices = alloc((rows, topk), torch.int32)
        self.bias = alloc((0,), torch.float32)
        self.block_mask = alloc((rows, self.padded // CANDIDATE_BLOCK_SIZE), torch.uint8)
        self.visible_lengths = alloc((rows,), torch.int32)
        self._pa_cache = None
        self._pa_signature = None
        self._device_args = {}
        self._graph_args = {}
        self._request_buffer = None
        self.pa_key = self.pa_scale = self.pa_cuk = self.pa_map = None
        self.pa_reused = self.pa_plan = None
        self._scratch_signature = None
        self._linear_flags = self._projected = self._dots = None
        self._pair_buffers = self._union_ws = self._addresses = None

    @property
    def snapshot(self):
        return self._pa_cache

    @property
    def page_signature(self):
        return self._pa_signature

    @property
    def linear_flags(self):
        return self._linear_flags

    def set_snapshot(self, snapshot):
        self._pa_cache = snapshot

    def prepare_pages(self, batch, length, long_pa):
        sig = (batch, length, long_pa)
        if self._pa_signature == sig:
            return
        backing_batch = self.rows if long_pa else batch
        if long_pa and (batch, backing_batch, length) == (16, 96, 16384):
            self._request_buffer = torch.empty(
                NATIVE_REMAP_OFF + NATIVE_REMAP_BYTES, dtype=torch.uint8, device=self.device
            )
            end = backing_batch * length * PACKED_HEAD_DIM
            self.pa_key = self._request_buffer[:end].view(-1, 1, PACKED_HEAD_DIM)
            self.pa_scale = self._request_buffer[end:NATIVE_CACHE_BYTES].view(-1, 1, 2, 2)
        else:
            self._request_buffer = None
            self.pa_key = torch.empty(
                (backing_batch * length, 1, PACKED_HEAD_DIM), dtype=torch.uint8, device=self.device
            )
            self.pa_scale = torch.empty((backing_batch * length, 1, 2, 2), dtype=torch.uint8, device=self.device)
        self.pa_cuk = torch.tensor([i * length for i in range(batch + 1)], dtype=torch.int32, device=self.device)
        self.pa_map = (
            torch.empty((self.rows, CANDIDATE_CAPACITY + 1), dtype=torch.int32, device=self.device)
            if long_pa
            else self.visible_lengths
        )
        self._pa_signature = sig

    def prior_buffers(self, prior, revision, stream, packed, table, versions):
        cached = prior.snapshot
        if cached is None or not cached.shared:
            return None, None
        if cached.revision != revision or cached.stream != stream:
            return None, None
        if prior.rows != self.rows or prior.page_signature != self._pa_signature:
            return None, None
        if cached.tensors[0] is not packed or cached.tensors[1] is not table or cached.versions[:2] != versions[:2]:
            return None, None
        buffers = (prior.pa_key, prior.pa_scale, prior.pa_map, prior.block_mask)
        positions = (8, 9, 7, 10)
        if any(old is not cached.tensors[i] for old, i in zip(buffers, positions)):
            return None, None
        if _versions(buffers) != tuple(cached.versions[i] for i in positions):
            return None, None
        if self.pa_plan is None:
            self.pa_reused = torch.empty_like(self.block_mask)
            self.pa_plan = torch.empty_like(self.block_mask, dtype=torch.int32)
        return (*buffers, self.pa_reused, self.pa_plan, prior.linear_flags), cached.pair_buffers

    def prepare_scratch(self, batch, length, width):
        scratch_key = (batch, self.rows, width, length)
        if self._scratch_signature != scratch_key:
            self._linear_flags = torch.empty((self.rows + batch,), dtype=torch.int32, device=self.device)
            self._projected = torch.empty((self.rows, 4096), dtype=torch.bfloat16, device=self.device)
            self._dots = self._projected
            if self.rows // batch % 2 or length != width:
                self._dots = torch.empty((self.rows, width // 128, 32, 128), dtype=torch.bfloat16, device=self.device)
            self._scratch_signature = scratch_key
        return self._linear_flags, self._projected, self._dots

    def pair_storage(self):
        if self._pair_buffers is None:
            self._pair_buffers = (
                torch.empty((48, 4096), dtype=torch.int32, device=self.device),
                torch.empty((96, 2048), dtype=torch.uint16, device=self.device),
                torch.empty((49,), dtype=torch.int32, device=self.device),
                torch.empty((96, 32768), dtype=torch.bfloat16, device=self.device),
            )
        return self._pair_buffers

    def request_storage(self):
        # A request snapshot needs two views of one allocation, including the metadata.
        buffer = self._request_buffer
        if buffer is None or self.pa_key.data_ptr() != buffer.data_ptr():
            return None
        if self.pa_scale.data_ptr() != buffer.data_ptr() + self.pa_key.numel():
            return None
        if self._union_ws is None:
            self._union_ws = torch.empty(_native_layout["total_bytes"], dtype=torch.uint8, device=self.device)
        return buffer, self._union_ws

    def gather_addresses(self):
        if self._addresses is None:
            self._addresses = torch.empty_like(self.block_mask, dtype=torch.int32)
        return self._addresses

    def launch_arguments(self, tensors, geometry):
        addresses = tuple(t.data_ptr() for t in tensors)
        cache_key = (torch.npu.current_stream(), addresses, geometry)
        if torch.npu.is_current_stream_capturing():
            return self._capture_arguments(cache_key, addresses, geometry)
        cache = self._device_args
        if cache_key not in cache:
            if len(cache) >= 16:
                cache.pop(next(iter(cache)))
            desc, shape = _host_arguments(addresses, geometry)
            cache[cache_key] = (
                desc.to(self.device, non_blocking=True), shape.to(self.device, non_blocking=True),
                desc, shape,
            )
        return cache[cache_key][:2]

    def _capture_arguments(self, cache_key, addresses, geometry):
        # Graphs must survive ordinary descriptor evictions and replay in any order.
        graphs = self._graph_args
        if cache_key not in graphs:
            warm = self._device_args.get(cache_key)
            if warm is not None:
                graphs[cache_key] = warm[:2], None
            else:
                host = _host_arguments(addresses, geometry)
                device = tuple(torch.empty_like(t, device=self.device) for t in host)
                graphs[cache_key] = device, host
        device, host = graphs[cache_key]
        if host is not None:
            # A previous capture may not have replayed its copies yet.
            for target, source in zip(device, host):
                target.copy_(source, non_blocking=True)
        return device


def _versions(tensors):
    # Inference tensors have no PyTorch version counter. Their caller supplies a revision.
    return tuple(None if t.is_inference() else getattr(t, "_version") for t in tensors)


def _valid_topk(topk, length):
    if not isinstance(topk, int) or topk < TOPK_ALIGNMENT:
        return False
    return topk % TOPK_ALIGNMENT == 0 and topk <= length <= MAX_KV_LENGTH


def prepare_front(
    x,
    wqa,
    descale_wqa,
    ww,
    norm_weight,
    *,
    softmax_scale=1 / 64,
    norm_eps=1e-20,
    workspace=None,
):
    """Validate front tensors and return (kernel_arguments, workspace).

    x[T,5120] and norm_weight[1280] are BF16. WQA[5120,1280] is FP8
    E4M3 or its byte view in FRACTAL_NZ [5120,1280]; descale_wqa[80,1280,2]
    is ND paired E8M0 bytes, ordered by K-group, output channel, scale pair.
    ww[32,5120] is unscaled BF16 FRACTAL_NZ. weights are
    BF16((FP32(x) @ FP32(ww).T) * softmax_scale).
    No CPU/numeric fallback. attn_norm is outside this operator.
    """
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError("x must be [T,5120], T>0")
    t, dev = x.shape[0], x.device
    check(x, "x", (t, HIDDEN_SIZE), torch.bfloat16, dev)
    check(wqa, "wqa", (HIDDEN_SIZE, Q_LORA_RANK), (torch.uint8, torch.int8, torch.float8_e4m3fn), dev)
    check_nz(wqa, "wqa")
    check(descale_wqa, "descale_wqa", (INPUT_SCALE_PAIRS, Q_LORA_RANK, 2), SCALE_DTYPES, dev)
    check(ww, "ww", (NUM_HEADS, HIDDEN_SIZE), torch.bfloat16, dev)
    check_nz(ww, "ww")
    check(norm_weight, "norm_weight", (Q_LORA_RANK,), torch.bfloat16, dev)
    if not math.isfinite(norm_eps) or norm_eps <= 0:
        raise ValueError("norm_eps must be finite and positive")
    if not math.isfinite(softmax_scale):
        raise ValueError("softmax_scale must be finite")
    ws = workspace if workspace is not None else FrontWorkspace(t, dev)
    if ws.rows != t or ws.device != dev:
        raise ValueError("workspace T/device mismatch")
    args = (
        x, ww, ws.w_raw, ws.xq.flatten(), ws.xs.flatten(), ws.xq.view(torch.int8), ws.xs.view(SCALE_DTYPE),
        wqa.view(torch.int8), descale_wqa.view(SCALE_DTYPE), ws.qa, ws.bias, norm_weight, ws.qr.flatten(),
        ws.rq.flatten(), ws.rs.flatten(), ws.w,
    )
    return args, ws


def _tail_shape(qr, key, seqused_q, topk):
    if qr.ndim != 2 or key.ndim != 3 or seqused_q.ndim != 1:
        raise ValueError("qr [T,1280], key [B*kv_s,1,64], seqused_q [B] required")
    t, b = qr.shape[0], seqused_q.numel()
    if b < 1 or key.shape[0] % b:
        raise ValueError("key.shape[0] must equal B*kv_s")
    length = key.shape[0] // b
    if t < 1 or t % b or (t // b) % 2:
        raise ValueError("T must be B*S with positive even S for the paired-token score template")
    if not _valid_topk(topk, length):
        raise ValueError("require 64-aligned topk, 64<=topk<=kv_s<=16384")
    return t, b, length


def _check_workspace(ws, t, length, topk, dev):
    storage_length = getattr(ws, "storage_kv_s", ws.kv_s)
    if (ws.rows, storage_length, ws.topk, ws.device) != (t, length, topk, dev):
        raise ValueError(
            "workspace T/storage_kv_s/topk/device mismatch: "
            f"got {(ws.rows, storage_length, ws.topk, ws.device)}, "
            f"expected {(t, length, topk, dev)}"
        )
    padded = (length + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS
    if ws.padded != padded:
        raise ValueError("workspace padded capacity mismatch; recreate the workspace")
    check(ws.score, "workspace.score", (t, padded), torch.bfloat16, dev)
    check(ws.indices, "workspace.indices", (t, topk), torch.int32, dev)
    if not hasattr(ws, "block_mask"):
        ws.block_mask = torch.empty((t, ws.padded // CANDIDATE_BLOCK_SIZE), dtype=torch.uint8, device=dev)
    check(ws.block_mask, "workspace.block_mask", (t, ws.padded // CANDIDATE_BLOCK_SIZE), torch.uint8, dev)


def _tail_inputs(qr, descale_qr, wqb, descale_wqb, weights, rope, key, descale_key, t, length_total):
    dev = qr.device
    fp8 = (torch.uint8, torch.int8, torch.float8_e4m3fn)
    for x, name, shape, dtype in (
        (qr, "qr", (t, Q_LORA_RANK), fp8), (descale_qr, "descale_qr", (t, QUERY_SCALE_PAIRS, 2), SCALE_DTYPES),
        (wqb, "wqb", (QUERY_DIM, Q_LORA_RANK), fp8),
        (descale_wqb, "descale_wqb", (QUERY_DIM, QUERY_SCALE_PAIRS, 2), SCALE_DTYPES),
        (weights, "weights", (t, NUM_HEADS), torch.bfloat16), (rope, "rope", (t, HEAD_DIM // 4, 2), torch.float32),
        (key, "key", (length_total, 1, PACKED_HEAD_DIM), torch.uint8),
        (descale_key, "descale_key", (length_total, 1, 2, 2), SCALE_DTYPES),
    ):
        check(x, name, shape, dtype, dev)


def _check_candidates(
    t, b, dev, candidate_block_indices, candidate_block_length, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k
):
    for x, name, shape, dtype in (
        (
            candidate_block_indices, "candidate_block_indices", (t, 1, CANDIDATE_CAPACITY), torch.int32,
        ),
        (candidate_block_length, "candidate_block_length", (t, 1), torch.int32),
        (cu_seqlens_q, "cu_seqlens_q", (b + 1,), torch.int32),
        (cu_seqlens_k, "cu_seqlens_k", (b + 1,), torch.int32),
        (seqused_q, "seqused_q", (b,), torch.int32),
        (seqused_k, "seqused_k", (b,), torch.int32),
    ):
        check(x, name, shape, dtype, dev)


def prepare_tail(
    qr,
    descale_qr,
    wqb,
    descale_wqb,
    weights,
    rope,
    key,
    descale_key,
    candidate_block_indices,
    candidate_block_length,
    *,
    cu_seqlens_q,
    cu_seqlens_k=None,
    seqused_q,
    seqused_k,
    candidate_block_size=8,
    mask_mode=3,
    cmp_ratio=1,
    topk=512,
    workspace=None,
):
    """Validate tail tensors and return (kernel_arguments, workspace).

    T=qr.shape[0], B=seqused_q.numel(), kv_s=key.shape[0]//B, S=T//B.
    key[B*kv_s,1,64] is repository-native packed MXFP4 E2M1 storage;
    descale_key[B*kv_s,1,2,2] is its E8M0 scale (four groups per D=128).
    wqb[4096,1280] is preprocessed FRACTAL_NZ; descale_wqb[4096,20,2]
    remains ND E8M0 bytes, with scale groups along K=1280.
    rope[T,32,2] holds (cos,sin) for adjacent-pair RoPE on the last 64 dims.
    Candidates[T,1,2048] contain unique batch-local eight-token block IDs
    in each row's valid prefix. Counts[T,1] specify the prefix length.
    Equal-capacity Q/K batches only: cu_q[b]=b*S, cu_k[b]=b*kv_s.
    seqused_q/k may shorten each batch. Only mask_mode=3, cmp_ratio=1.
    Valid indices are ascending, ties prefer lower positions; missing slots
    and inactive queries return -1. No external dense mask or metadata.
    """
    if (candidate_block_size, mask_mode, cmp_ratio) != (CANDIDATE_BLOCK_SIZE, 3, 1):
        raise ValueError("supported: candidate_block_size=8, mask_mode=3, cmp_ratio=1")
    t, b, length = _tail_shape(qr, key, seqused_q, topk)
    dev = qr.device
    _tail_inputs(qr, descale_qr, wqb, descale_wqb, weights, rope, key, descale_key, t, b * length)
    _check_candidates(
        t, b, dev, candidate_block_indices, candidate_block_length, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k
    )
    ws = workspace if workspace is not None else MegaReindexTailWorkspace(t, length, dev, topk=topk)
    check_nz(wqb, "wqb")
    _check_workspace(ws, t, length, topk, dev)
    args = (
        ws.q.view(t, NUM_HEADS * PACKED_HEAD_DIM), qr.view(torch.int8), wqb.view(torch.int8),
        descale_qr.view(SCALE_DTYPE), descale_wqb.view(SCALE_DTYPE), ws.bias, rope.flatten(),
        ws.q_scale.view(t, NUM_HEADS * HEAD_SCALE_GROUPS), key, descale_key.view(SCALE_DTYPE), weights,
        ws.block_mask, ws.visible_lengths, ws.score, ws.indices.flatten(), ws.q.data_ptr(), key.data_ptr(),
        candidate_block_indices, candidate_block_length, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k,
    )
    return args, ws


class _Pages(NamedTuple):
    key: torch.Tensor
    scale: torch.Tensor
    cu_k: torch.Tensor
    workspace: MegaReindexTailWorkspace
    metadata: tuple
    page_size: int


def _page_shape(key, scale, usedq, table):
    if key is None or key.ndim != 3:
        raise ValueError("PA k must be UINT8 [P,page_size/8,544]")
    if key.shape[2] != PA_RECORD_BYTES or key.shape[0] < 1:
        raise ValueError("PA k must be UINT8 [P,page_size/8,544]")
    if scale is not None:
        raise ValueError("PA embeds scale in k; descale_k/descale_key must be None")
    page_size = key.shape[1] * CANDIDATE_BLOCK_SIZE
    if page_size < PA_PAGE_ALIGNMENT or page_size > MAX_PA_PAGE_SIZE or page_size % PA_PAGE_ALIGNMENT:
        raise ValueError("PA page_size must be a multiple of 16 in [16,1024]")
    if usedq.ndim != 1 or usedq.numel() < 1:
        raise ValueError("seqused_q must be [B], B>0")
    batch = usedq.numel()
    if table is None or table.ndim != 2:
        raise ValueError("PA requires block_table INT32 [B,max_pages]")
    if table.shape[0] != batch or table.shape[1] < 1:
        raise ValueError("PA requires block_table INT32 [B,max_pages]")
    return batch, page_size


def _page_capacity(x, key, table, usedk, batch, page_size):
    check(table, "block_table", tuple(table.shape), torch.int32, x.device)
    check(usedk, "seqused_k", (batch,), torch.int32, x.device)
    if key.dtype != torch.uint8 or key.device != x.device:
        raise ValueError("PA k must be UINT8 on the same NPU")
    if key.stride(2) != 1 or key.stride(1) != PA_RECORD_BYTES or key.stride(0) < key.shape[1] * PA_RECORD_BYTES:
        raise ValueError("PA k inner axes must be contiguous; pages cannot overlap")
    logical_capacity = table.shape[1] * page_size
    long_pa = logical_capacity > MAX_KV_LENGTH
    if long_pa and key.stride(0) % 8:
        raise ValueError("long PA requires an 8-byte-aligned physical page stride")
    if logical_capacity > 1_048_704:
        raise ValueError("long PA capacity exceeds the prototype limit")
    length = min(logical_capacity, MAX_KV_LENGTH)
    return logical_capacity, long_pa, length


def prepare_pa(x, key, scale, table, usedq, usedk, cuk, ws, topk):
    batch, page_size = _page_shape(key, scale, usedq, table)
    logical_capacity, long_pa, length = _page_capacity(x, key, table, usedk, batch, page_size)
    if not _valid_topk(topk, length):
        raise ValueError("require 64-aligned topk, 64<=topk<=PA capacity<=16384")
    if cuk is not None:
        raise ValueError("PA does not accept cu_seqlens_k; use seqused_k")
    ws = ws if ws is not None else MegaReindexTailWorkspace(x.shape[0], length, x.device, topk=topk)
    if (ws.rows, ws.topk, ws.device) != (x.shape[0], topk, x.device) or ws.kv_s not in (
        length, logical_capacity,
    ):
        raise ValueError(
            "PA workspace T/capacity/topk/device mismatch: "
            f"got {(ws.rows, ws.kv_s, ws.topk, ws.device)}, "
            f"expected T={x.shape[0]}, kv_s={length} or {logical_capacity}, "
            f"topk={topk}, device={x.device}"
        )
    if getattr(ws, "storage_kv_s", ws.kv_s) != length:
        raise ValueError("PA workspace storage capacity mismatch; recreate the workspace")
    ws.prepare_pages(batch, length, long_pa)
    return _Pages(
        ws.pa_key[: batch * length], ws.pa_scale[: batch * length], ws.pa_cuk, ws, (key, table, ws.pa_map),
        page_size,
    )


def _alias(value, alias, names):
    if alias is not None and value is not None:
        raise ValueError(f"provide only one of {names}")
    return value if alias is None else alias


def _tnd_scale(key, descale_key, cu_seqlens_k, block_table):
    if block_table is not None:
        raise ValueError("TND does not accept block_table")
    if key is None or descale_key is None or cu_seqlens_k is None:
        raise ValueError("TND requires key, descale_key and cu_seqlens_k")
    if descale_key.dtype == getattr(torch, "float8_e8m0fnu", None):
        descale_key = descale_key.view(torch.uint8)
    return descale_key


def prepare_mega_reindex(
    x,
    wqa,
    descale_wqa,
    ww,
    norm_weight,
    wqb,
    descale_wqb,
    rope,
    key=None,
    descale_key=None,
    *,
    front_workspace=None,
    tail_workspace=None,
    norm_eps=1e-20,
    softmax_scale=1 / 64,
    topk=512,
    candidate_block_indices,
    candidate_block_length,
    cu_seqlens_q,
    cu_seqlens_k=None,
    seqused_q,
    seqused_k,
    candidate_block_size=8,
    mask_mode=3,
    cmp_ratio=1,
    layout_k="TND",
    block_table=None,
    k=None,
    descale_k=None,
):
    key = _alias(key, k, "key and k")
    descale_key = _alias(descale_key, descale_k, "descale_key and descale_k")
    pa_args, page_size = (), 0
    if layout_k == "PA_BBND":
        key, descale_key, cu_seqlens_k, tail_workspace, pa_args, page_size = prepare_pa(
            x, key, descale_key, block_table, seqused_q, seqused_k, cu_seqlens_k, tail_workspace, topk
        )
    elif layout_k == "TND":
        descale_key = _tnd_scale(key, descale_key, cu_seqlens_k, block_table)
    else:
        raise ValueError("layout_k must be TND or PA_BBND")
    fa, fw = prepare_front(
        x, wqa, descale_wqa, ww, norm_weight, workspace=front_workspace, norm_eps=norm_eps,
        softmax_scale=softmax_scale,
    )
    ta, tw = prepare_tail(
        fw.rq, fw.rs, wqb, descale_wqb, fw.w, rope, key, descale_key, candidate_block_indices,
        candidate_block_length, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_q=seqused_q,
        seqused_k=seqused_k, candidate_block_size=candidate_block_size, mask_mode=mask_mode, cmp_ratio=cmp_ratio,
        workspace=tail_workspace, topk=topk,
    )
    if page_size and block_table.shape[1] * page_size > MAX_KV_LENGTH:
        ta = ta[:8] + (tw.pa_key, tw.pa_scale.view(SCALE_DTYPE)) + ta[10:]
    args = fa + ta + pa_args
    batch = seqused_q.numel()
    program = _Program(x, fw, tw, norm_eps, softmax_scale, batch, page_size)
    return program, args, fw, tw


def _host_arguments(addresses, geometry):
    # Only metadata is uploaded. Pin the sources so the stream can copy them asynchronously.
    desc = pl.make_list_tensor_desc(addresses).pin_memory()
    shape = torch.tensor(geometry, dtype=torch.int32).pin_memory()
    return desc, shape


class _Program:
    def __init__(self, x, fw, tw, eps, scale, batch, page):
        self.device = x.device
        self.eps, self.scale = eps, scale
        self.batch, self.page = batch, page
        self.tail_workspace = tw
        self.rows, self.length, self.width, self.topk = fw.rows, tw.storage_kv_s, tw.padded, tw.topk
        self.linear_flags, self.projected, self.dots = tw.prepare_scratch(batch, self.length, self.width)

    def __call__(self, *args, reuse_pa=False, prior_pa=None, prior_pair_buffers=None, cache_pa=False):
        (
            x, ww, raw, xq, xs, x8, xs8, wa, sa, qa, _, gamma, qr, rq, rs, w, q, rq8, wb, rs8, sb, _, rope, qs, key,
            ks, _, mask, visible, score, idx, _, _, cand, counts, cuq, cuk, usedq, usedk, *paged,
        ) = args
        packed, table, mapping = paged if paged else (key, cuq, visible)
        pages = table.shape[1] if paged else 0
        compact = int(pages * self.page > self.length)
        with torch.npu.device(self.device):
            core_count = self._grid()
            layout = self._layout(packed, compact, core_count, cache_pa)
            shared_cache, grouped, _ = layout
            tw = self.tail_workspace
            old = tw.snapshot
            tw.set_snapshot(None)
            reuse_pa, prior_pa, prior_pair_buffers = self._resolve_prior(
                layout, old, cache_pa, reuse_pa, prior_pa, prior_pair_buffers
            )
            pair_union = self._use_pairs(packed, pages, old, shared_cache, reuse_pa, prior_pa)
            pair_buffers, use_request, reuse_pa, snapshot_buf, union_ws = self._union_buffers(
                pair_union, old, reuse_pa, packed, key, mapping, mask, score, prior_pair_buffers
            )
            tiling = self._tiling(layout, core_count, cache_pa, compact, use_request, reuse_pa, pair_union)
            addresses = tw.gather_addresses() if grouped else mapping
            prior = (
                prior_pa
                if prior_pa is not None
                else (key, ks.view(torch.uint8), mapping, mask, mask, addresses, self.linear_flags)
            )
            tensors = _AddressList(
                linear_flags=self.linear_flags, x=x, xq=xq, xs=xs, a=x8.view(torch.float8_e4m3fn), sa=xs8, swa=sa,
                qa=qa, gamma=gamma, qr_ptr=qr, rq=rq, rs=rs, rq8=rq8.view(torch.float8_e4m3fn), rs8=rs8, swb=sb,
                projected=self.projected, rope=rope, q=q, qs=qs, raw=raw, weights=w, key_ptr=key,
                ks_ptr=ks.view(torch.uint8), dots_ptr=self.dots, mask_ptr=mask, visible_ptr=visible, score_ptr=score,
                cand=cand, counts=counts, cuq=cuq, cuk=cuk, usedq=usedq, usedk=usedk, indices=idx, mapping=mapping,
                packed=packed, table_ptr=table, prior_key_ptr=prior[0], prior_scale_ptr=prior[1],
                prior_map_ptr=prior[2], prior_mask_ptr=prior[3], reused_ptr=prior[4], plan_ptr=prior[5],
                prior_flags_ptr=prior[6], pair_addresses=pair_buffers[0], pair_slots=pair_buffers[1],
                pair_lengths=pair_buffers[2], pair_scores=pair_buffers[3], union_snapshot=snapshot_buf,
                union_ws=union_ws,
            )
            prior_kind = 2 if prior_pair_buffers is not None else int(prior_pa is not None)
            self._launch(core_count, tiling, tensors, (wa, wb, ww), pages, compact, reuse_pa, prior_kind)
        if use_request:
            return shared_cache, (*pair_buffers, snapshot_buf)
        return shared_cache, (pair_buffers if pair_union else None)

    @staticmethod
    def _resolve_prior(layout, old, cache_pa, reuse, prior, prior_buffers):
        shared, grouped, _ = layout
        if cache_pa and grouped and not shared:
            return False, None, None
        if shared and (old is None or not old.shared):
            reuse = False
        return reuse, prior, prior_buffers

    def _launch(self, core_count, tiling, tensors, weights, pages, compact, reuse_pa, prior_kind):
        wa, wb, ww = weights
        packed = tensors.packed
        layout = (
            self.length, self.width, self.rows // self.batch, compact, self.topk, self.page, pages,
            packed.shape[0], self.rows, self._gather_alignment(packed),
        )
        desc, geometry = self.tail_workspace.launch_arguments(tensors, layout)
        mega_reindex_kernel[None, core_count, tiling](
            desc, geometry, wa.view(torch.float8_e4m3fn), wb.view(torch.float8_e4m3fn), ww, self.scale,
            self.eps, packed.stride(0), int(reuse_pa), prior_kind,
        )

    def _union_buffers(self, pair_union, old, reuse_pa, packed, key, mapping, mask, score, prior_pair_buffers):
        fallback = (mapping, mask.view(torch.uint16), self.linear_flags, score)
        pair_buffers = self.tail_workspace.pair_storage() if pair_union else fallback
        if prior_pair_buffers is not None:
            pair_buffers = (mapping, prior_pair_buffers[1], prior_pair_buffers[2], score)
        request = self._request_storage(pair_union, packed)
        use_request = request is not None
        if reuse_pa and pair_union and old is not None:
            if (len(old.pair_buffers) == 5) != use_request:
                reuse_pa = False
        snapshot_buf, union_ws = request if use_request else (key, key)
        if prior_pair_buffers is not None and len(prior_pair_buffers) == 5:
            snapshot_buf = prior_pair_buffers[4]
        return pair_buffers, use_request, reuse_pa, snapshot_buf, union_ws

    def _grid(self):
        with torch.npu.device(self.device):
            limit = torch.npu.get_stream_limit(torch.npu.current_stream())
            props = torch.npu.get_device_properties(self.device)
            cube = limit["cube_core_num"] or props.cube_core_num
            vector = limit["vector_core_num"] or props.vector_core_num
            cores = min(cube, vector // 2)
            if cores < 2:
                raise RuntimeError("MegaReindex needs at least 2 Cube / 4 Vector cores")
            return cores

    def _gather_alignment(self, packed):
        if packed.storage_offset() % 4 or packed.numel() >= 8589934588:
            return 0
        if packed.stride(0) * packed.shape[0] >= 8589934588 or self.rows * self.width >= 134217728:
            return 0
        return 1 + int(packed.storage_offset() % 8 == 0)

    def _layout(self, packed, compact, core_count, cache_pa):
        grouped = compact and (self.page, self.rows, self.batch) == (128, 96, 16)
        aligned = packed.stride(0) % 8 == 0 and self._gather_alignment(packed) == 2
        shared = bool(cache_pa and grouped and aligned and core_count in (28, 32))
        return shared, grouped, aligned

    def _use_pairs(self, packed, pages, old, shared, reuse, prior):
        if not shared or prior is not None:
            return False
        if reuse and old.pair_buffers is None:
            return False
        return (self.topk, pages, self.length, self.width, packed.stride(0)) == (512, 8192, 16384, 16384, 8704)

    def _request_storage(self, pairs, packed):
        if pairs and packed.stride(0) * packed.shape[0] < 2147483648:
            return self.tail_workspace.request_storage()
        return None

    def _tiling(self, layout, core_count, cache_pa, compact, use_request, reuse_pa, pair_union):
        shared_cache, grouped, aligned = layout
        return {
            "RequestCores": core_count if use_request else 28,
            "UnionCacheMode": (2 if reuse_pa else 1) if use_request else 0,
            "PairUnion": int(pair_union and not use_request), "ShortKV": int(not compact and self.rows <= 8),
            "CachePA": int(cache_pa), "ProjectionRows": 96 if compact and self.rows == 96 else 16,
            "GroupScore": int(grouped and aligned and core_count in (28, 32)), "SharedCache": int(shared_cache),
        }


def mega_reindex(
    x, wqa, descale_wqa, ww, norm_weight, wqb, descale_wqb, rope,
    key=None, descale_key=None, *,
    front_workspace=None, tail_workspace=None, norm_eps=1e-20, softmax_scale=1 / 64, topk=512,
    candidate_block_indices, candidate_block_length,
    cu_seqlens_q, cu_seqlens_k=None, seqused_q, seqused_k,
    candidate_block_size=8, mask_mode=3, cmp_ratio=1,
    layout_k="TND", block_table=None, k=None, descale_k=None,
    pa_cache_revision=None,
    prior_pa_workspace=None,
):
    """Run L24/L28/L32/L36 candidate-consumer stages in one NPU kernel.

    Returns INT32 indices[T, topk]. Reuse both workspaces on one stream; the
    returned buffer is overwritten by the next invocation with that workspace.
    Reuse PA K/scale and mask metadata across consecutive calls by passing
    the same tail workspace, PA input tensors, NPU stream and pa_cache_revision.
    Increment pa_cache_revision after updates that bypass PyTorch version counters.
    Graph capture records candidate preparation for each replay.
    Exclude first compilation and workspace allocation from performance timing.
    """
    program, args, fw, tw = prepare_mega_reindex(
        x, wqa, descale_wqa, ww, norm_weight, wqb, descale_wqb, rope, key, descale_key,
        front_workspace=front_workspace, tail_workspace=tail_workspace, norm_eps=norm_eps,
        softmax_scale=softmax_scale, topk=topk, candidate_block_indices=candidate_block_indices,
        candidate_block_length=candidate_block_length, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q, seqused_k=seqused_k, candidate_block_size=candidate_block_size, mask_mode=mask_mode,
        cmp_ratio=cmp_ratio, layout_k=layout_k, block_table=block_table, k=k, descale_k=descale_k,
    )
    if pa_cache_revision is None:
        program(*args)
        return tw.indices
    if type(pa_cache_revision) is not int:
        raise ValueError("pa_cache_revision must be an integer")
    if tail_workspace is None or layout_k != "PA_BBND":
        raise ValueError("PA cache reuse requires a caller-owned PA tail workspace")
    packed, table, mapping = args[-3:]
    sources = (
        packed, table, candidate_block_indices, candidate_block_length, cu_seqlens_q, seqused_q, seqused_k, mapping,
        tw.pa_key, tw.pa_scale, tw.block_mask, tw.visible_lengths,
    )
    versions = _versions(sources)
    return _launch_cached(program, args, tw, sources, versions, pa_cache_revision, prior_pa_workspace)


def _launch_cached(program, args, tw, sources, versions, revision, prior):
    packed, table = sources[:2]
    with torch.npu.device(program.device):
        if torch.npu.is_current_stream_capturing():
            program(*args)
            return tw.indices
        stream = torch.npu.current_stream()
        snapshot = tw.snapshot
        reuse_pa = snapshot is not None and snapshot.matches(revision, stream, sources, versions)
        prior_pa, prior_pair_buffers = None, None
        if not reuse_pa and prior is not None and prior is not tw:
            if _supports_prior(program, table, packed):
                prior_pa, prior_pair_buffers = tw.prior_buffers(prior, revision, stream, packed, table, versions)
        shared, pair_buffers = program(
            *args, reuse_pa=reuse_pa, prior_pa=prior_pa, prior_pair_buffers=prior_pair_buffers, cache_pa=True,
        )
        tw.set_snapshot(_PACacheSnapshot(revision, stream, sources, versions, shared, pair_buffers))
    return tw.indices


def _supports_prior(program, table, packed):
    return (
        program.page == 128
        and program.rows == 96
        and program.batch == 16
        and table.shape[1] * program.page > program.length
        and packed.storage_offset() % 8 == 0
        and packed.numel() < 8589934588
        and packed.stride(0) * packed.shape[0] < 8589934588
        and program.rows * program.width < 134217728
    )


def _native_signature(rows, batch, length, topk, page_size=0):
    """Describe the prepare_front/prepare_tail ABI without allocating tensors."""
    bf16, f32 = torch.bfloat16, torch.float32
    u8, i8, scale = torch.uint8, torch.int8, SCALE_DTYPE
    padded = (length + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS
    fields = [
        ((rows, HIDDEN_SIZE), bf16), ((NUM_HEADS, HIDDEN_SIZE), bf16), ((rows, NUM_HEADS), f32),
        ((rows * HIDDEN_SIZE,), u8), ((rows * INPUT_SCALE_PAIRS * 2,), u8), ((rows, HIDDEN_SIZE), i8),
        ((rows, INPUT_SCALE_PAIRS, 2), scale), ((HIDDEN_SIZE, Q_LORA_RANK), i8),
        ((INPUT_SCALE_PAIRS, Q_LORA_RANK, 2), scale), ((rows, Q_LORA_RANK), bf16), ((0,), f32),
        ((Q_LORA_RANK,), bf16), ((rows * Q_LORA_RANK,), bf16), ((rows * Q_LORA_RANK,), u8),
        ((rows * QUERY_SCALE_PAIRS * 2,), u8), ((rows, NUM_HEADS), bf16), ((rows, NUM_HEADS * PACKED_HEAD_DIM), u8),
        ((rows, Q_LORA_RANK), i8), ((QUERY_DIM, Q_LORA_RANK), i8), ((rows, QUERY_SCALE_PAIRS, 2), scale),
        ((QUERY_DIM, QUERY_SCALE_PAIRS, 2), scale), ((0,), f32), ((rows * HEAD_DIM // 2,), f32),
        ((rows, NUM_HEADS * HEAD_SCALE_GROUPS), u8),
    ]
    fields.extend(_tail_fields(rows, batch, length, padded, topk, page_size))
    return tuple(_field_signature(field) for field in fields)


def _tail_fields(rows, batch, length, padded, topk, page_size):
    u8, i32, scale, bf16 = torch.uint8, torch.int32, SCALE_DTYPE, torch.bfloat16
    fields = [
        ((batch * length, 1, PACKED_HEAD_DIM), u8), ((batch * length, 1, 2, 2), scale), ((rows, NUM_HEADS), bf16),
        ((rows, padded // CANDIDATE_BLOCK_SIZE), u8), ((rows,), i32), ((rows, padded), bf16), ((rows * topk,), i32),
        None, None, ((rows, 1, CANDIDATE_CAPACITY), i32), ((rows, 1), i32), ((batch + 1,), i32),
        ((batch + 1,), i32), ((batch,), i32), ((batch,), i32),
    ]
    if page_size:
        fields.extend(
            [
                ((batch * length // page_size, page_size // 8, PA_RECORD_BYTES), u8),
                ((batch, length // page_size), i32),
                ((rows,), i32),  # Short PA passes visible_lengths as pa_map.
            ]
        )
    return fields


def _field_signature(field):
    if field is None:
        return ("int64",)
    shape, dtype = field
    stride, step = [], 1
    for size in reversed(shape):
        stride.append(step)
        step *= max(size, 1)
    return "tensor", shape, dtype, tuple(reversed(stride))
