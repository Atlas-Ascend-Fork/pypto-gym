# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Projection, normalization and candidate remapping."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from ._union import NATIVE_BLK, NATIVE_CACHE_BYTES, NATIVE_LENGTH, NATIVE_MASK, NATIVE_PAGE_PARAM, NATIVE_REMAP_OFF
from ._request_score import _score_native_union
from ._projection import (
    _export_norm_scales,
    _head_projection,
    _normalize,
    _pack_query,
    _project_a,
    _project_a_resident,
    _project_a_wide,
    _project_b,
    _project_b_resident,
)
from ._score import _scale_weights
from ._pages import _narrow_native_candidates, _native_export_remap, _native_inverse, _plan_request_slices
from ._tiles import _ub_bf16_tiles, _ub_uint8_tiles

if TYPE_CHECKING:
    from ._tiling import GroupScore, RequestCores, UnionCacheMode


def _load_remap_data(meta, request, total, row, table_ptr, cand, input_blk, input_bitmask, inv_pages, candidates32):
    pl.set_validshape(input_blk, [1, total * 64])
    pl.set_validshape(input_bitmask, [1, total * 64])
    pl.load(
        input_blk, pl.make_tensor(pl.make_ptr(pl.addptr(meta, NATIVE_BLK), pl.DT_UINT16), [16, 16384]), [request, 0]
    )
    pl.load(
        input_bitmask, pl.make_tensor(pl.make_ptr(pl.addptr(meta, NATIVE_MASK), pl.DT_UINT16), [16, 16384]),
        [request, 0],
    )
    pl.load(inv_pages, pl.make_tensor(table_ptr, [16, 8192]), [request, 0])
    pl.load(candidates32, pl.make_tensor(cand, [96, 2048]), [row, 0])
    pl.system.bar_all()


def _store_remap(candidates32, candidates16, inverse, remap_view, row):
    _narrow_native_candidates(candidates32, candidates16)
    pl.system.bar_all()
    remap = pl.make_tile(
        pl.TileType(shape=[1, 2048], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=73728
    )
    pl.system.bar_all()
    _native_export_remap(remap, candidates16, inverse)
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=2)
    pl.store(remap_view, remap, [row, 0])
    pl.system.bar_all()


def _plan_remap_workers(union_snapshot):
    # The 28 global workers and the 16 local splits share one table.
    if pl.get_block_idx() < 28:
        _plan_request_slices[32](
            pl.make_tensor(
                pl.make_ptr(pl.addptr(union_snapshot, NATIVE_CACHE_BYTES + NATIVE_LENGTH), pl.DT_INT32), [1024]
            ),
            pl.get_block_idx(),
        )
        pl.system.bar_all()


def _remap_input_tiles(addr):
    input_blk = pl.make_tile(
        pl.TileType(shape=[1, 4608], dtype=pl.DT_UINT16, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Vec),
        addr=addr,
    )
    return input_blk


def _normalize_rows(rows, raw_ptr, weights, scale, gamma, qr_ptr, rq, qa, eps, rs):
    for row in pl.range(pl.get_block_idx(), rows, pl.get_block_num() * pl.get_subblock_num()):
        _scale_weights[32](
            pl.make_tensor(pl.addptr(raw_ptr, row * 32), [32]), pl.make_tensor(pl.addptr(weights, row * 32), [32]),
            scale,
        )
    norm_x_group = _ub_bf16_tiles(1, 1280, 86016, 1)
    norm_gamma_group = _ub_bf16_tiles(1, 1280, 90112, 1)
    norm_result_group = _ub_bf16_tiles(1, 1280, 106496, 1)
    norm_payload_group = _ub_uint8_tiles(1, 1280, 109056, 1)
    norm_scale_group = _ub_uint8_tiles(1, 64, 110336, 1)
    norm_gamma_view = pl.make_tensor(gamma, [1, 1280])
    norm_result_view = pl.make_tensor(qr_ptr, [rows, 1280])
    norm_payload_view = pl.make_tensor(rq, [rows, 1280])
    for row in pl.range(pl.get_block_idx(), rows, pl.get_block_num() * pl.get_subblock_num()):
        norm_x = norm_x_group.current()
        norm_gamma = norm_gamma_group.current()
        norm_result = norm_result_group.current()
        norm_payload = norm_payload_group.current()
        norm_scale = norm_scale_group.current()
        pl.load(norm_x, qa, [row, 0])
        pl.load(norm_gamma, norm_gamma_view, [0, 0])
        _normalize[256](norm_x, norm_gamma, norm_result, norm_payload, norm_scale, eps)
        pl.store(norm_result_view, norm_result, [row, 0])
        pl.store(norm_payload_view, norm_payload, [row, 0])
        _export_norm_scales[64](norm_scale, pl.make_tensor(pl.addptr(rs, row * 40), [40]))


def _build_request_remap(union_snapshot, rows, table_ptr, cand):
    _plan_remap_workers(union_snapshot)
    remap_view = pl.make_tensor(pl.make_ptr(pl.addptr(union_snapshot, NATIVE_REMAP_OFF), pl.DT_UINT16), [96, 2048])
    for row in pl.range(pl.get_block_idx(), rows, pl.get_block_num() * pl.get_subblock_num()):
        meta = pl.addptr(union_snapshot, NATIVE_CACHE_BYTES)
        union_geometry = pl.make_tensor(pl.make_ptr(pl.addptr(meta, NATIVE_LENGTH), pl.DT_INT32), [16, 64])
        request = row // 6
        member = row % 6
        high_half = member >= 3
        total = union_geometry[request, 0] // 64
        always = union_geometry[request, 1]
        lo_tiles = union_geometry[request, 2]
        hi_tiles = union_geometry[request, 3]
        start_private = union_geometry[request, 4 + 2 * member]
        private_tiles = union_geometry[request, 5 + 2 * member]
        half_tiles = hi_tiles if high_half else lo_tiles
        input_blk = _remap_input_tiles(69632)
        input_bitmask = _remap_input_tiles(78848)
        inverse = pl.make_tile(
            pl.TileType(shape=[1, 16384], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=90112
        )
        candidates32 = pl.make_tile(
            pl.TileType(shape=[1, 2048], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=122880
        )
        candidates16 = pl.make_tile(
            pl.TileType(shape=[1, 2048], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=69632
        )
        inv_pages = pl.make_tile(
            pl.TileType(shape=[1, 1024], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=61440
        )
        _load_remap_data(
            meta, request, total, row, table_ptr, cand, input_blk, input_bitmask, inv_pages, candidates32
        )
        own_half_start = always + (lo_tiles if high_half else 0)
        _native_inverse(input_blk, input_bitmask, inv_pages, inverse, 0, always, 0, 1 << member)
        _native_inverse(
            input_blk, input_bitmask, inv_pages, inverse, own_half_start, own_half_start + half_tiles,
            always - own_half_start, 1 << member,
        )
        _native_inverse(
            input_blk, input_bitmask, inv_pages, inverse, start_private, start_private + private_tiles,
            always + half_tiles - start_private, 1 << member,
        )
        pl.system.bar_all()
        _store_remap(candidates32, candidates16, inverse, remap_view, row)


def _rotate_pack(proj_ptr, rows, rope, q, qs):
    proj_group = _ub_bf16_tiles(1, 1024, [102400, 110592], 2)
    rope_group = pl.make_tile_group(
        type=pl.TileType(shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
        addrs=[0x19800, 0x1B800], mutex_ids="auto", depth=2,
    )
    query_group = _ub_uint8_tiles(1, 512, [104704, 112896], 2)
    query_scale_group = _ub_uint8_tiles(1, 32, [105216, 113408], 2)
    proj_view = pl.make_tensor(proj_ptr, [rows * 4, 1024])
    rope_view = pl.make_tensor(rope, [rows, 64])
    query_view = pl.make_tensor(q, [rows * 4, 512])
    query_scale_view = pl.make_tensor(qs, [rows * 4, 32])
    for group in pl.range(pl.get_block_idx(), rows * 4, pl.get_block_num() * pl.get_subblock_num()):
        proj_tile = proj_group.next()
        rope_tile = rope_group.next()
        packed_tile = query_group.next()
        scale_tile = query_scale_group.next()
        pl.load(proj_tile, proj_view, [group, 0])
        pl.load(rope_tile, rope_view, [group // 4, 0])
        _pack_query[256](proj_tile, rope_tile, packed_tile, scale_tile)
        pl.store(query_view, packed_tile, [group, 0])
        pl.store(query_scale_view, scale_tile, [group, 0])


def _project_queries(buffers, rows, request_active, reuse_pa):
    if UnionCacheMode == 2:
        if RequestCores == 32:
            _project_a_wide(
                buffers.a, buffers.wqa, buffers.sa, buffers.swa, buffers.qa, rows, buffers.x_bf, buffers.ww, buffers.raw
            )
        else:
            _project_a_resident(
                buffers.a, buffers.wqa, buffers.sa, buffers.swa, buffers.qa, rows, buffers.x_bf, buffers.ww, buffers.raw
            )
    elif UnionCacheMode == 0:
        _head_projection(buffers.x_bf, buffers.ww, buffers.raw, rows)
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        _project_a(buffers.a, buffers.wqa, buffers.sa, buffers.swa, buffers.qa, rows, 5120, 1280)
    if UnionCacheMode == 1 and not request_active:
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    if UnionCacheMode != 0:
        _project_b_resident(
            buffers.rq8, buffers.wqb, buffers.rs8, buffers.swb, buffers.projected, rows, 1280, 4096, True
        )
    else:
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        if GroupScore == 1 and reuse_pa != 0:
            _project_b(buffers.rq8, buffers.wqb, buffers.rs8, buffers.swb, buffers.projected, rows, 1280, 4096, True)
        else:
            _project_b(buffers.rq8, buffers.wqb, buffers.rs8, buffers.swb, buffers.projected, rows, 1280, 4096, False)
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    if UnionCacheMode != 2 or not request_active:
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _prepare_union_scores(request_active, union_snapshot, rows, table_ptr, cand):
    if request_active and UnionCacheMode == 1:
        _build_request_remap(union_snapshot, rows, table_ptr, cand)


def _score_requests(q, packed, weights, qs, usedk, table_ptr, union_snapshot, union_ws):
    with pl.section_cube():
        if UnionCacheMode != 2:
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    union_tiling = pl.struct(
        "RequestScoreTiling", rt_batch=16, rt_key_stride=8704, rt_table_width=1024, rt_table_pitch=8192,
        rt_total_q=96, rt_table_cached=1, rt_addr32=1, rt_has_seq_k=1, rt_res_eq_used_q=0, rt_has_table=1,
        rt_k_capacity=131072, rt_blocks_per_page=16, rt_page_param=NATIVE_PAGE_PARAM, rt_topk=512,
        num_workers=RequestCores,
    )
    _score_native_union(
        q, packed, pl.make_ptr(weights, pl.DT_UINT8), qs, pl.make_ptr(usedk, pl.DT_UINT8),
        pl.make_ptr(table_ptr, pl.DT_UINT8), union_snapshot, union_ws, union_tiling,
    )
    with pl.section_cube():
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
