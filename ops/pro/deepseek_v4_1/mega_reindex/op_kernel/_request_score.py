# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cube and Vector stages for scoring the six-query union."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from ._union import (
    BLOCKS_PER_AIV,
    BLOCKS_PER_TILE,
    BUF_DEPTH,
    BUF_MASK,
    EV_K_READY,
    EV_RING_FREE,
    HALF_TOKENS,
    KEY_BLOCK_BYTES,
    LOGICAL_D,
    MAX_TOKENS,
    MX_PHYS,
    N1,
    NATIVE_BLK,
    NATIVE_CACHE_BYTES,
    NATIVE_LENGTH,
    NATIVE_SCORE,
    NATIVE_TILE_MASK,
    PACKED_BLOCK_BYTES,
    PA_CANDIDATE_BLOCK_SIZE,
    PA_CANDIDATE_CAPACITY,
    PA_TABLE_CACHE_ENTRIES,
    ROWS_PER_STAGE,
    SCALE_BLOCK_BYTES,
    SCALE_K,
    STAGE_DEPTH,
    STAGE_MASK,
    SY_MTE2_TO_V,
    SY_V_TO_MTE2,
    SY_V_TO_S,
    TILE_N,
    UNION_CHUNK_BLOCKS,
    UNION_CHUNK_TILES,
    UNION_MAX_BLOCKS,
    UNION_MAX_S,
    UNION_MAX_TILES,
    UNION_ROW_TILES,
    U_EV_QK_FREE,
    U_EV_QK_READY,
    U_QK_DEPTH,
    U_QK_MASK,
    _PAIR_ADDRS,
    _RING_ADDRS,
    _U_LAYOUT,
    _prepare_addresses32_pow2_vf,
    _reduce_both_rows,
    _reduce_heads_norelu_vf,
    _union_stage_tile_pa,
    _union_u16_to_i32_vf,
)

if TYPE_CHECKING:
    from ._tiling import RequestCores, UnionCacheMode


def _worker_bounds(worker, u_len_gm, rt_batch):
    total_tiles = 0
    begin_req = 0
    end_req = 16
    if RequestCores == 32:
        begin_req = worker // 2
        end_req = begin_req + 1
    elif UnionCacheMode == 2:
        extent = u_len_gm[worker // 2, 28 + worker % 2]
        begin_req = extent & 255
        end_req = extent >> 8
    else:
        for rid in pl.range(0, rt_batch):
            total_tiles = total_tiles + u_len_gm[rid, 0] // 64
    my_begin = worker * total_tiles // RequestCores
    my_end = (worker + 1) * total_tiles // RequestCores
    return begin_req, end_req, my_begin, my_end


def _worker_panels(worker, u_len_gm, b, n_tiles_b, origin, my_begin, my_end):
    b_t_start = origin
    if RequestCores == 32:
        # Two workers per request. Keep Gather balanced on FIRST and
        # balance the number of active query pairs on REUSE.
        entry = u_len_gm[b, 30]
        b_t_start = entry >> 16
        split = (entry & 255) if UnionCacheMode == 2 else n_tiles_b // 2
        tile_begin = 0 if worker % 2 == 0 else split
        tile_end = split if worker % 2 == 0 else n_tiles_b
    elif UnionCacheMode == 2:
        entry = u_len_gm[worker // 2, 32 + (worker % 2) * 16 + b]
        b_t_start = entry >> 16
        tile_begin = entry & 255
        tile_end = (entry >> 8) & 255
    else:
        tile_begin = pl.max(0, my_begin - b_t_start)
        tile_end = pl.min(n_tiles_b, my_end - b_t_start)
    return b_t_start, tile_begin, tile_end


def _paired_head(qi, s_len, tqm):
    has_pair = 0
    if qi + 1 < s_len:
        if ((tqm >> (qi + 1)) & 1) != 0:
            has_pair = 1
    return has_pair


def _request_mask(b0_b, lo_b, hi_b, u_tqmask_gm, b, t):
    if t < b0_b:
        tqm = 63
    elif t < b0_b + lo_b:
        tqm = 7
    elif t < b0_b + lo_b + hi_b:
        tqm = 56
    else:
        tqm = u_tqmask_gm[b, t]
    return tqm


def _make_q_l1_pair():
    q_l1_pair = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, LOGICAL_D], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Mat, layout=pl.NZ,
            valid_shape=[-1, -1],
        ),
        addrs=[458752 + i * 4096 for i in range(UNION_MAX_S)],
        mutex_ids=None,
        depth=UNION_MAX_S,
    )
    return q_l1_pair


def _make_qs_pair():
    qs_pair = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, SCALE_K], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.ZZ,
            valid_shape=[-1, -1],
        ),
        addrs=[491520 + i * 256 for i in range(UNION_MAX_S)],
        mutex_ids=None,
        depth=UNION_MAX_S,
    )
    return qs_pair


def _make_k_early():
    k_early = pl.make_tile_group(
        type=pl.TileType(
            shape=[LOGICAL_D, TILE_N], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Mat, layout=pl.ZN,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 32768, 65536, 98304, 163840, 196608, 229376, 319488],
        mutex_ids=None,
        depth=8,
    )
    return k_early


def _make_ks_early():
    ks_early = pl.make_tile_group(
        type=pl.TileType(
            shape=[SCALE_K, TILE_N], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.NN,
            valid_shape=[-1, -1],
        ),
        addrs=[403456, 405504, 407552, 409600, 411648, 413696, 415744, 417792],
        mutex_ids=None,
        depth=8,
    )
    return ks_early


def _make_k_l1():
    k_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[LOGICAL_D, TILE_N], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Mat, layout=pl.ZN,
            valid_shape=[-1, -1],
        ),
        addrs=[131072, 286720],
        mutex_ids=[10, 11],
        depth=BUF_DEPTH,
    )
    return k_l1


def _make_ks_l1():
    ks_l1 = pl.make_tile_group(
        type=pl.TileType(
            shape=[SCALE_K, TILE_N], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.NN,
            valid_shape=[-1, -1],
        ),
        addrs=[493568, 495616],
        mutex_ids=[12, 13],
        depth=BUF_DEPTH,
    )
    return ks_l1


def _make_l0a_pair():
    l0a_pair = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, LOGICAL_D], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Left, layout=pl.NZ,
            valid_shape=[-1, -1], compact=1,
        ),
        addrs=[i * 4096 for i in range(UNION_MAX_S)],
        mutex_ids=None,
        depth=UNION_MAX_S,
    )
    return l0a_pair


def _make_sa_l0_pair():
    sa_l0_pair = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, SCALE_K], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ,
            valid_shape=[-1, -1],
        ),
        addrs=[i * 256 for i in range(UNION_MAX_S)],
        mutex_ids=None,
        depth=UNION_MAX_S,
    )
    return sa_l0_pair


def _make_l0b():
    l0b = pl.make_tile_group(
        type=pl.TileType(
            shape=[LOGICAL_D, TILE_N], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Right, layout=pl.ZN,
            valid_shape=[-1, -1], compact=1,
        ),
        addrs=[0, 32768],
        mutex_ids=[16, 17],
        depth=BUF_DEPTH,
    )
    return l0b


def _make_sb_l0():
    sb_l0 = pl.make_tile_group(
        type=pl.TileType(
            shape=[SCALE_K, TILE_N], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN,
            valid_shape=[-1, -1],
        ),
        addrs=[0, 2048],
        mutex_ids=[18, 19],
        depth=BUF_DEPTH,
    )
    return sb_l0


def _make_acc_pair():
    acc_pair = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, TILE_N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, valid_shape=[-1, -1],
        ),
        addrs=[0, 131072],
        mutex_ids=[20, 25],
        depth=2,
    )
    return acc_pair


def _make_ring():
    ring = pl.make_tile_group(
        type=pl.TileType(
            shape=[BLOCKS_PER_AIV, PACKED_BLOCK_BYTES], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec,
        ),
        addrs=_RING_ADDRS,
        depth=BUF_DEPTH,
        mutex_ids=None,
    )
    return ring


def _make_pa_pair():
    pa_pair = pl.make_tile_group(
        type=pl.TileType(shape=[2, PACKED_BLOCK_BYTES], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
        addrs=_PAIR_ADDRS, mutex_ids=None, depth=BUF_DEPTH * (BLOCKS_PER_AIV // 2),
    )
    return pa_pair


def _make_kscratch():
    kscratch = pl.make_tile_group(
        type=pl.TileType(shape=[1, HALF_TOKENS], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec),
        addrs=_U_LAYOUT["kscratch"], mutex_ids=[0, 1], depth=2,
    )
    return kscratch


def _make_cand_chunk():
    cand_chunk = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, UNION_CHUNK_BLOCKS], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=_U_LAYOUT["cand"],
        mutex_ids=None,
        depth=1,
    )
    return cand_chunk


def _make_u_blk_chunk():
    u_blk_chunk = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, UNION_CHUNK_BLOCKS], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=_U_LAYOUT["u_blk"],
        mutex_ids=None,
        depth=1,
    )
    return u_blk_chunk


def _make_phys():
    phys = pl.make_tile_group(
        type=pl.TileType(shape=[1, PA_CANDIDATE_CAPACITY], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addrs=_U_LAYOUT["phys"], mutex_ids=[MX_PHYS], depth=1,
    )
    return phys


def _make_phys64():
    phys64 = pl.make_tile_group(
        type=pl.TileType(shape=[1, PA_CANDIDATE_CAPACITY // 2], dtype=pl.DT_INT64, target_memory=pl.MemorySpace.Vec),
        addrs=_U_LAYOUT["phys"], mutex_ids=[MX_PHYS], depth=1,
    )
    return phys64


def _make_table():
    table = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, PA_TABLE_CACHE_ENTRIES], dtype=pl.DT_INT32, valid_shape=[-1, -1],
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=_U_LAYOUT["table"],
        mutex_ids=[22],
        depth=1,
    )
    return table


def _make_w_bf16_grp():
    w_bf16_grp = pl.make_tile_group(
        type=pl.TileType(shape=[1, 64], dtype=pl.DT_BF16, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Vec),
        addrs=[_U_LAYOUT["w_bf16"] + i * 256 for i in range(UNION_MAX_S)], mutex_ids=None, depth=UNION_MAX_S,
    )
    return w_bf16_grp


def _prefetch_snapshot(tile_seq, b_t_start, tile_begin, k_early, snap_k_fp4, ks_early, snap_s_e8):
    if UnionCacheMode == 2 and tile_seq == 0:
        for early in pl.range(8):
            pos = (b_t_start + tile_begin + early) * TILE_N
            pl.load(k_early[early], snap_k_fp4, [pos, 0], order=[1, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(
                ks_early[early], snap_s_e8, [pos, 0, 0], order=[1, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _stage_query_pairs(s_len, q_begin, q_l1_pair, qs_pair, query, query_scale, l0a_pair, sa_l0_pair):
    # Load all S queries for batch b into L1 once
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.MTE2, event_id=0)
    # Load S query-pair [64, D] FP4 tiles (row ji..ji+1) + pair scales.
    # The last query has no successor pair row, so it loads only its own
    # 32 rows ([32, D] / [32, SCALE_K]) and never over-reads into the
    # next request (or past the end of the query tensor).
    for ji in pl.range(0, s_len):
        row = q_begin + ji
        if ji + 1 < s_len:
            pl.set_validshape(q_l1_pair[ji], [64, LOGICAL_D])
            pl.set_validshape(qs_pair[ji], [64, SCALE_K])
        else:
            pl.set_validshape(q_l1_pair[ji], [32, LOGICAL_D])
            pl.set_validshape(qs_pair[ji], [32, SCALE_K])
        pl.load(q_l1_pair[ji], query, [row * N1, 0])
        pl.load(qs_pair[ji], query_scale, [row * N1, 0, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE1, event_id=0)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=6)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=6)
    for ji in pl.range(0, s_len):
        pl.move(l0a_pair[ji], q_l1_pair[ji])
        pl.move(sa_l0_pair[ji], qs_pair[ji])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=6)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=6)


def _stage_key_panel(tile_seq, buffers, matrix, storage):
    if UnionCacheMode == 2:
        if tile_seq >= 8:
            snap_row_base = buffers.g_tile * TILE_N
            pl.load(
                matrix.k_l1[buffers.buf], storage.snap_k_fp4, [snap_row_base, 0], order=[1, 0],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
            pl.load(
                matrix.ks_l1[buffers.buf], storage.snap_s_e8, [snap_row_base, 0, 0], order=[1, 0],
                l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
            )
    elif UnionCacheMode == 1:
        snap_row_base = buffers.g_tile * TILE_N
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=EV_K_READY + buffers.stage)
        pl.load(matrix.k_l1[buffers.buf], storage.snap_k_fp4, [snap_row_base, 0], order=[1, 0])
        pl.load(matrix.ks_l1[buffers.buf], storage.snap_s_e8, [snap_row_base, 0, 0], order=[1, 0])
        pl.system.set_cross_core(pipe=pl.PipeType.MTE2, event_id=EV_RING_FREE + buffers.stage)
    if UnionCacheMode == 2 and tile_seq < 8:
        pl.move(matrix.l0b[buffers.buf], matrix.k_early[tile_seq])
        pl.move(matrix.sb_l0[buffers.buf], matrix.ks_early[tile_seq])
    else:
        pl.move(matrix.l0b[buffers.buf], matrix.k_l1[buffers.buf])
        pl.move(matrix.sb_l0[buffers.buf], matrix.ks_l1[buffers.buf])


def _issue_query_pairs(s_len, tqm, qk, acc_pair, l0a_pair, l0b, buf, sa_l0_pair, sb_l0, qk_seq):
    skip_next = 0
    for qi in pl.range(0, s_len):
        if skip_next != 0:
            skip_next = 0
        elif (tqm >> qi) & 1 != 0:
            has_pair = _paired_head(qi, s_len, tqm)
            skip_next = has_pair
            qslot = qk_seq & U_QK_MASK
            aslot = qk_seq & 1
            # A singleton has no consumer for the second group of heads.
            live_heads = 64 if has_pair != 0 else 32
            pl.set_validshape(qk[qslot], [live_heads, HALF_TOKENS])
            pl.matmul_mx(acc_pair[aslot], l0a_pair[qi], l0b[buf], sa_l0_pair[qi], sb_l0[buf])
            pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=U_EV_QK_FREE + qslot)
            pl.move(
                qk[qslot], acc_pair[aslot], [0, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0,
                relu_pre_mode=pl.ReluPreMode.NormalRelu,
            )
            pl.move(
                qk[qslot], acc_pair[aslot], [0, HALF_TOKENS], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec1,
                relu_pre_mode=pl.ReluPreMode.NormalRelu,
            )
            pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=U_EV_QK_READY + qslot)
            qk_seq = qk_seq + 1
    return qk_seq


def _dot_request_panels(panel, matrix, storage, u_tqmask_gm, b, qk, tile_seq, qk_seq):
    for t in pl.range(panel.tile_begin, panel.tile_end):
        g_tile = panel.b_t_start + t
        buf = tile_seq & BUF_MASK
        stage = tile_seq & STAGE_MASK
        _stage_key_panel(tile_seq, pl.make_tuple(g_tile=g_tile, buf=buf, stage=stage), matrix, storage)
        tqm = _request_mask(panel.b0_b, panel.lo_b, panel.hi_b, u_tqmask_gm, b, t)
        # 2-query pairing loop. Identical (bit-for-bit) in Cube
        # and Vector so the qk ring / cross-core event sequences match.
        qk_seq = _issue_query_pairs(
            panel.s_len, tqm, qk, matrix.acc_pair, matrix.l0a_pair, matrix.l0b, buf, matrix.sa_l0_pair,
            matrix.sb_l0, qk_seq,
        )
        tile_seq = tile_seq + 1
    return tile_seq, qk_seq


def _produce_request(records, b, panel, matrix, storage, qk, tile_seq, qk_seq):
    b0_b = records.u_len_gm[b, 1]
    lo_b = records.u_len_gm[b, 2]
    hi_b = records.u_len_gm[b, 3]
    q_begin = b * 6
    s_len = 6

    _prefetch_snapshot(
        tile_seq, panel.b_t_start, panel.tile_begin, matrix.k_early, storage.snap_k_fp4, matrix.ks_early,
        storage.snap_s_e8,
    )
    _stage_query_pairs(
        s_len, q_begin, matrix.q_l1_pair, matrix.qs_pair, matrix.query, matrix.query_scale, matrix.l0a_pair,
        matrix.sa_l0_pair,
    )
    tile_seq, qk_seq = _dot_request_panels(
        pl.make_tuple(
            tile_begin=panel.tile_begin, tile_end=panel.tile_end, b_t_start=panel.b_t_start, b0_b=b0_b, lo_b=lo_b,
            hi_b=hi_b, s_len=s_len,
        ),
        matrix,
        storage,
        records.u_tqmask_gm,
        b,
        qk,
        tile_seq,
        qk_seq,
    )
    return tile_seq, qk_seq


def _run_request_cube(worker, records, rt_batch, matrix, storage, qk):
    begin_req, end_req, my_begin, my_end = _worker_bounds(worker, records.u_len_gm, rt_batch)
    tile_seq = 0
    qk_seq = 0
    b_t_start = 0
    for b in pl.range(begin_req, end_req):
        u_len = records.u_len_gm[b, 0]
        n_tiles_b = u_len // 64
        b_t_start, tile_begin, tile_end = _worker_panels(
            worker, records.u_len_gm, b, n_tiles_b, b_t_start, my_begin, my_end
        )
        if tile_end > tile_begin:
            tile_seq, qk_seq = _produce_request(
                records, b, pl.make_tuple(b_t_start=b_t_start, tile_begin=tile_begin, tile_end=tile_end), matrix,
                storage, qk, tile_seq, qk_seq,
            )
        if UnionCacheMode != 2:
            b_t_start = b_t_start + n_tiles_b

    for _qslot in pl.range(0, U_QK_DEPTH):
        pl.system.wait_cross_core(pipe=pl.PipeType.FIX, event_id=U_EV_QK_FREE + _qslot)


def _score_union_cube(u_len_gm, u_tqmask_gm, rt_batch, query, query_scale, snap_k_fp4, snap_s_e8, qk):
    pl.system.bar_all()
    worker = pl.get_block_idx() // pl.get_subblock_num()
    # Load each 64-row query pair in NZ layout. Concatenating 32-row L1
    # aliases would change the ordering of the two halves.
    q_l1_pair = _make_q_l1_pair()
    qs_pair = _make_qs_pair()
    k_early = _make_k_early()
    ks_early = _make_ks_early()
    k_l1 = _make_k_l1()
    ks_l1 = _make_ks_l1()
    l0a_pair = _make_l0a_pair()
    sa_l0_pair = _make_sa_l0_pair()
    l0b = _make_l0b()
    sb_l0 = _make_sb_l0()
    acc_pair = _make_acc_pair()
    if UnionCacheMode != 2:
        for _slot in pl.range(0, STAGE_DEPTH):
            pl.system.set_cross_core(pipe=pl.PipeType.MTE2, event_id=EV_RING_FREE + _slot)
    pl.set_validshape(q_l1_pair, [64, LOGICAL_D])
    pl.set_validshape(qs_pair, [64, SCALE_K])
    pl.set_validshape(k_early, [LOGICAL_D, TILE_N])
    pl.set_validshape(ks_early, [SCALE_K, TILE_N])
    pl.set_validshape(k_l1, [LOGICAL_D, TILE_N])
    pl.set_validshape(ks_l1, [SCALE_K, TILE_N])
    pl.set_validshape(l0a_pair, [64, LOGICAL_D])
    pl.set_validshape(sa_l0_pair, [64, SCALE_K])
    pl.set_validshape(l0b, [LOGICAL_D, TILE_N])
    pl.set_validshape(sb_l0, [SCALE_K, TILE_N])
    pl.set_validshape(acc_pair, [64, TILE_N])

    _run_request_cube(
        worker,
        pl.make_tuple(u_len_gm=u_len_gm, u_tqmask_gm=u_tqmask_gm),
        rt_batch,
        pl.make_tuple(
            k_early=k_early, ks_early=ks_early, q_l1_pair=q_l1_pair, qs_pair=qs_pair, query=query,
            query_scale=query_scale, l0a_pair=l0a_pair, sa_l0_pair=sa_l0_pair, k_l1=k_l1, ks_l1=ks_l1, l0b=l0b,
            sb_l0=sb_l0, acc_pair=acc_pair,
        ),
        pl.make_tuple(snap_k_fp4=snap_k_fp4, snap_s_e8=snap_s_e8),
        qk,
    )


def _row_panel_offset(half_b, qi, lo_b, hi_b, t_abs, b0_b, u_len_gm, b):
    my_half_tiles = 0
    if half_b > 0:
        if qi < half_b:
            my_half_tiles = lo_b
        else:
            my_half_tiles = hi_b
    if t_abs < b0_b:
        row_t = t_abs
    elif t_abs < b0_b + lo_b:
        row_t = t_abs
    elif t_abs < b0_b + lo_b + hi_b:
        row_t = b0_b + (t_abs - (b0_b + lo_b))
    else:
        row_t = b0_b + my_half_tiles + (t_abs - u_len_gm[b, 4 + 2 * qi])
    return row_t


def _reduce_query_pair(panel, buffers, qk, records):
    kslot = 0
    pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=U_EV_QK_READY + panel.qslot)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=4)
    if buffers.has_pair != 0:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=5)
        _reduce_both_rows(
            qk[panel.qslot], buffers.w_bf16_grp[buffers.qi], buffers.w_bf16_grp[buffers.qi + 1],
            buffers.kscratch[0], buffers.kscratch[1],
        )
    else:
        _reduce_heads_norelu_vf(qk[panel.qslot], buffers.w_bf16_grp[buffers.qi], buffers.kscratch[0], 0, 0)
    row_t = _row_panel_offset(
        panel.half_b, buffers.qi, panel.lo_b, panel.hi_b, buffers.t_abs, panel.b0_b, records.u_len_gm, buffers.b
    )
    pl.store(
        records.u_key_gm, buffers.kscratch[kslot],
        [(panel.q_begin + buffers.qi) * UNION_ROW_TILES * 2 + row_t * 2 + buffers.sub, 0],
    )
    pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=4)
    if buffers.has_pair != 0:
        qj = buffers.qi + 1
        row_tj = row_t
        kslot_j = 1
        pl.store(
            records.u_key_gm, buffers.kscratch[kslot_j],
            [(panel.q_begin + qj) * UNION_ROW_TILES * 2 + row_tj * 2 + buffers.sub, 0],
        )
        pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=5)
    pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=U_EV_QK_FREE + panel.qslot)


def _consume_query_pairs(panel, buffers, qk, records, qk_seq):
    skip_next = 0
    for qi in pl.range(0, panel.s_len):
        if skip_next != 0:
            skip_next = 0
        elif (buffers.tqm >> qi) & 1 != 0:
            has_pair = _paired_head(qi, panel.s_len, buffers.tqm)
            skip_next = has_pair
            qslot = qk_seq & U_QK_MASK

            _reduce_query_pair(
                pl.make_tuple(
                    qslot=qslot, half_b=panel.half_b, lo_b=panel.lo_b, hi_b=panel.hi_b, b0_b=panel.b0_b,
                    q_begin=panel.q_begin,
                ),
                pl.make_tuple(
                    has_pair=has_pair, w_bf16_grp=buffers.w_bf16_grp, qi=qi, kscratch=buffers.kscratch,
                    t_abs=buffers.t_abs, b=buffers.b, sub=buffers.sub,
                ),
                qk,
                records,
            )
            qk_seq = qk_seq + 1
    return qk_seq


def _publish_first_tile(panel, storage, k_mode, buffers):
    stage = (panel.tile_seq + panel.local_t) & STAGE_MASK
    dest_row = (panel.b_t_start + panel.c_begin + panel.local_t) * ROWS_PER_STAGE + panel.sub_base
    k_dst = storage.snap_k512
    s_dst = storage.snap_s32
    if k_mode == 1:
        _union_stage_tile_pa(
            buffers.pa_pair, buffers.ring, buffers.phys64.current(), storage.k_ptr, k_dst, s_dst, panel.local_t,
            stage, dest_row, False,
        )
    else:
        _union_stage_tile_pa(
            buffers.pa_pair, buffers.ring, buffers.phys64.current(), storage.k_ptr, k_dst, s_dst, panel.local_t,
            stage, dest_row, True,
        )


def _load_address_chunk(records, panel, buffers, matrix, extent):
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=SY_V_TO_MTE2)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=SY_V_TO_MTE2)
    pl.set_validshape(records.u_blk_chunk, [1, panel.c_blocks])
    pl.load(records.u_blk_chunk.current(), records.u_blk_gm, [buffers.b, panel.c_begin * BLOCKS_PER_TILE])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=SY_MTE2_TO_V)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=SY_MTE2_TO_V)
    _union_u16_to_i32_vf(records.cand_chunk.current(), records.u_blk_chunk.current(), panel.c_blocks)
    _prepare_addresses32_pow2_vf(
        buffers.phys.current(), records.cand_chunk.current(), buffers.table.current(), panel.c_blocks,
        matrix.key_stride_lo, matrix.key_stride_hi, panel.c_tiles, panel.sub_base, extent.rt_blocks_per_page,
        extent.rt_page_param,
    )
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=SY_V_TO_S)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=SY_V_TO_S)
    k_stream = pl.min(1, pl.max(0, buffers.actual_k // PA_CANDIDATE_BLOCK_SIZE - 4 * records.u_len_gm[buffers.b, 24]))
    k_mode = buffers.addr_w32 + 2 * k_stream
    return k_mode


def _stage_request_weights(s_len, w_bf16_grp, weights, q_begin, tile_seq, table, rt_table_width, block_table, b):
    # The same UB addresses hold the next request's weights.
    # Order the MTE2 overwrite after the previous request's reductions.
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=SY_V_TO_MTE2)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=SY_V_TO_MTE2)
    # Load weights for all S queries of batch b
    for qi in pl.range(0, s_len):
        pl.set_validshape(w_bf16_grp[qi], [1, 32])
        pl.load(w_bf16_grp[qi], weights, [q_begin + qi, 0])
    if UnionCacheMode == 2 and tile_seq == 0:
        # Head weights are ready before FP4 packing. Join the
        # Cube K prefetch once, before the first query is used.
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    else:
        pl.system.bar_all()
    # Load block table for batch b (mode != 2)
    if UnionCacheMode == 1:
        pl.set_validshape(table, [1, rt_table_width])
        pl.load(table.current(), block_table, [b, 0])


def _consume_request_chunks(panel, records, buffers, matrix, extent, storage, qk, tile_seq, qk_seq):
    # REUSE consumes the complete slice in one pass. Its end
    # fits in the eight-bit tile field of the published plan.
    chunk_tiles = 256 if UnionCacheMode == 2 else UNION_CHUNK_TILES
    for c_begin in pl.range(panel.tile_begin, panel.tile_end, chunk_tiles):
        c_end = pl.min(panel.tile_end, c_begin + chunk_tiles)
        c_tiles = c_end - c_begin
        c_blocks = c_tiles * BLOCKS_PER_TILE
        if UnionCacheMode != 2:
            k_mode = _load_address_chunk(
                records,
                pl.make_tuple(c_blocks=c_blocks, c_begin=c_begin, c_tiles=c_tiles, sub_base=panel.sub_base),
                buffers, matrix, extent,
            )
        for local_t in pl.range(0, c_tiles + 1):
            if UnionCacheMode != 2 and local_t < c_tiles:
                _publish_first_tile(
                    pl.make_tuple(
                        tile_seq=tile_seq, local_t=local_t, b_t_start=panel.b_t_start, c_begin=c_begin,
                        sub_base=panel.sub_base,
                    ),
                    storage,
                    k_mode,
                    buffers,
                )
            if local_t > 0:
                pt = local_t - 1
                t_abs = c_begin + pt
                tqm = _request_mask(panel.b0_b, panel.lo_b, panel.hi_b, records.u_tqmask_gm, buffers.b, t_abs)
                # 2-query pairing loop (bit-for-bit mirrors the Cube).
                # qslot (qk ring) advances per MMA/pair; kslot (kscratch) is 0
                # for query qi and 1 for query qi+1. These two stores
                # complete before their respective buffers are overwritten.
                qk_seq = _consume_query_pairs(
                    panel,
                    pl.make_tuple(
                        tqm=tqm, w_bf16_grp=buffers.w_bf16_grp, kscratch=buffers.kscratch, t_abs=t_abs, b=buffers.b,
                        sub=buffers.sub,
                    ),
                    qk,
                    records,
                    qk_seq,
                )
        tile_seq = tile_seq + c_tiles
    return tile_seq, qk_seq


def _consume_request(records, buffers, extent, state, panel, matrix, storage, tile_seq, qk_seq):
    b0_b = records.u_len_gm[buffers.b, 1]
    lo_b = records.u_len_gm[buffers.b, 2]
    hi_b = records.u_len_gm[buffers.b, 3]
    q_begin = buffers.b * 6
    s_len = 6
    half_b = 3

    actual_k = extent.rt_k_capacity
    if UnionCacheMode != 2:
        if extent.rt_has_seq_k != 0:
            actual_k = pl.getval(buffers.seq_k, buffers.b)

    _stage_request_weights(
        s_len, buffers.w_bf16_grp, state.weights, q_begin, tile_seq, buffers.table, extent.rt_table_width,
        buffers.block_table, buffers.b,
    )

    tile_seq, qk_seq = _consume_request_chunks(
        pl.make_tuple(
            tile_begin=panel.tile_begin, tile_end=panel.tile_end, sub_base=panel.sub_base,
            b_t_start=panel.b_t_start, b0_b=b0_b, lo_b=lo_b, hi_b=hi_b, s_len=s_len, half_b=half_b, q_begin=q_begin,
        ),
        records,
        pl.make_tuple(
            b=buffers.b, phys=buffers.phys, table=buffers.table, actual_k=actual_k, addr_w32=buffers.addr_w32,
            pa_pair=buffers.pa_pair, ring=buffers.ring, phys64=buffers.phys64, w_bf16_grp=buffers.w_bf16_grp,
            kscratch=buffers.kscratch, sub=buffers.sub,
        ),
        matrix,
        extent,
        storage,
        state.qk,
        tile_seq,
        qk_seq,
    )
    return tile_seq, qk_seq


def _run_request_vector(panel, records, extent, buffers, state, matrix, storage):
    begin_req, end_req, my_begin, my_end = _worker_bounds(panel.worker, records.u_len_gm, extent.rt_batch)
    tile_seq = 0
    qk_seq = 0
    b_t_start = 0
    for b in pl.range(begin_req, end_req):
        u_len = records.u_len_gm[b, 0]
        n_tiles_b = u_len // 64
        b_t_start, tile_begin, tile_end = _worker_panels(
            panel.worker, records.u_len_gm, b, n_tiles_b, b_t_start, my_begin, my_end
        )
        if tile_end > tile_begin:
            tile_seq, qk_seq = _consume_request(
                records,
                pl.make_tuple(
                    b=b, seq_k=buffers.seq_k, w_bf16_grp=buffers.w_bf16_grp, table=buffers.table,
                    block_table=buffers.block_table, phys=buffers.phys, addr_w32=buffers.addr_w32,
                    pa_pair=buffers.pa_pair, ring=buffers.ring, phys64=buffers.phys64, kscratch=buffers.kscratch,
                    sub=buffers.sub,
                ),
                extent,
                state,
                pl.make_tuple(tile_begin=tile_begin, tile_end=tile_end, sub_base=panel.sub_base, b_t_start=b_t_start),
                matrix,
                storage,
                tile_seq,
                qk_seq,
            )
        if UnionCacheMode != 2:
            b_t_start = b_t_start + n_tiles_b

    if UnionCacheMode != 2:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=6)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=7)
        for _slot in pl.range(0, STAGE_DEPTH):
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=EV_RING_FREE + _slot)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=4)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=5)
    pl.system.bar_all()


def _score_union_vector(extent, records, buffers, state, storage):
    pl.system.bar_all()
    aiv = pl.get_block_idx()
    sub_num = pl.get_subblock_num()
    worker = aiv // sub_num
    sub = aiv % sub_num
    sub_base = sub * BLOCKS_PER_AIV
    table_cached = extent.rt_table_cached
    addr_w32 = extent.rt_addr32 * table_cached
    key_stride_lo = extent.rt_key_stride & 4294967295
    key_stride_hi = extent.rt_key_stride >> 32

    # Gather and score buffers share a single UB layout.
    ring = _make_ring()
    pa_pair = _make_pa_pair()
    kscratch = _make_kscratch()
    cand_chunk = _make_cand_chunk()
    u_blk_chunk = _make_u_blk_chunk()
    phys = _make_phys()
    phys64 = _make_phys64()
    table = _make_table()
    w_bf16_grp = _make_w_bf16_grp()

    if UnionCacheMode != 2:
        pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=6)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=7)
    for _qslot in pl.range(0, U_QK_DEPTH):
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=U_EV_QK_FREE + _qslot)
    pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=4)
    pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=5)

    _run_request_vector(
        pl.make_tuple(worker=worker, sub_base=sub_base),
        pl.make_tuple(
            u_len_gm=records.u_len_gm, u_blk_chunk=u_blk_chunk, u_blk_gm=records.u_blk_gm, cand_chunk=cand_chunk,
            u_tqmask_gm=records.u_tqmask_gm, u_key_gm=records.u_key_gm,
        ),
        extent,
        pl.make_tuple(
            seq_k=buffers.seq_k, w_bf16_grp=w_bf16_grp, table=table, block_table=buffers.block_table, phys=phys,
            addr_w32=addr_w32, pa_pair=pa_pair, ring=ring, phys64=phys64, kscratch=kscratch, sub=sub,
        ),
        state,
        pl.make_tuple(key_stride_lo=key_stride_lo, key_stride_hi=key_stride_hi),
        storage,
    )


def _make_qk():
    qk = pl.make_tile_group(
        type=pl.TileType(
            shape=[64, HALF_TOKENS], valid_shape=[-1, -1], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec,
        ),
        addrs=_U_LAYOUT["qk"],
        mutex_ids=None,
        depth=U_QK_DEPTH,
    )
    return qk


def _request_cube_views(snap_ptr, rt_total_q, snap_s_base, q_ptr, qs_ptr, u_len_gm, u_tqmask_gm, rt_batch, qk):
    snap_k_fp4 = pl.make_tensor(
        pl.make_ptr(snap_ptr, pl.DT_FP4E2M1), [rt_total_q * MAX_TOKENS, LOGICAL_D], [LOGICAL_D, 1],
        dtype=pl.DT_FP4E2M1,
    )
    snap_s_e8 = pl.make_tensor(
        pl.make_ptr(snap_s_base, pl.DT_FP8E8M0), [rt_total_q * MAX_TOKENS, 2, 2], [4, 2, 1], dtype=pl.DT_FP8E8M0,
    )
    query = pl.make_tensor(
        pl.make_ptr(q_ptr, pl.DT_FP4E2M1), [rt_total_q * N1, LOGICAL_D], [LOGICAL_D, 1], dtype=pl.DT_FP4E2M1,
    )
    query_scale = pl.make_tensor(
        pl.make_ptr(qs_ptr, pl.DT_FP8E8M0), [rt_total_q * N1, 2, 2], [4, 2, 1], dtype=pl.DT_FP8E8M0,
    )
    _score_union_cube(u_len_gm, u_tqmask_gm, rt_batch, query, query_scale, snap_k_fp4, snap_s_e8, qk)


def _request_vector_views(storage, extent, records, qk):
    snap_k512 = pl.make_tensor(
        storage.snap_ptr, [extent.rt_total_q * PA_CANDIDATE_CAPACITY, KEY_BLOCK_BYTES], [KEY_BLOCK_BYTES, 1],
        dtype=pl.DT_UINT8,
    )
    snap_s32 = pl.make_tensor(
        storage.snap_s_base, [extent.rt_total_q * PA_CANDIDATE_CAPACITY, SCALE_BLOCK_BYTES], [SCALE_BLOCK_BYTES, 1],
        dtype=pl.DT_UINT8,
    )
    u_blk_gm = pl.make_tensor(
        pl.make_ptr(pl.addptr(storage.ws_umeta_ptr, records.u_blk_off), pl.DT_UINT16),
        [extent.rt_batch, UNION_MAX_BLOCKS], [UNION_MAX_BLOCKS, 1], dtype=pl.DT_UINT16,
    )
    u_key_gm = pl.make_tensor(
        pl.make_ptr(pl.addptr(storage.ws_union_ptr, records.u_key_off), pl.DT_UINT16),
        [extent.rt_total_q * UNION_ROW_TILES * 2, HALF_TOKENS], [HALF_TOKENS, 1], dtype=pl.DT_UINT16,
    )
    weights = pl.make_tensor(pl.make_ptr(storage.w_ptr, pl.DT_BF16), [extent.rt_total_q, N1], [N1, 1], dtype=pl.DT_BF16)
    seq_k = pl.make_tensor(pl.make_ptr(storage.seq_k_ptr, pl.DT_INT32), [extent.rt_batch], [1], dtype=pl.DT_INT32)
    block_table = pl.make_tensor(
        pl.make_ptr(storage.table_ptr, pl.DT_INT32), [extent.rt_batch, extent.rt_table_pitch],
        [extent.rt_table_pitch, 1], dtype=pl.DT_INT32,
    )
    _score_union_vector(
        extent,
        pl.make_tuple(u_len_gm=records.u_len_gm, u_blk_gm=u_blk_gm, u_tqmask_gm=records.u_tqmask_gm, u_key_gm=u_key_gm),
        pl.make_tuple(seq_k=seq_k, block_table=block_table), pl.make_tuple(weights=weights, qk=qk),
        pl.make_tuple(snap_k512=snap_k512, snap_s32=snap_s32, k_ptr=storage.k_ptr),
    )


def _score_native_union(
    q_ptr,
    k_ptr,
    w_ptr,
    qs_ptr,
    seq_k_ptr,
    table_ptr,
    snap_ptr,
    ws_union_ptr,
    tiling,
):
    ws_umeta_ptr = pl.addptr(snap_ptr, NATIVE_CACHE_BYTES)

    snap_k_bytes = tiling.rt_total_q * PA_CANDIDATE_CAPACITY * KEY_BLOCK_BYTES
    snap_s_base = pl.addptr(snap_ptr, snap_k_bytes)

    u_tqmask_gm = pl.make_tensor(
        pl.make_ptr(pl.addptr(ws_umeta_ptr, NATIVE_TILE_MASK), pl.DT_UINT16), [tiling.rt_batch, UNION_MAX_TILES],
        [UNION_MAX_TILES, 1], dtype=pl.DT_UINT16,
    )
    u_len_gm = pl.make_tensor(
        pl.make_ptr(pl.addptr(ws_umeta_ptr, NATIVE_LENGTH), pl.DT_INT32), [tiling.rt_batch, 64], [64, 1],
        dtype=pl.DT_INT32,
    )

    # ---- Shared UB tiles for the QK ring ----
    qk = _make_qk()

    # Cube produces paired QK tiles.
    with pl.section_cube():
        _request_cube_views(
            snap_ptr, tiling.rt_total_q, snap_s_base, q_ptr, qs_ptr, u_len_gm, u_tqmask_gm, tiling.rt_batch, qk
        )

    # The vector cores gather K on FIRST and reduce both queries in DMA order.
    with pl.section_vector():
        _request_vector_views(
            pl.make_tuple(
                snap_ptr=snap_ptr, snap_s_base=snap_s_base, ws_umeta_ptr=ws_umeta_ptr, ws_union_ptr=ws_union_ptr,
                w_ptr=w_ptr, seq_k_ptr=seq_k_ptr, table_ptr=table_ptr, k_ptr=k_ptr,
            ),
            tiling,
            pl.make_tuple(u_blk_off=NATIVE_BLK, u_key_off=NATIVE_SCORE, u_len_gm=u_len_gm, u_tqmask_gm=u_tqmask_gm),
            qk,
        )
