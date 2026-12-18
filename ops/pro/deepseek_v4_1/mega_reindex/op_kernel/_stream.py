# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Stream current or cached K panels and score compact rows."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from ._score import _clear_score_tile, _dot_wide
from ._pages import _mask_scores_multi, _score_heads_multi
from ._tiles import _ub_bf16_tiles, _ub_int32_tiles, _ub_uint8_tiles

if TYPE_CHECKING:
    from ._tiling import CachePA


def _short_live_tiles(length, compact, count_view, row, col, count):
    limit = length
    if compact != 0:
        count_r = count_view[row]
        if count_r >= 0 and count_r <= 2048:
            limit = count_r * 8
        else:
            limit = 0
    live = 0
    if col < limit:
        live = pl.min(count, (limit - col + 127) // 128)
    return live


def _clear_short_tiles(acc0, score_tiles, first, count):
    so = acc0.current()
    _clear_score_tile(so)
    pl.store(score_tiles, so, [first, 0])
    if 1 < count:
        pl.store(score_tiles, so, [first + 1, 0])
    if 2 < count:
        pl.store(score_tiles, so, [first + 2, 0])
    if 3 < count:
        pl.store(score_tiles, so, [first + 3, 0])


def _load_dot_tiles(d0, d1, d2, d3, dot_view, first, live):
    if live > 0:
        pl.load(d0, dot_view, [first + 0, 0])
    if live > 1:
        pl.load(d1, dot_view, [first + 1, 0])
    if live > 2:
        pl.load(d2, dot_view, [first + 2, 0])
    if live > 3:
        pl.load(d3, dot_view, [first + 3, 0])


def _load_short_metadata(sw, mk, vs, weight_view, mask_rows, visible_ptr, rows, row, count, col):
    pl.load(sw, weight_view, [row, 0])
    pl.set_validshape(mk, [1, count * 16])
    pl.load(mk, mask_rows, [row, col // 8])
    pl.set_validshape(vs, [1, 1])
    pl.load(vs, pl.make_tensor(visible_ptr, [rows]), [row])


def _stream_prior_panel(tick, addr_tile, packed, buf, prior_key_ptr, prior_scale_ptr):
    pos = tick * 64 + pl.get_subblock_idx() * 32
    r = 0
    while r < 32:
        source = pl.astype(pl.getval(addr_tile, pos + r), pl.DT_INT64)
        if source >= 2147483648:
            src = pl.make_tensor(pl.addptr(packed, (source - 2147483648) * 8), [1, 544])
            pl.load(buf[r:r + 1, 0:544], src, [0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            r = r + 1
        else:
            # 96 rows need 18 bits per record ID.
            size = (source >> 18) + 1
            source = source & 262143
            pk = pl.make_tensor(pl.addptr(prior_key_ptr, (source - 1) * 512), [size, 512])
            ps = pl.make_tensor(pl.addptr(prior_scale_ptr, (source - 1) * 32), [size, 32])
            # Prior records are read once. Reserve L2 for the current panels.
            pl.load(buf[r:r + size, 0:512], pk, [0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(buf[r:r + size, 512:544], ps, [0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            r = r + size


def _stream_current_panel(addr_tile, tick, packed, buf):
    for r in pl.range(0, 32, 2):
        addr = (pl.astype(pl.getval(addr_tile, tick * 64 + pl.get_subblock_idx() * 32 + r), pl.DT_INT64) - 1) * 8
        nxt = (pl.astype(pl.getval(addr_tile, tick * 64 + pl.get_subblock_idx() * 32 + r + 1), pl.DT_INT64) - 1) * 8
        gap = nxt - addr
        if gap >= 544 and gap < 2147483647:
            src = pl.make_tensor(pl.addptr(packed, addr), [2, 544], [gap, 1])
            pl.load(buf[r:r + 2, 0:544], src, [0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
        else:
            one = pl.make_tensor(pl.addptr(packed, addr), [1, 544])
            two = pl.make_tensor(pl.addptr(packed, nxt), [1, 544])
            pl.load(buf[r:r + 1, 0:544], one, [0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
            pl.load(buf[r + 1:r + 2, 0:544], two, [0, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)


def _stream_panel(
    tick, pipe_raw, use_prior, addr_tile, packed, prior_key_ptr, prior_scale_ptr, pipe_data, single, pipe_scales
):
    index = tick % 2
    buf = pipe_raw[index]
    if index == 0:
        pl.system.mutex_lock(pipe=pl.PipeType.MTE2, mutex_id=30)
    else:
        pl.system.mutex_lock(pipe=pl.PipeType.MTE2, mutex_id=31)
    if CachePA == 1 and use_prior != 0:
        _stream_prior_panel(tick, addr_tile, packed, buf, prior_key_ptr, prior_scale_ptr)
    else:
        _stream_current_panel(addr_tile, tick, packed, buf)
    if index == 0:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE2, mutex_id=30)
    else:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE2, mutex_id=31)
    if index == 0:
        pl.system.mutex_lock(pipe=pl.PipeType.MTE3, mutex_id=30)
    else:
        pl.system.mutex_lock(pipe=pl.PipeType.MTE3, mutex_id=31)
    pl.store(
        pipe_data, buf[0:32, 0:512], [single * 2048 + tick * 64 + pl.get_subblock_idx() * 32, 0],
        l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
    )
    pl.store(
        pipe_scales, buf[0:32, 512:544], [single * 2048 + tick * 64 + pl.get_subblock_idx() * 32, 0],
        l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
    )
    if index == 0:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE3, mutex_id=30)
    else:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE3, mutex_id=31)


def _reduce_short_rows(dots_ptr, rows, width, weights, counts, score_ptr, mask_ptr, length, compact, visible_ptr):
    dot0 = _ub_bf16_tiles(1, 4096, 0, 1)
    dot1 = _ub_bf16_tiles(1, 4096, 8192, 1)
    dot2 = _ub_bf16_tiles(1, 4096, 16384, 1)
    dot3 = _ub_bf16_tiles(1, 4096, 24576, 1)
    # Four adjacent 128-token reductions share one contiguous UB panel.
    panels = _ub_bf16_tiles(1, 512, 32768, 1)
    acc0 = _ub_bf16_tiles(1, 128, 32768, 1)
    wt_group = _ub_bf16_tiles(1, 32, 36864, 1)
    mask_group = _ub_uint8_tiles(1, 64, 37120, 1)
    vis_group = _ub_int32_tiles(1, 8, 37376, 1)
    dot_view = pl.make_tensor(dots_ptr, [rows * (width // 128), 4096])
    weight_view = pl.make_tensor(weights, [rows, 32])
    count_view = pl.make_tensor(counts, [rows])
    score_tiles = pl.make_tensor(score_ptr, [rows * (width // 128), 128])
    mask_rows = pl.make_tensor(mask_ptr, [rows, width // 8])
    tpr = width // 128
    chunks_per_row = (tpr + 3) // 4
    for chunk in pl.range(pl.get_block_idx(), rows * chunks_per_row, pl.get_block_num() * pl.get_subblock_num()):
        row = chunk // chunks_per_row
        first_tile = chunk % chunks_per_row * 4
        first = row * tpr + first_tile
        col = first_tile * 128
        count = pl.min(4, tpr - first_tile)
        live = _short_live_tiles(length, compact, count_view, row, col, count)
        if live > 0:
            d0 = dot0.current()
            d1 = dot1.current()
            d2 = dot2.current()
            d3 = dot3.current()
            accumulated = panels.current()
            sw = wt_group.current()
            mk = mask_group.current()
            vs = vis_group.current()
            _load_dot_tiles(d0, d1, d2, d3, dot_view, first, live)
            _load_short_metadata(sw, mk, vs, weight_view, mask_rows, visible_ptr, rows, row, count, col)
            _score_heads_multi(d0, d1, d2, d3, sw, accumulated)
            _mask_scores_multi[512](
                accumulated, pl.make_tensor(pl.addptr(score_ptr, row * width + col), [512]), mk, vs, col,
                count, live, compact,
            )
        else:
            _clear_short_tiles(acc0, score_tiles, first, count)


def _score_stream_cube(buffers, length, query, reuse_pa):
    cube_slot = buffers.slot_id
    for tile in pl.range(buffers.start, buffers.stop):
        col = tile * 512
        if buffers.stream_k:
            if tile % 2 == 0:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=7)
            else:
                pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=8)
        _dot_wide(
            col,
            buffers.src_row,
            length,
            pl.make_tuple(key=query.keys, ks=query.key_scales),
            pl.make_tuple(
                query_l0=buffers.q0, query_scale_l0=buffers.s0, bx=buffers.wide_keys, bsx=buffers.wide_key_scales,
                lb=buffers.wide_right, pb=buffers.wide_right_scale, acc=buffers.wide_acc,
            ),
            buffers.compact_dots,
            pl.make_tuple(slot_id=cube_slot, key_slot=cube_slot),
            True,
            reuse_pa,
        )
        cube_slot = 1 - cube_slot
