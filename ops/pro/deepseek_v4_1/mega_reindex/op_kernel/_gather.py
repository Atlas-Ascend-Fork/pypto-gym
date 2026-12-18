# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Copy PA records, reusing validated prior snapshots when available."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from ._union import NATIVE_CACHE_BYTES, NATIVE_LENGTH, NATIVE_REMAP_OFF
from ._score import _compact_tile_count, _copy_pa_payload_to_nz
from ._pages import (
    _clear_payload,
    _copy_record,
    _gather_addressed,
    _gather_compact_from_prior,
    _gather_compact_records,
    _gather_compact_records_pa128,
    _gather_compact_records_pa128_shared,
    _gather_records,
    _gather_short_pages,
    _load_paired_records,
    _remap_request_panel,
    _resolve_prior_panel,
)
from ._tiles import _ub_uint8_tiles

if TYPE_CHECKING:
    from ._tiling import CachePA, GroupScore, SharedCache, ShortKV


def _load_pair_panel(buf, packed, address_panel, panel):
    address_descriptors = pl.reinterpret(address_panel, shape=[1, 2048], dtype=pl.DT_UINT64)
    _load_paired_records(buf[0:2, 0:544], packed, address_descriptors, panel * 16 + 0)
    _load_paired_records(buf[2:4, 0:544], packed, address_descriptors, panel * 16 + 1)
    _load_paired_records(buf[4:6, 0:544], packed, address_descriptors, panel * 16 + 2)
    _load_paired_records(buf[6:8, 0:544], packed, address_descriptors, panel * 16 + 3)
    _load_paired_records(buf[8:10, 0:544], packed, address_descriptors, panel * 16 + 4)
    _load_paired_records(buf[10:12, 0:544], packed, address_descriptors, panel * 16 + 5)
    _load_paired_records(buf[12:14, 0:544], packed, address_descriptors, panel * 16 + 6)
    _load_paired_records(buf[14:16, 0:544], packed, address_descriptors, panel * 16 + 7)
    _load_paired_records(buf[16:18, 0:544], packed, address_descriptors, panel * 16 + 8)
    _load_paired_records(buf[18:20, 0:544], packed, address_descriptors, panel * 16 + 9)
    _load_paired_records(buf[20:22, 0:544], packed, address_descriptors, panel * 16 + 10)
    _load_paired_records(buf[22:24, 0:544], packed, address_descriptors, panel * 16 + 11)
    _load_paired_records(buf[24:26, 0:544], packed, address_descriptors, panel * 16 + 12)
    _load_paired_records(buf[26:28, 0:544], packed, address_descriptors, panel * 16 + 13)
    _load_paired_records(buf[28:30, 0:544], packed, address_descriptors, panel * 16 + 14)
    _load_paired_records(buf[30:32, 0:544], packed, address_descriptors, panel * 16 + 15)


def _unaligned_visible(block_mask, addresses, owner, slot):
    active = 1
    if block_mask[owner, slot] == 0:
        active = 0
        if addresses[owner, 2048] != 0 and block_mask[owner ^ 1, slot] != 0:
            active = 1
    return active


def _copy_pair_panel(
    gathered_tiles, index, address_panel, packed, panel, payload_tiles, key_out, pair, start, scale_out
):
    buf = gathered_tiles[index]
    if index == 0:
        pl.system.mutex_lock(pipe=pl.PipeType.MTE2, mutex_id=30)
    else:
        pl.system.mutex_lock(pipe=pl.PipeType.MTE2, mutex_id=31)
    _load_pair_panel(buf, packed, address_panel, panel)
    if index == 0:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE2, mutex_id=30)
        pl.system.mutex_lock(pipe=pl.PipeType.MTE3, mutex_id=30)
    else:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE2, mutex_id=31)
        pl.system.mutex_lock(pipe=pl.PipeType.MTE3, mutex_id=31)
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=1)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=1)
    nz_payload = payload_tiles[index]
    if index == 0:
        pl.system.mutex_lock(pipe=pl.PipeType.V, mutex_id=26)
    else:
        pl.system.mutex_lock(pipe=pl.PipeType.V, mutex_id=27)
    source_words = pl.reinterpret(buf, shape=[32, 136], dtype=pl.DT_UINT32)
    _copy_pa_payload_to_nz(source_words, nz_payload)
    if index == 0:
        pl.system.mutex_unlock(pipe=pl.PipeType.V, mutex_id=26)
        pl.system.mutex_lock(pipe=pl.PipeType.MTE3, mutex_id=26)
    else:
        pl.system.mutex_unlock(pipe=pl.PipeType.V, mutex_id=27)
        pl.system.mutex_lock(pipe=pl.PipeType.MTE3, mutex_id=27)
    pl.store(key_out, nz_payload, [pair * 128 + start // 32, 0])
    if index == 0:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE3, mutex_id=26)
    else:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE3, mutex_id=27)
    pl.store(scale_out, buf[0:32, 512:544], [pair * 4096 + start, 0])
    if index == 0:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE3, mutex_id=30)
    else:
        pl.system.mutex_unlock(pipe=pl.PipeType.MTE3, mutex_id=31)


def _gather_pairs(key_ptr, ks_ptr, pair_addresses, pair_lengths, packed):
    gathered_tiles = pl.make_tile_group(
        type=pl.TileType(shape=[32, 544], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
        addrs=[0x9800, 0xFC00], depth=2, mutex_ids=None,
    )
    payload_tiles = pl.make_tile_group(
        type=pl.TileType(shape=[1, 4096], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addrs=[0x28000, 0x2C000], depth=2, mutex_ids=None,
    )
    key_out = pl.make_tensor(pl.make_ptr(key_ptr, pl.DT_UINT32), [96 * 64, 4096])
    scale_out = pl.make_tensor(ks_ptr, [96 * 2048, 32])
    plan = pl.make_tensor(pair_addresses, [48, 4096])
    address_panel = pl.make_tile(
        pl.TileType(shape=[1, 4096], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x4000
    )
    lengths = pl.make_tensor(pair_lengths, [48])
    crews = pl.get_block_num() * pl.get_subblock_num()
    lane = pl.get_block_idx()
    selector = 0
    total = 0
    for pair in pl.range(48):
        total = total + (lengths[pair] + 31) // 32
    begin_panel = lane * total // crews
    end_panel = (lane + 1) * total // crews
    cursor = 0
    for pair in pl.range(48):
        pair_size = lengths[pair]
        panel_count = (pair_size + 31) // 32
        first_panel = pl.max(0, begin_panel - cursor)
        last_panel = pl.min(panel_count, end_panel - cursor)
        cursor = cursor + panel_count
        if first_panel < last_panel:
            pl.load(address_panel, plan, [pair, 0])
            pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=2)
            pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=2)
        for panel in pl.range(first_panel, last_panel):
            start = panel * 32
            index = selector
            selector = 1 - selector
            _copy_pair_panel(
                gathered_tiles, index, address_panel, packed, panel, payload_tiles, key_out, pair, start, scale_out
            )
        if first_panel < last_panel:
            pl.system.sync_src(set_pipe=pl.PipeType.S, wait_pipe=pl.PipeType.MTE2, event_id=2)
            pl.system.sync_dst(set_pipe=pl.PipeType.S, wait_pipe=pl.PipeType.MTE2, event_id=2)


def _page_layout(page, stride_words, pool):
    # The 8 GiB alignment check bounds 32-bit word offsets. AIVs reuse
    # the same page geometry for all their record groups.
    layout = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x10000
    )
    pl.setval(layout, 0, page // 8)
    pl.setval(layout, 1, pl.astype(stride_words, pl.DT_INT32))
    pl.setval(layout, 2, pool)
    pl.system.bar_all()
    return layout


def _gather_short(shape, selection, output):
    total = shape.batches * (shape.length // 8)
    # The launcher bounds all storage offsets to less than 2**31 words.
    records_per_batch = pl.astype(shape.length // 8, pl.DT_UINT32)
    layout = _page_layout(shape.page, shape.page_stride // 4, shape.pool)
    packed_words = pl.make_tensor(pl.make_ptr(selection.packed, pl.DT_UINT32), [2147483647])
    payload_words = pl.make_tensor(pl.make_ptr(output.key_ptr, pl.DT_UINT32), [2147483647])
    scale_words = pl.make_tensor(pl.make_ptr(output.ks_ptr, pl.DT_UINT32), [2147483647])
    table_view = pl.make_tensor(selection.table_ptr, [2147483647])
    used_view = pl.make_tensor(selection.usedk, [2147483647])
    for group in pl.range(pl.get_block_idx(), (total + 15) // 16, pl.get_block_num() * pl.get_subblock_num()):
        _gather_short_pages[512](
            packed_words, payload_words, scale_words, table_view, used_view, group * 16, total, records_per_batch,
            layout,
        )


def _reuse_prior_pages(geometry, buffers, selection, shape, cache, pair_slots):
    sources = pl.make_tile(
        pl.TileType(shape=[1, 64], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec), addr=0x10100
    )
    use_nz = cache.prior_nz and not cache.old_is_request
    for offset in pl.range(0, geometry.records_per_group, 32):
        first = geometry.first + offset
        _resolve_prior_panel[32](
            pl.make_tensor(pl.addptr(selection.table_ptr, geometry.batch_id * shape.pages), [65544]),
            pl.make_tensor(pl.addptr(selection.mapping, geometry.owner * 2049), [2048]),
            pl.make_tensor(pl.addptr(selection.mask_ptr, geometry.owner * 2048), [2048]),
            pl.make_tensor(pl.addptr(selection.mask_ptr, (geometry.owner ^ 1) * 2048), [2048]),
            pl.make_tensor(pl.addptr(cache.plan_ptr, geometry.owner * 2048), [2048]),
            first, buffers.layout, geometry.shared, sources,
        )
        pl.system.bar_all()
        if cache.old_is_request:
            length_base = pl.addptr(cache.union_snapshot, NATIVE_CACHE_BYTES + NATIVE_LENGTH)
            _remap_request_panel[32](
                sources,
                pl.make_tensor(pl.make_ptr(pl.addptr(cache.union_snapshot, NATIVE_REMAP_OFF), pl.DT_UINT16), [196608]),
                pl.make_tensor(pl.make_ptr(length_base, pl.DT_INT32), [1024]),
            )
            pl.system.bar_all()
        _gather_compact_from_prior[512](
            buffers.packed_words, buffers.payload_words, buffers.scale_words,
            pl.make_tensor(pl.make_ptr(cache.prior_key_ptr, pl.DT_UINT64), [1073741824]),
            pl.make_tensor(pl.make_ptr(cache.prior_scale_ptr, pl.DT_UINT64), [67108864]),
            pl.make_tensor(cache.reused_ptr, [2147483647]),
            pl.make_tensor(pair_slots, [96 * 2048]), use_nz, sources, geometry.owner * 2048 + first,
        )
        pl.system.bar_all()


def _gather_consecutive(shape, geometry, buffers, packed):
    # Consecutive physical pages have one packed record stride.
    adjacent = False
    physical_first = pl.astype(-1, pl.DT_INT32)
    packed_pa128 = shape.page == 128 and shape.page_stride == 16 * 544
    if packed_pa128 and geometry.records_per_group == 32 and geometry.first < geometry.count:
        page_index = geometry.first // 16
        physical_first = pl.astype(buffers.page_ids[geometry.batch_id, page_index], pl.DT_INT32)
        physical_next = pl.astype(buffers.page_ids[geometry.batch_id, page_index + 1], pl.DT_INT32)
        adjacent = physical_first >= 0 and physical_next < shape.pool and physical_next == physical_first + 1
    if adjacent:
        kbuf = buffers.payload_pair.current()
        sbuf = buffers.scale_pair.current()
        offset = pl.astype(physical_first, pl.DT_INT64) * shape.page_stride
        source = pl.make_tensor(pl.addptr(packed, offset), [32, 544])
        pl.load(kbuf, source, [0, 0])
        pl.load(sbuf, source, [0, 512])
        pl.store(buffers.payload_out, kbuf, [buffers.base + geometry.first, 0])
        pl.store(buffers.scale_out, sbuf, [buffers.base + geometry.first, 0])
    else:
        for half in pl.range(geometry.records_per_group // 16):
            slot = geometry.first + half * 16
            physical = pl.astype(-1, pl.DT_INT32)
            if slot < geometry.count:
                physical = pl.astype(buffers.page_ids[geometry.batch_id, slot // (shape.page // 8)], pl.DT_INT32)
            kbuf = buffers.payload_tiles.current()
            sbuf = buffers.scale_tiles.current()
            if 0 <= physical and physical < shape.pool:
                offset = pl.astype(physical, pl.DT_INT64) * shape.page_stride + slot % (shape.page // 8) * 544
                pk = pl.make_tensor(pl.addptr(packed, offset), [16, 544])
                pl.load(kbuf, pk, [0, 0])
                pl.load(sbuf, pk, [0, 512])
            else:
                _clear_payload(kbuf, sbuf)
            pl.store(buffers.payload_out, kbuf, [buffers.base + slot, 0])
            pl.store(buffers.scale_out, sbuf, [buffers.base + slot, 0])


def _gather_scattered(selection, geometry, shape, buffers, plan_ptr):
    table = pl.make_tensor(pl.addptr(selection.table_ptr, geometry.batch_id * shape.pages), [65544])
    record_map = pl.make_tensor(pl.addptr(selection.mapping, geometry.owner * 2049), [2048])
    row_mask = pl.make_tensor(pl.addptr(selection.mask_ptr, geometry.owner * 2048), [2048])
    partner_mask = pl.make_tensor(pl.addptr(selection.mask_ptr, (geometry.owner ^ 1) * 2048), [2048])
    use_partner = pl.astype(geometry.shared, pl.DT_INT32)
    if geometry.pair_tiles and geometry.shared:
        _gather_compact_records_pa128_shared[1024](
            buffers.packed_words, buffers.payload_words, buffers.scale_words, table, record_map, row_mask,
            partner_mask, buffers.base, geometry.first, buffers.layout,
        )
    elif GroupScore == 1:
        _gather_addressed[1024](
            buffers.packed_words, buffers.payload_words, buffers.scale_words,
            pl.make_tensor(pl.addptr(plan_ptr, geometry.owner * 2048), [2048]), row_mask, partner_mask,
            pl.astype(buffers.base, pl.DT_UINT32), pl.astype(geometry.first, pl.DT_UINT32), use_partner,
        )
    elif shape.page == 128:
        _gather_compact_records_pa128[1024](
            buffers.packed_words, buffers.payload_words, buffers.scale_words, table, record_map, row_mask,
            partner_mask, pl.astype(buffers.base + geometry.first, pl.DT_UINT32),
            buffers.layout, use_partner,
        )
    else:
        _gather_compact_records[1024](
            buffers.packed_words, buffers.payload_words, buffers.scale_words, table, record_map, row_mask,
            partner_mask, buffers.base + geometry.first, buffers.layout, use_partner,
        )


def _gather_owner(geometry, shape, selection, cache, buffers, pair_slots):
    batch_id = geometry.owner // shape.seq
    base = geometry.owner * 2048
    full_span = geometry.first + geometry.records_per_group <= geometry.count and selection.flags[geometry.owner] == 1
    if CachePA == 1 and cache.use_prior != 0:
        _reuse_prior_pages(
            pl.make_tuple(
                records_per_group=geometry.records_per_group, batch_id=batch_id, owner=geometry.owner,
                first=geometry.first, shared=geometry.shared,
            ),
            buffers,
            selection,
            shape,
            cache,
            pair_slots,
        )
    elif shape.page % 128 == 0 and (geometry.first >= geometry.count or full_span):
        _gather_consecutive(
            shape,
            pl.make_tuple(
                records_per_group=geometry.records_per_group, first=geometry.first, count=geometry.count,
                batch_id=batch_id,
            ),
            pl.make_tuple(
                page_ids=buffers.page_ids, payload_pair=buffers.payload_pair, scale_pair=buffers.scale_pair,
                payload_out=buffers.payload_out, base=base, scale_out=buffers.scale_out,
                payload_tiles=buffers.payload_tiles, scale_tiles=buffers.scale_tiles,
            ),
            selection.packed,
        )
    else:
        _gather_scattered(
            selection,
            pl.make_tuple(
                batch_id=batch_id, owner=geometry.owner, shared=geometry.shared, pair_tiles=geometry.pair_tiles,
                first=geometry.first,
            ),
            shape,
            pl.make_tuple(
                packed_words=buffers.packed_words, payload_words=buffers.payload_words,
                scale_words=buffers.scale_words, base=base, layout=buffers.layout,
            ),
            cache.plan_ptr,
        )


def _gather_group(buffers, shape, pair_tiles, cache, selection, pair_slots):
    group = buffers.work
    if shape.page == 128:
        # Rotate the heavy low-numbered groups across AIVs.
        # Both rows in a reuse pair use the same rotation.
        owner_row = buffers.work // 32
        group = owner_row * 32 + (buffers.work % 32 + owner_row // 2) % 32
    records_per_group = 2048 // buffers.groups_per_row
    owner = group // buffers.groups_per_row
    first = group % buffers.groups_per_row * records_per_group
    even_row = owner - owner % 2
    shared = buffers.maps[even_row, 2048] != 0 and buffers.maps[even_row + 1, 2048] != 0
    # One AIV work item spans 32 records when a pair reuses K, or
    # 64 records when each row in the pair has its own K.
    if pair_tiles and shared:
        owner = even_row
        records_per_group = 32
        first = group % 64 * 32
    canonical = True
    if SharedCache == 1 and buffers.common_gather[owner // 6] != 0:
        canonical = owner % 6 == 4
    count = buffers.counts_view[owner]
    needed = True
    if shape.rows <= 8 and shape.page == 128:
        # The scoring loop reads only the occupied 256-token tiles.
        needed = first < _compact_tile_count(count) * 32
    unique_owner = not shared and not cache.prior_nz
    if GroupScore == 1 and selection.flags[owner] >= 2 and unique_owner:
        needed = False
    leader = owner % 2 == 0 or not shared
    if canonical and needed and leader:
        _gather_owner(
            pl.make_tuple(
                owner=owner, first=first, records_per_group=records_per_group, count=count, shared=shared,
                pair_tiles=pair_tiles,
            ),
            shape,
            selection,
            cache,
            buffers,
            pair_slots,
        )


def _gather_long(output, shape_args, selection, cache, pair_slots):
    payload_tiles = _ub_uint8_tiles(16, 512, 147456, 1)
    scale_tiles = _ub_uint8_tiles(16, 32, 155648, 1)
    payload_pair = _ub_uint8_tiles(32, 512, 131072, 1)
    scale_pair = _ub_uint8_tiles(32, 32, 156160, 1)
    payload_out = pl.make_tensor(output.key_ptr, [shape_args.rows * 2048, 512])
    scale_out = pl.make_tensor(output.ks_ptr, [shape_args.rows * 2048, 32])
    packed_words = pl.make_tensor(pl.make_ptr(selection.packed, pl.DT_UINT64), [1073741824])
    payload_words = pl.make_tensor(pl.make_ptr(output.key_ptr, pl.DT_UINT64), [1073741824])
    scale_words = pl.make_tensor(pl.make_ptr(output.ks_ptr, pl.DT_UINT64), [67108864])
    flags = pl.make_tensor(selection.linear_flags, [shape_args.rows])
    counts_view = pl.make_tensor(selection.counts, [shape_args.rows])
    page_ids = pl.make_tensor(selection.table_ptr, [shape_args.batches, shape_args.pages])
    maps = pl.make_tensor(selection.mapping, [shape_args.rows, 2049])
    groups_per_row = 64
    if shape_args.page == 128:
        groups_per_row = 32
    pair_tiles = shape_args.page == 128 and shape_args.seq % 2 == 0
    common_gather = pl.make_tensor(pl.addptr(selection.linear_flags, shape_args.rows), [16])
    layout = _page_layout(shape_args.page, shape_args.page_stride // 8, shape_args.pool)
    for work in pl.range(
        pl.get_block_idx(), shape_args.rows * groups_per_row, pl.get_block_num() * pl.get_subblock_num()
    ):
        _gather_group(
            pl.make_tuple(
                work=work, groups_per_row=groups_per_row, maps=maps, common_gather=common_gather,
                counts_view=counts_view, packed_words=packed_words, payload_words=payload_words,
                scale_words=scale_words, page_ids=page_ids, payload_pair=payload_pair, scale_pair=scale_pair,
                payload_out=payload_out, scale_out=scale_out, payload_tiles=payload_tiles, scale_tiles=scale_tiles,
                layout=layout,
            ),
            shape_args,
            pair_tiles,
            cache,
            pl.make_tuple(
                flags=flags, table_ptr=selection.table_ptr, mapping=selection.mapping, mask_ptr=selection.mask_ptr,
                packed=selection.packed,
            ),
            pair_slots,
        )


def _gather_record_group(buffers, shape, selection, output):
    record = buffers.group * 16
    owner = record // (shape.length // 8)
    slot = record % (shape.length // 8)
    batch_id = owner
    mode = 0
    count = shape.length // 8
    if shape.compact != 0:
        batch_id = owner // shape.seq
        count = buffers.counts_view[owner]
        if slot >= count:
            mode = 2
    if (shape.page // 8) % 16 == 0 and slot + 16 <= count:
        if shape.compact == 0 or selection.flags[owner] == 1:
            mode = 1
            if shape.compact == 0 and (slot * 8 // shape.page) * shape.page >= buffers.used_k[batch_id]:
                mode = 2
    physical = 0
    if mode == 1:
        physical = buffers.page_ids[batch_id, slot // (shape.page // 8)]
        if physical < 0 or physical >= shape.pool:
            mode = 2
    if mode != 0 and record + 16 <= buffers.total:
        kbuf = buffers.payload_tiles.current()
        sbuf = buffers.scale_tiles.current()
        if mode == 1:
            source_offset = pl.astype(physical, pl.DT_INT64) * shape.page_stride + slot % (shape.page // 8) * 544
            pk = pl.make_tensor(pl.addptr(selection.packed, source_offset), [16, 544])
            pl.load(kbuf, pk, [0, 0])
            pl.load(sbuf, pk, [0, 512])
        else:
            _clear_payload(kbuf, sbuf)
        pl.store(buffers.payload_out, kbuf, [record, 0])
        pl.store(buffers.scale_out, sbuf, [record, 0])
    else:
        _gather_records[256](
            pl.make_tensor(pl.make_ptr(selection.packed, pl.DT_UINT32), [2147483647]),
            pl.make_tensor(pl.make_ptr(output.key_ptr, pl.DT_UINT32), [2147483647]),
            pl.make_tensor(pl.make_ptr(output.ks_ptr, pl.DT_UINT32), [2147483647]),
            pl.make_tensor(selection.table_ptr, [2147483647]), pl.make_tensor(selection.mapping, [2147483647]),
            pl.make_tensor(selection.mask_ptr, [2147483647]), pl.make_tensor(selection.usedk, [2147483647]),
            buffers.group * 16, buffers.layout, shape.page_stride,
        )


def _record_layout(shape, total):
    layout = pl.make_tile(
        pl.TileType(shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=0x10000
    )
    pl.setval(layout, 0, total)
    pl.setval(layout, 1, shape.length)
    pl.setval(layout, 2, shape.width)
    pl.setval(layout, 3, shape.pages)
    pl.setval(layout, 4, shape.page)
    pl.setval(layout, 5, shape.seq)
    pl.setval(layout, 6, shape.compact)
    pl.setval(layout, 7, shape.pool)
    pl.system.bar_all()
    return layout


def _gather_aligned_records(shape_args, output, selection):
    total = shape_args.backing * (shape_args.length // 8)
    layout = _record_layout(shape_args, total)
    payload_tiles = _ub_uint8_tiles(16, 512, 147456, 1)
    scale_tiles = _ub_uint8_tiles(16, 32, 155648, 1)
    payload_out = pl.make_tensor(output.key_ptr, [total, 512])
    scale_out = pl.make_tensor(output.ks_ptr, [total, 32])
    flags = pl.make_tensor(selection.linear_flags, [shape_args.rows])
    counts_view = pl.make_tensor(selection.counts, [shape_args.rows])
    page_ids = pl.make_tensor(selection.table_ptr, [shape_args.batches, shape_args.pages])
    used_k = pl.make_tensor(selection.usedk, [shape_args.batches])
    for group in pl.range(pl.get_block_idx(), (total + 15) // 16, pl.get_block_num() * pl.get_subblock_num()):
        _gather_record_group(
            pl.make_tuple(
                group=group, counts_view=counts_view, used_k=used_k, page_ids=page_ids, total=total,
                layout=layout,
                payload_tiles=payload_tiles, scale_tiles=scale_tiles, payload_out=payload_out, scale_out=scale_out,
            ),
            shape_args,
            pl.make_tuple(
                flags=flags, packed=selection.packed, table_ptr=selection.table_ptr, mapping=selection.mapping,
                mask_ptr=selection.mask_ptr, usedk=selection.usedk,
            ),
            output,
        )


def _gather_unaligned_records(selection, shape, output):
    page_table = pl.make_tensor(selection.table_ptr, [shape.batches, shape.pages])
    addresses = pl.make_tensor(selection.mapping, [shape.rows, 2049])
    block_mask = pl.make_tensor(selection.mask_ptr, [shape.rows, shape.width // 8])
    lengths = pl.make_tensor(selection.usedk, [shape.batches])
    for record in pl.range(
        pl.get_block_idx(), shape.backing * (shape.length // 8), pl.get_block_num() * pl.get_subblock_num()
    ):
        owner = record // (shape.length // 8)
        slot = record % (shape.length // 8)
        batch_id = owner
        logical = slot
        active = 1
        if shape.compact != 0:
            batch_id = owner // shape.seq
            logical = addresses[owner, slot]
            active = _unaligned_visible(block_mask, addresses, owner, slot)
        else:
            if (slot * 8 // shape.page) * shape.page >= lengths[batch_id]:
                active = 0
        src_off = pl.astype(0, pl.DT_INT64)
        if active != 0:
            physical = page_table[batch_id, logical // (shape.page // 8)]
            if physical >= 0 and physical < shape.pool:
                src_off = pl.astype(physical, pl.DT_INT64) * shape.page_stride + (logical % (shape.page // 8)) * 544
            else:
                active = 0
        _copy_record[128](
            pl.make_tensor(pl.addptr(selection.packed, src_off), [544]),
            pl.make_tensor(pl.addptr(output.key_ptr, record * 512), [512]),
            pl.make_tensor(pl.addptr(output.ks_ptr, record * 32), [32]), active,
        )


def _gather_pages(shape, selection, output, cache, pair_slots):
    batches = shape.rows // shape.seq
    backing = batches
    if shape.compact != 0:
        backing = shape.rows
    short_records = shape.compact == 0 and (shape.page // 8) % 16 != 0
    long_records = ShortKV == 0 and shape.compact != 0
    if short_records and shape.page_stride % 4 == 0 and shape.gather_aligned != 0:
        _gather_short(
            pl.make_tuple(
                batches=batches, length=shape.length, page=shape.page, pages=shape.pages,
                page_stride=shape.page_stride, pool=shape.pool,
            ),
            selection,
            output,
        )
    elif long_records and shape.page_stride % 8 == 0 and shape.gather_aligned >= 2:
        _gather_long(
            output,
            pl.make_tuple(
                rows=shape.rows, batches=batches, pages=shape.pages, page=shape.page, seq=shape.seq,
                page_stride=shape.page_stride, pool=shape.pool,
            ),
            selection,
            cache,
            pair_slots,
        )
    elif shape.page_stride % 4 == 0 and shape.gather_aligned != 0:
        _gather_aligned_records(
            pl.make_tuple(
                backing=backing, length=shape.length, rows=shape.rows, batches=batches, pages=shape.pages,
                compact=shape.compact, seq=shape.seq, page=shape.page, pool=shape.pool,
                page_stride=shape.page_stride, width=shape.width,
            ),
            output,
            selection,
        )
    else:
        _gather_unaligned_records(
            selection,
            pl.make_tuple(
                batches=batches, pages=shape.pages, rows=shape.rows, width=shape.width, backing=backing,
                length=shape.length, compact=shape.compact, seq=shape.seq, page=shape.page, pool=shape.pool,
                page_stride=shape.page_stride,
            ),
            output,
        )


def _gather_keys(pair, cache, output, selection, need_gather, shape):
    if pair.pair_active and cache.reuse_pa == 0:
        _gather_pairs(output.key_ptr, output.ks_ptr, pair.pair_addresses, pair.pair_lengths, selection.packed)
    if need_gather:
        if shape.page > 0:
            _gather_pages(shape, selection, output, cache, pair.pair_slots)
