#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Step-5 paged sparse decode attention on Ascend 950.

Each work item owns a query/group row or a range of its selected regions.
MTE2 gathers KV to UB, Vector packs it into the L1 ring, and Cube interleaves
QK and PV while Vector maintains the online softmax state. Rows split across
work items merge their FP32 partials before writing the FP16/BF16 output.
"""

import functools
import math

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
import torch
from torch_npu import npu

D = 192
T = 128
REGION = 8
R = T // REGION
WARP = 32
MERGE_THREADS = 256
KV_ROW_BYTES = 2 * D * 2
KV_REGION_BYTES = REGION * KV_ROW_BYTES
KV_BYTES = T * KV_ROW_BYTES
UB_BYTES = 248 * 1024
ADDRESS_PADDING = 64
FULL_FLAG_BYTES = 32
# One 32-way sort pass followed by two 4-way merges.
KV_SORT_REGIONS = 512
MIN = -3.4028234663852886e38
NATIVE_DTYPES = (torch.float16, torch.bfloat16)

# Shared device helpers.


def _query_row(index, groups, query_len):
    """Map group-major work order to token-major tensor rows."""
    per_request = groups * query_len
    local = index % per_request
    return index // per_request * per_request + (local % query_len) * groups + local // query_len


@pl.vector_function
def _mark_full_tiles(addr, flags, tile_count: pl.DT_INT64):
    """Identify the complete 128-token tiles in one partition."""
    ip = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    fp = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    outside = vf.ge(lane, vf.full(R, dtype=pl.DT_INT32), ip)
    low = vf.full(15, dtype=pl.DT_INT32)
    eight = vf.full(8, dtype=pl.DT_INT32)
    one = vf.full(1.0, dtype=pl.DT_FP32)
    zero = vf.full(0.0, dtype=pl.DT_FP32)
    for i in pl.range(tile_count):
        packed = vf.load_align(addr, i * R)
        keep = vf.eq(vf.and_(packed, low, ip), eight, ip)
        full = vf.select(one, zero, keep)
        full = vf.select(one, full, outside)
        answer = vf.reduce_min(full, fp)
        vf.store_align(flags, answer, fp, i, dist=pl.StoreDist.FIRST_ELEMENT)


@pl.vector_function
def _zero_kv_rows(raw, first: pl.DT_INT64, count: pl.DT_INT64):
    """Clear a span that has no valid KV to load."""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    zero = vf.full(0, dtype=pl.DT_UINT8)
    for offset in pl.range(first * KV_ROW_BYTES, (first + count) * KV_ROW_BYTES, 256):
        vf.store_align(raw, zero, mask, offset)


@pl.vector_function
def _clear_accumulator(acc, heads: pl.DT_INT64):
    """Clear a partition-merge accumulator."""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    zero = vf.full(0.0, dtype=pl.DT_FP32)
    for offset in pl.range(0, heads * D, 64):
        vf.store_align(acc, zero, mask, offset)


@pl.vector_function
def _accumulate_partition(acc, partial, weights, tile: pl.DT_INT64, heads: pl.DT_INT64):
    """Add one partition weighted by its normalized coefficient."""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    zero = vf.full(0.0, dtype=pl.DT_FP32)
    for head in pl.range(heads):
        factor = vf.load_align(weights, [head, tile], dist=pl.LoadDist.BRC_B32)
        keep = vf.gt(factor, zero, mask)
        for col in pl.range(0, D, 64):
            x = vf.load_align(acc, [head, col])
            value = vf.load_align(partial, [head, col])
            valid = vf.select(value, zero, keep)
            vf.store_align(acc, vf.add(x, vf.mul(valid, factor, mask), mask), mask, [head, col])


def _make_output_cast(dt):
    @pl.vector_function
    def round_output(dst, src, heads: pl.DT_INT64):
        """Round FP32 rows to the output dtype and pack for the store."""
        mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        for h in pl.range(heads):
            for c in pl.range(0, D, 64):
                values = vf.load_align(src, [h, c])
                rounded = vf.astype(values, mask, dtype=dt, round_mode=pl.VFRoundMode.CAST_RINT)
                vf.store_align(dst, rounded, mask, [h, c], dist=pl.StoreDist.PACK_B32)
    return round_output

# Page lookup and KV movement.


@pl.vector_function
def _sort_keys(addresses, keys, payload, offset: pl.DT_INT64, size: pl.DT_INT64):
    """Use physical addresses as keys and preserve the original packed words as payload."""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    for i in pl.range(0, size, 64):
        packed = vf.load_align(addresses, offset + i)
        key = vf.astype(packed, mask, dtype=pl.DT_FP32)
        vf.store_align(keys, key, mask, i)
        vf.store_align(payload, vf.bit_cast(packed, dtype=pl.DT_UINT32), mask, i)


@pl.vector_function
def _write_sorted_addresses(addresses, pairs, offset: pl.DT_INT64, size: pl.DT_INT64):
    """Extract the payload of the sorted key/value pairs."""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    for i in pl.range(0, size, 64):
        _, packed = vf.load_align(pairs, 2 * i, dist=pl.LoadDist.DINTLV_B32)
        vf.store_align(addresses, vf.bit_cast(packed, dtype=pl.DT_INT32), mask, offset + i)


def _make_address_sorter(base):
    """Reuse the drained metadata staging bank to locally order full regions."""
    count = KV_SORT_REGIONS

    def _sort_addresses(addr, slots):
        keys = pl.make_tile_group(
            type=pl.TileType(shape=[1, count], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=base, depth=1, mutex_ids=None)
        payload = pl.make_tile_group(
            type=pl.TileType(shape=[1, count], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
            addrs=base + count * 4, depth=1, mutex_ids=None)
        run = pl.make_tile_group(
            type=pl.TileType(shape=[1, 2 * count], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=base + count * 8, depth=1, mutex_ids=None)
        merge = pl.make_tile_group(
            type=pl.TileType(shape=[1, 2 * count], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=base + count * 16, depth=1, mutex_ids=None)
        for offset in pl.range(0, slots - count + 1, count):
            _sort_keys(addr, keys.current(), payload.current(), offset, count)
            pl.system.bar_all()
            pl.sort32(run.current(), keys.current(), payload.current())
            pl.system.bar_all()
            pl.mrgsort(merge.current(), run.current(), block_len=64)
            pl.system.bar_all()
            pl.mrgsort(run.current(), merge.current(), block_len=256)
            pl.system.bar_all()
            _write_sorted_addresses(addr, run.current(), offset, count)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
    return _sort_addresses


def _make_address_stages(rc, width, page_size, cache_rows, split_regions, inline_addresses,
                         region_input_width, position_limit, sort_regions, sort_base):
    """Bind the page geometry and mask handling used by the address phase."""
    page_shift = page_size.bit_length() - 1
    _sort_addresses = _make_address_sorter(sort_base)

    @pl.vector_function
    def _resolve_regions_vector(addr, region_words, pages, flag, first: pl.DT_INT64, slots: pl.DT_INT64,
                                live_slots: pl.DT_INT64, pos: pl.DT_INT32,
                                groups: pl.DT_INT32, group: pl.DT_INT64):
        """Pack each live length with a physical row or a region ID for a cross-page gather."""
        ip = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
        fp = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        lane = vf.arange(0, dtype=pl.DT_INT32)
        zero = vf.full(0, dtype=pl.DT_INT32)
        latest = vf.full(pos // REGION, dtype=pl.DT_INT32)
        context_end = vf.full((width * page_size - 1) // REGION, dtype=pl.DT_INT32)
        live = vf.full(rc - pl.min(pl.max(pos, 0) // REGION + 1, rc) - first, dtype=pl.DT_INT32)
        token_limit = vf.full(pos + 1, dtype=pl.DT_INT32)
        region_len = vf.full(REGION, dtype=pl.DT_INT32)
        last_slot = vf.full(live_slots, dtype=pl.DT_INT32)
        one_f = vf.full(1.0, dtype=pl.DT_FP32)
        zero_f = vf.full(0.0, dtype=pl.DT_FP32)
        complete = vf.full(1.0, dtype=pl.DT_FP32)
        if not split_regions:
            page_limit = vf.full(cache_rows // (groups * page_size), dtype=pl.DT_INT32)
            group_base = vf.full(group * page_size, dtype=pl.DT_INT32)
            page_mask = vf.full(page_size // REGION - 1, dtype=pl.DT_INT32)
        for offset in pl.range(0, slots, 64):
            low, high = vf.de_interleave(vf.load_align(region_words, 2 * offset),
                                         vf.load_align(region_words, 2 * offset + 64))
            valid_int64 = vf.ge(low, zero, vf.eq(high, zero, ip))
            region = vf.select(low, vf.full(-1, dtype=pl.DT_INT32), valid_int64)
            slot = vf.adds(lane, offset, ip)
            valid = vf.ge(slot, live, vf.lt(slot, last_slot, ip))
            valid = vf.ge(region, zero, valid)
            valid = vf.le(region, latest, valid)
            valid = vf.le(region, context_end, valid)
            start = region
            if not split_regions:
                logical = vf.shift_right(region, page_shift - 3, ip)
                physical = vf.gather(pages, vf.bit_cast(vf.select(logical, zero, valid), dtype=pl.DT_UINT32), ip)
                valid = vf.lt(physical, page_limit, vf.ge(physical, zero, valid))
                local = vf.shift_left(vf.and_(region, page_mask, ip), 3, ip)
                base = vf.add(vf.muls(physical, groups * page_size, ip), group_base, ip)
                start = vf.add(base, local, ip)
            length = vf.min(vf.sub(token_limit, vf.shift_left(region, 3, ip), ip), region_len, ip)
            packed = vf.add(vf.shift_left(start, 4, ip), length, ip)
            vf.store_align(addr, vf.select(packed, vf.full(-16, dtype=pl.DT_INT32), valid), ip, offset)
            full = vf.select(one_f, zero_f, vf.eq(length, region_len, valid))
            full = vf.select(one_f, full, vf.ge(slot, last_slot, ip))
            complete = vf.min(complete, full, fp)
        vf.store_align(flag, vf.reduce_min(complete, fp), fp, 0, dist=pl.StoreDist.FIRST_ELEMENT)

    def _resolve_region_scalar(region, table, request, group, groups, pos):
        """Pack one region after validating its logical index and physical page."""
        region = region if region >= 0 and region <= (width * page_size - 1) // 8 else -1
        token = pl.astype(region, pl.DT_INT64) * 8
        packed = -16
        if region >= 0 and token <= pos and token // page_size < width:
            length = pl.min(8, pos - token + 1)
            if split_regions:
                packed = region * 16 + length
            else:
                physical = pl.getval(table, request * width + token // page_size)
                start = (physical * groups + group) * page_size + token % page_size
                if physical >= 0 and start < cache_rows:
                    packed = start * 16 + length
        return packed

    def _resolve_regions_scalar(addr, regions, table, row, request, group, groups,
                                pos, first_slot, slots):
        """Resolve selected regions one at a time when the page table stays in GM."""
        live_start = rc - pl.min(pl.max(pos, 0) // 8 + 1, rc)
        row_full = True
        for index in pl.range(slots):
            slot = first_slot + index
            packed = -16
            if live_start <= slot and slot < rc:
                region = pl.getval(regions, row * rc + slot)
                packed = _resolve_region_scalar(region, table, request, group, groups, pos)
            row_full = row_full and packed & 15 == 8
            pl.setval(addr, index, packed)
        return row_full

    def _load_region_addresses(addr, region_input, pages, flag, flags, regions, table, row,
                               request, first, count, position, enabled, groups, group):
        """Load page and region metadata into UB and prepare the tile masks."""
        width_to_load = pl.min(rc - first * R, count * R)
        pl.set_validshape(addr, [1, width_to_load])
        pl.load(pages, table, [request, 0])
        source = region_input.current()
        pl.set_validshape(source, [1, width_to_load])
        pl.load(source, regions, [row, first * R])
        words = pl.reinterpret(source, dtype=pl.DT_INT32, shape=[1, 2 * region_input_width])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=5)
        mask_pos = position if enabled != 0 else -1
        mask_pos = pl.max(-1, pl.min(mask_pos, position_limit))
        _resolve_regions_vector(addr, words, pages, flag, first * R, count * R, width_to_load,
                                mask_pos, groups, group)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
        full = pl.getval(flag, 0) > 0.0
        if sort_regions:
            # Sort complete runs inside this partition after applying the original masks.
            if full and width_to_load == count * R and width_to_load >= KV_SORT_REGIONS:
                _sort_addresses(addr, width_to_load)
        if not full:
            _mark_full_tiles(addr, flags, count)
            pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
            pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
        return full

    def _is_full_tile(row_full, flags, first, tile):
        """Report whether this tile can use the full-length DMA and softmax."""
        complete = row_full
        if inline_addresses:
            if row_full:
                if rc % R != 0:
                    complete = (first + tile + 1) * R <= rc
            else:
                complete = pl.getval(flags, tile) > 0.0
        return complete
    return _load_region_addresses, _resolve_regions_scalar, _is_full_tile


def _kv_worker_buffers(dt, base, lane_banks, split_regions):
    """Describe the two raw and NZ banks in each worker's local UB."""
    rows = T // 2
    depth = R
    addresses = [base + i * KV_REGION_BYTES for i in range(depth)]
    raw = pl.make_tile_group(
        type=pl.TileType(shape=[REGION, 2 * D], dtype=dt, target_memory=pl.MemorySpace.Vec,
                         valid_shape=[-1, -1]),
        addrs=addresses, depth=depth, mutex_ids=None)
    full = pl.make_tile_group(
        type=pl.TileType(shape=[REGION, 2 * D], dtype=dt, target_memory=pl.MemorySpace.Vec),
        addrs=addresses, depth=depth, mutex_ids=None)
    pair = pl.make_tile_group(
        type=pl.TileType(shape=[rows, 2 * D], dtype=dt, target_memory=pl.MemorySpace.Vec),
        addrs=base, depth=2, mutex_ids=None)
    # One extra row per NZ panel distributes the Vector stores across UB banks.
    nz_bank_bytes = (rows + 1) * KV_ROW_BYTES
    nz = pl.make_tile_group(
        type=pl.TileType(shape=[rows, 2 * D], dtype=dt, target_memory=pl.MemorySpace.Vec, layout=pl.NZ,
                         valid_shape=[-1, -1], compact=2),
        addrs=[base + depth * KV_REGION_BYTES + i * nz_bank_bytes for i in range(2)],
        depth=2, mutex_ids=[24, 25])
    if split_regions:
        lines = pl.make_tile_group(
            type=pl.TileType(shape=[1, 2 * D], dtype=dt, target_memory=pl.MemorySpace.Vec),
            addrs=base, depth=lane_banks * rows, mutex_ids=None)
    else:
        lines = raw
    return raw, full, pair, nz, lines


def _make_kv_stages(page_size, cache_rows, width, split_regions, inline_addresses, job_prefetch, sync_scope):
    """Bind the gather and L1 packing stages to their buffer layout."""

    def _load_short_region(cache, raw, start, length):
        """Zero a short or empty region before loading its valid prefix."""
        bytes_view = pl.reinterpret(raw, dtype=pl.DT_UINT8, shape=[8, KV_ROW_BYTES])
        _zero_kv_rows(bytes_view, 0, REGION)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=4)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=4)
        if length > 0:
            pl.set_validshape(raw, [length, 2 * D])
            pl.load(raw, cache, [start, 0])

    def _load_page_aligned_kv(cache, addresses, raw_regions, full_regions, tile, row_full):
        """Issue one raw DMA for each selected page-aligned KV span."""
        bank = tile % 2
        size = R // 2
        first = pl.get_subblock_idx() * size
        if tile >= 2:
            pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=bank)
        if row_full:
            # Exact-length views let the compiler emit fixed DMA descriptors.
            for i in pl.range(size):
                packed = pl.getval(addresses, tile * R + first + i)
                pl.load(full_regions[bank * size + i], cache, [packed >> 4, 0])
        else:
            for i in pl.range(size):
                packed = pl.getval(addresses, tile * R + first + i)
                length = packed & 15
                index = bank * size + i
                if length == 8:
                    pl.load(full_regions[index], cache, [packed >> 4, 0])
                else:
                    _load_short_region(cache, raw_regions[index], packed >> 4, length)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=bank)

    def _load_page_span(cache, raw, raw_lines, index, line, span, start, physical):
        """DMA the valid part of one page span and zero anything unmapped."""
        if physical >= 0 and start < cache_rows:
            load_rows = pl.min(span, cache_rows - start)
            raw_span = pl.reinterpret(raw_lines[index * 8 + line], shape=[8, 2 * D])
            pl.set_validshape(raw_span, [load_rows, 2 * D])
            pl.load(raw_span, cache, [start, 0])
            if load_rows < span:
                _zero_kv_rows(raw, line + load_rows, span - load_rows)
        else:
            _zero_kv_rows(raw, line, span)

    def _load_cross_page_region(cache, raw, raw_lines, index, packed, tables, table_start, groups, group):
        """Walk the pages touched by one selected region."""
        length = packed & 15
        if length < 8:
            _zero_kv_rows(raw, length, 8 - length)
        line = 0
        first_token = (packed >> 4) * 8
        logical = first_token // page_size
        offset = first_token % page_size
        for _ in pl.range((page_size + 6) // page_size + 1):
            if line < length:
                span = pl.min(length - line, page_size - offset)
                physical = -1
                if logical < width:
                    physical = pl.getval(tables, table_start + logical)
                start = (physical * groups + group) * page_size + offset
                _load_page_span(cache, raw, raw_lines, index, line, span, start, physical)
                line += span
                logical += 1
                offset = 0

    def _load_cross_page_kv(cache, addr, raw_region, raw_lines, tile, tables, request, groups, group):
        """Split a worker's selected regions into page spans before DMA."""
        bank = tile % 2
        size = R // 2
        first = pl.get_subblock_idx() * size
        if tile >= 2:
            pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=bank)
        table_start = 0 if inline_addresses else request * width
        for i in pl.range(size):
            packed = pl.getval(addr, tile * R + first + i)
            index = bank * size + i
            raw = pl.reinterpret(raw_region[index], dtype=pl.DT_UINT8, shape=[8, KV_ROW_BYTES])
            _load_cross_page_region(cache, raw, raw_lines, index, packed, tables, table_start, groups, group)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=bank)

    def _prefetch_kv(cache, addr, raw, full, tile, tile_full, lines, tables, request, groups, group):
        """Queue the current worker's 64 KV rows in its local UB."""
        if split_regions:
            _load_cross_page_kv(cache, addr, raw, lines, tile, tables, request, groups, group)
        else:
            _load_page_aligned_kv(cache, addr, raw, full, tile, tile_full)

    def _pack_kv(pair, nz_group, kv_l1, tile, count, recycle):
        """Wait for MTE2, pack a worker half to NZ, and publish its L1 slot."""
        bank = tile % 2
        slot = tile % 4
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=bank)
        nz = nz_group.next()
        pl.move(nz, pair[bank])
        # The last consumer of bank zero can release it to the following query.
        next_query_reuses_bank = job_prefetch and recycle and bank == 0
        if tile + 2 < count or next_query_reuses_bank:
            pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=bank)
        if tile >= 4:
            pl.system.wait_cross_core(pipe=pl.PipeType.MTE3, event_id=12 + slot, sync_mode=sync_scope)
        pl.insert(kv_l1[slot], nz, [pl.get_subblock_idx() * (T // 2), 0])
        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=8 + slot, sync_mode=sync_scope)

    return _prefetch_kv, _pack_kv

# Cube and Vector attention stages.


def _make_cube_stages(heads, sync_scope):
    """Build QK and PV stages with the matching Cube and Vector events."""

    def compute_qk(q_tile, k_l1, score, qk_acc, qk_la, lb, tick):
        """Wait for the KV slot and publish the resulting scores to Vector."""
        slot = tick % 4
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=8 + slot, sync_mode=sync_scope)
        c = qk_acc.current()
        pl.gemm(c, q_tile, k_l1[slot], l0a=qk_la, l0b=lb, m=heads, splitk=64)
        pl.move(score[tick % 2], c, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=tick % 2, sync_mode=sync_scope)

    def compute_pv(p_l1, v_l1, pv_acc, la, pv_lb, pv_ub, i, count):
        """Multiply a completed probability tile and release its KV slot."""
        slot = i % 4
        pl.system.wait_cross_core(pipe=pl.PipeType.MTE1, event_id=2 + i % 2, sync_mode=sync_scope)
        # Keep the full 128-token reduction and split only the output columns.
        for strip in pl.range(3):
            c = pv_acc.next()
            pl.gemm(c, p_l1[i % 2], v_l1[slot * 3 + strip], l0a=la, l0b=pv_lb, m=heads)
            pl.move(pv_ub[2 * strip + i % 2], c, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=4 + i % 2, sync_mode=sync_scope)
        if i + 4 < count:
            pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=12 + slot, sync_mode=sync_scope)

    return compute_qk, compute_pv


def _make_attention_vectors(dt, m_tile):
    """Build Vector math for one worker's head range."""

    @pl.vector_function
    def _softmax(score, prob, addresses, stat_tile, slot: pl.DT_INT64, scale: pl.DT_FP32,
                 live_heads: pl.DT_INT64, masked):
        """Build separate Vector programs for full and causal/padded tiles."""
        fp = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        hp = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=dt)
        if masked:
            ip = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
            lane = vf.arange(0, dtype=pl.DT_INT32)
            offset = vf.and_(lane, vf.full(7, dtype=pl.DT_INT32), ip)
            i0 = vf.shift_right(lane, 3, ip)
            raw = vf.load_align(addresses, slot)
            low = vf.full(15, dtype=pl.DT_INT32)
            len0 = vf.and_(vf.gather(raw, i0), low, ip)
            len1 = vf.and_(vf.gather(raw, vf.adds(i0, 8, ip)), low, ip)
            keep0 = vf.gt(len0, offset, ip)
            keep1 = vf.gt(len1, offset, ip)
            neg = vf.full(MIN, dtype=pl.DT_FP32)
            zero = vf.full(0.0, dtype=pl.DT_FP32)
        for h in pl.range(live_heads):
            s0 = vf.muls(vf.load_align(score, [h, 0]), scale, fp)
            s1 = vf.muls(vf.load_align(score, [h, 64]), scale, fp)
            if masked:
                s0 = vf.select(s0, neg, keep0)
                s1 = vf.select(s1, neg, keep1)
            peak = vf.reduce_max(vf.max(s0, s1, fp), fp)
            peak_b = vf.full(peak, fp)
            w0 = vf.exp_sub(s0, peak_b, fp)
            w1 = vf.exp_sub(s1, peak_b, fp)
            if masked:
                w0 = vf.select(w0, zero, keep0)
                w1 = vf.select(w1, zero, keep1)
            mass = vf.reduce_sum(vf.add(w0, w1, fp), fp)
            h0 = vf.astype(w0, fp, dtype=dt, layout=pl.CastLayout.ZERO)
            h1 = vf.astype(w1, fp, dtype=dt, layout=pl.CastLayout.ZERO)
            packed, _ = vf.de_interleave(h0, h1)
            vf.store_align(prob + h * 16, packed, hp,
                           data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY, block_stride=m_tile)
            vf.store_align(stat_tile, peak, fp, [h, 0], dist=pl.StoreDist.FIRST_ELEMENT)
            vf.store_align(stat_tile, mass, fp, [h, 1], dist=pl.StoreDist.FIRST_ELEMENT)

    @pl.vector_function
    def _update_online_state(acc, running_stats, local_stats, pv0, pv1, pv2,
                             first: pl.DT_INT64, live_heads: pl.DT_INT64):
        """Rescale a new PV tile and the running sum to a common maximum."""
        mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        zero = vf.full(0.0, dtype=pl.DT_FP32)
        for h in pl.range(live_heads):
            new_max = vf.load_align(local_stats, [h, 0], dist=pl.LoadDist.BRC_B32)
            new_sum = vf.load_align(local_stats, [h, 1], dist=pl.LoadDist.BRC_B32)
            x0 = vf.load_align(pv0, [h, 0])
            x1 = vf.load_align(pv1, [h, 0])
            x2 = vf.load_align(pv2, [h, 0])
            if first == 0:
                old_max = vf.load_align(running_stats, [h, 0], dist=pl.LoadDist.BRC_B32)
                old_sum = vf.load_align(running_stats, [h, 1], dist=pl.LoadDist.BRC_B32)
                maximum = vf.max(old_max, new_max, mask)
                a = vf.select(vf.exp_sub(old_max, maximum, mask), zero, vf.gt(old_sum, zero, mask))
                b = vf.select(vf.exp_sub(new_max, maximum, mask), zero, vf.gt(new_sum, zero, mask))
                x0 = vf.add(vf.mul(vf.load_align(acc, [h, 0]), a, mask), vf.mul(x0, b, mask), mask)
                x1 = vf.add(vf.mul(vf.load_align(acc, [h, 64]), a, mask), vf.mul(x1, b, mask), mask)
                x2 = vf.add(vf.mul(vf.load_align(acc, [h, 128]), a, mask), vf.mul(x2, b, mask), mask)
                new_sum = vf.add(vf.mul(old_sum, a, mask), vf.mul(new_sum, b, mask), mask)
                new_max = maximum
            vf.store_align(acc, x0, mask, [h, 0])
            vf.store_align(acc, x1, mask, [h, 64])
            vf.store_align(acc, x2, mask, [h, 128])
            vf.store_align(running_stats, new_max, mask, [h, 0], dist=pl.StoreDist.FIRST_ELEMENT)
            vf.store_align(running_stats, new_sum, mask, [h, 1], dist=pl.StoreDist.FIRST_ELEMENT)

    @pl.vector_function
    def _normalize_and_cast(dst, acc, stats, live_heads: pl.DT_INT64):
        """Normalize the accumulated PV and cast directly to the output dtype."""
        f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        zero = vf.full(0.0, dtype=pl.DT_FP32)
        one = vf.full(1.0, dtype=pl.DT_FP32)
        for h in pl.range(live_heads):
            mass = vf.load_align(stats, [h, 1], dist=pl.LoadDist.BRC_B32)
            live = vf.gt(mass, zero, f32)
            z = vf.div(one, vf.select(mass, one, live), f32)
            for c in pl.range(0, D, 64):
                value = vf.mul(vf.load_align(acc, [h, c]), z, f32)
                valid = vf.select(value, zero, live)
                rounded = vf.astype(valid, f32, dtype=dt, round_mode=pl.VFRoundMode.CAST_RINT)
                vf.store_align(dst, rounded, f32, [h, c], dist=pl.StoreDist.PACK_B32)
    return _softmax, _update_online_state, _normalize_and_cast

# Device kernels.


def _make_partition_weights(chunks, merge_heads):
    """Build the Vector merge weights used after the mixed kernel barrier."""

    @pl.vector_function
    def _partition_weights(stats, weights):
        """Normalize the split factors using the total softmax mass."""
        fp = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ip = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
        indices = vf.arange(0, dtype=pl.DT_INT32)
        valid = vf.lt(indices, vf.full(chunks, dtype=pl.DT_INT32), ip)
        zero_f = vf.full(0.0, dtype=pl.DT_FP32)
        one_f = vf.full(1.0, dtype=pl.DT_FP32)
        neg = vf.full(MIN, dtype=pl.DT_FP32)
        zero = vf.full(0, dtype=pl.DT_INT32)
        offsets = vf.muls(indices, 2 * merge_heads, ip)
        for h in pl.range(merge_heads):
            index = vf.adds(offsets, 2 * h, ip)
            max_idx = vf.bit_cast(vf.select(index, zero, valid), dtype=pl.DT_UINT32)
            mass_idx = vf.bit_cast(vf.select(vf.adds(index, 1, ip), zero, valid), dtype=pl.DT_UINT32)
            maxima = vf.select(vf.gather(stats, max_idx, ip), neg, valid)
            masses = vf.select(vf.gather(stats, mass_idx, ip), zero_f, valid)
            peak = vf.full(vf.reduce_max(maxima, fp), fp)
            factors = vf.select(vf.exp_sub(maxima, peak, fp), zero_f, vf.gt(masses, zero_f, fp))
            total = vf.full(vf.reduce_sum(vf.mul(masses, factors, fp), fp), fp)
            valid_total = vf.gt(total, zero_f, fp)
            scaled = vf.div(factors, vf.select(total, one_f, valid_total), fp)
            vf.store_align(weights, vf.select(scaled, zero_f, valid_total), valid, [h, 0])
    return _partition_weights


def _make_merge_stage(dt, rows, heads, chunks, *, fused):
    """Build a merge that consumes the same partials in either kernel."""
    merge_heads = 8 if fused else 16
    merge_width = (chunks + 7) // 8 * 8
    head_blocks = (heads + merge_heads - 1) // merge_heads
    # The mixed kernel reuses the raw KV UB once every partial is in GM.
    scratch = 96 * 1024 if fused else 0
    weights_bytes = merge_heads * merge_width * 4
    piece_bytes = merge_heads * D * 4
    shape = [merge_heads, D]
    _partition_weights = _make_partition_weights(chunks, merge_heads)
    round_output = _make_output_cast(dt)

    @pl.vector_function(mode="simt", max_threads=MERGE_THREADS)
    def _read_partition_weights(stats, weight, row: pl.DT_INT32, head_start: pl.DT_INT32):
        """Read split statistics and calculate normalized factors."""
        tid = pl.simt.linear_thread_idx()
        lane = tid % WARP
        for h in pl.range(tid // WARP, merge_heads, MERGE_THREADS // WARP):
            head = head_start + h
            peak: pl.DT_FP32 = MIN
            mass: pl.DT_FP32 = 0.0
            if head < heads:
                for tile in pl.range(lane, chunks, WARP):
                    peak = pl.simt.max(peak, stats[row * chunks + tile, head, 0])
            top = pl.simt.warp_reduce_max(peak)
            total: pl.DT_FP32 = 0.0
            for tile in pl.range(lane, chunks, WARP):
                factor: pl.DT_FP32 = 0.0
                if head < heads:
                    mass = stats[row * chunks + tile, head, 1]
                if mass > 0.0:
                    factor = pl.simt.exp(stats[row * chunks + tile, head, 0] - top)
                total = total + factor * mass
                weight[h, tile] = factor
            total = pl.simt.warp_reduce_add(total)
            for tile in pl.range(lane, chunks, WARP):
                value: pl.DT_FP32 = 0.0
                if total > 0.0:
                    value = weight[h, tile] / total
                weight[h, tile] = value

    def merge_rows(partial, stats, out, first, stride):
        """Assign disjoint row/head ranges to Vector workers."""
        weights = pl.make_tile_group(
            type=pl.TileType(shape=[merge_heads, merge_width], dtype=pl.DT_FP32,
                             target_memory=pl.MemorySpace.Vec),
            addrs=scratch, depth=1, mutex_ids="auto")
        running = pl.make_tile_group(
            type=pl.TileType(shape=shape, dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=scratch + weights_bytes, depth=1, mutex_ids="auto")
        parts = pl.make_tile_group(
            type=pl.TileType(shape=shape, dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
                             valid_shape=[-1, -1]),
            addrs=scratch + weights_bytes + piece_bytes, depth=2, mutex_ids="auto")
        result = pl.make_tile_group(
            type=pl.TileType(shape=shape, dtype=dt, target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
            addrs=scratch + weights_bytes + 3 * piece_bytes, depth=1, mutex_ids="auto")
        if fused:
            local_stats = pl.make_tile_group(
                type=pl.TileType(shape=[chunks, 2 * merge_heads], dtype=pl.DT_FP32,
                                 target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
                addrs=scratch + weights_bytes + 4 * piece_bytes, depth=1, mutex_ids="auto")
            flat_stats = pl.make_tensor(pl.make_ptr(stats), [rows * chunks, heads * 2])

        for job in pl.range(first, rows * head_blocks, stride):
            row = job // head_blocks
            head_start = job % head_blocks * merge_heads
            live_heads = pl.min(merge_heads, heads - head_start)
            w = weights.current()
            acc = running.current()
            if fused:
                local = local_stats.current()
                pl.set_validshape(local, [chunks, 2 * live_heads])
                pl.load(local, flat_stats, [row * chunks, head_start * 2])
                _partition_weights(local, w)
            else:
                _read_partition_weights[MERGE_THREADS](stats, w, row, head_start)
            _clear_accumulator(acc, merge_heads)
            for split in pl.range(chunks):
                piece = parts.next()
                pl.set_validshape(piece, [live_heads, D])
                pl.load(piece, partial, [row * chunks + split, head_start, 0])
                _accumulate_partition(acc, piece, w, split, merge_heads)
            dst = result.current()
            round_output(dst, acc, merge_heads)
            pl.set_validshape(dst, [live_heads, D])
            pl.store(out, dst, [row, head_start, 0])

    return merge_rows


def _can_stage_addresses(page_size, width, split_regions, ub_end):
    """Check whether vector address resolution fits its integer and UB ranges."""
    if split_regions:
        supported = width * page_size <= 1 << 30
    else:
        supported = page_size >= REGION and (page_size & (page_size - 1)) == 0
    return supported and ub_end <= UB_BYTES


@functools.lru_cache(maxsize=64)
def _build_attention_kernel(dtype, rows, heads, cache_rows, rc, requests, width, tiles, chunk,
                            *, page_size):
    """Lay out the rings and bind the stages for a mixed-kernel specialization."""
    dt = pl.DT_FP16 if dtype == torch.float16 else pl.DT_BF16
    chunks = (tiles + chunk - 1) // chunk
    jobs = rows * chunks
    finish_row = chunks == 1
    merge_in_kernel = 1 < chunks <= 64
    key = f"{dtype}_{rows}_{heads}_{cache_rows}_{rc}_{requests}_{width}_{chunk}_{page_size}".replace(".", "_")

    m_tile = 16
    # Fixpipe rounds up the transfer and splits it evenly between the two AIVs.
    aiv_heads = (heads + 1) // 2
    odd_heads = heads % 2 != 0
    sync_scope = pl.CrossCoreSyncMode.INTRA_BLOCK
    stat_depth = 2
    score_bytes = aiv_heads * T * 4
    probability_bytes = m_tile * T * 2
    metadata_addr = 2 * score_bytes + 2 * probability_bytes
    pv_bytes = aiv_heads * 64 * 4
    pv_ub_addr = metadata_addr + 320 + aiv_heads * 8 * 4 * 2
    slot_addrs = [i * KV_BYTES for i in range(4)]
    v_addrs = [base + T * (D + strip * 64) * 2 for base in slot_addrs for strip in range(3)]
    q_addr = 4 * KV_BYTES
    p_addr = q_addr + 4 * m_tile * D * 2

    lane_banks = min(2, chunk)
    kv_ub_base = 40 * 1024
    output_ub_base = 234 * 1024

    # Extra address lanes keep the last vector load within the UB allocation.
    address_width = chunk * R + ADDRESS_PADDING
    address_base = 240 * 1024
    page_table_cols = (width + 7) // 8 * 8
    split_regions = page_size % REGION != 0
    inline_addresses = _can_stage_addresses(
        page_size, width, split_regions, address_base + (address_width + page_table_cols) * 4 + FULL_FLAG_BYTES)
    job_prefetch = inline_addresses and chunks == 1
    region_input_width = (chunk * R + 63) // 64 * 64
    sort_regions = inline_addresses and not split_regions and chunk * R >= KV_SORT_REGIONS
    position_limit = min(width * page_size - 1, (1 << 31) - 2)
    full_flag_base = address_base + address_width * 4
    page_table_base = full_flag_base + FULL_FLAG_BYTES
    _load_region_addresses, _resolve_regions_scalar, _is_full_tile = _make_address_stages(
        rc, width, page_size, cache_rows, split_regions, inline_addresses,
        region_input_width, position_limit, sort_regions, kv_ub_base,
    )
    _prefetch_kv, _pack_kv = _make_kv_stages(
        page_size, cache_rows, width, split_regions, inline_addresses, job_prefetch, sync_scope,
    )
    compute_qk, compute_pv = _make_cube_stages(heads, sync_scope)
    _softmax, _update_online_state, _normalize_and_cast = _make_attention_vectors(dt, m_tile)
    merge_rows = _make_merge_stage(dt, rows, heads, chunks, fused=True)

    @pl.jit(auto_mutex=True, name="sparse_decode_attention_" + key)
    def sparse_decode_attention_kernel(
        q: pl.Tensor[[rows, heads, D], dt], cache: pl.Tensor[[cache_rows, 2 * D], dt],
        regions: pl.Tensor[[rows, rc], pl.DT_INT64],
        table: pl.Tensor[[requests, width], pl.DT_INT32],
        pos: pl.Tensor[[rows], pl.DT_INT64], active: pl.Tensor[[rows], pl.DT_INT32],
        stats: pl.Tensor[[jobs, heads, 2], pl.DT_FP32],
        partial: pl.Tensor[[jobs, heads, D], pl.DT_FP32], scale: pl.DT_FP32,
        groups: pl.DT_INT32, qlen: pl.DT_INT32,
        output: pl.Tensor[[rows, heads, D], dt],
    ):
        """Process query/group partitions with a mixed Cube and Vector pipeline."""
        score = pl.make_tile_group(type=pl.TileType(shape=[aiv_heads, T], dtype=pl.DT_FP32,
                                   target_memory=pl.MemorySpace.Vec), addrs=0, depth=2, mutex_ids="auto")
        p_l1 = pl.make_tile_group(type=pl.TileType(shape=[m_tile, T], dtype=dt,
                                  target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                                  addrs=p_addr, depth=2, mutex_ids="auto")
        kv_l1 = pl.make_tile_group(
            type=pl.TileType(shape=[T, 2 * D], dtype=dt, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=slot_addrs, depth=4, mutex_ids=None)
        pv_ub = pl.make_tile_group(
            type=pl.TileType(shape=[aiv_heads, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
            addrs=pv_ub_addr, depth=6, mutex_ids="auto")
        with pl.section_cube():
            k_l1 = pl.make_tile_group(type=pl.TileType(shape=[D, T], dtype=dt,
                                      target_memory=pl.MemorySpace.Mat, layout=pl.ZN),
                                      addrs=slot_addrs, depth=4, mutex_ids=None)
            v_l1 = pl.make_tile_group(type=pl.TileType(shape=[T, 64], dtype=dt,
                                      target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                                      addrs=v_addrs, depth=12, mutex_ids=None)
            q_l1 = pl.make_tile_group(type=pl.TileType(shape=[m_tile, D], dtype=dt,
                                      target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
                                      addrs=q_addr, depth=4, mutex_ids="auto")
            la = pl.make_tile_group(type=pl.TileType(shape=[m_tile, T], dtype=dt,
                                    target_memory=pl.MemorySpace.Left, compact=1),
                                    addrs=0, depth=4, mutex_ids="auto")
            lb = pl.make_tile_group(type=pl.TileType(shape=[64, 128], dtype=dt,
                                    target_memory=pl.MemorySpace.Right, compact=1),
                                    addrs=0, depth=4, mutex_ids="auto")
            qk_la = pl.reinterpret(la, shape=[m_tile, 64])
            pv_lb = pl.reinterpret(lb, shape=[T, 64])
            qk_acc = pl.make_tile_group(type=pl.TileType(shape=[m_tile, T], dtype=pl.DT_FP32,
                                        target_memory=pl.MemorySpace.Acc, compact=1),
                                        addrs=0, depth=1, mutex_ids="auto")
            pv_acc = pl.make_tile_group(type=pl.TileType(shape=[m_tile, 64], dtype=pl.DT_FP32,
                                        target_memory=pl.MemorySpace.Acc, compact=1),
                                        addrs=m_tile * T * 4, depth=2, mutex_ids="auto")
        with pl.section_vector():
            subblock = pl.get_subblock_idx()
            head_start = subblock * aiv_heads
            live_heads = aiv_heads - subblock if odd_heads else aiv_heads
            address_block = pl.make_tile_group(
                type=pl.TileType(shape=[1, address_width], dtype=pl.DT_INT32,
                                 target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
                addrs=address_base, depth=1, mutex_ids=None)
            if inline_addresses:
                # Stage IDs in the raw KV bank before issuing the first KV load.
                region_input = pl.make_tile_group(
                    type=pl.TileType(shape=[1, region_input_width], dtype=pl.DT_INT64,
                                     target_memory=pl.MemorySpace.Vec, valid_shape=[-1, -1]),
                    addrs=kv_ub_base, depth=1, mutex_ids=None)
                full_flag = pl.make_tile_group(
                    type=pl.TileType(shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
                    addrs=full_flag_base, depth=1, mutex_ids=None)
                page_tile = pl.make_tile_group(
                    type=pl.TileType(shape=[1, page_table_cols], dtype=pl.DT_INT32,
                                     target_memory=pl.MemorySpace.Vec, valid_shape=[1, width]),
                    addrs=page_table_base, depth=1, mutex_ids=None)
                tile_flags = pl.make_tile_group(
                    type=pl.TileType(shape=[1, (chunk + 7) // 8 * 8], dtype=pl.DT_FP32,
                                     target_memory=pl.MemorySpace.Vec),
                    addrs=36 * 1024, depth=1, mutex_ids=None)
            if finish_row:
                # The raw KV ring has drained by the time output is normalized.
                cast_out = pl.make_tile_group(
                    type=pl.TileType(shape=[aiv_heads, D], dtype=dt, target_memory=pl.MemorySpace.Vec),
                    addrs=output_ub_base, depth=1, mutex_ids="auto")
            raw, full, pair, nz, lines = _kv_worker_buffers(dt, kv_ub_base, lane_banks, split_regions)
            p_nz = pl.make_tile_group(
                type=pl.TileType(shape=[m_tile, T], dtype=dt, target_memory=pl.MemorySpace.Vec,
                                 layout=pl.NZ, valid_shape=[-1, -1] if odd_heads else [aiv_heads, T]),
                addrs=2 * score_bytes + probability_bytes, depth=1, mutex_ids="auto")
            if odd_heads and live_heads > 0:
                pl.set_validshape(p_nz.current(), [live_heads, T])
            if not inline_addresses:
                tile_flags = p_nz
            tile_stats = pl.make_tile_group(
                type=pl.TileType(shape=[aiv_heads, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
                addrs=metadata_addr + 320, depth=stat_depth, mutex_ids="auto")

            running = pl.make_tile_group(
                type=pl.TileType(shape=[aiv_heads, D], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
                addrs=pv_ub_addr + 6 * pv_bytes, depth=1, mutex_ids="auto")
            running_stats = pl.make_tile_group(
                type=pl.TileType(shape=[aiv_heads, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec),
                addrs=pv_ub_addr + 9 * pv_bytes, depth=1, mutex_ids="auto")

        # Each mixed block processes its share of query/group rows and region splits.
        cores = pl.get_block_num()
        core = pl.get_block_idx() // pl.get_subblock_num()
        for base in pl.range(core, rows * chunks, cores * 4):
            with pl.section_cube():
                for batch in pl.range(4):
                    work = base + batch * cores
                    if work < rows * chunks:
                        qt = q_l1[batch]
                        pl.set_validshape(qt, [heads, D])
                        qrow = _query_row(work // chunks, groups, qlen)
                        pl.load(qt, q, [qrow, 0, 0])
            for batch in pl.range(4):
                work = base + batch * cores
                if work < rows * chunks:
                    row = _query_row(work // chunks, groups, qlen)
                    first = work % chunks * chunk
                    count = pl.min(chunk, tiles - first)
                    group = row % groups
                    request = row // groups // qlen
                    position = pl.getval(pos, row)
                    enabled = pl.getval(active, row)
                    row_full = False
                    has_following = job_prefetch and batch < 3 and work + cores < rows * chunks
                    with pl.section_vector():
                        addr = address_block.current()
                        page_source = page_tile.current() if inline_addresses and split_regions else table
                        if inline_addresses:
                            if job_prefetch and batch > 0:
                                row_full = pl.getval(full_flag.current(), 0) > 0.0
                            else:
                                row_full = _load_region_addresses(
                                    addr, region_input, page_tile.current(), full_flag.current(), tile_flags.current(),
                                    regions, table, row, request, first, count, position, enabled, groups, group)
                        else:
                            mask_pos = position if enabled != 0 else -1
                            mask_pos = pl.max(-1, pl.min(mask_pos, position_limit))
                            row_full = _resolve_regions_scalar(
                                addr, regions, table, row, request, group, groups, mask_pos, first * R, count * R,
                            )
                        if not (job_prefetch and batch > 0):
                            _prefetch_kv(
                                cache, addr, raw, full, 0,
                                _is_full_tile(row_full, tile_flags.current(), first, 0),
                                lines, page_source, request, groups, group,
                            )
                        if count > 1:
                            _prefetch_kv(
                                cache, addr, raw, full, 1,
                                _is_full_tile(row_full, tile_flags.current(), first, 1),
                                lines, page_source, request, groups, group,
                            )
                        _pack_kv(pair, nz, kv_l1, 0, count, has_following)
                    next_prefetch_tick = count - 1
                    if job_prefetch and not split_regions and rc % R == 0:
                        # The final KV tile has been packed by count - 2. A complete
                        # row's last softmax tiles no longer need the address buffer.
                        if row_full and count > 1:
                            next_prefetch_tick = count - 2
                    # Prime the L1 ring before giving PV priority in steady state.
                    with pl.section_cube():
                        prologue = pl.min(count + 1, 8)
                        for tick in pl.range(prologue):
                            if tick < count:
                                compute_qk(q_l1[batch], k_l1, score, qk_acc, qk_la, lb, tick)
                            if tick > 0:
                                compute_pv(p_l1, v_l1, pv_acc, la, pv_lb, pv_ub, tick - 1, count)
                        for tick in pl.range(prologue, count + 1):
                            if tick > 0:
                                compute_pv(p_l1, v_l1, pv_acc, la, pv_lb, pv_ub, tick - 1, count)
                            if tick < count:
                                compute_qk(q_l1[batch], k_l1, score, qk_acc, qk_la, lb, tick)
                    for tick in pl.range(count + 1):
                        with pl.section_vector():
                            if tick + 1 < count:
                                next_tile = tick + 1
                                if next_tile + 1 < count:
                                    _prefetch_kv(
                                        cache, address_block.current(), raw, full, next_tile + 1,
                                        _is_full_tile(row_full, tile_flags.current(), first, next_tile + 1),
                                        lines, page_source, request, groups, group,
                                    )
                                _pack_kv(pair, nz, kv_l1, next_tile, count, has_following)
                            if tick < count:
                                prob = p_nz.current()
                                pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=tick % 2,
                                                          sync_mode=sync_scope)
                                stat_tile = tile_stats[tick % stat_depth]
                                score_tile = score[tick % 2]
                                addr = address_block.current()
                                if _is_full_tile(row_full, tile_flags.current(), first, tick):
                                    _softmax(score_tile, prob, addr, stat_tile, tick * R, scale, live_heads, False)
                                else:
                                    _softmax(score_tile, prob, addr, stat_tile, tick * R, scale, live_heads, True)
                                if heads > 1 or live_heads > 0:
                                    pl.insert(p_l1[tick % 2], prob, [head_start, 0])
                                pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=2 + tick % 2,
                                                         sync_mode=sync_scope)
                                if job_prefetch and has_following and tick == next_prefetch_tick:
                                    # The last softmax has consumed the current address block.
                                    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=7)
                                    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=7)
                                    next_row = _query_row(work + cores, groups, qlen)
                                    next_group = next_row % groups
                                    next_request = next_row // groups // qlen
                                    next_full = _load_region_addresses(
                                        address_block.current(), region_input, page_tile.current(),
                                        full_flag.current(), tile_flags.current(),
                                        regions, table, next_row, next_request, 0, count,
                                        pl.getval(pos, next_row), pl.getval(active, next_row), groups, next_group)
                                    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=0)
                                    _prefetch_kv(
                                        cache, address_block.current(), raw, full, 0,
                                        _is_full_tile(next_full, tile_flags.current(), 0, 0),
                                        lines, page_source, next_request, groups, next_group)
                        with pl.section_vector():
                            if tick > 0:
                                prev = (tick - 1) % 2
                                pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=4 + prev,
                                                          sync_mode=sync_scope)
                                acc = running.current()
                                accu_stats = running_stats.current()
                                _update_online_state(
                                    acc, accu_stats, tile_stats[prev], pv_ub[prev], pv_ub[prev + 2], pv_ub[prev + 4],
                                    pl.astype(tick == 1, pl.DT_INT64), live_heads)
                                if tick == count and (heads > 1 or live_heads > 0):
                                    if finish_row:
                                        dst = cast_out.current()
                                        _normalize_and_cast(dst, acc, accu_stats, live_heads)
                                        pl.set_validshape(dst, [live_heads, D])
                                        pl.store(output, dst, [row, head_start, 0])
                                    else:
                                        pl.set_validshape(acc, [live_heads, D])
                                        pl.set_validshape(accu_stats, [live_heads, 2])
                                        partial_row = row * chunks + work % chunks
                                        pl.store(partial, acc, [partial_row, head_start, 0])
                                        pl.store(stats, accu_stats, [partial_row, head_start, 0])
                    with pl.section_cube():
                        pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=6, sync_mode=sync_scope)
                    with pl.section_vector():
                        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=6, sync_mode=sync_scope)
        if merge_in_kernel:
            with pl.section_vector():
                # Every AIV finishes the partial and statistics stores before reusing UB.
                pl.system.bar_mte3()
                pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                aivs = pl.get_subblock_num()
                merge_rows(partial, stats, output, core * aivs + pl.get_subblock_idx(), cores * aivs)
    return sparse_decode_attention_kernel


@functools.lru_cache(maxsize=64)
def _build_merge_kernel(dtype, rows, heads, tiles):
    """Build the standalone Vector merge for large partition counts."""
    dt = pl.DT_FP16 if dtype == torch.float16 else pl.DT_BF16
    merge_rows = _make_merge_stage(dt, rows, heads, tiles, fused=False)

    @pl.jit(auto_mutex=True, name=f"sparse_decode_attention_merge_{dtype}_{rows}_{heads}_{tiles}".replace(".", "_"))
    def sparse_decode_merge_kernel(
        partial: pl.Tensor[[rows * tiles, heads, D], pl.DT_FP32],
        stats: pl.Tensor[[rows * tiles, heads, 2], pl.DT_FP32],
        out: pl.Tensor[[rows, heads, D], dt],
    ):
        """Combine all partitions of each owned query/group row."""
        with pl.section_vector():
            merge_rows(partial, stats, out, pl.get_block_idx(), pl.get_block_num())
    return sparse_decode_merge_kernel

# Host validation, dispatch and public entry.


def core_counts(stream):
    """Return resource limits for a mixed one-Cube/two-Vector block and standalone Vector work."""
    get_stream_limit = getattr(torch.npu, "get_stream_limit", None)
    if get_stream_limit is None:
        properties = torch.npu.get_device_properties(stream.device)
        cube, vector = properties.cube_core_num, properties.vector_core_num
    else:
        limits = get_stream_limit(stream)
        cube, vector = limits["cube_core_num"], limits["vector_core_num"]
    return min(cube, vector // 2), vector


def _validate_metadata(regions, block_table, positions, active, rows, requests):
    """Check index and mask tensor shapes and dtypes."""
    if regions.ndim != 2 or regions.shape[0] != rows:
        raise ValueError("regions must have shape [rows, region_count]")
    if block_table.ndim != 2 or block_table.shape[0] < requests:
        raise ValueError("block_table must cover all requests")
    if positions.shape != (rows,) or active.shape != (rows,):
        raise ValueError("positions and active must have shape [rows]")
    if regions.dtype != torch.int64 or positions.dtype != torch.int64:
        raise TypeError("regions and positions must be INT64")
    if block_table.dtype != torch.int32:
        raise TypeError("block_table must be INT32")
    if active.dtype not in (torch.int32, torch.bool):
        raise TypeError("active must be INT32 or BOOL")


def _validate_inputs(query, kv_cache, regions, block_table, positions, active, out, query_len):
    """Check the operator input and output contract."""
    if query.ndim != 3 or query.shape[-1] != D or not 1 <= query.shape[1] <= 16:
        raise ValueError("query must have shape [rows, heads, 192], with 1 <= heads <= 16")
    if query.dtype not in NATIVE_DTYPES:
        raise TypeError("query must be FP16 or BF16")
    if kv_cache.ndim != 4 or kv_cache.shape[-1] != 2 * D or min(kv_cache.shape[1:3]) < 1:
        raise ValueError("kv_cache must have shape [pages, groups, block_size, 384]")
    if kv_cache.dtype != query.dtype:
        raise TypeError("kv_cache must match the query dtype (FP16 or BF16)")
    rows = query.shape[0]
    groups = kv_cache.shape[1]
    if not isinstance(query_len, int) or query_len < 1 or rows % (groups * query_len):
        raise ValueError("rows must be divisible by groups * query_len, with query_len >= 1")
    _validate_metadata(regions, block_table, positions, active, rows, rows // (groups * query_len))
    if out is not None and (out.shape != query.shape or out.dtype != query.dtype):
        raise ValueError("out must match query shape and dtype")
    tensors = (kv_cache, regions, block_table, positions, active, out)
    if query.device.type != "npu" or any(t is not None and t.device != query.device for t in tensors):
        raise ValueError("all tensors must be on the same NPU")


def _launch(q, kv_cache, regions, table, positions, active, out, scale, query_len, stream):
    """Choose the partition size and launch attention and any separate merge."""
    rows, heads, _ = q.shape
    _, groups, page_size, _ = kv_cache.shape
    cache = kv_cache.contiguous().view(-1, 2 * D)
    rc = regions.shape[1]
    tiles = (rc + R - 1) // R
    cube_cores, vector_cores = core_counts(stream)
    if not cube_cores:
        raise ValueError("Step-5 attention requires a Cube and two Vector cores")
    # Partition by available Cube cores and the UB metadata limit.
    splits_to_fill = (cube_cores + rows - 1) // rows
    chunk = min(64, (tiles + splits_to_fill - 1) // splits_to_fill)
    chunks = (tiles + chunk - 1) // chunk
    direct = _build_attention_kernel(
        q.dtype, rows, heads, cache.shape[0], rc, *table.shape, tiles, chunk, page_size=page_size,
    )
    stats = torch.empty((rows * chunks, heads, 2), device=q.device, dtype=torch.float32)
    partial = torch.empty((rows * chunks, heads, D), device=q.device, dtype=torch.float32)
    direct[stream, min(cube_cores, rows * chunks)](
        q, cache, regions, table, positions, active, stats, partial, scale, groups, query_len, out,
    )
    if chunks > 64:
        merge = _build_merge_kernel(out.dtype, rows, heads, chunks)
        merge[stream, min(vector_cores, rows * ((heads + 15) // 16))](partial, stats, out)


def sparse_decode_attention(
    query, kv_cache, regions, block_table, positions, active, out=None, *,
    scale=None, query_len=1, sync=True,
):
    """Run paged sparse attention on NPU and return the output tensor."""
    _validate_inputs(
        query, kv_cache, regions, block_table, positions, active, out, query_len,
    )
    scale = D ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")

    if out is None:
        out = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    if not query.shape[0]:
        return out

    with npu.device(query.device):
        stream = npu.current_stream(query.device)
        if not (regions.shape[1] and block_table.shape[1] and kv_cache.shape[0]):
            out.zero_()
        else:
            query = query.contiguous()
            result = out if out.is_contiguous() else torch.empty_like(query)
            _launch(
                query, kv_cache, regions.contiguous(), block_table.contiguous(), positions.contiguous(),
                active.to(dtype=torch.int32, memory_format=torch.contiguous_format),
                result, scale, query_len, stream,
            )
            if result is not out:
                out.copy_(result)
        if sync:
            stream.synchronize()
    return out
