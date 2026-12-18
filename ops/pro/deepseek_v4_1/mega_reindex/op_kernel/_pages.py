# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Candidate validation, physical page gathering and cache reuse."""

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf


def _previous_candidate(candidates, slot, count, valid_count, capacity, lane, block, invalid_block):
    before = pl.simt.warp_shfl_up(block, pl.simt.cast(1, pl.DT_UINT32))
    if lane % 32 == 0:
        before = invalid_block
        if valid_count and 0 < slot and slot <= count:
            raw_before = candidates[slot - 1]
            if raw_before >= 0 and raw_before < capacity // 8:
                before = raw_before
    return before


def _read_short_record(packed, payload, scales, record, lane, source):
    p0 = pl.simt.cast(0, pl.DT_UINT32)
    p1 = pl.simt.cast(0, pl.DT_UINT32)
    p2 = pl.simt.cast(0, pl.DT_UINT32)
    p3 = pl.simt.cast(0, pl.DT_UINT32)
    s = pl.simt.cast(0, pl.DT_UINT32)
    if source != 0:
        src = source - 1
        p0 = packed[src]
        p1 = packed[src + 32]
        p2 = packed[src + 64]
        p3 = packed[src + 96]
        if lane < 8:
            s = packed[src + 128]
    dst = record * 128 + lane
    payload[dst] = p0
    payload[dst + 32] = p1
    payload[dst + 64] = p2
    payload[dst + 96] = p3
    if lane < 8:
        scales[record * 8 + lane] = s


def _byte_address(active, page_table, batch, pages, logical, page, pool, page_stride):
    offset = pl.simt.cast(0, pl.DT_INT64)
    if active != 0:
        physical = page_table[batch * pages + logical // (page // 8)]
        if physical >= 0 and physical < pool:
            offset = pl.simt.cast(physical, pl.DT_INT64) * page_stride + (logical % (page // 8)) * 544
            offset = offset + 1
    return offset


def _populate_lookup(lane, prior, previous_mask, shared, partner_mask, lookup):
    for key in pl.range(lane, 16384, 256):
        lookup[0, key] = pl.simt.cast(0, pl.DT_UINT16)
    pl.simt.syncthreads()
    for pos in pl.range(lane, 2048, 256):
        key = prior[0, pos]
        if 0 <= key and key < 16384:
            if previous_mask[pos] != 0 or (shared and partner_mask[pos] != 0):
                lookup[0, key] = pl.simt.cast(pos + 1, pl.DT_UINT16)
    pl.simt.syncthreads()


def _mark_reusable_row(invalid, current, flags, lane, fast):
    invalid = pl.simt.warp_reduce_add(invalid)
    pl.simt.syncthreads()
    if lane % 32 == 0:
        current[0, 2048 + lane // 32] = invalid
    pl.simt.syncthreads()
    if lane == 0:
        total = pl.simt.cast(0, pl.DT_INT32)
        for w in pl.range(8):
            total = total + current[0, 2048 + w]
        if fast != 0 and total == 0:
            flags[0] = pl.simt.cast(3, pl.DT_INT32)


def _resolve_partial_miss(logical, table, pool, stride):
    record = pl.simt.cast(0, pl.DT_UINT32)
    physical = table[logical >> 4]
    if physical >= 0 and physical < pool:
        record = pl.simt.cast(physical, pl.DT_UINT32) * stride + (logical & 15) * 68 + 2147483648
    return record


def _lookup_partial_record(mask, shared, other_mask, plan, slot):
    cached = pl.simt.cast(0, pl.DT_UINT32)
    if mask[slot] != 0 or (shared and other_mask[slot] != 0):
        cached = plan[slot]
    return cached


def _miss_source(cached, mask, shared, other_mask, slot, mapping, page_table, pool, stride_words):
    source = pl.simt.cast(0, pl.DT_UINT32)
    if cached >= 2147483648:
        source = cached - 2147483648 + 1
    elif cached == 0:
        if mask[slot] != 0 or (shared and other_mask[slot] != 0):
            logical = pl.simt.cast(mapping[slot], pl.DT_UINT32)
            source = _pa128_address(logical, page_table, pool, stride_words)
    return source


def _nz_prior_address(cached, prior_slots, lane):
    pair = (cached - 1) // 4096
    compact_slot = pl.simt.cast(prior_slots[cached - 1], pl.DT_UINT32)
    panel = pair * 128 + compact_slot // 32
    within = (compact_slot % 32) * 32
    return panel * 2048 + within + (lane // 4 % 2) * 1024 + (lane // 8) * 4 + lane % 4


def _sort_pass(scratch, lane, level, stride):
    """All 256 threads exchange disjoint pairs, then join before the next stride."""
    for pair in pl.range(lane, 1024, 256):
        low = pair // stride * 2 * stride + pair % stride
        high = low + stride
        a = scratch[0, low]
        b = scratch[0, high]
        reverse = ((low >> level) & 1) != 0
        swap_ascending = not reverse and a > b
        if swap_ascending or (reverse and a < b):
            scratch[0, low] = b
            scratch[0, high] = a
    pl.simt.syncthreads()


def _check_slots(candidates, lane, count, capacity, limit):
    mismatch = pl.simt.cast(0, pl.DT_INT32)
    for slot in pl.range(lane, count, 256):
        key = candidates[slot]
        if key < 0 or key >= capacity // 8 or key * 8 + 7 >= limit:
            mismatch = pl.simt.cast(1, pl.DT_INT32)
        for row in pl.range(1, 6):
            if candidates[row * 2048 + slot] != key:
                mismatch = pl.simt.cast(1, pl.DT_INT32)
    return mismatch


@pl.vector_function(mode="simt", max_threads=256)
def _check_batch_candidates(candidates, counts, uses, kv, cu, scratch, common, batch, capacity):
    lane = pl.simt.linear_thread_idx()
    count = counts[0]
    mismatch = pl.simt.cast(0, pl.DT_INT32)
    limit = kv[batch] - 5
    wrong_offsets = cu[0] != batch * 6 or cu[1] != (batch + 1) * 6
    if count != 2048 or kv[batch] > capacity or wrong_offsets:
        mismatch = pl.simt.cast(1, pl.DT_INT32)
    for row in pl.range(1, 6):
        if counts[row] != count:
            mismatch = pl.simt.cast(1, pl.DT_INT32)
    if mismatch == 0:
        mismatch = _check_slots(candidates, lane, count, capacity, limit)
    mismatch = pl.simt.warp_reduce_max(mismatch)
    if lane % 32 == 0:
        scratch[0, lane // 32] = mismatch
    pl.simt.syncthreads()
    if lane == 0:
        for warp in pl.range(8):
            if scratch[0, warp] != 0:
                mismatch = pl.simt.cast(1, pl.DT_INT32)
        common[batch] = pl.simt.cast(0, pl.DT_INT32)
        if mismatch == 0 and uses[batch] == 6:
            common[batch] = uses[batch]


@pl.vector_function(mode="simt", max_threads=32)
def _stage_visibility(cuq, usedq, usedk, batch, seq, local, capacity, scratch):
    limit = pl.simt.cast(0, pl.DT_INT32)
    if cuq[0] == batch * seq and cuq[1] == (batch + 1) * seq:
        if local < usedq[0] and usedq[0] <= seq and usedk[0] <= capacity:
            limit = usedk[0] - usedq[0] + local + 1
    # First 2048 slots store candidates, followed by eight warp totals.
    if pl.simt.linear_thread_idx() == 0:
        scratch[0, 2056] = limit


def _publish_row_flags(scratch, mapping, visible, flags, other_count, count, status, lane):
    warp_status = pl.simt.warp_reduce_add(status)
    if lane % 32 == 0:
        scratch[0, 2048 + lane // 32] = warp_status
    pl.simt.syncthreads()
    total = pl.simt.cast(0, pl.DT_INT32)
    for warp in pl.range(8):
        total = total + scratch[0, 2048 + warp]
    if lane == 0:
        shared = pl.simt.cast(0, pl.DT_INT32)
        if (total & 261632) == 0 and count == other_count[0]:
            shared = pl.simt.cast(1, pl.DT_INT32)
        mapping[2048] = shared
        visible[0] = pl.simt.cast(16384, pl.DT_INT32)
        linear = pl.simt.cast(0, pl.DT_INT32)
        if total < 262144 and (total & 511) == 0:
            linear = pl.simt.cast(1, pl.DT_INT32)
        flags[0] = linear
    return total


def _sort_masked_row(scratch, lane, invalid_block, limit, mask, mapping):
    for level in pl.range(1, 12):
        for step in pl.range(level):
            stride = 1 << (level - step - 1)
            _sort_pass(scratch, lane, level, stride)
    for slot in pl.range(lane, 2048, 256):
        block = scratch[0, slot]
        live = pl.simt.cast(0, pl.DT_INT32)
        if block != invalid_block and block * 8 < limit:
            if slot == 0 or scratch[0, slot - 1] != block:
                live = pl.simt.min(8, limit - block * 8)
        mask[slot] = pl.simt.cast(live, pl.DT_UINT8)
        mapping[slot] = block


@pl.vector_function(mode="simt", max_threads=256)
def _long_mask(
    candidates,
    other,
    counts,
    other_count,
    mask,
    visible,
    mapping,
    scratch,
    flags,
    capacity,
):
    lane = pl.simt.linear_thread_idx()
    count = counts[0]
    valid_count = 0 <= count and count <= 2048
    invalid_block = pl.simt.cast(2147483647, pl.DT_INT32)
    limit = scratch[0, 2056]
    status = pl.simt.cast(0, pl.DT_INT32)
    # Nine bits per flag retain the sum over all 256 threads without carry.
    active_count = pl.simt.cast(0, pl.DT_INT32)
    if valid_count:
        active_count = count
    # All lanes in a warp must reach warp_shfl_up, including the last warp.
    scan_count = (active_count + 31) // 32 * 32
    for slot in pl.range(lane, scan_count, 256):
        block = invalid_block
        if slot < active_count:
            raw = candidates[slot]
            if raw >= 0 and raw < capacity // 8:
                block = raw
            if block != other[slot]:
                status = pl.simt.cast(status | 512, pl.DT_INT32)
        before = _previous_candidate(candidates, slot, count, valid_count, capacity, lane, block, invalid_block)
        if slot > 0 and block < before:
            status = pl.simt.cast(status | 1, pl.DT_INT32)
        live = pl.simt.cast(0, pl.DT_INT32)
        if block != invalid_block and block * 8 < limit:
            if slot == 0 or before != block:
                live = pl.simt.min(8, limit - block * 8)
        if slot < count and (block != slot or live == 0):
            status = pl.simt.cast(status | 262144, pl.DT_INT32)
        scratch[0, slot] = block
        mask[slot] = pl.simt.cast(live, pl.DT_UINT8)
        mapping[slot] = block
    for slot in pl.range(scan_count + lane, 2048, 256):
        scratch[0, slot] = invalid_block
        mask[slot] = pl.simt.cast(0, pl.DT_UINT8)
        mapping[slot] = invalid_block
    total = _publish_row_flags(scratch, mapping, visible, flags, other_count, count, status, lane)
    if (total & 511) != 0:
        _sort_masked_row(scratch, lane, invalid_block, limit, mask, mapping)


@pl.vector_function
def _clear_payload(keys, scales):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    zero = vf.full(0, p, dtype=pl.DT_UINT8)
    for off in pl.range(0, 8192, 256):
        vf.store_align(keys, zero, p, off)
    for off in pl.range(0, 512, 256):
        vf.store_align(scales, zero, p, off)


@pl.vector_function(mode="simt", max_threads=512)
def _gather_short_pages(packed, payload, scales, page_table, lengths, base, total, records_per_batch, layout):
    records_per_page = pl.simt.cast(layout[0, 0], pl.DT_UINT32)
    page_stride_words = pl.simt.cast(layout[0, 1], pl.DT_UINT32)
    pool = layout[0, 2]
    pages = records_per_batch // records_per_page
    tid = pl.simt.cast(pl.simt.linear_thread_idx(), pl.DT_UINT32)
    record = pl.simt.cast(base, pl.DT_UINT32) + (tid >> 5)
    lane = tid & 31
    if record < pl.simt.cast(total, pl.DT_UINT32):
        batch = record // records_per_batch
        slot = record % records_per_batch
        page_id = slot // records_per_page
        in_page = slot % records_per_page
        source = pl.simt.cast(0, pl.DT_UINT32)
        if pl.simt.cast(page_id * records_per_page * 8, pl.DT_INT32) < lengths[batch]:
            physical = page_table[batch * pages + page_id]
            if 0 <= physical and physical < pool:
                src = pl.simt.cast(physical, pl.DT_UINT32) * page_stride_words + in_page * 136 + lane
                source = src + 1
        _read_short_record(packed, payload, scales, record, lane, source)


def _record_visible(mapping, block_mask, owner, width, slot):
    active = 1
    if block_mask[owner * (width // 8) + slot] == 0:
        active = 0
        if mapping[owner * 2049 + 2048] != 0 and block_mask[(owner ^ 1) * (width // 8) + slot] != 0:
            active = 1
    return active


def _write_active_record(packed, payload, scales, record, lane, active, offset):
    for word in pl.range(4):
        index = word * 32 + lane
        val = pl.simt.cast(0, pl.DT_UINT32)
        if active != 0:
            val = packed[offset // 4 + index]
        payload[record * 128 + index] = val
    if lane < 8:
        val = pl.simt.cast(0, pl.DT_UINT32)
        if active != 0:
            val = packed[offset // 4 + 128 + lane]
        scales[record * 8 + lane] = val


@pl.vector_function(mode="simt", max_threads=256)
def _gather_records(packed, payload, scales, page_table, mapping, block_mask, lengths, base, layout, page_stride):
    total = layout[0, 0]
    length = layout[0, 1]
    width = layout[0, 2]
    pages = layout[0, 3]
    page = layout[0, 4]
    seq = layout[0, 5]
    compact = layout[0, 6]
    pool = layout[0, 7]
    tid = pl.simt.linear_thread_idx()
    warp = tid // 32
    lane = tid % 32
    for chunk in pl.range(2):
        record = base + chunk * 8 + warp
        if record < total:
            owner = record // (length // 8)
            slot = record % (length // 8)
            batch = owner
            logical = slot
            active = 1
            if compact != 0:
                batch = owner // seq
                logical = mapping[owner * 2049 + slot]
                active = _record_visible(mapping, block_mask, owner, width, slot)
            elif (slot * 8 // page) * page >= lengths[batch]:
                active = 0
            addr = _byte_address(active, page_table, batch, pages, logical, page, pool, page_stride)
            active = 0
            offset = pl.simt.cast(0, pl.DT_INT64)
            if addr != 0:
                active = 1
                offset = addr - 1
            _write_active_record(packed, payload, scales, record, lane, active, offset)


def _write_record_warp(packed, payload, scales, base, slot, lane, source):
    source = pl.simt.warp_shfl(source, pl.simt.cast(0, pl.DT_INT32))
    lo = pl.simt.cast(0, pl.DT_UINT64)
    hi = pl.simt.cast(0, pl.DT_UINT64)
    if source != 0:
        lo = packed[source + lane - 1]
        hi = packed[source + lane + 31]
    record = base + slot
    payload[record * 64 + lane] = lo
    payload[record * 64 + lane + 32] = hi
    if lane < 4:
        value = pl.simt.cast(0, pl.DT_UINT64)
        if source != 0:
            value = packed[source + lane + 63]
        scales[record * 4 + lane] = value


def _write_record_half_warp(packed, payload, scales, base, slot, tid, source):
    lane = tid & 15
    source = pl.simt.warp_shfl(source, pl.simt.cast(tid & 16, pl.DT_INT32))
    p0 = pl.simt.cast(0, pl.DT_UINT64)
    p1 = pl.simt.cast(0, pl.DT_UINT64)
    p2 = pl.simt.cast(0, pl.DT_UINT64)
    p3 = pl.simt.cast(0, pl.DT_UINT64)
    if source != 0:
        p0 = packed[source + lane - 1]
        p1 = packed[source + lane + 15]
        p2 = packed[source + lane + 31]
        p3 = packed[source + lane + 47]
    record = base + slot
    payload[record * 64 + lane] = p0
    payload[record * 64 + lane + 16] = p1
    payload[record * 64 + lane + 32] = p2
    payload[record * 64 + lane + 48] = p3
    if lane < 4:
        value = pl.simt.cast(0, pl.DT_UINT64)
        if source != 0:
            value = packed[source + lane + 63]
        scales[record * 4 + lane] = value


def _pa128_address(block, page_table, pool, page_stride_words):
    source = pl.simt.cast(0, pl.DT_UINT32)
    if block >= 0:
        logical = pl.simt.cast(block, pl.DT_UINT32)
        physical = page_table[logical >> 4]
        if 0 <= physical and physical < pool:
            source = pl.simt.cast(physical, pl.DT_UINT32) * page_stride_words + (logical & 15) * 68 + 1
    return source


@pl.vector_function(mode="simt", max_threads=1024)
def _gather_compact_records(
    packed, payload, scales, page_table, mapping, mask, other_mask, first_record, layout, shared
):
    records_per_page = layout[0, 0]
    page_stride_words = pl.simt.cast(layout[0, 1], pl.DT_UINT32)
    pool = layout[0, 2]
    first = first_record % 2048
    tid = pl.simt.linear_thread_idx()
    lane = tid % 32
    slot = first + tid // 32
    source = pl.simt.cast(0, pl.DT_UINT32)
    if lane == 0:
        live = mask[slot] != 0
        if shared != 0 and other_mask[slot] != 0:
            live = True
        if live:
            logical = mapping[slot]
            physical = page_table[logical // records_per_page]
            if 0 <= physical and physical < pool:
                source = (
                    pl.simt.cast(physical, pl.DT_UINT32) * page_stride_words
                    + pl.simt.cast(logical % records_per_page, pl.DT_UINT32) * 68
                    + 1
                )
    _write_record_warp(packed, payload, scales, first_record - first, slot, lane, source)


@pl.vector_function
def _prepare_cached_pa_addresses(candidates, table, output, stride_words: pl.DT_INT64, pool: pl.DT_INT32):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    page_stride = vf.full(stride_words, p, dtype=pl.DT_UINT32)
    for off in pl.range(0, 2048, 64):
        logical = vf.load_align(candidates, off, dtype=pl.DT_INT32)
        logical_u = vf.bit_cast(logical, dtype=pl.DT_UINT32)
        safe = vf.mins(logical_u, 16383, p)
        idx = vf.shift_right(safe, 4, p)
        phys = vf.gather(table, idx, p)
        phys_u = vf.bit_cast(phys, dtype=pl.DT_UINT32)
        within = vf.and_(safe, vf.full(15, p, dtype=pl.DT_UINT32), p)
        addr = vf.mul(phys_u, page_stride, p)
        addr = vf.add(addr, vf.muls(within, 68, p), p)
        addr = vf.adds(addr, 1, p)
        range_mask = vf.lt(logical_u, vf.full(16384, p, dtype=pl.DT_UINT32), p)
        phys_mask = vf.lt(phys_u, vf.full(pool, p, dtype=pl.DT_UINT32), p)
        addr = vf.select(addr, vf.full(0, p, dtype=pl.DT_UINT32), range_mask)
        addr = vf.select(addr, vf.full(0, p, dtype=pl.DT_UINT32), phys_mask)
        vf.store_align(output + off, addr, p)
    vf.mem_bar()


@pl.vector_function(mode="simt", max_threads=256)
def _validate_cached_pa_addresses(plan, mask, flags, counts):
    lane = pl.simt.linear_thread_idx()
    invalid = pl.simt.cast(0, pl.DT_INT32)
    for slot in pl.range(lane, 2048, 256):
        if plan[0, slot] == 0 or mask[slot] == 0:
            invalid = pl.simt.cast(1, pl.DT_INT32)
    invalid = pl.simt.warp_reduce_add(invalid)
    if lane % 32 == 0:
        counts[0, lane // 32] = invalid
    pl.simt.syncthreads()
    if lane == 0:
        total = pl.simt.cast(0, pl.DT_INT32)
        for warp in pl.range(8):
            total = total + counts[0, warp]
        if total == 0 and flags[0] == 0:
            flags[0] = pl.simt.cast(2, pl.DT_INT32)


@pl.vector_function
def _check_full_candidate_row(candidates, plan, checked, block_limit: pl.DT_INT64):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    lane = vf.arange(0, dtype=pl.DT_UINT32)
    one = vf.full(1, p, dtype=pl.DT_INT32)
    zero = vf.full(0, p, dtype=pl.DT_INT32)
    minus_one = vf.full(-1, p, dtype=pl.DT_INT32)
    upper_bound = vf.full(block_limit, p, dtype=pl.DT_INT32)
    valid = one
    for off in pl.range(0, 2048, 64):
        current = vf.load_align(candidates, off, dtype=pl.DT_INT32)
        prev_index = vf.sub(vf.maxs(vf.adds(lane, off, p), 1, p), vf.full(1, p, dtype=pl.DT_UINT32), p)
        previous = vf.gather(candidates, prev_index, p)
        initial = vf.eq(vf.adds(lane, off, p), vf.full(0, p, dtype=pl.DT_UINT32), p)
        previous = vf.select(minus_one, previous, initial)
        valid = vf.select(valid, zero, vf.gt(current, previous, p))
        valid = vf.select(valid, zero, vf.lt(current, upper_bound, p))
        addresses = vf.load_align(plan, off, dtype=pl.DT_UINT32)
        valid = vf.select(valid, zero, vf.ne(addresses, vf.bit_cast(zero, dtype=pl.DT_UINT32), p))
    all_valid = vf.reduce_min(valid, p)
    vf.store_align(checked, all_valid, vf.update_mask(1, dtype=pl.DT_INT32))
    vf.mem_bar()


@pl.vector_function(mode="simt", max_threads=256)
def _export_full_candidate_row(candidates, mapping, flags, visible):
    lane = pl.simt.linear_thread_idx()
    for slot in pl.range(lane, 2048, 256):
        mapping[slot] = candidates[0, slot]
    if lane == 0:
        mapping[2048] = pl.simt.cast(0, pl.DT_INT32)
        flags[0] = pl.simt.cast(2, pl.DT_INT32)
        visible[0] = pl.simt.cast(16384, pl.DT_INT32)


@pl.vector_function
def _full_candidate_mask(mask):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    full = vf.full(8, p, dtype=pl.DT_UINT8)
    for off in pl.range(0, 2048, 256):
        vf.store_align(mask, full, p, off)


@pl.vector_function(mode="simt", max_threads=256)
def _address_rows(scratch, table, plan, stride, pool, capacity, flags, mask):
    lane = pl.simt.linear_thread_idx()
    invalid = pl.simt.cast(0, pl.DT_INT32)
    for slot in pl.range(lane, 2048, 256):
        logical = scratch[0, slot]
        offset = pl.simt.cast(0, pl.DT_UINT32)
        if logical >= 0 and logical < capacity:
            page = table[logical >> 4]
            if page >= 0 and page < pool:
                offset = pl.simt.cast(page, pl.DT_UINT32) * stride + (logical & 15) * 68 + 1
        plan[slot] = offset
        if offset == 0 or mask[slot] == 0:
            invalid = pl.simt.cast(1, pl.DT_INT32)
    invalid = pl.simt.warp_reduce_add(invalid)
    if lane % 32 == 0:
        scratch[0, 2048 + lane // 32] = invalid
    pl.simt.syncthreads()
    if lane == 0:
        total = pl.simt.cast(0, pl.DT_INT32)
        for w in pl.range(8):
            total = total + scratch[0, 2048 + w]
        if total == 0 and flags[0] == 0:
            flags[0] = pl.simt.cast(2, pl.DT_INT32)


@pl.vector_function(mode="simt", max_threads=1024)
def _gather_addressed(packed, payload, scales, mapping, mask, other_mask, base, first, shared):
    tid = pl.simt.cast(pl.simt.linear_thread_idx(), pl.DT_UINT32)
    lane = tid & 15
    slot = first + (tid >> 4)
    source = pl.simt.cast(0, pl.DT_UINT32)
    if lane == 0:
        live = mask[slot] != 0
        if shared != 0:
            live = live or other_mask[slot] != 0
        if live:
            source = mapping[slot]
    _write_record_half_warp(packed, payload, scales, base, slot, tid, source)


@pl.vector_function(mode="simt", max_threads=1024)
def _gather_compact_records_pa128(
    packed, payload, scales, page_table, mapping, mask, other_mask, first_record, layout, shared
):
    tid = pl.simt.cast(pl.simt.linear_thread_idx(), pl.DT_UINT32)
    lane = tid & 15
    first = first_record % 2048
    slot = first + (tid >> 4)
    source = pl.simt.cast(0, pl.DT_UINT32)
    if lane == 0:
        live = mask[slot] != 0
        if shared != 0:
            live = live or other_mask[slot] != 0
        if live:
            stride = pl.simt.cast(layout[0, 1], pl.DT_UINT32)
            source = _pa128_address(mapping[slot], page_table, layout[0, 2], stride)
    _write_record_half_warp(packed, payload, scales, first_record - first, slot, tid, source)


@pl.vector_function(mode="simt", max_threads=1024)
def _gather_compact_records_pa128_shared(
    packed, payload, scales, page_table, mapping, mask, other_mask, base, first, layout
):
    tid = pl.simt.linear_thread_idx()
    lane = tid % 32
    slot = first + tid // 32
    source = pl.simt.cast(0, pl.DT_UINT32)
    if lane == 0:
        live = mask[slot] != 0
        live = live or other_mask[slot] != 0
        if live:
            stride = pl.simt.cast(layout[0, 1], pl.DT_UINT32)
            source = _pa128_address(mapping[slot], page_table, layout[0, 2], stride)
    _write_record_warp(packed, payload, scales, base, slot, lane, source)


def _prior_record(prior, logical, previous_mask, partner_mask, shared, old_owner):
    record = pl.simt.cast(0, pl.DT_UINT32)
    low = pl.simt.cast(0, pl.DT_INT32)
    high = pl.simt.cast(2048, pl.DT_INT32)
    while low < high:
        mid = pl.simt.cast((low + high) // 2, pl.DT_INT32)
        if prior[0, mid] < logical:
            low = pl.simt.cast(mid + 1, pl.DT_INT32)
        else:
            high = mid
    if low < 2048 and prior[0, low] == logical:
        if previous_mask[low] != 0 or (shared and partner_mask[low] != 0):
            record = pl.simt.cast(old_owner * 2048 + low + 1, pl.DT_UINT32)
    return record


def _find_prior_slot(logical, lookup, prior, previous_mask, partner_mask, shared, old_owner):
    record = pl.simt.cast(0, pl.DT_UINT32)
    if logical >= 0 and logical < 16384:
        code = pl.simt.cast(lookup[0, logical], pl.DT_UINT32)
        if code > 0:
            record = pl.simt.cast(old_owner * 2048, pl.DT_UINT32) + code
    elif logical != 2147483647:
        record = _prior_record(prior, logical, previous_mask, partner_mask, shared, old_owner)
    return record


@pl.vector_function(mode="simt", max_threads=256)
def _match_prior_slots(current, prior, previous_mask, partner_mask, old_owner, shared, lookup, matches):
    lane = pl.simt.linear_thread_idx()
    _populate_lookup(lane, prior, previous_mask, shared, partner_mask, lookup)
    for slot in pl.range(lane, 2048, 256):
        logical = current[0, slot]
        matches[0, slot] = _find_prior_slot(logical, lookup, prior, previous_mask, partner_mask, shared, old_owner)


def _mark_missing_record(invalid, record):
    if record == 0:
        invalid = pl.simt.cast(1, pl.DT_INT32)
    return invalid


@pl.vector_function(mode="simt", max_threads=256)
def _plan_partial_reuse(current, matches, plan, table, pool, stride, flags, mask, reused, fast):
    lane = pl.simt.linear_thread_idx()
    invalid = pl.simt.cast(0, pl.DT_INT32)
    for slot in pl.range(lane, 2048, 256):
        logical = current[0, slot]
        record = matches[0, slot]
        if fast != 0:
            hit = pl.simt.cast(0, pl.DT_UINT8)
            if mask[slot] == 0:
                invalid = pl.simt.cast(1, pl.DT_INT32)
            elif record != 0:
                hit = pl.simt.cast(1, pl.DT_UINT8)
            else:
                record = _resolve_partial_miss(logical, table, pool, stride)
                invalid = _mark_missing_record(invalid, record)
            reused[slot] = hit
        plan[slot] = record
    _mark_reusable_row(invalid, current, flags, lane, fast)


@pl.vector_function
def _encode_prior_copy_lengths(plan):
    all_words = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    lane = vf.arange(0, dtype=pl.DT_UINT32)
    limit = vf.full(63, all_words, dtype=pl.DT_UINT32)
    half_lane = vf.and_(lane, vf.full(31, all_words, dtype=pl.DT_UINT32), all_words)
    next_lane = vf.min(vf.adds(lane, 1, all_words), limit, all_words)
    for group in pl.range(32):
        address = vf.load_align(plan, group * 64)
        following = vf.gather(address, next_lane)
        matching = vf.eq(following, vf.adds(address, 1, all_words), all_words)
        endpoint = vf.select(limit, lane, matching)
        last = vf.eq(half_lane, vf.full(31, all_words, dtype=pl.DT_UINT32), all_words)
        endpoint = vf.select(lane, endpoint, last)
        for stage in pl.range(5):
            step = 1 << stage
            partner = vf.min(vf.adds(lane, step, all_words), limit, all_words)
            endpoint = vf.min(endpoint, vf.gather(endpoint, partner), all_words)
        counts = vf.shift_left(vf.sub(endpoint, lane, all_words), 18, all_words)
        encoded = vf.or_(counts, address, all_words)
        is_hit = vf.lt(address, vf.full(2147483648, all_words, dtype=pl.DT_UINT32), all_words)
        vf.store_align(plan, vf.select(encoded, address, is_hit), all_words, group * 64)


def _request_record_slot(cached, prior_remap, prior_sizes):
    prev = pl.simt.cast(cached - 1, pl.DT_INT32)
    old_row = prev // 2048
    req = old_row // 6
    member = old_row % 6
    slot16 = pl.simt.cast(prior_remap[prev], pl.DT_INT32)
    row_panel = slot16 // 64
    base = req * 64
    common = prior_sizes[base + 1]
    lo = prior_sizes[base + 2]
    hi = prior_sizes[base + 3]
    mine = lo
    prefix = pl.simt.cast(0, pl.DT_INT32)
    for batch_idx in pl.range(0, req):
        prefix = prefix + prior_sizes[batch_idx * 64]
    panel = row_panel
    if member >= 3:
        mine = hi
        if row_panel >= common:
            panel = row_panel + lo
    if row_panel >= common + mine:
        panel = prior_sizes[base + 4 + member * 2] + row_panel - common - mine
    source_slot = prefix + panel * 64 + slot16 % 64
    return source_slot


def _mark_prior_hit(reused, record, lane, cached):
    if lane == 0:
        hit = pl.simt.cast(0, pl.DT_UINT8)
        if cached != 0:
            hit = pl.simt.cast(1, pl.DT_UINT8)
        reused[record] = hit


def _write_cached_record(payload, scales, record, lane, p0, p1, p2, p3, exp):
    payload[record * 64 + lane] = p0
    payload[record * 64 + lane + 16] = p1
    payload[record * 64 + lane + 32] = p2
    payload[record * 64 + lane + 48] = p3
    if lane < 4:
        scales[record * 4 + lane] = exp


@pl.vector_function(mode="simt", max_threads=32)
def _resolve_prior_panel(page_table, mapping, mask, other_mask, plan, first, layout, shared, sources):
    # Keep the 32 cached record IDs and the 32 physical miss addresses separate.
    index = pl.simt.linear_thread_idx()
    slot = first + index
    cached = _lookup_partial_record(mask, shared, other_mask, plan, slot)
    stride = pl.simt.cast(layout[0, 1], pl.DT_UINT32)
    source = _miss_source(cached, mask, shared, other_mask, slot, mapping, page_table, layout[0, 2], stride)
    if cached >= 2147483648:
        cached = pl.simt.cast(0, pl.DT_UINT32)
    sources[0, index] = cached
    sources[0, index + 32] = source


@pl.vector_function(mode="simt", max_threads=32)
def _remap_request_panel(sources, prior_remap, prior_sizes):
    index = pl.simt.linear_thread_idx()
    cached = sources[0, index]
    if cached != 0:
        slot = _request_record_slot(cached, prior_remap, prior_sizes)
        sources[0, index] = pl.simt.cast(slot + 1, pl.DT_UINT32)


@pl.vector_function(mode="simt", max_threads=512)
def _gather_compact_from_prior(
    packed, payload, scales, prior_key, prior_scale, reused, prior_slots, prior_nz, sources, first_record
):
    tid = pl.simt.linear_thread_idx()
    lane = tid % 16
    index = tid // 16
    cached = sources[0, index]
    source = sources[0, index + 32]
    p0 = pl.simt.cast(0, pl.DT_UINT64)
    p1 = pl.simt.cast(0, pl.DT_UINT64)
    p2 = pl.simt.cast(0, pl.DT_UINT64)
    p3 = pl.simt.cast(0, pl.DT_UINT64)
    exp = pl.simt.cast(0, pl.DT_UINT64)
    if cached != 0:
        if not prior_nz:
            source_slot = pl.simt.cast(cached - 1, pl.DT_INT32)
            offset = source_slot * 64 + lane
            p0 = prior_key[offset]
            p1 = prior_key[offset + 16]
            p2 = prior_key[offset + 32]
            p3 = prior_key[offset + 48]
            if lane < 4:
                exp = prior_scale[source_slot * 4 + lane]
        else:
            offset = _nz_prior_address(cached, prior_slots, lane)
            p0 = prior_key[offset]
            p1 = prior_key[offset + 8]
            p2 = prior_key[offset + 16]
            p3 = prior_key[offset + 24]
            if lane < 4:
                pair = (cached - 1) // 4096
                compact_slot = pl.simt.cast(prior_slots[cached - 1], pl.DT_UINT32)
                exp = prior_scale[(pair * 4096 + compact_slot) * 4 + lane]
    elif source != 0:
        p0 = packed[source + lane - 1]
        p1 = packed[source + lane + 15]
        p2 = packed[source + lane + 31]
        p3 = packed[source + lane + 47]
        if lane < 4:
            exp = packed[source + lane + 63]
    record = first_record + index
    _write_cached_record(payload, scales, record, lane, p0, p1, p2, p3, exp)
    _mark_prior_hit(reused, record, lane, cached)


@pl.vector_function(mode="simt", max_threads=128)
def _copy_record(source, payload, scales, active):
    lane = pl.simt.linear_thread_idx()
    for off in pl.range(lane, 512, 128):
        byte = pl.simt.cast(0, pl.DT_UINT8)
        if active != 0:
            byte = source[off]
        payload[off] = byte
    if lane < 32:
        byte = pl.simt.cast(0, pl.DT_UINT8)
        if active != 0:
            byte = source[512 + lane]
        scales[lane] = byte


@pl.vector_function
def _score_heads_multi(d0, d1, d2, d3, weights, accumulated):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    zero = vf.full(0.0, p, dtype=pl.DT_BF16)
    a0 = vf.full(0.0, p, dtype=pl.DT_BF16)
    a1 = vf.full(0.0, p, dtype=pl.DT_BF16)
    a2 = vf.full(0.0, p, dtype=pl.DT_BF16)
    a3 = vf.full(0.0, p, dtype=pl.DT_BF16)
    for head in pl.range(32):
        weight = vf.load_align(weights, head, dist=pl.LoadDist.BRC_B16, dtype=pl.DT_BF16)
        z0 = vf.max(vf.load_align(d0, [0, head * 128]), zero, p)
        z1 = vf.max(vf.load_align(d1, [0, head * 128]), zero, p)
        z2 = vf.max(vf.load_align(d2, [0, head * 128]), zero, p)
        z3 = vf.max(vf.load_align(d3, [0, head * 128]), zero, p)
        a0 = vf.mul_add_dst_acc(a0, z0, weight, p)
        a1 = vf.mul_add_dst_acc(a1, z1, weight, p)
        a2 = vf.mul_add_dst_acc(a2, z2, weight, p)
        a3 = vf.mul_add_dst_acc(a3, z3, weight, p)
    vf.store_align(accumulated, a0, p, [0, 0])
    vf.store_align(accumulated, a1, p, [0, 128])
    vf.store_align(accumulated, a2, p, [0, 256])
    vf.store_align(accumulated, a3, p, [0, 384])


@pl.vector_function(mode="simt", max_threads=512)
def _mask_scores_multi(accumulated, scores, mask, visible, col, count, live, compact):
    tid = pl.simt.linear_thread_idx()
    g = tid // 128
    lane = tid % 128
    if g < count:
        value = pl.simt.bitcast(pl.simt.cast(65408, pl.DT_UINT16), pl.DT_BF16)
        if g < live:
            live8 = mask[0, g * 16 + lane // 8]
            partial = compact == 0 or lane % 8 < live8
            valid = col + g * 128 + lane < visible[0, 0] and live8 != 0 and partial
            if valid:
                value = accumulated[0, tid]
        scores[g * 128 + lane] = value


@pl.vector_function(mode="simt", max_threads=256)
def _candidate_mask(candidates, counts, mask, length):
    # Set candidate flags in UB before the caller writes the mask to GM.
    lane = pl.simt.linear_thread_idx()
    count = counts[0]
    if count >= 0 and count <= 2048:
        for slot in pl.range(lane, count, 256):
            block = candidates[0, slot]
            if block >= 0 and block < (length + 7) // 8:
                mask[0, block] = pl.simt.cast(1, pl.DT_UINT8)


@pl.vector_function(mode="simt", max_threads=32)
def _dense_visibility(cuq, cuk, usedq, usedk, visible, batch, local, seq, length, paged):
    if pl.simt.linear_thread_idx() == 0:
        qlen = usedq[0]
        klen = usedk[0]
        limit = 0
        q_offsets = cuq[0] == batch * seq and cuq[1] == (batch + 1) * seq
        k_offsets = paged != 0 or (cuk[0] == batch * length and cuk[1] == (batch + 1) * length)
        q_valid = 0 <= qlen and qlen <= seq and local < qlen
        lengths_ok = q_valid and 0 <= klen and klen <= length
        if q_offsets and k_offsets and lengths_ok:
            limit = pl.simt.max(klen - qlen + local + 1, 0)
        visible[0] = pl.simt.cast(limit, pl.DT_INT32)


@pl.vector_function
def _zero_mask(mask):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    zeros = vf.full(0, p, dtype=pl.DT_UINT8)
    vf.store_align(mask, zeros, p, [0, 0])
    vf.store_align(mask, zeros, p, [0, 256])
    vf.store_align(mask, zeros, p, [0, 512])
    vf.store_align(mask, zeros, p, [0, 768])
    vf.store_align(mask, zeros, p, [0, 1024])
    vf.store_align(mask, zeros, p, [0, 1280])
    vf.store_align(mask, zeros, p, [0, 1536])
    vf.store_align(mask, zeros, p, [0, 1792])


@pl.vector_function(mode="simt", max_threads=32)
def _empty_pair_length(length):
    if pl.simt.linear_thread_idx() == 0:
        length[0] = pl.simt.cast(0, pl.DT_INT32)


@pl.vector_function(mode="simt", max_threads=256)
def _validate_geometry(candidates, table, verdict, pool, slots):
    lane = pl.simt.linear_thread_idx()
    bad = pl.simt.cast(0, pl.DT_INT32)
    for slot in pl.range(lane, slots, 256):
        logical = candidates[0, slot]
        if logical >= 16384:
            bad = pl.simt.cast(1, pl.DT_INT32)
        else:
            page = table[0, logical >> 4]
            if page < 0 or page >= pool:
                bad = pl.simt.cast(1, pl.DT_INT32)
        # The first slot of a row has no predecessor in the candidate tile.
        if slot % 2048 != 0:
            if logical <= candidates[0, slot - 1]:
                bad = pl.simt.cast(1, pl.DT_INT32)
    hits = pl.simt.warp_reduce_add(bad)
    if lane % 32 == 0:
        verdict[0, lane // 32] = hits


@pl.vector_function(mode="simt", max_threads=32)
def _select_layout(checks, lengths):
    lane = pl.simt.linear_thread_idx()
    length = lengths[(lane >> 1) * 64]
    fail = pl.simt.cast(0, pl.DT_INT32)
    if length <= 2048 or length > 4608 or checks[lane] == 0:
        fail = pl.simt.cast(1, pl.DT_INT32)
    total = pl.simt.warp_reduce_add(fail)
    if lane == 0:
        if total == 0:
            checks[48] = pl.simt.cast(2, pl.DT_INT32)
        else:
            checks[48] = pl.simt.cast(0, pl.DT_INT32)


@pl.vector_function(mode="simt", max_threads=32)
def _publish_geometry(flag, value):
    if pl.simt.linear_thread_idx() == 0:
        flag[0] = pl.simt.cast(value, pl.DT_INT32)


@pl.vector_function
def build_union(candidates, inv_a, inv_b, logical_ids):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    zero = vf.full(0, mask, dtype=pl.DT_UINT32)
    end = vf.full(65535, mask, dtype=pl.DT_UINT32)
    for off in pl.range(0, 16384, 64):
        vf.store_align(inv_a, zero, mask, off)
        vf.store_align(inv_b, zero, mask, off)
    for off in pl.range(0, 4096, 64):
        vf.store_align(logical_ids, end, mask, off)
    vf.mem_bar()
    for off in pl.range(0, 2048, 64):
        indexes_a = vf.load_align(candidates, off)
        indexes_b = vf.load_align(candidates, 2048 + off)
        slots = vf.arange(off + 1, dtype=pl.DT_UINT32)
        vf.scatter(inv_a, slots, indexes_a, mask)
        vf.scatter(inv_b, slots, indexes_b, mask)
    vf.mem_bar()
    vf.clear_spr()
    align = vf.unalign_reg_for_store()
    for off in pl.range(0, 16384, 64):
        a = vf.load_align(inv_a, off)
        b = vf.load_align(inv_b, off)
        either = vf.or_(a, b, mask)
        valid = vf.ne(either, zero, mask)
        index = vf.arange(off, dtype=pl.DT_UINT32)
        selected = vf.squeeze(index, valid, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(logical_ids, selected, align)
    vf.squeeze_store_unalign_post(logical_ids, align)
    vf.mem_bar()


@pl.vector_function(mode="simt", max_threads=128)
def export_union(logical_ids, inv_a, inv_b, table, words, first_slots, second_slots, length):
    lane = pl.simt.linear_thread_idx()
    filler = logical_ids[0, 0]
    filler_addr = table[0, filler >> 4] * 8704 + (filler & 15) * 544
    for j in pl.range(lane, 2048, 128):
        i = j * 2
        first = logical_ids[0, i]
        second = logical_ids[0, i + 1]
        pa = filler_addr
        pb = filler_addr
        if first < 16384:
            pa = table[0, first >> 4] * 8704 + (first & 15) * 544
        if second < 16384:
            pb = table[0, second >> 4] * 8704 + (second & 15) * 544
        elif first < 16384:
            pb = pa
        lo = pl.simt.min(pa, pb)
        hi = pl.simt.max(pa, pb)
        words[i] = lo
        words[i + 1] = hi - lo
        first_pos = i
        second_pos = i + 1
        if pa > pb:
            first_pos = i + 1
            second_pos = i
        if first < 16384:
            a = inv_a[0, first]
            b = inv_b[0, first]
            if a != 0:
                first_slots[a - 1] = pl.simt.cast(first_pos, pl.DT_UINT16)
            if b != 0:
                second_slots[b - 1] = pl.simt.cast(first_pos, pl.DT_UINT16)
        if second < 16384:
            a = inv_a[0, second]
            b = inv_b[0, second]
            if a != 0:
                first_slots[a - 1] = pl.simt.cast(second_pos, pl.DT_UINT16)
            if b != 0:
                second_slots[b - 1] = pl.simt.cast(second_pos, pl.DT_UINT16)
            if i == 4094:
                length[0] = pl.simt.cast(4096, pl.DT_INT32)
        elif first < 16384:
            length[0] = pl.simt.cast(i + 1, pl.DT_INT32)
        elif i != 0:
            if logical_ids[0, i - 1] < 16384:
                length[0] = pl.simt.cast(i, pl.DT_INT32)


def _load_paired_records(dst, key, address_plan, pair_index):
    desc = pl.getval(address_plan, pair_index)
    source_offset = pl.astype(desc & 4294967295, pl.DT_INT64)
    gap = pl.astype(desc >> 32, pl.DT_INT64)
    if gap != 0:
        view = pl.make_tensor(pl.addptr(key, source_offset), [2, 544], [gap, 1])
        pl.load(dst, view, [0, 0])
    else:
        view = pl.make_tensor(pl.addptr(key, source_offset), [1, 544])
        pl.load(dst[0:1, 0:544], view, [0, 0])
        pl.load(dst[1:2, 0:544], view, [0, 0])


@pl.vector_function
def _pair_restore_scores(ordered, union, remap, mask):
    lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    neg = vf.full(65408, lanes, dtype=pl.DT_UINT16)
    seven = vf.full(7, lanes, dtype=pl.DT_UINT16)
    for col in pl.range(0, 16384, 128):
        t = vf.arange(col, dtype=pl.DT_UINT16)
        block = vf.shift_right(t, 3, lanes)
        tail = vf.and_(t, seven, lanes)
        union_block = vf.gather(remap, block, lanes)
        src = vf.add(vf.shift_left(union_block, 3, lanes), tail, lanes)
        raw = vf.gather(union, src, lanes)
        valid_count = vf.bit_cast(vf.gather(mask, block, lanes), dtype=pl.DT_UINT16)
        valid = vf.lt(tail, valid_count, lanes)
        score = vf.select(raw, neg, valid)
        vf.store_align(ordered, vf.bit_cast(score, dtype=pl.DT_BF16), lanes, col)


@pl.vector_function(mode="simt", max_threads=256)
def _export_sorted_candidate_metadata(candidates, lengths_q, lengths_k, flags, mapping, mask, visible, query_position):
    lane = pl.simt.linear_thread_idx()
    cutoff = lengths_k[0] - lengths_q[0] + query_position + 1
    for slot in pl.range(lane, 2048, 256):
        block = candidates[slot]
        mapping[slot] = block
        count = pl.simt.max(0, pl.simt.min(8, cutoff - block * 8))
        mask[slot] = pl.simt.cast(count, pl.DT_UINT8)
    if lane == 0:
        mapping[2048] = pl.simt.cast(0, pl.DT_INT32)
        flags[0] = pl.simt.cast(2, pl.DT_INT32)
        visible[0] = pl.simt.cast(16384, pl.DT_INT32)


@pl.vector_function
def _native_inverse(
    blocks, bitmasks, pages, inv, start: pl.DT_INT64, end: pl.DT_INT64, translation: pl.DT_INT64, bit: pl.DT_INT64
):
    lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    qbit = vf.full(bit, lanes, dtype=pl.DT_UINT16)
    zero = vf.full(0, lanes, dtype=pl.DT_UINT16)
    # Mirror the physical two-record DMA order. Aliased pages and padding
    # select the same physical lane for both copies of a repeated block.
    full = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    idx = vf.arange(0, dtype=pl.DT_UINT32)
    one = vf.full(1, full, dtype=pl.DT_UINT32)
    zeros = vf.full(0, full, dtype=pl.DT_UINT32)
    low = vf.full(15, full, dtype=pl.DT_UINT32)
    pair = vf.and_(idx, vf.full(4294967294, full, dtype=pl.DT_UINT32), full)
    partner = vf.xor(idx, one, full)
    for tile in pl.range(start, end):
        local_tile = tile + translation
        active = vf.update_mask(64, dtype=pl.DT_UINT16)
        memberships = vf.load_align(bitmasks, tile * 64)
        active = vf.gt(vf.and_(memberships, qbit, active), zero, active)
        logical = vf.load_align(blocks, tile * 64)
        ids = vf.unpack(logical, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32)
        page = vf.bit_cast(vf.gather(pages, vf.shift_right(ids, 4, full), full), dtype=pl.DT_UINT32)
        physical = vf.or_(vf.shift_left(page, 4, full), vf.and_(ids, low, full), full)
        other = vf.gather(physical, partner)
        parity = vf.select(one, zeros, vf.gt(physical, other, full))
        parity = vf.select(vf.and_(ids, one, full), parity, vf.eq(physical, other, full))
        relative = vf.adds(vf.or_(pair, parity, full), local_tile * 64, full)
        pos = vf.pack(relative, part=pl.PackPart.LOWER, dtype=pl.DT_UINT16)
        vf.scatter(inv, pos, logical, active)
    vf.mem_bar()


@pl.vector_function
def _narrow_native_candidates(src, dst):
    mask = vf.update_mask(64, dtype=pl.DT_UINT16)
    for offset in pl.range(0, 2048, 64):
        source = vf.bit_cast(vf.load_align(src, offset), dtype=pl.DT_UINT32)
        vf.store_align(dst, vf.pack(source, dtype=pl.DT_UINT16), mask, offset)


@pl.vector_function
def _native_export_remap(remap, candidates, inverse):
    lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    for offset in pl.range(0, 2048, 128):
        logical = vf.load_align(candidates, offset)
        vf.store_align(remap, vf.gather(inverse, logical, lanes), lanes, offset)
    vf.mem_bar()


@pl.vector_function
def _native_restore_score_keys(ordered, union, remap, mask, keys, hist_high_tile):
    preg_b8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    preg_b16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    preg_b32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    neg = vf.full(65408, preg_b16, dtype=pl.DT_UINT16)
    seven = vf.full(7, preg_b16, dtype=pl.DT_UINT16)
    sign = vf.full(32768, preg_b16, dtype=pl.DT_UINT16)
    invert = vf.full(65535, preg_b16, dtype=pl.DT_UINT16)
    cout0 = vf.full(0, preg_b16, dtype=pl.DT_UINT16)
    cout1 = vf.full(0, preg_b16, dtype=pl.DT_UINT16)
    for col in pl.range(0, 16384, 256):
        token_0 = vf.arange(col + 0, dtype=pl.DT_UINT16)
        block_0 = vf.shift_right(token_0, 3, preg_b16)
        offset_0 = vf.and_(token_0, seven, preg_b16)
        union_block_0 = vf.gather(remap, block_0, preg_b16)
        source_0 = vf.add(vf.shift_left(union_block_0, 3, preg_b16), offset_0, preg_b16)
        raw_0 = vf.gather(union, source_0, preg_b16)
        valid_count_0 = vf.bit_cast(vf.gather(mask, block_0, preg_b16), dtype=pl.DT_UINT16)
        valid_0 = vf.lt(offset_0, valid_count_0, preg_b16)
        score_0 = vf.select(raw_0, neg, valid_0)
        vf.store_align(ordered, vf.bit_cast(score_0, dtype=pl.DT_BF16), preg_b16, col + 0)
        negative_0 = vf.ge(score_0, sign, preg_b16)
        key_0 = vf.xor(score_0, vf.select(invert, sign, negative_0), preg_b16)
        vf.store_align(keys, key_0, preg_b16, col + 0)
        high_0 = vf.pack(vf.shift_right(key_0, 8, preg_b16), part=pl.PackPart.LOWER, dtype=pl.DT_UINT8)
        token_1 = vf.arange(col + 128, dtype=pl.DT_UINT16)
        block_1 = vf.shift_right(token_1, 3, preg_b16)
        offset_1 = vf.and_(token_1, seven, preg_b16)
        union_block_1 = vf.gather(remap, block_1, preg_b16)
        source_1 = vf.add(vf.shift_left(union_block_1, 3, preg_b16), offset_1, preg_b16)
        raw_1 = vf.gather(union, source_1, preg_b16)
        valid_count_1 = vf.bit_cast(vf.gather(mask, block_1, preg_b16), dtype=pl.DT_UINT16)
        valid_1 = vf.lt(offset_1, valid_count_1, preg_b16)
        score_1 = vf.select(raw_1, neg, valid_1)
        vf.store_align(ordered, vf.bit_cast(score_1, dtype=pl.DT_BF16), preg_b16, col + 128)
        negative_1 = vf.ge(score_1, sign, preg_b16)
        key_1 = vf.xor(score_1, vf.select(invert, sign, negative_1), preg_b16)
        vf.store_align(keys, key_1, preg_b16, col + 128)
        high_1 = vf.pack(vf.shift_right(key_1, 8, preg_b16), part=pl.PackPart.UPPER, dtype=pl.DT_UINT8)
        high_keys = vf.or_(high_0, high_1, preg_b8)
        cout0 = vf.histograms(high_keys, preg_b8, bin_type=pl.BinType.BIN0, hist_type=pl.HistType.ACCUMULATE)
        cout1 = vf.histograms(high_keys, preg_b8, bin_type=pl.BinType.BIN1, hist_type=pl.HistType.ACCUMULATE)
    c0_even = vf.astype(cout0, preg_b16, layout=pl.CastLayout.ZERO, dtype=pl.DT_UINT32)
    c0_odd = vf.astype(cout0, preg_b16, layout=pl.CastLayout.ONE, dtype=pl.DT_UINT32)
    c1_even = vf.astype(cout1, preg_b16, layout=pl.CastLayout.ZERO, dtype=pl.DT_UINT32)
    c1_odd = vf.astype(cout1, preg_b16, layout=pl.CastLayout.ONE, dtype=pl.DT_UINT32)
    vf.store_align(hist_high_tile, c0_even, c0_odd, preg_b32, dist=pl.StoreDist.INTLV_B32)
    vf.store_align(hist_high_tile + 128, c1_even, c1_odd, preg_b32, dist=pl.StoreDist.INTLV_B32)
    vf.mem_bar()


def _prefix_cost(lane, cost, size):
    prefix = cost
    panels = size
    prev_cost = pl.simt.warp_shfl_up(prefix, pl.simt.cast(1, pl.DT_UINT32))
    prev_count = pl.simt.warp_shfl_up(panels, pl.simt.cast(1, pl.DT_UINT32))
    if lane >= 1:
        prefix = prefix + prev_cost
        panels = panels + prev_count
    prev_cost = pl.simt.warp_shfl_up(prefix, pl.simt.cast(2, pl.DT_UINT32))
    prev_count = pl.simt.warp_shfl_up(panels, pl.simt.cast(2, pl.DT_UINT32))
    if lane >= 2:
        prefix = prefix + prev_cost
        panels = panels + prev_count
    prev_cost = pl.simt.warp_shfl_up(prefix, pl.simt.cast(4, pl.DT_UINT32))
    prev_count = pl.simt.warp_shfl_up(panels, pl.simt.cast(4, pl.DT_UINT32))
    if lane >= 4:
        prefix = prefix + prev_cost
        panels = panels + prev_count
    prev_cost = pl.simt.warp_shfl_up(prefix, pl.simt.cast(8, pl.DT_UINT32))
    prev_count = pl.simt.warp_shfl_up(panels, pl.simt.cast(8, pl.DT_UINT32))
    if lane >= 8:
        prefix = prefix + prev_cost
        panels = panels + prev_count
    return prefix, panels


@pl.vector_function(mode="simt", max_threads=32)
def _plan_request_slices(geometry, worker):
    # REUSE costs are 10 for both groups, 6 for one group, 3 for a private panel.
    # Columns 28..29 contain the half-open request range per worker.
    # Columns 32..63 hold two sets of sixteen request descriptors.
    worker = pl.simt.cast(worker, pl.DT_INT32)
    lane = pl.simt.linear_thread_idx()
    b = lane % 16
    size = geometry[b * 64] // 64
    both = geometry[b * 64 + 1]
    lo = geometry[b * 64 + 2]
    hi = geometry[b * 64 + 3]
    cost = 3 * size + 7 * both + 3 * (lo + hi)
    prefix, panels = _prefix_cost(lane, cost, size)
    total = pl.simt.warp_shfl(prefix, pl.simt.cast(15, pl.DT_INT32))
    # A snapshot can outlive a change in the stream's core limit. Publish
    # both plans together. Only warp 0 writes the 32-core split in column 30.
    if worker == 0 and lane < 16:
        middle = lo + hi
        private = pl.simt.cast(size - both - middle, pl.DT_INT32)
        target = cost // 2
        after_full = target - 10 * both
        split = pl.simt.min(both, pl.simt.cast((target + 9) // 10, pl.DT_INT32))
        split = split + pl.simt.min(middle, pl.simt.cast(pl.simt.max(0, after_full + 5) // 6, pl.DT_INT32))
        split = split + pl.simt.min(
            private, pl.simt.cast(pl.simt.max(0, after_full - middle * 6 + 2) // 3, pl.DT_INT32)
        )
        geometry[b * 64 + 30] = pl.simt.cast((panels - size) * 65536 + split, pl.DT_INT32)
    start = worker * total // 28 - (prefix - cost)
    end = (worker + 1) * total // 28 - (prefix - cost)
    first = pl.simt.cast(0, pl.DT_INT32)
    stop = pl.simt.cast(0, pl.DT_INT32)
    if lane < 16:
        entry = pl.simt.cast(0, pl.DT_INT32)
        if end > 0 and start < cost:
            mid = lo + hi
            rest = pl.simt.cast(size - both - mid, pl.DT_INT32)
            si = start - 10 * both
            ei = end - 10 * both
            begin_tile = pl.simt.min(both, pl.simt.cast(pl.simt.max(0, start + 9) // 10, pl.DT_INT32))
            begin_tile = begin_tile + pl.simt.min(mid, pl.simt.cast(pl.simt.max(0, si + 5) // 6, pl.DT_INT32))
            begin_tile = begin_tile + pl.simt.min(
                rest, pl.simt.cast(pl.simt.max(0, si - mid * 6 + 2) // 3, pl.DT_INT32)
            )
            end_tile = pl.simt.min(both, pl.simt.cast(pl.simt.max(0, end + 9) // 10, pl.DT_INT32))
            end_tile = end_tile + pl.simt.min(mid, pl.simt.cast(pl.simt.max(0, ei + 5) // 6, pl.DT_INT32))
            end_tile = end_tile + pl.simt.min(rest, pl.simt.cast(pl.simt.max(0, ei - mid * 6 + 2) // 3, pl.DT_INT32))
            first = pl.simt.cast(16 - b, pl.DT_INT32)
            stop = pl.simt.cast(b + 1, pl.DT_INT32)
            entry = begin_tile + end_tile * 256 + (panels - size) * 65536
        geometry[(worker // 2) * 64 + 32 + (worker % 2) * 16 + b] = pl.simt.cast(entry, pl.DT_INT32)
    earliest = pl.simt.warp_reduce_max(first)
    latest = pl.simt.warp_reduce_max(stop)
    if lane == 0:
        geometry[(worker // 2) * 64 + 28 + worker % 2] = pl.simt.cast(16 - earliest + latest * 256, pl.DT_INT32)
