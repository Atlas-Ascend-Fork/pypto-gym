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
"""SIMT demand counting, expert placement and route assignment."""

import pypto_pro.language as pl


def pack_sched(me, worker, workers, strict_mode=0, extra=0):
    """Pack four 8-bit launch fields and store extra in the high half."""
    return (
        me
        + worker * 256
        + workers * 65536
        + strict_mode * 16777216
        + extra * 4294967296
    )


def _sched_me(sched):
    return sched % 256


def _sched_worker(sched):
    return (sched // 256) % 256


def _sched_workers(sched):
    return (sched // 65536) % 256


def _sched_strict(sched):
    return (sched // 16777216) % 256


def _sched_extra(sched):
    return sched // 4294967296


def _note_route(rem, e, r, epn, active, mode):
    owns_routes = rem[e, r] > 0
    if owns_routes:
        active = active + 1
    if owns_routes:
        if r != e // epn:
            if mode == 0:
                mode = 2
    return active, mode


@pl.inline
def classify_routes(rem, ranks, experts):
    """Return home-only, split, or fixed-remote mode for the planned demand."""
    epn = experts // ranks
    mode = 0
    for e in pl.range(experts):
        active = 0
        for r in pl.range(ranks):
            active, mode = _note_route(rem, e, r, epn, active, mode)
        if active > 1:
            mode = 1
    return mode


@pl.vector_function(mode="simt")
def _serial_init(dem, rem, order):
    e_count = rem.shape[0]
    ranks = rem.shape[1]
    epn = e_count // ranks
    start = 0
    stride = 1
    for e in pl.range(start, e_count, stride):
        total = 0
        for r in pl.range(ranks):
            total = total + pl.simt.cast(dem[r, e], pl.DT_INT64)
        for r in pl.range(ranks):
            rem[e, r] = 0
            order[e, r] = 0
        home = e // epn
        rem[e, home] = pl.simt.cast(total, pl.DT_INT32)
        order[e, home] = 1


@pl.inline
def _count_checked_chunk(topk, counts, out, zero, c, tid, threads, e_count):
    n = topk.shape[0]
    end = (c + 1) * 256
    if n < end:
        end = n
    for i in pl.range(c * 256 + tid, end, threads):
        e = pl.simt.cast(topk[i], pl.DT_INT64)
        out[i] = 0
        zero[i] = 0
        if e >= 0 and e < e_count:
            pl.simt.atomic_add(counts, [c, e], pl.simt.cast(1, pl.DT_INT32))


@pl.vector_function(mode="simt", max_threads=64)
def _count_partition(topk, counts, out, zero, worker, workers, logical_e):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    e_count = logical_e
    row_stride = counts.shape[1]
    chunks = counts.shape[0]
    group_width = 1
    for _ in pl.range(7):
        if row_stride * group_width % 128 != 0:
            group_width = group_width * 2
    # Initialize every row owned by this AIV before any counting starts.
    # Ownership is unchanged: whole 512-byte groups have one AIV producer.
    for group_start in pl.range(
        worker * group_width, chunks, workers * group_width
    ):
        group_end = group_start + group_width
        if chunks < group_end:
            group_end = chunks
        for c in pl.range(group_start, group_end):
            for e in pl.range(tid, row_stride, threads):
                counts[c, e] = 0
    pl.simt.threadfence()
    pl.simt.syncthreads()
    # Rows are independent. There is no shared per-chunk scratch and no
    # consumer before the enclosing global stage barrier, so no per-row
    # fence/barrier is required between atomic updates to distinct rows.
    for group_start in pl.range(
        worker * group_width, chunks, workers * group_width
    ):
        group_end = group_start + group_width
        if chunks < group_end:
            group_end = chunks
        for c in pl.range(group_start, group_end):
            _count_checked_chunk(
                topk, counts, out, zero, c, tid, threads, e_count
            )
    pl.simt.threadfence()


def _write_home_prefix(rem, cu, r, epn, acc):
    for j in pl.range(epn):
        acc = acc + pl.simt.cast(rem[r * epn + j, r], pl.DT_INT64)
        cu[j] = pl.simt.cast(acc, pl.DT_INT32)
    return acc


def _row_meta(me, r, e, epn):
    return me + r * 256 + e * 65536 + epn * 4294967296


def _write_replica(rem, order, jrep, etc, cu, acc, replicas, meta):
    me = meta % 256
    r = (meta // 256) % 256
    e = (meta // 65536) % 65536
    epn = meta // 4294967296
    jrep[r, e] = pl.simt.cast(replicas, pl.DT_INT32)
    if order[e, r] >= 2:
        if replicas < epn:
            etc[r, replicas] = pl.simt.cast(e, pl.DT_INT32)
            if r == me:
                acc = acc + pl.simt.cast(rem[e, r], pl.DT_INT64)
                cu[epn + replicas] = pl.simt.cast(acc, pl.DT_INT32)
        replicas = replicas + 1
    return replicas, acc


@pl.inline
def _write_table_row(rem, order, jrep, etc, cu, me, r):
    e_count = rem.shape[0]
    epn = e_count // rem.shape[1]
    for j in pl.range(epn):
        etc[r, j] = -1
    replicas = 0
    acc = 0
    if r == me:
        acc = _write_home_prefix(rem, cu, r, epn, acc)
    for e in pl.range(e_count):
        replicas, acc = _write_replica(
            rem, order, jrep, etc, cu, acc, replicas, _row_meta(me, r, e, epn)
        )
    if r == me:
        for j in pl.range(replicas, epn):
            cu[epn + j] = pl.simt.cast(acc, pl.DT_INT32)


@pl.inline
def _write_owned_tables(rem, order, jrep, etc, cu, me, worker, workers):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    e_count = rem.shape[0]
    ranks = rem.shape[1]
    epn = e_count // ranks
    group_width = 1
    for _ in pl.range(7):
        if epn * group_width % 128 != 0:
            group_width = group_width * 2
    for group_start in pl.range(
        worker * group_width, ranks, workers * group_width
    ):
        group_end = group_start + group_width
        if ranks < group_end:
            group_end = ranks
        for r in pl.range(group_start + tid, group_end, threads):
            _write_table_row(rem, order, jrep, etc, cu, me, r)
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=4)
def _tables_partition(rem, order, jrep, etc, cu, status, me, worker, workers):
    if worker == 0 and pl.simt.linear_thread_idx() == 0:
        for rr in pl.range(rem.shape[1]):
            status[rr] = 0
    _write_owned_tables(rem, order, jrep, etc, cu, me, worker, workers)


def _clear_remote_fixed(rem, fixed, e, home, ranks):
    for r in pl.range(ranks):
        if r != home:
            if rem[e, r] > 0:
                fixed[e] = -1


def _sole_remote_destination(rem, e, home, ranks):
    owners = 0
    destination = home
    for r in pl.range(ranks):
        if rem[e, r] > 0:
            owners = owners + 1
            destination = r
    if owners == 1:
        return destination
    return -1


def _replica_slot(order, e, destination, epn):
    # Replica slots follow registered order, including a zero-quota replica.
    slot = epn
    for other in pl.range(e):
        if order[other, destination] >= 2:
            slot = slot + 1
    return slot


def _apply_wide_fixed(rem, order, fixed, e, epn, ranks, home):
    destination = _sole_remote_destination(rem, e, home, ranks)
    if destination >= 0:
        slot = _replica_slot(order, e, destination, epn)
        fixed[e] = pl.simt.cast(destination * (2 * epn) + slot, pl.DT_INT32)


def _maybe_wide_fixed(rem, order, fixed, e, epn, ranks, home, wide_prefix):
    if wide_prefix:
        if fixed[e] < 0:
            if rem[e, home] == 0:
                _apply_wide_fixed(rem, order, fixed, e, epn, ranks, home)


@pl.inline
def _set_fixed_destination(rem, order, fixed, e, epn, ranks, wide_prefix):
    home = e // epn
    fixed[e] = pl.simt.cast(home * (2 * epn) + e % epn, pl.DT_INT32)
    _clear_remote_fixed(rem, fixed, e, home, ranks)
    _maybe_wide_fixed(rem, order, fixed, e, epn, ranks, home, wide_prefix)


def _write_order_rank(order, ord_rank, e, ranks):
    for o in pl.range(ranks + 1):
        ord_rank[e, o] = -1
    for r in pl.range(ranks):
        o = pl.simt.cast(order[e, r], pl.DT_INT64)
        if o > 0:
            ord_rank[e, o - 1] = pl.simt.cast(r, pl.DT_INT32)


def _add_rank_demand(dem, e, r, me, acc_p, seen_me):
    if seen_me == 0:
        if r == me:
            seen_me = 1
        else:
            acc_p = acc_p + pl.simt.cast(dem[r, e], pl.DT_INT64)
    return acc_p, seen_me


def _add_serving_demand(dem, ord_rank, e, me, ranks, acc_p, seen_me):
    for o in pl.range(ranks):
        r = pl.simt.cast(ord_rank[e, o], pl.DT_INT64)
        if r >= 0:
            acc_p, seen_me = _add_rank_demand(dem, e, r, me, acc_p, seen_me)
    return acc_p, seen_me


def _add_idle_rank(dem, order, e, r, me, acc_p, seen_me):
    if r == me:
        seen_me = 1
    else:
        if order[e, r] == 0:
            acc_p = acc_p + pl.simt.cast(dem[r, e], pl.DT_INT64)
    return acc_p, seen_me


def _add_unordered_demand(dem, order, e, me, ranks, acc_p, seen_me):
    for r in pl.range(ranks):
        if seen_me == 0:
            acc_p, seen_me = _add_idle_rank(
                dem, order, e, r, me, acc_p, seen_me
            )
    return acc_p, seen_me


def _write_order_end(rem, ord_rank, ord_end, e, ranks):
    acc = 0
    for o in pl.range(ranks + 1):
        r = pl.simt.cast(ord_rank[e, o], pl.DT_INT64)
        if r >= 0:
            acc = acc + pl.simt.cast(rem[e, r], pl.DT_INT64)
        ord_end[e, o] = pl.simt.cast(acc, pl.DT_INT32)


@pl.inline
def _publish_split_segments(
    dem, rem, order, ord_rank, ord_end, dpre, e, me, ranks
):
    _write_order_rank(order, ord_rank, e, ranks)
    # Serving ranks in segment order, then other source ranks by rank ID.
    acc_p, seen_me = _add_serving_demand(dem, ord_rank, e, me, ranks, 0, 0)
    acc_p, seen_me = _add_unordered_demand(
        dem, order, e, me, ranks, acc_p, seen_me
    )
    dpre[e] = pl.simt.cast(acc_p, pl.DT_INT32)
    _write_order_end(rem, ord_rank, ord_end, e, ranks)


def _wide_prefix(ranks, e_count, chunks):
    # 2048-byte rows: each warp owns one row. Other shapes keep
    # cache-line owners.
    if ranks != 4:
        return 0
    if e_count != 112:
        return 0
    if chunks != 512:
        return 0
    return 1


def _owner_count(rem, expert, ranks):
    owners = 0
    for dst in pl.range(ranks):
        if rem[expert, dst] > 0:
            owners = owners + 1
    return owners


def _span_total(counts, expert, begin, span):
    total = pl.simt.cast(0, pl.DT_INT32)
    for c in pl.range(begin, begin + span):
        total = total + counts[c, expert]
    return total


def _merge_lane(inclusive, previous, lane, delta):
    if lane >= delta:
        inclusive = inclusive + previous
    return inclusive


def _store_span(pcnt, counts, expert, begin, span, acc_row):
    for c in pl.range(begin, begin + span):
        pcnt[expert, c] = acc_row
        acc_row = acc_row + counts[c, expert]


def _fill_compact_prefix(counts, pcnt, e, chunks, wide_prefix):
    if wide_prefix:
        return
    acc = 0
    for c in pl.range(chunks):
        pcnt[e, c] = pl.simt.cast(acc, pl.DT_INT32)
        acc = acc + pl.simt.cast(counts[c, e], pl.DT_INT64)


def _prefix_one(
    dem, counts, rem, order, pcnt, dpre, fixed, ord_rank, ord_end, packed
):
    e = packed % 65536
    me = packed // 65536
    e_count = rem.shape[0]
    ranks = rem.shape[1]
    epn = e_count // ranks
    chunks = counts.shape[0]
    wide_prefix = _wide_prefix(ranks, e_count, chunks)
    _set_fixed_destination(rem, order, fixed, e, epn, ranks, wide_prefix)
    # Only experts without a fixed destination consume prefix/state.
    if fixed[e] < 0:
        _fill_compact_prefix(counts, pcnt, e, chunks, wide_prefix)
        _publish_split_segments(
            dem, rem, order, ord_rank, ord_end, dpre, e, me, ranks
        )


def _prefix_groups(
    dem, counts, rem, order, pcnt, dpre, fixed, ord_rank, ord_end, sched
):
    me = _sched_me(sched)
    worker = _sched_worker(sched)
    workers = _sched_workers(sched)
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    e_count = rem.shape[0]
    group_width = 128
    for group_start in pl.range(
        worker * group_width, e_count, workers * group_width
    ):
        group_end = group_start + group_width
        if e_count < group_end:
            group_end = e_count
        for e in pl.range(group_start + tid, group_end, threads):
            _prefix_one(
                dem,
                counts,
                rem,
                order,
                pcnt,
                dpre,
                fixed,
                ord_rank,
                ord_end,
                e + me * 65536,
            )


@pl.vector_function(mode="simt", max_threads=64)
def _prefix_partition(
    dem, counts, rem, order, pcnt, dpre, fixed, ord_rank, ord_end, sched
):
    worker = _sched_worker(sched)
    workers = _sched_workers(sched)
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    e_count = rem.shape[0]
    ranks = rem.shape[1]
    chunks = counts.shape[0]
    wide_prefix = _wide_prefix(ranks, e_count, chunks)
    if wide_prefix == 0:
        _prefix_groups(
            dem,
            counts,
            rem,
            order,
            pcnt,
            dpre,
            fixed,
            ord_rank,
            ord_end,
            sched,
        )
        pl.simt.threadfence()
        return
    # Shuffle stays in this function so the CPU warp test can step each lane.
    warps = threads // 32
    lane = tid % 32
    warp = tid // 32
    span = chunks // 32
    for expert in pl.range(worker * warps + warp, e_count, workers * warps):
        owners = _owner_count(rem, expert, ranks)
        if owners > 1:
            begin = lane * span
            total = _span_total(counts, expert, begin, span)
            inclusive = total
            for level in pl.range(5):
                delta = 1 << level
                previous = pl.simt.warp_shfl_up(
                    inclusive, pl.simt.cast(delta, pl.DT_UINT32), 32
                )
                inclusive = _merge_lane(inclusive, previous, lane, delta)
            _store_span(pcnt, counts, expert, begin, span, inclusive - total)
    _prefix_groups(
        dem, counts, rem, order, pcnt, dpre, fixed, ord_rank, ord_end, sched
    )
    pl.simt.threadfence()


def _chunk_load(topk, tile, begin, tid, threads):
    if tid == 0:
        tile[3, 0] = 0
    for i in pl.range(tid, 256, threads):
        tile[1, i] = topk[begin + i]
    pl.simt.threadfence()
    pl.simt.syncthreads()


def _accept_segment(
    ord_rank, ord_end, jrep, e, pos, epn, seg, limit, segment_vid
):
    if limit <= pos:
        if pos < ord_end[e, seg]:
            limit = pl.simt.cast(ord_end[e, seg], pl.DT_INT64)
            dst = pl.simt.cast(ord_rank[e, seg], pl.DT_INT64)
            slot = e % epn
            if seg > 0:
                slot = epn + pl.simt.cast(jrep[dst, e], pl.DT_INT64)
            segment_vid = dst * (2 * epn) + slot
    return limit, segment_vid


def _segment_span(ord_rank, ord_end, jrep, e, pos, epn, ranks):
    limit = 0
    segment_vid = -1
    for seg in pl.range(ranks + 1):
        limit, segment_vid = _accept_segment(
            ord_rank, ord_end, jrep, e, pos, epn, seg, limit, segment_vid
        )
    return limit, segment_vid


def _record_mixed(tile, e):
    idx = pl.simt.atomic_add(tile, [3, 0], pl.simt.cast(1, pl.DT_INT32))
    tile[3, 1 + idx] = pl.simt.cast(e, pl.DT_INT32)


def _vid_for_split(
    counts, pcnt, dpre, ord_rank, ord_end, jrep, tile, e, chunk, epn
):
    ranks = jrep.shape[0]
    amount = pl.simt.cast(counts[chunk, e], pl.DT_INT64)
    vid = pl.simt.cast(-1, pl.DT_INT64)
    if amount > 0:
        pos = pl.simt.cast(dpre[e], pl.DT_INT64) + pl.simt.cast(
            pcnt[e, chunk], pl.DT_INT64
        )
        limit, segment_vid = _segment_span(
            ord_rank, ord_end, jrep, e, pos, epn, ranks
        )
        if pos + amount <= limit:
            vid = segment_vid
        else:
            # One producer per expert; each mixed-list entry has one writer.
            _record_mixed(tile, e)
    return vid


def _map_expert(
    counts, pcnt, dpre, fixed, ord_rank, ord_end, jrep, tile, e, chunk
):
    epn = fixed.shape[0] // jrep.shape[0]
    vid = pl.simt.cast(fixed[e], pl.DT_INT64)
    if vid < 0:
        vid = _vid_for_split(
            counts, pcnt, dpre, ord_rank, ord_end, jrep, tile, e, chunk, epn
        )
    tile[0, e] = pl.simt.cast(vid, pl.DT_INT32)


def _chunk_map(
    counts, pcnt, dpre, fixed, ord_rank, ord_end, jrep, tile, chunk, tid
):
    threads = pl.simt.block_dim().x
    experts = fixed.shape[0]
    for e in pl.range(tid, experts, threads):
        _map_expert(
            counts, pcnt, dpre, fixed, ord_rank, ord_end, jrep, tile, e, chunk
        )
    pl.simt.threadfence()
    pl.simt.syncthreads()


def _count_hot(tile, hot, start, group_size):
    matches = pl.simt.cast(0, pl.DT_INT32)
    for i in pl.range(start, start + group_size):
        if tile[1, i] == hot:
            matches = matches + pl.simt.cast(1, pl.DT_INT32)
    return matches


def _scan_hot_lanes(tile, inclusive, tid, threads):
    if threads != 64:
        return inclusive
    for level in pl.range(5):
        step = 1 << level
        prev = pl.simt.warp_shfl_up(
            inclusive, pl.simt.cast(step, pl.DT_UINT32), 32
        )
        if tid % 32 >= step:
            inclusive = inclusive + prev
    if tid == 31:
        tile[3, 255] = inclusive
    return inclusive


def _hot_vid_at(ord_rank, ord_end, jrep, hot, pos, epn, ranks, seg, vid_hot):
    if vid_hot < 0:
        if pos < ord_end[hot, seg]:
            dst = pl.simt.cast(ord_rank[hot, seg], pl.DT_INT64)
            slot = hot % epn
            if seg > 0:
                slot = epn + pl.simt.cast(jrep[dst, hot], pl.DT_INT64)
            vid_hot = dst * (2 * epn) + slot
    return vid_hot


def _hot_vid(ord_rank, ord_end, jrep, hot, pos, epn, ranks):
    vid_hot = pl.simt.cast(-1, pl.DT_INT64)
    for seg in pl.range(ranks + 1):
        vid_hot = _hot_vid_at(
            ord_rank, ord_end, jrep, hot, pos, epn, ranks, seg, vid_hot
        )
    return vid_hot


def _place_hot_token(tile, ord_rank, ord_end, jrep, hot, pos, i, epn, ranks):
    if tile[1, i] == hot:
        tile[2, i] = pl.simt.cast(
            _hot_vid(ord_rank, ord_end, jrep, hot, pos, epn, ranks),
            pl.DT_INT32,
        )
        pos = pos + 1
    return pos


def _place_hot_group(
    tile, ord_rank, ord_end, jrep, hot, pos, start, group_size, epn, ranks
):
    for i in pl.range(start, start + group_size):
        pos = _place_hot_token(
            tile, ord_rank, ord_end, jrep, hot, pos, i, epn, ranks
        )
    return pos


def _hot_base(dpre, pcnt, tile, hot, chunk, inclusive, matches, tid):
    pos = (
        pl.simt.cast(dpre[hot], pl.DT_INT64)
        + pl.simt.cast(pcnt[hot, chunk], pl.DT_INT64)
        + pl.simt.cast(inclusive - matches, pl.DT_INT64)
    )
    if tid >= 32:
        pos = pos + pl.simt.cast(tile[3, 255], pl.DT_INT64)
    return pos


def _chunk_hot(pcnt, dpre, ord_rank, ord_end, jrep, tile, chunk, tid, threads):
    # Row 3 holds the mixed count, expert ids, and the warp-carry at index 255.
    ranks = jrep.shape[0]
    epn = ord_rank.shape[0] // ranks
    for idx in pl.range(pl.simt.cast(tile[3, 0], pl.DT_INT64)):
        hot = pl.simt.cast(tile[3, 1 + idx], pl.DT_INT64)
        group_size = 256 // threads
        start = tid * group_size
        matches = _count_hot(tile, hot, start, group_size)
        inclusive = _scan_hot_lanes(tile, matches, tid, threads)
        pl.simt.threadfence()
        pl.simt.syncthreads()
        if matches > 0:
            pos = _hot_base(
                dpre, pcnt, tile, hot, chunk, inclusive, matches, tid
            )
            _place_hot_group(
                tile,
                ord_rank,
                ord_end,
                jrep,
                hot,
                pos,
                start,
                group_size,
                epn,
                ranks,
            )
        pl.simt.threadfence()
        pl.simt.syncthreads()


def _store_one(tile, out, begin, i):
    e = pl.simt.cast(tile[1, i], pl.DT_INT64)
    vid = pl.simt.cast(tile[0, e], pl.DT_INT64)
    if vid < 0:
        vid = pl.simt.cast(tile[2, i], pl.DT_INT64)
    out[begin + i] = pl.simt.cast(vid, pl.DT_INT32)


def _chunk_store(tile, out, begin, tid, threads):
    for i in pl.range(tid, 256, threads):
        _store_one(tile, out, begin, i)
    pl.simt.threadfence()
    pl.simt.syncthreads()


@pl.vector_function(mode="simt", max_threads=64)
def _assign_chunk_vid(
    topk, counts, pcnt, dpre, fixed, ord_rank, ord_end, jrep, tile, out
):
    # Each AIV owns whole chunks. UB rows hold the VID map, input ids
    # and mixed results.
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    worker = pl.simt.block_idx().x
    workers = pl.simt.grid_dim().x
    for chunk in pl.range(worker, pcnt.shape[1], workers):
        begin = chunk * 256
        _chunk_load(topk, tile, begin, tid, threads)
        _chunk_map(
            counts,
            pcnt,
            dpre,
            fixed,
            ord_rank,
            ord_end,
            jrep,
            tile,
            chunk,
            tid,
        )
        _chunk_hot(
            pcnt, dpre, ord_rank, ord_end, jrep, tile, chunk, tid, threads
        )
        _chunk_store(tile, out, begin, tid, threads)


def _pick_ord(ord_rank, ord_end, e, pos, o, dst, seg):
    if dst < 0:
        if pos < ord_end[e, o]:
            dst = pl.simt.cast(ord_rank[e, o], pl.DT_INT64)
            seg = o
    return dst, seg


def _locate_slot(ord_rank, ord_end, jrep, e, pos, epn, ranks):
    dst = -1
    seg = 0
    for o in pl.range(ranks + 1):
        dst, seg = _pick_ord(ord_rank, ord_end, e, pos, o, dst, seg)
    slot = e % epn
    if seg > 0:
        slot = epn + pl.simt.cast(jrep[dst, e], pl.DT_INT64)
    return ord_end[e, seg], dst * (2 * epn) + slot


def _init_scratch_row(pcnt, dpre, scratch, e, row, c):
    a = pl.simt.cast(dpre[e], pl.DT_INT64)
    b = pl.simt.cast(pcnt[e, c], pl.DT_INT64)
    scratch[row, 0] = pl.simt.cast(a + b, pl.DT_INT32)
    scratch[row, 1] = 0
    scratch[row, 2] = -1


def _advance_split(ord_rank, ord_end, jrep, scratch, e, pos, row, epn, ranks):
    if pos >= scratch[row, 1]:
        end, vid = _locate_slot(ord_rank, ord_end, jrep, e, pos, epn, ranks)
        scratch[row, 1] = end
        scratch[row, 2] = pl.simt.cast(vid, pl.DT_INT32)
    vid = pl.simt.cast(scratch[row, 2], pl.DT_INT64)
    scratch[row, 0] = pl.simt.cast(pos + 1, pl.DT_INT32)
    return vid


def _assign_token(
    topk, fixed, ord_rank, ord_end, jrep, scratch, out, i, tid, e_count
):
    ranks = jrep.shape[0]
    epn = e_count // ranks
    e = pl.simt.cast(topk[i], pl.DT_INT64)
    vid = pl.simt.cast(fixed[e], pl.DT_INT64)
    if vid < 0:
        row = tid * e_count + e
        pos = pl.simt.cast(scratch[row, 0], pl.DT_INT64)
        vid = _advance_split(
            ord_rank, ord_end, jrep, scratch, e, pos, row, epn, ranks
        )
    out[i] = pl.simt.cast(vid, pl.DT_INT32)


def _assign_chunk(
    topk, pcnt, dpre, fixed, ord_rank, ord_end, jrep, scratch, out, packed
):
    c = packed // 64
    tid = packed % 64
    e_count = fixed.shape[0]
    n = topk.shape[0]
    for e in pl.range(e_count):
        if fixed[e] < 0:
            _init_scratch_row(pcnt, dpre, scratch, e, tid * e_count + e, c)
    end = (c + 1) * 256
    if n < end:
        end = n
    for i in pl.range(c * 256, end):
        _assign_token(
            topk, fixed, ord_rank, ord_end, jrep, scratch, out, i, tid, e_count
        )


@pl.vector_function(mode="simt", max_threads=32)
def _assign_partition(
    topk, pcnt, dpre, fixed, ord_rank, ord_end, jrep, scratch, out, sched
):
    # `state` stays in the host workspace. This launch no longer mirrors it.
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    worker = _sched_worker(sched)
    workers = _sched_workers(sched)
    chunks = pcnt.shape[1]
    start = worker * threads + tid
    stride = workers * threads
    for c in pl.range(start, chunks, stride):
        _assign_chunk(
            topk,
            pcnt,
            dpre,
            fixed,
            ord_rank,
            ord_end,
            jrep,
            scratch,
            out,
            tid + c * 64,
        )
    pl.simt.threadfence()


@pl.inline
def _register_replica(order, best, dst, ranks):
    if order[best, dst] == 0:
        copies = 0
        for r in pl.range(ranks):
            if order[best, r] > 0:
                copies = copies + 1
        order[best, dst] = pl.simt.cast(copies + 1, pl.DT_INT32)


@pl.inline
def _best_home_expert(rem, src, epn):
    best = -1
    largest = 0
    for j in pl.range(epn):
        e = src * epn + j
        amount = pl.simt.cast(rem[e, src], pl.DT_INT64)
        if amount > largest:
            largest = amount
            best = e
    return best, largest


def _apply_quota(rem, order, ranks, best, src, dst, take):
    _register_replica(order, best, dst, ranks)
    rem[best, src] = pl.simt.cast(
        pl.simt.cast(rem[best, src], pl.DT_INT64) - take, pl.DT_INT32
    )
    rem[best, dst] = pl.simt.cast(
        pl.simt.cast(rem[best, dst], pl.DT_INT64) + take, pl.DT_INT32
    )


def _move_once(rem, order, ranks, epn, src, dst, remaining, moved):
    best, largest = _best_home_expert(rem, src, epn)
    if largest > 0:
        take = largest
        if remaining < take:
            take = remaining
        _apply_quota(rem, order, ranks, best, src, dst, take)
        remaining = remaining - take
        moved = moved + take
    return moved, remaining


def _move_home_quota(rem, order, ranks, epn, src, dst, capacity):
    remaining = capacity
    moved = 0
    for _ in pl.range(epn):
        if remaining > 0:
            moved, remaining = _move_once(
                rem, order, ranks, epn, src, dst, remaining, moved
            )
    return moved


@pl.vector_function(mode="simt")
def _single_home_greedy(rem, order, loads):
    experts = rem.shape[0]
    ranks = rem.shape[1]
    epn = experts // ranks
    total = 0
    for r in pl.range(ranks):
        amount = 0
        for e in pl.range(experts):
            amount = amount + pl.simt.cast(rem[e, r], pl.DT_INT64)
        loads[r] = pl.simt.cast(amount, pl.DT_INT32)
        total = total + amount
    cap = total // ranks
    # Each round fills one destination completely, using only the source home.
    for _ in pl.range(ranks):
        src = 0
        dst = 0
        high = -1
        low = 2147483647
        for r in pl.range(ranks):
            amount = pl.simt.cast(loads[r], pl.DT_INT64)
            if amount > high:
                high = amount
                src = r
            if amount < low:
                low = amount
                dst = r
        if high > cap:
            moved = _move_home_quota(
                rem, order, ranks, epn, src, dst, cap - low
            )
            loads[src] = pl.simt.cast(high - moved, pl.DT_INT32)
            loads[dst] = pl.simt.cast(cap, pl.DT_INT32)


@pl.vector_function(mode="simt", max_threads=1)
def _stage_zero(dem, topk, rem, order, loads, errors, k):
    n = topk.shape[0]
    ranks = dem.shape[0]
    experts = dem.shape[1]
    bad = 0
    for r in pl.range(ranks):
        total = 0
        for e in pl.range(experts):
            value = pl.simt.cast(dem[r, e], pl.DT_INT64)
            if value < 0:
                bad = 1
            total = total + value
        if total != n:
            bad = 4
    errors[0] = pl.simt.cast(bad, pl.DT_INT32)
    if bad == 0:
        _serial_init(dem, rem, order)
        _single_home_greedy(rem, order, loads)
    pl.simt.threadfence()


@pl.inline
def _validate_token(topk, validation, token, k, experts):
    bad = 0
    for a in pl.range(k):
        expert = pl.simt.cast(topk[token * k + a], pl.DT_INT64)
        if expert < 0 or expert >= experts:
            bad = 2
    for a in pl.range(k):
        for b in pl.range(a + 1, k):
            if topk[token * k + a] == topk[token * k + b]:
                bad = 3
    validation[token] = pl.simt.cast(bad, pl.DT_INT32)


@pl.vector_function(mode="simt", max_threads=64)
def _validate_tokens(topk, validation, k, experts, worker, workers):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    tokens = topk.shape[0] // k
    # AIVs own whole 512-byte lines; lanes validate independent tokens.
    for group in pl.range(worker * 128, tokens, workers * 128):
        for offset in pl.range(tid, 128, threads):
            token = group + offset
            if token < tokens:
                _validate_token(topk, validation, token, k, experts)
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=64)
def _check_counts(dem, counts, hist_error, me, worker, validation, errors):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    if worker == 0:
        if tid == 0:
            hist_error[0] = 0
        pl.simt.threadfence()
        pl.simt.syncthreads()
        # Each lane checks a disjoint strided portion. Valid inputs issue no
        # error atomic; invalid flags are combined coherently across lanes.
        invalid = 0
        for token in pl.range(tid, validation.shape[0], threads):
            flag = pl.simt.cast(validation[token], pl.DT_INT64)
            if flag > invalid:
                invalid = flag
        if invalid > 0:
            pl.simt.atomic_max(
                hist_error, [0], pl.simt.cast(invalid, pl.DT_INT32)
            )
        pl.simt.threadfence()
        pl.simt.syncthreads()
        if tid == 0:
            invalid_total = pl.simt.atomic_add(
                hist_error, [0], pl.simt.cast(0, pl.DT_INT32)
            )
            if invalid_total > 0:
                errors[0] = invalid_total
            hist_error[0] = 0
        pl.simt.threadfence()
        pl.simt.syncthreads()
        bad = 0
        for e in pl.range(tid, dem.shape[1], threads):
            total = 0
            for c in pl.range(counts.shape[0]):
                total = total + pl.simt.cast(counts[c, e], pl.DT_INT64)
            if total != pl.simt.cast(dem[me, e], pl.DT_INT64):
                bad = 1
        if bad > 0:
            pl.simt.atomic_add(hist_error, [0], pl.simt.cast(1, pl.DT_INT32))
        pl.simt.threadfence()
        pl.simt.syncthreads()
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=1)
def _pad_tpe(tpe, padded):
    for e in pl.range(padded.shape[1]):
        padded[0, e] = 0
        if e < tpe.shape[0]:
            padded[0, e] = tpe[e]
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=1)
def _unpad_dem(padded, dem):
    for r in pl.range(dem.shape[0]):
        for e in pl.range(dem.shape[1]):
            dem[r, e] = padded[r, e]
    pl.simt.threadfence()


@pl.inline
def _count_histogram_chunk(topk, counts, hist, c, tid, threads, e_count):
    row_stride = counts.shape[1]
    n = topk.shape[0]
    for e in pl.range(tid, row_stride, threads):
        hist[0, e] = 0
    pl.simt.syncthreads()
    end = (c + 1) * 256
    if n < end:
        end = n
    for i in pl.range(c * 256 + tid, end, threads):
        e = pl.simt.cast(topk[i], pl.DT_INT64)
        if e >= 0 and e < e_count:
            pl.simt.atomic_add(hist, [0, e], pl.simt.cast(1, pl.DT_INT32))
    pl.simt.syncthreads()
    for e in pl.range(tid, row_stride, threads):
        counts[c, e] = hist[0, e]
    # All lanes finish reading this row before reusing the tile.
    pl.simt.syncthreads()


@pl.vector_function(mode="simt", max_threads=64)
def _count_partition_trusted(topk, counts, hist, worker, workers, logical_e):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    e_count = logical_e
    chunks = counts.shape[0]
    group_width = 1
    for _ in pl.range(7):
        if counts.shape[1] * group_width % 128 != 0:
            group_width = group_width * 2
    for group_start in pl.range(
        worker * group_width, chunks, workers * group_width
    ):
        group_end = group_start + group_width
        if chunks < group_end:
            group_end = chunks
        for c in pl.range(group_start, group_end):
            _count_histogram_chunk(
                topk, counts, hist, c, tid, threads, e_count
            )
    pl.simt.threadfence()


@pl.vector_function(mode="simt")
def _rebalance_home_ub(ub_rem, ub_order, ub_loads, ranks, epn, cap):
    # Each round fills one destination completely, using only the source home.
    for _ in pl.range(ranks):
        src = 0
        dst = 0
        high = -1
        low = 2147483647
        for r in pl.range(ranks):
            amount = pl.simt.cast(ub_loads[0, r], pl.DT_INT64)
            if amount > high:
                high = amount
                src = r
            if amount < low:
                low = amount
                dst = r
        if high > cap:
            moved = _move_home_quota(
                ub_rem, ub_order, ranks, epn, src, dst, cap - low
            )
            ub_loads[0, src] = pl.simt.cast(high - moved, pl.DT_INT32)
            ub_loads[0, dst] = pl.simt.cast(cap, pl.DT_INT32)


@pl.vector_function(mode="simt")
def _single_home_greedy_ub(ub_rem, ub_order, ub_loads, dem):
    experts = dem.shape[1]
    ranks = dem.shape[0]
    epn = experts // ranks
    total = 0
    for r in pl.range(ranks):
        amount = 0
        for e in pl.range(experts):
            amount = amount + pl.simt.cast(ub_rem[e, r], pl.DT_INT64)
        ub_loads[0, r] = pl.simt.cast(amount, pl.DT_INT32)
        total = total + amount
    cap = total // ranks
    _rebalance_home_ub(ub_rem, ub_order, ub_loads, ranks, epn, cap)


def _e112_seed_row(dem, ub_rem, ub_order, e, ranks, epn):
    total = pl.simt.cast(0, pl.DT_INT64)
    home = e // epn
    for r in pl.range(ranks):
        total = total + pl.simt.cast(dem[r, e], pl.DT_INT64)
        ub_rem[e, r] = 0
        ub_order[e, r] = 0
    ub_rem[e, home] = pl.simt.cast(total, pl.DT_INT32)
    ub_order[e, home] = 1


def _e112_load(ub_rem, ub_loads, r, epn):
    amount = pl.simt.cast(0, pl.DT_INT64)
    for j in pl.range(epn):
        amount = amount + pl.simt.cast(ub_rem[r * epn + j, r], pl.DT_INT64)
    ub_loads[0, r] = pl.simt.cast(amount, pl.DT_INT32)


def _e112_rebalance(
    ub_rem, ub_order, ub_loads, errors, hist_error, ranks, epn
):
    total = pl.simt.cast(0, pl.DT_INT64)
    for r in pl.range(ranks):
        total = total + pl.simt.cast(ub_loads[0, r], pl.DT_INT64)
    _rebalance_home_ub(ub_rem, ub_order, ub_loads, ranks, epn, total // ranks)
    errors[0] = 0
    hist_error[0] = 0


def _note_owner(ub_rem, e, r, epn, owners, priority):
    if ub_rem[e, r] > 0:
        owners = owners + 1
        if r != e // epn:
            if priority == 0:
                priority = 1
    return owners, priority


def _e112_fold(ub_rem, e, ranks, epn, priority):
    owners = 0
    for r in pl.range(ranks):
        owners, priority = _note_owner(ub_rem, e, r, epn, owners, priority)
    if owners > 1:
        priority = 2
    return priority


def _e112_mode(ub_order, threads, ranks):
    maximum = 0
    for lane in pl.range(threads):
        if ub_order[lane, ranks] > maximum:
            maximum = pl.simt.cast(ub_order[lane, ranks], pl.DT_INT64)
    mode = 0
    if maximum == 1:
        mode = 2
    if maximum == 2:
        mode = 1
    return mode


@pl.vector_function(mode="simt", max_threads=64)
def _stage_zero_e112(
    dem, ub_rem, ub_order, ub_loads, errors, hist_error, flag
):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    ranks = dem.shape[0]
    experts = dem.shape[1]
    epn = experts // ranks
    for e in pl.range(tid, experts, threads):
        _e112_seed_row(dem, ub_rem, ub_order, e, ranks, epn)
    pl.simt.threadfence()
    pl.simt.syncthreads()
    for r in pl.range(tid, ranks, threads):
        _e112_load(ub_rem, ub_loads, r, epn)
    pl.simt.threadfence()
    pl.simt.syncthreads()
    if tid == 0:
        _e112_rebalance(
            ub_rem, ub_order, ub_loads, errors, hist_error, ranks, epn
        )
    pl.simt.threadfence()
    pl.simt.syncthreads()
    priority = 0
    for e in pl.range(tid, experts, threads):
        priority = _e112_fold(ub_rem, e, ranks, epn, priority)
    # Column ranks is outside the logical order table and collects lane
    # priorities.
    ub_order[tid, ranks] = pl.simt.cast(priority, pl.DT_INT32)
    pl.simt.threadfence()
    pl.simt.syncthreads()
    if tid == 0:
        flag[0] = pl.simt.cast(
            _e112_mode(ub_order, threads, ranks), pl.DT_INT32
        )
    pl.simt.threadfence()


def _fold_rank(dem, r, experts, n, bad):
    total = 0
    for e in pl.range(experts):
        value = pl.simt.cast(dem[r, e], pl.DT_INT64)
        if value < 0:
            bad = 1
        total = total + value
    if total != n:
        bad = 4
    return bad


def _check_demand(dem, ranks, experts, n):
    bad = 0
    for r in pl.range(ranks):
        bad = _fold_rank(dem, r, experts, n, bad)
    return bad


@pl.vector_function(mode="simt", max_threads=1)
def _stage_zero_ub(
    dem, ub_rem, ub_order, ub_loads, errors, hist_error, flag, n, strict_mode
):
    ranks = dem.shape[0]
    experts = dem.shape[1]
    epn = experts // ranks
    bad = 0
    if strict_mode != 0:
        bad = _check_demand(dem, ranks, experts, n)
    errors[0] = pl.simt.cast(bad, pl.DT_INT32)
    hist_error[0] = 0
    flag[0] = 0
    for e in pl.range(experts):
        _e112_seed_row(dem, ub_rem, ub_order, e, ranks, epn)
    for r in pl.range(ranks):
        ub_loads[0, r] = 0
    if bad == 0:
        _single_home_greedy_ub(ub_rem, ub_order, ub_loads, dem)
    if strict_mode == 0:
        flag[0] = pl.simt.cast(
            classify_routes(ub_rem, ranks, experts), pl.DT_INT32
        )
    pl.simt.threadfence()


def _copy_quota_rows(
    ub_rem, ub_order, ub_loads, rem, order, loads, tid, threads
):
    experts = rem.shape[0]
    ranks = rem.shape[1]
    for e in pl.range(tid, experts, threads):
        for r in pl.range(ranks):
            rem[e, r] = ub_rem[e, r]
            order[e, r] = ub_order[e, r]
    for r in pl.range(tid, ranks, threads):
        loads[r] = ub_loads[0, r]


def _fill_home_cu(src, cu, me, epn):
    acc = 0
    for j in pl.range(epn):
        acc = acc + pl.simt.cast(src[me * epn + j, me], pl.DT_INT64)
        cu[j] = pl.simt.cast(acc, pl.DT_INT32)
    for j in pl.range(epn):
        cu[epn + j] = pl.simt.cast(acc, pl.DT_INT32)


def _fill_fixed_row(rem, order, fixed, e, epn, ranks):
    home = e // epn
    dst = home
    for r in pl.range(ranks):
        if rem[e, r] > 0:
            dst = r
    slot = e % epn
    if dst != home:
        slot = _replica_slot(order, e, dst, epn)
    fixed[e] = pl.simt.cast(dst * (2 * epn) + slot, pl.DT_INT32)


def _clear_home_tables(src, etc, cu, me, epn, tid, threads, experts):
    for i in pl.range(tid, experts, threads):
        etc[i // epn, i % epn] = -1
    if tid == 0:
        _fill_home_cu(src, cu, me, epn)


def _write_fixed_rows(rem, order, fixed, tid, threads, experts, epn, ranks):
    for e in pl.range(tid, experts, threads):
        _fill_fixed_row(rem, order, fixed, e, epn, ranks)


def _publish_remote_maps(
    ub_rem, ub_order, ub_loads, etc, cu, fixed, me, tid, threads, ranks
):
    remote = ub_loads[0, 0]
    experts = fixed.shape[0]
    epn = experts // ranks
    if remote == 0:
        _clear_home_tables(ub_rem, etc, cu, me, epn, tid, threads, experts)
    if remote == 2:
        _write_fixed_rows(
            ub_rem, ub_order, fixed, tid, threads, experts, epn, ranks
        )


@pl.vector_function(mode="simt", max_threads=64)
def _publish_greedy_copy(
    ub_rem, ub_order, ub_loads, rem, order, loads, flag, sched
):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    worker = _sched_worker(sched)
    strict_mode = _sched_strict(sched)
    if worker == 0:
        _copy_quota_rows(
            ub_rem, ub_order, ub_loads, rem, order, loads, tid, threads
        )
    # load[0] has been consumed; reuse that UB slot as the mode broadcast.
    if worker == 0:
        if strict_mode == 0:
            if tid == 0:
                ub_loads[0, 0] = pl.simt.atomic_add(
                    flag, [0], pl.simt.cast(0, pl.DT_INT32)
                )
    pl.simt.syncthreads()
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=64)
def _publish_greedy_maps(
    ub_rem, ub_order, ub_loads, etc, cu, fixed, flag, sched
):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    me = _sched_me(sched)
    worker = _sched_worker(sched)
    strict_mode = _sched_strict(sched)
    ranks = _sched_extra(sched)
    if worker == 0:
        if strict_mode == 0:
            if tid == 0:
                ub_loads[0, 0] = pl.simt.atomic_add(
                    flag, [0], pl.simt.cast(0, pl.DT_INT32)
                )
    pl.simt.syncthreads()
    if worker == 0:
        if strict_mode == 0:
            _publish_remote_maps(
                ub_rem,
                ub_order,
                ub_loads,
                etc,
                cu,
                fixed,
                me,
                tid,
                threads,
                ranks,
            )
    pl.simt.threadfence()


def _legacy_clear(rem, etc, cu, me, epn, ranks):
    for r in pl.range(ranks):
        for j in pl.range(epn):
            etc[r, j] = -1
    _fill_home_cu(rem, cu, me, epn)


def _legacy_fixed(rem, order, fixed, experts, epn, ranks):
    for e in pl.range(experts):
        _fill_fixed_row(rem, order, fixed, e, epn, ranks)


def _legacy_mode_tables(rem, order, etc, cu, fixed, me, mode):
    experts = rem.shape[0]
    ranks = rem.shape[1]
    epn = experts // ranks
    if mode == 0:
        _legacy_clear(rem, etc, cu, me, epn, ranks)
    if mode == 2:
        _legacy_fixed(rem, order, fixed, experts, epn, ranks)


@pl.vector_function(mode="simt", max_threads=1)
def _stage_zero_legacy_trusted(
    dem, rem, order, loads, errors, flag, etc, cu, fixed, sched
):
    me = _sched_me(sched)
    errors[0] = 0
    _serial_init(dem, rem, order)
    _single_home_greedy(rem, order, loads)
    mode = classify_routes(rem, rem.shape[1], rem.shape[0])
    flag[0] = pl.simt.cast(mode, pl.DT_INT32)
    _legacy_mode_tables(rem, order, etc, cu, fixed, me, mode)
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=128)
def _assign_home_partition(topk, out, epn, worker, workers):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    # Each AIV owns complete 512-byte output groups; no shared state is needed.
    for i in pl.range(
        worker * threads + tid, topk.shape[0], workers * threads
    ):
        e = pl.simt.cast(topk[i], pl.DT_INT64)
        out[i] = pl.simt.cast((e // epn) * (2 * epn) + e % epn, pl.DT_INT32)
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=4)
def _tables_partition_stable(
    rem, order, jrep, etc, cu, status, me, worker, workers
):
    _write_owned_tables(rem, order, jrep, etc, cu, me, worker, workers)


@pl.vector_function(mode="simt", max_threads=128)
def _assign_fixed_partition(topk, fixed, out, worker, workers):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    for i in pl.range(
        worker * threads + tid, topk.shape[0], workers * threads
    ):
        e = pl.simt.cast(topk[i], pl.DT_INT64)
        out[i] = fixed[e]
    pl.simt.threadfence()


@pl.vector_function(mode="simt", max_threads=128)
def _zero_partition(zero, worker, workers):
    tid = pl.simt.linear_thread_idx()
    threads = pl.simt.block_dim().x
    for i in pl.range(
        worker * threads + tid, zero.shape[0], workers * threads
    ):
        zero[i] = 0
    pl.simt.threadfence()


@pl.inline
def publish_stage(errors, event_id):
    """Publish vector writes before peers consume this planning stage."""
    pl.system.sync_src(
        set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=event_id
    )
    pl.system.sync_dst(
        set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=event_id
    )
    pl.system.dsb(scope=pl.MemDsb.DDR)
    pl.system.dcci(errors)
    pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
    pl.system.dcci(errors)
