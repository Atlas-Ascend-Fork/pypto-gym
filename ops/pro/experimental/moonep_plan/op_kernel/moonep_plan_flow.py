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
"""Shared single-launch bodies for local and distributed MoonEP plans."""

import pypto_pro.language as pl
import pypto_pro.language.distribute as pld

from moonep_plan_assign_simd import (
    _assign_projection,
    _compact_apply,
    _compact_init,
)
from moonep_plan_layout import (
    chunk_count,
    count_stride,
    cu_elems,
    etc_end,
    padded_experts,
    route_count,
    workspace_offset,
)
from moonep_plan_stages import (
    classify_routes,
    pack_sched,
    publish_stage,
    _assign_chunk_vid,
    _assign_fixed_partition,
    _assign_home_partition,
    _assign_partition,
    _check_counts,
    _count_partition,
    _count_partition_trusted,
    _pad_tpe,
    _prefix_partition,
    _publish_greedy_copy,
    _publish_greedy_maps,
    _sched_extra,
    _sched_strict,
    _sched_worker,
    _sched_workers,
    _stage_zero,
    _stage_zero_e112,
    _stage_zero_legacy_trusted,
    _stage_zero_ub,
    _tables_partition,
    _tables_partition_stable,
    _unpad_dem,
    _validate_tokens,
    _zero_partition,
)


def _view1(base, offset, length):
    return pl.make_tensor(
        pl.addptr(pl.make_ptr(base), offset), [length], dtype=pl.DT_INT32
    )


def _view2(base, offset, rows, cols):
    return pl.make_tensor(
        pl.addptr(pl.make_ptr(base), offset), [rows, cols], dtype=pl.DT_INT32
    )


def _dims(tpe, topk, padded_dem):
    return padded_dem.shape[0], tpe.shape[0], topk.shape[0], topk.shape[1]


def _flat(topk):
    return pl.make_tensor(
        pl.make_ptr(topk), [topk.shape[0] * topk.shape[1]], dtype=pl.DT_INT32
    )


def _sync(set_pipe, wait_pipe, event_id):
    pl.system.sync_src(
        set_pipe=set_pipe, wait_pipe=wait_pipe, event_id=event_id
    )
    pl.system.sync_dst(
        set_pipe=set_pipe, wait_pipe=wait_pipe, event_id=event_id
    )


def _tile(shape, addr):
    return pl.make_tile(
        pl.TileType(
            shape=shape, dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
        ),
        addr=addr,
    )


def _at(workspace, tpe, topk, padded_dem, kind):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    return _view1(
        workspace, workspace_offset(kind, ranks, experts, tokens, choices), 1
    )


def _matrix(workspace, tpe, topk, padded_dem, kind, rows, cols):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    return _view2(
        workspace,
        workspace_offset(kind, ranks, experts, tokens, choices),
        rows,
        cols,
    )


def _dem(workspace, tpe, topk, padded_dem):
    ranks, experts, _, _ = _dims(tpe, topk, padded_dem)
    return _matrix(workspace, tpe, topk, padded_dem, 0, ranks, experts)


def _rem(workspace, tpe, topk, padded_dem):
    ranks, experts, _, _ = _dims(tpe, topk, padded_dem)
    return _matrix(workspace, tpe, topk, padded_dem, 1, experts, ranks)


def _order(workspace, tpe, topk, padded_dem):
    ranks, experts, _, _ = _dims(tpe, topk, padded_dem)
    return _matrix(workspace, tpe, topk, padded_dem, 2, experts, ranks)


def _loads(workspace, tpe, topk, padded_dem):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    return _view1(
        workspace, workspace_offset(3, ranks, experts, tokens, choices), ranks
    )


def _overflow(workspace, tpe, topk, padded_dem):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    return _view1(
        workspace, workspace_offset(5, ranks, experts, tokens, choices), ranks
    )


def _counts(workspace, tpe, topk, padded_dem):
    _, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    return _matrix(
        workspace,
        tpe,
        topk,
        padded_dem,
        6,
        chunk_count(routes),
        count_stride(experts, routes),
    )


def _fixed(workspace, tpe, topk, padded_dem):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    return _view1(
        workspace,
        workspace_offset(9, ranks, experts, tokens, choices),
        experts,
    )


def _zero(workspace, tpe, topk, padded_dem):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    return _view1(
        workspace,
        workspace_offset(13, ranks, experts, tokens, choices),
        routes,
    )


def _errors(workspace, tpe, topk, padded_dem):
    return _at(workspace, tpe, topk, padded_dem, 14)


def _hist(workspace, tpe, topk, padded_dem):
    return _at(workspace, tpe, topk, padded_dem, 16)


def _validation(workspace, tpe, topk, padded_dem):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    return _view1(
        workspace,
        workspace_offset(17, ranks, experts, tokens, choices),
        tokens,
    )


def _padded_tpe(workspace, tpe, topk, padded_dem):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    return _view2(
        workspace,
        workspace_offset(15, ranks, experts, tokens, choices),
        1,
        padded_experts(experts),
    )


def _public_cu(public, ranks, experts):
    return _view1(public, 0, cu_elems(ranks, experts))


def _public_etc(public, ranks, experts):
    return _view2(public, cu_elems(ranks, experts), ranks, experts // ranks)


def _public_out(public, ranks, experts, routes):
    return _view1(public, etc_end(ranks, experts), routes)


def _prefix_views(workspace, tpe, topk, padded_dem):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    chunks = chunk_count(routes)
    pcnt = _matrix(workspace, tpe, topk, padded_dem, 7, experts, chunks)
    dpre = _view1(
        workspace,
        workspace_offset(8, ranks, experts, tokens, choices),
        experts,
    )
    jrep = _matrix(workspace, tpe, topk, padded_dem, 4, ranks, experts)
    ord_rank = _matrix(
        workspace, tpe, topk, padded_dem, 10, experts, ranks + 1
    )
    ord_end = _matrix(workspace, tpe, topk, padded_dem, 11, experts, ranks + 1)
    return pcnt, dpre, jrep, ord_rank, ord_end


def _ub_shape(ranks, experts):
    padded = ((ranks + 7) // 8) * 8
    greedy_bytes = experts * padded * 8 + padded * 4
    cols, rows = padded, experts
    if greedy_bytes > 98304:
        cols, rows = 8, 1
    return cols, rows, greedy_bytes


def _greedy_tiles(rows, cols):
    ub_rem = _tile([rows, cols], 0)
    ub_order = _tile([rows, cols], rows * cols * 4)
    ub_loads = _tile([1, cols], rows * cols * 8)
    return ub_rem, ub_order, ub_loads


def _assign_threads(experts, routes):
    if experts == 16:
        if routes <= 4096:
            return 1
    if experts == 112:
        return 16
    if experts <= 128:
        return 32
    if experts <= 256:
        return 16
    if experts <= 512:
        return 8
    return 4


def _scratch(experts, threads):
    return _tile([threads * experts, 8], 0)


def _hist_tile(stride):
    return _tile([1, ((stride + 7) // 8) * 8], 131072)


def _maybe_zero(zero, strict_mode, epoch, bi, workers):
    if strict_mode == 0:
        if epoch == 1:
            _zero_partition[128](zero, bi, workers)


def _finish():
    _sync(pl.PipeType.V, pl.PipeType.S, 7)
    pl.system.dsb(scope=pl.MemDsb.DDR)


def _publish_quota(
    ub_rem, ub_order, ub_loads, workspace, tpe, topk, public, padded_dem, sched
):
    ranks, experts, _, _ = _dims(tpe, topk, padded_dem)
    flag = _overflow(workspace, tpe, topk, padded_dem)
    _publish_greedy_copy[64](
        ub_rem,
        ub_order,
        ub_loads,
        _rem(workspace, tpe, topk, padded_dem),
        _order(workspace, tpe, topk, padded_dem),
        _loads(workspace, tpe, topk, padded_dem),
        flag,
        sched,
    )
    _publish_greedy_maps[64](
        ub_rem,
        ub_order,
        ub_loads,
        _public_etc(public, ranks, experts),
        _public_cu(public, ranks, experts),
        _fixed(workspace, tpe, topk, padded_dem),
        flag,
        sched,
    )


def _legacy_body(workspace, tpe, topk, public, padded_dem, me, strict_mode):
    ranks, experts, _, choices = _dims(tpe, topk, padded_dem)
    hist = _hist(workspace, tpe, topk, padded_dem)
    hist[0] = 0
    dem = _dem(workspace, tpe, topk, padded_dem)
    rem = _rem(workspace, tpe, topk, padded_dem)
    order = _order(workspace, tpe, topk, padded_dem)
    loads = _loads(workspace, tpe, topk, padded_dem)
    errors = _errors(workspace, tpe, topk, padded_dem)
    if strict_mode != 0:
        _stage_zero[1](dem, _flat(topk), rem, order, loads, errors, choices)
        return
    _stage_zero_legacy_trusted[1](
        dem,
        rem,
        order,
        loads,
        errors,
        _overflow(workspace, tpe, topk, padded_dem),
        _public_etc(public, ranks, experts),
        _public_cu(public, ranks, experts),
        _fixed(workspace, tpe, topk, padded_dem),
        pack_sched(me, 0, 1, 0, 0),
    )


def _legacy_zero(
    workspace, tpe, topk, public, padded_dem, me, bi, strict_mode
):
    if bi != 0:
        return
    _legacy_body(workspace, tpe, topk, public, padded_dem, me, strict_mode)


def _place_tiles(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, strict_mode
):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    cols, rows, _ = _ub_shape(ranks, experts)
    ub_rem, ub_order, ub_loads = _greedy_tiles(rows, cols)
    if bi == 0:
        _stage_zero_ub[1](
            _dem(workspace, tpe, topk, padded_dem),
            ub_rem,
            ub_order,
            ub_loads,
            _errors(workspace, tpe, topk, padded_dem),
            _hist(workspace, tpe, topk, padded_dem),
            _overflow(workspace, tpe, topk, padded_dem),
            route_count(tokens, choices), strict_mode,
        )
    _publish_quota(
        ub_rem, ub_order, ub_loads, workspace, tpe, topk, public, padded_dem,
        pack_sched(me, bi, workers, strict_mode, ranks),
    )


def _place_local(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, strict_mode
):
    ranks, experts, _, _ = _dims(tpe, topk, padded_dem)
    _, _, greedy_bytes = _ub_shape(ranks, experts)
    if greedy_bytes <= 98304:
        _place_tiles(
            workspace,
            tpe,
            topk,
            public,
            padded_dem,
            me,
            bi,
            workers,
            strict_mode,
        )
        return
    _legacy_zero(workspace, tpe, topk, public, padded_dem, me, bi, strict_mode)


def _open_local(
    workspace, tpe, topk, padded_dem, bi, workers, epoch, strict_mode
):
    _maybe_zero(
        _zero(workspace, tpe, topk, padded_dem),
        strict_mode,
        epoch,
        bi,
        workers,
    )
    if bi == 0:
        _pad_tpe[1](tpe, _padded_tpe(workspace, tpe, topk, padded_dem))
        _unpad_dem[1](
            _padded_tpe(workspace, tpe, topk, padded_dem),
            _dem(workspace, tpe, topk, padded_dem),
        )


def _count_strict(
    workspace, tpe, topk, public, padded_dem, bi, workers, strict_mode
):
    if strict_mode == 0:
        return
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    flat = _flat(topk)
    _validate_tokens[64](
        flat,
        _validation(workspace, tpe, topk, padded_dem),
        choices,
        experts,
        bi,
        workers,
    )
    _count_partition[64](
        flat,
        _counts(workspace, tpe, topk, padded_dem),
        _public_out(public, ranks, experts, routes),
        _zero(workspace, tpe, topk, padded_dem),
        bi,
        workers,
        experts,
    )


def _write_tables(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, stable
):
    ranks, experts, _, _ = _dims(tpe, topk, padded_dem)
    rem = _rem(workspace, tpe, topk, padded_dem)
    order = _order(workspace, tpe, topk, padded_dem)
    _, _, jrep, _, _ = _prefix_views(workspace, tpe, topk, padded_dem)
    overflow = _overflow(workspace, tpe, topk, padded_dem)
    etc = _public_etc(public, ranks, experts)
    cu = _public_cu(public, ranks, experts)
    if stable != 0:
        _tables_partition_stable[4](
            rem, order, jrep, etc, cu, overflow, me, bi, workers
        )
        return
    _tables_partition[4](rem, order, jrep, etc, cu, overflow, me, bi, workers)


def _tables_prefix(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, stable
):
    _write_tables(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, stable
    )
    pcnt, dpre, _, ord_rank, ord_end = _prefix_views(
        workspace, tpe, topk, padded_dem
    )
    _prefix_partition[64](
        _dem(workspace, tpe, topk, padded_dem),
        _counts(workspace, tpe, topk, padded_dem),
        _rem(workspace, tpe, topk, padded_dem),
        _order(workspace, tpe, topk, padded_dem),
        pcnt,
        dpre,
        _fixed(workspace, tpe, topk, padded_dem),
        ord_rank,
        ord_end,
        pack_sched(me, bi, workers, 0, 0),
    )


def _call_assign(
    flat, workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    pcnt, dpre, jrep, ord_rank, ord_end = _prefix_views(
        workspace, tpe, topk, padded_dem
    )
    _assign_partition[_assign_threads(experts, routes)](
        flat,
        pcnt,
        dpre,
        _fixed(workspace, tpe, topk, padded_dem),
        ord_rank,
        ord_end,
        jrep,
        scratch,
        _public_out(public, ranks, experts, routes),
        pack_sched(me, bi, workers, 0, 0),
    )


def _strict_tail(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
):
    errors = _errors(workspace, tpe, topk, padded_dem)
    hist = _hist(workspace, tpe, topk, padded_dem)
    _, experts, _, _ = _dims(tpe, topk, padded_dem)
    _check_counts[64](
        _dem(workspace, tpe, topk, padded_dem),
        _counts(workspace, tpe, topk, padded_dem),
        hist,
        me,
        bi,
        _validation(workspace, tpe, topk, padded_dem),
        errors,
    )
    if errors[0] == 0:
        _tables_prefix(
            workspace, tpe, topk, public, padded_dem, me, bi, workers, 0
        )
    publish_stage(errors, 6)
    if hist[0] != 0:
        _note_hist_error(errors, bi)
        return
    if errors[0] == 0:
        _call_assign(
            _flat(topk), workspace, tpe, topk, public, padded_dem, me, bi,
            workers, scratch,
        )


def _note_hist_error(errors, bi):
    if bi == 0:
        if errors[0] == 0:
            errors[0] = 5


def _home_or_fixed(workspace, tpe, topk, public, padded_dem, me, bi, workers):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    flat = _flat(topk)
    out = _public_out(public, ranks, experts, routes)
    overflow = _overflow(workspace, tpe, topk, padded_dem)
    if overflow[0] == 0:
        _assign_home_partition[128](flat, out, experts // ranks, bi, workers)
        return 1
    if overflow[0] == 2:
        _write_tables(
            workspace, tpe, topk, public, padded_dem, me, bi, workers, 1
        )
        _assign_fixed_partition[128](
            flat, _fixed(workspace, tpe, topk, padded_dem), out, bi, workers
        )
        return 1
    return 0


def _trusted_local(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
):
    if (
        _home_or_fixed(
            workspace, tpe, topk, public, padded_dem, me, bi, workers
        )
        != 0
    ):
        return
    _, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    flat = _flat(topk)
    hist = _hist_tile(count_stride(experts, routes))
    _count_partition_trusted[64](
        flat,
        _counts(workspace, tpe, topk, padded_dem),
        hist,
        bi,
        workers,
        experts,
    )
    publish_stage(_errors(workspace, tpe, topk, padded_dem), 6)
    _tables_prefix(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, 0
    )
    publish_stage(_errors(workspace, tpe, topk, padded_dem), 6)
    _call_assign(
        flat, workspace, tpe, topk, public, padded_dem, me, bi, workers,
        scratch,
    )


def _assign_local(workspace, tpe, topk, public, padded_dem,
                  me, bi, workers, strict_mode):
    _, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    scratch = _scratch(experts,
                       _assign_threads(experts, route_count(tokens, choices)))
    if strict_mode != 0:
        _strict_tail(
            workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
        )
        return
    _trusted_local(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
    )


def run_local_plan(
    me, workspace, tpe, topk, public, padded_dem, workers, epoch, strict_mode
):
    """Place experts and assign route IDs from local demand in one launch."""
    bi = pl.get_block_idx()
    _open_local(
        workspace, tpe, topk, padded_dem, bi, workers, epoch, strict_mode
    )
    _place_local(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, strict_mode
    )
    _count_strict(
        workspace, tpe, topk, public, padded_dem, bi, workers, strict_mode
    )
    publish_stage(_errors(workspace, tpe, topk, padded_dem), 5)
    _assign_local(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, strict_mode
    )
    _finish()


def _best_scalar(ub_rem, src, epn):
    best = -1
    largest = 0
    for j in pl.range(epn):
        amount = ub_rem[src * epn + j, src]
        if amount > largest:
            largest = amount
            best = src * epn + j
    return best, largest


def _register_scalar(ub_order, best, dst, ranks):
    if ub_order[best, dst] != 0:
        return
    copies = 0
    for r in pl.range(ranks):
        if ub_order[best, r] > 0:
            copies = copies + 1
    ub_order[best, dst] = copies + 1


def _apply_scalar(ub_rem, ub_order, ranks, best, src, dst, take):
    _register_scalar(ub_order, best, dst, ranks)
    ub_rem[best, src] = ub_rem[best, src] - take
    ub_rem[best, dst] = ub_rem[best, dst] + take


def _scalar_once(ub_rem, ub_order, ranks, epn, src, dst, remaining, moved):
    best, largest = _best_scalar(ub_rem, src, epn)
    if largest <= 0:
        return moved, remaining
    take = largest
    if remaining < take:
        take = remaining
    _apply_scalar(ub_rem, ub_order, ranks, best, src, dst, take)
    return moved + take, remaining - take


def _move_scalar_quota(ub_rem, ub_order, ranks, epn, src, dst, capacity):
    remaining = capacity
    moved = 0
    for _ in pl.range(epn):
        if remaining > 0:
            moved, remaining = _scalar_once(
                ub_rem, ub_order, ranks, epn, src, dst, remaining, moved
            )
    return moved


def _sum_scalar(ub_rem, ub_loads, ranks, experts):
    total = 0
    for r in pl.range(ranks):
        amount = 0
        for e in pl.range(experts):
            amount = amount + ub_rem[e, r]
        ub_loads[0, r] = amount
        total = total + amount
    return total // ranks


def _extreme_scalar(ub_loads, ranks):
    src = 0
    dst = 0
    high = -1
    low = 2147483647
    for r in pl.range(ranks):
        amount = ub_loads[0, r]
        if amount > high:
            high = amount
            src = r
        if amount < low:
            low = amount
            dst = r
    return src, dst, high, low


def _rebalance_scalar(ub_rem, ub_order, ub_loads, ranks, experts):
    epn = experts // ranks
    cap = _sum_scalar(ub_rem, ub_loads, ranks, experts)
    for _ in pl.range(ranks):
        src, dst, high, low = _extreme_scalar(ub_loads, ranks)
        if high > cap:
            moved = _move_scalar_quota(
                ub_rem, ub_order, ranks, epn, src, dst, cap - low
            )
            ub_loads[0, src] = high - moved
            ub_loads[0, dst] = cap


def _initialize_home_rows(dem, ub_rem, ub_order, ub_loads):
    ranks = dem.shape[0]
    experts = dem.shape[1]
    epn = experts // ranks
    for e in pl.range(experts):
        _seed_home(dem, ub_rem, ub_order, e, ranks, epn)
    for r in pl.range(ranks):
        ub_loads[0, r] = 0


def _seed_home(dem, ub_rem, ub_order, expert, ranks, epn):
    total = 0
    for r in pl.range(ranks):
        total = total + dem[r, expert]
    for r in pl.range(ranks):
        ub_rem[expert, r] = 0
        ub_order[expert, r] = 0
    home = expert // epn
    ub_rem[expert, home] = total
    ub_order[expert, home] = 1


def _scalar_case(dem, topk, workers, strict_mode):
    if dem.shape[0] != 4:
        return 0
    if dem.shape[1] != 16:
        return 0
    if topk.shape[0] != 1024:
        return 0
    if topk.shape[1] != 4:
        return 0
    if workers != 32:
        return 0
    if strict_mode != 0:
        return 0
    return 1


def _wide_case(dem, routes, strict_mode):
    if dem.shape[0] != 4:
        return 0
    if dem.shape[1] != 112:
        return 0
    if routes != 131072:
        return 0
    if strict_mode != 0:
        return 0
    return 1


def _run_scalar(dem, ub_rem, ub_order, ub_loads, errors, hist, overflow):
    errors[0] = 0
    hist[0] = 0
    overflow[0] = 0
    _initialize_home_rows(dem, ub_rem, ub_order, ub_loads)
    _rebalance_scalar(ub_rem, ub_order, ub_loads, dem.shape[0], dem.shape[1])
    overflow[0] = classify_routes(ub_rem, dem.shape[0], dem.shape[1])
    pl.system.dsb(scope=pl.MemDsb.ALL)
    pl.system.dcci(overflow)


def _dist_zero(
    dem, flat, topk, ub_rem, ub_order, ub_loads, errors, hist, overflow, sched
):
    workers = _sched_workers(sched)
    strict_mode = _sched_strict(sched)
    if _scalar_case(dem, topk, workers, strict_mode) != 0:
        _run_scalar(dem, ub_rem, ub_order, ub_loads, errors, hist, overflow)
        return
    if _wide_case(dem, flat.shape[0], strict_mode) != 0:
        _stage_zero_e112[64](
            dem, ub_rem, ub_order, ub_loads, errors, hist, overflow
        )
        return
    _stage_zero_ub[1](
        dem,
        ub_rem,
        ub_order,
        ub_loads,
        errors,
        hist,
        overflow,
        flat.shape[0],
        strict_mode,
    )


def _needs_legacy(ranks, routes, greedy_bytes):
    if ranks * routes >= 2147483648:
        return 1
    if greedy_bytes > 98304:
        return 1
    return 0


def _place_ub_dist(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, strict_mode
):
    ranks, experts, _, _ = _dims(tpe, topk, padded_dem)
    cols, rows, _ = _ub_shape(ranks, experts)
    ub_rem, ub_order, ub_loads = _greedy_tiles(rows, cols)
    if bi == 0:
        _dist_zero(
            _dem(workspace, tpe, topk, padded_dem),
            _flat(topk),
            topk,
            ub_rem,
            ub_order,
            ub_loads,
            _errors(workspace, tpe, topk, padded_dem),
            _hist(workspace, tpe, topk, padded_dem),
            _overflow(workspace, tpe, topk, padded_dem),
            pack_sched(me, bi, workers, strict_mode, 0),
        )
    _publish_quota(
        ub_rem, ub_order, ub_loads, workspace, tpe, topk, public, padded_dem,
        pack_sched(me, bi, workers, strict_mode, ranks),
    )


def _place_dist(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, strict_mode
):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    _, _, greedy_bytes = _ub_shape(ranks, experts)
    if _needs_legacy(ranks, route_count(tokens, choices), greedy_bytes) != 0:
        _legacy_zero(
            workspace, tpe, topk, public, padded_dem, me, bi, strict_mode
        )
        return
    _place_ub_dist(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, strict_mode
    )


def _early_count(workspace, tpe, topk, padded_dem, bi, workers):
    first = 0
    if workers > 1:
        first = 1
    if bi < first:
        return
    _, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    hist = _hist_tile(count_stride(experts, routes))
    _count_partition_trusted[64](
        _flat(topk),
        _counts(workspace, tpe, topk, padded_dem),
        hist,
        bi - first,
        workers - first,
        experts,
    )


@pl.vector_function(mode="simt", max_threads=32)
def _unpack_received_row(tile, dem, row):
    for e in pl.range(
        pl.simt.linear_thread_idx(), dem.shape[1], pl.simt.block_dim().x
    ):
        dem[row, e] = tile[0, e]
    pl.simt.threadfence()


def _materialize_unpacked(tile, padded_dem, dem):
    for row in pl.range(dem.shape[0]):
        pl.load(tile, padded_dem, [row, 0])
        _sync(pl.PipeType.MTE2, pl.PipeType.V, 2)
        _unpack_received_row[32](tile, dem, row)
        _sync(pl.PipeType.V, pl.PipeType.MTE2, 3)
    _sync(pl.PipeType.V, pl.PipeType.S, 1)
    pl.system.dsb(scope=pl.MemDsb.DDR)


def _materialize_matrix(padded_dem, dem):
    matrix = _tile([padded_dem.shape[0], padded_dem.shape[1]], 0)
    pl.load(matrix, padded_dem, [0, 0])
    _sync(pl.PipeType.MTE2, pl.PipeType.MTE3, 2)
    pl.store(dem, matrix, [0, 0])


def _materialize_rows(tile, padded_dem, dem):
    for row in pl.range(dem.shape[0]):
        pl.load(tile, padded_dem, [row, 0])
        _sync(pl.PipeType.MTE2, pl.PipeType.MTE3, 2)
        pl.store(dem, tile, [row, 0])
        _sync(pl.PipeType.MTE3, pl.PipeType.MTE2, 3)


def _materialize_demand(tile, padded_dem, dem):
    if padded_dem.shape[1] != dem.shape[1]:
        _materialize_unpacked(tile, padded_dem, dem)
        return
    if padded_dem.shape[0] * padded_dem.shape[1] * 4 <= 32768:
        _materialize_matrix(padded_dem, dem)
    else:
        _materialize_rows(tile, padded_dem, dem)
    _sync(pl.PipeType.MTE3, pl.PipeType.S, 1)
    pl.system.dsb(scope=pl.MemDsb.DDR)


def _load_histogram(tile, tpe, padded_tpe):
    if padded_tpe.shape[1] == tpe.shape[0]:
        view = pl.make_tensor(
            pl.make_ptr(tpe), [1, tpe.shape[0]], dtype=pl.DT_INT32
        )
        pl.load(tile, view, [0, 0])
        return
    _pad_tpe[1](tpe, padded_tpe)
    _sync(pl.PipeType.V, pl.PipeType.S, 4)
    pl.system.dsb(scope=pl.MemDsb.DDR)
    pl.load(tile, padded_tpe, [0, 0])


def _send_peer(win, padded_dem, tile, me, peer):
    if peer != me:
        pl.store(pld.remote_tensor(win, padded_dem, peer), tile, [me, 0])


def _signal_peer(win, ready, me, epoch, peer):
    if peer != me:
        pl.atomic_store(pld.remote_tensor(win, ready, peer), me * 64, epoch)


def _wait_source(ready, source, me, epoch):
    if source != me:
        while pl.atomic_load(ready, source * 64) < epoch:
            pl.system.nop(200)


def _exchange_demand(win, ready, me, epoch, tpe, padded_tpe, padded_dem, dem):
    tile = _tile([1, padded_tpe.shape[1]], 0)
    _load_histogram(tile, tpe, padded_tpe)
    _sync(pl.PipeType.MTE2, pl.PipeType.MTE3, 2)
    pl.store(padded_dem, tile, [me, 0])
    for peer in pl.range(dem.shape[0]):
        _send_peer(win, padded_dem, tile, me, peer)
    _sync(pl.PipeType.MTE3, pl.PipeType.S, 3)
    pl.system.dsb(scope=pl.MemDsb.DDR)
    for peer in pl.range(dem.shape[0]):
        _signal_peer(win, ready, me, epoch, peer)
    pl.system.dsb(scope=pl.MemDsb.DDR)
    for source in pl.range(dem.shape[0]):
        _wait_source(ready, source, me, epoch)
    pl.system.dsb(scope=pl.MemDsb.DDR)
    _materialize_demand(tile, padded_dem, dem)


def _open_dist(
    win, ready, workspace, tpe, topk, padded_dem, bi, workers, epoch,
    strict_mode,
):
    me = win.rank()
    _maybe_zero(
        _zero(workspace, tpe, topk, padded_dem),
        strict_mode,
        epoch,
        bi,
        workers,
    )
    pld.barrier(win)
    if bi == 0:
        _exchange_demand(
            win,
            ready,
            me,
            epoch,
            tpe,
            _padded_tpe(workspace, tpe, topk, padded_dem),
            padded_dem,
            _dem(workspace, tpe, topk, padded_dem),
        )
    if strict_mode == 0:
        _early_count(workspace, tpe, topk, padded_dem, bi, workers)


def _simd_case(experts, routes):
    if experts != 16:
        return 0
    if routes <= 256:
        return 0
    if routes > 4096:
        return 0
    return 1


def _chunk_case(ranks, experts, routes):
    if ranks != 4:
        return 0
    if experts != 112:
        return 0
    if routes != 131072:
        return 0
    return 1


def _simd_tiles():
    fixed_tile = pl.make_tile(
        pl.TileType(
            shape=[1, 16], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
        ),
        addr=512,
    )
    top_tile = pl.make_tile(
        pl.TileType(
            shape=[1, 256],
            dtype=pl.DT_INT32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addr=576,
    )
    values_tile = pl.make_tile(
        pl.TileType(
            shape=[1, 256],
            dtype=pl.DT_INT32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addr=1600,
    )
    slow_tile = pl.make_tile(
        pl.TileType(
            shape=[1, 256], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
        ),
        addr=2624,
    )
    count_tile = pl.make_tile(
        pl.TileType(
            shape=[1, 8], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
        ),
        addr=3648,
    )
    return fixed_tile, top_tile, values_tile, slow_tile, count_tile


def _wave_valid(flat, sched):
    chunk = _sched_extra(sched) * _sched_workers(sched) + _sched_worker(sched)
    valid_count = flat.shape[0] - chunk * 256
    if valid_count > 256:
        valid_count = pl.const(256, pl.DT_INT64)
    if valid_count < 0:
        valid_count = pl.const(0, pl.DT_INT64)
    return chunk, valid_count


def _simd_project(
    top_tile,
    values_tile,
    slow_tile,
    count_tile,
    fixed_tile,
    top_matrix,
    flat,
    sched,
):
    chunk, valid_count = _wave_valid(flat, sched)
    if valid_count > 0:
        pl.set_validshape(top_tile, [1, valid_count])
        pl.set_validshape(values_tile, [1, valid_count])
        pl.load(top_tile, top_matrix, [0, chunk * 256])
    _sync(pl.PipeType.MTE2, pl.PipeType.V, 1)
    _assign_projection(
        top_tile, fixed_tile, values_tile, slow_tile, count_tile, valid_count
    )
    _sync(pl.PipeType.V, pl.PipeType.S, 4)


def _simd_init(fixed_tile, pcnt, dpre, scratch, flat, sched):
    chunk, valid_count = _wave_valid(flat, sched)
    _compact_init[1](fixed_tile, pcnt, dpre, scratch, chunk, valid_count)


def _simd_apply(
    top_tile, values_tile, slow_tile, count_tile, ord_rank, ord_end, jrep,
    scratch, flat, sched,
):
    _, valid_count = _wave_valid(flat, sched)
    _compact_apply[1](
        top_tile,
        values_tile,
        slow_tile,
        count_tile,
        ord_rank,
        ord_end,
        jrep,
        scratch,
        valid_count,
    )
    _sync(pl.PipeType.V, pl.PipeType.MTE3, 2)


def _simd_store(out_matrix, values_tile, flat, sched):
    chunk, valid_count = _wave_valid(flat, sched)
    if valid_count > 0:
        pl.store(out_matrix, values_tile, [0, chunk * 256])


def _simd_waves(
    workspace, tpe, topk, public, padded_dem, flat, scratch, bi, workers
):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    pcnt, dpre, jrep, ord_rank, ord_end = _prefix_views(
        workspace, tpe, topk, padded_dem
    )
    fixed = _fixed(workspace, tpe, topk, padded_dem)
    out = _public_out(public, ranks, experts, routes)
    fixed_matrix = pl.make_tensor(
        pl.make_ptr(fixed), [1, experts], dtype=pl.DT_INT32
    )
    top_matrix = pl.make_tensor(
        pl.make_ptr(flat), [1, routes], dtype=pl.DT_INT32
    )
    out_matrix = pl.make_tensor(
        pl.make_ptr(out), [1, routes], dtype=pl.DT_INT32
    )
    fixed_tile, top_tile, values_tile, slow_tile, count_tile = _simd_tiles()
    pl.set_validshape(top_tile, [1, 256])
    pl.set_validshape(values_tile, [1, 256])
    pl.load(fixed_tile, fixed_matrix, [0, 0])
    _sync(pl.PipeType.MTE2, pl.PipeType.V, 1)
    waves = (chunk_count(routes) + workers - 1) // workers
    for wave in pl.range(waves):
        sched = pack_sched(0, bi, workers, 0, wave)
        _simd_project(
            top_tile,
            values_tile,
            slow_tile,
            count_tile,
            fixed_tile,
            top_matrix,
            flat,
            sched,
        )
        _simd_init(fixed_tile, pcnt, dpre, scratch, flat, sched)
        _simd_apply(
            top_tile, values_tile, slow_tile, count_tile, ord_rank, ord_end,
            jrep, scratch, flat, sched,
        )
        _simd_store(out_matrix, values_tile, flat, sched)
        _sync(pl.PipeType.MTE3, pl.PipeType.MTE2, 3)


def _dist_vid(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
):
    ranks, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    routes = route_count(tokens, choices)
    flat = _flat(topk)
    if _simd_case(experts, routes) != 0:
        _simd_waves(
            workspace,
            tpe,
            topk,
            public,
            padded_dem,
            flat,
            scratch,
            bi,
            workers,
        )
        return
    if _chunk_case(ranks, experts, routes) != 0:
        pcnt, dpre, jrep, ord_rank, ord_end = _prefix_views(
            workspace, tpe, topk, padded_dem
        )
        _assign_chunk_vid[64](
            flat,
            _counts(workspace, tpe, topk, padded_dem),
            pcnt,
            dpre,
            _fixed(workspace, tpe, topk, padded_dem),
            ord_rank,
            ord_end,
            jrep,
            _tile([4, 256], 0),
            _public_out(public, ranks, experts, routes),
        )
        return
    _call_assign(
        flat, workspace, tpe, topk, public, padded_dem, me, bi, workers,
        scratch,
    )


def _trusted_dist(
    workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
):
    if (
        _home_or_fixed(
            workspace, tpe, topk, public, padded_dem, me, bi, workers
        )
        != 0
    ):
        return
    _tables_prefix(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, 1
    )
    publish_stage(_errors(workspace, tpe, topk, padded_dem), 6)
    _dist_vid(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
    )


def _assign_dist(workspace, tpe, topk, public, padded_dem,
                 me, bi, workers, strict_mode):
    _, experts, tokens, choices = _dims(tpe, topk, padded_dem)
    scratch = _scratch(experts,
                       _assign_threads(experts, route_count(tokens, choices)))
    if strict_mode != 0:
        _strict_tail(
            workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
        )
        return
    _trusted_dist(
        workspace, tpe, topk, public, padded_dem, me, bi, workers, scratch
    )


def run_dist_plan(
    win, ready, workspace, tpe, topk, public, padded_dem, workers, epoch,
    strict_mode,
):
    """Exchange demand, place experts and assign route IDs in one launch."""
    bi = pl.get_block_idx()
    _open_dist(
        win, ready, workspace, tpe, topk, padded_dem, bi, workers, epoch,
        strict_mode,
    )
    _place_dist(
        workspace, tpe, topk, public, padded_dem, win.rank(), bi, workers,
        strict_mode,
    )
    _count_strict(
        workspace, tpe, topk, public, padded_dem, bi, workers, strict_mode
    )
    publish_stage(_errors(workspace, tpe, topk, padded_dem), 5)
    _assign_dist(
        workspace, tpe, topk, public, padded_dem, win.rank(), bi, workers,
        strict_mode,
    )
    _finish()
