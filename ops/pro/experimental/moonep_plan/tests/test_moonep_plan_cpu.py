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
"""Checked CPU semantics, not a device memory/synchronization simulator."""

import ast
import copy
from pathlib import Path
import random
import types
import unittest
from assets.moonep_plan_golden_cpu import golden

ROOT = Path(__file__).resolve().parents[1]

UNWRITTEN = object()


class Array:
    def __init__(self, shape):
        self.shape = tuple(shape)
        size = 1
        for n in shape:
            size *= n
        self.data = [UNWRITTEN] * size

    def __getitem__(self, indices):
        value = self.data[self.offset(indices)]
        if value is UNWRITTEN:
            raise AssertionError(
                f"uninitialized read {indices} in {self.shape}"
            )
        return value

    def __setitem__(self, indices, value):
        if not isinstance(value, int) or not -(2**31) <= value < 2**31:
            raise OverflowError(value)
        self.data[self.offset(indices)] = value

    def offset(self, indices):
        indices = indices if isinstance(indices, tuple) else (indices,)
        if len(indices) != len(self.shape):
            raise IndexError((indices, self.shape))
        cursor = 0
        for idx, n in zip(indices, self.shape):
            if not isinstance(idx, int):
                raise IndexError((indices, self.shape))
            if not 0 <= idx < n:
                raise IndexError((indices, self.shape))
            cursor = cursor * n + idx
        return cursor

    def tolist(self):
        def unflatten(shape, offset):
            if len(shape) == 1:
                return self.data[offset:offset + shape[0]]
            step = 1
            for dim in shape[1:]:
                step *= dim
            return [
                unflatten(shape[1:], offset + i * step)
                for i in range(shape[0])
            ]

        return unflatten(self.shape, 0)


def _checked_cast(value, dtype):
    value = int(value)
    if not -(2 ** (dtype - 1)) <= value < 2 ** (dtype - 1):
        raise OverflowError(value)
    return value


def _threadfence():
    return None


def _syncthreads():
    return None


def _linear_thread_idx():
    return 0


def _block_dim():
    return types.SimpleNamespace(x=1)


def _atomic_add(target, offset, value):
    index = tuple(offset)
    previous = target[index]
    target[index] = previous + value
    return previous


def _atomic_max(target, offset, value):
    index = tuple(offset)
    previous = target[index]
    target[index] = max(previous, value)
    return previous


def _cpu_stub():
    stub = types.SimpleNamespace(
        range=range,
        DT_INT32=32,
        DT_INT64=64,
        simt=types.SimpleNamespace(cast=_checked_cast),
    )
    # CPU checks only algorithm semantics, never cache/fence behavior.
    stub.simt.threadfence = _threadfence
    stub.simt.syncthreads = _syncthreads
    stub.simt.linear_thread_idx = _linear_thread_idx
    stub.simt.block_dim = _block_dim
    stub.block = {"idx": 0, "num": 1}

    def get_block_idx():
        return types.SimpleNamespace(x=stub.block.get("idx"))

    def get_block_num():
        return types.SimpleNamespace(x=stub.block.get("num"))

    stub.simt.block_idx = get_block_idx
    stub.simt.grid_dim = get_block_num
    stub.simt.atomic_add = _atomic_add
    stub.simt.atomic_max = _atomic_max
    return stub


def helpers():
    stub = _cpu_stub()
    env = {"pl": stub}
    source = (ROOT / "op_kernel" / "moonep_plan_stages.py").read_text()
    nodes = [
        n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
    ]
    for node in nodes:
        node.decorator_list = []
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            "actual-device-helper-source",
            "exec",
        ),
        env,
    )

    # Execute the real exclusive-scan body one warp at a time. Yielding at
    # shuffle instructions captures every lane's value before any lane resumes.
    class WarpShuffle(ast.NodeTransformer):
        def visit(self, node):
            if not isinstance(node, ast.Call):
                return super().visit(node)
            if not isinstance(node.func, ast.Attribute):
                return super().visit(node)
            if node.func.attr != "warp_shfl_up":
                return super().visit(node)
            yielded = ast.Yield(ast.Tuple(elts=node.args, ctx=ast.Load()))
            return ast.copy_location(yielded, node)

    scalar_prefix = env["_prefix_partition"]
    source_node = next(n for n in nodes if n.name == "_prefix_partition")
    warp_tree = ast.Module(
        body=[WarpShuffle().visit(copy.deepcopy(source_node))], type_ignores=[]
    )
    warp_env = dict(env)
    exec(
        compile(
            ast.fix_missing_locations(warp_tree),
            "prefix-warp-semantics",
            "exec",
        ),
        warp_env,
    )
    stub.DT_UINT32 = (
        32  # The only unsigned operand here is a positive shuffle delta.
    )

    def send_lane(gen, previous):
        try:
            return gen.send(previous)
        except StopIteration:
            return None

    def collect_lanes(lanes, values, simt, warp):
        yielded = []
        for lane, gen in enumerate(lanes):

            def linear_thread_idx(index=warp * 32 + lane):
                return index

            simt.linear_thread_idx = linear_thread_idx
            yielded.append(send_lane(gen, values[lane]))
        return yielded

    def same_shuffle(yielded):
        sample = yielded[0][1:]
        for value in yielded:
            if value is None:
                return False
            if value[1:] != sample:
                return False
        return True

    def drive_warp(lanes, simt, warp):
        values = [None] * 32
        while True:
            yielded = collect_lanes(lanes, values, simt, warp)
            if all(value is None for value in yielded):
                return
            assert same_shuffle(yielded)
            delta, width = yielded[0][1:]
            assert width == 32
            values = [
                yielded[i - delta if i >= delta else i][0] for i in range(32)
            ]

    def prefix_lanes(*args):
        if args[0].shape != (4, 112):
            scalar_prefix(*args)
            return
        if args[1].shape[0] != 512:
            scalar_prefix(*args)
            return
        simt = stub.simt
        old_idx, old_dim = simt.linear_thread_idx, simt.block_dim
        try:

            def block_dim():
                return types.SimpleNamespace(x=64)

            simt.block_dim = block_dim
            for warp in range(2):
                lanes = [
                    warp_env.get("_prefix_partition")(*args) for _ in range(32)
                ]
                drive_warp(lanes, simt, warp)
        finally:
            simt.linear_thread_idx, simt.block_dim = old_idx, old_dim

    env["_prefix_partition"] = prefix_lanes
    for name in ("_tables_partition", "_tables_partition_stable"):
        original = env[name]

        def four_lanes(*args, _body=original):
            simt = stub.simt
            old_idx, old_dim = simt.linear_thread_idx, simt.block_dim
            try:

                def block_dim():
                    return types.SimpleNamespace(x=4)

                simt.block_dim = block_dim
                for lane in range(4):

                    def linear_thread_idx(index=lane):
                        return index

                    simt.linear_thread_idx = linear_thread_idx
                    _body(*args)
            finally:
                simt.linear_thread_idx, simt.block_dim = old_idx, old_dim

        env[name] = four_lanes
    return env


H = helpers()


def arrays(case, e, rank):
    r, s, k = len(case), len(case[0]), len(case[0][0])
    n = s * k
    nc = (n + 255) // 256
    epn = e // r
    dem = Array((r, e))
    for src, rows in enumerate(case):
        for expert in range(e):
            dem[src, expert] = sum(v == expert for row in rows for v in row)
    top = Array((n,))
    top.data = [v for row in case[rank] for v in row]
    count_stride = 128 if e == 16 and 256 < n <= 4096 else e
    shapes = [
        (e, r),
        (e, r),
        (r,),
        (r, e),
        (r, epn),
        (2 * epn,),
        (r,),
        (nc, count_stride),
        (e, nc),
        (e,),
        (e,),
        (e, r + 1),
        (e, r + 1),
        (nc, e, 3),
        (n,),
        (n,),
        (1,),
        (1,),
    ]
    return dem, top, [Array(shape) for shape in shapes]


def sched(me, worker, workers, strict_mode=0, extra=0):
    return H.get("pack_sched")(me, worker, workers, strict_mode, extra)


def call_prefix(parts, me, worker, workers):
    dem, counts, rem, order, pcnt, dpre, fixed, orr, ore = parts
    H.get("_prefix_partition")(
        dem,
        counts,
        rem,
        order,
        pcnt,
        dpre,
        fixed,
        orr,
        ore,
        sched(me, worker, workers),
    )


def call_assign(parts, scratch, me, worker, workers):
    top, pcnt, dpre, fixed, orr, ore, jrep, out = parts
    H.get("_assign_partition")(
        top,
        pcnt,
        dpre,
        fixed,
        orr,
        ore,
        jrep,
        scratch,
        out,
        sched(me, worker, workers),
    )


def call_chunk(parts, tile, worker, workers):
    top, counts, pcnt, dpre, fixed, order, ends, replicas, out = parts
    H.get("pl").block.update(idx=worker, num=workers)
    H.get("_assign_chunk_vid")(
        top, counts, pcnt, dpre, fixed, order, ends, replicas, tile, out
    )


def legacy_stage(parts, rank, choices, strict):
    dem, top, rem, order, loads, errors, hist, overflow, etc, cu, fixed = parts
    hist[0] = 0
    if strict:
        H.get("_stage_zero")(dem, top, rem, order, loads, errors, choices)
        return
    H.get("_stage_zero_legacy_trusted")(
        dem,
        rem,
        order,
        loads,
        errors,
        overflow,
        etc,
        cu,
        fixed,
        sched(rank, 0, 1),
    )


def publish_workers(tiles, tables, rank, workers, strict):
    ub_rem, ub_order, ub_loads = tiles
    rem, order, loads, etc, cu, fixed, overflow = tables
    for worker in range(workers):
        ticket = sched(rank, worker, workers, strict, rem.shape[1])
        H.get("_publish_greedy_copy")(
            ub_rem, ub_order, ub_loads, rem, order, loads, overflow, ticket
        )
        H.get("_publish_greedy_maps")(
            ub_rem, ub_order, ub_loads, etc, cu, fixed, overflow, ticket
        )


def use_e112(fast, dem, top):
    if not fast:
        return False
    if dem.shape != (4, 112):
        return False
    return top.shape[0] == 131072


def place_quotas(dem, top, fields, rank, workers, fast, choices):
    pad = (dem.shape[0] + 7) // 8 * 8
    ub_rem, ub_order, ub_loads = (
        Array((dem.shape[1], pad)),
        Array((dem.shape[1], pad)),
        Array((1, pad)),
    )
    if dem.shape[1] * pad * 8 + pad * 4 > 98304:
        legacy_stage(
            (
                dem, top, fields.get("rem"), fields.get("order"),
                fields.get("loads"), fields.get("errors"), fields.get("hist"),
                fields.get("overflow"), fields.get("etc"), fields.get("cu"),
                fields.get("fixed"),
            ),
            rank, choices, int(not fast),
        )
        return
    if use_e112(fast, dem, top):
        H.get("_stage_zero_e112")(
            dem, ub_rem, ub_order, ub_loads, fields.get("errors"),
            fields.get("hist"), fields.get("overflow"),
        )
    else:
        H.get("_stage_zero_ub")(
            dem, ub_rem, ub_order, ub_loads, fields.get("errors"),
            fields.get("hist"), fields.get("overflow"), top.shape[0],
            int(not fast),
        )
    publish_workers(
        (ub_rem, ub_order, ub_loads),
        (
            fields.get("rem"), fields.get("order"), fields.get("loads"),
            fields.get("etc"), fields.get("cu"), fields.get("fixed"),
            fields.get("overflow"),
        ),
        rank, workers, int(not fast),
    )


def prefix_rows(dem, fields, me, worker, workers):
    H.get("_prefix_partition")(
        dem,
        fields.get("counts"),
        fields.get("rem"),
        fields.get("order"),
        fields.get("pcnt"),
        fields.get("dpre"),
        fields.get("fixed"),
        fields.get("orr"),
        fields.get("ore"),
        sched(me, worker, workers),
    )


def assign_rows(top, fields, scratch, me, worker, workers):
    H.get("_assign_partition")(
        top,
        fields.get("pcnt"),
        fields.get("dpre"),
        fields.get("fixed"),
        fields.get("orr"),
        fields.get("ore"),
        fields.get("jrep"),
        scratch,
        fields.get("out"),
        sched(me, worker, workers),
    )


def chunk_rows(top, fields, worker, workers):
    H.get("pl").block.update(idx=worker, num=workers)
    H.get("_assign_chunk_vid")(
        top,
        fields.get("counts"),
        fields.get("pcnt"),
        fields.get("dpre"),
        fields.get("fixed"),
        fields.get("orr"),
        fields.get("ore"),
        fields.get("jrep"),
        Array((4, 256)),
        fields.get("out"),
    )


def use_chunk(dem, experts, top):
    if dem.shape[0] != 4:
        return False
    if experts != 112:
        return False
    return top.shape[0] == 131072


def assign_split(dem, top, fields, rank, workers, experts, mode):
    counts = fields.get("counts")
    for worker in range(workers):
        H.get("_count_partition_trusted")(
            top, counts, Array((1, counts.shape[1])), worker, workers, experts
        )
    for worker in range(workers):
        assert fields.get("overflow")[0] == mode
        H.get("_tables_partition_stable")(
            fields.get("rem"), fields.get("order"), fields.get("jrep"),
            fields.get("etc"), fields.get("cu"), fields.get("overflow"), rank,
            worker, workers,
        )
        assert fields.get("overflow")[0] == mode
        prefix_rows(dem, fields, rank, worker, workers)
    for worker in range(workers):
        if use_chunk(dem, experts, top):
            chunk_rows(top, fields, worker, workers)
            continue
        assign_rows(
            top, fields, Array((4 * experts, 8)), rank, worker, workers
        )


def assign_fast(dem, top, fields, rank, workers, experts, case_len):
    zero = fields.get("zero")
    zero.data[:] = [0] * len(zero.data)
    mode = fields.get("overflow")[0]
    if mode == 0:
        for worker in range(workers):
            H.get("_assign_home_partition")(
                top, fields.get("out"), experts // case_len, worker, workers
            )
        return mode
    if mode == 2:
        for worker in range(workers):
            H.get("_tables_partition_stable")(
                fields.get("rem"), fields.get("order"), fields.get("jrep"),
                fields.get("etc"), fields.get("cu"), fields.get("overflow"),
                rank, worker, workers,
            )
            H.get("_assign_fixed_partition")(
                top, fields.get("fixed"), fields.get("out"), worker, workers
            )
        return mode
    assign_split(dem, top, fields, rank, workers, experts, mode)
    return mode


def assign_strict(dem, top, fields, rank, workers, experts, choices, tokens):
    for worker in reversed(range(workers)):
        H.get("_count_partition")(
            top,
            fields.get("counts"),
            fields.get("out"),
            fields.get("zero"),
            worker,
            workers,
            experts,
        )
    validation = Array((tokens,))
    for worker in range(workers):
        H.get("_validate_tokens")(
            top, validation, choices, experts, worker, workers
        )
    errors = fields.get("errors")
    H.get("_check_counts")(
        dem,
        fields.get("counts"),
        fields.get("hist"),
        rank,
        0,
        validation,
        errors,
    )
    if errors[0] == 0:
        for worker in reversed(range(workers)):
            H.get("_tables_partition")(
                fields.get("rem"), fields.get("order"), fields.get("jrep"),
                fields.get("etc"), fields.get("cu"), fields.get("overflow"),
                rank, worker, workers,
            )
            prefix_rows(dem, fields, rank, worker, workers)
    if fields.get("hist")[0] != 0:
        if errors[0] == 0:
            errors[0] = 5
        return
    if errors[0] != 0:
        return
    for worker in reversed(range(workers)):
        assign_rows(
            top, fields, Array((4 * experts, 8)), rank, worker, workers
        )


def bind_fields(buffers):
    names = (
        "rem",
        "order",
        "loads",
        "jrep",
        "etc",
        "cu",
        "overflow",
        "counts",
        "pcnt",
        "dpre",
        "fixed",
        "orr",
        "ore",
        "state",
        "out",
        "zero",
        "errors",
        "hist",
    )
    return dict(zip(names, buffers))


def run(case, e, rank, workers, fast=False):
    dem, top, buffers = arrays(case, e, rank)
    fields = bind_fields(buffers)
    choices = len(case[rank][0])
    place_quotas(dem, top, fields, rank, workers, fast, choices)
    if fast:
        mode = assign_fast(dem, top, fields, rank, workers, e, len(case))
        return dict(
            cu=fields.get("cu"),
            etc=fields.get("etc"),
            out=fields.get("out"),
            zero=fields.get("zero"),
            status=fields.get("errors")[0],
            fast_mode=mode,
        )
    assign_strict(dem, top, fields, rank, workers, e, choices, len(case[rank]))
    return dict(
        dem=dem,
        rem=fields.get("rem"),
        order=fields.get("order"),
        loads=fields.get("loads"),
        cu=fields.get("cu"),
        etc=fields.get("etc"),
        out=fields.get("out"),
        zero=fields.get("zero"),
        status=fields.get("errors")[0],
        pcnt=fields.get("pcnt"),
        dpre=fields.get("dpre"),
        fixed=fields.get("fixed"),
        orr=fields.get("orr"),
        ore=fields.get("ore"),
        counts=fields.get("counts"),
    )


def reference_quotas(dem):
    ranks, experts = dem.shape
    per_rank = experts // ranks
    rem = Array((experts, ranks))
    order = Array((experts, ranks))
    loads = Array((ranks,))
    home = [-1] * ranks
    for expert in range(experts):
        owner = expert // per_rank
        demand = sum(dem[rank, expert] for rank in range(ranks))
        for rank in range(ranks):
            rem[expert, rank] = demand if rank == owner else 0
            order[expert, rank] = int(rank == owner)
    for rank in range(ranks):
        loads[rank] = sum(rem[expert, rank] for expert in range(experts))
    target = sum(loads.data) // ranks
    while max(loads.data) > target:
        src = loads.data.index(max(loads.data))
        dst = loads.data.index(min(loads.data))
        home[dst] = src
        owned = range(src * per_rank, (src + 1) * per_rank)
        while loads[dst] < target:
            expert = max(owned, key=lambda e: rem[e, src])
            move = min(target - loads[dst], rem[expert, src])
            if not move:
                raise AssertionError("source has insufficient local demand")
            last = max(order[expert, r] for r in range(ranks))
            order[expert, dst] = last + 1
            rem[expert, src] -= move
            rem[expert, dst] += move
            loads[src] -= move
            loads[dst] += move
    return rem, order, loads, home


def _pfx_expert(test, env, ref, actual, expert, ranks):
    if actual.get("fixed")[expert] >= 0:
        return 0
    chunks = getattr(ref, "_num_chunks")
    pc = Array((1, chunks))
    orr = Array((1, ranks))
    ore = Array((1, ranks))
    env.get("_build_pfx_row")(
        ref,
        expert,
        actual.get("dem"),
        actual.get("counts"),
        actual.get("rem"),
        actual.get("order"),
        actual.get("fixed"),
        pc,
        orr,
        ore,
    )
    for chunk in range(chunks):
        test.assertEqual(
            pc[0, chunk],
            actual.get("dpre")[expert] + actual.get("pcnt")[expert, chunk],
        )
    for order in range(ranks):
        test.assertEqual(orr[0, order], actual.get("orr")[expert, order])
        test.assertEqual(ore[0, order], actual.get("ore")[expert, order])
    return 1


def _pfx_case(test, env, case, experts, ranks):
    compared = 0
    for rank in range(ranks):
        actual = run(case, experts, rank, 4)
        ref = types.SimpleNamespace(
            _r=ranks, _me=rank, _num_chunks=actual.get("counts").shape[0]
        )
        for expert in range(experts):
            compared += _pfx_expert(test, env, ref, actual, expert, ranks)
    return compared


def _tracked_ids(phase, fields):
    groups = {
        "count": (fields.get("counts"), fields.get("out"), fields.get("zero")),
        "tables": (
            fields.get("jrep"),
            fields.get("etc"),
            fields.get("cu"),
            fields.get("overflow"),
        ),
        "prefix": (
            fields.get("pcnt"),
            fields.get("dpre"),
            fields.get("fixed"),
            fields.get("orr"),
            fields.get("ore"),
        ),
    }
    return {id(array) for array in groups.get(phase)}


def _one_metadata_worker(phase, dem, top, fields, experts, worker):
    if phase == "count":
        H.get("_count_partition")(
            top,
            fields.get("counts"),
            fields.get("out"),
            fields.get("zero"),
            worker,
            8,
            experts,
        )
        return
    if phase == "tables":
        H.get("_tables_partition")(
            fields.get("rem"),
            fields.get("order"),
            fields.get("jrep"),
            fields.get("etc"),
            fields.get("cu"),
            fields.get("overflow"),
            0,
            worker,
            8,
        )
        return
    call_prefix(
        (
            dem,
            fields.get("counts"),
            fields.get("rem"),
            fields.get("order"),
            fields.get("pcnt"),
            fields.get("dpre"),
            fields.get("fixed"),
            fields.get("orr"),
            fields.get("ore"),
        ),
        0,
        worker,
        8,
    )


def _check_metadata_phases(
    test, writes, tracked, owner, dem, top, fields, experts
):
    for phase in ("count", "tables", "prefix"):
        writes.clear()
        tracked.clear()
        tracked.update(_tracked_ids(phase, fields))
        for worker in range(8):
            owner[0] = worker
            _one_metadata_worker(phase, dem, top, fields, experts, worker)
        shared = [owners for owners in writes.values() if len(owners) > 1]
        test.assertTrue(
            all(len(owners) == 1 for owners in writes.values()),
            (experts, phase, shared),
        )


def _trusted_case(rng, ranks, experts, tokens, choices, hot):
    if hot:
        row = list(range(choices))
        return [[row[:] for _ in range(tokens)] for _ in range(ranks)]
    return [
        [rng.sample(range(experts), choices) for _ in range(tokens)]
        for _ in range(ranks)
    ]


def _check_trusted_rank(test, case, experts, rank):
    expected = golden(case, experts)
    actual = run(case, experts, rank, 4, fast=True)
    test.assertEqual(actual.get("status"), 0)
    test.assertEqual(actual.get("cu").tolist(), expected.get("cu")[rank])
    test.assertEqual(actual.get("etc").tolist(), expected.get("etc"))
    test.assertEqual(actual.get("out").tolist(), expected.get("vtopk")[rank])
    test.assertTrue(all(item == 0 for item in actual.get("zero").data))


def _check_trusted(test, case, experts, ranks):
    for rank in range(ranks):
        _check_trusted_rank(test, case, experts, rank)


def _home_lanes(top, out, owner, tid, workers):
    for worker in range(workers):
        owner[0] = worker
        for lane in range(128):
            tid[0] = lane
            H.get("_assign_home_partition")(top, out, 4, worker, workers)


def _table_cu(rem, me, epn, etc_row):
    acc = 0
    expected = []
    for expert in range(me * epn, (me + 1) * epn):
        acc += rem[expert, me]
        expected.append(acc)
    for expert in etc_row:
        if expert >= 0:
            acc += rem[expert, me]
        expected.append(acc)
    return expected


def _one_table(test, tables, ranks, epn, me, stable, expected):
    rem, order, jrep, etc, cu, status = tables
    expected_etc, expected_jrep = expected
    status.data[:] = [73] * ranks
    name = "_tables_partition_stable" if stable else "_tables_partition"
    helper = H.get(name)
    for worker in reversed(range(3)):
        helper(rem, order, jrep, etc, cu, status, me, worker, 3)
    test.assertEqual(etc.tolist(), expected_etc)
    test.assertEqual(jrep.data, expected_jrep)
    test.assertEqual(cu.data, _table_cu(rem, me, epn, expected_etc[me]))
    test.assertEqual(status.data, [73 if stable else 0] * ranks)


def _replica_order(expert, rank, ranks, epn, replicas):
    if not replicas:
        return 0
    if expert % ranks != rank:
        return 0
    if expert >= ranks * min(epn, 3):
        return 0
    return 2


def _fill_tables(rem, order, ranks, epn, replicas):
    experts = ranks * epn
    rem.data[:] = [
        ((expert + 3 * rank) % 11)
        for expert in range(experts)
        for rank in range(ranks)
    ]
    values = []
    for expert in range(experts):
        for rank in range(ranks):
            values.append(_replica_order(expert, rank, ranks, epn, replicas))
    order.data[:] = values


def _expected_tables(order, ranks, epn):
    experts = ranks * epn
    etc = []
    for rank in range(ranks):
        chosen = [
            expert for expert in range(experts) if order[expert, rank] >= 2
        ][:epn]
        etc.append(chosen + [-1] * (epn - len(chosen)))
    jrep = []
    for rank in range(ranks):
        count = 0
        for expert in range(experts):
            jrep.append(count)
            count += int(order[expert, rank] >= 2)
    return etc, jrep


def _run_table_case(test, ranks, epn, replicas):
    experts = ranks * epn
    rem, order = Array((experts, ranks)), Array((experts, ranks))
    jrep, etc, cu, status = (
        Array((ranks, experts)),
        Array((ranks, epn)),
        Array((2 * epn,)),
        Array((ranks,)),
    )
    _fill_tables(rem, order, ranks, epn, replicas)
    expected_etc, expected_jrep = _expected_tables(order, ranks, epn)
    for stable in (False, True):
        for me in range(ranks):
            _one_table(
                test,
                (rem, order, jrep, etc, cu, status),
                ranks,
                epn,
                me,
                stable,
                (expected_etc, expected_jrep),
            )


def _mode_case(ranks, kind):
    if kind == 0:
        case = [
            [[rank * 2, rank * 2 + 1] for _ in range(7)]
            for rank in range(ranks)
        ]
        return ranks * 2, case, 0
    if kind == 1:
        case = [[[0, 1, 2, 3] for _ in range(7)] for _ in range(ranks)]
        return ranks * 4, case, 2 if ranks == 4 else 1
    case = [[[0] for _ in range(7)] for _ in range(ranks)]
    return ranks, case, 1


def _check_mode(test, case, experts, ranks, mode):
    expected = golden(case, experts)
    for fast in (False, True):
        for rank in range(ranks):
            actual = run(case, experts, rank, 3, fast=fast)
            if fast:
                test.assertEqual(actual.get("fast_mode"), mode)
            test.assertEqual(actual.get("status"), 0)
            test.assertEqual(
                actual.get("cu").tolist(), expected.get("cu")[rank]
            )
            test.assertEqual(actual.get("etc").tolist(), expected.get("etc"))
            test.assertEqual(
                actual.get("out").tolist(), expected.get("vtopk")[rank]
            )


def _count_padding_one(test, name, tokens, stride):
    _, top, buffers = arrays(
        [[[index % 16] for index in range(tokens)]], 16, 0
    )
    fields = bind_fields(buffers)
    counts, out, zero = (
        fields.get("counts"),
        fields.get("out"),
        fields.get("zero"),
    )
    test.assertEqual(counts.shape[1], stride)
    top.data = [(0, 15, 16, 127, -1)[index % 5] for index in range(tokens)]
    counts.data[:] = [99] * len(counts.data)
    for worker in reversed(range(32)):
        if name == "_count_partition_trusted":
            H.get(name)(top, counts, Array((1, stride)), worker, 32, 16)
        else:
            H.get(name)(top, counts, out, zero, worker, 32, 16)
    for chunk in range(counts.shape[0]):
        rows = top.data[chunk * 256:min(tokens, (chunk + 1) * 256)]
        test.assertEqual(
            counts.data[chunk * stride:chunk * stride + 16],
            [rows.count(expert) for expert in range(16)],
        )
        test.assertFalse(
            any(counts.data[chunk * stride + 16:(chunk + 1) * stride])
        )


def _launched_stage_names(flow):
    names = set()
    for node in ast.walk(flow):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        if isinstance(target, ast.Subscript) and isinstance(
            target.value, ast.Name
        ):
            names.add(target.value.id)
    return names


class TestLatestPlan(unittest.TestCase):
    def test_simt_stage_launches_declare_thread_limits(self):
        kernel_dir = ROOT / "op_kernel"
        flow = ast.parse((kernel_dir / "moonep_plan_flow.py").read_text())
        stages = ast.parse((kernel_dir / "moonep_plan_stages.py").read_text())
        launched = _launched_stage_names(flow)
        for stage in stages.body:
            if (
                not isinstance(stage, ast.FunctionDef)
                or stage.name not in launched
            ):
                continue
            for decorator in stage.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                options = {
                    kw.arg: ast.literal_eval(kw.value)
                    for kw in decorator.keywords
                }
                if options.get("mode") == "simt":
                    self.assertGreater(
                        options.get("max_threads", 0), 0, stage.name
                    )

    def test_large_ep_groups_and_repeated_routes(self):
        # R=65 exercises a padded exchange row; R=128 selects the GM planner.
        for r, e, k in ((65, 65, 1), (96, 192, 2), (128, 128, 1), (4, 4, 7)):
            case = [
                [[((src // 2 + j) % e) for j in range(k)] for _ in range(3)]
                for src in range(r)
            ]
            expected = golden(case, e)
            for rank in (0, r - 1):
                result = run(case, e, rank, 4, fast=True)
                self.assertEqual(result["status"], 0)
                self.assertEqual(result["cu"].tolist(), expected["cu"][rank])
                self.assertEqual(result["etc"].tolist(), expected["etc"])
                self.assertEqual(
                    result["out"].tolist(), expected["vtopk"][rank]
                )

    def test_global_count_can_exceed_int32(self):
        dem, top, b = arrays([[[0]], [[1]]], 2, 0)
        (
            rem,
            order,
            loads,
            _,
            etc,
            cu,
            flag,
            _,
            _,
            _,
            fixed,
            _,
            _,
            _,
            _,
            _,
            errors,
            hist,
        ) = b
        dem.data[:] = [2**30, 0, 0, 2**30]
        top.shape = (2**30,)
        legacy_stage(
            (dem, top, rem, order, loads, errors, hist, flag, etc, cu, fixed),
            0,
            1,
            0,
        )
        self.assertEqual(errors[0], 0)
        self.assertEqual(loads.tolist(), [2**30, 2**30])

    def check(self, case, e, workers):
        expected = golden(case, e)
        for rank in range(len(case)):
            actual = run(case, e, rank, workers)
            self.assertEqual(actual["status"], 0)
            self.assertEqual(actual["cu"].tolist(), expected["cu"][rank])
            self.assertEqual(actual["etc"].tolist(), expected["etc"])
            self.assertEqual(actual["out"].tolist(), expected["vtopk"][rank])
            self.assertEqual(
                actual["zero"].data, [0] * len(actual["out"].data)
            )
            rem, order, loads, home = reference_quotas(actual["dem"])
            self.assertEqual(actual["rem"].data, rem.data)
            self.assertEqual(actual["order"].data, order.data)
            self.assertEqual(actual["loads"].data, loads.data)
            epn = e // len(case)
            for d, experts in enumerate(expected["etc"]):
                homes = {v // epn for v in experts if v >= 0}
                self.assertLessEqual(len(homes), 1)
                if homes:
                    self.assertEqual(homes, {home[d]})

    def test_random_against_reference_quotas(self):
        rng = random.Random(20261102)
        for r in (1, 2, 3, 4, 8):
            for epn in (1, 2, 4):
                e = r * epn
                k = min(2, e)
                for _ in range(4):
                    case = [
                        [rng.sample(range(e), k) for _ in range(7)]
                        for _ in range(r)
                    ]
                    self.check(case, e, min(r, 4))

    def test_chunk_boundaries_and_idle_workers(self):
        for s in (1, 127, 128, 129, 257):
            for workers in (1, 2, 4, 8):
                self.check(
                    [
                        [
                            [((t * 2 + r) % 8), ((t * 2 + r + 1) % 8)]
                            for t in range(s)
                        ]
                        for r in range(4)
                    ],
                    8,
                    workers,
                )

    def test_hot_experts(self):
        for r, e in ((2, 4), (4, 4), (4, 8), (4, 12), (8, 16)):
            self.check(
                [[[0, 1] for _ in range(17)] for _ in range(r)], e, min(r, 8)
            )

    def test_prefix_against_reference(self):
        env = {
            "dtypes": types.SimpleNamespace(int32=int, int64=int),
            "range_constexpr": range,
            "simt": types.SimpleNamespace(l2cache_load=lambda x: x),
        }
        exec(
            (
                ROOT / "tests/assets/source_rank_prefix_reference.py"
            ).read_text(),
            env,
        )
        original = getattr(Array, "ptr", None)

        def ptr(array, index):
            return array[index]

        Array.ptr = ptr
        rng = random.Random(20261103)
        compared = 0
        try:
            for ranks, experts in ((2, 4), (3, 12), (4, 16), (8, 16)):
                for hot in (False, True):
                    width = 2 if hot else experts
                    case = [
                        [rng.sample(range(width), 2) for _ in range(17)]
                        for _ in range(ranks)
                    ]
                    compared += _pfx_case(self, env, case, experts, ranks)
        finally:
            if original is None:
                del Array.ptr
            else:
                Array.ptr = original
        self.assertGreater(compared, 0)

    def test_self_serve_extreme_traffic(self):
        case = [[[0] for _ in range(7)] for _ in range(4)]
        expected = golden(case, 4)
        for rank in range(4):
            actual = run(case, 4, rank, 4)
            self.assertEqual(actual["out"].data, expected["vtopk"][rank])
            self.assertTrue(
                all(vid // 2 == rank for vid in actual["out"].data)
            )

    def test_invalid_input(self):
        case = [[[0, 1], [0, 2]], [[1, 2], [2, 3]]]
        case[0][0][0] = 4
        self.assertNotEqual(run(case, 4, 0, 4)["status"], 0)
        case[0][0] = [1, 1]
        self.assertEqual(run(case, 4, 0, 4)["status"], 3)
        case[0][0] = [-1, 1]
        self.assertEqual(run(case, 4, 0, 4)["status"], 2)

    def test_shared_metadata_cache_line_ownership(self):
        original = Array.__setitem__
        writes = {}
        owner = [0]
        tracked = set()

        def record(array, indices, value):
            if id(array) in tracked:
                line = array.offset(indices) // 128
                writes.setdefault((id(array), line), set()).add(owner[0])
            original(array, indices, value)

        for experts in (4, 12, 16, 1024):
            case = [
                [
                    [
                        ((token * 2 + rank) % experts),
                        ((token * 2 + rank + 1) % experts),
                    ]
                    for token in range(129)
                ]
                for rank in range(4)
            ]
            dem, top, buffers = arrays(case, experts, 0)
            fields = bind_fields(buffers)
            H.get("_stage_zero")(
                dem,
                top,
                fields.get("rem"),
                fields.get("order"),
                fields.get("loads"),
                fields.get("errors"),
                2,
            )
            Array.__setitem__ = record
            try:
                _check_metadata_phases(
                    self, writes, tracked, owner, dem, top, fields, experts
                )
            finally:
                Array.__setitem__ = original

    def test_fixed_experts_do_not_consume_prefix_or_debug_state(self):
        # Poison stale workspace: balanced experts are all fixed-home. Neither
        # Prefix nor Assign may depend on tables left from a previous launch.
        case = [[[r * 2, r * 2 + 1] for _ in range(129)] for r in range(4)]
        dem, top, b = arrays(case, 8, 0)
        (
            rem,
            order,
            loads,
            jrep,
            etc,
            cu,
            overflow,
            counts,
            pcnt,
            dpre,
            fixed,
            orr,
            ore,
            state,
            out,
            zero,
            errors,
            hist,
        ) = b
        H["_stage_zero"](dem, top, rem, order, loads, errors, 2)
        for array in (pcnt, dpre, orr, ore, state):
            array.data[:] = [-987654] * len(array.data)
        for worker in range(4):
            H["_count_partition"](top, counts, out, zero, worker, 4, 8)
            call_prefix(
                (dem, counts, rem, order, pcnt, dpre, fixed, orr, ore),
                0,
                worker,
                4,
            )
        self.assertTrue(all(v >= 0 for v in fixed.data))
        for array in (pcnt, dpre, orr, ore):
            self.assertTrue(all(v == -987654 for v in array.data))
        for worker in range(4):
            call_assign(
                (top, pcnt, dpre, fixed, orr, ore, jrep, out),
                Array((4 * 8, 8)),
                0,
                worker,
                4,
            )
        self.assertEqual(out.tolist(), golden(case, 8)["vtopk"][0])
        self.assertTrue(all(v == -987654 for v in state.data))

    def test_e112_greedy_keeps_quotas_replica_order_and_mode(self):
        rng = random.Random(42)
        for hot in (4, 16, 28, 112):
            dem = Array((4, 112))
            dem.data[:] = [0] * len(dem.data)
            for r in range(4):
                for _ in range(256):
                    e = rng.randrange(hot)
                    dem[r, e] += 1

            def workspace():
                return [
                    Array((112, 8)),
                    Array((112, 8)),
                    Array((1, 8)),
                    Array((1,)),
                    Array((1,)),
                    Array((4,)),
                ]

            ref, actual = workspace(), workspace()
            H["_stage_zero_ub"](dem, *ref, 256, 0)
            H["_stage_zero_e112"](dem, *actual)
            for idx in (0, 1):
                self.assertEqual(
                    [[ref[idx][e, r] for r in range(4)] for e in range(112)],
                    [
                        [actual[idx][e, r] for r in range(4)]
                        for e in range(112)
                    ],
                )
            self.assertEqual(ref[2].data[:4], actual[2].data[:4])
            self.assertEqual(
                [b[0] for b in ref[3:]], [b[0] for b in actual[3:]]
            )

    def test_chunk_vid_exact_boundary_and_multiple_replica_segments(self):
        # Three full chunks. Expert 0 occurs 64 times in each, beginning
        # at quota position 7. The first chunk ends exactly at 71, the
        # second crosses two boundaries, and the third stays on one replica.
        experts, chunks = 112, 3
        top = Array((chunks * 256,))
        top.data = [0 if i % 4 == 0 else 32 for i in range(chunks * 256)]
        counts, pcnt = Array((chunks, experts)), Array((experts, chunks))
        fixed, dpre = Array((experts,)), Array((experts,))
        order, ends = Array((experts, 5)), Array((experts, 5))
        replicas = Array((4, experts))
        fixed.data[:] = [0] * experts
        fixed[0], fixed[1], fixed[32], dpre[0] = -1, -1, 60, 7
        for c in range(chunks):
            counts[c, 0], counts[c, 1], pcnt[0, c] = 64, 0, 64 * c
        replicas[1, 0], replicas[2, 0], replicas[3, 0] = 1, 2, 3
        cases = [
            (
                [(0, 71), (2, 75), (3, 99), (1, 199)],
                [0] * 64 + [142] * 4 + [199] * 24 + [85] * 100,
            ),
            (
                [(0, 71), (2, 71), (3, 99), (1, 199)],
                [0] * 64 + [199] * 28 + [85] * 100,
            ),
        ]
        for segments, expected in cases:
            with self.subTest(segments=segments):
                for seg, (rank, end) in enumerate(segments + [(-1, 199)]):
                    order[0, seg], ends[0, seg] = rank, end
                out = Array(top.shape)
                for worker in range(4):
                    call_chunk(
                        (
                            top,
                            counts,
                            pcnt,
                            dpre,
                            fixed,
                            order,
                            ends,
                            replicas,
                            out,
                        ),
                        Array((4, 256)),
                        worker,
                        4,
                    )
                self.assertEqual(out.data[::4], expected)
                self.assertTrue(
                    all(out[i] == 60 for i in range(len(top.data)) if i % 4)
                )

    def test_multiple_split_experts_in_one_chunk(self):
        top, out = Array((256,)), Array((256,))
        top.data[:] = [i % 4 for i in range(256)]
        counts, pcnt = Array((1, 112)), Array((112, 1))
        dpre, fixed = Array((112,)), Array((112,))
        order, ends, replicas = (
            Array((112, 5)),
            Array((112, 5)),
            Array((4, 112)),
        )
        fixed.data[:] = list(range(112))
        for e in range(3):
            fixed[e], dpre[e], counts[0, e], pcnt[e, 0] = -1, 0, 64, 0
            # The empty first replica also exercises duplicate cumulative ends.
            for seg, limit in enumerate((9, 9, 45, 64, 64)):
                order[e, seg], ends[e, seg] = min(seg, 3), limit
            for rank in range(4):
                replicas[rank, e] = e
        call_chunk(
            (top, counts, pcnt, dpre, fixed, order, ends, replicas, out),
            Array((4, 256)),
            0,
            1,
        )
        for i, e in enumerate(top.data):
            pos = i // 4
            expected = (
                e if e == 3 or pos < 9 else (140 if pos < 45 else 196) + e
            )
            self.assertEqual(out[i], expected)

    def test_wide_prefix_split_and_migrated_slots(self):
        ranks, experts, chunks = 4, 112, 512
        dem, rem, order = (
            Array((ranks, experts)),
            Array((experts, ranks)),
            Array((experts, ranks)),
        )
        counts, pcnt = Array((chunks, experts)), Array((experts, chunks))
        fixed, dpre = Array((experts,)), Array((experts,))
        ord_rank, ord_end = (
            Array((experts, ranks + 1)),
            Array((experts, ranks + 1)),
        )
        for a in (dem, rem, order):
            a.data[:] = [0] * len(a.data)
        for e in range(experts):
            order[e, e // 28] = 1
        # Three splits exercise both warps and the next iteration of warp 0.
        for e in (0, 1, 64):
            home = e // 28
            dst = (home + 1) % ranks
            rem[e, home], rem[e, dst], order[e, dst] = 3, 7, 2
            for c in range(chunks):
                counts[c, e] = (c * 11 + e) % 17
        # Expert 0 occupies registered replica slot 0 on rank 1. Expert 2
        # occupies slot 2 after experts 0 and 1, despite its zero home quota.
        rem[2, 1], order[2, 1] = 9, 2
        order[4, 1] = (
            2  # This registered but empty replica still consumes a slot.
        )
        rem[5, 1], order[5, 1] = 11, 2
        for worker in reversed(range(32)):
            call_prefix(
                (
                    dem, counts, rem, order, pcnt, dpre, fixed, ord_rank,
                    ord_end,
                ),
                0, worker, 32,
            )
        self.assertEqual(fixed[2], 1 * 56 + 28 + 2)
        self.assertEqual(fixed[5], 1 * 56 + 28 + 4)
        self.assertIs(pcnt.data[2 * chunks], UNWRITTEN)
        for e in (0, 1, 64):
            self.assertEqual(fixed[e], -1)
            expected = 0
            for c in range(chunks):
                self.assertEqual(pcnt[e, c], expected)
                expected += counts[c, e]

    def test_parallel_validation_error_precedence_and_tail(self):
        for token in (0, 63, 64, 127, 128):
            case = [[[0, 1] for _ in range(129)] for _ in range(2)]
            case[0][token] = [-1, 1]
            self.assertEqual(run(case, 4, 0, 4)["status"], 2)
            case[0][128] = [1, 1]
            self.assertEqual(run(case, 4, 0, 4)["status"], 3)

    def test_trusted_matches_strict_and_independent_golden(self):
        rng = random.Random(20261110)
        shapes = ((1, 1), (1, 8), (2, 4), (4, 4), (4, 12), (4, 16), (4, 112))
        for ranks, experts in shapes:
            choices = min(4, experts)
            for tokens in (1, 17, 129, 257):
                for hot in (False, True):
                    case = _trusted_case(
                        rng, ranks, experts, tokens, choices, hot
                    )
                    _check_trusted(self, case, experts, ranks)

    def test_home_fast_path_does_not_read_count_workspace(self):
        # Array raises on any unwritten read. All intermediate count/prefix
        # tables stay unwritten on this fixed-home path.
        case = [[[r * 2, r * 2 + 1] for _ in range(129)] for r in range(4)]
        for rank in range(4):
            actual = run(case, 8, rank, 4, fast=True)
            self.assertEqual(
                actual["out"].tolist(), golden(case, 8)["vtopk"][rank]
            )

    def test_home_output_cache_line_ownership(self):
        original = Array.__setitem__
        stub = H["pl"].simt
        old_idx, old_dim = stub.linear_thread_idx, stub.block_dim
        tid = [0]
        owner = [0]
        writes = {}
        tracked = [None]

        def record(array, index, value):
            if array is tracked[0]:
                writes.setdefault(array.offset(index) // 128, set()).add(
                    owner[0]
                )
            original(array, index, value)

        try:

            def linear_thread_idx():
                return tid[0]

            stub.linear_thread_idx = linear_thread_idx

            def block_dim():
                return types.SimpleNamespace(x=128)

            stub.block_dim = block_dim
            Array.__setitem__ = record
            for tokens in (129, 513, 4097):
                case = [
                    [[rank * 4 + token % 4] for token in range(tokens)]
                    for rank in range(4)
                ]
                expected = golden(case, 16).get("vtopk")[2]
                for workers in (1, 4, 8, 32, 56):
                    top = Array((tokens,))
                    top.data[:] = [row[0] for row in case[2]]
                    out = Array((tokens,))
                    tracked[0] = out
                    writes.clear()
                    _home_lanes(top, out, owner, tid, workers)
                    self.assertEqual(out.data, expected)
                    self.assertTrue(
                        all(len(owners) == 1 for owners in writes.values())
                    )
        finally:
            Array.__setitem__ = original
            stub.linear_thread_idx, stub.block_dim = old_idx, old_dim

    def test_all_three_trusted_dispatch_modes(self):
        cases = [
            (
                8,
                [[[r * 2, r * 2 + 1] for _ in range(17)] for r in range(4)],
                0,
            ),
            (16, [[[0, 1, 2, 3] for _ in range(17)] for _ in range(4)], 2),
            (4, [[[0] for _ in range(7)] for _ in range(4)], 1),
        ]
        for e, case, mode in cases:
            expected = golden(case, e)
            for rank in range(4):
                actual = run(case, e, rank, 4, fast=True)
                self.assertEqual(actual["fast_mode"], mode)
                self.assertEqual(actual["cu"].tolist(), expected["cu"][rank])
                self.assertEqual(actual["etc"].tolist(), expected["etc"])
                self.assertEqual(
                    actual["out"].tolist(), expected["vtopk"][rank]
                )

    def test_eight_rank_224_expert_semantics(self):
        rng = random.Random(224)
        for hot in (False, True):
            case = [
                [
                    (list(range(16)) if hot else rng.sample(range(224), 16))
                    for _ in range(7)
                ]
                for _ in range(8)
            ]
            expected = golden(case, 224)
            for rank in range(8):
                actual = run(case, 224, rank, 8, fast=True)
                self.assertEqual(actual["cu"].tolist(), expected["cu"][rank])
                self.assertEqual(actual["etc"].tolist(), expected["etc"])
                self.assertEqual(
                    actual["out"].tolist(), expected["vtopk"][rank]
                )

    def test_tables_four_lane_groups_and_reused_outputs(self):
        # Independent scalar reference. Reuse output arrays across
        # changed inputs;
        # this checks overwrite semantics only, not device cache/concurrency.
        for ranks in (4, 8):
            for epn in (1, 32, 64, 128):
                for replicas in (True, False, True):
                    _run_table_case(self, ranks, epn, replicas)

    def test_four_lane_status_has_one_writer(self):
        ranks = 8
        epn = 32
        e = ranks * epn
        rem, order = Array((e, ranks)), Array((e, ranks))
        rem.data[:] = [0] * len(rem.data)
        order.data[:] = [0] * len(order.data)
        jrep, etc, cu, status = (
            Array((ranks, e)),
            Array((ranks, epn)),
            Array((2 * epn,)),
            Array((ranks,)),
        )
        original = Array.__setitem__
        writes = []

        def record(array, index, value):
            if array is status:
                writes.append((index, H["pl"].simt.linear_thread_idx()))
            original(array, index, value)

        Array.__setitem__ = record
        try:
            for worker in range(3):
                H["_tables_partition"](
                    rem, order, jrep, etc, cu, status, 0, worker, 3
                )
        finally:
            Array.__setitem__ = original
        self.assertEqual(writes, [(rank, 0) for rank in range(ranks)])

    def test_four_lane_modes_strict_and_trusted_golden(self):
        for ranks in (4, 8):
            for kind in (0, 1, 2):
                experts, case, mode = _mode_case(ranks, kind)
                _check_mode(self, case, experts, ranks, mode)

    def test_device_padding(self):
        for e in (1, 3, 4, 8, 12):
            src = Array((e,))
            src.data = list(range(e))
            pad = Array((1, (e + 7) // 8 * 8))
            H["_pad_tpe"](src, pad)
            self.assertEqual(
                pad.data, list(range(e)) + [0] * (pad.shape[1] - e)
            )

    def test_count_padding_keeps_logical_expert_domain(self):
        # Boundary layouts and values in physical padding must never widen E.
        for tokens, stride in (
            (1, 16),
            (256, 16),
            (257, 128),
            (4096, 128),
            (4097, 16),
        ):
            for name in ("_count_partition", "_count_partition_trusted"):
                _count_padding_one(self, name, tokens, stride)

    def test_trusted_count_large_experts_and_tile_reuse(self):
        for e in (112, 224, 1024):
            top = Array((1025,))
            top.data = [0 if i % 3 else (i * 31) % e for i in range(1025)]
            counts = Array((5, e))
            for worker in range(2):
                H["_count_partition_trusted"](
                    top, counts, Array((1, e)), worker, 2, e
                )
            for c in range(5):
                routes = top.data[256 * c:256 * (c + 1)]
                self.assertEqual(
                    counts.data[c * e:(c + 1) * e],
                    [routes.count(x) for x in range(e)],
                )


if __name__ == "__main__":
    unittest.main()
