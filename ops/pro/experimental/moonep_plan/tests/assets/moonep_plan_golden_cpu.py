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
"""Independent CPU mathematical reference; Python standard library only.

Allocate expert quotas with dictionaries, then enumerate source tasks
explicitly.
This deliberately does not implement chunk counting/prefix/segment-state
tables.
"""


def _require_shape(topk_all, num_experts):
    ranks = len(topk_all)
    if ranks < 1 or num_experts < ranks or num_experts % ranks:
        raise ValueError("invalid R/E")
    tokens = len(topk_all[0])
    choices = len(topk_all[0][0]) if tokens else 0
    if not tokens or not choices:
        raise ValueError("S and K must be positive")
    return ranks, tokens, choices


def _record_lane(tasks, expert, num_experts, src, token, lane):
    if not 0 <= expert < num_experts:
        raise ValueError("expert out of bounds")
    tasks[expert].append((src, token, lane))


def _collect_rank(tasks, rows, src, tokens, choices, num_experts):
    if len(rows) != tokens:
        raise ValueError("S differs across ranks")
    for token, experts in enumerate(rows):
        if len(experts) != choices:
            raise ValueError("K differs")
        for lane, expert in enumerate(experts):
            _record_lane(tasks, expert, num_experts, src, token, lane)


def _collect_tasks(topk_all, num_experts, tokens, choices):
    tasks = [[] for _ in range(num_experts)]
    for src, rows in enumerate(topk_all):
        _collect_rank(tasks, rows, src, tokens, choices, num_experts)
    return tasks


def _move_quota(copies, quotas, loads, expert, src, dst, amount):
    if dst not in copies[expert]:
        copies[expert].append(dst)
    quotas[expert, src] -= amount
    quotas[expert, dst] = quotas.get((expert, dst), 0) + amount
    loads[src] -= amount
    loads[dst] += amount


def _drain_source(copies, quotas, loads, src, dst, needed, epn):
    for _ in range(epn):
        if not needed:
            break
        home = range(src * epn, (src + 1) * epn)
        expert = max(
            home, key=lambda item: (quotas.get((item, src), 0), -item)
        )
        amount = min(needed, quotas.get((expert, src), 0))
        if amount:
            _move_quota(copies, quotas, loads, expert, src, dst, amount)
            needed -= amount
    return needed


def _rebalance(copies, quotas, loads, ranks, epn, cap):
    for _ in range(ranks):
        if max(loads) <= cap:
            break
        src = max(range(ranks), key=lambda item: (loads[item], -item))
        dst = min(range(ranks), key=lambda item: (loads[item], item))
        needed = _drain_source(
            copies, quotas, loads, src, dst, cap - loads[dst], epn
        )
        if needed:
            raise AssertionError("single-home source exhausted")
    if loads != [cap] * ranks:
        raise AssertionError("unbalanced placement")


def _render_etc(copies, ranks, epn, num_experts):
    etc = []
    for dst in range(ranks):
        experts = [
            expert
            for expert in range(num_experts)
            if dst in copies[expert][1:]
        ]
        if len(experts) > epn:
            raise RuntimeError("replica slot overflow")
        etc.append(experts + [-1] * (epn - len(experts)))
    return etc


def _write_tasks(out, chosen, dst, slot, epn):
    for src, token, lane in chosen:
        out[src][token][lane] = dst * 2 * epn + slot


def _place_expert(out, sizes, tasks, copies, quotas, etc, expert, ranks, epn):
    preference = copies[expert] + [
        src for src in range(ranks) if src not in copies[expert]
    ]
    source_order = {src: index for index, src in enumerate(preference)}
    tasks[expert].sort(
        key=lambda item: (source_order[item[0]], item[1], item[2])
    )
    cursor = 0
    for instance, dst in enumerate(copies[expert]):
        slot = expert % epn if instance == 0 else epn + etc[dst].index(expert)
        amount = quotas[expert, dst]
        _write_tasks(
            out, tasks[expert][cursor:cursor + amount], dst, slot, epn
        )
        cursor += amount
        sizes[dst][slot] += amount
    if cursor != len(tasks[expert]):
        raise AssertionError("missing task")


def _cumulative(sizes):
    rows = []
    for row in sizes:
        acc = 0
        ends = []
        for count in row:
            acc += count
            ends.append(acc)
        rows.append(ends)
    return rows


def _home_load(tasks, num_experts, epn, dst):
    return sum(
        len(tasks[expert])
        for expert in range(num_experts)
        if expert // epn == dst
    )


def golden(topk_all, num_experts):
    ranks, tokens, choices = _require_shape(topk_all, num_experts)
    tasks = _collect_tasks(topk_all, num_experts, tokens, choices)
    epn = num_experts // ranks
    cap = tokens * choices
    copies = {expert: [expert // epn] for expert in range(num_experts)}
    quotas = {
        (expert, expert // epn): len(tasks[expert])
        for expert in range(num_experts)
    }
    loads = [_home_load(tasks, num_experts, epn, dst) for dst in range(ranks)]
    _rebalance(copies, quotas, loads, ranks, epn, cap)
    etc = _render_etc(copies, ranks, epn, num_experts)
    out = [[[None] * choices for _ in range(tokens)] for _ in range(ranks)]
    sizes = [[0] * (2 * epn) for _ in range(ranks)]
    for expert in range(num_experts):
        _place_expert(
            out, sizes, tasks, copies, quotas, etc, expert, ranks, epn
        )
    flat = [[value for row in rank for value in row] for rank in out]
    return {
        "vtopk": flat,
        "cu": _cumulative(sizes),
        "etc": etc,
        "loads": loads,
    }
