# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Small, evidence-oriented summaries of Ascend and PyPTO profiler artifacts.

The PyPTO fields are selected from the controlled profiling study in
``pypto-profiler/PYPTO_PROFILE_INSIGHTS.md``.  A missing artifact stays missing in
the summary; zero is reserved for an observed zero.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import csv
import json
import math
from pathlib import Path
import re
from typing import Any

from gigaevo.npu.profile_context import engine_tasks, thread_names


def _number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _span(events: list[dict[str, Any]]) -> float:
    return max(e["ts"] + e["dur"] for e in events) - min(e["ts"] for e in events)


def _task_id(event: dict[str, Any]) -> int | None:
    match = re.search(r"TaskId:(\d+)", event.get("args", {}).get("event-hint", ""))
    return int(match.group(1)) if match else None


def _leaf_hash(event: dict[str, Any]) -> str:
    match = re.search(r"leafHash:(\d+)", event.get("args", {}).get("event-hint", ""))
    return match.group(1) if match else "unknown"


def _topology(path: Path) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    successors: dict[int, list[int]] = {}
    predecessors: dict[int, list[int]] = defaultdict(list)
    if not path.exists():
        return successors, predecessors
    with path.open(newline="", encoding="utf-8") as stream:
        next(csv.reader(stream), None)
        for row in csv.reader(stream):
            if len(row) < 11:
                continue
            try:
                task = int(row[1])
                count = int(row[10])
                children = [int(value) for value in row[11:11 + count] if value]
            except ValueError:
                continue
            successors[task] = children
            for child in children:
                predecessors[child].append(task)
    return successors, predecessors


def _critical_work(
    successors: dict[int, list[int]],
    predecessors: dict[int, list[int]],
    durations: dict[int, float],
) -> tuple[float, int]:
    nodes = set(successors) | set(predecessors)
    indegree = {node: len(predecessors.get(node, [])) for node in nodes}
    work = {node: durations.get(node, 0.0) for node in nodes}
    depth = {node: 1 for node in nodes}
    queue = deque(node for node in nodes if indegree[node] == 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in successors.get(node, []):
            if child not in indegree:
                continue
            work[child] = max(work[child], work[node] + durations.get(child, 0.0))
            depth[child] = max(depth[child], depth[node] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(nodes):
        raise ValueError("PyPTO task topology contains a cycle")
    return max(work.values(), default=0.0), max(depth.values(), default=0)


def _opcodes(functions: list) -> Counter:
    """How often each opcode occurs over the operations of all the functions; an absent one is "unknown".
    """
    counts = Counter()
    for function in functions:
        for operation in function.get("operations", []):
            counts[operation.get("opcode", "unknown")] += 1
    return counts


def _is_copy(opcode: str) -> bool:
    """Whether an opcode copies a tensor between leaves: a COPY, or a move out of L1.
    """
    return "COPY" in opcode or opcode.startswith("L1_TO_")


def _is_sync(opcode: str) -> bool:
    """Whether an opcode synchronizes: a SYNC, or a barrier.
    """
    return "SYNC" in opcode or opcode.startswith("BAR.")


def _program_counts(functions: list) -> dict[str, int]:
    """How many of a program's operations copy between leaves, and how many synchronize.
    """
    opcodes = _opcodes(functions)
    return {
        "program_copy_op_count": sum(count for opcode, count in opcodes.items() if _is_copy(opcode)),
        "program_sync_op_count": sum(count for opcode, count in opcodes.items() if _is_sync(opcode)),
    }


def _tensor_shapes(function: dict) -> dict:
    """The shape of each tensor a function lists, by its magic.
    """
    return {
        tensor.get("magic"): tensor.get("shape")
        for tensor in function.get("tensors", [])
        if isinstance(tensor, dict)
    }


def _uses_cube(operation: dict) -> bool:
    """Whether an operation runs on a Cube engine: by its attribute, or by the subgraph core it names.
    """
    if (operation.get("op_attr") or {}).get("IS_CUBE") is True:
        return True
    return str(operation.get("mixSubgraphCore", "")).startswith("AIC")


def _origin(operations: list, index: int, tensor) -> dict:
    """The latest operation before ``index`` whose outputs hold ``tensor``; ``{}`` when there is none, or when
    no tensor is named.
    """
    if tensor is None:
        return {}
    for prior in reversed(operations[:index]):
        if tensor in prior.get("ooperands", []):
            return prior
    return {}


def _copied_out(operation: dict, operations: list, index: int, leaf: dict, shapes: dict) -> list:
    """A record for each tensor a COPY_OUT writes: the tensor, its shape, and the operation and line its input
    came from.
    """
    copied = operation.get("ioperands") or []
    source_tensor = copied[0] if copied else None
    records = []
    for tensor_id in operation.get("ooperands", []):
        origin = _origin(operations, index, source_tensor)
        records.append(
            {
                **leaf,
                "tensor_id": tensor_id,
                "shape": shapes.get(tensor_id),
                "producer_opcode": origin.get("opcode"),
                "source_line": origin.get("line"),
            }
        )
    return records


def _handoffs(functions: list) -> tuple[dict, dict]:
    """For each leaf root and tensor: the records of the leaves that copy it out, and the leaves that copy it in.

    COPY_OUT/COPY_IN pairs are evidence of a materialized leaf boundary, not proof that forcing a merge is
    legal or that the copies reached GM.
    """
    producers: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    consumers: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for function in functions:
        name = function.get("rawname", "")
        if "_leaf" not in name:
            continue
        operations = function.get("operations", [])
        leaf = {"name": name, "hash": str(function.get("hash", ""))}
        leaf["vector_only"] = not any(_uses_cube(operation) for operation in operations)
        _note_handoffs(operations, leaf, _tensor_shapes(function), producers, consumers, name.rsplit("_leaf", 1)[0])
    return producers, consumers


def _note_handoffs(operations, leaf, shapes, producers, consumers, root) -> None:
    """Records the tensors one leaf's operations copy out and copy in, by leaf root and tensor.
    """
    for index, operation in enumerate(operations):
        if operation.get("opcode") == "COPY_OUT":
            for record in _copied_out(operation, operations, index, leaf, shapes):
                producers[(root, record["tensor_id"])].append(record)
        elif operation.get("opcode") == "COPY_IN":
            for tensor_id in operation.get("ioperands", []):
                consumers[(root, tensor_id)].append(leaf)


def _exchanges(producers: dict, consumers: dict) -> list:
    """Every producer record and consumer leaf that share a copied tensor.
    """
    pairs = []
    for key, upstream in producers.items():
        for producer in upstream:
            for consumer in consumers.get(key, []):
                pairs.append((producer, consumer))
    return pairs


def _intermediate(producer: dict) -> dict:
    """What was copied between two leaves: the tensor, its shape, and the operation and line it came from.
    """
    return {field: producer[field] for field in ("tensor_id", "shape", "producer_opcode", "source_line")}


def _leaf_boundaries(producers: dict, consumers: dict) -> list[dict[str, Any]]:
    """The materialized boundaries between leaves, at most twelve: for each pair of leaves that exchange a
    copied tensor, the copies between them (the first eight).
    """
    by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for producer, consumer in _exchanges(producers, consumers):
        if producer["hash"] == consumer["hash"]:
            continue
        pair = by_pair.setdefault(
            (producer["hash"], consumer["hash"]),
            {
                "producer_leaf": producer["name"],
                "producer_hash": producer["hash"],
                "consumer_leaf": consumer["name"],
                "consumer_hash": consumer["hash"],
                "vector_only": producer["vector_only"] and consumer["vector_only"],
                "intermediates": [],
            },
        )
        pair["intermediates"].append(_intermediate(producer))
    boundaries = sorted(by_pair.values(), key=lambda pair: -len(pair["intermediates"]))[:12]
    for boundary in boundaries:
        boundary["intermediate_count"] = len(boundary["intermediates"])
        boundary["intermediates"] = boundary["intermediates"][:8]
    return boundaries


def summarize_program_graph(path: Path) -> dict[str, Any]:
    """Map compiler leaf handoffs back to the values and source lines that create them.
    """
    if not path.exists():
        return {}
    functions = json.loads(path.read_text(encoding="utf-8")).get("functions", [])
    names = {str(function.get("hash")): function.get("rawname", "") for function in functions}
    producers, consumers = _handoffs(functions)
    return {
        "metrics": _program_counts(functions),
        "leaf_names": names,
        "leaf_boundaries": _leaf_boundaries(producers, consumers),
        "program_artifact": str(path),
    }


def _program_ops(
    path: Path,
) -> tuple[dict[str, int], dict[str, str], list[dict[str, Any]]]:
    graph = summarize_program_graph(path)
    return (
        graph.get("metrics", {}),
        graph.get("leaf_names", {}),
        graph.get("leaf_boundaries", []),
    )


def _predecessor_wait(path: Path) -> float | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.finditer(
        r"^\[(?P<core>[^]]+)\] Execute task num:\d+\n(?P<body>.*?)(?=^\[|\Z)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    waits = []
    for block in blocks:
        if not block.group("core").startswith(("AIC", "AIV")):
            continue
        match = re.search(
            r"^\s*Wait Predecessor Time:\s*([0-9.eE+-]+)",
            block.group("body"),
            re.MULTILINE,
        )
        if match:
            waits.append(float(match.group(1)))
    return sum(waits) if waits else None


def _swimlane_excerpt(
    tasks: list[dict[str, Any]],
    names: dict[Any, str],
    aic_core_count: int,
    aiv_core_count: int,
    bins: int = 12,
) -> dict[str, Any]:
    """A bounded lane timeline for the idea LLM; retain the full trace on disk.
    """
    start = min(event["ts"] for event in tasks)
    span = _span(tasks)
    width = span / bins
    busy = {"aic": [0.0] * bins, "aiv": [0.0] * bins}
    starts = [0] * bins
    for event in tasks:
        on_aic = names[event["tid"]].startswith("AIC")
        lane_busy = busy["aic"] if on_aic else busy["aiv"]
        first = min(bins - 1, max(0, int((event["ts"] - start) / width)))
        last = min(bins - 1, max(0, int((event["ts"] + event["dur"] - start) / width)))
        starts[first] += 1
        for index in range(first, last + 1):
            left = start + index * width
            overlap = max(
                0.0,
                min(event["ts"] + event["dur"], left + width) - max(event["ts"], left),
            )
            lane_busy[index] += overlap
    core_count = {"aic": aic_core_count, "aiv": aiv_core_count}
    timeline = [
        {
            "offset_us": round(index * width, 3),
            "aic_busy_core_fraction": round(
                busy["aic"][index] / (width * core_count["aic"]), 3
            )
            if core_count["aic"]
            else 0.0,
            "aiv_busy_core_fraction": round(
                busy["aiv"][index] / (width * core_count["aiv"]), 3
            )
            if core_count["aiv"]
            else 0.0,
            "task_starts": starts[index],
        }
        for index in range(bins)
    ]
    slowest = sorted(tasks, key=lambda event: event["dur"], reverse=True)[:4]
    return {
        "time_bin_width_us": round(width, 3),
        "timeline": timeline,
        "slowest_tasks": [
            {
                "lane": names[event["tid"]],
                "offset_us": round(event["ts"] - start, 3),
                "duration_us": round(event["dur"], 3),
                "leaf_hash": _leaf_hash(event),
            }
            for event in slowest
        ],
    }


def _timing(tasks: list, names: dict) -> dict[str, Any]:
    """The span of a kernel's tasks, how many there are on each engine and on how many cores, and the longest.
    """
    aic = [event for event in tasks if names[event["tid"]].startswith("AIC")]
    aiv = [event for event in tasks if names[event["tid"]].startswith("AIV")]
    return {
        "device_span_us": _span(tasks),
        "aic_task_count": len(aic),
        "aiv_task_count": len(aiv),
        "aic_core_count": len({event["tid"] for event in aic}),
        "aiv_core_count": len({event["tid"] for event in aiv}),
        "task_duration_max_us": max(event["dur"] for event in tasks),
    }


def _start_wave_count(tasks: list) -> int:
    """How many waves a kernel's tasks start in: a start opens a new wave when it follows the previous one by
    more than a quarter of a microsecond.
    """
    starts = sorted(event["ts"] for event in tasks)
    return 1 + sum(current - previous > 0.25 for previous, current in zip(starts, starts[1:]))


def _p95_duration(tasks: list) -> float:
    """The 95th percentile of the tasks' durations.
    """
    durations = sorted(event["dur"] for event in tasks)
    return durations[round(0.95 * (len(durations) - 1))]


def _describe_topology(directory: Path, tasks: list, result: dict) -> None:
    """Add what the captured task topology says: the critical work and the depth, or that the topology is cyclic.

    Dynamic loops can reuse task IDs in the captured topology. A cyclic one keeps the observed timing and task
    metrics without inventing a path.
    """
    successors, predecessors = _topology(directory / "dyn_topo.txt")
    by_id = {_task_id(event): event["dur"] for event in tasks if _task_id(event) is not None}
    if not successors:
        return
    try:
        critical, depth = _critical_work(successors, predecessors, by_id)
    except ValueError:
        result["dag_topology_status"] = "cyclic"
        return
    result["dag_critical_work_us"] = critical
    result["dag_depth_tasks"] = depth


def _describe_leaves(program: Path, tasks: list, result: dict) -> None:
    """Add what the program's graph says: its counts, the task counts of each leaf boundary, and the leaves with
    the most core work.
    """
    ops, leaf_names, leaf_boundaries = _program_ops(program)
    result.update(ops)
    work = Counter()
    task_counts = Counter()
    for event in tasks:
        work[_leaf_hash(event)] += event["dur"]
        task_counts[_leaf_hash(event)] += 1
    for boundary in leaf_boundaries:
        boundary["producer_task_count"] = task_counts[boundary["producer_hash"]]
        boundary["consumer_task_count"] = task_counts[boundary["consumer_hash"]]
    if leaf_boundaries:
        result["leaf_boundaries"] = leaf_boundaries
    result["top_leaves"] = [
        {
            "leaf_hash": leaf,
            "name": leaf_names.get(leaf, ""),
            "core_work_us": round(value, 3),
        }
        for leaf, value in work.most_common(5)
    ]


def summarize_pypto(swimlane: Path) -> dict[str, Any]:
    """Summarize one kernel invocation; never confuse per-core tasks with launches.
    """
    events = json.loads(swimlane.read_text(encoding="utf-8"))["traceEvents"]
    names = thread_names(events)
    tasks = engine_tasks(events, names)
    if not tasks:
        raise ValueError(f"no AIC/AIV tasks in {swimlane}")
    result = _timing(tasks, names)
    result["swimlane_excerpt"] = _swimlane_excerpt(
        tasks, names, result["aic_core_count"], result["aiv_core_count"]
    )
    result["start_wave_count"] = _start_wave_count(tasks)
    result["task_duration_p95_us"] = _p95_duration(tasks)
    _describe_topology(swimlane.parent, tasks, result)
    wait = _predecessor_wait(swimlane.parent / "bubble_analysis.log")
    if wait is not None:
        result["bubble_wait_predecessor_core_us"] = wait
    _describe_leaves(swimlane.parent / "program.json", tasks, result)
    result["swimlane"] = str(swimlane)
    return result


def summarize_pypto_dir(directory: Path) -> dict[str, Any]:
    paths = sorted(directory.glob("**/merged_swimlane.json"))
    if not paths:
        raise FileNotFoundError(f"no merged_swimlane.json under {directory}")
    kernels = [summarize_pypto(path) for path in paths]
    additive = (
        "device_span_us",
        "aic_task_count",
        "aiv_task_count",
        "start_wave_count",
        "dag_critical_work_us",
        "bubble_wait_predecessor_core_us",
        "program_copy_op_count",
        "program_sync_op_count",
    )
    metrics = {
        key: round(sum(kernel[key] for kernel in kernels if key in kernel), 3)
        for key in additive
        if any(key in kernel for kernel in kernels)
    }
    return {
        "status": "completed",
        "source": "pypto",
        "kernel_count": len(kernels),
        "metrics": metrics,
        "kernels": kernels,
    }


def _is_compute(core: str, aic: float | None, aiv: float | None) -> bool:
    """Whether a profiler row is a compute kernel, and not an AI_CPU scheduler or control row: it has time on
    an engine, or it names a compute core.
    """
    if (aic or 0) > 0 or (aiv or 0) > 0:
        return True
    return core in ("AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV")


def _pipe_counters(row: dict) -> dict:
    """The pipe counters of a row: its ``aic_`` and ``aiv_`` columns that hold numbers.

    The CANN pipe-counter names and units are kept as they are. In particular, MIX_AIC cube_utilization can
    include scalar framework activity; aic_mac_time and aiv_vec/scalar ratios are separate observations.
    """
    counters = {}
    for key, text in row.items():
        if key and key.startswith(("aic_", "aiv_")):
            value = _number(text)
            if value is not None:
                counters[key] = value
    return counters


def _compute_rows(path: Path) -> list[dict]:
    """The compute kernels a kernel_details.csv lists, one record each.
    """
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    compute = []
    for row in rows:
        core = row.get("Accelerator Core", "").upper()
        aic = _number(row.get("aicore_time(us)"))
        aiv = _number(row.get("aiv_time(us)"))
        if not _is_compute(core, aic, aiv):
            continue  # AI_CPU scheduler/control rows are not compute kernels.
        duration = _number(row.get("Duration(us)"))
        if duration is None or duration <= 0:
            continue
        compute.append(
            {
                "name": row.get("Name", ""),
                "type": row.get("Type", ""),
                "core": core,
                "duration_us": duration,
                "aicore_time_us": aic,
                "aiv_time_us": aiv,
                # Newer CANN releases export "Block Num"; older ones use "Block Dim".
                "block_dim": _number(row.get("Block Num", row.get("Block Dim"))),
                "cube_utilization_pct": _number(row.get("cube_utilization(%)")),
                "pipe_counters": _pipe_counters(row),
            }
        )
    return compute


def _active_times(compute: list) -> dict[str, Any]:
    """How long the kernels ran: in all, on Cube and on Vector (``None`` where a kernel states no time).
    """
    return {
        "compute_kernel_count": len(compute),
        "device_active_time_us": round(sum(row["duration_us"] for row in compute), 3),
        "aicore_time_us": round(sum(row["aicore_time_us"] for row in compute), 3)
        if all(row["aicore_time_us"] is not None for row in compute)
        else None,
        "aiv_time_us": round(sum(row["aiv_time_us"] for row in compute), 3)
        if all(row["aiv_time_us"] is not None for row in compute)
        else None,
    }


def _weighted_cube_utilization(compute: list) -> float | None:
    """The Cube utilization of the kernels that state one, weighted by their duration; ``None`` if none does.
    """
    cube = [
        (row["duration_us"], row["cube_utilization_pct"])
        for row in compute
        if row["cube_utilization_pct"] is not None
    ]
    if not cube:
        return None
    return round(
        sum(duration * value for duration, value in cube)
        / sum(duration for duration, _ in cube),
        3,
    )


def summarize_cann(directory: Path) -> dict[str, Any]:
    """Summarize the kernels of one profiling run, read from the last kernel_details.csv it wrote.
    """
    paths = sorted(directory.glob("**/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
    if not paths:
        raise FileNotFoundError(f"no kernel_details.csv under {directory}")
    path = paths[-1]
    compute = _compute_rows(path)
    if not compute:
        raise ValueError(f"no NPU compute kernels in {path}")
    metrics = _active_times(compute)
    weighted = _weighted_cube_utilization(compute)
    if weighted is not None:
        metrics["duration_weighted_cube_utilization_pct"] = weighted
    return {
        "status": "completed",
        "source": "cann",
        "kernel_details": str(path),
        "metrics": metrics,
        "top_kernels": sorted(
            compute, key=lambda row: row["duration_us"], reverse=True
        )[:8],
    }
