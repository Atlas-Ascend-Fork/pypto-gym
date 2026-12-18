# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Measured timeline activity and compact, loss-aware interpreter views.

No parameter values or search directions are selected here. Full reports remain
the validation authority and are accessible through read-only artifact tools.
"""

from __future__ import annotations

from collections import defaultdict
import json


def thread_names(events: list) -> dict:
    """Each trace thread's name, by thread id, from the trace's ``thread_name`` metadata events.
    """
    names = {}
    for event in events:
        if event.get("ph") == "M" and event.get("name") == "thread_name":
            names[event["tid"]] = event.get("args", {}).get("name", "")
    return names


def engine_tasks(events: list, names: dict) -> list:
    """The real engine tasks of a trace: the timed events, with a duration, on Cube or Vector threads, that are
    no 'fake' placeholders.
    """
    tasks = []
    for event in events:
        if event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        on_engine = names.get(event.get("tid"), "").startswith(("AIC", "AIV"))
        if on_engine and "fake" not in event.get("name", "").lower():
            tasks.append(event)
    return tasks


def idle_before_tasks(tasks: list, origin) -> dict:
    """For each task (by identity), how long its thread stood idle before the task began; a task that
    overlaps the one before it on its thread has no idle time.
    """
    lane_end, idle_before = {}, {}
    for event in sorted(tasks, key=lambda row: row["ts"]):
        previous = lane_end.get(event["tid"], origin)
        idle_before[id(event)] = max(0, event["ts"] - previous)
        lane_end[event["tid"]] = max(previous, event["ts"] + event["dur"])
    return idle_before


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def timeline_activity(tasks: list[dict], hardware_core_count: int | None) -> dict:
    """Union intervals per lane to avoid counting overlapping tasks twice.

    These are trace occupancy measurements, not instruction utilization, wait
    attribution, or a dependency critical path. The window is first task start
    through last task end for the supplied leaf/engine, not production latency.
    """
    lanes = defaultdict(list)
    for event in tasks:
        if event.get("dur", 0) > 0:
            lanes[event["tid"]].append((event["ts"], event["ts"] + event["dur"]))
    intervals = [interval for rows in lanes.values() for interval in _union(rows)]
    if not intervals:
        return {}
    span = max(end for _, end in intervals) - min(start for start, _ in intervals)
    work = sum(end - start for start, end in intervals)
    union = sum(end - start for start, end in _union(intervals))
    changes = defaultdict(int)
    for start, end in intervals:
        changes[start] += 1
        changes[end] -= 1
    active = peak = 0
    for time in sorted(changes):
        active += changes[time]
        peak = max(peak, active)
    return {
        "active_core_us": work,
        "any_core_active_us": union,
        "activity_window_us": span,
        "mean_active_cores": work / span if span else 0,
        "peak_active_cores": peak,
        "lane_capacity_busy_pct": 100 * work / (span * hardware_core_count)
        if span and hardware_core_count
        else None,
        "activity_note": "Adapter interval unions over this record's first-to-last task window. "
        "Lane occupancy, not instruction utilization or attributed scheduling/dependency delay.",
    }


def compact_interpretation(report: dict) -> dict:
    """Keep every scalar binding and scope ID; reference shared geometry once.
    """
    view = json.loads(json.dumps(report))
    view.pop("skill_manifest", None)
    for kernel in view.get("kernels", []):
        kernel.pop("timeline_windows", None)  # Same leaf scalars already present.
        leaves = kernel.get("leaves", [])
        kernel["inspection_order"] = {
            "late_completion": [
                r["evidence_id"]
                for r in sorted(leaves, key=lambda r: -r["end_offset_us"])
            ],
            "serial_task_duration": [
                r["evidence_id"]
                for r in sorted(leaves, key=lambda r: -r["max_task_us"])
            ],
            "parallel_core_work": [
                r["evidence_id"]
                for r in sorted(leaves, key=lambda r: -r["summed_core_work_us"])
            ],
            "note": "Independent views, not bottleneck verdicts. Inspect graph dependencies and all affected scopes.",
        }
        for leaf in leaves:
            leaf.pop("source_constraints", None)
            leaf.pop("source_lines", None)
            leaf.pop("hash_order", None)
            leaf["geometry_lines"] = leaf.get("source_line_numbers", [])
        for region in kernel.get("regions", []):
            region.pop("note", None)
    for row in view.get("partition_observations", []):
        row.pop("note", None)
    view["context_view"] = (
        "v7: full scalar measurements and scope IDs, shared source geometry once; raw report is authoritative"
    )
    return view


CONTEXT_PROMPT = """
Context v7: the adapter reports interval-union activity for every leaf and engine.
Compare coverage, mean_active_cores, lane_capacity_busy_pct, task-duration tails,
late completion and source geometry together. A record's activity window is its
own first-to-last task window. These windows overlap; do not sum busy percentages
or infer an attributed wait cause, hardware counter utilization or critical path.
Before choosing a tile direction, compare the plausible benefit AND cost of both
larger and smaller values against this evidence. State why your chosen direction
is more credible; the harness prescribes neither values nor direction. Long tasks
can contain repeated source chunks; full coverage does not prove smaller tiles
will help. Shorter tasks can regress overall completion if task count grows.
Failed experiments update the hypothesis: distinguish a falsified direction from
an entire parameter being unusable. No untested direction needs advance proof,
but every chosen edit needs a concrete observation and a prospective timing test.
The compact view retains all exact scalar evidence. Shared source_constraints
contain geometry once, keyed by source lines. Query the raw graph, swimlane,
query_profile_evidence and query_parameter_effect for missing details. Valid
abstention is allowed; do not invent facts to fill a candidate budget.
"""
