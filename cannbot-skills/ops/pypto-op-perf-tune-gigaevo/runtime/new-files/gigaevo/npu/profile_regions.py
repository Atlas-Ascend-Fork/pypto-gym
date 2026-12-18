# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Conservative source-region observations across compiled leaf compositions.

Regions are source provenance groups, not critical paths or causal attribution.
Never sum parallel durations into elapsed time. Unknown/extra provenance prevents
matching; source annotations can propagate, so even exact matches are diagnostic.
"""

from __future__ import annotations


def _collected(leaves: list[dict], key: str) -> list:
    """The values of a list field over every leaf, each value once, sorted.
    """
    values = set()
    for leaf in leaves:
        values.update(leaf.get(key, []))
    return sorted(values)


def _edge(leaves: list[dict], metric: str, choose) -> int | float | None:
    """The earliest or the latest ``metric`` over the leaves, when every leaf has a number for it.
    """
    values = [leaf.get(metric) for leaf in leaves]
    if not values or not all(isinstance(value, (int, float)) for value in values):
        return None
    return choose(values)


def summarize_region(leaves: list[dict], evidence_id: str) -> dict:
    result = {
        "evidence_id": evidence_id,
        "record_kind": "source_region",
        "source_operation_ids": _collected(leaves, "source_operation_ids"),
        "member_leaf_ids": sorted(leaf["evidence_id"] for leaf in leaves),
        "engines": sorted({leaf["engine"] for leaf in leaves}),
        "source_loop_names": _collected(leaves, "source_loop_names"),
        "task_count": sum(leaf["task_count"] for leaf in leaves),
        "provenance_complete": bool(leaves)
        and all(leaf.get("source_operation_ids") for leaf in leaves),
        "note": (
            "Source-associated region; count sums compiled executions, not invariant "
            "logical jobs. Windows include overlap/waits and are not a critical path."
        ),
    }
    start = _edge(leaves, "start_offset_us", min)
    end = _edge(leaves, "end_offset_us", max)
    if start is not None and end is not None:
        result.update(
            start_offset_us=start, end_offset_us=end, elapsed_span_us=end - start
        )
    if leaves and all(
        isinstance(leaf.get("summed_core_work_us"), (int, float)) for leaf in leaves
    ):
        result["summed_core_work_us"] = sum(
            leaf["summed_core_work_us"] for leaf in leaves
        )
        result["mean_task_us"] = (
            result["summed_core_work_us"] / result["task_count"]
            if result["task_count"]
            else 0
        )
    return result


def build_source_regions(kernel: dict, parameters: dict) -> list[dict]:
    regions = []
    for name in sorted(parameters):
        members = [
            leaf
            for leaf in kernel["leaves"]
            if name in leaf.get("affected_parameters", {})
        ]
        if members:
            region = summarize_region(
                members, f"k{kernel.get('kernel_index', 0)}.region.{name}"
            )
            region["parameter"] = name
            regions.append(region)
    return regions
