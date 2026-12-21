# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-stage wall time of one candidate attempt (the stage breakdown of a search).

Boundaries come from the ``[config-search step]`` markers emitted by the measurement adapter and
from modification times of compiler and profiler files under the attempt's ``output/`` directory.
Missing boundaries (failed, fast-measured or timed-out attempts) are skipped so their time folds
into the next available boundary.
"""

from __future__ import annotations

__all__ = ["STAGES", "collect_stage_times", "output_marks", "stage_durations", "step_wall_times"]

import json
import re
from pathlib import Path

_STEP_WALL_RE = re.compile(r"\[config-search step\]\s*(.+?)\s+t=[\d.]+s\s+wall=([\d.]+)")
STAGE_FILE = "stage_times.json"
# (stage, source of the boundary that ends it, key in that source)
STAGES: tuple[tuple[str, str, str], ...] = (
    ("startup_imports", "step", "make inputs"),
    ("make_inputs", "step", "golden warmup"),
    ("golden_warmup", "step", "kernel call"),
    ("frontend_passes", "mark", "program_json"),
    ("codegen_kernel_compile", "mark", "kernel_objects"),
    ("device_run", "mark", "prof_data"),
    ("swimlane_merge", "mark", "swimlane"),
    ("return_to_python", "step", "precision check"),
    ("precision_check", "step", "perf-analyzer"),
    ("perf_analyzer", "mark", "metrics"),
    ("teardown", "end", ""),
)


def step_wall_times(stdout: str) -> dict[str, float]:
    """Return epoch time of each step marker in worker stdout, keyed by marker text."""
    return {name: float(wall) for name, wall in _STEP_WALL_RE.findall(stdout or "")}


def _latest(paths) -> float | None:
    """Return newest modification time among ``paths``, or None when empty."""
    times = []
    for path in paths:
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            continue
    return max(times) if times else None


def output_marks(workdir: Path) -> dict[str, float]:
    """Return modification times of compiler and profiler artifacts in ``workdir``."""
    groups = {
        "program_json": "output/*/program.json",
        "kernel_objects": "output/*/kernel_ai*/*",
        "prof_data": "output/*/tilefwk_L1_prof_data.json",
        "swimlane": "output/*/merged_swimlane.json",
        "metrics": "metrics.json",
    }
    marks = {}
    for name, pattern in groups.items():
        latest = _latest(workdir.glob(pattern))
        if latest is not None:
            marks[name] = latest
    return marks


def _step_time(steps: dict[str, float], prefix: str) -> float | None:
    """Return epoch time of the first step marker starting with ``prefix``."""
    for name, wall in steps.items():
        if name.startswith(prefix):
            return wall
    return None


def stage_durations(start: float, end: float, steps: dict[str, float], marks: dict[str, float]) -> dict[str, float]:
    """Return seconds spent in each reached stage between ``start`` and ``end``."""
    out: dict[str, float] = {}
    prev = start
    for stage, source, key in STAGES:
        if source == "step":
            at = _step_time(steps, key)
        elif source == "mark":
            at = marks.get(key)
        else:
            at = end
        if at is None or at < prev:
            continue
        out[stage] = round(min(at, end) - prev, 3)
        prev = min(at, end)
    out["total"] = round(end - start, 3)
    return out


def collect_stage_times(workdir: Path, start: float, end: float, stdout: str) -> dict[str, float]:
    """Return stage durations of the attempt in ``workdir`` and persist ``stage_times.json``."""
    stages = stage_durations(start, end, step_wall_times(stdout), output_marks(workdir))
    try:
        (workdir / STAGE_FILE).write_text(json.dumps(stages), encoding="utf-8")
    except OSError:
        pass
    return stages
