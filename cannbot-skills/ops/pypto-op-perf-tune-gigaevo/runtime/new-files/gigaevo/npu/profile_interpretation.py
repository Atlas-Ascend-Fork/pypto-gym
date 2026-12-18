# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Adapt the PyPTO perf-tune analysis harness to parameter-only evolution.

Load the user's installed skill scripts, preserving their measurements and
rules. Filter fake trace work and compute balance separately for each engine.
No candidate values or candidate sequence are chosen by this module.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any

from gigaevo.npu.parameter_bindings import bind_leaf, source_parameter_bindings
from gigaevo.npu.parameter_effects import partition_observations, source_constraints
from gigaevo.npu.parameter_mutation import parameter_values
from gigaevo.npu.profile_context import (
    idle_before_tasks,
    thread_names,
    timeline_activity,
)
from gigaevo.npu.profile_regions import build_source_regions

_FILES = {
    "cores": "tune-swimlane/scripts/analyze_core_usage.py",
    "swimlane": "tune-swimlane/scripts/analyze_swimlane.py",
    "mapping": "tune-swimlane/scripts/leafhash_to_code.py",
    "perf": "perf-analyzer/scripts/analyze_perf.py",
    "catalog": "shared/optimization_catalog.md",
    "tiles": "tune-swimlane/references/tileshape-deep-tuning.md",
    "coverage": "tune-swimlane/references/core-usage-load-balancing.md",
}

_OPTIONAL_FILES = {"dependencies": "tune-swimlane/scripts/analyze_aiv_dep_chains.py"}


def skill_manifest(skill_dir: Path) -> dict[str, str]:
    """The digest of every analysis file of the installed skill that an interpretation reads.
    """
    names = list(_FILES.values())
    names += [path for path in _OPTIONAL_FILES.values() if (skill_dir / path).is_file()]
    return {name: hashlib.sha256((skill_dir / name).read_bytes()).hexdigest() for name in names}


def _load(skill_dir: Path, name: str):
    path = skill_dir / (_FILES.get(name) or _OPTIONAL_FILES[name])
    key = "_pypto_native_" + name + hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load PyPTO analysis script: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def interpretation_rules(skill_dir: Path) -> tuple[str, list[str]]:
    catalog = (skill_dir / _FILES["catalog"]).read_text()
    chunks = re.split(r"(?m)(?=^### \[[FSI]-\d+\])", catalog)
    # F-8 is the native loop-unroll lever; do not mislabel it as S-10 scheduling.
    rules = [
        chunk.strip()
        for chunk in chunks
        if re.match(r"### \[(?:S-\d+|F-8|F-10)\]", chunk)
    ]
    sections = [re.match(r"### \[([FSI]-\d+)\]", rule)[1] for rule in rules]
    text = "# PyPTO perf-tune source rules\n\n" + "\n\n".join(rules)
    for name in ("tiles", "coverage"):
        text += (
            f"\n\n# Source: {_FILES[name]}\n\n" + (skill_dir / _FILES[name]).read_text()
        )
    return text, sections


def _capture_path(path: str, root: Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError(
            "Interpretation capture is absent or outside the artifact directory"
        )
    return resolved


def _real_events(events: list[dict]) -> list[dict]:
    """The metadata events and the tasks of the real engines; nothing else is looked at.
    """
    names = {}
    for event in events:
        if event.get("ph") == "M" and event.get("name") == "thread_name":
            names[event["tid"]] = event.get("args", {}).get("name", "")
    real = []
    for event in events:
        if event.get("ph") == "M" or _is_engine_task(event, names):
            real.append(event)
    return real


def _is_engine_task(event: dict, names: dict) -> bool:
    """A task with a duration, on a Cube or a Vector thread, that is not marked fake.
    """
    if event.get("ph") != "X" or event.get("dur", 0) <= 0:
        return False
    on_engine = names.get(event.get("tid"), "").startswith(("AIC", "AIV"))
    return on_engine and "fake" not in event.get("name", "").lower()


def _fingerprint(report: dict, source: str, manifest: dict, builtin_bindings_v11: bool) -> str:
    """What a saved interpretation is bound to: the adapters, the switch, the capture and the candidate source.
    """
    adapter_files = (
        "profile_interpretation.py",
        "profile_context.py",
        "parameter_bindings.py",
        "parameter_effects.py",
        "profile_regions.py",
        "profile_builtin_bindings.py",
        "profile_metrics.py",
    )
    adapter_hash = hashlib.sha256(
        b"".join(Path(__file__).with_name(name).read_bytes() for name in adapter_files)
    ).hexdigest()
    return hashlib.sha256(
        json.dumps(
            {
                "adapter_version": 2,
                "adapter_sha256": adapter_hash,
                "builtin_bindings_v11": builtin_bindings_v11,
                "builtin_adapter_sha256": adapter_hash,
                "report": report,
                "source": source,
                "skill": manifest,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def _trace_view(trace: Path) -> SimpleNamespace:
    """One capture read for interpretation.

    ``events`` are the real ones (see ``_real_events``), ``names`` each thread's name, ``tasks`` the timed
    events, ``origin`` the first task's start, and ``idle_before`` how long before each task its thread was idle.
    """
    data = json.loads(trace.read_text())
    events = _real_events(data["traceEvents"])
    tasks = [event for event in events if event.get("ph") == "X"]
    origin = min((event["ts"] for event in tasks), default=0)
    return SimpleNamespace(
        events=events,
        names=thread_names(events),
        tasks=tasks,
        origin=origin,
        idle_before=idle_before_tasks(tasks, origin),
    )


def _mean(values: list) -> float:
    """The arithmetic mean; 0 for an empty list.
    """
    return sum(values) / len(values) if values else 0


def _load_balance(times: list) -> float:
    """How evenly work is spread over the engines of one kind: 100 for a single engine, else 100 less the
    relative spread of their working times.
    """
    if len(times) <= 1:
        return 100
    mean = _mean(times)
    if mean <= 0:
        return 0
    spread = _mean([(time - mean) ** 2 for time in times])
    return (1 - spread**0.5 / mean) * 100


def _leaf_of(event: dict) -> str | None:
    """The leaf hash an event's hint names, or None; ``"0"`` is no leaf.
    """
    hint = event.get("args", {}).get("event-hint", "")
    leaf = re.search(r"leafHash:(\d+)", hint)
    return leaf[1] if leaf else None


def _hash_orders(events: list, swimlane) -> dict:
    """Per leaf, the first hash-order hint its tasks carry, parsed by the swimlane script's own reader.
    """
    orders = {}
    for event in events:
        if event.get("ph") != "X":
            continue
        leaf = _leaf_of(event)
        hint = event.get("args", {}).get("hashOrder-hint", "")
        if leaf in (None, "0") or not hint or leaf in orders:
            continue
        orders[leaf] = swimlane.parse_hashorder_hint(hint)
    return orders


def _engine_summary(index: int, engine: str, view, engine_cores: list, hardware) -> dict:
    """One engine kind of one kernel: how many cores it used, how busy and how balanced they were.
    """
    engine_tasks = [event for event in view.tasks if view.names[event["tid"]].startswith(engine)]
    summary = {
        "evidence_id": f"k{index}.{engine}",
        "hardware_core_count": hardware,
        "observed_core_count": len({event["tid"] for event in engine_tasks}),
        "mean_busy_pct": _mean([core.core_utilization for core in engine_cores])
        if engine_cores
        else None,
        "mean_schedule_bubble_pct": _mean([core.bubble_rate for core in engine_cores])
        if engine_cores
        else None,
        "load_balance_pct": _load_balance([core.aicore_time for core in engine_cores])
        if engine_cores
        else None,
        "summed_schedule_wait_core_us": sum(core.wait_schedule_time for core in engine_cores),
        "summed_predecessor_wait_core_us": sum(
            core.wait_predecessor_time for core in engine_cores
        ),
    }
    summary.update(timeline_activity(engine_tasks, hardware))
    summary.update(
        task_count=len(engine_tasks),
        used_core_count=summary["observed_core_count"],
        end_offset_us=max(
            (event["ts"] + event["dur"] - view.origin for event in engine_tasks),
            default=0,
        ),
    )
    return summary


def _leaf_row(
    index: int,
    engine: str,
    view,
    leaf: str,
    rows: list,
    core_count: int,
    info: dict,
    hardware,
    mapped: dict,
    hash_order: dict,
) -> dict:
    """One leaf's record: how often and how long it ran, on how many cores, when, and where it is in the source.
    """
    durations = sorted(event["dur"] for event in rows)
    idle = [view.idle_before[id(event)] for event in rows]
    start = min(event["ts"] for event in rows)
    end = max(event["ts"] + event["dur"] for event in rows)
    return {
        "evidence_id": f"k{index}.{engine}.{leaf}",
        "leaf_hash": leaf,
        "engine": engine,
        "name": mapped.get("name", ""),
        "task_count": info["cnt"],
        "used_core_count": core_count,
        "hardware_core_count": hardware,
        "coverage_pct": core_count / hardware * 100 if hardware else None,
        "coverage_status": ("FULL" if core_count >= hardware else "NOT FULL")
        if hardware
        else "UNKNOWN",
        "mean_task_us": info["total_dur"] / info["cnt"],
        "p95_task_us": durations[round(0.95 * (len(durations) - 1))],
        "max_task_us": durations[-1],
        "summed_core_work_us": info["total_dur"],
        "mean_idle_before_us": sum(idle) / len(rows),
        "observed_idle_before_core_us": sum(idle),
        "start_offset_us": start - view.origin,
        "end_offset_us": end - view.origin,
        "elapsed_span_us": end - start,
        "source_lines": mapped.get("file_lines", {}),
        "operations": mapped.get("core_ops", [])[:40],
        "hash_order": hash_order,
        **timeline_activity(rows, hardware),
    }


def _leaf_rows(index: int, engine: str, view, core_reader, mapping: dict, hash_orders: dict, hardware) -> list:
    """Every leaf of one engine kind in one kernel, each as ``_leaf_row`` gives it.
    """
    subset = []
    for event in view.events:
        if event.get("ph") == "M" or view.names[event["tid"]].startswith(engine):
            subset.append(event)
    _, leaf_cores, leaf_info = core_reader.parse_swimlane(subset)
    grouped = defaultdict(list)
    for event in subset:
        leaf = _leaf_of(event) if event.get("ph") == "X" else None
        if leaf and leaf != "0":
            grouped[leaf].append(event)
    rows = []
    for leaf, info in leaf_info.items():
        rows.append(
            _leaf_row(
                index,
                engine,
                view,
                leaf,
                grouped[leaf],
                len(leaf_cores[leaf]),
                info,
                hardware,
                mapping.get(leaf, {}),
                hash_orders.get(leaf, {}),
            )
        )
    return rows


def _attach_sources(entry: dict, result: dict, source: str, builtin_bindings_v11: bool) -> None:
    """Sort the leaves by the work they did, then give each its parameters and source constraints.
    """
    entry["leaves"].sort(key=lambda leaf: -leaf["summed_core_work_us"])
    constraints = result["source_constraints"]
    for leaf in entry["leaves"]:
        leaf.update(bind_leaf(leaf, result["parameter_bindings"]))
        if builtin_bindings_v11:
            _associate_softmax_builtin_v11(leaf, source)
        leaf["source_constraints"] = [
            row for row in constraints if row["line"] in leaf["source_line_numbers"]
        ]


def _timeline_windows(leaves: list) -> list:
    """The completion windows of the leaves, latest first.
    """
    windows = []
    for leaf in leaves:
        windows.append(
            {
                "evidence_id": leaf["evidence_id"],
                "start_offset_us": leaf["start_offset_us"],
                "end_offset_us": leaf["end_offset_us"],
                "elapsed_span_us": leaf["elapsed_span_us"],
                "task_count": leaf["task_count"],
                "mean_task_us": leaf["mean_task_us"],
            }
        )
    return sorted(windows, key=lambda row: -row["end_offset_us"])


def _kernel_entry(
    index: int,
    kernel: dict,
    pypto: dict,
    native: dict,
    artifact_dir: Path,
    result: dict,
    source: str,
    *,
    builtin_bindings_v11: bool,
) -> dict:
    """One profiled kernel: its two engine kinds, their leaves, its timeline windows and its source regions.
    """
    trace = _capture_path(kernel["swimlane"], artifact_dir)
    view = _trace_view(trace)
    mapping = native["mapping"].load_program_info(trace.parent / "program.json")
    hash_orders = _hash_orders(view.events, native["swimlane"])
    cores = native["perf"].parse_bubble_analysis(str(trace.parent / "bubble_analysis.log"))
    entry = {"kernel_index": index, "trace": str(trace.relative_to(artifact_dir)), "leaves": [], "engines": {}}
    for engine, hardware_key in (("AIC", "cube_core_num"), ("AIV", "vector_core_num")):
        engine_cores = [core for core in cores if core.core_name.startswith(engine)]
        hardware = pypto.get("hardware", {}).get(hardware_key)
        hardware = hardware if isinstance(hardware, int) and hardware > 0 else None
        entry["engines"][engine] = _engine_summary(index, engine, view, engine_cores, hardware)
        entry["leaves"] += _leaf_rows(
            index, engine, view, native["cores"], mapping, hash_orders, hardware
        )
    _attach_sources(entry, result, source, builtin_bindings_v11)
    entry["timeline_windows"] = _timeline_windows(entry["leaves"])
    entry["timeline_note"] = (
        "Completion windows, not a dependency critical path; inspect graph handoffs and topology."
    )
    entry["regions"] = build_source_regions(entry, result["parameters"])
    return entry


def _parameter_impact(result: dict) -> dict:
    """For each parameter, sorted, the leaves it touches, by evidence id.
    """
    impact = {name: set() for name in result["parameters"]}
    for kernel in result["kernels"]:
        for leaf in kernel["leaves"]:
            touched = set(impact).intersection(leaf["affected_parameters"])
            impact.update({name: impact[name] | {leaf["evidence_id"]} for name in touched})
    return {name: sorted(ids) for name, ids in impact.items()}


def _interpretation_skeleton(
    fingerprint: str,
    manifest: dict,
    rule_ids: list,
    skill_dir: Path,
    *,
    builtin_bindings_v11: bool,
    source: str,
) -> dict:
    """The interpretation before any kernel is read into it.
    """
    return {
        "schema_version": 2,
        "fingerprint": fingerprint,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "skill_manifest": manifest,
        "rule_ids": rule_ids,
        "skill_directory": str(skill_dir),
        "builtin_bindings_v11": builtin_bindings_v11,
        "parameters": parameter_values(source),
        "parameter_bindings": source_parameter_bindings(source),
        "kernels": [],
        "source_constraints": source_constraints(source),
        "interpretation_notes": [
            "FULL/NOT FULL describes observed core coverage, not simultaneous utilization.",
            "summed_core_work_us is parallel work, not device latency or critical-path time.",
            "Bubble percentages use native perf-analyzer formulas; balance is computed per engine.",
            "No hardware counts inferred from trace coverage when properties are unavailable.",
            "Only existing parameter edits are eligible; structural catalog entries stay inapplicable.",
        ],
    }


def _associate_softmax_builtin_v11(leaf: dict, source: str) -> None:
    """Attach separately labeled lexical inference without editing native lines.
    """
    operator_paths = sorted(
        {
            str(Path(path).resolve())
            for path in leaf.get("source_lines", {})
            if Path(path).name == "operator.py"
        }
    )
    if not operator_paths:
        return
    if len(operator_paths) == 1:
        from gigaevo.npu.profile_builtin_bindings import infer_softmax_builtin_binding

        operator = Path(operator_paths[0])
        inferred = infer_softmax_builtin_binding(
            source, operator.parent / "__init__.py", operator, leaf
        )
    else:
        inferred = {
            "status": "unavailable",
            "reason": "multiple_operator_source_paths",
            "association": None,
        }
    leaf["builtin_lexical_association"] = inferred
    if inferred["status"] == "inferred":
        active = inferred["association"]["active_parameters"]
        leaf["inferred_affected_parameters"] = active
        leaf["affected_parameters"].update(active)
        leaf["binding_note"] += (
            " Additional affected parameters are an inferred builtin lexical association; "
            "source_lines remain compiler-exported library locations, not candidate provenance."
        )


def build_interpretation(
    report: dict,
    source: str,
    artifact_dir: Path,
    skill_dir: Path,
    *,
    builtin_bindings_v11: bool = False,
) -> dict[str, Any]:
    """Interpret a completed capture of ``source`` with the installed skill's analysis scripts; a saved
    interpretation of the same fingerprint is returned as it was.
    """
    manifest = skill_manifest(skill_dir)
    rules, rule_ids = interpretation_rules(skill_dir)
    fingerprint = _fingerprint(report, source, manifest, builtin_bindings_v11)
    output = artifact_dir / "pypto_interpretation.json"
    if output.is_file():
        saved = json.loads(output.read_text())
        if saved.get("fingerprint") == fingerprint:
            return saved
    result = _interpretation_skeleton(
        fingerprint, manifest, rule_ids, skill_dir, builtin_bindings_v11=builtin_bindings_v11, source=source
    )
    native = {name: _load(skill_dir, name) for name in ("cores", "swimlane", "mapping", "perf")}
    pypto = report.get("runners", {}).get("pypto", {})
    for index, kernel in enumerate(pypto.get("kernels", [])):
        if kernel.get("swimlane"):
            result["kernels"].append(
                _kernel_entry(
                    index, kernel, pypto, native, artifact_dir, result, source,
                    builtin_bindings_v11=builtin_bindings_v11,
                )
            )
            result["interpretation_notes"].append(
                "Observed idle before a task is a timeline gap, not an attribution to scheduling "
                "versus dependency waiting."
            )
    result["parameter_impact"] = _parameter_impact(result)
    if not result["kernels"]:
        raise ValueError(
            "Native interpretation requires a completed PyPTO swimlane capture"
        )
    result["partition_observations"] = partition_observations(
        result, result["source_constraints"]
    )
    result = json.loads(
        json.dumps(result)
    )  # Canonical JSON types also match cached reports.
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (artifact_dir / "pypto_interpretation_rules.md").write_text(rules)
    return result
