# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Read-only tools for an LLM inspecting one Ascend profile capture.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from gigaevo.npu.parameter_bindings import bind_leaf, source_parameter_bindings
from gigaevo.npu.profile_context import engine_tasks, idle_before_tasks, thread_names
from gigaevo.npu.profile_metrics import _leaf_hash, summarize_program_graph

_MAX_READ_BYTES = 16000

_MAX_TRACE_BYTES = 512 * 1024 * 1024

_FILE_PRIORITY = (
    "pypto_interpretation.json",
    "pypto_interpretation_rules.md",
    "merged_swimlane.json",
    "kernel_details.csv",
    "dyn_topo.txt",
    "bubble_analysis.log",
    "program.json",
    "summary.json",
    "profile_report.json",
)

_KEPT_FIELDS = frozenset({
    "engine",
    "leaf_hash",
    "record_kind",
    "source_loop_names",
    "affected_parameters",
    "inferred_affected_parameters",
    "builtin_lexical_association",
    "binding_note",
})

_TENSOR_FIELDS = ("magic", "rawtensor", "shape", "validshape", "offset", "mem_type")

_RAW_TENSOR_FIELDS = ("rawmagic", "rawshape", "symbol", "datatype")

_SWIMLANE_NOTES = {
    "core_count_note": (
        "used lanes are observed coverage, not theoretical "
        "hardware core counts or temporal utilization"
    ),
    "idle_note": (
        "Idle gaps before tasks do not distinguish scheduling delay from "
        "dependency wait; sums are parallel core-time, not device latency."
    ),
    "scope_note": (
        "Statistics cover the requested filters. evidence_ids identify full native "
        "records; subset statistics can differ from the full-report metrics."
    ),
}


def _tile_value_schema(depth=4):
    options = [{"type": "number"}, {"type": "boolean"}]
    if depth:
        options.append({"type": "array", "items": _tile_value_schema(depth - 1)})
    return {"anyOf": options}


def _argument(kind: str, description: str) -> dict[str, Any]:
    """A tool argument of scalar ``kind``, with the description the model reads.
    """
    return {"type": kind, "description": description}


def _tool(name: str, description: str, properties: dict, required=()) -> dict[str, Any]:
    """One entry of a chat request's ``tools``: a function whose arguments are all declared.
    """
    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = list(required)
    parameters["additionalProperties"] = False
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


PROFILE_TOOLS = [
    _tool(
        "query_profile_evidence",
        "Get native measured records with exact evidence IDs. Use current or a registered "
        "historical configuration ID; historical IDs are explicitly capture-qualified.",
        {
            "capture": _argument(
                "string", "current, or a configuration ID from registered_history_aliases"
            ),
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional exact record IDs to retrieve, unqualified within this capture",
            },
        },
    ),
    _tool(
        "list_profile_files",
        "List raw profiler files relative to the supplied profile directory, with sizes.",
        {},
    ),
    _tool(
        "read_profile_file",
        "Read a bounded byte range from any raw profiler text file. Use offsets for long files.",
        {
            "path": _argument("string", "Path relative to the profile directory"),
            "offset": _argument("integer", "Byte offset, starting at zero"),
            "limit": _argument("integer", "Maximum bytes, at most 16000"),
        },
        ("path",),
    ),
    _tool(
        "query_swimlane",
        "Filter raw merged_swimlane.json events by time window, lane, "
        "and leaf hash; return counts and longest matching events.",
        {
            "path": _argument("string", "Relative path to merged_swimlane.json"),
            "offset_us": _argument("number", "Window start relative to first task"),
            "window_us": _argument("number", "Window length, omit for full trace"),
            "lane": _argument("string", "AIC or AIV lane prefix, or one lane name"),
            "leaf_hash": _argument("string", "Optional leafHash from an event hint"),
            "limit": _argument("integer", "Number of longest matching events, at most 20"),
        },
        ("path",),
    ),
    _tool(
        "query_dependencies",
        "Use the native PyPTO dependency analyzer on dyn_topo.txt to summarize "
        "dynamic AIV handoffs. This is topology, not an exact timed critical path.",
        {
            "path": _argument("string", "Relative path ending in dyn_topo.txt"),
            "leaf_hash": _argument("string", "Optional producer or consumer leaf hash"),
        },
        ("path",),
    ),
    _tool(
        "query_parameter_effect",
        "Compute old/new source view and tile bounds for existing numeric parameter "
        "edits. These are static constraints, not observed task/core partitioning.",
        {
            "changes": {
                "type": "object",
                "additionalProperties": _tile_value_schema(),
                "description": "Existing parameter names mapped to proposed numeric values or numeric arrays",
            },
        },
        ("changes",),
    ),
    _tool(
        "query_program_graph",
        "Inspect raw PyPTO program.json for leaf-to-leaf "
        "COPY_OUT/COPY_IN handoffs, source lines, and operations.",
        {
            "path": _argument(
                "string", "Path relative to the profile directory, ending in program.json"
            ),
            "leaf_hash": _argument("string", "Optional leaf hash whose operations to inspect"),
        },
        ("path",),
    ),
]


def _record_row(record: dict, prefix: str) -> dict:
    """An interpretation record's numbers and names, its identifier made capture-qualified.
    """
    row = {}
    for key, value in record.items():
        if isinstance(value, (int, float)) or key in _KEPT_FIELDS:
            row[key] = value
    row["evidence_id"] = prefix + record["evidence_id"]
    return row


def _kernel_records(kernel: dict, evidence_ids: list[str] | None, prefix: str) -> list[dict]:
    """A kernel's leaf, engine and region records as rows, those not asked for left out.
    """
    records = []
    for record in [*kernel["leaves"], *kernel["engines"].values(), *kernel.get("regions", [])]:
        if evidence_ids is None or record["evidence_id"] in evidence_ids:
            records.append(_record_row(record, prefix))
    return records


def _leaf_evidence(kernel: dict, leaf_hash: str, engine: str) -> list[str]:
    """The evidence IDs of a kernel's leaves with the leaf hash, on the engine if one is named.
    """
    ids = []
    for leaf in kernel["leaves"]:
        if leaf.get("leaf_hash") == leaf_hash and (not engine or leaf.get("engine") == engine):
            ids.append(leaf["evidence_id"])
    return ids


def _listed(root: Path, prefix: str) -> list[dict[str, Any]]:
    """The plain files under ``root`` that stay inside it, each with its size.
    """
    listed = []
    for path in root.rglob("*"):
        plain = path.is_file() and not path.is_symlink()
        if plain and path.resolve().is_relative_to(root):
            listed.append({
                "path": prefix + str(path.relative_to(root)),
                "bytes": path.stat().st_size,
            })
    return listed


def _priority(item: dict) -> tuple[int, str]:
    """How ``list_profile_files`` orders its rows: the named files first, as named, then by path.
    """
    match = len(_FILE_PRIORITY)
    for index, name in enumerate(_FILE_PRIORITY):
        if item["path"].endswith(name):
            match = index
            break
    return match, item["path"]


def _searchable(candidate: Path, entry: Path, root: Path, glob: str) -> bool:
    """Whether a search covers ``candidate``: a plain file below ``entry``, inside ``root``, matching ``glob``.
    """
    if not candidate.is_file() or candidate.is_symlink():
        return False
    return candidate.resolve().is_relative_to(root) and candidate.relative_to(entry).match(glob)


def _searched_files(entry: Path, root: Path, glob: str) -> list[Path]:
    """The files a search covers: the entry itself if it is a file, else the plain files below it that match.
    """
    if entry.is_file():
        return [entry]
    found = []
    for candidate in entry.rglob("*"):
        if _searchable(candidate, entry, root, glob):
            found.append(candidate)
    return sorted(found)


def _position(path: str, entry: Path, file: Path, start_byte) -> tuple[str, int]:
    """How a search names one of its files, and where it starts reading that file.

    A single file is named as the search named it and is read from ``start_byte``; the files below a
    directory are named by their path below it and are read from the start.
    """
    if entry.is_file():
        return path, max(0, int(start_byte))
    return str(Path(path) / file.relative_to(entry)), 0


def _cut(matches: list, next_file: str, next_offset: int) -> dict:
    """A search's answer that stopped early; where to continue is part of it.
    """
    return {
        "matches": matches,
        "truncated": True,
        "next_file": next_file,
        "next_offset": next_offset,
    }


def _find_lines(data, needle, ignore_case, relative, offset, matches, maximum):
    """Adds to ``matches`` the lines of one chunk of ``relative`` that hold ``needle``.

    Returns None when the chunk was searched to its end, else the file and the byte offset a
    continuation starts at: the search's maximum number of matches was reached.
    """
    cursor = offset
    for index, raw in enumerate(data.splitlines(keepends=True), 1):
        text = raw.decode("utf-8", errors="replace")
        if needle in (text.casefold() if ignore_case else text):
            matches.append({
                "path": relative,
                "line": index if offset == 0 else None,
                "byte_offset": cursor,
                "text": text.rstrip()[:1000],
            })
            if len(matches) >= maximum:
                return relative, cursor + len(raw)
        cursor += len(raw)
    return None


def _in_window(tasks: list, names: dict, lane: str, leaf_hash: str, left: float, window_us) -> list:
    """The tasks of the lanes and the leaf that were asked for which lie in the time window.

    The window starts ``left`` microseconds after the first task and lasts ``window_us``; without a
    length it is open.
    """
    right = left + float(window_us) if window_us is not None else float("inf")
    selected = []
    for event in tasks:
        name = names[event["tid"]]
        hint = str(event.get("args", {}).get("event-hint", ""))
        if lane and not name.startswith(lane):
            continue
        if leaf_hash and f"leafHash:{leaf_hash}," not in hint:
            continue
        if event["ts"] + event["dur"] <= left or event["ts"] >= right:
            continue
        selected.append(event)
    return selected


def _by_leaf(selected: list, names: dict) -> dict:
    """The selected tasks grouped by engine kind and leaf hash.
    """
    by_leaf: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for event in selected:
        by_leaf[(names[event["tid"]].split("_", 1)[0], _leaf_hash(event))].append(event)
    return by_leaf


def _leaf_statistics(events: list, names: dict, idle_before: dict, origin: float) -> dict[str, Any]:
    """The statistics of the selected tasks of one leaf on one engine, as ``per_leaf`` reports them.

    Sums are parallel core-time. An idle gap before a task does not say whether scheduling delay or
    dependency wait caused it.
    """
    durations = sorted(event["dur"] for event in events)
    work = sum(durations)
    idle = sum(idle_before[id(event)] for event in events)
    return {
        "task_count": len(events),
        "used_core_count": len({event["tid"] for event in events}),
        "used_lanes": sorted({names[event["tid"]] for event in events}),
        "summed_core_work_us": round(work, 3),
        "mean_task_us": round(work / len(events), 3),
        "p95_task_us": durations[round(0.95 * (len(durations) - 1))],
        "max_task_us": durations[-1],
        "start_offset_us": min(event["ts"] for event in events) - origin,
        "end_offset_us": max(event["ts"] + event["dur"] for event in events) - origin,
        "mean_idle_before_us": idle / len(events),
        "observed_idle_before_core_us": idle,
    }


def _long_event(event: dict, names: dict, origin: float) -> dict[str, Any]:
    """One row of a swimlane query's ``longest_events``.
    """
    return {
        "lane": names[event["tid"]],
        "offset_us": round(event["ts"] - origin, 3),
        "duration_us": event["dur"],
        "name": event.get("name", ""),
        "hint": str(event.get("args", {}).get("event-hint", ""))[:300],
    }


def _leaf_function(functions: list, leaf_hash: str) -> dict | None:
    """The program's function a leaf hash names.
    """
    for function in functions:
        if str(function.get("hash")) == leaf_hash:
            return function
    return None


def _operation_row(op: dict) -> dict[str, Any]:
    """An operation of a program leaf as the search sees it.
    """
    return {
        "opcode": op.get("opcode"),
        "line": op.get("line"),
        "ioperands": op.get("ioperands", []),
        "ooperands": op.get("ooperands", []),
        "shape": op.get("op_attr", {}).get("op_attr_shape"),
        "tile": op.get("tile", {}),
    }


def _fields(records: list, keys: tuple) -> list[dict]:
    """Each record cut down to the keys of ``keys`` that it has.
    """
    rows = []
    for record in records:
        rows.append({key: record[key] for key in keys if key in record})
    return rows


def _source_lines(operations: list) -> dict[str, list]:
    """For each source file, the (line, opcode) pairs of the operations it places there.
    """
    placed = {}
    for op in operations:
        if isinstance(op.get("line"), int) and op.get("file"):
            placed.setdefault(str(op["file"]), []).append([op["line"], op.get("opcode", "")])
    return placed


def _associated_leaf(interpretation: dict, leaf_hash: str) -> dict | None:
    """The leaf that the interpretation describes with a builtin callsite association.

    The kernels are read in order and each matching leaf replaces the one before it.
    """
    found = None
    for kernel in interpretation.get("kernels", []):
        for leaf in kernel.get("leaves", []):
            if leaf.get("leaf_hash") == leaf_hash and leaf.get("builtin_lexical_association"):
                found = leaf
                break
    return found


class ProfileArtifactTools:
    def __init__(
        self, root: Path, historical_captures: dict[str, Path] | None = None
    ) -> None:
        self.root = root.resolve()
        self.historical_captures = {
            name: Path(path).resolve()
            for name, path in (historical_captures or {}).items()
        }
        if any(
            not name or "/" in name or name in {".", ".."}
            for name in self.historical_captures
        ):
            raise ValueError("Invalid historical capture alias")

    def query_profile_evidence(
        self, capture: str = "current", evidence_ids: list[str] | None = None
    ) -> dict:
        prefix = "" if capture == "current" else "history/" + capture + "/"
        report = json.loads(
            self._file(prefix + "pypto_interpretation.json").read_text()
        )
        records = []
        for kernel in report["kernels"]:
            records.extend(_kernel_records(kernel, evidence_ids, prefix))
        for record in report.get("supporting_evidence", []):
            if evidence_ids is None or record["evidence_id"] in evidence_ids:
                records.append(
                    {**record, "evidence_id": prefix + record["evidence_id"]}
                )
        return {
            "capture": capture,
            "fingerprint": report.get("fingerprint"),
            "records": records,
            "note": (
                "Historical facts support reasoning only. Future predictions "
                "and target-leaf evidence must use current capture IDs."
            ),
        }

    def list_profile_files(self) -> dict[str, Any]:
        files = _listed(self.root, "")
        historical_files = []
        for key, root in self.historical_captures.items():
            historical_files.extend(_listed(root, f"history/{key}/"))
        files.sort(key=_priority)
        historical_files.sort(key=_priority)
        return {
            "profile_directory": str(self.root),
            "files": files[:120],
            "historical_files": historical_files[:120],
            "registered_history_aliases": sorted(self.historical_captures),
            "truncated": len(files) > 120 or len(historical_files) > 120,
        }

    def read_profile_file(
        self, path: str, offset: int = 0, limit: int = _MAX_READ_BYTES
    ) -> dict[str, Any]:
        file = self._file(path)
        offset = max(0, int(offset))
        limit = max(1, min(int(limit), _MAX_READ_BYTES))
        with file.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(limit)
        return {
            "path": path,
            "offset": offset,
            "next_offset": offset + len(data),
            "total_bytes": file.stat().st_size,
            "text": data.decode("utf-8", errors="replace"),
        }

    def read_file(
        self, path: str, offset: int = 0, limit: int = _MAX_READ_BYTES
    ) -> dict[str, Any]:
        return self.read_profile_file(path, offset, limit)

    def list_directory(
        self, path: str = ".", offset: int = 0, limit: int = 100
    ) -> dict:
        _, directory = self._entry(path)
        if not directory.is_dir():
            raise ValueError("list_directory requires a directory")
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
        offset = max(0, int(offset))
        limit = max(1, min(200, int(limit)))
        page = entries[offset:offset + limit]
        return {
            "path": path,
            "entries": [
                {
                    "name": p.name,
                    "kind": "symlink"
                    if p.is_symlink()
                    else "directory"
                    if p.is_dir()
                    else "file",
                    "bytes": p.lstat().st_size,
                }
                for p in page
            ],
            "next_offset": offset + len(page),
            "total_entries": len(entries),
        }

    def grep(
        self,
        pattern: str,
        path: str = ".",
        glob: str = "*",
        ignore_case: bool = False,
        start_byte: int = 0,
        max_matches: int = 50,
    ) -> dict:
        if not pattern:
            raise ValueError("grep requires a nonempty literal pattern")
        root, entry = self._entry(path)
        files = _searched_files(entry, root, glob)
        matches = []
        scanned = 0
        maximum = max(1, min(100, int(max_matches)))
        needle = pattern.casefold() if ignore_case else pattern
        for file in files:
            relative, offset = _position(path, entry, file, start_byte)
            budget = min(4 * 1024**2, 16 * 1024**2 - scanned)
            if budget <= 0:
                return _cut(matches, relative, 0)
            with file.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(budget)
            scanned += len(data)
            if b"\0" in data[:4096]:
                continue
            stopped = _find_lines(data, needle, ignore_case, relative, offset, matches, maximum)
            if stopped is None and offset + len(data) < file.stat().st_size:
                stopped = (relative, offset + len(data))
            if stopped is not None:
                return _cut(matches, *stopped)
        return {"matches": matches, "truncated": False, "scanned_bytes": scanned}

    def query_swimlane(
        self,
        path: str,
        offset_us: float = 0,
        window_us: float | None = None,
        lane: str = "",
        leaf_hash: str = "",
        limit: int = 10,
    ) -> dict[str, Any]:
        file = self._swimlane_file(path, window_us)
        events = json.loads(file.read_text(encoding="utf-8"))["traceEvents"]
        names = thread_names(events)
        tasks = engine_tasks(events, names)
        if not tasks:
            return {"path": path, "matching_events": 0}
        origin = min(event["ts"] for event in tasks)
        idle_before = idle_before_tasks(tasks, origin)
        selected = _in_window(tasks, names, lane, leaf_hash, origin + float(offset_us), window_us)
        leaves = []
        for (engine, leaf), leaf_events in _by_leaf(selected, names).items():
            leaves.append({
                "leaf_hash": leaf,
                "engine": engine,
                "evidence_ids": self._native_evidence_ids(path, leaf, engine),
                **_leaf_statistics(leaf_events, names, idle_before, origin),
            })
        leaves.sort(key=lambda item: -item["summed_core_work_us"])
        limit = max(1, min(int(limit), 20))
        longest = sorted(selected, key=lambda event: event["dur"], reverse=True)[:limit]
        return {
            "path": path,
            "offset_us": offset_us,
            "window_us": window_us,
            "lane": lane,
            "leaf_hash": leaf_hash,
            "matching_events": len(selected),
            "summed_core_work_us": round(sum(event["dur"] for event in selected), 3),
            "per_leaf": leaves[:20],
            **_SWIMLANE_NOTES,
            "longest_events": [_long_event(event, names, origin) for event in longest],
        }

    def query_program_graph(self, path: str, leaf_hash: str = "") -> dict[str, Any]:
        graph = summarize_program_graph(self._program_file(path))
        result: dict[str, Any] = {
            "path": path,
            "metrics": graph.get("metrics", {}),
            "leaf_boundaries": graph.get("leaf_boundaries", []),
        }
        if leaf_hash:
            result["leaf"] = self._leaf_view(path, leaf_hash)
        return result

    def query_parameter_effect(self, changes: dict) -> dict[str, Any]:
        from gigaevo.npu.parameter_effects import parameter_effect_query

        interpretation_path = self.root / "pypto_interpretation.json"
        interpretation = (
            json.loads(interpretation_path.read_text())
            if interpretation_path.is_file()
            else None
        )
        return parameter_effect_query(
            self._file("candidate.py").read_text(), changes, interpretation
        )

    def query_dependencies(self, path: str, leaf_hash: str = "") -> dict[str, Any]:
        from gigaevo.npu.profile_interpretation import _load

        file = self._file(path)
        if file.name != "dyn_topo.txt" or file.stat().st_size > _MAX_TRACE_BYTES:
            raise ValueError("query_dependencies requires bounded dyn_topo.txt")
        capture_root, _ = self._capture_root(path)
        interpretation = json.loads(
            (capture_root / "pypto_interpretation.json").read_text()
        )
        native = _load(Path(interpretation["skill_directory"]), "dependencies")
        rows = native.parse_dyn_topo(file)
        keyed, successors, starts, cube_successors = native.build_aiv_graph(rows)
        edges = Counter(
            (keyed[key]["leafHash"], keyed[next_key]["leafHash"])
            for key, targets in successors.items()
            for next_key in targets
        )
        selected = [
            (pair, count)
            for pair, count in edges.most_common()
            if not leaf_hash or leaf_hash in pair
        ]
        return {
            "path": path,
            "dynamic_task_keys": len(keyed),
            "aiv_chain_starts": len(starts),
            "aiv_to_aiv_edges": [
                {
                    "producer_leaf": pair[0],
                    "consumer_leaf": pair[1],
                    "dynamic_edge_count": count,
                }
                for pair, count in selected[:30]
            ],
            "truncated": len(selected) > 30,
            "aiv_leaves_with_cube_successor": sorted(cube_successors)[:30],
            "note": "Native (seqNo, taskId) topology. No edge durations or dependency wait attribution; "
            "combine with swimlane windows. This is not a whole-device critical path.",
        }

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in {item["function"]["name"] for item in PROFILE_TOOLS}:
            raise ValueError(f"unknown profile tool: {name}")
        return getattr(self, name)(**arguments)

    def _capture_root(self, path: str) -> tuple[Path, Path]:
        requested = Path(path)
        if requested.is_absolute() or ".." in requested.parts:
            raise ValueError("path must be relative to a registered profile directory")
        if requested.parts and requested.parts[0] == "history":
            if (
                len(requested.parts) < 3
                or requested.parts[1] not in self.historical_captures
            ):
                raise ValueError("Unregistered historical capture")
            return self.historical_captures[requested.parts[1]], Path(
                *requested.parts[2:]
            )
        return self.root, requested

    def _file(self, path: str) -> Path:
        root, requested = self._capture_root(path)
        resolved = (root / requested).resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError("file is outside the profile directory or absent")
        return resolved

    def _entry(self, path: str) -> tuple[Path, Path]:
        root, requested = self._capture_root(path)
        entry = (root / requested).resolve()
        if not entry.is_relative_to(root) or not entry.exists():
            raise ValueError("path is outside the profile directory or absent")
        return root, entry

    def _native_evidence_ids(
        self, path: str, leaf_hash: str, engine: str = ""
    ) -> list[str]:
        root, _ = self._capture_root(path)
        file = self._file(path)
        # Interpretation lives at the capture root, including for history aliases.
        prefix = (
            "/".join(Path(path).parts[:2]) + "/"
            if Path(path).parts[0] == "history"
            else ""
        )
        if not (root / "pypto_interpretation.json").is_file():
            return []
        interpretation = json.loads(
            self._file(prefix + "pypto_interpretation.json").read_text()
        )
        ids = []
        for kernel in interpretation.get("kernels", []):
            trace = (root / kernel.get("trace", "")).resolve()
            if trace == file or trace.parent == file.parent:
                ids.extend(_leaf_evidence(kernel, leaf_hash, engine))
        return [prefix + key for key in sorted(set(ids))]

    def _swimlane_file(self, path: str, window_us: float | None) -> Path:
        file = self._file(path)
        if file.name != "merged_swimlane.json":
            raise ValueError("query_swimlane requires merged_swimlane.json")
        if file.stat().st_size > _MAX_TRACE_BYTES:
            raise ValueError(
                "swimlane exceeds the query size limit; use read_profile_file"
            )
        if window_us is not None and window_us <= 0:
            raise ValueError("window_us must be positive")
        return file

    def _program_file(self, path: str) -> Path:
        file = self._file(path)
        if file.name != "program.json":
            raise ValueError("query_program_graph requires program.json")
        return file

    def _leaf_view(self, path: str, leaf_hash: str) -> dict[str, Any]:
        """What a program file and the capture's interpretation say about one leaf of the program.
        """
        file = self._program_file(path)
        functions = json.loads(file.read_text(encoding="utf-8")).get("functions", [])
        match = _leaf_function(functions, leaf_hash)
        if match is None:
            raise ValueError(f"leaf hash not found: {leaf_hash}")
        operations = match.get("operations", [])
        view = {
            "name": match.get("rawname", ""),
            "hash": leaf_hash,
            "evidence_ids": self._native_evidence_ids(path, leaf_hash),
            "operations": [_operation_row(op) for op in operations[:120]],
            "opcode_counts": dict(
                Counter(op.get("opcode", "unknown") for op in operations)
            ),
            "tensors": _fields(match.get("tensors", [])[:160], _TENSOR_FIELDS),
            "tensor_count": len(match.get("tensors", [])),
            "tensor_note": "The first 160 tensors are shown; read the raw file for omitted operand IDs.",
            "raw_tensor_shapes": _fields(match.get("rawtensors", [])[:80], _RAW_TENSOR_FIELDS),
        }
        self._add_source_scope(path, match, view)
        self._add_association(path, leaf_hash, view)
        return view

    def _add_source_scope(self, path: str, match: dict, view: dict) -> None:
        """Adds the leaf's source scope: the source lines of its operations, bound to the candidate's
        parameters, when the capture holds the candidate.
        """
        source = self._capture_root(path)[0] / "candidate.py"
        if not source.is_file():
            return
        operations = match.get("operations", [])
        view["source_scope"] = bind_leaf(
            {"source_lines": _source_lines(operations)},
            source_parameter_bindings(source.read_text()),
        )
        view["source_scope"]["unknown_file_operations"] = sum(
            isinstance(op.get("line"), int) and not op.get("file") for op in operations
        )

    def _add_association(self, path: str, leaf_hash: str, view: dict) -> None:
        """Adds what the capture's interpretation infers about the leaf's builtin callsites.
        """
        interpretation_path = self._capture_root(path)[0] / "pypto_interpretation.json"
        if not interpretation_path.is_file():
            return
        leaf = _associated_leaf(
            json.loads(interpretation_path.read_text(encoding="utf-8")), leaf_hash
        )
        if leaf is None:
            return
        view["builtin_lexical_association"] = leaf["builtin_lexical_association"]
        scope = view.setdefault("source_scope", {})
        scope["inferred_affected_parameters"] = leaf.get("inferred_affected_parameters", {})
        scope["association_note"] = (
            "Builtin callsite association is lexical inference, not compiler-exported "
            "candidate source lines or observed causal control."
        )
