# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the full transcript parser, report aggregation and JSON CLI on host."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "cannbot-skills/ops/pypto-op-monitor/scripts/monitor_cost.py"
)
FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
DESTINATIONS = ("input", "output", "cache_read", "cache_creation")
BASE = (10, 20, 30, 40)
ZERO = (0, 0, 0, 0)
TWICE = tuple(2 * value for value in BASE)
CASES = [
    ([("m", "r", "a", BASE)] * 3, BASE),
    (
        [
            ("m", "r", "a", (10, 2, 30, 40)),
            ("m", "r", "a", (10, 7, 30, 40)),
            ("m", "r", "a", BASE),
        ],
        BASE,
    ),
    ([("m", "r", "a", BASE), ("m", "r", "a", ZERO)], BASE),
    ([("m", "r", "a", (10, 0, 30, 0)), ("m", "r", "a", (0, 20, 0, 40))], BASE),
    ([("m", "r", "a", ZERO), ("m", "r", "a", BASE), ("m", "r", "a", BASE)], BASE),
    ([("m", "r1", "a", BASE), ("m", "r2", "a", BASE)], TWICE),
    ([("m", "r", "a", BASE), ("m", "r", "b", BASE)], TWICE),
    ([("m1", "r", "a", BASE), ("m2", "r", "a", BASE)], TWICE),
    ([(None, "r", "a", BASE)] * 2, TWICE),
    ([("m", None, "a", BASE)] * 2, BASE),
    ([("m1", "r", "a", BASE), ("m2", "r", "a", BASE), ("m1", "r", "a", BASE)], TWICE),
]


@pytest.fixture(scope="module")
def monitor():
    name = "host_monitor_response_usage"
    spec = importlib.util.spec_from_file_location(name, SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(name, None)


def user(prompt):
    return {
        "type": "user",
        "promptId": prompt,
        "message": {"content": [{"type": "text", "text": prompt}]},
    }


def assistant(row, content):
    message_id, request_id, model, values = row
    return {
        "type": "assistant",
        "requestId": request_id,
        "message": {
            "id": message_id,
            "model": model,
            "content": [content],
            "usage": dict(zip(FIELDS, values)),
        },
    }


def events_for(rows):
    events = [user("p1")]
    for index, row in enumerate(rows):
        content = {"type": "text", "text": "answer"}
        if index == 0:
            content = {"type": "thinking", "thinking": "reason"}
        elif index == len(rows) - 1:
            content = {"type": "tool_use", "id": "read1", "name": "Read", "input": {}}
        events.append(assistant(row, content))
    events.append(
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "read1"}]},
            "toolUseResult": {
                "file": {"filePath": "sample.py", "numLines": 2, "content": "a\nb\n"}
            },
        }
    )
    return events


def write_events(path, events):
    for index, event in enumerate(events):
        event["timestamp"] = f"2026-10-07T00:00:{index:02d}Z"
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return path


def parse(monitor, path, role):
    ctx = monitor.AgentContext(role, role, "host regression", 0, role, None)
    index = monitor.DispatchIndex()
    record = monitor.parse_transcript(str(path), ctx, index)
    report = monitor.to_jsonable(
        monitor.build_report([record], index), "host", str(path)
    )
    return record, report


@pytest.mark.parametrize("role", ["orchestrator", "pypto-op-coder"])
@pytest.mark.parametrize("rows,expected", CASES)
def test_usage_snapshots_preserve_other_metrics(
    tmp_path, monitor, role, rows, expected
):
    path = write_events(tmp_path / "agent.jsonl", events_for(rows))
    record, report = parse(monitor, path, role)
    tokens = dict(zip(DESTINATIONS, expected))
    assert record["tokens"] == tokens
    assert record["prompts_list"][0]["tokens"] == tokens
    assert report["totals"]["tokens"] == {**tokens, "total": sum(expected)}
    assert report["stages"][0]["tokens"] == report["totals"]["tokens"]
    assert record["assistant_events"] == len(rows)
    assert record["events"] == len(rows) + 2 and record["thinking_blocks"] == 1
    assert record["reads"]["calls"] == 1 and record["reads"]["lines"] == 2
    assert record["tool_calls"] == {"Read": 1} and record["toolexec_s"] == 1
    assert record["wall_s"] == len(rows) + 1


@pytest.mark.parametrize("role", ["orchestrator", "pypto-op-coder"])
def test_late_snapshot_stays_with_original_prompt(tmp_path, monitor, role):
    larger = (10, 70, 30, 40)
    events = [
        user("p1"),
        assistant(("m", "r", "a", BASE), {"type": "text", "text": "first"}),
        user("p2"),
        assistant(("m", "r", "a", larger), {"type": "text", "text": "replayed"}),
    ]
    record, report = parse(
        monitor, write_events(tmp_path / "agent.jsonl", events), role
    )
    assert record["tokens"] == dict(zip(DESTINATIONS, larger))
    prompts = {item["prompt_id"]: item for item in record["prompts_list"]}
    assert prompts["p1"]["tokens"] == record["tokens"]
    assert prompts["p2"]["tokens"] == dict(zip(DESTINATIONS, ZERO))
    assert prompts["p1"]["assistant_events"] == prompts["p2"]["assistant_events"] == 1
    assert report["totals"]["tokens"]["total"] == sum(larger)


def test_response_state_is_local_to_each_transcript(tmp_path, monitor):
    records, index = [], monitor.DispatchIndex()
    ctx = monitor.AgentContext(
        "orchestrator", "orchestrator", "host", 0, "orchestrator", None
    )
    for name in ("first", "second"):
        path = write_events(
            tmp_path / f"{name}.jsonl", events_for([("m", "r", "a", BASE)] * 2)
        )
        records.append(monitor.parse_transcript(str(path), ctx, index))
    report = monitor.to_jsonable(
        monitor.build_report(records, index), "host", str(tmp_path)
    )
    assert report["totals"]["tokens"]["total"] == 2 * sum(BASE)


def test_real_cli_aggregates_root_and_child(tmp_path):
    project = tmp_path / "project"
    child = project / "run/subagents"
    child.mkdir(parents=True)
    rows = [("m", "r", "a", BASE)] * 3
    write_events(project / "run.jsonl", events_for(rows))
    write_events(child / "agent-child.jsonl", events_for(rows))
    (child / "agent-child.meta.json").write_text(
        json.dumps(
            {"agentType": "pypto-op-coder", "description": "Stage 5", "spawnDepth": 1}
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SOURCE),
            "--source",
            "claude",
            "--projects-root",
            str(tmp_path),
            "--project",
            "project",
            "--session",
            "run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["totals"]["tokens"] == {
        **dict(zip(DESTINATIONS, TWICE)),
        "total": 2 * sum(BASE),
    }
    assert (
        report["totals"]["transcripts"] == 2
        and report["totals"]["assistant_generation_segments"] == 6
    )
