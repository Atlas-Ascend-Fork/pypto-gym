#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host trace regression tests; no NPU discovery or execution is required."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analyze_core_usage import parse_swimlane


def trace_events(include_real=True, include_fake=True, core_type="AIV"):
    # Minimal fields from draw_swim_lane.py's real CLI output: one recorded
    # task and a missing-topology task assigned to the synthetic Fake Core.
    events = [
        {
            "ph": "M",
            "name": "thread_name",
            "tid": 1002,
            "args": {"name": f"{core_type}_1"},
        },
        {
            "ph": "M",
            "name": "thread_name",
            "tid": 1000,
            "args": {"name": "Fake Core_0"},
        },
    ]
    for present, tid, duration in [
        (include_real, 1002, 20.0),
        (include_fake, 1000, 1.0),
    ]:
        if present:
            events.append(
                {
                    "ph": "X",
                    "tid": tid,
                    "name": "0-0-1-0-7(h)",
                    "dur": duration,
                    "args": {"event-hint": "leafHash:42, "},
                }
            )
    return events


class TestPhysicalTaskStatistics(unittest.TestCase):
    def test_fake_task_does_not_change_real_statistics(self):
        for core_type in ["AIC", "AIV"]:
            with self.subTest(core_type=core_type):
                _, cores, info = parse_swimlane(trace_events(core_type=core_type))
                self.assertEqual(info["42"]["cnt"], 1)
                self.assertEqual(info["42"]["total_dur"], 20.0)
                self.assertEqual(cores["42"], {f"{core_type}_1"})

    def test_fake_only_leaf_is_absent(self):
        _, cores, info = parse_swimlane(trace_events(include_real=False))
        self.assertEqual(dict(cores), {})
        self.assertEqual(info, {})

    def test_real_only_control_and_metadata(self):
        events = trace_events(include_fake=False)
        mapping, cores, info = parse_swimlane(events)
        self.assertEqual(mapping[1000], "Fake Core_0")
        self.assertEqual(info["42"]["cnt"], 1)
        self.assertEqual(info["42"]["total_dur"], 20.0)
        self.assertEqual(cores["42"], {"AIV_1"})

    def test_cli_reports_only_real_task_time(self):
        script = Path(__file__).with_name("analyze_core_usage.py")
        with tempfile.TemporaryDirectory() as directory:
            trace = {"traceEvents": trace_events()}
            (Path(directory) / "merged_swimlane.json").write_text(json.dumps(trace))
            result = subprocess.run(
                [sys.executable, str(script), directory],
                text=True,
                capture_output=True,
                check=True,
            )
        rows = [line.split("|") for line in result.stderr.splitlines()]
        record = next(row for row in rows if len(row) == 8 and row[1].strip() == "AIV")
        self.assertEqual(record[2].strip(), "1")
        self.assertEqual(record[4].strip(), "20.0")
        self.assertEqual(record[5].strip(), "20.0")


if __name__ == "__main__":
    unittest.main()
