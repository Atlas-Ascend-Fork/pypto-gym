# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the batch benchmark report with host-side throughput fixtures."""

import importlib.util
import json
import logging
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "modeling/transformers/deepseek-v2-lite-chat/benchmark_bs_comparison.py"
)


def test_summary_handles_zero_baselines_before_and_after_positive_row(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    spec = importlib.util.spec_from_file_location("deepseek_benchmark_summary", SCRIPT)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    benchmark.test_configs = [
        {"bs": 1, "output_length": length, "prompt": "test"} for length in (10, 20, 30)
    ]

    def run_test(use_kv_fusion, output_length, prompt):
        return {
            "success": True,
            "throughput": 15.0
            if use_kv_fusion
            else {10: 0.0, 20: 10.0, 30: 0.0}[output_length],
            "inference_time": 1.0,
            "tokens": 15,
        }

    monkeypatch.setattr(benchmark, "run_test", run_test)
    monkeypatch.setattr(benchmark.time, "sleep", lambda _: None)
    with caplog.at_level(logging.INFO):
        benchmark.main()

    rows = {
        int(line.split()[1]): line.split()[4:]
        for line in caplog.messages
        if line.split() and line.split()[0] == "1" and len(line.split()) >= 6
    }
    assert rows == {
        10: ["N/A", "N/A"],
        20: ["+50.0%", "✓", "PyPTO", "Faster"],
        30: ["N/A", "N/A"],
    }
    report = json.loads(
        (tmp_path / "benchmark_bs_results.json").read_text(encoding="utf-8")
    )
    assert [row["baseline"]["throughput"] for row in report] == [0.0, 10.0, 0.0]
