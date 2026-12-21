# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Full run_task pipeline with a fake evaluator."""

from __future__ import annotations

import json
import math
import py_compile

from helpers import make_generated_tc
from fake_search import fake_evaluator_factory
from config_search.tune_task import run_task


def test_run_task_end_to_end(tmp_path):
    """The search runs end to end and writes its result, the best impl and the report."""
    task = "swi_glu"
    tc = make_generated_tc(tmp_path, early_stop_pct=8.0, max_consecutive_non_improving=5)
    ev = fake_evaluator_factory(start=1000.0, step=100.0)
    result = run_task(tc, evaluator=ev)
    assert result["task"] == task
    assert math.isfinite(result["baseline_span_us"])
    assert sorted(result) == ["baseline_span_us", "best_config", "optuna", "task"]
    assert result["optuna"]["method"] == "optuna"

    out_dir = tc.out_dir
    assert (out_dir / "optuna_result.json").is_file()
    assert (out_dir / "best_impl.py").is_file()
    assert (out_dir / "CONFIG_SEARCH_REPORT.md").is_file()
    # best_impl must be valid python (patched source).
    py_compile.compile(str(out_dir / "best_impl.py"), doraise=True)

    op = json.loads((out_dir / "optuna_result.json").read_text())
    for t in op["trials"]:
        assert t["task"] == task
        assert "best_so_far_us" in t and "iteration" in t
    report_md = (out_dir / "CONFIG_SEARCH_REPORT.md").read_text()
    assert "Convergence" in report_md and "Optuna" in report_md
    assert "ProTeS" not in report_md and "--methods" not in report_md


def test_the_search_writes_one_result_file_and_one_ledger(tmp_path):
    """One method: ``optuna_result.json`` and ``search_ledger.json``, no per-method file names."""
    tc = make_generated_tc(tmp_path)
    run_task(tc, evaluator=fake_evaluator_factory(start=1000.0, step=100.0))
    names = sorted(p.name for p in tc.out_dir.iterdir() if p.suffix == ".json")
    assert names == ["optuna_result.json", "search_ledger.json"]
    assert tc.checkpoint_path == tc.out_dir / "search_ledger.json"
