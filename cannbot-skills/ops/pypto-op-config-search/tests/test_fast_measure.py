# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fast measure: worker environment, the end-to-end line, and the trial it produces."""

from __future__ import annotations

import gzip
import json
import math
import os
from unittest.mock import patch

from helpers import make_generated_tc, make_tc
from config_search import fast_measure
from config_search.tune_task.worker.evaluate import evaluate_candidate
from config_search.tune_task.worker.run import _spawn_worker
from config_search.tune_task.worker.templates import _measure_text


def test_finalists_keep_the_full_measurement():
    """Finalist attempts stay on the full perf-analyzer measurement path."""
    env = {fast_measure.ENV_FLAG: "1"}
    assert fast_measure.uses_fast_measure("optuna_t0007", env)
    assert fast_measure.uses_fast_measure("baseline_generated", env)
    assert not fast_measure.uses_fast_measure("finalist_r1_optuna_t0007", env)
    assert not fast_measure.uses_fast_measure("optuna_t0007", {})


def test_apply_sets_the_switches_and_puts_the_build_first(tmp_path):
    """Worker env enables fast flags and prepends the patched PyPTO path."""
    env = {fast_measure.ENV_PYPTO: str(tmp_path), "PYTHONPATH": "/a:/b"}
    fast_measure.apply_fast_measure(env)
    assert env.get(fast_measure.WORKER_E2E_ENV) == "1"
    assert env.get(fast_measure.WORKER_SKIP_JSON_ENV) == "1"
    assert env.get("PYTHONPATH", "").split(":") == [str(tmp_path), "/a", "/b"]
    assert "no pypto package" in fast_measure.check_fast_pypto(str(tmp_path))
    (tmp_path / "pypto").mkdir()
    (tmp_path / "pypto" / "__init__.py").write_text("", encoding="utf-8")
    assert fast_measure.check_fast_pypto(str(tmp_path)) is None


def test_full_measurement_clears_inherited_worker_flags(tmp_path, monkeypatch):
    """Inspect the environment passed to the worker without touching the parent."""
    tc = make_generated_tc(tmp_path)
    flags = (fast_measure.WORKER_E2E_ENV, fast_measure.WORKER_SKIP_JSON_ENV)
    for key in flags:
        monkeypatch.setenv(key, "1")
    for label, enabled, fast in (("finalist_r0_original", "1", False), ("trial", "0", False), ("fast", "1", True)):
        monkeypatch.setenv(fast_measure.ENV_FLAG, enabled)
        workdir = tmp_path / label
        workdir.mkdir()
        with patch("subprocess.Popen") as spawn:
            _spawn_worker(workdir, tc, workdir / "metrics.json")
        env = spawn.call_args.kwargs["env"]
        for key in flags:
            assert env.get(key) == ("1" if fast else None)
            assert os.environ[key] == "1"


def test_the_last_end_to_end_line_is_the_span():
    """The final non-zero end-to-end line populates device_span_us; missing lines invalidate the attempt."""
    out = "AICore End-to-End Time: 430.16\nAICore Utilization:     54.92%\nAICore End-to-End Time: 124.52\n"
    parsed = fast_measure.parse_e2e_us(out)
    assert parsed is not None and math.isclose(parsed, 124.52)
    assert fast_measure.parse_e2e_us("AICore End-to-End Time: 0.00\n") is None
    metrics = {"is_valid": 1.0, "device_span_us": 0.0, "fast_e2e": True, "error": None}
    fast_measure.apply_fast_e2e(metrics, out)
    assert math.isclose(metrics.get("device_span_us", -1.0), 124.52)
    assert math.isclose(metrics.get("is_valid", -1.0), 1.0)
    missing = {"is_valid": 1.0, "device_span_us": 0.0, "fast_e2e": True, "error": None}
    fast_measure.apply_fast_e2e(missing, "no line here")
    assert math.isclose(missing.get("is_valid", -1.0), 0.0)
    assert "End-to-End" in str(missing.get("error", ""))
    plain = {"is_valid": 1.0, "device_span_us": 0.0}
    fast_measure.apply_fast_e2e(plain, out)
    assert math.isclose(plain.get("device_span_us", -1.0), 0.0)


def test_a_fast_attempt_is_a_valid_trial_without_a_bubble_log(tmp_path):
    """A fast-measured attempt yields a valid trial with measurement_path fast_e2e."""
    tc = make_generated_tc(tmp_path)
    wroot = tmp_path / "work"

    def _worker(workdir, _timeout_s, _tc):
        metrics = {"is_valid": 1.0, "max_abs_error": 0.0, "device_span_us": 0.0, "fast_e2e": True, "error": None}
        fast_measure.apply_fast_e2e(metrics, "AICore End-to-End Time: 131.50\n")
        (workdir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return dict(metrics, worker_returncode=0)

    res = evaluate_candidate(
        tc.spec.baseline_config, "baseline_generated", 300.0, tc, workdir_root=wroot, worker_fn=_worker,
        original_source=True,
    )
    assert res.get("valid") is True and math.isclose(res.get("device_span_us", -1.0), 131.5)
    assert res.get("measurement_path") == "fast_e2e" and res.get("status") == "ok"


def test_the_measure_script_has_the_fast_branch(tmp_path):
    """Generated _measure.py includes the fast end-to-end return branch and compiles cleanly."""
    text = _measure_text(make_tc(tmp_path).spec)
    assert 'os.environ.get("PYPTO_DUMP_E2E_TIME") == "1"' in text and '"fast_e2e": True' in text
    compile(text, "_measure.py", "exec")


def test_a_finalist_keeps_its_bubble_log_and_swimlane(tmp_path):
    """Finalist attempts retain bubble_analysis.log and gzipped merged_swimlane.json after pruning."""
    tc = make_generated_tc(tmp_path)
    wroot = tmp_path / "work"

    def _worker(workdir, _timeout_s, _tc):
        out = workdir / "output" / "output_x"
        out.mkdir(parents=True)
        (out / "bubble_analysis.log").write_text("bubble", encoding="utf-8")
        (out / "merged_swimlane.json").write_text('{"lanes": []}', encoding="utf-8")
        return {"is_valid": 0.0, "error": "stub", "worker_returncode": 0}

    for label, kept in (("finalist_r1_optuna_t0003", True), ("optuna_t0003", False)):
        evaluate_candidate(tc.spec.baseline_config, label, 300.0, tc, workdir_root=wroot, worker_fn=_worker)
        assert (wroot / label / "bubble_analysis.log").is_file() is kept
        assert not (wroot / label / "output").exists()
        if kept:
            with gzip.open(wroot / label / "merged_swimlane.json.gz", "rt", encoding="utf-8") as fh:
                assert fh.read() == '{"lanes": []}'
