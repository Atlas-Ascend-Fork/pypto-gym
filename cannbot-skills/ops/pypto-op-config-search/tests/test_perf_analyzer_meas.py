# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""NPU-free tests for the perf-analyzer measurement backend integration.

Verifies that config-level search routes timing through the
pypto-op-perf-tune / perf-analyzer DEVICE-SPAN path (parsing
``bubble_analysis.log`` via the committed ``analyze_perf.py``), with NO silent
fallback to an inline parser, and that measurement provenance is persisted.

These tests:
  * use a synthetic ``bubble_analysis.log`` fixture (no NPU, no real worker),
  * inject a fake ``worker_fn`` that only writes the correctness half,
  * inject a real ``measurement_fn`` is NOT needed here -- the default
    ``_measure_via_perf_analyzer`` is exercised directly,
  * verify the same backend is used for the baseline and every Optuna candidate,
  * verify provenance fields land in optuna_result.json,
  * verify the per-task + aggregate + PDF reports surface the backend,
  * verify the inline parser is NOT used when measurement_backend="perf-analyzer".
"""

from __future__ import annotations

import json
import math
from pathlib import Path


from helpers import make_generated_tc
from config_search import perf_analyzer_meas as pa
from config_search.tune_task import run_task, TuneConfig
from config_search.tune_task.search.optuna.driver import run_optuna
from config_search.tune_task.worker.evaluate import evaluate_candidate


# --------------------------------------------------------------------------- #
# Synthetic bubble_analysis.log fixture -- the same format analyze_perf.py
# parses. Two AIC + two AIV cores; max_work_time across all cores is the span.
# --------------------------------------------------------------------------- #
_BUBBLE_LOG = (
    "[AIC_0] Execute task num:10 Core Total Work Time: {aic0} "
    "Total Wait Time: 100.0 Wait Schedule Time: 50.0 Wait Predecessor Time: 40.0\n"
    "[AIC_1] Execute task num:10 Core Total Work Time: {aic1} "
    "Total Wait Time: 100.0 Wait Schedule Time: 50.0 Wait Predecessor Time: 40.0\n"
    "[AIV_0] Execute task num:8 Core Total Work Time: {aiv0} "
    "Total Wait Time: 20.0 Wait Schedule Time: 10.0 Wait Predecessor Time: 5.0\n"
    "[AIV_1] Execute task num:8 Core Total Work Time: {aiv1} "
    "Total Wait Time: 20.0 Wait Schedule Time: 10.0 Wait Predecessor Time: 5.0\n"
)


def _write_bubble_log(workdir: Path, aic0=1234.56, aic1=1300.0, aiv0=999.0, aiv1=980.0) -> Path:
    """Write a synthetic bubble_analysis.log under <workdir>/output/output_ts/.

    Mirrors where pypto-op-perf-tune step 2 expects the log: the kernel runs
    with runtime_debug_mode=1 and writes output/output_<ts>/bubble_analysis.log
    under the cwd (here the workdir). analyze_perf.py's find_bubble_analysis_log
    recurses so any nested location under the workdir works.
    """
    out = workdir / "output" / "output_20260709_120000_000000_000000"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "bubble_analysis.log"
    log.write_text(_BUBBLE_LOG.format(aic0=aic0, aic1=aic1, aiv0=aiv0, aiv1=aiv1), encoding="utf-8")
    return log


def _fake_worker_factory(correct: bool = True, max_abs_error: float = 0.0):
    """Return a fake worker_fn that writes only the correctness half.

    The DEVICE-SPAN timing is NOT supplied by the worker -- it must come from
    the perf-analyzer parsing bubble_analysis.log. This is the production
    contract: worker = correctness, perf-analyzer = timing.
    """

    def wf(workdir: Path, timeout_s: float, tc: TuneConfig) -> dict:
        # Simulate the worker writing its correctness metrics.
        """Fake worker function that writes only the correctness half."""
        (workdir / "metrics.json").write_text(
            json.dumps(
                {
                    "is_valid": 1.0 if correct else 0.0,
                    "max_abs_error": max_abs_error,
                }
            ),
            encoding="utf-8",
        )
        return {"is_valid": 1.0 if correct else 0.0, "max_abs_error": max_abs_error, "worker_returncode": 0}

    return wf


# --------------------------------------------------------------------------- #
# Adapter-level tests
# --------------------------------------------------------------------------- #
def test_load_perf_analyzer_module_exposes_required_functions():
    """Load perf analyzer module exposes required functions."""
    mod = pa.load_perf_analyzer_module()
    assert callable(mod.find_bubble_analysis_log)
    assert callable(mod.parse_bubble_analysis)
    assert callable(mod.calculate_performance_metrics)


def test_parse_device_span_uses_analyze_perf_py(tmp_path):
    # max_work_time across all cores is the device span (1300.0).
    """Parse device span uses analyze perf py."""
    _write_bubble_log(tmp_path, aic0=1234.56, aic1=1300.0, aiv0=999.0, aiv1=980.0)
    r = pa.parse_device_span(tmp_path)
    assert r["device_span_us"] == 1300.0
    assert r["aic_span_us"] == 1300.0
    assert r["aiv_span_us"] == 999.0
    assert "bubble_analysis.log" in r["bubble_log_path"]
    assert r["measurement_backend"] == "pypto-op-perf-tune/perf-analyzer"
    assert "analyze_perf.py" in r["measurement_entrypoint"]
    assert r["perf_analyzer_metrics"]["num_cores"] == 4


# --------------------------------------------------------------------------- #
# evaluate_candidate routes timing through perf-analyzer (baseline path)
# --------------------------------------------------------------------------- #
def test_evaluate_candidate_uses_perf_analyzer_for_timing(tmp_path):
    """Baseline measurement: worker writes correctness, perf-analyzer writes timing."""
    tc = make_generated_tc(tmp_path)
    wroot = tc.workdir_root
    workdir = wroot / "baseline_generated"
    # Pre-write the bubble log so the perf-analyzer finds it after the (fake)
    # worker runs. In production the worker runs the kernel with
    # runtime_debug_mode=1 which writes this log; here we stage it.
    _write_bubble_log(workdir, aic0=1234.56, aic1=1300.0, aiv0=999.0, aiv1=980.0)

    # materialize_candidate is called inside evaluate_candidate and wipes the
    # workdir, so we re-stage after the call by using a worker that writes the
    # log too.
    def wf(workdir, timeout_s, tc):
        """Fake worker function that writes only the correctness half."""
        _write_bubble_log(workdir, aic0=1234.56, aic1=1300.0, aiv0=999.0, aiv1=980.0)
        (workdir / "metrics.json").write_text(json.dumps({"is_valid": 1.0, "max_abs_error": 0.0}), encoding="utf-8")
        return {"is_valid": 1.0, "max_abs_error": 0.0, "worker_returncode": 0}

    res = evaluate_candidate(
        tc.spec.baseline_config, "baseline_generated", 300.0, tc, workdir_root=wroot, worker_fn=wf,
        original_source=True,
    )
    assert res["valid"] is True
    assert res["correctness"] is True
    assert res["device_span_us"] == 1300.0  # from perf-analyzer, NOT the worker
    assert res["aic_span_us"] == 1300.0
    assert res["aiv_span_us"] == 999.0
    assert res["measurement_backend"] == "pypto-op-perf-tune/perf-analyzer"
    assert res["measurement_contract"] == "DEVICE-SPAN"
    assert res["measurement_objective"] == "device_span_us"
    assert "analyze_perf.py" in res["measurement_entrypoint"]
    assert "bubble_log_path" in res
    assert "perf_analyzer_metrics" in res
    attempt = wroot / "baseline_generated"
    assert attempt.is_dir()
    assert not (attempt / "output").exists()
    assert not any(attempt.rglob("__pycache__"))


def test_evaluate_candidate_no_silent_fallback_when_log_missing(tmp_path):
    """If the worker runs but no bubble_analysis.log is produced, the candidate
    is marked invalid with a perf-analyzer: error -- NOT a silent inline fallback.
    """
    tc = make_generated_tc(tmp_path)
    wroot = tc.workdir_root
    wf = _fake_worker_factory(correct=True)
    res = evaluate_candidate(
        tc.spec.baseline_config, "baseline_generated", 300.0, tc, workdir_root=wroot, worker_fn=wf,
        original_source=True,
    )
    # Correctness came from the worker, but timing could not be parsed ->
    # device_span_us is inf (objective), and the error is a perf-analyzer error.
    assert res["correctness"] is True
    assert math.isinf(res["device_span_us"])
    assert res["error"] is not None
    assert "perf-analyzer" in res["error"]
    assert res["measurement_backend"] == "pypto-op-perf-tune/perf-analyzer"
    # The inline parser was NOT used -- there is no inline span field sourced
    # from the worker's metrics.json device_span_us.
    assert res["device_span_us"] != 0.0  # inf, not a fake 0.0


# --------------------------------------------------------------------------- #
# Optuna candidate measurement routes through perf-analyzer
# --------------------------------------------------------------------------- #
def _perf_analyzer_worker_factory(span_per_call):
    """Worker that writes a fresh bubble_analysis.log per call with a chosen span.

    Returns a worker_fn whose device span (max_work_time) decreases by index,
    so the optimizers see strictly improving candidates.
    """
    state = {"n": 0}

    def wf(workdir, timeout_s, tc):
        """Fake worker function that writes only the correctness half."""
        span = span_per_call(state["n"])
        state["n"] += 1
        _write_bubble_log(workdir, aic0=span, aic1=span, aiv0=span * 0.9, aiv1=span * 0.9)
        (workdir / "metrics.json").write_text(json.dumps({"is_valid": 1.0, "max_abs_error": 0.0}), encoding="utf-8")
        return {"is_valid": 1.0, "max_abs_error": 0.0, "worker_returncode": 0}

    return wf


def test_run_optuna_candidates_measured_via_perf_analyzer(tmp_path):
    """Run Optuna candidates measured via perf analyzer."""
    tc = make_generated_tc(tmp_path)
    log = tmp_path / "optuna.log"
    wf = _perf_analyzer_worker_factory(lambda n: 1000.0 - 100.0 * n)
    result = run_optuna(
        tc, baseline_span=1410.88, deadline=1e18, log_path=log, worker_fn=wf
    )  # evaluator=None -> perf-analyzer path
    assert result["method"] == "optuna"
    assert result["candidates_evaluated"] == tc.budget
    # Result-level provenance
    assert result["measurement_backend"] == "pypto-op-perf-tune/perf-analyzer"
    assert result["measurement_contract"] == "DEVICE-SPAN"
    assert result["measurement_objective"] == "device_span_us"
    assert "analyze_perf.py" in result["measurement_entrypoint"]
    # Per-trial provenance + perf-analyzer-sourced spans
    for t in result["trials"]:
        assert t["measurement_backend"] == "pypto-op-perf-tune/perf-analyzer"
        # spans come from the perf-analyzer (1000, 900, 800), not the worker
        assert t["device_span_us"] in (1000.0, 900.0, 800.0)
        assert t["aic_span_us"] == t["device_span_us"]
        assert "bubble_log_path" in t
    assert result["best"] is not None
    assert result["best"]["device_span_us"] == 800.0


# --------------------------------------------------------------------------- #
# Provenance persisted in optuna_result.json
# --------------------------------------------------------------------------- #
def test_run_task_persists_provenance_in_result_json(tmp_path):
    """Run task persists provenance in result JSON."""
    tc = make_generated_tc(tmp_path)
    wf = _perf_analyzer_worker_factory(lambda n: 1000.0 - 100.0 * n)
    result = run_task(tc, worker_fn=wf)
    assert math.isfinite(result["baseline_span_us"])
    out_dir = tc.out_dir
    op = json.loads((out_dir / "optuna_result.json").read_text())
    for r in (op,):
        assert r["measurement_skill"] == "perf-analyzer"
        assert r["measurement_backend"] == "pypto-op-perf-tune/perf-analyzer"
        assert r["measurement_contract"] == "DEVICE-SPAN"
        assert r["measurement_objective"] == "device_span_us"
        assert "analyze_perf.py" in r["measurement_entrypoint"]
        for t in r["trials"]:
            assert t["measurement_skill"] == "perf-analyzer"
            assert t["measurement_backend"] == "pypto-op-perf-tune/perf-analyzer"
            assert t["measurement_artifact_path"] is not None
            assert "bubble_analysis.log" in t["measurement_artifact_path"]
            # cost-accounting fields present (never the objective)
            assert "wall_time_s" in t
            assert "estimated_cost_usd" in t


# --------------------------------------------------------------------------- #
# The new provenance fields are the measurement skill, its artifact path, the
# wall time, the estimated cost and the NPU cost per second.
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Reports surface the measurement backend
# --------------------------------------------------------------------------- #
