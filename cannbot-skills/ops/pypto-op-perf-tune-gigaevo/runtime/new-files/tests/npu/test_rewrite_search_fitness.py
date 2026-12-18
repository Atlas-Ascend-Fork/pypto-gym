# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The profile-guided search scores candidates with the pipeline's measurer, like `run.py`.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from gigaevo.npu.pypto_devspan import PyptoDevspanMeasurer
from gigaevo.npu.pypto_devspan_dynamic import PyptoDevspanDynamicMeasurer
from gigaevo.npu.rewrite_population import is_worker_crash
from gigaevo.npu.rewrite_search import ProfileSearch
from gigaevo.programs.stages.python_executors.wrapper import ExecRunnerError

ROOT = Path(__file__).resolve().parents[2]
BASELINE_FILE = (
    ROOT
    / "problems/pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax/initial_programs/baseline.py"
)
METRICS = {"is_valid": 1.0, "fitness": 1e5, "device_span_us": 10.0}


def quiet(*args, **kwargs):
    """A status record that goes nowhere: the fixture's search keeps no status file.
    """
    return None


@pytest.fixture
def search(tmp_path):
    """A ProfileSearch whose worker is replaced: no device, no model.
    """
    problem = tmp_path / "problem"
    (problem / "initial_programs").mkdir(parents=True)
    baseline = BASELINE_FILE.read_text()
    (problem / "initial_programs/baseline.py").write_text(baseline)
    study = object.__new__(ProfileSearch)
    study.args = SimpleNamespace(atol=1e-2, rtol=0.0, device=0)
    study.root = tmp_path
    study.problem = problem
    study.baseline = baseline
    study.golden = SimpleNamespace(
        build_golden=lambda inputs: inputs, READONLY_INPUT_KEYS=("x",)
    )
    study.measurer = PyptoDevspanMeasurer(
        golden=lambda i: i["x"], pypto_reference_baseline=str(BASELINE_FILE)
    )
    study.status = quiet
    return study


def candidate(study):
    return study.baseline + "\n# a rewrite\n"


def test_fitness_is_scored_by_the_pipeline_measurer(search, tmp_path):
    sent = {}

    async def run_worker(**kwargs):
        sent.update(kwargs)
        return METRICS, "", ""

    search.run_worker = run_worker
    metrics = asyncio.run(search.evaluate(candidate(search), tmp_path / "fitness", False))
    evaluator = sent["worker_side_eval"]
    assert evaluator is search.measurer
    assert evaluator.__class__ is PyptoDevspanMeasurer
    assert evaluator.pypto_warmup_iters == 2
    assert evaluator.pypto_flush_l2 is True
    assert metrics["device_span_us"] == 10.0


def test_whichever_measurer_the_pipeline_selects_is_the_one_that_scores(search, tmp_path):
    sent = {}

    async def run_worker(**kwargs):
        sent.update(kwargs)
        return METRICS, "", ""

    search.run_worker = run_worker
    search.measurer = PyptoDevspanDynamicMeasurer(
        golden=lambda i: i["x"], pypto_reference_baseline=str(BASELINE_FILE)
    )
    asyncio.run(search.evaluate(candidate(search), tmp_path / "fitness", False))
    evaluator = sent["worker_side_eval"]
    assert evaluator is search.measurer
    assert evaluator.__class__ is PyptoDevspanDynamicMeasurer
    assert evaluator.pypto_flush_l2 is True
    assert evaluator.pypto_warmup_iters == 2


def test_a_candidate_that_kills_its_worker_is_unmeasurable_not_an_outage(search, tmp_path):
    async def run_worker(**kwargs):
        raise ExecRunnerError(returncode=-11, stderr="", stdout_bytes=b"")

    search.run_worker = run_worker
    metrics = asyncio.run(search.evaluate(candidate(search), tmp_path / "fitness", False))
    assert metrics["is_valid"] == 0.0
    assert metrics["fitness"] == 0.0
    assert "worker_crashed" in metrics


def test_the_seed_killing_its_worker_stops_the_run(search, tmp_path):
    async def run_worker(**kwargs):
        raise ExecRunnerError(returncode=-11, stderr="", stdout_bytes=b"")

    search.run_worker = run_worker
    with pytest.raises(ExecRunnerError):
        asyncio.run(search.evaluate(search.baseline, tmp_path / "fitness", False))


def test_any_other_worker_failure_still_stops_the_run(search, tmp_path):
    async def run_worker(**kwargs):
        raise ExecRunnerError(returncode=1, stderr="no diagnostic", stdout_bytes=b"")

    search.run_worker = run_worker
    with pytest.raises(ExecRunnerError):
        asyncio.run(search.evaluate(candidate(search), tmp_path / "fitness", False))
    with pytest.raises(ExecRunnerError):
        asyncio.run(search.evaluate(candidate(search), tmp_path / "preflight", True))


SEGFAULT = (
    "segment fault !!!\n"
    "libtile_fwk_interface.so(npu::tile_fwk::OoOScheduler::InitOpViewOps("
    "npu::tile_fwk::Operation*)+0x188) [0xfffed41c7ca8]\n"
    "libtile_fwk_interface.so(npu::tile_fwk::OoOScheduler::Init(std::vector<...> const&))\n"
)


def test_the_kernel_framework_s_own_segfault_report_counts_as_a_crash():
    """It prints `segment fault !!!` with a native backtrace and exits 1 — no negative status.
    """
    assert is_worker_crash(-11, "")
    assert is_worker_crash(1, SEGFAULT)
    assert not is_worker_crash(1, "no diagnostic")
    assert not is_worker_crash(None, "")


def test_a_candidate_that_segfaults_in_its_preflight_is_its_own_failure(search, tmp_path):
    """mla_prolog_v3: one candidate's preflight died in the scheduler's operation setup, and
    the search failed as a whole, nine slots short of its budget.
    """
    calls = []

    async def run_worker(**kwargs):
        calls.append(kwargs["code"])
        if kwargs["code"] == search.baseline:
            return METRICS, "", ""
        raise ExecRunnerError(returncode=1, stderr=SEGFAULT, stdout_bytes=b"")

    search.run_worker = run_worker
    metrics = asyncio.run(search.evaluate(candidate(search), tmp_path / "preflight", True))
    assert metrics["is_valid"] == 0.0
    assert "segment fault !!!" in metrics["worker_crashed"]
    assert calls == [candidate(search), search.baseline]  # the seed asked once, after it


def test_a_segfault_in_the_preflight_with_a_failing_seed_stops_the_run(search, tmp_path):
    async def run_worker(**kwargs):
        if kwargs["code"] == search.baseline:
            return {"is_valid": 0.0, "fitness": 0.0}, "", ""
        raise ExecRunnerError(returncode=1, stderr=SEGFAULT, stdout_bytes=b"")

    search.run_worker = run_worker
    with pytest.raises(ExecRunnerError):
        asyncio.run(search.evaluate(candidate(search), tmp_path / "preflight", True))


def test_a_seed_that_crashes_in_the_health_probe_stops_the_run(search, tmp_path):
    async def run_worker(**kwargs):
        raise ExecRunnerError(returncode=1, stderr=SEGFAULT, stdout_bytes=b"")

    search.run_worker = run_worker
    with pytest.raises(ExecRunnerError):
        asyncio.run(search.evaluate(candidate(search), tmp_path / "preflight", True))


def test_a_candidate_that_segfaults_at_fitness_is_invalid_without_a_seed_probe(
    search, tmp_path
):
    calls = []

    async def run_worker(**kwargs):
        calls.append(kwargs["code"])
        raise ExecRunnerError(returncode=1, stderr=SEGFAULT, stdout_bytes=b"")

    search.run_worker = run_worker
    metrics = asyncio.run(search.evaluate(candidate(search), tmp_path / "fitness", False))
    assert metrics["is_valid"] == 0.0
    assert "segment fault !!!" in metrics["worker_crashed"]
    assert calls == [candidate(search)]
