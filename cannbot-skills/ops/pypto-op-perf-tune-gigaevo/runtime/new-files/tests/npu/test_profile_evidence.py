# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import hashlib
import json
from types import SimpleNamespace

import pytest

from gigaevo.npu.rewrite_contract import Evidence, validate_evidence


def test_citation_is_bound_to_the_current_capture(tmp_path):
    source = "selected parent"
    (tmp_path / "pypto_interpretation.json").write_text(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "kernels": [
                    {
                        "engines": {},
                        "leaves": [{"evidence_id": "k0.AIV.7", "task_count": 1}],
                    }
                ],
            }
        )
    )
    (tmp_path / "profile_report.json").write_text('{"runners": {}}')

    def check(code, value):
        cite = Evidence(evidence_id="k0.AIV.7", metric="task_count", value=value)
        validate_evidence([SimpleNamespace(evidence=[cite])], tmp_path, code)

    check(source, 1)
    with pytest.raises(ValueError, match="different program"):
        check("another parent", 1)
    for value in (2, float("nan")):
        with pytest.raises(ValueError, match="Incorrect metric citation"):
            check(source, value)


def guided_search(tmp_path):
    """A profiler-arm search of one slot, built without its constructor: with it its one candidate and the
    list its captures fill.
    """
    from pathlib import Path

    from gigaevo.npu import rewrite_search as search

    run = search.ProfileSearch.__new__(search.ProfileSearch)
    run.args = SimpleNamespace(arm="profiler", candidates=1, repetition=1, skill_dir=tmp_path)
    run.root = tmp_path
    run.pop = search.RewritePopulation()
    run.guide = "preserve the frozen workload"
    problem = Path(search.REPO) / "problems/pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax"
    run.baseline = (problem / "initial_programs/baseline.py").read_text()
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared/optimization_catalog.md").write_text("Native rules")
    search.save(tmp_path / "started.json", {"epoch": 0})
    child = run.baseline.replace("out[:] = result", "out[:] = pypto.add(result, 0.0)")
    return run, child, []


async def capture(tmp_path, child, codes, record):
    """The capture of one record: an interpretation without leaves, bound to the record's source, and a
    report whose one count tells the candidate from its parent.
    """
    from gigaevo.npu import rewrite_search as search

    codes.append(record["code"])
    folder = tmp_path / "captures" / record["id"]
    report = {
        "source_sha256": hashlib.sha256(record["code"].encode()).hexdigest(),
        "kernels": [],
    }
    search.save(folder / "pypto_interpretation.json", report)
    count = 2 if record["code"] == child else 1
    runners = {"cann": {"status": "completed", "metrics": {"kernel_count": count}}}
    search.save(folder / "profile_report.json", {"runners": runners})
    return folder, report


async def measured(child, code, folder, preflight, **kwargs):
    """The measurement of one source; the candidate is the slower one.
    """
    from gigaevo.npu import rewrite_search as search

    metrics = {"is_valid": 1, "device_span_us": 110 if code == child else 100}
    search.save(folder / "result.json", {"metrics": metrics})
    return metrics


async def answered(child, schema, messages, directory, label):
    """The model's answer to each request: one idea, its implementation, a review worth following up.
    """
    evidence = {
        "evidence_id": "cann",
        "metric": "kernel_count",
        "value": 2 if label == "rewrite_review" else 1,
    }
    if label == "ideas":
        return schema(
            ideas=[
                dict(
                    id="edit",
                    kind="structural_rewrite",
                    summary="Change the epilogue",
                    rationale="Inspect dispatch",
                    expected_effect="Reduce latency",
                    risks="Extra operation",
                    evidence=[evidence],
                )
            ]
        )
    if label == "author":
        return schema(idea_id="edit", code=child, explanation="Modify epilogue")
    assert label == "rewrite_review"
    return schema(
        worth_refining=True,
        rationale="Try a smaller tile",
        followup_ideas=["Retile the changed epilogue"],
        evidence=[evidence],
    )


def test_guided_rewrite_reviews_the_child_and_resumes(tmp_path, monkeypatch):
    """Exercise both decisions with deterministic device and model responses.
    """
    import asyncio
    from functools import partial
    from unittest.mock import AsyncMock

    from langchain_core.messages import AIMessage

    from gigaevo.npu import rewrite_search as search

    run, child, captured = guided_search(tmp_path)
    monkeypatch.setattr(run, "capture", partial(capture, tmp_path, child, captured))
    monkeypatch.setattr(run, "evaluate", partial(measured, child))
    monkeypatch.setattr(run, "output", partial(answered, child))
    monkeypatch.setattr(
        run, "invoke_model", AsyncMock(return_value=AIMessage(content="Inspected"))
    )

    asyncio.run(run.run())
    assert captured == [run.baseline, child]
    assert run.pop.champion()["code"] == run.baseline
    assert run.pop.records[1]["id"] in run.pop.lineages
    assert search.read(tmp_path / "recheck.json")["speedup"] == 1.0
    asyncio.run(run.run())
    assert captured == [run.baseline, child]


def test_profile_mode_accepts_shipped_scaffolds_and_freezes_host_wrappers():
    import ast
    from pathlib import Path

    from gigaevo.npu.rewrite_population import validate_rewrite_contract

    problems = Path(__file__).resolve().parents[2] / "problems"
    for baseline in sorted(problems.glob("pypto*/initial_programs/baseline.py")):
        source = baseline.read_text()
        validate_rewrite_contract(source, source)

    mha_baseline = (
        problems / "pypto_bench_flash_attention_mha/initial_programs/baseline.py"
    )
    if not mha_baseline.is_file():
        pytest.skip("problem baseline not present")
    source = mha_baseline.read_text()
    tree = ast.parse(source)
    wrapper = next(
        node
        for node in tree.body
        if getattr(node, "name", None) == "flash_attention_mha_wrapper"
    )
    wrapper.body.append(ast.Pass())
    with pytest.raises(ValueError, match="host helper"):
        validate_rewrite_contract(source, ast.unparse(tree))


def test_native_output_stays_out_of_worker_protocol(tmp_path):
    import os
    from pathlib import Path
    import struct
    import subprocess
    import sys

    import cloudpickle

    runner = (
        Path(__file__).resolve().parents[2]
        / "gigaevo/programs/stages/python_executors/exec_runner.py"
    )
    code = "import os\nos.write(1, b'native log\\n')\ndef entrypoint(): return 42"
    request = cloudpickle.dumps({"code": code, "function_name": "entrypoint"})
    native_log = tmp_path / "native.log"
    result = subprocess.run(
        [sys.executable, "-u", runner, "--worker"],
        input=struct.pack(">I", len(request)) + request,
        env={**os.environ, "GIGAEVO_EXEC_NATIVE_LOG": str(native_log)},
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert struct.unpack(">I", result.stdout[:4]) == (len(result.stdout) - 4,)
    assert cloudpickle.loads(result.stdout[4:]) == 42
    assert native_log.read_text() == "native log\n"
