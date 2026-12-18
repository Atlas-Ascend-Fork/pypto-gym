# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""A failed idea stays reusable in the profile-guided search, and the model is told how it failed.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from gigaevo.npu import rewrite_search
from gigaevo.npu.rewrite_contract import IdeaBatch, SourceProposal
from gigaevo.npu.rewrite_population import RewritePopulation
from gigaevo.npu.rewrite_search import (
    ProfileSearch,
    error_line,
    failure_reason,
    prepared_failure,
)

ROOT = Path(__file__).resolve().parents[2]
BASELINE = (
    ROOT
    / "problems/pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax/initial_programs/baseline.py"
).read_text()
CANDIDATE = BASELINE.replace("BN_VEC_N = 32", "BN_VEC_N = 64")
COMPILE_ERROR = (
    "Traceback (most recent call last):\n"
    '  File "/x/diagnostics.py", line 352, in error\n'
    "    raise RenderedParserError(node, message) from None\n"
    "pypto.error.RenderedParserError: CHECK FAILED: ErrCode: F0000A! Enum: "
    "ExternalError::DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED\n"
    "operand1 dim[0] = -1. Dynamic shape tensors are not allowed as operation operands."
)
L0B_ERROR = (
    "pypto.error.FeError: ErrCode: F40005! Enum: TensorErr::TENSOR_MEMORY_ALLOCATION."
)
SEGFAULT = (
    "segment fault !!!\n"
    "libtile_fwk_interface.so(npu::tile_fwk::OoOScheduler::InitOpViewOps("
    "npu::tile_fwk::Operation*)+0x188) [0xfffed41c7ca8]\n"
    "libtile_fwk_interface.so(npu::tile_fwk::OoOScheduler::Init(std::vector<...> const&))\n"
)


def idea(identifier, **more):
    return {
        "id": identifier,
        "kind": "structural_rewrite",
        "summary": "idea " + identifier,
        "rationale": "because",
        "expected_effect": "faster",
        "risks": "none",
        **more,
    }


def record(index, valid=True, **more):
    """A slot's record as the search writes it; index 0 is the seed.
    """
    row = {
        "index": index,
        "id": "seed" if index == 0 else f"{index:03d}-abc{index}",
        "parent_id": None if index == 0 else "seed",
        "kind": "seed" if index == 0 else "structural_rewrite",
        "valid": valid,
        "latency_us": 20.0 if index == 0 else (10.0 if valid else 0),
        "metrics": {},
    }
    if index:
        row.update(
            idea=idea(f"I{index}"),
            idea_batch=[idea(f"I{index}"), idea(f"U{index}")],
            followup_ideas=[],
            promising=False,
        )
    row.update(more)
    return row


def quiet(*args, **kwargs):
    """A status record that goes nowhere: the fixture's search keeps no status file.
    """
    return None


@pytest.fixture
def study(tmp_path):
    """The search with a population and no model: history and catalog only.
    """
    search = object.__new__(ProfileSearch)
    search.pop = RewritePopulation()
    search.root = tmp_path
    search.baseline = BASELINE
    search.args = SimpleNamespace(arm="control", candidates=3, atol=1e-2, rtol=0.0, device=0)
    search.status = quiet
    return search


def test_an_idea_of_a_failed_slot_stays_reusable_with_its_failure(study):
    """mla_prolog_v3: an idea that did not compile was rebound five times; the sixth attempt won.
    """
    study.pop.ingest(record(0))
    study.pop.ingest(record(1, valid=False, failure="invalid: " + L0B_ERROR))
    study.pop.ingest(
        record(3, correctness_disqualified=True, correctness_audit={"is_valid": 0})
    )
    catalog = {x["id"]: x for x in study.reusable_ideas()}
    failed = catalog["001-abc1/I1"]
    assert failed["selected"] is True
    assert failed["candidate_valid"] is False
    assert failed["candidate_failure"] == "invalid: " + L0B_ERROR
    sibling = catalog["001-abc1/U1"]  # proposed in the same batch, never implemented
    assert sibling["selected"] is False and "candidate_failure" not in sibling
    assert catalog["003-abc3/I3"]["candidate_failure"] == "correctness audit failed"
    assert catalog["003-abc3/I3"]["correctness_disqualified"] is True


def test_a_measured_candidate_s_ideas_carry_no_failure(study):
    study.pop.ingest(record(0))
    study.pop.ingest(record(1, followup_ideas=["Tune the vector row tile"]))
    catalog = study.reusable_ideas()
    assert [x["id"] for x in catalog] == [
        "001-abc1/I1",
        "001-abc1/U1",
        "001-abc1/followup_1",
    ]
    assert all(x["candidate_valid"] and "candidate_failure" not in x for x in catalog)


def test_the_history_says_how_an_idea_failed(study):
    study.pop.ingest(record(0))
    study.pop.ingest(record(1, valid=False, failure="invalid: " + error_line(COMPILE_ERROR)))
    study.pop.ingest(
        record(2, valid=False, kind="proposal_rejected", rejection_reason="Duplicate ids")
    )
    study.pop.ingest(record(3, correctness_disqualified=True))
    study.pop.ingest(record(4))
    view = {row["index"]: row for row in study.history_view()}
    assert "failure" not in view[0] and "failure" not in view[4]
    assert view[1]["failure"].startswith(
        "invalid: pypto.error.RenderedParserError: CHECK FAILED: ErrCode: F0000A!"
    )
    assert view[1]["failure"].endswith("operands.")
    assert view[2]["failure"] == "proposal rejected: Duplicate ids"
    assert view[3]["failure"] == "correctness audit failed"


def test_an_invalid_fitness_record_without_a_stored_reason_reads_its_metrics():
    reason = failure_reason(
        record(1, valid=False, metrics={"is_valid": 0.0, "compiler_error": COMPILE_ERROR})
    )
    assert reason.startswith("pypto.error.RenderedParserError")
    assert failure_reason(record(1)) is None
    assert failure_reason(record(2, valid=False)) == "invalid"


def test_the_last_error_is_kept_with_what_follows_it():
    line = error_line(COMPILE_ERROR)
    assert line.startswith("pypto.error.RenderedParserError")
    assert line.endswith("operands.")
    assert len(line) <= 240
    assert error_line("") == "invalid"
    assert error_line(None, "the correctness preflight failed") == (
        "the correctness preflight failed"
    )
    assert error_line("Module-level execution is forbidden") == (
        "Module-level execution is forbidden"
    )
    assert len(error_line("x" * 100 + "\nValueError: " + "y" * 500)) == 240


def test_the_kernel_framework_s_segfault_report_names_the_frame_it_died_in():
    assert error_line(SEGFAULT) == (
        "segment fault !!! libtile_fwk_interface.so(npu::tile_fwk::OoOScheduler::InitOpViewOps("
        "npu::tile_fwk::Operation*)+0x188) [0xfffed41c7ca8]"
    )
    assert prepared_failure(
        {
            "preflight_ok": False,
            "repair_attempts": [{"code": "a", "result": {"is_valid": 0.0, "worker_crashed": SEGFAULT}}],
        }
    ) == "invalid: " + error_line(SEGFAULT)


def test_a_preflight_failure_is_recorded_from_its_attempts():
    """Both attempts when a repair changed the reason; the one reason when it did not.
    """
    prepared = {
        "preflight_ok": False,
        "repair_attempts": [
            {"code": "a", "result": {"is_valid": 0.0, "compiler_error": COMPILE_ERROR}},
            {"code": "b", "result": {"is_valid": 0.0, "compiler_error": L0B_ERROR}},
        ],
    }
    assert prepared_failure(prepared) == (
        "invalid: " + error_line(COMPILE_ERROR) + "; after the repair: " + L0B_ERROR
    )
    same = {
        "preflight_ok": False,
        "repair_attempts": [
            {"code": "a", "result": {"is_valid": 0.0, "compiler_error": L0B_ERROR}},
            {"code": "b", "result": {"is_valid": 0.0, "compiler_error": L0B_ERROR}},
        ],
    }
    assert prepared_failure(same) == "invalid: " + L0B_ERROR
    # mla_prolog_v3, slot 32: the candidate segfaulted in the scheduler; its repair touched a frozen helper
    slot32 = {
        "preflight_ok": False,
        "repair_attempts": [
            {"code": "a", "result": {"is_valid": 0.0, "worker_crashed": SEGFAULT}},
            {
                "code": "b",
                "result": {
                    "is_valid": 0.0,
                    "contract_error": "Baseline host helper rope_3d must remain frozen",
                },
            },
        ],
    }
    assert prepared_failure(slot32) == (
        "invalid: " + error_line(SEGFAULT)
        + "; after the repair: Baseline host helper rope_3d must remain frozen"
    )
    assert (
        prepared_failure({"preflight_ok": False, "repair_intent_error": "gone"})
        == "invalid: the repair removed the intended structural rewrite"
    )
    assert prepared_failure({"preflight_ok": False, "duplicate_repair": True}) == (
        "invalid: the repaired source repeats one already evaluated"
    )
    assert prepared_failure({"preflight_ok": False}) == (
        "invalid: the correctness preflight failed"
    )


def proposals(study, answers):
    """The search's model replaced: `answers` is consumed per request, in order.
    """
    asked = []

    async def context(parent, folder):
        return [], study.root, None

    async def output(schema, messages, directory, label):
        asked.append((label, messages[-1].content))
        return answers.pop(0)

    study.context = context
    study.output = output
    return asked


def test_a_failed_idea_may_be_rebound(study):
    study.pop.ingest({**record(0), "code": BASELINE})
    study.pop.ingest(record(1, valid=False, metrics={"preflight_failed": 1.0}))
    asked = proposals(
        study,
        [
            IdeaBatch(ideas=[idea("K1-rebind", reused_idea_id="001-abc1/I1")]),
            SourceProposal(idea_id="K1-rebind", code=CANDIDATE, explanation="retiled"),
        ],
    )
    ideas, proposal = asyncio.run(
        study.proposal(study.pop.records[0], study.root / "candidates/001")
    )
    assert [x["id"] for x in ideas["ideas"]] == ["K1-rebind"]
    assert proposal.idea_id == "K1-rebind"
    assert [label for label, _ in asked] == ["ideas", "author"]


def test_an_idea_outside_the_catalog_is_refused_and_asked_again(study):
    study.pop.ingest({**record(0), "code": BASELINE})
    proposals(
        study,
        [
            IdeaBatch(ideas=[idea("K1", reused_idea_id="999-nosuch/I9")]),
            IdeaBatch(ideas=[idea("N1")]),
            SourceProposal(idea_id="N1", code=CANDIDATE, explanation="a parameter edit"),
        ],
    )
    folder = study.root / "candidates/001"
    ideas, proposal = asyncio.run(study.proposal(study.pop.records[0], folder))
    assert [x["id"] for x in ideas["ideas"]] == ["N1"]
    assert proposal.code == CANDIDATE
    assert "not in this arm's idea catalog" in (folder / "rejected_ideas_0.json").read_text()


def test_an_idea_of_a_measured_candidate_is_still_rebound(study):
    study.pop.ingest({**record(0), "code": BASELINE})
    study.pop.ingest(record(1))
    asked = proposals(
        study,
        [
            IdeaBatch(ideas=[idea("K1-rebind", reused_idea_id="001-abc1/I1")]),
            SourceProposal(idea_id="K1-rebind", code=CANDIDATE, explanation="rebound"),
        ],
    )
    ideas, proposal = asyncio.run(
        study.proposal(study.pop.records[0], study.root / "candidates/001")
    )
    assert [x["id"] for x in ideas["ideas"]] == ["K1-rebind"]
    assert proposal.idea_id == "K1-rebind"
    assert [label for label, _ in asked] == ["ideas", "author"]


def test_the_model_is_told_how_a_failed_idea_may_be_tried_again():
    source = Path(rewrite_search.__file__).read_text()
    assert "only with a change that answers it" in source  # over the catalog
    assert "only with a change that answers that failure" in source  # in the idea request
