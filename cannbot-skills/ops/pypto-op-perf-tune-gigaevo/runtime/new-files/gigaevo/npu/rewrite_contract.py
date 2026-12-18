# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Small JSON contracts for full-source PyPTO population search.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(Record):
    evidence_id: str
    metric: str
    value: float


class Idea(Record):
    id: str
    kind: Literal["parameter_tuning", "structural_rewrite"]
    summary: str
    rationale: str
    expected_effect: str
    risks: str
    evidence: list[Evidence] = Field(default_factory=list)
    reused_idea_id: str = ""


class IdeaBatch(Record):
    ideas: list[Idea] = Field(min_length=1, max_length=3)


class SourceProposal(Record):
    idea_id: str
    code: str
    explanation: str
    abandon_lineage: bool = False


class RewriteReview(Record):
    worth_refining: bool
    rationale: str
    followup_ideas: list[str] = Field(default_factory=list, max_length=3)
    evidence: list[Evidence] = Field(default_factory=list)


def _cited_facts(artifact) -> dict:
    """The records of the capture that an idea may cite, by evidence id.
    """
    import json

    from gigaevo.npu.profile_tools import ProfileArtifactTools
    from gigaevo.npu.rewrite_population import capture_summary_evidence

    records = list(ProfileArtifactTools(artifact).query_profile_evidence()["records"])
    records += capture_summary_evidence(
        json.loads((artifact / "profile_report.json").read_text())
    )
    facts = {}
    for record in records:
        facts[record["evidence_id"]] = record
    return facts


def validate_evidence(items, artifact, source):
    import hashlib
    import json
    import math

    interpretation = json.loads((artifact / "pypto_interpretation.json").read_text())
    if interpretation["source_sha256"] != hashlib.sha256(source.encode()).hexdigest():
        raise ValueError("Evidence belongs to a different program")
    facts = _cited_facts(artifact)
    for item in items:
        if not item.evidence:
            raise ValueError(
                "Profile idea needs at least one current-capture metric citation"
            )
        for fact in item.evidence:
            actual = facts.get(fact.evidence_id, {}).get(fact.metric)
            if not isinstance(actual, (float, int)) or not math.isfinite(actual):
                raise ValueError(
                    "Unrecognized current metric citation: "
                    + fact.evidence_id
                    + "/"
                    + fact.metric
                )
            if not math.isfinite(fact.value) or abs(actual - fact.value) > max(
                0.001, abs(actual) * 0.005
            ):
                raise ValueError(
                    f"Incorrect metric citation {fact.evidence_id}/{fact.metric}: stated {fact.value}, actual {actual}"
                )
