# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Campaign state (internal): dumb storage + gates.

- original_baseline: frozen at creation, RUNNABLE forever (candidate work
  is reversible enable files)
- current_baseline = original + ACTIVE promoted enables; advances only on
  PROMOTE; a promote may SUPERSEDE older ones (retired, evidence kept,
  revision bumps); the replacement set is declared at measure and the A/B
  proves exactly what promote installs
- statuses: OPEN / REJECTED / PROMOTED / SUPERSEDED / CLOSED; verdicts
  are separate, NOT_PROVEN and INCONCLUSIVE are terminal (retry = a new
  candidate)
- every PROMOTE sets needs_reanalysis; the headline comes only from the
  ONE final A/B

Full evidence stays on disk next to the candidate; the campaign stores
only what lifecycle gates read.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os

from _lib import SkillError
from _lib import benchmark as benchmark_lib

FORMAT = "pypto-model-opt/campaign/v2"
CANDIDATE_CLASSES = ("NEW_REGION", "EXTEND_REGION", "MERGE_REGIONS",
                     "REWRITE_REGION", "NON_FUSION_REWRITE")


def campaign_path(work_dir):
    return os.path.join(work_dir, "campaign.json")


def load(work_dir):
    p = campaign_path(work_dir)
    if not os.path.exists(p):
        raise SkillError(f"no campaign at {p} — run `run.py analyze --work-dir "
                         f"{work_dir}` first (baseline preparation + analysis)")
    with open(p) as f:
        return json.load(f)


def load_if_exists(work_dir):
    p = campaign_path(work_dir)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def save(work_dir, c):
    """Atomic write: an interrupted save must never truncate the ledger."""
    p = campaign_path(work_dir)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(c, f, indent=1)
    os.replace(tmp, p)


@dataclasses.dataclass(frozen=True)
class BaselineSpec:
    """Frozen original_baseline inputs: execution identity + tolerance.
    stage / mode / cache / steps / warmup / emit / policy are frozen at
    creation (flags over defaults); the policy is stored FULLY RESOLVED —
    later code-default changes cannot affect existing campaigns.
    """

    adapter: str
    adapter_args: list
    repo_enable: str
    default_path: object
    atol: float
    rtol: float
    stage: str = "decode"
    policy: dict = dataclasses.field(default_factory=dict)
    mode: str = "default"
    cache: str | None = None
    steps: int = 20
    warmup: int = 3
    emit_tokens: int = 32


def validate_tolerance(atol, rtol):
    """Negative/NaN/inf tolerance is refused — it cannot anchor a correctness comparison."""
    for name, v in (("atol", atol), ("rtol", rtol)):
        if v is None:
            continue
        v = float(v)
        if math.isnan(v) or math.isinf(v) or v < 0:
            raise SkillError(f"invalid {name}={v}: the campaign tolerance "
                             "must be a finite non-negative number")


def create(work_dir, model, spec, repo=None):
    """Create campaign.json; tolerance, repo, stage, settings and the RESOLVED policy are frozen here at
    creation.
    """
    validate_tolerance(spec.atol, spec.rtol)
    c = {
        "format": FORMAT,
        "model": model,
        "repo": os.path.abspath(repo) if repo else None,
        "original_baseline": {
            "execution": {
                "adapter": os.path.abspath(spec.adapter),
                "adapter_sha": file_sha(spec.adapter),
                "adapter_args": list(spec.adapter_args),
                "repo_enable": spec.repo_enable,   # relative to work_dir
                "repo_enable_sha": file_sha(
                    os.path.join(work_dir, spec.repo_enable)),
                # tolerance — fixed at creation
                "atol": spec.atol, "rtol": spec.rtol,
                # policy — fully resolved at creation
                "ab_policy": benchmark_lib.resolve_policy(spec.policy),
                # stage + settings — frozen at creation
                "stage": spec.stage or "decode",
                "mode": spec.mode or "default",
                "cache_request": spec.cache,
                "steps": spec.steps, "warmup": spec.warmup,
                "emit_tokens": spec.emit_tokens,
                "cache": None,                     # observed — pinned later
                "dtype": None, "device_set": None, "prompt_len": None,
                "pinned": False,
            },
            "default_path": spec.default_path,
        },
        "current_configuration": {"promoted": [], "revision": 0},
        "latest_analysis": None,
        "needs_reanalysis": False,
        "candidates": [],
        "final": None,
    }
    save(work_dir, c)
    return c


def file_sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    except OSError:
        return None


# ------------------------------------------------------------------ candidates
def get_candidate(c, cid):
    e = next((x for x in c["candidates"] if x["id"] == cid), None)
    if e is None:
        raise SkillError(f"unknown candidate {cid}")
    return e


def find_open_duplicate(c, cls, target):
    """The OPEN candidate with the same class+target (idempotent resume)."""
    open_same = [x for x in c["candidates"] if x["status"] == "OPEN"]
    m = [x for x in open_same if x["class"] == cls and x["target"] == target]
    return m[-1] if m else None


def new_candidate(c, cls, target, enable_rel=None, depends_on=None):
    cand = {"id": f"c{len(c['candidates']) + 1}", "class": cls, "target": target,
            "status": "OPEN", "enable": enable_rel,
            "depends_on": list(depends_on) if depends_on else None,
            "validation": None, "measurement": None, "reason": None}
    c["candidates"].append(cand)
    return cand


def record_validation(cand, validation):
    """Keep only the validation kind (full evidence: validation.json on disk)."""
    cand["validation"] = validation.get("kind")


def record_measurement(cand, ab):
    """PROVEN and INVALID stay OPEN; NOT_PROVEN and INCONCLUSIVE are terminal (REJECTED)."""
    verdict = ab.get("verdict")
    cand["measurement"] = {"verdict": verdict, "gain_pct": ab.get("gain_pct")}
    if verdict == "NOT_PROVEN":
        cand["status"] = "REJECTED"
        cand["reason"] = (f"NOT_PROVEN (gain {ab.get('gain_pct')}% vs noise band "
                          f"{2 * (ab.get('noise_pct') or 0):.2f}%)")
    elif verdict == "INCONCLUSIVE":
        cand["status"] = "REJECTED"
        cand["reason"] = ("INCONCLUSIVE (rounds disagreed or still ambiguous "
                          "after the one confirmation round) — terminal")


def close_candidate(c, cid, reason):
    """Terminal close of an OPEN candidate with a recorded reason; never re-measured or promoted."""
    cand = get_candidate(c, cid)
    if cand["status"] != "OPEN":
        raise SkillError(f"{cid} is {cand['status']} — only an OPEN "
                         "candidate can be closed (a terminal outcome "
                         "needs no close)")
    reason = (reason or "").strip()
    if not reason:
        raise SkillError("close needs a non-empty --reason — the final "
                         "report cites it (why the direction is abandoned)")
    cand["status"] = "CLOSED"
    cand["reason"] = reason
    return cand


# ---------------------------------------------------------------------- gates
def ensure_not_finalized(c):
    if c.get("final"):
        raise SkillError("campaign is FINALIZED — start a new campaign (new work "
                         "dir) for further work")


def ensure_analyzed(c):
    """Hard rule: after every PROMOTE a fresh analyze must run before the next candidate is measured (no
    candidate selection from stale profiles).
    """
    if c.get("needs_reanalysis"):
        raise SkillError("needs_reanalysis=true: run `run.py analyze` (fresh "
                         "profile of the CURRENT configuration) before measuring "
                         "the next candidate")


def _canon(kind, v):
    """Normalize spellings of the same value (bfloat16 == torch.bfloat16); never equates different values."""
    s = str(v).strip()
    if kind == "dtype":
        return s.lower().removeprefix("torch.")
    if kind == "cache":
        t = "".join(c for c in s.lower() if c.isalnum()).replace("cache", "")
        return t or s.lower()
    if kind == "device_set":
        return tuple(sorted(map(str, v)))
    return s.lower()


_PIN_KEYS = ("mode", "cache", "dtype", "device_set", "prompt_len",
             "steps", "warmup", "emit_tokens", "stage")


def pin_execution(c, observed, plan):
    """Pin mode/cache + observed facts at the FIRST measure (the tolerance is fixed at creation)."""
    ex = c["original_baseline"]["execution"]
    ex.update({"mode": plan.mode if plan.mode is not None
               else observed.get("mode"),
               "cache": observed.get("cache"),       # observed (report vocab)
               "cache_request": plan.cache,          # None|static|dynamic (CLI)
               "dtype": observed.get("dtype"),
               "device_set": observed.get("device_set"),
               "prompt_len": observed.get("prompt_len"),
               "steps": plan.steps, "warmup": plan.warmup,
               "emit_tokens": plan.emit_tokens,
               "stage": getattr(plan, "stage", "decode") or "decode",
               "pinned": True})
    return ex


def execution_drift(c, observed):
    """Drift issues vs the frozen measurement config (empty = consistent)."""
    ex = c["original_baseline"]["execution"]
    issues = []
    for key in _PIN_KEYS:
        want, got = ex.get(key), observed.get(key)
        if want is not None and got is not None and _canon(key, want) != _canon(key, got):
            issues.append(f"configuration drift: {key} {got} != frozen {want}")
    return issues


# --------------------------------------------------------------------- promote
def baseline_revision(c):
    """Monotonic baseline revision; a candidate promotes only against the revision it was measured on."""
    cc = c["current_configuration"]
    return cc.get("revision", len(cc["promoted"]))


def _dependency_closure(c, cid):
    """Direct + transitive depends_on closure over the ledger."""
    seen, stack = set(), list((get_candidate(c, cid).get("depends_on")
                                if cid is not None else None) or [])
    while stack:
        dep = stack.pop()
        if dep in seen:
            continue
        seen.add(dep)
        dep_cand = next((x for x in c["candidates"] if x["id"] == dep), None)
        if dep_cand is not None:
            stack.extend(dep_cand.get("depends_on") or [])
    return seen


def promote(c, work_dir, cand, enable_path, supersedes=()):
    """Promote the exact PROVEN candidate; supersedes must equal the declared set; active dependencies are
    protected.
    """
    supersedes = list(dict.fromkeys(supersedes))
    if cand["status"] != "OPEN":
        raise SkillError(f"{cand['id']} is {cand['status']} — only OPEN candidates "
                         "with a PROVEN measurement promote")
    m = cand.get("measurement") or {}
    if m.get("verdict") != "PROVEN":
        raise SkillError(f"{cand['id']} measurement verdict is {m.get('verdict')} — "
                         "only a PROVEN candidate measurement promotes")
    rev = baseline_revision(c)
    if cand.get("baseline_revision") != rev:
        raise SkillError(f"{cand['id']} was measured against an older current "
                         "baseline — re-measure it after re-analysis")
    cc = c["current_configuration"]
    # nothing that must keep working afterwards may depend on what is
    # being superseded
    required_by = {cand["id"]: _dependency_closure(c, cand["id"])}
    for other in c["candidates"]:
        if other["id"] == cand["id"] or other["id"] in supersedes:
            continue
        if other["status"] in ("PROMOTED", "OPEN"):
            required_by[other["id"]] = _dependency_closure(c, other["id"])
    for sid in supersedes:
        old = get_candidate(c, sid)
        if old is cand:
            raise SkillError("a candidate cannot supersede itself")
        if old["status"] != "PROMOTED":
            raise SkillError(f"cannot supersede {sid}: it is {old['status']} — "
                             "only a PROMOTED candidate can be superseded")
        for owner, deps in sorted(required_by.items()):
            if sid in deps:
                raise SkillError(
                    f"cannot supersede {sid}: {owner} depends on it "
                    "(directly or transitively) — resolve the dependent "
                    "candidate first (re-measure it without the "
                    "dependency, or supersede it too)")
    for sid in supersedes:
        old = get_candidate(c, sid)
        cc["promoted"] = [p for p in cc["promoted"] if p["id"] != sid]
        old["status"] = "SUPERSEDED"
        old["superseded_by"] = cand["id"]
    cand["status"] = "PROMOTED"
    if supersedes:
        cand.setdefault("supersedes", []).extend(supersedes)
    cc["promoted"].append(
        {"id": cand["id"], "enable": os.path.relpath(enable_path, work_dir),
         "sha": file_sha(enable_path)})
    cc["revision"] = rev + 1
    c["needs_reanalysis"] = True        # RE-ANALYZE before the next candidate
    return cc["promoted"][-1]


# ----------------------------------------------------------------- finalization
def classify(final_ab, path_class, path_valid):
    """GENERAL / PATH-SPECIFIC / NO PROVEN / INCONCLUSIVE from the final A/B + the path validity."""
    if final_ab is None:
        return "NO PROVEN MODEL-LEVEL IMPROVEMENT"
    if final_ab.get("verdict") == "INCONCLUSIVE":
        return "INCONCLUSIVE"
    if final_ab.get("verdict") != "PROVEN":
        return "NO PROVEN MODEL-LEVEL IMPROVEMENT"
    if path_class == "default":
        return "GENERAL MODEL-LEVEL IMPROVEMENT"
    if path_valid is True:
        return "PATH-SPECIFIC MODEL-LEVEL IMPROVEMENT"
    return "NO PROVEN MODEL-LEVEL IMPROVEMENT"


def build_final(c, final_ab, path):
    """Assemble final.json; a headline gain exists ONLY for a PROVEN A/B on a valid path."""
    classification = classify(final_ab, path.get("class"),
                              path.get("semantically_valid"))
    headline = final_ab.get("gain_pct") if (
        final_ab and final_ab.get("verdict") == "PROVEN"
        and classification in ("GENERAL MODEL-LEVEL IMPROVEMENT",
                               "PATH-SPECIFIC MODEL-LEVEL IMPROVEMENT")) else None
    return {
        "model": c["model"],
        "classification": classification,
        "headline_gain_pct": headline,
        "path": {"class": path.get("class"),
                 "semantically_valid": path.get("semantically_valid")},
        "final_ab": (None if not final_ab else {
            "verdict": final_ab.get("verdict"),
            "baseline_median": final_ab.get("baseline_median"),
            "final_median": final_ab.get("candidate_median"),
            "gain_pct": final_ab.get("gain_pct"),
            "noise_pct": final_ab.get("noise_pct"),
            "positive_pairs": final_ab.get("positive_pairs"),
            "n_pairs": final_ab.get("n_pairs"),
            # stage + its metric — never an assumed decode ms/token
            "stage": final_ab.get("stage"),
            "metric": final_ab.get("metric"),
        }),
        "promoted": [p["id"] for p in c["current_configuration"]["promoted"]],
        "candidates": [{"id": x["id"], "class": x["class"], "target": x["target"],
                        "status": x["status"],
                        "verdict": (x.get("measurement") or {}).get("verdict"),
                        "gain_pct": (x.get("measurement") or {}).get("gain_pct"),
                        "reason": x.get("reason")}
                       for x in c["candidates"]],
    }
