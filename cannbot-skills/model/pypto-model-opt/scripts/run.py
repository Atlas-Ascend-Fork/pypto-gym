#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""pypto-model-opt — the public entry point.

Agent thinks; tooling verifies.  Five transitions; everything else only
proves validity:

    run.py analyze   # first run: baseline preparation (discover + verify
                     # repository optimizations in fresh processes); every
                     # run: factual analysis of the CURRENT configuration
    run.py measure   # VALIDATE then BENCHMARK (the campaign's frozen
                     # A/B policy);
                     # NOT_PROVEN/INCONCLUSIVE reject the candidate (terminal)
    run.py promote   # mark the PROVEN measured wiring promoted (PROVEN +
                     # unchanged SHA); advances the baseline, forces
                     # re-analysis
    run.py close     # terminal close of an OPEN candidate: abandoned
                     # with an explicit reason (evidence kept)
    run.py finalize  # pre-timing ORIGINAL-vs-FINAL validation, ONE fresh
                     # final A/B + classification + final.json

The candidate enable-file contract (enable(model) + a proof counter) and the
work-dir layout are documented in SKILL.md.  Everything under _lib/ and the
hidden `_cell` subcommand are internal implementation.
"""
from __future__ import annotations

import argparse
import builtins
import dataclasses
import gc
import json
import logging
import os
import shutil
import sys
from typing import NamedTuple

from _lib import SkillError
from _lib import adapter as adapter_lib
from _lib import analysis as analysis_lib
from _lib import benchmark as benchmark_lib
from _lib import campaign as campaign_lib
from _lib import enable as enable_lib
from _lib import profile as profile_lib

RUN_PY = os.path.abspath(__file__)

log = logging.getLogger("pypto-model-opt")


class CliExit(builtins.SystemExit):
    """Terminating CLI outcome (stderr message or bare code); a SystemExit subclass so broad handlers
    propagate it untouched.
    """

    def __init__(self, message=None, code=1):
        super().__init__(message if message is not None else code)


def _setup_logging():
    """CLI output goes to stdout, one bare message per line."""
    if log.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


# ------------------------------------------------------------------- helpers
def _repo_enable_path(work_dir, c):
    rel = c["original_baseline"]["execution"].get("repo_enable") or "repo_enable.json"
    p = os.path.join(work_dir, rel)
    if not os.path.exists(p):
        raise CliExit(f"repo enable file missing: {p} — the frozen baseline "
                      "wiring is required for every comparison; restore it or "
                      "start a new campaign")
    return p


def _assert_campaign_files(wd, c):
    """Campaign integrity (every command): frozen adapter, repo enable and promoted enables must exist and
    match their frozen SHAs."""
    ex = c["original_baseline"]["execution"]
    if not os.path.exists(ex["adapter"]):
        raise CliExit(f"frozen adapter missing: {ex['adapter']}")
    sha = campaign_lib.file_sha(ex["adapter"])
    if ex.get("adapter_sha") and sha and ex["adapter_sha"] != sha:
        raise CliExit(f"frozen adapter changed: {ex['adapter']} (sha {sha} != "
                      f"frozen {ex['adapter_sha']}) — restore it or start a "
                      "new campaign")
    rp = _repo_enable_path(wd, c)
    rsha = campaign_lib.file_sha(rp)
    if ex.get("repo_enable_sha") and rsha and ex["repo_enable_sha"] != rsha:
        raise CliExit(f"repo enable file changed: {rp} — restore it or start "
                      "a new campaign deliberately")
    for p in c["current_configuration"]["promoted"]:
        f = os.path.join(wd, p["enable"])
        if not os.path.exists(f):
            raise CliExit(f"promoted enable file missing: {f}")
        sha = campaign_lib.file_sha(f)
        if p.get("sha") and sha and p["sha"] != sha:
            raise CliExit(f"promoted enable file changed since promotion: {f} "
                          "— restore it or re-promote deliberately")
        # promoted ids must exist (the lookup is the ledger gate) and still
        # match their FULL implementation snapshot, not only enable.py
        cand = campaign_lib.get_candidate(c, p["id"])
        cand_dir = os.path.join(wd, "candidates", p["id"])
        if os.path.exists(os.path.join(cand_dir,
                                       enable_lib.SNAPSHOT_FILENAME)):
            ok, issues = enable_lib.verify_implementation_snapshot(cand_dir)
        else:
            # snapshot file lost: fall back to the ledger's measurement-
            # bound manifest sha (original files pass, any edit refuses)
            ok, issues = enable_lib.matches_bound_manifest(
                cand_dir, cand.get("impl_manifest_sha"))
        if not ok:
            raise CliExit(
                f"promoted candidate {p['id']} implementation changed "
                f"since its measurement: {'; '.join(issues)} — restore "
                "it or re-measure/re-promote deliberately")


def _next_analysis_dir(work_dir):
    base = os.path.join(work_dir, "analysis")
    n = 0
    if os.path.isdir(base):
        nums = [int(d) for d in os.listdir(base) if d.isdigit()]
        n = max(nums) if nums else 0
    out = os.path.join(base, f"{n + 1:03d}")
    os.makedirs(out, exist_ok=True)
    return out, f"analysis/{n + 1:03d}/analysis.json"


CellPlan = benchmark_lib.CellPlan


def _campaign_policy(c):
    """The campaign's FROZEN A/B policy; a partial record falls back to resolve_policy defaults."""
    return benchmark_lib.resolve_policy(
        c["original_baseline"]["execution"].get("ab_policy"))


def _cell(report_file, plan):
    return benchmark_lib.cell_argv(RUN_PY, plan, report_file)


# -------------------------------------------------------------------- analyze
def cmd_analyze(a, rest):
    wd = a.work_dir
    os.makedirs(wd, exist_ok=True)
    campaign = campaign_lib.load_if_exists(wd)
    out_dir, rel = _next_analysis_dir(wd)

    if campaign is None:
        analyze_baseline(a, rest, wd, out_dir, rel)
    else:
        # ---- re-analysis: frozen adapter/args/repo only (CLI ignored)
        _assert_campaign_files(wd, campaign)
        frozen_args = list(
            campaign["original_baseline"]["execution"]["adapter_args"])
        if list(rest) != frozen_args:
            log.info(f"[analysis] using the FROZEN campaign adapter args "
                     f"{frozen_args} (CLI adapter args ignored: {rest})")
        analyze_frozen(a, wd, campaign, out_dir, rel)

    log.info(f"\nanalysis -> {os.path.join(wd, rel)} (+trace/regions)")
    log.info("Next: the agent chooses ONE candidate (references/"
             "optimization-workflow.md), then `run.py measure`.")


def _resolve_policy_flags(a):
    """Explicit policy overrides from the analyze CLI (creation only), validated; None flags omitted."""
    pol = {}
    if getattr(a, "repeats", None) is not None:
        if a.repeats < 2:
            raise CliExit("--repeats must be >= 2 (a MAD needs more than "
                          "one run per side)")
        pol["repeats"] = int(a.repeats)
    if getattr(a, "noise_mult", None) is not None:
        if a.noise_mult <= 0:
            raise CliExit("--noise-mult must be > 0")
        pol["noise_mult"] = float(a.noise_mult)
    if getattr(a, "positive_frac", None) is not None:
        if not 0 < a.positive_frac <= 1:
            raise CliExit("--positive-frac must be in (0, 1]")
        pol["positive_frac"] = float(a.positive_frac)
    if getattr(a, "max_rounds", None) is not None:
        if a.max_rounds < 0:
            raise CliExit("--max-rounds must be >= 0")
        pol["max_rounds"] = int(a.max_rounds)
    return pol


def _resolve_tolerance(a):
    """Campaign tolerance from the analyze CLI; negative/NaN/inf values are refused up front."""
    atol = a.atol if getattr(a, "atol", None) is not None \
        else benchmark_lib.TOLERANCE["atol"]
    rtol = a.rtol if getattr(a, "rtol", None) is not None \
        else benchmark_lib.TOLERANCE["rtol"]
    try:
        campaign_lib.validate_tolerance(atol, rtol)
    except SkillError as e:
        raise CliExit(f"invalid tolerance: {e}") from None
    return atol, rtol


# creation-frozen measurement defaults (analyze + profile-plan fallback)
_DEFAULT_MEASURE_STEPS = 20
_DEFAULT_MEASURE_WARMUP = 3
_DEFAULT_MEASURE_EMIT = 32


def _resolve_creation_measure_config(a):
    """Resolve+validate the measurement settings at campaign creation (flags over skill defaults); frozen
    afterwards."""
    mode = getattr(a, "mode", None) or "default"
    cache = getattr(a, "cache", None)
    steps = a.steps if getattr(a, "steps", None) is not None \
        else _DEFAULT_MEASURE_STEPS
    warmup = a.warmup if getattr(a, "warmup", None) is not None \
        else _DEFAULT_MEASURE_WARMUP
    emit = a.emit_tokens if getattr(a, "emit_tokens", None) is not None \
        else _DEFAULT_MEASURE_EMIT
    if steps <= 0 or warmup < 1 or emit < 0:
        raise CliExit("invalid measurement configuration: steps > 0, "
                      "warmup >= 1 and emit_tokens >= 0 are required")
    return mode, cache, steps, warmup, emit


class BaselineInputs(NamedTuple):
    """Baseline-preparation outputs: adapter, namespace, repo root, repo-enable path, name, facts."""

    adapter: object
    ns: object
    repo: str | None
    enable_path: str
    name: str
    facts: dict


def _prepare_baseline_facts(a, rest, wd):
    """Load adapter/model + repo facts, then free the model — every cell builds its own copy (two resident
    models OOM)."""
    adapter = adapter_lib.load_adapter(a.adapter)
    ns = adapter_lib.adapter_args(adapter, rest)
    model, ctx = adapter.build(ns)
    repo = analysis_lib.find_repo(a.repo)
    enable_path = os.path.join(wd, "repo_enable.json")
    md = getattr(ns, "model_dir", None)
    # capture BEFORE the model is freed: the fallback name needs the
    # live model class
    name = os.path.basename(md) if md and os.path.basename(md) not in ("", ".") \
        else type(model).__name__
    log.info("[baseline preparation] repository optimizations: discover, "
             "verify (execution + outputs + state) on the CAMPAIGN "
             "trajectory, in isolated fresh processes ...")
    facts = analysis_lib.baseline_facts(repo, (adapter, ns, model, ctx),
                                        a.adapter)
    del model, ctx
    _release_device_memory()
    return BaselineInputs(adapter=adapter, ns=ns, repo=repo,
                          enable_path=enable_path, name=name, facts=facts)


def _collect_baseline_evidence(base_in, out_dir, baseline):
    """One rebuild for in-process evidence collection; the model is released on every path (try/finally)."""
    model, ctx = base_in.adapter.build(base_in.ns)
    try:
        if baseline["repo_enable"]["wired"]:
            with open(base_in.enable_path) as f:
                enable_lib.apply_repo_enable(model, json.load(f))
        return analysis_lib.collect_evidence(
            (base_in.adapter, base_in.ns, model, ctx), base_in.repo,
            out_dir, record=baseline)
    finally:
        del model, ctx
        _release_device_memory()


def analyze_baseline(a, rest, wd, out_dir, rel):
    """FIRST analyze: baseline preparation + freezing (original_baseline, stage, settings, policy) + the
    initial profile.
    """
    stage = getattr(a, "stage", None) or "decode"
    atol, rtol = _resolve_tolerance(a)
    policy = _resolve_policy_flags(a)
    mode, cache, steps, warmup, emit = _resolve_creation_measure_config(a)
    base_in = _prepare_baseline_facts(a, rest, wd)
    baseline = analysis_lib.verify_and_wire(
        base_in.facts, rest, base_in.enable_path,
        os.path.join(out_dir, "verify"), atol=atol, rtol=rtol,
        measure={"mode": mode, "cache": cache, "steps": steps,
                 "warmup": warmup, "emit_tokens": emit, "stage": stage})
    summary = _collect_baseline_evidence(base_in, out_dir, baseline)
    # the analyze-time model is released above; the profiling build must
    # not double device memory
    _attach_device_profile_safe(out_dir, summary, a.adapter, rest,
                                CellPlan(mode, cache, steps=steps,
                                         warmup=warmup,
                                         emit_tokens=emit,
                                         repo_enable=base_in.enable_path,
                                         stage=stage))
    with open(os.path.join(out_dir, "analysis.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    campaign = campaign_lib.create(
        wd, base_in.name,
        campaign_lib.BaselineSpec(
            a.adapter, rest, "repo_enable.json", summary["default_path"],
            atol, rtol, stage=stage, policy=policy, mode=mode, cache=cache,
            steps=steps, warmup=warmup, emit_tokens=emit),
        repo=base_in.repo)
    campaign["latest_analysis"] = rel
    campaign_lib.save(wd, campaign)
    wired = baseline["repo_enable"]["wired"]
    log.info(f"\ncampaign created: {wd}/campaign.json (original_baseline "
             f"frozen; measurement stage: {stage}, mode: {mode}, "
             f"steps: {steps}, warmup: {warmup}, emit: {emit}, "
             f"tolerance: {atol}/{rtol}; repo optimizations: "
             f"{len(wired)} verified-enabled, "
             f"{len(baseline['repo_enable']['unverified'])} "
             "unverified-not-enabled)")


def _frozen_profile_settings(ex):
    """The creation-frozen (stage, mode, cache) for re-analysis profiling — never silently decode."""
    return (ex.get("stage") or "decode", ex.get("mode") or "default",
            ex.get("cache_request"))


def _frozen_setting(ex, key, default):
    """One frozen measurement setting; None (pre-freeze) -> the default."""
    value = ex.get(key)
    return default if value is None else value


def _frozen_profile_plan(ex, repo_enable, enables):
    """The profiling cell plan on the creation-FROZEN workload shape — the A/B's exact trajectory (cache
    capacity and context positions)."""
    stage, mode, cache = _frozen_profile_settings(ex)
    return CellPlan(
        mode, cache, stage=stage, repo_enable=repo_enable,
        enables=tuple(enables),
        steps=_frozen_setting(ex, "steps", _DEFAULT_MEASURE_STEPS),
        warmup=_frozen_setting(ex, "warmup", _DEFAULT_MEASURE_WARMUP),
        emit_tokens=_frozen_setting(ex, "emit_tokens",
                                    _DEFAULT_MEASURE_EMIT))


def _ignored_frozen_flags(a, ex):
    """Analyze-time CLI flags that disagree with the frozen measurement settings (informational — the
    frozen values always win)."""
    pstage, pmode, pcache = _frozen_profile_settings(ex)
    ignored = []
    for flag, val, want in (
            ("stage", getattr(a, "stage", None), pstage),
            ("mode", getattr(a, "mode", None), pmode),
            ("cache", getattr(a, "cache", None), pcache),
            ("steps", getattr(a, "steps", None), ex.get("steps")),
            ("warmup", getattr(a, "warmup", None), ex.get("warmup")),
            ("emit-tokens", getattr(a, "emit_tokens", None),
             ex.get("emit_tokens")),
            ("atol", getattr(a, "atol", None), ex.get("atol")),
            ("rtol", getattr(a, "rtol", None), ex.get("rtol"))):
        if val is not None and str(val) != str(want):
            ignored.append(f"--{flag} {val}")
    return ignored


def analyze_frozen(a, wd, campaign, out_dir, rel):
    """Re-analysis of the CURRENT configuration: frozen adapter/args/repo, frozen repo-enable wiring and
    the promoted candidate enables applied.
    """
    ex = campaign["original_baseline"]["execution"]
    adapter = adapter_lib.load_adapter(ex["adapter"])
    frozen_args = list(ex["adapter_args"])
    ns = adapter_lib.adapter_args(adapter, frozen_args)
    model, ctx = adapter.build(ns)
    repo = campaign.get("repo")
    if a.repo and os.path.abspath(a.repo) != repo:
        log.info(f"[analysis] using the FROZEN campaign repo {repo} "
                 f"(CLI --repo ignored: {a.repo})")
    repo_enable = _repo_enable_path(wd, campaign)
    with open(repo_enable) as f:
        enable_lib.apply_repo_enable(model, json.load(f))
    promoted = [os.path.join(wd, p["enable"])
                for p in campaign["current_configuration"]["promoted"]]
    for f in promoted:
        fn, _ = enable_lib.load_enable(f)
        fn(model)
    if promoted:
        log.info(f"[analysis] current configuration includes {len(promoted)} "
                 "promoted candidate(s)")
    summary = analysis_lib.collect_evidence(
        (adapter, ns, model, ctx), repo, out_dir)
    ignored = _ignored_frozen_flags(a, ex)
    if ignored:
        log.info("[analysis] measurement settings are FROZEN on the "
                 f"campaign; CLI flags ignored: {', '.join(ignored)}")
    # free the re-analysis model BEFORE the profiling build (see
    # analyze_baseline)
    del model, ctx
    _release_device_memory()
    _attach_device_profile_safe(out_dir, summary, ex["adapter"],
                                frozen_args,
                                _frozen_profile_plan(ex, repo_enable,
                                                     promoted))
    with open(os.path.join(out_dir, "analysis.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    campaign["latest_analysis"] = rel
    campaign["needs_reanalysis"] = False
    campaign_lib.save(wd, campaign)


def _release_device_memory():
    """Best-effort gc + NPU cache release after the analyze-time model drop; never fatal."""
    gc.collect()
    try:
        import torch
        if getattr(torch, "npu", None) and hasattr(torch.npu, "empty_cache"):
            torch.npu.empty_cache()
    except Exception:            # noqa: BLE001 — release is best-effort
        pass


def _attach_device_profile_safe(out_dir, summary, adapter_path, rest, plan):
    """Attach the device profile, RECORDING availability and failure reasons — profiling must never block
    analyze."""
    try:
        _attach_device_profile(out_dir, summary, adapter_path, rest, plan)
    except (Exception, SkillError) as e:   # SkillError: SystemExit subclass
        # (terminal elsewhere) — downgraded to a recorded fact here
        reason = f"{type(e).__name__}: {str(e)[:300]}"
        summary["device_profile"] = {"available": False, "reason": reason}
        log.warning("device profile UNAVAILABLE (%s) — recorded in "
                    "analysis.json; not device-bottleneck evidence", reason)


def _attach_device_profile(out_dir, summary, adapter_path, rest, plan):
    """Measured device profile of the current configuration on the frozen workload shape (requires NPU)."""
    dp_dir = os.path.join(out_dir, "device_profile")
    trace = profile_lib.run_profile(dp_dir, adapter_path, rest, plan)
    profile_lib.normalize(trace, profile_lib.profile_units(plan),
                          os.path.join(out_dir, "device_profile.json"),
                          stage=getattr(plan, "stage", "decode"))
    summary["device_profile"] = "device_profile.json"


# -------------------------------------------------------------------- measure
def cmd_measure(a):
    wd = a.work_dir
    c = campaign_lib.load(wd)
    campaign_lib.ensure_not_finalized(c)
    campaign_lib.ensure_analyzed(c)
    _assert_campaign_files(wd, c)
    ex = c["original_baseline"]["execution"]

    # integrity gate: OPEN candidates' standing snapshots must match
    # (skip: the one re-measured here — stage_enable rebuilds it)
    cand = _resolve_measure_candidate(a, c)
    _assert_open_candidate_snapshots(wd, c, skip=cand["id"])
    declared = _resolve_declared_supersedes(a, c, cand)
    cand_enable = stage_enable(a, wd, c, cand)
    plan = resolve_measure_config(ex)

    # ---- Phase A: VALIDATE (before expensive timing)
    base, cand_plan = _measure_plans(wd, c, ex, plan, declared, cand_enable)
    val = _run_validation(wd, c, cand, base, cand_plan, declared)
    _pin_or_drift(wd, c, cand, val, base)

    # ---- Phase B: BENCHMARK (CURRENT_BASELINE vs the candidate side)
    pol = _campaign_policy(c)
    log.info(f"[benchmark] {cand['id']}: {pol['repeats']}+{pol['repeats']} "
             "interleaved fresh-process runs"
             + (" (REPLACEMENT: current baseline vs baseline − "
                + ", ".join(declared) + " + candidate)" if declared else ""))
    obs = val.get("observed") or {}
    fp = obs.get("fingerprint")
    if declared:
        # each side of a replacement A/B times its OWN validated
        # execution identity (the sides differ in the retired wiring)
        fp = {"baseline": fp, "candidate": obs.get("candidate_fingerprint")}
    ab = benchmark_lib.run_ab(_cell("{out}", base),
                              _cell("{out}", cand_plan),
                              os.path.join(wd, "candidates", cand["id"], "ab"),
                              policy=pol,
                              expected_impl=obs.get("impl"),
                              expected_fingerprint=fp,
                              declared=_declared_enable_paths(wd, c, declared)
                              or None)
    campaign_lib.record_measurement(cand, ab)
    # bind the completed result so promote installs exactly the measured
    # configuration: enable file, baseline revision, full manifest, replacement set
    cand["enable_sha"] = campaign_lib.file_sha(cand_enable)
    cand["baseline_revision"] = campaign_lib.baseline_revision(c)
    cand["declared_supersedes"] = list(declared)
    _assert_candidate_snapshot(wd, cand)
    cand["impl_manifest_sha"] = enable_lib.frozen_manifest_sha(
        os.path.join(wd, "candidates", cand["id"]))
    campaign_lib.save(wd, c)

    m = cand["measurement"]
    log.info(f"\n{cand['id']}: verdict={m['verdict']} gain={m['gain_pct']}% "
             f"(noise {ab.get('noise_pct')}%) status={cand['status']}")
    if m["verdict"] == "PROVEN":
        log.info(f"NEXT: `run.py promote --work-dir {wd} --id {cand['id']}`")
    elif m["verdict"] == "INCONCLUSIVE":
        log.info("INCONCLUSIVE is terminal — REJECTED; a retry needs a NEW "
                 "candidate (the one confirmation round was already used)")
    raise CliExit(code=0 if m["verdict"] == "PROVEN" else 1)


def _resolve_measure_candidate(a, c):
    """--id re-measures an OPEN candidate; otherwise a NEW one is created, with idempotent resume of an
    unmeasured duplicate."""
    if a.id:
        cand = campaign_lib.get_candidate(c, a.id)
        if cand["status"] != "OPEN":
            raise CliExit(f"{a.id} is {cand['status']} — create a NEW "
                          "candidate instead")
        if a.cls or a.target or a.depends_on:
            raise CliExit("--class/--target/--depends-on are only for NEW "
                          "candidates (--id omitted)")
        return cand
    if not a.cls or not a.target:
        raise CliExit("new candidates need --class <candidate class> and "
                      "--target <region>")
    # idempotent resume: a re-run whose OPEN candidate has no completed
    # measurement resumes THAT candidate; a completed one is protected
    prior = campaign_lib.find_open_duplicate(c, a.cls, a.target)
    if prior is not None:
        if a.depends_on:
            raise CliExit("--depends-on only applies to NEW candidates "
                          "(resuming an existing one)")
        if prior.get("measurement") is not None:
            raise CliExit(f"OPEN candidate {prior['id']} ({a.cls} / "
                          f"{a.target}) already has a completed measurement "
                          f"({prior['measurement'].get('verdict')}) — promote "
                          f"it, or re-measure it explicitly: measure --id "
                          f"{prior['id']}")
        log.info(f"[measure] resuming OPEN candidate {prior['id']} "
                 f"({a.cls} / {a.target}; stale evidence discarded — "
                 "no duplicate created)")
        return prior
    dep_ids = a.depends_on or []
    promoted_ids = {p["id"] for p in c["current_configuration"]["promoted"]}
    for dep in dep_ids:
        campaign_lib.get_candidate(c, dep)
        if dep not in promoted_ids:
            raise CliExit(f"--depends-on {dep}: not a currently promoted "
                          "candidate — a dependency must be part of the "
                          "measured baseline context")
    return campaign_lib.new_candidate(c, a.cls, a.target,
                                      depends_on=dep_ids or None)


def _resolve_declared_supersedes(a, c, cand):
    """Validate --supersedes ids (currently PROMOTED, never own dependencies); returns the sorted unique
    set."""
    declared = sorted(set(a.supersedes or ()))
    if not declared:
        return declared
    promoted_ids = {p["id"] for p in c["current_configuration"]["promoted"]}
    deps = set(cand.get("depends_on") or ())
    for sid in declared:
        campaign_lib.get_candidate(c, sid)          # unknown id -> refuse
        if sid not in promoted_ids:
            raise CliExit(f"--supersedes {sid}: not a currently promoted "
                          "candidate — only an applied wiring can be "
                          "replaced by this measurement")
        if sid in deps:
            raise CliExit(f"--supersedes {sid}: it is a dependency of this "
                          "candidate (--depends-on) — a candidate cannot "
                          "replace its own dependency")
    return declared


def _declared_enable_paths(wd, c, declared):
    """Enable-file paths of the declared replacement set (candidate ids in, frozen paths out)."""
    return tuple(os.path.join(wd, p["enable"])
                 for p in c["current_configuration"]["promoted"]
                 if p["id"] in declared)


def _measure_plans(wd, c, ex, plan, declared, cand_enable):
    """The A/B pair: baseline vs (promoted - declared) + candidate — exactly what promote installs."""
    context = [os.path.join(wd, p["enable"])
               for p in c["current_configuration"]["promoted"]]
    replacement_ctx = tuple(
        os.path.join(wd, p["enable"])
        for p in c["current_configuration"]["promoted"]
        if p["id"] not in declared)
    base = dataclasses.replace(plan, adapter=ex["adapter"],
                               adapter_args=tuple(ex["adapter_args"]),
                               repo_enable=_repo_enable_path(wd, c),
                               enables=tuple(context))
    cand_plan = dataclasses.replace(base, enables=replacement_ctx,
                                    proof_enables=(cand_enable,))
    return base, cand_plan


def _assert_open_candidate_snapshots(wd, c, skip=None):
    """Every OTHER OPEN candidate must still match its snapshot; skip exempts the one being re-measured."""
    for cand in c.get("candidates", []):
        if cand.get("status") != "OPEN" or cand["id"] == skip:
            continue
        if os.path.exists(os.path.join(wd, "candidates", cand["id"],
                                       enable_lib.SNAPSHOT_FILENAME)):
            _assert_candidate_snapshot(wd, cand)


def stage_enable(a, wd, c, cand):
    """Copy --enable into the candidate dir, DISCARD stale evidence and PERSIST the invalidation BEFORE
    the new snapshot is frozen; purge candidate-local bytecode caches.
    """
    cand_dir = os.path.join(wd, "candidates", cand["id"])
    os.makedirs(cand_dir, exist_ok=True)
    if a.enable:
        if not os.path.exists(a.enable):
            raise CliExit(f"--enable not found: {a.enable}")
        shutil.copyfile(a.enable, os.path.join(cand_dir, "enable.py"))
    cand_enable = os.path.join(cand_dir, "enable.py")
    if not os.path.exists(cand_enable):
        raise CliExit(f"no enable file: pass --enable (or re-measure with the "
                      f"existing {cand_enable})")
    cand["enable"] = os.path.join("candidates", cand["id"], "enable.py")
    # discard stale evidence BEFORE the new snapshot: an interrupted
    # re-measure must never leave an old PROVEN result promotable
    cand["validation"] = None
    cand["measurement"] = None
    cand["reason"] = None
    cand.pop("enable_sha", None)
    cand.pop("baseline_revision", None)
    cand.pop("impl_manifest_sha", None)
    cand.pop("declared_supersedes", None)
    campaign_lib.save(wd, c)
    # a stale .pyc must never execute against the freshly frozen source
    enable_lib.purge_bytecode_caches(cand_dir)
    # freeze the FULL implementation snapshot (enable.py + every
    # candidate-owned file) before benchmark execution
    enable_lib.save_implementation_snapshot(cand_dir, cand_enable)
    return cand_enable


def _assert_candidate_snapshot(wd, cand):
    """Implementation files must match the frozen snapshot, else execution/promotion is refused."""
    cand_dir = os.path.join(wd, "candidates", cand["id"])
    ok, issues = enable_lib.verify_implementation_snapshot(cand_dir)
    if not ok:
        raise CliExit(
            f"implementation snapshot mismatch for {cand['id']}: "
            f"{'; '.join(issues)} — re-measure (`measure --id {cand['id']} "
            "--enable <file>`) to snapshot the changed implementation")


def resolve_measure_config(ex):
    """Read+validate the creation-FROZEN settings — measure has no flags; a drifted/pre-freeze record
    means re-create the campaign.
    """
    mode = ex.get("mode")
    if mode is None:
        raise CliExit("campaign has no creation-frozen measurement settings "
                      "(a pre-freeze record) — start a new campaign")
    steps, warmup, emit = (ex.get("steps"), ex.get("warmup"),
                           ex.get("emit_tokens"))
    for value, minimum in ((steps, 1), (warmup, 1), (emit, 0)):
        if value is None or value < minimum:
            raise CliExit("invalid frozen measurement configuration: steps "
                          "> 0, warmup >= 1 and emit_tokens >= 0 required")
    stage = ex.get("stage") or "decode"
    if stage not in benchmark_lib.STAGES:
        raise CliExit(f"invalid frozen measurement stage {stage!r} — expected "
                      f"one of {list(benchmark_lib.STAGES)}; start a new "
                      "campaign to change it")
    return CellPlan(mode, ex.get("cache_request"), steps, warmup, emit,
                    stage=stage)


def _eager_ref_plan(base):
    """Eager reference of the same workload — graph correctness fails closed without it."""
    return dataclasses.replace(base, mode="eager", cache="static",
                               proof_enables=())


def _run_validation(wd, c, cand, base, cand_plan, declared=()):
    """Phase A: baseline vs the candidate side (plain pair or declared replacement); a FAIL verdict is
    terminal (REJECTED)."""
    ex = c["original_baseline"]["execution"]
    cand_dir = os.path.join(wd, "candidates", cand["id"])
    side = ("current baseline + candidate" if not declared else
            "REPLACEMENT (baseline − " + ", ".join(declared)
            + " + candidate)")
    log.info(f"[validate] {cand['id']}: current baseline vs {side} "
             f"({base.mode} mode, {base.steps} steps, tokens "
             f"{base.emit_tokens}, stage {getattr(base, 'stage', 'decode')})")
    val = benchmark_lib.run_validation(
        _cell("{out}", base), _cell("{out}", cand_plan),
        cand_dir, ex["atol"], ex["rtol"],
        eager_ref_cmd=_cell("{out}", _eager_ref_plan(base)),
        declared=_declared_enable_paths(wd, c, declared) or None)
    with open(os.path.join(cand_dir, "validation.json"), "w") as f:
        json.dump(val, f, indent=1, default=str)
    campaign_lib.record_validation(cand, val)
    if not val["valid"]:
        if val.get("kind") == "FAIL":
            cand["status"] = "REJECTED"
            cand["reason"] = val.get("reason") or "validation failed"
        campaign_lib.save(wd, c)
        _log_validation_failure(cand["id"], base.mode, val)
        raise CliExit(code=1)
    return val


def _log_validation_failure(cid, mode, val):
    """Surface failure diagnostics only — the verdict and frozen tolerance stay untouched."""
    log.info(f"\n{cid}: validation {val.get('kind')} — "
             f"{val.get('reason') or val.get('failure') or 'invalid'}; "
             "NO benchmark run")
    for k, lr in (val.get("logits") or {}).items():
        if lr.get("within_tolerance") is False:
            parts = [f"max_abs {lr.get('max_abs')}",
                     f"max_rel {lr.get('max_rel')}",
                     f"worst_violation {lr.get('worst_violation_ratio')}x",
                     f"outside_tol {lr.get('frac_out_of_tol')}",
                     f"cosine {lr.get('cosine')}",
                     f"top1_agreement {lr.get('top1_agreement')}"]
            margin = lr.get("argmax_margin_at_first_mismatch")
            if margin is not None:
                parts.append(f"first-mismatch argmax margin {margin}")
            parts.append(f"dtype {lr.get('dtype_got')}/{lr.get('dtype_ref')}")
            log.info(f"[validate] {k} FAIL diagnostics: " + ", ".join(parts))
    if val.get("kind") != "FAIL":
        if val.get("kind") == "INCONCLUSIVE":
            log.info("graph correctness could not be established against the "
                     "eager reference (validation.json: eager_reference) — "
                     "promotion is not allowed on unverified graph correctness")
        else:
            log.info(f"fix the wiring (proof counter must move in {mode} "
                     f"mode) and re-run measure --id {cid}")
        log.info(f"{cid} stays OPEN — or close: `run.py close --id {cid} "
                 "--reason <why>` (terminal; evidence kept)")


def _pin_or_drift(wd, c, cand, val, base):
    """Pin the campaign config from the observed runs at the FIRST measure; refuse drift later."""
    ex = c["original_baseline"]["execution"]
    if ex.get("pinned"):
        drift = campaign_lib.execution_drift(c, val["observed"])
        if drift:
            campaign_lib.save(wd, c)
            raise CliExit("; ".join(drift) + " — re-measure on the frozen "
                          "campaign configuration or start a new campaign "
                          "deliberately")
        return
    dp = c["original_baseline"].get("default_path") or {}
    obs_cache = val["observed"].get("cache")
    special = base.mode != dp.get("execution_mode") or (
        obs_cache and dp.get("cache_type")
        and obs_cache != dp.get("cache_type"))
    path = {"class": "special" if special else "default",
            "semantically_valid": True, "validity": None}
    if special:
        path["validity"] = _special_path_validity(wd, ex, cand, base, dp)
        if not path["validity"]["benchmark_path_semantically_valid"]:
            campaign_lib.save(wd, c)      # campaign stays UNPINNED
            raise CliExit("the special path is SEMANTICALLY INVALID ("
                          + (path["validity"].get("note")
                             or "outputs/state/workload diverge")
                          + ") — measure on the default path (no "
                          "--mode/--cache) or fix the path first")
    campaign_lib.pin_execution(c, val["observed"], base)
    c["path"] = path
    campaign_lib.save(wd, c)
    log.info(f"[config pinned] mode={base.mode} cache={obs_cache} "
             f"dtype={val['observed']['dtype']} "
             f"devices={val['observed']['device_set']} "
             f"stage={getattr(base, 'stage', 'decode')}")
    if special:
        log.info("NOTE: measured path != adapter default — results are "
                 "PATH-SPECIFIC at best.")


def _special_path_validity(wd, ex, cand, base, dp):
    """A special path must be output+state VALID vs the default path before it can carry model-level
    evidence."""
    cand_dir = os.path.join(wd, "candidates", cand["id"])
    log.info("[path validation] special path: baseline on the default path "
             "vs the measured path (full output + state correctness)")
    default_cmd = _cell("{out}", dataclasses.replace(
        base, mode=dp.get("execution_mode") or "default", cache=None,
        enables=()))
    bench_cmd = _cell("{out}", dataclasses.replace(base, enables=()))
    validity = benchmark_lib.validate_path(
        default_cmd, bench_cmd, os.path.join(cand_dir, "path_validity"),
        ex["atol"], ex["rtol"])
    with open(os.path.join(cand_dir, "path_validity.json"), "w") as f:
        json.dump(validity, f, indent=1, default=str)
    return validity


# -------------------------------------------------------------------- promote
def _assert_declared_replacement(cand, supersedes_arg):
    """promote --supersedes must EQUAL the declared set (a legacy unbound record refuses it)."""
    declared = cand.get("declared_supersedes")
    actual = sorted(set(supersedes_arg or ()))
    if declared is None and actual:
        raise CliExit(
            f"the measurement of {cand['id']} is not bound to a replacement "
            "set (measured before the binding existed) — promote "
            "--supersedes would install a configuration that was never "
            f"measured; re-measure it: measure --id {cand['id']} "
            f"--supersedes {' '.join(actual)}")
    if declared is not None and declared != actual:
        remeasure = f"measure --id {cand['id']}"
        if declared:
            remeasure += f" --supersedes {' '.join(declared)}"
        raise CliExit(
            f"the measurement of {cand['id']} proved the configuration with "
            f"replacement set {declared}, promote would install "
            f"{actual or 'no replacement'} — promote must install exactly "
            f"the measured configuration; re-measure: {remeasure}")


def cmd_promote(a):
    """PROMOTE = the exact PROVEN measured wiring; advances the baseline, forces re-analysis."""
    wd = a.work_dir
    c = campaign_lib.load(wd)
    campaign_lib.ensure_not_finalized(c)
    _assert_campaign_files(wd, c)
    cand = campaign_lib.get_candidate(c, a.id)
    ex = c["original_baseline"]["execution"]
    if not ex.get("pinned"):
        raise CliExit("the campaign has no pinned measurement configuration "
                      "— nothing was ever measured")

    cand_enable = os.path.join(wd, "candidates", cand["id"], "enable.py")
    if not os.path.exists(cand_enable):
        raise CliExit(f"no enable file for {cand['id']}")
    if not cand.get("enable_sha"):
        raise CliExit(f"{cand['id']} has no completed measurement — measure "
                      "it first")
    if campaign_lib.file_sha(cand_enable) != cand["enable_sha"]:
        raise CliExit(f"the enable file of {cand['id']} changed after its "
                      f"last measurement (now "
                      f"{campaign_lib.file_sha(cand_enable)}, measured "
                      f"{cand['enable_sha']}) — re-measure: measure --id "
                      f"{cand['id']} --enable <file>")
    # full-implementation integrity (not only enable.py)
    _assert_candidate_snapshot(wd, cand)
    # the PROVEN result must be bound to the EXACT frozen manifest
    frozen_sha = enable_lib.frozen_manifest_sha(
        os.path.join(wd, "candidates", cand["id"]))
    bound_sha = cand.get("impl_manifest_sha")
    if not bound_sha or bound_sha != frozen_sha:
        raise CliExit(
            f"the measurement of {cand['id']} is not bound to the current "
            f"implementation snapshot (measured {bound_sha or 'missing'}, "
            f"now {frozen_sha}) — re-measure it: measure --id "
            f"{cand['id']} --enable <file>")

    _assert_declared_replacement(cand, a.supersedes)

    campaign_lib.promote(c, wd, cand, cand_enable,
                         supersedes=a.supersedes or ())
    campaign_lib.save(wd, c)
    log.info(f"{cand['id']}: PROMOTED")
    if a.supersedes:
        log.info(f"superseded (retired; kept in the ledger, no longer "
                 f"applied): {', '.join(a.supersedes)}")
    log.info("current_baseline advanced; original stays runnable (same "
             "config without candidate enables).")
    log.info("RE-ANALYZE before the next candidate: `run.py analyze` "
             "(hard rule).")


# ---------------------------------------------------------------------- close
def cmd_close(a):
    """Terminal close of an OPEN candidate: reason recorded, evidence kept — never re-measured or
    promoted.
    """
    wd = a.work_dir
    c = campaign_lib.load(wd)
    campaign_lib.ensure_not_finalized(c)
    _assert_campaign_files(wd, c)
    cand = campaign_lib.close_candidate(c, a.id, a.reason)
    campaign_lib.save(wd, c)
    if (cand.get("measurement") or {}).get("verdict") == "PROVEN":
        log.info("WARNING: closing abandons a PROVEN (unpromoted) result — "
                 "its measured gain will NOT be in the final configuration")
    log.info(f"{cand['id']}: CLOSED — {cand['reason']}")
    log.info("evidence kept; a new attempt is a NEW candidate (on NEW "
             "measured evidence)")


# ------------------------------------------------------------------- finalize
def _campaign_path(c):
    """The pinned path record; a pre-pin campaign falls back to the default path."""
    return c.get("path") or {"class": "default", "semantically_valid": True,
                             "validity": None}


def cmd_finalize(a):
    wd = a.work_dir
    c = campaign_lib.load(wd)
    campaign_lib.ensure_not_finalized(c)
    campaign_lib.ensure_analyzed(c)
    _assert_campaign_files(wd, c)
    open_c = [x["id"] for x in c["candidates"] if x["status"] == "OPEN"]
    if open_c:
        raise CliExit(f"OPEN candidates must be resolved before finalize: "
                      f"{open_c} (promote them, measure them to a terminal "
                      "verdict, or close them)")
    promoted = c["current_configuration"]["promoted"]
    final_dir = os.path.join(wd, "final")
    os.makedirs(final_dir, exist_ok=True)

    if not promoted:
        final = campaign_lib.build_final(c, None, _campaign_path(c))
        final["note"] = ("no promoted candidates — the final configuration "
                         "equals the original baseline; no final A/B is "
                         "meaningful")
        final["closed_directions"] = _closed_directions(wd, c)
        _write_final(wd, c, final, final_dir)
        log.info("finalized: NO promoted candidates — classification "
                 f"{final['classification']}")
        return

    # ---- final validation + the ONE fresh final direct A/B
    ab = final_ab(wd, c)
    # path semantics were proven and FROZEN at pin time (the first measure)
    path = _campaign_path(c)
    if path.get("class") == "special" and not path.get("semantically_valid"):
        log.info("WARNING: the measured path is SEMANTICALLY INVALID — "
                 "timings are research evidence only; no model-level "
                 "success can be claimed")

    final = campaign_lib.build_final(c, ab, path)
    final["closed_directions"] = _closed_directions(wd, c)
    _write_final(wd, c, final, final_dir)
    headline = final["headline_gain_pct"]
    log.info(f"\nfinalized: classification {final['classification']}; "
             "headline "
             + (f"{headline}% (final A/B verdict {ab.get('verdict')})"
                if headline is not None
                else "not proven (no PROVEN final A/B)"))


def _direction_lesson(cand, entry):
    """One reusable, FACTUAL lesson per evaluated direction, derived from the recorded verdicts."""
    status = cand.get("status")
    if status == "PROMOTED":
        return ("adopted into the current baseline — its gain is in the "
                "final result")
    if status == "SUPERSEDED":
        return (f"replaced by {cand.get('superseded_by')} — this "
                "implementation is retired; the direction lives on in the "
                "replacement")
    if status == "CLOSED":
        return ("abandoned with a recorded reason — the direction stays "
                "closed; a new attempt is a NEW candidate on NEW measured "
                "evidence")
    verdict = entry.get("verdict")
    if entry.get("validation") == "FAIL":
        return ("correctness FAILED for THIS implementation (see "
                "validation_detail) — a wiring/numerics defect, not proof "
                "the direction is impossible: fix it or derive a new "
                "candidate for the same mechanism (optimization-workflow.md "
                "rule 4)")
    if verdict == "NOT_PROVEN":
        if entry.get("proof_ok") is False:
            return ("the optimized path did NOT execute in the timed region "
                    "(the A/B measured the fallback) — an activation "
                    "problem of THIS implementation, not a performance "
                    "result; fix activation timing before re-deriving")
        noise = entry.get("noise_pct")
        gain = entry.get("gain_pct")
        if gain is not None and noise is not None and gain < -noise:
            return (f"measured REGRESSION on this frozen workload ({gain}% "
                    f"vs noise band {noise}%) — a new attempt needs a "
                    "materially different mechanism")
        band = (f" (run noise {noise}% x the frozen multiplier)"
                if noise is not None else "")
        return (f"insufficient improvement: gain below the campaign's noise "
                f"acceptance{band} — revisit only with a materially larger "
                "eliminated-work share or a lower-noise policy (a NEW "
                "campaign)")
    if verdict == "INCONCLUSIVE":
        return ("A/B rounds disagreed after the confirmation round — "
                "re-derive the hypothesis (a NEW candidate); retrying the "
                "same one is forbidden by the terminal verdict")
    return str(entry.get("reason") or "rejected")


def _load_json_if_exists(path):
    """Best-effort JSON load; a missing or unreadable file yields None."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _closed_directions(wd, c):
    """Closed directions + lessons, derived mechanically from the ledger and the evidence files."""
    out = []
    for cand in c["candidates"]:
        m = cand.get("measurement") or {}
        entry = {"id": cand["id"], "class": cand.get("class"),
                 "target": cand.get("target"), "status": cand.get("status"),
                 "validation": cand.get("validation"),
                 "verdict": m.get("verdict"), "gain_pct": m.get("gain_pct"),
                 "reason": cand.get("reason")}
        cand_dir = os.path.join(wd, "candidates", cand["id"])
        v = _load_json_if_exists(
            os.path.join(cand_dir, "validation.json"))
        if v is not None:
            entry["validation_detail"] = {
                "kind": v.get("kind"),
                "reason": v.get("reason") or v.get("failure"),
            }
        ab = _load_json_if_exists(
            os.path.join(cand_dir, "ab", "ab.json"))
        if ab is not None:
            entry["noise_pct"] = ab.get("noise_pct")
            entry["positive_pairs"] = ab.get("positive_pairs")
            entry["proof_ok"] = ab.get("proof_ok")
        entry["lesson"] = _direction_lesson(cand, entry)
        out.append(entry)
    return out


def final_ab(wd, c):
    """Final validity check (original vs final), then the ONE fresh final direct A/B."""
    ex = c["original_baseline"]["execution"]
    final_dir = os.path.join(wd, "final")
    repo_enable = _repo_enable_path(wd, c)
    promoted_files = [os.path.join(wd, p["enable"])
                      for p in c["current_configuration"]["promoted"]]
    # the FROZEN campaign stage — the final A/B measures the same
    # phase/metric the candidates were measured on (never silent decode)
    base = CellPlan(ex["mode"], ex["cache_request"], ex["steps"],
                    ex["warmup"], ex["emit_tokens"],
                    stage=ex.get("stage") or "decode",
                    repo_enable=repo_enable, adapter=ex["adapter"],
                    adapter_args=tuple(ex["adapter_args"]))
    final_plan = dataclasses.replace(base, proof_enables=tuple(promoted_files))
    log.info("[final validation] ORIGINAL_BASELINE vs FINAL_CONFIGURATION "
             "(outputs + state + execution proofs of the promoted "
             "candidates)")
    fv = benchmark_lib.run_validation(
        _cell("{out}", base), _cell("{out}", final_plan),
        os.path.join(final_dir, "validate"), ex["atol"], ex["rtol"],
        eager_ref_cmd=_cell("{out}", _eager_ref_plan(base)))
    with open(os.path.join(final_dir, "validate.json"), "w") as f:
        json.dump(fv, f, indent=1, default=str)
    if not fv["valid"]:
        raise CliExit(f"FINAL CONFIGURATION did not validate "
                      f"({fv.get('kind')}: "
                      f"{fv.get('reason') or fv.get('failure')}) — campaign "
                      "NOT finalized; fix the promoted wiring or re-measure")
    pol = _campaign_policy(c)
    log.info(f"[final A/B] original baseline vs final configuration "
             f"({len(promoted_files)} promoted, {pol['repeats']}+"
             f"{pol['repeats']} interleaved fresh-process runs)")
    ab = benchmark_lib.run_ab(_cell("{out}", base),
                              _cell("{out}", final_plan), final_dir,
                              policy=pol,
                              expected_impl=(fv.get("observed") or {})
                              .get("impl"),
                              expected_fingerprint=(fv.get("observed")
                                                     or {}).get("fingerprint"))
    if ab.get("verdict") == "INVALID":
        raise CliExit("final A/B INVALID ("
                      + "; ".join(ab.get("issues") or [])
                      + ") — fix validity and re-run finalize; campaign NOT "
                      "finalized")
    return ab


def _write_report(path, final):
    """Tiny human-readable summary, fully derived from final.json (the stage's OWN metric unit — never an
    assumed decode ms/token)."""
    ab = final.get("final_ab") or {}
    p = final.get("path") or {}
    lines = ["# PyPTO model optimization result", "",
             f"- Classification: {final['classification']}"]
    if final.get("headline_gain_pct") is not None:
        lines.append(f"- Final gain: {final['headline_gain_pct']}%")
    if ab:
        unit = ab.get("metric") or benchmark_lib.STAGE_METRIC.get(
            ab.get("stage") or "decode", "ms_per_token")
        lines += [f"- Original: {ab['baseline_median']} {unit}",
                  f"- Final: {ab['final_median']} {unit}",
                  f"- Noise: {ab['noise_pct']}%",
                  f"- Positive pairs: {ab['positive_pairs']}/{ab['n_pairs']}",
                  "", "Headline is from the fresh direct ORIGINAL vs FINAL "
                  "A/B."]
    lines.append(f"- Path: {p.get('class')}, semantically "
                 f"{'valid' if p.get('semantically_valid') else 'invalid'}")
    lines.append(f"- Promoted candidates: "
                 f"{', '.join(final.get('promoted') or []) or 'none'}")
    cd = final.get("closed_directions") or []
    if cd:
        lines += ["", "## Closed directions & lessons", "",
                  "Scoped to THIS campaign (model, workload, tolerance); "
                  "a rejected implementation is evidence about that "
                  "implementation, not the direction (references/"
                  "optimization-workflow.md).", ""]
        for e in cd:
            head = (f"- **{e.get('id')}** [{e.get('class')}] "
                    f"{e.get('target')} — {e.get('status')}")
            facts = []
            if e.get("validation"):
                facts.append(f"validation {e['validation']}")
            if e.get("verdict"):
                facts.append(f"A/B {e['verdict']}"
                             + (f", gain {e.get('gain_pct')}%"
                                if e.get("gain_pct") is not None else ""))
            if e.get("reason"):
                facts.append(str(e["reason"]))
            if facts:
                head += ": " + "; ".join(facts)
            lines.append(head)
            if e.get("lesson"):
                lines.append(f"  lesson: {e['lesson']}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _write_final(wd, c, final, final_dir):
    with open(os.path.join(final_dir, "final.json"), "w") as f:
        json.dump(final, f, indent=1, default=str)
    _write_report(os.path.join(final_dir, "report.md"), final)
    log.info(f"final.json + report.md -> {final_dir}")
    c["final"] = {"classification": final["classification"],
                  "headline_gain_pct": final["headline_gain_pct"]}
    campaign_lib.save(wd, c)


# ------------------------------------------------------ hidden cell subcommand
def cmd_cell(a, rest):
    benchmark_lib.cell_main(a, rest)


# ----------------------------------------------------------------------- main
def _add_policy_arguments(p):
    """A/B acceptance-policy overrides (campaign creation only; frozen at creation)."""
    p.add_argument("--repeats", type=int, default=None,
                   help="fresh-process runs per A/B side (default 5); "
                        "creation only")
    p.add_argument("--noise-mult", type=float, default=None,
                   help="PROVEN needs median gain > this x noise (default "
                        "2.0); creation only")
    p.add_argument("--positive-frac", type=float, default=None,
                   help="PROVEN needs this fraction of positive pairs "
                        "(default 0.8); creation only")
    p.add_argument("--max-rounds", type=int, default=None,
                   help="max extra confirmation rounds (default 1); "
                        "creation only")


def _parser_analyze(sub):
    p = sub.add_parser("analyze", help="baseline prep (first run) + factual "
                       "analysis of the current configuration")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--adapter",
                   default=os.path.join(os.path.dirname(RUN_PY),
                                        "adapters", "hf_causal_lm.py"))
    p.add_argument("--repo", default=None, help="repo root (default: walk up; "
                   "frozen on the campaign at creation)")
    p.add_argument("--stage", default=None,
                   choices=list(benchmark_lib.STAGES),
                   help="timed measurement scope (decode|prefill|full), "
                        "FROZEN at campaign creation (decode default); "
                        "initial profiling, measurement and the final A/B "
                        "all use it")
    p.add_argument("--mode", default=None, choices=["default", "eager",
                                                    "graph"],
                   help="measurement execution mode (default: 'default'); "
                        "campaign creation only, frozen after")
    p.add_argument("--cache", default=None, choices=["static", "dynamic"],
                   help="measurement cache strategy (default: auto — by "
                        "mode); campaign creation only, frozen after")
    p.add_argument("--steps", type=int, default=None,
                   help="measured decode steps (default 20); campaign "
                        "creation only, frozen after")
    p.add_argument("--warmup", type=int, default=None,
                   help="untimed warmup steps (default 3); campaign "
                        "creation only, frozen after")
    p.add_argument("--emit-tokens", type=int, default=None,
                   help="untimed emitted tokens (default 32); campaign "
                        "creation only, frozen after")
    p.add_argument("--atol", type=float, default=None,
                   help="campaign correctness tolerance atol (default "
                        "1e-2); campaign creation only, frozen after")
    p.add_argument("--rtol", type=float, default=None,
                   help="campaign correctness tolerance rtol (default "
                        "1e-2); campaign creation only, frozen after")
    _add_policy_arguments(p)
    p.set_defaults(fn=cmd_analyze)
    return p


def _parser_measure(sub):
    p = sub.add_parser("measure", help="validate + A/B one candidate")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--id", default=None, help="existing OPEN candidate "
                   "(re-measure)")
    p.add_argument("--class", dest="cls", default=None,
                   choices=list(campaign_lib.CANDIDATE_CLASSES))
    p.add_argument("--target", default=None, help="e.g. decode/G0")
    p.add_argument("--enable", default=None,
                   help="candidate enable file (enable(model) + proof "
                        "counter)")
    p.add_argument("--depends-on", action="append", default=None, metavar="ID",
                   help="promoted candidate id this candidate's wiring "
                        "depends on (buffers/state layout/patch wiring it "
                        "requires)")
    p.add_argument("--supersedes", action="append", default=None, metavar="ID",
                   help="declare the replacement set: PROMOTED candidates "
                        "this wiring REPLACES — the A/B then benchmarks "
                        "exactly the configuration promote will install "
                        "(baseline minus the replaced, plus this candidate)")
    p.set_defaults(fn=cmd_measure)
    return p


def _parser_promote(sub):
    p = sub.add_parser("promote", help="promote the exact PROVEN measured "
                       "wiring; advance current baseline")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--supersedes", action="append", default=None, metavar="ID",
                   help="PROMOTED candidate id this wiring REPLACES "
                        "(retired: kept in the ledger as history, no longer "
                        "applied or execution-proven); must match the "
                        "replacement set declared at measure time")
    p.set_defaults(fn=cmd_promote)
    return p


def _parser_close(sub):
    p = sub.add_parser("close", help="terminal close of an OPEN candidate "
                       "(reason recorded, evidence kept)")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--reason", required=True,
                   help="why the direction is abandoned (cited in the "
                        "final report)")
    p.set_defaults(fn=cmd_close)
    return p


def _parser_finalize(sub):
    p = sub.add_parser("finalize", help="ONE fresh final A/B (original vs "
                       "final) + classification + report")
    p.add_argument("--work-dir", required=True)
    p.set_defaults(fn=cmd_finalize)
    return p


def _parser_cell(sub):
    p = sub.add_parser("_cell", help=argparse.SUPPRESS)
    p.add_argument("--adapter", required=True)
    p.add_argument("--mode", choices=["default", "eager", "graph"],
                   required=True)
    p.add_argument("--cache", choices=["static", "dynamic"], default=None)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--emit-tokens", type=int, default=0)
    p.add_argument("--stage", default="decode",
                   choices=list(benchmark_lib.STAGES),
                   help="timed measurement scope: decode (ms/token), "
                        "prefill (ms/request) or full (prefill+decode, "
                        "ms/request)")
    p.add_argument("--repo-enable", default=None)
    p.add_argument("--repo-proof", action="store_true",
                   help="instrument repo wiring for execution proof "
                        "(baseline verification cells only)")
    p.add_argument("--enable", action="append", default=[])
    p.add_argument("--proof-enable", action="append", default=[])
    p.add_argument("--save-outputs", default=None,
                   help="prefix for prefill/decode logits .pt files "
                        "(validation)")
    p.add_argument("--record-decode-tokens", action="store_true",
                   help="untimed correctness capture: record the full "
                        "generated token sequence (decode: the measured "
                        "region step-by-step; full: an untimed "
                        "request-matching trajectory; correctness cells "
                        "only — timed A/B cells never set this)")
    p.add_argument("--side", default=None, choices=["baseline", "candidate"],
                   help=argparse.SUPPRESS)
    p.add_argument("--report-file", required=True)
    p.set_defaults(fn=cmd_cell)
    return p


def _build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True,
                            metavar="{analyze|measure|promote|close|finalize}")
    _parser_analyze(sub)
    _parser_measure(sub)
    _parser_promote(sub)
    _parser_close(sub)
    _parser_finalize(sub)
    _parser_cell(sub)
    return ap


def main():
    _setup_logging()
    ap = _build_parser()
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    a = ap.parse_args(argv)
    if a.fn is cmd_analyze or a.fn is cmd_cell:
        a.fn(a, rest)
    else:
        a.fn(a)


if __name__ == "__main__":
    main()
