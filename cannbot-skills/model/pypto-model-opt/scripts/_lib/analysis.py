# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Baseline preparation + factual analysis (internal).

First analyze prepares original_baseline: repo PyPTO optimizations verified in
isolated fresh processes against the unpatched reference; unverifiable ones are
reported, not enabled. Runtime verification is authoritative, no source/device
heuristics. Every analyze reports factual evidence on the current configuration
(executed implementation with dormant variants, repo-optimization status, adapter
path, trace + regions). The agent thinks (references/); tooling verifies.
"""
from __future__ import annotations

import glob
import inspect as pyinspect
import json
import logging
import os
import re

from _lib import adapter as adapter_lib
from _lib import benchmark as benchmark_lib
from _lib import regions as regions_lib
from _lib import trace as trace_lib

log = logging.getLogger("pypto-model-opt")

REPO_TRANSFORMERS = "src/pypto_gym/transformers"
# PyPTO operator tree for THIS hardware (pypto_pro serves different hardware):
# everything under ops/pypto_tensor is searched at any depth, incl. experimental/
OPS_TREE = os.path.join("ops", "pypto_tensor")
_REPO_MARKERS = (REPO_TRANSFORMERS, OPS_TREE)
RUN_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "run.py")

TRACE_STEPS = 1        # structural trace trajectory: fixed, not a knob
TRACE_WARMUP = 2


def find_repo(root=None):
    if root:
        return root
    p = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for _ in range(6):
        if any(os.path.isdir(os.path.join(p, m)) for m in _REPO_MARKERS):
            return p
        p = os.path.dirname(p)
    return None


# ------------------------------------------------------- executed implementation
def executed_implementation(model):
    """Facts about the actually-executed model class and its source file."""
    try:
        path = pyinspect.getfile(type(model))
    except (OSError, TypeError):
        path = None
    return {"class": type(model).__name__,
            "module": type(model).__module__,
            "file": path}


def _name_matches(name, identities):
    """Identity-based match: normalized substring relation (both >= 3 chars) — keeps family matches, drops
    loose fragments."""
    n = re.sub(r"[^a-z0-9]+", "", (name or "").lower())
    if len(n) < 3:
        return False
    for ident in identities:
        i = re.sub(r"[^a-z0-9]+", "", (ident or "").lower())
        if len(i) >= 3 and (i in n or n in i):
            return True
    return False


def find_repo_variants(repo, model_type):
    """Repo-local modeling files whose directory matches the model
    (identity-based: _name_matches).
    """
    base = os.path.join(repo, REPO_TRANSFORMERS)
    if not os.path.isdir(base):
        return []
    hits = []
    for d in sorted(os.listdir(base)):
        if _name_matches(d, [model_type]):
            hits += sorted(glob.glob(os.path.join(base, d, "modeling_*.py")))
    return hits


def analyze_implementation(model, repo):
    """Executed implementation + dormant repo variants (facts; the agent
    decides — never optimize a dormant file).
    """
    executed = executed_implementation(model)
    variants = find_repo_variants(repo, getattr(
        getattr(model, "config", None), "model_type", "") or "")
    active = executed["file"]
    dormant = []
    for v in variants:
        if not active or os.path.abspath(v) != os.path.abspath(active):
            dormant.append(v)
    return {"executed": executed,
            "repo_local_variants": variants,
            "dormant_repo_implementations": dormant}


# --------------------------------------------------- repository optimization discovery
def discover_repo_ops(repo, identities):
    """Model-matched operator packages in the pypto_tensor tree; enable() = wirable, without = reference;
    flag-only never auto-wired.
    """
    if not repo:
        return [], []
    ops, refs = [], []
    seen, ref_names = set(), set()
    for pkg_dir, prefix, under in _matched_packages(repo, identities):
        mods = _enable_modules(pkg_dir, prefix)
        if not mods:
            if os.path.basename(pkg_dir) not in ref_names:
                ref_names.add(os.path.basename(pkg_dir))
                refs.append({"name": os.path.basename(pkg_dir),
                             "under": under})
            continue
        for m in mods:
            if m["name"] not in seen:
                seen.add(m["name"])
                ops.append(m)
    return ops, refs


def _matched_packages(repo, identities):
    """Yield (dir, dotted_import_prefix, rel) for every matched package; the tree is a namespace package."""
    base = os.path.join(repo, OPS_TREE)
    if not os.path.isdir(base):
        return
    for dirpath, dirnames, _ in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        matched = [d for d in dirnames if _name_matches(d, identities)]
        for d in matched:
            rel = os.path.relpath(os.path.join(dirpath, d), base)
            prefix = ".".join(["pypto_tensor"]
                              + [p for p in rel.split(os.sep) if p])
            yield os.path.join(dirpath, d), prefix, os.path.relpath(dirpath, repo)
        dirnames[:] = [d for d in dirnames if d not in matched]


def _enable_modules(pkg_dir, prefix):
    """Every file under pkg_dir that defines enable(): [{name, module}]."""
    out = []
    for f in sorted(glob.glob(os.path.join(pkg_dir, "**", "*.py"), recursive=True)):
        if "__pycache__" in f:
            continue
        try:
            with open(f, encoding="utf-8", errors="ignore") as fh:
                src = fh.read()
        except OSError:
            continue
        if not re.search(r"^def enable\s*\(", src, re.M):
            continue
        rel = os.path.relpath(f, pkg_dir)[:-3]           # strip .py
        if rel.endswith("__init__"):
            rel = rel[:-len("__init__") - 1] or ""        # the package itself
        parts = [p for p in rel.split(os.sep) if p]
        out.append({"name": "/".join([os.path.basename(pkg_dir)] + parts),
                    "module": ".".join(prefix.split(".") + parts)})
    return out


def _model_identities(model, ns):
    """The model identities repository entries are matched against: the
    HF model_type and the model directory name.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", "") or ""
    model_dir = os.path.basename(getattr(ns, "model_dir", "") or "")
    return [model_type, model_dir]


def record_default_path(adapter, model, ctx, ns):
    """Record the adapter default path from runtime evidence; a failing state check raises."""
    cfg = adapter_lib.default_execution(adapter, ns)
    state = adapter.prepare_workload(model, ctx, cfg)
    state = adapter.run_prefill(model, state, cfg)
    state = adapter.run_decode_step(model, state, cfg)
    state["expected_seq_length"] = cfg["prompt_len"] + 1
    state["expected_position"] = cfg["prompt_len"] + 1
    snap = adapter.snapshot_state(state)
    if snap.get("ok") is not True:
        raise RuntimeError(f"adapter default path reports invalid state: "
                           f"{snap.get('issues')}")
    meta = adapter.describe_execution(model, ctx, cfg)
    # cache strategy is confirmed from the actual runtime cache; a contradiction or
    # an unconfirmable strategy fails baseline prep (never a silent relabel)
    strategy = benchmark_lib.cache_strategy(snap, meta.get("cache"))
    impl = snap.get("cache_type")
    return {"execution_mode": meta["mode"],
            "cache_type": strategy,
            "cache_impl": impl,
            "attention_backend": meta.get("attn")}


# ------------------------------------------------------- baseline preparation
def baseline_facts(repo, built, adapter_path):
    """The light model-dependent facts in one pass so the caller can FREE the model before the
    verification cells.
    """
    adapter, ns, model, ctx = built
    if repo:
        ops, refs = discover_repo_ops(repo, _model_identities(model, ns))
    else:
        ops, refs = [], []
    impl = analyze_implementation(model, repo) if repo else \
        {"executed": executed_implementation(model), "repo_local_variants": [],
         "dormant_repo_implementations": []}
    src_path = os.path.join(repo, "src") if repo else None
    # post-PR#840: operators import from ops/ as the namespace package
    # pypto_tensor.* — <repo>/ops must be importable alongside src/
    ops_path = os.path.join(repo, "ops") \
        if repo and os.path.isdir(os.path.join(repo, OPS_TREE)) else None
    wiring_paths = [p for p in (src_path, ops_path) if p]
    return {"adapter": adapter, "ns": ns, "adapter_path": adapter_path,
            "implementation": impl,
            "repository_optimizations": ops,
            "operator_references": refs,
            "wiring_paths": wiring_paths}


def verify_cell(adapter, ns, adapter_path, adapter_args, repo_enable,
                 verify_dir, report_name, measure=None):
    """One verification cell on the CAMPAIGN trajectory (measure dict); None keeps the legacy short probe."""
    report_file = os.path.join(verify_dir, report_name)
    prefix = os.path.join(verify_dir, report_name.rsplit(".json", 1)[0])
    m = measure or {}
    dcfg = adapter_lib.default_execution(adapter, ns)
    plan = benchmark_lib.CellPlan(
        adapter=adapter_path, adapter_args=tuple(adapter_args),
        mode=m.get("mode") or dcfg["mode"],
        cache=m["cache"] if m.get("cache") is not None else dcfg.get("cache"),
        steps=m.get("steps", 2), warmup=m.get("warmup", 2),
        emit_tokens=m.get("emit_tokens", 4),
        stage=m.get("stage") or "decode",
        repo_enable=repo_enable)
    argv = benchmark_lib.cell_argv(RUN_PY, plan, report_file,
                                   save_outputs=prefix, repo_proof=True)
    return benchmark_lib.run_cell(
        benchmark_lib.inject_record_tokens(argv), report_file)


def _check_wiring(wiring_paths, ref_rep, atol, rtol, verify_dir, cell,
                  entries, report_name):
    """Verify one wiring set vs the unpatched reference: the cell proves execution, here outputs+state
    compare."""
    spec = {"sys_path": list(wiring_paths),
            "enable": [{"name": e["name"], "module": e["module"]}
                       for e in entries]}
    spec_file = os.path.join(verify_dir, report_name + ".spec.json")
    with open(spec_file, "w") as f:
        json.dump(spec, f, indent=1)
    try:
        rep = cell(report_name + ".json", repo_enable=spec_file)
        # the CAMPAIGN tolerance — the same values candidate, path
        # and final validation use (one correctness standard)
        cmp = benchmark_lib.compare_executions(ref_rep, rep, atol, rtol)
        if cmp["output_correct"] and cmp["state_correct"]:
            return True, None
        if not cmp["output_correct"]:
            if cmp.get("missing_output_evidence"):
                return False, ("incomplete logits evidence (missing "
                               f"{cmp['missing_output_evidence']}) — "
                               "outputs unverified")
            return False, "outputs differ from the unpatched reference"
        return False, "state/progression incorrect"
    except RuntimeError as e:
        lines = str(e).splitlines()
        line = next((l for l in lines if "FAILED" in l or "INVALID" in l),
                    lines[0] if lines else "cell failed")
        return False, "verification cell failed: " + line[:200]


def verify_and_wire(facts, adapter_args, out_enable_path, verify_dir,
                    atol=None, rtol=None, measure=None):
    """Prove each repo wiring ALONE in fresh cells, validate the set TOGETHER, wire only proven entries;
    measure = the campaign trajectory.
    """
    atol = atol if atol is not None else benchmark_lib.TOLERANCE["atol"]
    rtol = rtol if rtol is not None else benchmark_lib.TOLERANCE["rtol"]
    adapter, ns = facts["adapter"], facts["ns"]
    wiring_paths = facts["wiring_paths"]
    ops = facts["repository_optimizations"]

    os.makedirs(verify_dir, exist_ok=True)

    def cell(report_name, repo_enable=None):
        return verify_cell(adapter, ns, facts["adapter_path"],
                            adapter_args, repo_enable, verify_dir,
                            report_name, measure)

    def check(entries, report_name):
        return _check_wiring(wiring_paths, ref_rep, atol, rtol, verify_dir,
                             cell, entries, report_name)

    # reference: the UNPATCHED execution, with output evidence
    ref_rep = cell("verify_reference.json")

    verified, unverified = [], []
    for p in ops:
        # 1) alone: must actually work
        ok, reason = check([p], f"verify_op_{p['name'].replace('/', '_')}")
        if not ok:
            unverified.append((p, reason))
            log.info(f"baseline: {p['name']} NOT enabled ({reason})")
            continue
        # 2) cumulative: the verified set + p must be correct TOGETHER
        ok, reason = check(verified + [p], f"verify_cum_{p['name'].replace('/', '_')}")
        if not ok:
            unverified.append((p, f"interacts with the verified set: {reason}"))
            log.info(f"baseline: {p['name']} NOT enabled (interacts with the "
                     f"verified set: {reason})")
            continue
        verified.append(p)
        log.info(f"baseline: enabled + verified repository optimization "
                 f"{p['name']}")

    spec = {"sys_path": list(wiring_paths),
            "enable": [{"name": p["name"], "module": p["module"]}
                       for p in verified]}
    with open(out_enable_path, "w") as f:
        json.dump(spec, f, indent=1)
    return {
        "implementation": facts["implementation"],
        "repository_optimizations": ops,
        "operator_references": facts["operator_references"],
        "repo_enable": {"path": os.path.basename(out_enable_path),
                        "wired": [p["name"] for p in verified],
                        "unverified": [{"name": p["name"], "reason": r}
                                       for p, r in unverified]},
    }


# ------------------------------------------------------------------ analysis
def collect_evidence(built, repo, out_dir, record=None):
    """Write trace.json + regions.json and return the compact analysis index; missing facts are
    rediscovered.
    """
    adapter, ns, model, ctx = built
    record = record or {}
    os.makedirs(out_dir, exist_ok=True)
    impl = record.get("implementation")
    if repo and impl is None:
        impl = analyze_implementation(model, repo)
    ops = record.get("repository_optimizations")
    refs = record.get("operator_references")
    if repo and ops is None:
        ops, refs = discover_repo_ops(repo, _model_identities(model, ns))
    default_path = record_default_path(adapter, model, ctx, ns)

    trace = trace_lib.run_traced(
        built, os.path.join(out_dir, "trace.json"),
        steps=TRACE_STEPS, warmup_steps=TRACE_WARMUP)
    regions = regions_lib.analyse_trace(trace)
    with open(os.path.join(out_dir, "regions.json"), "w") as f:
        json.dump(regions, f, indent=1)

    return {
        "format": "pypto-model-opt/analysis/v2",
        "meta": trace["meta"],
        "implementation": impl,
        "repository_optimizations": ops or [],
        "operator_references": refs or [],
        "default_path": default_path,
        "trace": "trace.json",
        "regions": "regions.json",
    }
