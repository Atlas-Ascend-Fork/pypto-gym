# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Measurement core (internal): fresh-process cells, validation, THE A/B.

Every cell is a FRESH process: prepare_workload -> run_prefill -> 1st
target-mode step (graph: capture proof) -> warmup -> emit -> the STAGE's
timed region (decode: run_decode; prefill: one prefill; full: prefill +
decode in ONE timer, graph reusing the warmed graph) -> sync -> snapshot.

Warmup, load, setup, capture and validation stay OUTSIDE every timed
region.  Proof: eager = counter in the MEASURED region; graph decode =
the CAPTURE; graph full = capture OR window (its prefill is eager);
prefill = its timed window; repo wiring = the whole trajectory.
Correctness = ONE comparison under the frozen tolerance, covering the
MEASURED request: prefill = the timed prefill's own logits (read
post-timer); decode = its recorded steps; full = one untimed re-run of
the SAME warmed request (its prefill logits + complete trajectory).  A/B =
interleaved runs under the frozen policy (5+5, gain > 2x MAD, >=80%
pairs, proof, one confirmation round); disagreeing rounds -> INCONCLUSIVE.
Details: references/experiment-protocol.md.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time

from _lib import SkillError
from _lib import adapter as adapter_lib
from _lib import enable as enable_lib
from _lib import numerics

log = logging.getLogger("pypto-model-opt")
if not log.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False

# Default campaign tolerance — set per campaign at creation (analyze
# --atol/--rtol), then FROZEN and used by every validation alike.
TOLERANCE = {"atol": 1e-2, "rtol": 1e-2}

# Default A/B policy — set at creation, frozen: PROVEN = gain >
# noise_mult x baseline noise AND positive_frac of pairs AND proof;
# max_rounds extra confirmation rounds for an ambiguous one.
REPEATS = 5
NOISE_MULT = 2.0
POSITIVE_FRAC = 0.8
MAX_ROUNDS = 1


def resolve_policy(policy=None):
    """The campaign A/B policy with per-key defaults filled in (one source of truth)."""
    p = dict(policy or {})
    return {"repeats": int(p.get("repeats", REPEATS)),
            "noise_mult": float(p.get("noise_mult", NOISE_MULT)),
            "positive_frac": float(p.get("positive_frac", POSITIVE_FRAC)),
            "max_rounds": int(p.get("max_rounds", MAX_ROUNDS))}

# --stage of a cell = the TIMED phase (warmup/load/setup/validation never
# timed).  Metrics: decode ms/TOKEN, prefill ms/request (one prefill), full
# ms/request (prefill + decode) — decode ms/token is never the metric of a
# prefill optimization.
STAGES = ("decode", "prefill", "full")
STAGE_METRIC = {"decode": "ms_per_token",
                "prefill": "ms_per_prefill",
                "full": "ms_per_request"}


# ------------------------------------------------------------- process helpers
def device_set(device):
    """Normalize a device string ('7', '6,7', 'npu:0') to a comparable set."""
    if device is None:
        return None
    ids = []
    for part in str(device).replace("npu:", "").replace("cuda:", "").split(","):
        part = part.strip()
        if part:
            ids.append(part)
    return tuple(sorted(ids))


def cache_strategy(snap, adapter_strategy):
    """The ADAPTER-confirmed cache strategy from the runtime object; unconfirmable or contradicting = hard
    refusal.
    """
    snap = snap or {}
    confirmed = snap.get("cache_strategy")
    known = {"StaticCache": "static", "DynamicCache": "dynamic"}
    actual = confirmed if confirmed in ("static", "dynamic") \
        else known.get(snap.get("cache_type"))
    if actual is not None and actual != adapter_strategy:
        raise SkillError(
            "PREFLIGHT FAILED: cache strategy conflict — the adapter "
            f"drove '{adapter_strategy}' but the runtime cache is "
            f"{snap.get('cache_type')} (confirmed '{actual}'); refusing "
            "to measure")
    if actual is None and snap.get("cache_type"):
        raise SkillError(
            "PREFLIGHT FAILED: cache strategy unconfirmed — the runtime "
            f"cache is {snap.get('cache_type')} but nothing confirms its "
            "strategy (snapshot 'cache_strategy' or a canonical base): "
            "an unverifiable strategy is not a valid condition — have "
            "the adapter confirm its cache in snapshot_state")
    return actual if actual is not None else adapter_strategy


_FP_KEYS = ("config_identity", "model_dir", "dtype",
            "mode", "cache", "stage", "batch", "prompt_len", "seed", "steps",
            "warmup", "attn", "adapter", "pre_import", "setup",
            "sys_path", "input_source", "env",
            "emit_tokens", "repo_enable", "enables")


def _fingerprint(meta, keys):
    payload = {k: meta.get(k) for k in keys if meta.get(k) is not None}
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def execution_fingerprint(meta):
    """Content-hashed execution identity; implementation ids excluded by design, device excluded (sets
    compared separately).
    """
    return _fingerprint(meta, _FP_KEYS)


def workload_fingerprint(meta):
    """The execution fingerprint minus the context wiring — replacement sides share the workload, differ
    in the retired set.
    """
    return _fingerprint(meta, tuple(k for k in _FP_KEYS if k != "enables"))


def enable_identity(path):
    """Content-hashed identity of an enable file (the form used in the report's `enables` list and in the
    declared-replacement comparison).
    """
    return f"{os.path.abspath(path)}@{_sha(path)}"


def _declared_ids(declared):
    """Enable-file paths -> content identities for the declared-replacement
    comparison (None for a plain pair).
    """
    return tuple(enable_identity(p) for p in declared) \
        if declared else None


def run_cell(argv, out_path):
    """Run one cell (fresh process); "{out}" in argv is replaced with out_path."""
    argv = [out_path if x == "{out}" else x for x in argv]
    p = subprocess.run(argv, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cell failed ({p.returncode}): {argv[:4]}...\n{p.stderr[-2000:]}")
    if not os.path.exists(out_path):
        raise RuntimeError(f"cell did not write its report: {out_path}\n{p.stdout[-500:]}")
    with open(out_path) as f:
        return json.load(f)


@dataclasses.dataclass(frozen=True)
class CellPlan:
    """One benchmark cell: the workload shape + the wiring it runs with."""

    mode: str = "default"
    cache: str | None = None
    steps: int = 20
    warmup: int = 3
    emit_tokens: int = 0
    stage: str = "decode"            # TIMED scope: decode|prefill|full
    repo_enable: str | None = None
    enables: tuple = ()
    proof_enables: tuple = ()
    adapter: str = ""
    adapter_args: tuple = ()


def cell_argv(run_py, plan, report_file, save_outputs=None, repo_proof=False,
              side=None):
    """Build the cell argv (driven by run.py). `side` labels the report baseline|candidate for the
    per-side implementation-stability check.
    """
    argv = [sys.executable, run_py, "_cell",
            "--adapter", plan.adapter, "--mode", plan.mode,
            "--steps", str(plan.steps), "--warmup", str(plan.warmup),
            "--emit-tokens", str(plan.emit_tokens),
            "--stage", plan.stage,
            "--report-file", report_file]
    if side:
        argv += ["--side", side]
    if plan.cache:
        argv += ["--cache", plan.cache]
    if plan.repo_enable:
        argv += ["--repo-enable", plan.repo_enable]
    for e in plan.enables:
        argv += ["--enable", e]
    for e in plan.proof_enables:
        argv += ["--proof-enable", e]
    if save_outputs:
        argv += ["--save-outputs", save_outputs]
    if repo_proof:
        argv += ["--repo-proof"]
    return argv + ["--"] + list(plan.adapter_args)


# ----------------------------------------------------------------- cell runner
def physical_device(dev):
    """Physical device id; a bare npu/cuda resolves the runtime's current device, then
    ASCEND_RT_VISIBLE_DEVICES.
    """
    import torch
    idx = torch.device(dev).index
    if idx is None:
        mod = getattr(torch, torch.device(dev).type, None)
        if mod is not None and hasattr(mod, "current_device"):
            idx = mod.current_device()
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if vis:
        ids = [x.strip() for x in vis.split(",")]
        if idx is not None and 0 <= idx < len(ids):
            return ids[idx]
        return vis
    return str(idx if idx is not None else dev)


def _sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    except OSError:
        return None


def _counter_now(c):
    """Current value of a repo-proof source: a call box [n] (a changed forward wrapper) or the operator's
    own counter callable."""
    return c[0] if isinstance(c, list) else (c() or 0)


def cell_main(a, adapter_args):
    """One measurement/validation cell in THIS fresh process (run.py _cell)."""
    adapter = adapter_lib.load_adapter(a.adapter)
    ns = adapter_lib.adapter_args(adapter, adapter_args)
    cfg = adapter.execution_config(ns, mode=a.mode, cache=a.cache,
                                   steps=a.steps, warmup=a.warmup,
                                   emit_tokens=a.emit_tokens)
    model, ctx = adapter.build(ns)
    wiring = _cell_wiring(a, model)
    result = _cell_trajectory(a, adapter, (model, ctx), cfg, wiring)
    _cell_report(a, (adapter, ns, model, ctx), cfg, result)


def _cell_wiring(a, model):
    """Apply the frozen repo wiring + context enables + candidate proof enables; returns (repo_counters,
    repo_start, proofs)."""
    # repo enable (baseline prep) BEFORE candidate wiring, on BOTH sides;
    # proven once at prep (--repo-proof cells), timing cells never instrument
    repo_counters = None
    repo_start = None
    if a.repo_enable:
        if not os.path.exists(a.repo_enable):
            raise SkillError(f"--repo-enable {a.repo_enable} not found — "
                             "the frozen baseline wiring is required; "
                             "refusing to run")
        with open(a.repo_enable) as f:
            repo_spec = json.load(f)
        if a.repo_proof and repo_spec.get("enable"):
            # instrument the CHANGED forwards + explicit counters
            # (wirings may patch helpers/cache/custom ops, not only forward)
            before = enable_lib.forward_snapshot(model)
            explicit = enable_lib.apply_repo_enable(model, repo_spec)
            repo_counters = explicit + enable_lib.wire_changed_forwards(model, before)
            repo_start = [_counter_now(c) for _, c in repo_counters]
        else:
            enable_lib.apply_repo_enable(model, repo_spec)

    # context enables (promoted candidates — part of the current baseline)
    for f in a.enable or []:
        fn, _ = enable_lib.load_enable(f)
        fn(model)

    proofs = []
    for f in a.proof_enable or []:
        fn, counter = enable_lib.load_enable(f)
        if counter is None:
            raise SkillError(
                "INVALID_TEST: the candidate wiring exposes no proof mechanism "
                f"({f}: enable.__call_counter__ / proof() / get_call_count()) — "
                "optimized execution cannot be proven, so no benchmark result "
                "may become PROVEN")
        fn(model)
        label = os.path.basename(os.path.dirname(os.path.abspath(f))) \
            or os.path.basename(f)
        proofs.append((label, counter))
    return repo_counters, repo_start, proofs


def _require_proof_moves(before, proofs, cfg, mid=None):
    """Graph-capture proof: counter snapshots before/after the ACTUAL capture — a static counter means not
    in the graph."""
    if mid is None:
        mid = [(n, c()) for n, c in proofs]
    for (n0, b), (_, m) in zip(before, mid):
        if m is None or m <= (b or 0):
            raise SkillError(
                "PREFLIGHT FAILED: proof counter did not move during the "
                f"ACTUAL GRAPH CAPTURE (mode={cfg['mode']}) for {n0} — the "
                "candidate is NOT present in the captured graph "
                "(warmup-only execution never counts; wrong import/CWD, "
                "dormant patch/fallback, or graph-incompatible wiring)")


def _require_measured_proof(measured, mode, stage):
    """Timed-region proof for non-replay scopes: the optimized path must run INSIDE the timed region
    (graph decode/full exempt — full+graph proves in _timed_full)."""
    for n, d in measured:
        if d is None or d <= 0:
            raise SkillError(
                "INVALID_TEST: proof counter did not move during the "
                f"MEASURED {stage} region (mode={mode}, {n}) — the "
                "benchmark measured the fallback path")


def _require_full_graph_proof(pre, post, capture_moved, mode):
    """FULL + graph proof: each candidate executes in the captured request graph (replayed in the
    timed decode) OR the measured window (its eager prefill) — warmup never counts."""
    for (n, b), (_, p), c in zip(pre, post, capture_moved):
        if not c and (p is None or p <= (b or 0)):
            raise SkillError(
                "PREFLIGHT FAILED: proof counter did not move in the "
                f"request graph capture NOR the MEASURED full window "
                f"(mode={mode}, {n}) — warmup-only execution never "
                "counts; wrong import/CWD, dormant patch/fallback, or "
                "graph-incompatible wiring)")


def _require_repo_executed(repo_counters, repo_start):
    """Execution proof for the repo wiring: the changed forwards OR the operator's own counter must show
    that the wiring actually RAN."""
    repo_calls = sum(max(_counter_now(c) - s, 0)
                     for (_, c), s in zip(repo_counters, repo_start))
    if repo_calls <= 0:
        raise SkillError("PREFLIGHT FAILED: repo-optimized wiring never "
                 f"executed on the trajectory ({len(repo_counters)} proof "
                 "source(s), calls: 0) — an optimization that changes "
                 "nothing or does not run is not verifiable")


def _emit_tokens(a, adapter, model, state, cfg):
    """Generate the requested emitted tokens (decode steps past prefill)."""
    tokens = []
    for _ in range(a.emit_tokens):
        nt = state.get("next_token")
        if nt is None:
            break
        tokens.append(nt.reshape(-1).tolist())
        state = adapter.run_decode_step(model, state, cfg)
    return state, tokens


def _assert_live_cache_progress(state, cfg):
    """Record-cell invariant: the LIVE cache advances exactly one step per recorded step (divergence =
    untrusted trajectory)."""
    cache = state.get("cache")
    if cache is None:
        return
    try:
        seq = cache.get_seq_length()
    except Exception:  # noqa: BLE001
        return
    if seq is None:
        return
    seq = int(seq)
    expected = cfg["prompt_len"] + state["steps_done"]
    if seq != expected:
        raise RuntimeError(
            "correctness trajectory diverged: live cache length "
            f"{seq} != expected {expected} after decode step "
            f"{state['steps_done']} — the recorded token trajectory cannot "
            "be trusted")


def _sync(adapter, device):
    """Device synchronization when the adapter exposes sync()."""
    if hasattr(adapter, "sync"):
        adapter.sync(device)


def _save_logits(a, state, name, outputs):
    """Save the last-step logits to <prefix>.<name>.pt (validation cells); no-op without --save-outputs."""
    if not a.save_outputs or state.get("last_logits") is None:
        return
    import torch
    os.makedirs(os.path.dirname(a.save_outputs) or ".", exist_ok=True)
    p = f"{a.save_outputs}.{name}.pt"
    torch.save(state["last_logits"][:, -1].detach().cpu(), p)
    outputs[name + "_logits"] = p


def _proof_window(proofs):
    """Current values of every candidate proof counter."""
    return [(n, c()) for n, c in proofs]


def _first_step_capture_proof(adapter, model, state, cfg, proofs,
                              graph_timed, strict=True):
    """First graph step with the CAPTURE proof (decode: the harness graph; full: the request state,
    via _timed_full).  strict: the counter MUST move in the capture; non-strict returns the movement."""
    capture_marks = {}
    if not (proofs and graph_timed):
        return adapter.run_decode_step(model, state, cfg), None

    def _mark_capture_before():
        capture_marks["before"] = _proof_window(proofs)

    def _mark_capture_after():
        capture_marks["after"] = _proof_window(proofs)

    cfg["capture_hook"] = {"before": _mark_capture_before,
                           "after": _mark_capture_after}
    state = adapter.run_decode_step(model, state, cfg)
    cfg.pop("capture_hook", None)
    if "before" not in capture_marks or "after" not in capture_marks:
        raise SkillError(
            "PREFLIGHT FAILED: the adapter did not expose the graph "
            "capture boundary (cfg['capture_hook'] never fired) — the "
            "candidate's presence in the captured graph is unverifiable")
    if strict:
        _require_proof_moves(capture_marks["before"], proofs, cfg,
                             mid=capture_marks["after"])
    moved = []
    for (_, b), (_, m) in zip(capture_marks["before"], capture_marks["after"]):
        moved.append(m is not None and m > (b or 0))
    return state, moved


def _timed_prefill(adapter, model, ctx, cfg, proofs):
    """PREFILL scope: one timed prefill request on a fresh state; the proof window IS the timed region."""
    wstate = adapter.prepare_workload(model, ctx, cfg)
    _sync(adapter, cfg["device"])
    pre = _proof_window(proofs)
    t0 = time.perf_counter()
    wstate = adapter.run_prefill(model, wstate, cfg)
    _sync(adapter, cfg["device"])
    prefill_ms = (time.perf_counter() - t0) * 1e3
    return wstate, pre, prefill_ms, {"prefill_ms": prefill_ms}


def _timed_full(adapter, model, ctx, cfg, proofs, steps):
    """FULL scope: prefill + the measured steps in ONE timer; graph reuses the warmed proven graph
    (capture + rewind OUTSIDE; prefill-only proves in the measured window)."""
    graph = cfg["mode"] == "graph"
    if graph and not hasattr(adapter, "rewind_request"):
        raise SkillError(
            "PREFLIGHT FAILED: stage=full + mode=graph requires the "
            "adapter's rewind_request(model, state, cfg) support "
            "(warmed-graph reuse with reset buffers) — use stage=decode "
            "or an eager full campaign")
    wstate = adapter.prepare_workload(model, ctx, cfg)
    capture_moved = None
    if graph:
        wstate = adapter.run_prefill(model, wstate, cfg)
        # non-strict: decode proves at this capture, prefill-only in the window
        wstate, capture_moved = _first_step_capture_proof(
            adapter, model, wstate, cfg, proofs, True, strict=False)
        adapter.rewind_request(model, wstate, cfg)
    _sync(adapter, cfg["device"])
    pre = _proof_window(proofs)
    t0 = time.perf_counter()
    wstate = adapter.run_prefill(model, wstate, cfg)
    wstate = adapter.run_decode(model, wstate, cfg, steps=steps)
    _sync(adapter, cfg["device"])
    # PER REQUEST (never per decode step)
    request_ms = (time.perf_counter() - t0) * 1e3
    if capture_moved is not None:
        _require_full_graph_proof(pre, _proof_window(proofs),
                                  capture_moved, cfg["mode"])
    return wstate, pre, request_ms, {"request_ms": request_ms}


def _record_decode_steps(adapter, model, state, cfg, steps, tokens):
    """Step-by-step token recorder (record cells only): every input token + the final output, live-cache
    invariant."""
    for _ in range(steps):
        nt = state.get("next_token")
        if nt is None:
            break
        tokens.append(nt.reshape(-1).tolist())
        state = adapter.run_decode_step(model, state, cfg)
        _assert_live_cache_progress(state, cfg)
    nt = state.get("next_token")
    if nt is not None:
        tokens.append(nt.reshape(-1).tolist())    # the final output
    return state, tokens


def _timed_decode(a, adapter, model, state, cfg, proofs, tokens):
    """DECODE scope: the measured region only; record cells drive it step-by-step, else one adapter batch."""
    pre = _proof_window(proofs)
    t0 = time.perf_counter()
    if getattr(a, "record_decode_tokens", False):
        state, tokens = _record_decode_steps(adapter, model, state, cfg,
                                             a.steps, tokens)
    else:
        state = adapter.run_decode(model, state, cfg, steps=a.steps)
    _sync(adapter, cfg["device"])
    return state, tokens, pre, \
        (time.perf_counter() - t0) * 1e3 / a.steps, {}


def _record_full_request_trajectory(a, adapter, model, ctx, cfg, wstate,
                                     steps, outputs):
    """FULL-stage correctness object: ONE warmed request re-run untimed — its own prefill logits + every
    decode token (graph: the rewound wstate; eager: a re-prepared identical request)."""
    if cfg["mode"] == "graph":
        adapter.rewind_request(model, wstate, cfg)
        cstate = wstate
    else:
        cstate = adapter.prepare_workload(model, ctx, cfg)
    cstate = adapter.run_prefill(model, cstate, cfg)
    # THIS request's prefill — never the harness warmup's
    _save_logits(a, cstate, "prefill", outputs)
    return _record_decode_steps(adapter, model, cstate, cfg, steps, [])


def _region_proof_checks(proofs, pre, post, graph_timed, mode, stage,
                         repo_counters, repo_start):
    """Timed-region proof for non-replay scopes + the repo-wiring proof over the complete trajectory."""
    measured = [(n, p - b) for (n, b), (_, p) in zip(pre, post)]
    if proofs and not graph_timed:
        _require_measured_proof(measured, mode, stage)
    if repo_counters is not None:
        _require_repo_executed(repo_counters, repo_start)


def _cell_state_snapshot(adapter, a, cfg, stage, state, wstate, emitted):
    """State check (cache length/position, finite logits) against the request's own trajectory for
    prefill/full."""
    check_state = wstate if stage in ("prefill", "full") else state
    if stage == "prefill":
        done = 0                     # the timed request: prefill only
    elif stage == "full":
        done = a.steps               # prefill + the timed decode steps
    else:
        done = 1 + max(a.warmup - 1, 0) + emitted + a.steps
    check_state["expected_seq_length"] = cfg["prompt_len"] + done
    check_state["expected_position"] = cfg["prompt_len"] + done
    return adapter.snapshot_state(check_state)


def _cell_trajectory(a, adapter, built, cfg, wiring):
    """Drive prefill -> first step -> warmup -> emit -> the stage's timed region; return the measured
    facts."""
    repo_counters, repo_start, proofs = wiring
    model, ctx = built
    phys = physical_device(cfg["device"])
    stage = getattr(a, "stage", "decode") or "decode"
    outputs = {}
    state = adapter.prepare_workload(model, ctx, cfg)
    state = adapter.run_prefill(model, state, cfg)
    if stage == "decode":    # decode times THIS request itself
        _save_logits(a, state, "prefill", outputs)
    graph_timed = cfg["mode"] == "graph" and stage != "prefill"
    # decode proves the HARNESS graph (strict); full proves in _timed_full
    # (the harness first step is just warmup there)
    state, _ = _first_step_capture_proof(
        adapter, model, state, cfg, proofs,
        graph_timed and stage == "decode")
    state = adapter.run_decode(model, state, cfg, steps=max(a.warmup - 1, 0))
    _sync(adapter, cfg["device"])
    tokens = []
    if a.emit_tokens > 0:
        state, tokens = _emit_tokens(a, adapter, model, state, cfg)
        _sync(adapter, cfg["device"])
    emitted = len(tokens)          # emit-region tokens only (state accounting)
    if stage == "prefill":
        wstate, pre, elapsed, result_extra = _timed_prefill(
            adapter, model, ctx, cfg, proofs)
        # the timed request's OWN logits (post-timer) — not the warmup's
        _save_logits(a, wstate, "prefill", outputs)
    elif stage == "full":
        # full times its OWN request state: the harness graph (unproven)
        # and cache would stay resident beside the request's — free them
        state.pop("graph", None)
        state.pop("cache", None)
        wstate, pre, elapsed, result_extra = _timed_full(
            adapter, model, ctx, cfg, proofs, a.steps)
    else:
        wstate = None
        state, tokens, pre, elapsed, result_extra = _timed_decode(
            a, adapter, model, state, cfg, proofs, tokens)
    post = _proof_window(proofs)
    _region_proof_checks(proofs, pre, post, graph_timed, cfg["mode"],
                         stage, repo_counters, repo_start)
    snap = _cell_state_snapshot(adapter, a, cfg, stage, state, wstate,
                                emitted)
    if stage == "full" and getattr(a, "record_decode_tokens", False):
        # untimed re-run of the SAME warmed request (harness state freed)
        state = None
        state, tokens = _record_full_request_trajectory(
            a, adapter, model, ctx, cfg, wstate, a.steps, outputs)
    _save_logits(a, state, "decode", outputs)
    result = {"phys": phys, "outputs": outputs, "tokens": tokens,
              "post": post, "proofs": proofs, "snap": snap,
              "elapsed": elapsed, "stage": stage}
    result.update(result_extra)
    return result


def _curated_env():
    """Curated execution-relevant env (recorded AND fingerprinted)."""
    keys = ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_TOOLKIT_HOME")
    return {k: os.environ[k] for k in keys if os.environ.get(k)}


def _cell_report(a, built, cfg, result):
    """Write the cell report (content-hashed identity + measured facts)."""
    adapter, ns, model, ctx = built
    meta = adapter.describe_execution(model, ctx, cfg)
    # content-hashed identity — a bare path would miss mid-run changes
    meta["adapter"] = f"{os.path.abspath(a.adapter)}@{_sha(a.adapter)}"
    if getattr(ns, "pre_import", None):
        meta["pre_import"] = f"{ns.pre_import}@{_sha(ns.pre_import)}"
    if getattr(ns, "setup", None):
        meta["setup"] = f"{ns.setup}@{_sha(ns.setup)}"
    # trajectory-affecting inputs + active baseline wiring identities
    meta["emit_tokens"] = a.emit_tokens
    if a.repo_enable:
        meta["repo_enable"] = f"{os.path.abspath(a.repo_enable)}@{_sha(a.repo_enable)}"
    meta["enables"] = [enable_identity(f) for f in (a.enable or [])]
    meta["env"] = _curated_env()
    stage = result["stage"]
    # the cell's ACTUAL stage is trajectory identity, not the adapter default
    meta["stage"] = stage
    report = {
        # legacy decode-only field — never a prefill latency under ms/token
        "decode": ({"ms_per_token": result["elapsed"]}
                   if stage == "decode" else {}),
        # the stage-scoped metric — never mixed across scopes
        "metric": {STAGE_METRIC[stage]: result["elapsed"]},
        "stage": stage,
        "pto": {"calls": sum(c or 0 for _, c in result["post"])},
        "device": result["phys"], "mode": cfg["mode"],
        # cache STRATEGY (runtime-confirmed) — never the implementation
        # class (that is cache_impl metadata)
        "cache": cache_strategy(result["snap"], meta["cache"]),
        "cache_impl": result["snap"].get("cache_impl")
                      or result["snap"].get("cache_type"),
        "dtype": meta["dtype"],
        # implementation METADATA — stable per side, may differ across sides
        "model_class": meta.get("model_class"),
        "model_implementation": meta.get("model_implementation"),
        "side": getattr(a, "side", None),
        "state_ok": result["snap"].get("ok") is True,
        "state_check": result["snap"],
        "tokens": result["tokens"], "outputs": result["outputs"],
        "execution_fingerprint": execution_fingerprint(meta),
        # workload identity (minus wiring) + the wiring list: replacement
        # sides share the workload, differ in exactly the retired set
        "workload_fingerprint": workload_fingerprint(meta),
        "enables": meta.get("enables"),
        "seed": cfg.get("seed"), "batch": cfg.get("batch"),
        "prompt_len": cfg["prompt_len"], "steps": a.steps,
        "warmup": a.warmup, "emit_tokens": a.emit_tokens,
    }
    with open(a.report_file, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"[cell] stage={stage} {result['elapsed']:.3f} "
             f"{STAGE_METRIC[stage]}  proof-counters: "
             f"{ {n: c for n, c in result['post']} if result['proofs'] else '—'}  "
             f"device: {result['phys']} "
             f"mode: {cfg['mode']} cache: {report['cache']} "
             f"state_ok: {report['state_ok']}")


# -------------------------------------------------------------- A/B statistics
def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mad_pct(vals):
    if not vals:
        return 0.0
    m = median(vals)
    return 100 * median([abs(x - m) for x in vals]) / m if m else 0.0


def compute_ab_stats(baseline_runs, candidate_runs):
    """Pairwise stats for interleaved runs (position-wise pairs, lower is better, noise = baseline MAD%)."""
    n = min(len(baseline_runs), len(candidate_runs))
    b, c = baseline_runs[:n], candidate_runs[:n]
    bmed, cmed = median(b), median(c)
    return {
        "n_pairs": n,
        "baseline_median": bmed, "candidate_median": cmed,
        "noise_pct": round(mad_pct(b), 3),
        "positive_pairs": sum(1 for x, y in zip(b, c) if y < x),
        "gain_pct": round(100 * (bmed - cmed) / bmed if bmed else 0.0, 3),
    }


def ab_verdict(s, proof_ok, policy=None):
    """PROVEN / NOT_PROVEN / AMBIGUOUS: gain beyond the noise multiplier AND the positive-pair fraction
    AND proof.
    """
    pol = resolve_policy(policy)
    need = math.ceil(pol["positive_frac"] * s["n_pairs"])
    if not proof_ok:
        return "NOT_PROVEN"
    if s["gain_pct"] > pol["noise_mult"] * s["noise_pct"] \
            and s["positive_pairs"] >= need:
        return "PROVEN"
    if s["gain_pct"] <= 0 and s["positive_pairs"] < need:
        return "NOT_PROVEN"
    return "AMBIGUOUS"


def _impl_identity(m):
    """The per-side implementation identity — stable within a side, may legitimately differ between sides."""
    return (m.get("cache_impl"), m.get("model_implementation")
            or m.get("model_class"))


def _side_ids_in_order(run_metas):
    """The A/B side labels in first-seen order (baseline|candidate)."""
    ids = []
    for m in run_metas:
        side = m.get("side")
        if side is not None and side not in ids:
            ids.append(side)
    return ids


def _validated_impl_issues(run_metas, expected_impl):
    """Per side: every measured run must match its side's VALIDATED implementation identity."""
    issues = []
    for side in sorted(expected_impl):
        want = tuple(expected_impl[side])
        bad = [i for i, m in enumerate(run_metas)
               if m.get("side") == side and _impl_identity(m) != want]
        if bad:
            issues.append(
                f"measured implementation differs from the VALIDATED "
                f"{side} implementation in runs {bad} (validated "
                f"{want}, measured "
                f"{_impl_identity(run_metas[bad[0]])}) — the A/B must "
                "measure the implementation that was validated")
    return issues


def _impl_stability_issues(run_metas):
    """One side must use ONE stable implementation across its own runs."""
    issues = []
    side_ids = _side_ids_in_order(run_metas)
    if len(side_ids) != 2:
        return issues
    for side in side_ids:
        impls = {_impl_identity(m) for m in run_metas
                 if m.get("side") == side}
        if len(impls) > 1:
            issues.append(
                f"unstable implementation on the {side} side: "
                f"{sorted(map(str, impls))} — one side must use one "
                "stable implementation across its own runs")
    return issues


def _declared_replacement_issues(run_metas, declared):
    """Replacement cross-side validity: stable per-side identity, ONE workload, wiring difference ==
    exactly the declared set."""
    issues = []
    by_side = {}
    for m in run_metas:
        by_side.setdefault(m.get("side"), []).append(m)
    for side in ("baseline", "candidate"):
        fps = [m.get("execution_fingerprint") for m in by_side.get(side, ())]
        if fps and (any(fp is None for fp in fps) or len(set(fps)) > 1):
            issues.append(
                f"unstable execution fingerprint on the {side} side: "
                f"{sorted(map(str, fps))} — one identity per side")
    wfps = [m.get("workload_fingerprint") for m in run_metas]
    if any(fp is None for fp in wfps):
        issues.append("workload fingerprint missing in some runs")
    elif len(set(wfps)) > 1:
        issues.append(
            f"workload fingerprint mismatch: {sorted(set(wfps))} — a "
            "replacement may retire wiring, never change the workload")
    base = next(iter(by_side.get("baseline") or ()), None)
    cand = next(iter(by_side.get("candidate") or ()), None)
    if base is None or cand is None:
        issues.append("declared replacement requires side-labeled runs "
                      "(baseline + candidate)")
        return issues
    retired = set(base.get("enables") or []) - set(cand.get("enables") or [])
    added = set(cand.get("enables") or []) - set(base.get("enables") or [])
    if retired != set(declared) or added:
        issues.append(
            f"replacement wiring mismatch: retired {sorted(retired)} "
            f"(declared {sorted(declared)}), added {sorted(added)} — "
            "must be exactly (baseline − declared) + candidate")
    return issues


def _validated_workload_issues(run_metas, expected_fingerprint):
    """The A/B must time the VALIDATED workload — per-side identities under a declared replacement, one
    shared fingerprint otherwise."""
    per_side = isinstance(expected_fingerprint, dict)
    bad = []
    for i, m in enumerate(run_metas):
        want = (expected_fingerprint.get(m.get("side")) if per_side
                else expected_fingerprint)
        if m.get("execution_fingerprint") != want:
            bad.append((i, m.get("side")))
    if not bad:
        return []
    i0, side0 = bad[0]
    measured = run_metas[i0].get("execution_fingerprint")
    if per_side:
        return [
            f"execution fingerprint differs from the VALIDATED "
            f"{side0}-side fingerprint in runs {[i for i, _ in bad]} "
            f"(validated {expected_fingerprint.get(side0)}, measured "
            f"{measured}) — the A/B must time the workload that was validated"]
    return [
        f"execution fingerprint differs from the VALIDATED workload "
        f"fingerprint in runs {[i for i, _ in bad]} (validated "
        f"{expected_fingerprint}, measured {measured}) — the A/B must time "
        "the workload that was validated"]


def validate_comparison(run_metas, expected_impl=None,
                        expected_fingerprint=None, declared=None):
    """Validity by construction: agreeing facts, ONE fingerprint (per-side under declared), state_ok true;
    expected_fingerprint binds runs to the VALIDATED workload.
    """
    issues = []
    if not run_metas:
        return issues
    for key in ("mode", "cache", "dtype", "stage", "device"):
        if any(m.get(key) is None for m in run_metas):
            issues.append(f"missing required metadata: {key}")
    for key in ("mode", "cache", "dtype", "stage"):
        vals = {str(m.get(key)) for m in run_metas if m.get(key) is not None}
        if len(vals) > 1:
            issues.append(f"cross-{key} comparison: runs report {sorted(vals)}")
    dev_sets = {device_set(m.get("device")) for m in run_metas
                if m.get("device") is not None}
    if len(dev_sets) > 1:
        issues.append(f"cross-device comparison: runs report device sets "
                      f"{sorted(map(str, dev_sets))} — same physical device set "
                      "(topology/parallel config) is required")
    if declared is None:
        fps = [m.get("execution_fingerprint") for m in run_metas]
        if any(fp is None for fp in fps):
            issues.append("execution fingerprint missing in some runs — every "
                          "measured run must carry its execution identity")
        elif len(set(fps)) > 1:
            issues.append(f"execution fingerprint mismatch: runs report {sorted(set(fps))} — "
                          "the two sides did not run the same trajectory")
    else:
        issues += _declared_replacement_issues(run_metas, declared)
    # measured == VALIDATED workload (content identity), all runs
    if expected_fingerprint is not None:
        issues += _validated_workload_issues(run_metas, expected_fingerprint)
    bad_state = [i for i, m in enumerate(run_metas) if m.get("state_ok") is not True]
    if bad_state:
        issues.append(f"state_ok not true in runs {bad_state} "
                      f"({(run_metas[bad_state[0]].get('state_check') or {}).get('issues')})")
    # measured == VALIDATED implementation, per side
    if expected_impl:
        issues += _validated_impl_issues(run_metas, expected_impl)
    # per-SIDE implementation stability (metadata between sides)
    issues += _impl_stability_issues(run_metas)
    return issues


def _proof_calls(report):
    """Candidate proof counter from a cell report (None when absent)."""
    try:
        return report["pto"]["calls"]
    except (KeyError, TypeError):
        return None


def stage_metric(report):
    """The report's OWN stage metric; an unknown stage or missing metric is a hard error (no silent decode
    fallback).
    """
    stage = report.get("stage")
    metric_key = STAGE_METRIC.get(stage)
    if metric_key is None:
        raise SkillError(
            f"unknown measurement stage {stage!r} in a cell report — the "
            "stage's metric is undefined; refusing to compare")
    metric = report.get("metric") or {}
    if metric_key in metric:
        return float(metric[metric_key])
    if stage == "decode" \
            and (report.get("decode") or {}).get("ms_per_token") is not None:
        return float(report["decode"]["ms_per_token"])   # legacy reports
    raise SkillError(
        f"a {stage}-stage report carries no '{metric_key}' measurement — "
        "the stage metric is missing; refusing to compare")


def ab_round(base_cmd, candidate_cmd, out_dir, rnd, repeats=REPEATS):
    """ONE interleaved A/B round: `repeats` baseline/candidate cell pairs."""
    baseline_runs, candidate_runs, proofs, metas = [], [], [], []
    order = ["baseline", "candidate"]
    for rep in range(repeats):
        seq = order if (rep % 2 == 0) else list(reversed(order))
        for side in seq:
            out = os.path.join(out_dir, f"{side}_{rnd}_{rep}.json")
            cmd = base_cmd if side == "baseline" else candidate_cmd
            report = run_cell(cmd, out)
            val = stage_metric(report)
            (baseline_runs if side == "baseline" else candidate_runs).append(val)
            if side == "candidate":
                proofs.append(_proof_calls(report))
            metas.append(report)
            log.info(f"[round {rnd} rep {rep}] {side}: {val:.4f}")
    return baseline_runs, candidate_runs, proofs, metas


def _write_ab(out_json, result, repeats=REPEATS):
    """Write ab.json (with the repeats fact)."""
    result["repeats"] = repeats
    with open(out_json, "w") as f:
        json.dump(result, f, indent=1, default=str)
    return result


def _invalid_ab(out_json, issues):
    """Validity is BY CONSTRUCTION: refuse to produce a valid delta from an inconsistent comparison (raw
    cell reports stay on disk)."""
    return _write_ab(out_json, {"verdict": "INVALID", "issues": issues})


def final_ab_verdict(rounds, all_b, all_c, policy=None):
    """ALL completed rounds must agree in median-gain sign (else INCONCLUSIVE); the pooled stats decide."""
    pol = resolve_policy(policy)
    final_round = rounds[-1]
    proof_ok = final_round.get("proof_ok")
    if len(rounds) == 1:
        v = final_round["verdict"]
        return {"verdict": v if v != "AMBIGUOUS" else "INCONCLUSIVE",
                "stats": final_round["stats"], "proof_ok": proof_ok}, None
    signs = {r["stats"]["gain_pct"] > 0 for r in rounds}
    if len(signs) > 1:
        gains = " / ".join(f"{r['stats']['gain_pct']:+.2f}%" for r in rounds)
        reason = (f"rounds disagree materially: {gains} — no "
                  "better-looking round selection")
        return {"verdict": "INCONCLUSIVE",
                "stats": final_round["stats"], "proof_ok": proof_ok}, reason
    pooled = compute_ab_stats(all_b, all_c)
    pooled_v = ab_verdict(pooled, proof_ok if proof_ok is not None else True,
                          pol)
    verdict = pooled_v if pooled_v != "AMBIGUOUS" else "INCONCLUSIVE"
    return {"verdict": verdict, "stats": pooled, "proof_ok": proof_ok}, None


def _ab_result(out_json, final, meta0, rounds, repeats=REPEATS):
    """Assemble + write ab.json (stage + metric facts included)."""
    return _write_ab(out_json, {
        "verdict": final["verdict"],
        "gain_pct": final["stats"]["gain_pct"],
        "noise_pct": final["stats"]["noise_pct"],
        "baseline_median": final["stats"]["baseline_median"],
        "candidate_median": final["stats"]["candidate_median"],
        "positive_pairs": final["stats"]["positive_pairs"],
        "n_pairs": final["stats"]["n_pairs"],
        "proof_ok": final["proof_ok"],
        "device": meta0.get("device"), "mode": meta0.get("mode"),
        "cache": meta0.get("cache"), "dtype": meta0.get("dtype"),
        "stage": meta0.get("stage"),
        "metric": STAGE_METRIC.get(meta0.get("stage") or "decode"),
        "execution_fingerprint": meta0.get("execution_fingerprint"),
        "rounds": rounds,
    }, repeats)


def run_ab(base_cmd, candidate_cmd, out_dir, policy=None, expected_impl=None,
           expected_fingerprint=None, declared=None):
    """THE A/B: interleaved fresh runs under the frozen policy; expected_impl/expected_fingerprint bind
    timing to the validated implementation/workload; declared = replacement wiring set.
    """
    pol = resolve_policy(policy)
    declared_ids = _declared_ids(declared)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "ab.json")
    base_cmd = _inject_side(base_cmd, "baseline")
    candidate_cmd = _inject_side(candidate_cmd, "candidate")

    rounds, all_b, all_c, all_metas = [], [], [], []
    rnd = 0
    while True:
        b, c, proofs, metas = ab_round(base_cmd, candidate_cmd, out_dir,
                                       rnd, pol["repeats"])
        issues = validate_comparison(metas, expected_impl,
                                     expected_fingerprint,
                                     declared=declared_ids)  # validity BY CONSTRUCTION
        if issues:
            return _invalid_ab(out_json, issues)
        stats = compute_ab_stats(b, c)
        proof_ok = bool(proofs) and all(p not in (None, 0, False) for p in proofs)
        v = ab_verdict(stats, proof_ok, pol)
        rounds.append({"round": rnd, "baseline_runs": b, "candidate_runs": c,
                       "stats": stats, "proof_ok": proof_ok, "verdict": v})
        all_b += b
        all_c += c
        all_metas += metas
        if v != "AMBIGUOUS" or rnd >= pol["max_rounds"]:
            break
        log.info(f"round {rnd}: AMBIGUOUS (gain {stats['gain_pct']:+.2f}%, "
                 f"{stats['positive_pairs']}/{stats['n_pairs']} pairs positive) "
                 "— running the allowed confirmation round")
        rnd += 1

    # cross-round consistency: the union must be consistent too
    issues = validate_comparison(all_metas, expected_impl,
                                  expected_fingerprint,
                                  declared=declared_ids)
    if issues:
        return _invalid_ab(out_json, issues)

    final, reason = final_ab_verdict(rounds, all_b, all_c, pol)
    stats, verdict, proof_ok = final["stats"], final["verdict"], final["proof_ok"]
    meta0 = next((m for m in all_metas if m), {})
    result = _ab_result(out_json, final, meta0, rounds, pol["repeats"])
    if reason:
        result["inconclusive_reason"] = reason
        with open(out_json, "w") as f:
            json.dump(result, f, indent=1, default=str)
    log.info(f"[ab] gain {stats['gain_pct']:+.2f}% vs noise band "
             f"{2 * (result['noise_pct'] or 0):.2f}%, "
             f"{stats['positive_pairs']}/{stats['n_pairs']} pairs positive, "
             f"proof {'OK' if proof_ok is not False else 'MISSING'} -> {verdict}")
    return result


# ------------------------------------------------------------- VALIDATE phase
def _load_outputs(report):
    import torch
    out = {}
    for k, p in (report.get("outputs") or {}).items():
        if p and os.path.exists(p):
            out[k] = torch.load(p)
    return out


def _state_comparison(ref_rep, cand_rep):
    """State correctness: both sides explicitly ok with the same length/steps progression."""
    rs = ref_rep.get("state_check") or {}
    cs = cand_rep.get("state_check") or {}
    state_ok = rs.get("ok") is True and cs.get("ok") is True
    if rs.get("seq_length") is not None and cs.get("seq_length") is not None:
        state_ok = state_ok and rs["seq_length"] == cs["seq_length"]
    if rs.get("steps_done") is not None and cs.get("steps_done") is not None:
        state_ok = state_ok and rs["steps_done"] == cs["steps_done"]
    return {"state_correct": bool(state_ok),
            "state_issues": (rs.get("issues") or []) + (cs.get("issues") or [])}


def _token_mismatch(ref_rep, cand_rep):
    """First divergent position of the recorded trajectories."""
    rt = ref_rep.get("tokens") or []
    ct = cand_rep.get("tokens") or []
    k = next((i for i, (x, y) in enumerate(zip(rt, ct)) if x != y), None)
    return {
        "first_index": k,
        "baseline": {"length": len(rt),
                     "token": rt[k] if k is not None and k < len(rt) else None},
        "candidate": {"length": len(ct),
                      "token": ct[k] if k is not None and k < len(ct) else None},
    }


def compare_executions(ref_rep, cand_rep, atol, rtol):
    """THE ONE output/state comparison: complete logits evidence on BOTH sides + the full token
    trajectory, else UNVERIFIED — fail-closed.
    """
    res = {"tolerance": {"atol": atol, "rtol": rtol}}
    res.update(_state_comparison(ref_rep, cand_rep))
    res["tokens_match"] = ref_rep.get("tokens") == cand_rep.get("tokens")
    if not res["tokens_match"]:
        res["token_mismatch"] = _token_mismatch(ref_rep, cand_rep)
    logits_report, missing = {}, []
    ro, co = _load_outputs(ref_rep), _load_outputs(cand_rep)
    for k in ("prefill_logits", "decode_logits"):
        if k in ro and k in co:
            logits_report[k] = numerics.compare_tensors(co[k], ro[k],
                                                        atol=atol, rtol=rtol)
        else:
            missing.append(k)
    # full stage: the trajectory must cover every measured step (+1 final
    # token) on BOTH sides — a short recording is missing evidence, never
    # a vacuous match
    for rep in (ref_rep, cand_rep):
        if rep.get("stage") == "full" \
                and len(rep.get("tokens") or []) != (rep.get("steps") or 0) + 1:
            missing.append("token_trajectory")
            break
    res["logits"] = logits_report
    res["missing_output_evidence"] = missing
    # fail-closed: UNVERIFIED unless the evidence is complete on BOTH sides
    res["output_correct"] = bool(
        res["tokens_match"] and not missing and logits_report
        and all(r.get("within_tolerance") is True for r in logits_report.values()))
    return res


def _inject_save_outputs(argv, prefix):
    """Insert --save-outputs <prefix> into a cell argv (before '--')."""
    if "--" in argv:
        k = argv.index("--")
        return argv[:k] + ["--save-outputs", prefix] + argv[k:]
    return argv + ["--save-outputs", prefix]


def inject_record_tokens(argv):
    """Insert --record-decode-tokens (correctness cells only)."""
    if "--record-decode-tokens" in argv:
        return argv
    if "--" in argv:
        k = argv.index("--")
        return argv[:k] + ["--record-decode-tokens"] + argv[k:]
    return argv + ["--record-decode-tokens"]


def _inject_side(argv, side):
    """Label a cell argv with its A/B side (baseline|candidate) so the per-side implementation-stability
    check can group the runs."""
    if "--side" in argv:
        return argv
    if "--" in argv:
        k = argv.index("--")
        return argv[:k] + ["--side", side] + argv[k:]
    return argv + ["--side", side]


def run_comparison(base_cmd, cand_cmd, out_dir, tolerance,
                   names=("validate_base", "validate_cand")):
    """Both sides in fresh processes + the one comparison; returns (cmp, base_rep, cand_rep, cell_error)."""
    atol, rtol = tolerance
    base_name, cand_name = names
    os.makedirs(out_dir, exist_ok=True)
    try:
        b_rep = run_cell(
            inject_record_tokens(_inject_save_outputs(
                base_cmd, os.path.join(out_dir, base_name))),
            os.path.join(out_dir, base_name + ".json"))
    except RuntimeError as e:
        return None, None, None, ("base", e)
    try:
        c_rep = run_cell(
            inject_record_tokens(_inject_save_outputs(
                cand_cmd, os.path.join(out_dir, cand_name))),
            os.path.join(out_dir, cand_name + ".json"))
    except RuntimeError as e:
        return None, None, None, ("cand", e)
    return compare_executions(b_rep, c_rep, atol, rtol), b_rep, c_rep, None


def _cell_failure_outcome(e):
    """A refused/invalid proof preflight is INVALID; any other cell crash is a correctness FAIL."""
    tail = str(e)[-800:]
    if "PREFLIGHT FAILED" in tail or "INVALID_TEST" in tail:
        return {"execution_proven": False, "failure": tail.splitlines()[0],
                "kind": "INVALID"}
    return {"output_correct": False, "execution_proven": None,
            "failure": tail.splitlines()[0], "kind": "FAIL",
            "reason": "candidate cell crashed (correctness failure)"}


def _eager_reference_rejects(ecmp, wl_diffs):
    """The graph-vs-eager cross-check is unusable (fail-closed): wrong workload, failed gate or incomplete
    evidence."""
    if wl_diffs:
        return True
    if not ecmp["output_correct"] or not ecmp["state_correct"]:
        return True
    return bool(ecmp["missing_output_evidence"])


def _graph_eager_reference(b_rep, eager_ref_cmd, out_dir, atol, rtol):
    """Graph correctness anchored to an eager reference of the same workload; returns (evidence, reason) —
    a reason means INCONCLUSIVE."""
    if eager_ref_cmd is None:
        return None, ("graph-mode validation requires an eager reference "
                      "of the same workload — none was provided")
    try:
        e_rep = run_cell(
            inject_record_tokens(_inject_save_outputs(
                eager_ref_cmd,
                os.path.join(out_dir, "eager_reference"))),
            os.path.join(out_dir, "eager_reference.json"))
    except RuntimeError as e:
        return None, (f"eager reference cell failed: {str(e)[-400:]} "
                      "— graph correctness cannot be established")
    ecmp = compare_executions(b_rep, e_rep, atol, rtol)
    # mode/cache are the DELIBERATE difference; every other fact must match
    same = ("dtype", "stage", "prompt_len", "batch", "seed",
            "steps", "warmup", "emit_tokens")
    wl_diffs = [k for k in same if b_rep.get(k) != e_rep.get(k)]
    if device_set(b_rep.get("device")) != device_set(e_rep.get("device")):
        wl_diffs.append("device")
    evidence = {"comparison": ecmp, "workload_mismatch": wl_diffs}
    if _eager_reference_rejects(ecmp, wl_diffs):
        return evidence, ("graph execution diverges from the eager "
                         "reference (or the reference failed) — no "
                         "promotion on unverified graph correctness")
    return evidence, None


def _validation_verdict(val):
    """Terminal VALIDATE verdict: proof + complete evidence precede output comparison — matching without
    them is INVALID."""
    if not val.get("execution_proven"):
        val["kind"] = "INVALID"      # outputs matching without proof is INVALID
        return val
    if val.get("missing_output_evidence"):
        val["kind"] = "INVALID"
        val["reason"] = ("no logits/output evidence — correctness unverified "
                         f"(missing {val.get('missing_output_evidence')})")
        return val
    if not val.get("state_correct"):
        val["kind"] = "FAIL"
        val["reason"] = "state/cache progression incorrect"
        return val
    if not val.get("output_correct"):
        val["kind"] = "FAIL"
        val["reason"] = "tokens and/or logits differ"
        return val
    val["kind"] = "VALID"
    val["valid"] = True
    return val


def run_validation(base_cmd, cand_cmd, out_dir, atol, rtol,
                   eager_ref_cmd=None, declared=None):
    """Phase A validation on fresh cells; graph mode requires the eager-reference cross-check; declared =
    the replacement configuration.
    """
    val = {"valid": False, "output_correct": None, "state_correct": None,
           "execution_proven": None, "tolerance": {"atol": atol, "rtol": rtol}}
    cmp, b_rep, c_rep, err = run_comparison(_inject_side(base_cmd, "baseline"),
                                            _inject_side(cand_cmd, "candidate"),
                                            out_dir, (atol, rtol))
    if err is not None:
        side, e = err
        if side == "base":
            raise RuntimeError(f"baseline validation cell failed (environment "
                               f"problem, not a candidate property):\n{e}")
        val.update(_cell_failure_outcome(e))
        return val

    if b_rep.get("mode") == "graph":
        ref, reason = _graph_eager_reference(b_rep, eager_ref_cmd, out_dir,
                                             atol, rtol)
        if ref is not None:
            val["eager_reference"] = ref
        if reason is not None:
            val.update(cmp)
            val["kind"] = "INCONCLUSIVE"
            val["reason"] = reason
            return val
        # verified against eager ground truth — same gates as every mode

    # execution proof (belt and braces; the cell already enforces it)
    val["execution_proven"] = bool((c_rep.get("pto") or {}).get("calls", 0) > 0)

    # observed execution configuration (for campaign pinning / drift checks)
    val["observed"] = {
        "mode": b_rep.get("mode"), "cache": b_rep.get("cache"),
        "dtype": b_rep.get("dtype"),
        "device_set": list(device_set(b_rep.get("device")) or []),
        "prompt_len": b_rep.get("prompt_len"), "steps": b_rep.get("steps"),
        "warmup": b_rep.get("warmup"), "emit_tokens": b_rep.get("emit_tokens"),
        "stage": b_rep.get("stage"),
        # workload identity VALIDATED here — the A/B must time exactly it
        "fingerprint": b_rep.get("execution_fingerprint"),
        # candidate-side identity (replacement binds each side to its own)
        "candidate_fingerprint": c_rep.get("execution_fingerprint"),
        # per-side impl identities VALIDATED here (sides may differ)
        "impl": {"baseline": list(_impl_identity(b_rep)),
                 "candidate": list(_impl_identity(c_rep))},
    }
    # validity by construction — the SAME gate as run_ab
    issues = validate_comparison([b_rep, c_rep], declared=_declared_ids(declared))
    if issues:
        val["kind"] = "INVALID"
        val["reason"] = "; ".join(issues)
        return val

    # THE correctness comparison (one definition everywhere)
    val.update(cmp)

    return _validation_verdict(val)


# ------------------------------------------------- path semantic validation
def validate_path(default_cmd, bench_cmd, out_dir, atol, rtol):
    """Special-path validity: default vs special path, only mode/cache may differ; invalid => research
    evidence only.
    """
    cmp, dj, bj, err = run_comparison(default_cmd, bench_cmd, out_dir,
                                      (atol, rtol),
                                      names=("path_default", "path_bench"))
    if err is not None:
        return {"benchmark_path_semantically_valid": False,
                "reason": str(err[1])[-500:],
                "note": "path validation cell failed — the path cannot be "
                        "proven valid; research evidence only"}
    # mode/cache are the DELIBERATE difference; every other fact must match
    same = ("dtype", "stage", "prompt_len", "batch", "seed",
            "steps", "warmup", "emit_tokens")
    wl_diffs = [k for k in same if dj.get(k) != bj.get(k)]
    if device_set(dj.get("device")) != device_set(bj.get("device")):
        wl_diffs.append("device")
    res = {"comparison": cmp, "workload_mismatch": wl_diffs}
    valid = (cmp["output_correct"] and cmp["state_correct"]
             and not cmp["missing_output_evidence"] and not wl_diffs)
    res["benchmark_path_semantically_valid"] = bool(valid)
    if not valid:
        res["note"] = ("benchmark path diverges on outputs/state/workload — "
                       "RESEARCH EVIDENCE ONLY, no model-level success "
                       "may be claimed on it")
    return res
