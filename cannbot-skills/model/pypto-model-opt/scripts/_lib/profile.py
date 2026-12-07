# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Measured device profile (internal): real NPU kernel facts for the
campaign's pinned stage.

RUN: the adapter trajectory under the torch_npu profiler on the CURRENT
configuration (repo + promoted enables), profiling the stage's region —
decode steps / one prefill / one end-to-end request.  Graph: capture
outside, replay inside, never under autograd.  MODULE::<path> spans fire
in the profiled run only (the A/B never profiles).

NORMALIZE — facts only:
- device busy = overlap-corrected union of kernel intervals (raw
  concurrent durations are never summed)
- kernel attribution by correlation id, else the kernel's own name
  (an honest aclnn* breakdown)
- MODULE:: spans = per-module HOST self time; module-level DEVICE
  attribution is unavailable on this stack — reported, never guessed
- a wall/device gap is diagnostic evidence, not a classification;
  region percentages are not computed (overlap makes sums dishonest)
"""
from __future__ import annotations

import json
import logging
import os
from collections import defaultdict

from _lib import SkillError
from _lib import adapter as adapter_lib
from _lib import enable as enable_lib
from _lib import regions as regions_lib

log = logging.getLogger("pypto-model-opt")


def _union_intervals(intervals):
    """Merge overlapping [ts, ts+dur] intervals — the overlap-safe 'busy' time. Naively summing profiler
    durations double-counts concurrent kernels."""
    if not intervals:
        return 0.0, 0
    ivs = sorted(intervals)
    merged = [list(ivs[0])]
    overlapping = 0
    for s, e in ivs[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
            overlapping += 1
        else:
            merged.append([s, e])
    return sum(e - s for s, e in merged), overlapping


def _device_pids(ev):
    """Pids of DEVICE (NPU) processes: chrome trace metadata marks them with an NPU label (torch_npu
    writes e.g. {"labels": "NPU 8"})."""
    pids = set()
    for e in ev:
        if not isinstance(e, dict) or e.get("ph") != "M":
            continue
        if e.get("name") != "process_labels":
            continue
        labels = str((e.get("args") or {}).get("labels", ""))
        if labels.upper().startswith("NPU"):
            pids.add(e.get("pid"))
    return pids


# only KERNEL_* Task Types are real device execution; the rest is
# host-side bookkeeping (event waits, notifications, mem ops)
_DEVICE_TASK_TYPES = ("KERNEL_",)


def _is_device_event(e, device_pids=frozenset()):
    """A CONFIRMED device kernel (device-process pid + Task Type, or legacy categories); host activity
    never qualifies."""
    if e.get("ph") != "X":
        return False
    name = e.get("name", "")
    cat = e.get("cat") or ""
    args = e.get("args") or {}
    task_type = str(args.get("Task Type", ""))
    if device_pids and e.get("pid") in device_pids:
        # on a device track: only confirmed KERNEL_* task types count
        return task_type.startswith(_DEVICE_TASK_TYPES)
    # off device tracks: legacy kernel categories only (old formats)
    cl = cat.lower()
    if cl in ("kernel", "gpu_op", "npu_op", "npu_kernel", "device"):
        return bool(name) and "async" not in cl
    return False


def _is_cpu_op(e):
    return (e.get("ph") == "X" and e.get("cat") == "cpu_op") or \
        (e.get("ph") == "X" and str(e.get("name", "")).startswith("aten::"))


def _host_events(ev, device_pids):
    """Host timed events minus pure bookkeeping (enqueue/dequeue, async flow markers)."""
    out = []
    for e in ev:
        if not isinstance(e, dict) or e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        if cat in ("enqueue", "dequeue") or "async" in cat:
            continue
        if _is_device_event(e, device_pids):
            continue
        out.append(e)
    return out


def _split_events(ev):
    """Split chrome events into (cpu_ops, dev_events, device_pids) — confirmed device kernels only."""
    device_pids = _device_pids(ev)
    cpu_ops, dev_events = [], []
    for e in ev:
        if not isinstance(e, dict):
            continue
        if _is_device_event(e, device_pids):
            dev_events.append(e)
        elif _is_cpu_op(e):
            cpu_ops.append(e)
    return cpu_ops, dev_events, device_pids


def aten_name(op_event):
    return str(op_event.get("name", "")).split("::")[-1].split(".")[0] if op_event else None


def attribute(cpu_ops, dev_events):
    """Map each device event to the launching aten op by correlation id ONLY (no temporal guessing)."""
    by_corr = {}
    for c in cpu_ops:
        corr = (c.get("args") or {}).get("correlation")
        if corr is not None:
            by_corr.setdefault(corr, c)
    out, unmatched = [], 0
    for d in dev_events:
        corr = (d.get("args") or {}).get("correlation")
        owner = by_corr.get(corr)
        if owner is None:
            unmatched += 1
        out.append((d, owner))
    return out, unmatched


def _per_op_times(pairs):
    """Raw device time per launching op (unattributed kernels keep their own name)."""
    per_op = defaultdict(lambda: {"us": 0.0, "count": 0})
    for d, owner in pairs:
        # no correlation owner -> the kernel's own name (honest aclnn*
        # breakdown)
        key = aten_name(owner) if owner is not None else \
            str(d.get("name", "")).split("::")[-1].split(".")[0]
        per_op[key]["us"] += float(d.get("dur", 0.0))
        per_op[key]["count"] += 1
    return per_op


def _wall_gap_check(result, step_ms):
    """Add the wall-gap fact and the physical plausibility check."""
    result["wall_gap_ms_per_step"] = round(
        max(step_ms - result["device_busy_ms_per_step"], 0.0), 4)
    if result["device_busy_ms_per_step"] > step_ms * 1.05:
        result["valid"] = False
        result["issues"] = [
            f"device busy {result['device_busy_ms_per_step']} ms/step "
            f"exceeds wall {step_ms} ms/step (physically implausible — "
            "profiling window error)"]
        log.warning("device profile INVALID — do not use it for "
                    "candidate selection")


def _host_summary(host_events, steps):
    """Top host spans by raw duration; never mixed into device facts."""
    n = max(steps, 1)
    per_name = defaultdict(lambda: {"us": 0.0, "count": 0})
    for e in host_events:
        key = str(e.get("name", ""))[:80] or "<unnamed>"
        per_name[key]["us"] += float(e.get("dur", 0.0))
        per_name[key]["count"] += 1
    top = sorted(per_name.items(), key=lambda kv: -kv[1]["us"])[:10]
    return {
        "events": len(host_events),
        "top_host_spans_ms_per_step": [
            {"name": k, "ms_per_step": round(v["us"] / 1e3 / n, 4),
             "calls_per_step": round(v["count"] / n, 1)}
            for k, v in top],
    }


# ------------------------------------------- stream / module host facts
_ANNOTATION_PREFIX = "MODULE::"


def annotate(model):
    """Wrap module forwards in MODULE:: record_function spans — host-timeline facts only, no semantic
    change.
    """
    from torch.profiler import record_function
    wrapped = 0
    for name, mod in model.named_modules():
        if not name or mod is model:
            continue
        orig = mod.forward

        def fwd(*args, _orig=orig, _name=name, **kwargs):
            with record_function(_ANNOTATION_PREFIX + _name):
                return _orig(*args, **kwargs)
        mod.forward = fwd
        wrapped += 1
    return wrapped


def _annotations(ev):
    """record_function spans exported as cpu_op events named MODULE::<path>."""
    out = []
    for e in ev:
        if not isinstance(e, dict) or e.get("ph") != "X":
            continue
        if str(e.get("name", "")).startswith(_ANNOTATION_PREFIX):
            out.append(e)
    return out


def _module_self_us(ann_events):
    """Self time per MODULE:: span (nested spans subtracted — no double counting)."""
    spans = sorted(
        ((float(e.get("ts", 0)), float(e.get("ts", 0)) + float(e.get("dur", 0)),
          str(e["name"])[len(_ANNOTATION_PREFIX):]) for e in ann_events),
        key=lambda s: (s[0], -(s[1] - s[0])))
    out, stack = [], []          # stack: [name, child_covered_us, dur, end]
    for s0, s1, name in spans:
        while stack and s0 >= stack[-1][3]:
            nm, cov, dur, _ = stack.pop()
            out.append((nm, dur - cov))
        if stack:
            stack[-1][1] += s1 - s0        # covered by this child span
        stack.append([name, 0.0, s1 - s0, s1])
    while stack:
        nm, cov, dur, _ = stack.pop()
        out.append((nm, dur - cov))
    return out


def _host_module_facts(ann_events, steps):
    """Per-module-group HOST self time; never device time, instrumentation overhead included."""
    if not ann_events:
        return {"available": False,
                "reason": "no MODULE:: host spans (graph replays re-enter "
                          "no forwards, or annotation absent)"}
    n = max(steps, 1)
    groups = defaultdict(lambda: {"us": 0.0, "count": 0})
    for name, self_us in _module_self_us(ann_events):
        g = regions_lib.strip_layer(name) or name
        groups[g]["us"] += self_us
        groups[g]["count"] += 1
    top = sorted(groups.items(), key=lambda kv: -kv[1]["us"])[:15]
    return {
        "available": True,
        "modules": [{"module": g, "host_self_ms_per_step":
                     round(v["us"] / 1e3 / n, 4),
                     "host_spans_per_step": round(v["count"] / n, 1)}
                    for g, v in top],
        "note": "HOST dispatch self time per group (nested-safe, layers "
                "merged); NOT device time",
    }


def _module_attribution(pairs, dev_events, ann_events):
    """Device-time attribution is UNAVAILABLE on this stack (no correlation ids) — reported, never
    guessed."""
    if not ann_events:
        return {"available": False,
                "reason": "no MODULE:: host spans (graph replays re-enter "
                          "no forwards, or annotation absent) — device "
                          "time cannot be grouped by module"}
    linked = sum(1 for _, owner in pairs if owner is not None)
    if not linked:
        return {"available": False,
                "reason": f"0/{len(dev_events)} kernels carry correlation "
                          "links (torch_npu chrome export has no "
                          "correlation ids) — module attribution would "
                          "require name/order guesses"}
    return {"available": False,
            "reason": f"{linked}/{len(dev_events)} kernels carry "
                      "correlation links — module device-time attribution "
                      "not implemented; derive per-module facts from "
                      "trace.json if needed"}


def _inconclusive_profile(out, header, ev, ann, device_pids, steps):
    """A trace with NO confirmed device execution is INCONCLUSIVE (valid=False): it must never feed device
    bottleneck analysis."""
    hosts = _host_events(ev, device_pids)
    result = dict(header)
    result.update({
        "device_busy_ms_per_step": 0.0,
        "kernel_launches_per_step": 0.0, "overlapping_events": 0,
        "unattributed_events": 0, "ops": [],
        "host_module_facts": _host_module_facts(ann, steps),
        "module_attribution": {
            "available": False,
            "reason": "no CONFIRMED device kernel events in the trace "
                      "— no device time to attribute"},
        "valid": False,
        "issues": ["no CONFIRMED device kernel events (device-process "
                   "Task Type KERNEL_*) — INCONCLUSIVE, not usable for "
                   "device bottleneck analysis"],
        "host_facts": _host_summary(hosts, steps),
    })
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    log.warning("device profile INCONCLUSIVE (no confirmed device "
                "kernels; %d host events) — do not use it for device "
                "bottleneck analysis", len(hosts))
    return result


def _device_profile(out, header, ev, ann, cpu_ops, dev_events,
                    device_pids, steps, step_ms):
    """Measured device facts: the overlap-safe busy time + per-op raw times/counts; host facts kept
    separate."""
    pairs, unmatched = attribute(cpu_ops, dev_events)
    per_op = _per_op_times(pairs)
    n = max(steps, 1)
    busy_us, overlapping = _union_intervals(
        [(float(d.get("ts", 0)), float(d.get("ts", 0)) + float(d.get("dur", 0)))
         for d in dev_events])
    ops = [{"op": name,
            "raw_device_ms_per_step": round(v["us"] / 1e3 / n, 4),
            "calls_per_step": round(v["count"] / n, 1)}
           for name, v in sorted(per_op.items(), key=lambda kv: -kv[1]["us"])]
    result = dict(header)
    result.update({
        "device_busy_ms_per_step": round(busy_us / 1e3 / n, 4),
        "kernel_launches_per_step": round(len(dev_events) / n, 1),
        "overlapping_events": overlapping,
        "unattributed_events": unmatched,
        "ops": ops,
        "host_module_facts": _host_module_facts(ann, steps),
        "module_attribution": _module_attribution(pairs, dev_events, ann),
        "host_facts": _host_summary(_host_events(ev, device_pids), steps),
        "valid": True, "issues": [],
    })
    if step_ms:
        _wall_gap_check(result, step_ms)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    log.info(f"device_profile -> {out} (busy "
             f"{result['device_busy_ms_per_step']} ms/step, wall {step_ms}, "
             f"{unmatched} unattributed events)")
    for o in ops[:8]:
        log.info(f"  {o['raw_device_ms_per_step']} ms/step  {o['op']}  "
                 f"x{o['calls_per_step']}")
    return result


def normalize(trace_path, steps, out, step_ms=None, stage=None):
    """Attribute device time to the launching ops (correlation id or kernel name); steps is the divisor;
    no confirmed device execution = INCONCLUSIVE.
    """
    with open(trace_path) as f:
        raw = json.load(f)
    ev = raw if isinstance(raw, list) else raw.get("traceEvents", [])
    cpu_ops, dev_events, device_pids = _split_events(ev)
    ann = _annotations(ev)
    header = {"trace": trace_path, "steps": steps, "step_ms": step_ms,
              "stage": stage}
    if not dev_events:
        return _inconclusive_profile(out, header, ev, ann, device_pids,
                                     steps)
    return _device_profile(out, header, ev, ann, cpu_ops, dev_events,
                           device_pids, steps, step_ms)


# ------------------------------------------------------------------- run mode
PROFILE_STEPS = 5       # decode steps per profile (the shorter sample)


def _decode_profile_steps(plan):
    """The decode window's step count: the SHORTER sample."""
    return min(PROFILE_STEPS, plan.steps)


def profile_units(plan):
    """Per-unit divisor: profiled decode steps for decode, ONE request for prefill/full."""
    stage = getattr(plan, "stage", "decode") or "decode"
    return _decode_profile_steps(plan) if stage == "decode" else 1


def profile_window(adapter, model, ctx, cfg, plan, prof, trace_name):
    """Frozen workload prep OUTSIDE, the timed-equivalent region INSIDE (graph full replays the warmed graph)."""

    def sync():
        if hasattr(adapter, "sync"):
            adapter.sync(cfg["device"])

    state = adapter.prepare_workload(model, ctx, cfg)
    state = adapter.run_prefill(model, state, cfg)
    # warmup outside the window, as in a cell (graph: first step = capture)
    state = adapter.run_decode(model, state, cfg,
                               steps=cfg.get("warmup", 2))
    if getattr(plan, "stage", "decode") == "decode":
        # emit region outside — advance to the measured range
        state = adapter.run_decode(model, state, cfg,
                                   steps=cfg.get("emit_tokens", 0))
    sync()
    # graph full: capture + rewind outside (as _timed_full); inside prefill + replays
    wstate = None
    if plan.mode == "graph" and getattr(plan, "stage",
                                        "decode") == "full":
        if not hasattr(adapter, "rewind_request"):
            raise SkillError(
                "PREFLIGHT FAILED: stage=full + mode=graph requires the "
                "adapter's rewind_request(model, state, cfg) support "
                "(reusing the warmed graph with correctly reset "
                "buffers); refusing to profile")
        wstate = adapter.prepare_workload(model, ctx, cfg)
        adapter.run_prefill(model, wstate, cfg)
        adapter.run_decode(model, wstate, cfg, steps=1)   # the capture
        adapter.rewind_request(model, wstate, cfg)
        sync()
    with prof:
        if getattr(plan, "stage", "decode") in ("prefill", "full"):
            if wstate is None:
                wstate = adapter.prepare_workload(model, ctx, cfg)
            adapter.run_prefill(model, wstate, cfg)
            if getattr(plan, "stage", "decode") == "full":
                # the whole frozen request (divisor 1)
                adapter.run_decode(model, wstate, cfg, steps=plan.steps)
        else:
            # the shorter sample: first steps of the measured range
            adapter.run_decode(model, state, cfg,
                               steps=_decode_profile_steps(plan))
        sync()
    prof.export_chrome_trace(trace_name)
    # CANN analyse may abort mid-export, truncating the trace — fail here
    try:
        with open(trace_name) as f:
            json.load(f)
    except (OSError, ValueError) as e:
        raise SkillError(
            f"profiler export invalid ({trace_name}: {e}) — the torch_npu/"
            "CANN analyse step truncated the chrome trace; the device "
            "profile is unavailable on this stack") from e
    return trace_name


def run_profile(out_dir, adapter_path, rest, plan):
    """Drive the adapter under the profiler on the current configuration; capture outside, replays inside."""
    adapter = adapter_lib.load_adapter(adapter_path)
    ns = adapter_lib.adapter_args(adapter, rest)
    model, ctx = adapter.build(ns)
    if plan.repo_enable:
        if not os.path.exists(plan.repo_enable):
            raise SkillError(f"repo enable file missing: {plan.repo_enable} — "
                             "profiling the current configuration requires "
                             "the frozen baseline wiring")
        with open(plan.repo_enable) as f:
            enable_lib.apply_repo_enable(model, json.load(f))
    for f in plan.enables:
        fn, _ = enable_lib.load_enable(f)
        fn(model)
    # profiling-only MODULE:: spans — fire during capture only, never replays
    n_ann = annotate(model)
    log.debug("profile: %d module forwards annotated (MODULE:: spans)", n_ann)
    cfg = adapter.execution_config(ns, mode=plan.mode, cache=plan.cache,
                                    steps=plan.steps, warmup=plan.warmup,
                                    emit_tokens=plan.emit_tokens)
    stage = getattr(plan, "stage", "decode") or "decode"

    from torch_npu.profiler import profile, ProfilerActivity
    os.makedirs(out_dir, exist_ok=True)
    # pin torch_npu profiling work dirs into the output dir (unset-only)
    saved_work_path = os.environ.get("ASCEND_WORK_PATH")
    if saved_work_path is None:
        os.environ["ASCEND_WORK_PATH"] = out_dir
    try:
        trace_path = os.path.join(out_dir,
                                  f"trace_{plan.mode}_{stage}.json")
        profile_window(adapter, model, ctx, cfg, plan,
                        profile(activities=[ProfilerActivity.CPU,
                                            ProfilerActivity.NPU]),
                        trace_path)
        log.info(f"chrome trace -> {trace_path} (mode={plan.mode}; profiled "
                 f"stage: {stage}"
                  + (f", decode steps: {_decode_profile_steps(plan)} of "
                     f"{plan.steps} measured" if stage == "decode"
                     else ", one request")
                  + "; module spans: "
                  + ("annotated (host facts)" if n_ann else "n/a") + ")")
        return trace_path
    finally:
        if saved_work_path is None:
            os.environ.pop("ASCEND_WORK_PATH", None)
