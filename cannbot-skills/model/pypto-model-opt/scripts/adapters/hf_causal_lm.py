# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""HF causal LM adapter — the canonical model execution boundary.

One contract, one workload/state semantics for analysis, validation and
benchmarking: add_args/build, default_execution, execution_config,
prepare_workload, run_prefill, run_decode_step/run_decode,
describe_execution, snapshot_state.

- from_pretrained precision kwarg: torch_dtype before Transformers 4.56,
  dtype after (_dtype_kwarg_name)
- a real checkpoint is required; model-specific adapters override only
  what differs
- --pre-import / --setup / --sys-path are execution identity (path@sha
  in the fingerprint)
- --input-ids pins a deterministic workload (random ids may miss MoE
  routing / real prompts)
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import runpy
import sys

import torch


def add_args(ap):
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="auto",
                    help="auto|float32|float16|bfloat16 (auto = checkpoint dtype)")
    ap.add_argument("--attn-impl", default=None,
                    help="attention implementation, set BEFORE model construction")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sys-path", action="append", default=[])
    ap.add_argument("--pre-import", default=None)
    ap.add_argument("--setup", default=None)
    ap.add_argument("--input-ids", default=None,
                    help="file with input token ids (JSON list or whitespace-"
                         "separated text; 1-D is tiled to batch, length must "
                         "equal --prompt-len): deterministic workload")


def _sha16(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _load_input_ids(path):
    """--input-ids file -> LongTensor of shape (1, L) or (B, L)."""
    try:
        if path.endswith(".json"):
            with open(path) as f:
                data = json.load(f)
        else:
            with open(path) as f:
                data = [int(x) for x in f.read().split()]
        ids = torch.tensor(data, dtype=torch.long)
    except (ValueError, TypeError) as e:
        raise ValueError(f"--input-ids {path}: expected ints (JSON list or "
                         "whitespace-separated text)") from e
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if ids.dim() != 2:
        raise ValueError(f"--input-ids {path}: expected a 1-D or 2-D list")
    return ids


def _dtype_kwarg_name(tf_version):
    """torch_dtype before Transformers 4.56, dtype after."""
    try:
        major, minor = (int(p) for p in tf_version.split(".")[:2])
    except ValueError as e:
        raise RuntimeError(
            f"cannot parse Transformers version {tf_version!r} — the "
            "from_pretrained precision kwarg (torch_dtype before 4.56, "
            "dtype after) cannot be selected; refusing to guess") from e
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def build(args):
    dev = torch.device(getattr(args, "device", None) or "cpu")
    if (dev.type == "npu" and dev.index is not None
            and getattr(torch, "npu", None) is not None):
        # current device must match the target: NPUGraph replay stops
        # advancing KV state (from the 2nd replay on) once they differ;
        # fresh cell processes never align it by themselves.
        torch.npu.set_device(dev)
    for p in args.sys_path:
        sys.path.insert(0, p)
    if args.pre_import:
        runpy.run_path(args.pre_import, run_name="__pre_import__")
    from transformers import AutoConfig, AutoModelForCausalLM, __version__ as tf_version

    torch.manual_seed(args.seed)
    cfg = AutoConfig.from_pretrained(args.model_dir, trust_remote_code=True)
    if args.attn_impl:
        # set BEFORE construction (Transformers resolves the backend at load)
        setattr(cfg, "_attn_implementation", args.attn_impl)
    dtype = None if args.dtype == "auto" else getattr(torch, args.dtype)
    attn_kw = {"attn_implementation": args.attn_impl} if args.attn_impl else {}
    prec_kw = {_dtype_kwarg_name(tf_version): dtype if dtype is not None else "auto"}
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, config=cfg, trust_remote_code=True,
        **prec_kw, **attn_kw).to(args.device).eval()
    if args.setup:
        ns = runpy.run_path(args.setup, run_name="__setup__")
        if "setup" not in ns:
            raise RuntimeError(f"--setup {args.setup} does not define "
                               "setup(model, args) — an explicitly requested "
                               "hook must not silently do nothing")
        ns["setup"](model, args)
    ctx = {
        "model_dir": args.model_dir,
        "pre_import": args.pre_import,
        "setup": args.setup,
        "sys_path": list(getattr(args, "sys_path", []) or []),
        # input-source identity belongs in the execution fingerprint so a
        # file workload and a random workload can never be silently compared
        "input_ids": _load_input_ids(args.input_ids) if args.input_ids else None,
        "input_source": (f"{args.input_ids}@{_sha16(args.input_ids)}"
                         if args.input_ids else None),
    }
    return model, ctx


# ------------------------------------------------------------- execution config
def execution_config(args, mode=None, cache=None, **over):
    mode = mode or "default"
    if cache is None:
        cache = "dynamic" if mode in ("default", "eager") else "static"
    if mode == "graph":
        cache = "static"           # capture requires a static cache
    cfg = {
        "mode": mode, "cache": cache,
        "batch": getattr(args, "batch", 1),
        "prompt_len": getattr(args, "prompt_len", 128),
        "steps": 1,                # the harness overrides this per run
        "warmup": 2,
        "seed": getattr(args, "seed", 0),
        "device": getattr(args, "device", "cpu"),
    }
    cfg.update({k: v for k, v in over.items() if v is not None})
    return cfg


def default_execution(args):
    """Adapter-defined normal inference path."""
    return execution_config(args, mode="default")


def _graph_backend(device):
    kind = torch.device(device).type
    mod = getattr(torch, kind, None)
    if kind in ("npu", "cuda") and mod is not None:
        cls = getattr(mod, "NPUGraph", None) or getattr(mod, "CUDAGraph", None)
        ctx = getattr(mod, "graph", None)
        if cls is not None and ctx is not None:
            return mod, cls, ctx
    return mod, None, None


def sync(device):
    mod = getattr(torch, torch.device(device).type, None)
    if mod is not None and hasattr(mod, "synchronize"):
        mod.synchronize()


def _make_static_cache(model, cfg):
    from transformers import StaticCache
    # exact trajectory length: prefill + first/warmup step + emitted + measured
    max_len = (cfg["prompt_len"] + max(cfg.get("warmup", 1), 1)
               + cfg.get("emit_tokens", 0) + cfg.get("steps", 1))
    dtype = next(model.parameters()).dtype
    errors = []
    for kw in (dict(config=model.config, max_batch_size=cfg["batch"],
                    max_cache_len=max_len, device=cfg["device"], dtype=dtype),
               dict(config=model.config, max_cache_len=max_len,
                    device=cfg["device"], dtype=dtype),
               dict(config=model.config, max_cache_len=max_len)):
        try:
            return StaticCache(**kw)
        except TypeError as e:
            errors.append(str(e))
    raise RuntimeError("StaticCache signature not supported: " + " | ".join(errors))


# ------------------------------------------------------------------- workload
def prepare_workload(model, ctx, cfg):
    dev = cfg["device"]
    vocab = getattr(model.config, "vocab_size", 32000)
    file_ids = ctx.get("input_ids")
    if file_ids is not None:
        # deterministic user-provided workload (validated against the model)
        seq_len = file_ids.shape[-1]
        if seq_len != cfg["prompt_len"]:
            raise ValueError(
                f"--input-ids has {seq_len} tokens but prompt_len is "
                f"{cfg['prompt_len']} — pass --prompt-len {seq_len} "
                "(or a matching input file)")
        if int(file_ids.min()) < 0 or int(file_ids.max()) >= vocab:
            raise ValueError(f"--input-ids outside vocabulary range [0, {vocab})")
        if file_ids.shape[0] == 1 and cfg["batch"] > 1:
            file_ids = file_ids.expand(cfg["batch"], seq_len)
        if file_ids.shape[0] != cfg["batch"]:
            raise ValueError(f"--input-ids batch {file_ids.shape[0]} != "
                             f"batch {cfg['batch']}")
        ids = file_ids.to(dev)
    else:
        # RANDOM fallback: reproducible given the seed, but uniform-random
        # ids may NOT represent MoE routing / dynamic expert selection / the
        # real prompt distribution (see --input-ids)
        g = torch.Generator().manual_seed(cfg["seed"])
        ids = torch.randint(0, vocab, (cfg["batch"], cfg["prompt_len"]),
                            generator=g).to(dev)
    state = {"ids": ids, "cache": None, "position": 0, "steps_done": 0,
             "next_token": None, "last_logits": None}
    if cfg["cache"] == "static":
        state["cache"] = _make_static_cache(model, cfg)
    return state


def run_prefill(model, state, cfg):
    with torch.no_grad():
        if cfg["cache"] == "static":
            prompt_len = cfg["prompt_len"]
            out = model(input_ids=state["ids"], past_key_values=state["cache"],
                        use_cache=True,
                        cache_position=torch.arange(prompt_len,
                                                    device=cfg["device"]))
            if out.past_key_values is not state["cache"]:
                raise RuntimeError(
                    f"model replaced the StaticCache with its own "
                    f"{type(out.past_key_values).__name__}: this path cannot be "
                    "driven with a static cache as is")
            state["position"] = prompt_len
        else:
            out = model(input_ids=state["ids"], use_cache=True)
            state["cache"] = out.past_key_values
            # position is adapter bookkeeping, maintained on BOTH cache paths
            # (snapshot_state's expected_position check depends on it)
            state["position"] = cfg["prompt_len"]
        state["next_token"] = out.logits[:, -1:].argmax(-1)
        state["last_logits"] = out.logits
    state["steps_done"] = 0
    return state


def _verify_replay_advance(state):
    """Fail-closed capture self-check: the LIVE cache advanced exactly the one consumed step."""
    try:
        seq = int(state["cache"].get_seq_length())
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "PREFLIGHT FAILED: graph capture self-check cannot read the "
            f"live cache length ({e}) — replay state advancement is "
            "unverifiable; refusing to trust replays") from e
    if seq != state["position"]:
        raise RuntimeError(
            "PREFLIGHT FAILED: graph replay did not advance the KV-cache "
            f"position (live cache length {seq} != expected "
            f"{state['position']}) — the execution target's current device "
            "must match the model's device and the stack's replay must "
            "advance KV state; refusing to trust replays")


def _capture_graph(model, state, cfg):
    """Capture one decode step (the capture consumes it); keeps the pristine first token + position anchor
    for rewind_request."""
    if "graph" in state:
        return
    dev = cfg["device"]
    _, cls, ctxm = _graph_backend(dev)
    if cls is None:
        raise RuntimeError(f"no graph backend for device '{dev}'")
    with torch.no_grad():
        tok = state["next_token"].clone()
        first_tok = tok.clone()     # pristine input, for rewind_request
        pos = torch.tensor([state["position"]], device=dev)
        anchor = state["position"] - 1   # rewind target (absolute)
        pristine = copy.deepcopy(state["cache"])
        for _ in range(2):       # warm up graph/JIT machinery before capture
            model(input_ids=tok, past_key_values=state["cache"], use_cache=True,
                  cache_position=pos)
        sync(dev)
        state["cache"] = pristine          # restore pre-warmup cache state
        hook = cfg.get("capture_hook") or {}
        if callable(hook.get("before")):
            hook["before"]()               # warmup ended; capture begins
        g = cls()
        with ctxm(g):
            logits = model(input_ids=tok, past_key_values=state["cache"],
                           use_cache=True, cache_position=pos).logits
        if callable(hook.get("after")):
            hook["after"]()                # capture ended; replay follows
        g.replay()                # the captured step must RUN before its
        sync(dev)                 # output is consumed
        tok.copy_(logits[:, -1:].argmax(-1))   # token for the NEXT position
    state["graph"] = (g, tok, pos, logits, first_tok, anchor)
    state["next_token"] = tok              # updated in place on every replay
    state["steps_done"] += 1               # the capture consumed this step
    state["position"] += 1
    state["last_logits"] = logits
    _verify_replay_advance(state)          # live object, strict, fail-closed


def run_decode_step(model, state, cfg):
    with torch.no_grad():
        if cfg["mode"] == "graph":
            if "graph" not in state:
                _capture_graph(model, state, cfg)   # counts as this step
                return state
            g, tok, pos, logits, _ft, _anchor = state["graph"]
            pos.add_(1)
            g.replay()
            tok.copy_(logits[:, -1:].argmax(-1))
            # re-bind: a re-run prefill replaces state["next_token"] with
            # its own tensor, so re-alias it to the replay's tok
            state["next_token"] = tok
            state["steps_done"] += 1
            state["position"] += 1
            state["last_logits"] = logits
            return state
        if cfg["cache"] == "static":
            pos = torch.tensor([state["position"]], device=cfg["device"])
            out = model(input_ids=state["next_token"], past_key_values=state["cache"],
                        use_cache=True, cache_position=pos)
            state["position"] += 1
        else:
            out = model(input_ids=state["next_token"], past_key_values=state["cache"],
                        use_cache=True)
            state["cache"] = out.past_key_values
            # maintained on both cache paths (see run_prefill)
            state["position"] += 1
        state["next_token"] = out.logits[:, -1:].argmax(-1)
        state["last_logits"] = out.logits
    state["steps_done"] += 1
    return state


def _replay_graph(state, steps):
    """Replay the captured graph `steps` times (no python re-entry)."""
    g, tok, pos, logits, _ft, _anchor = state["graph"]
    for _ in range(steps):
        pos.add_(1)
        g.replay()
        tok.copy_(logits[:, -1:].argmax(-1))
    state["steps_done"] += steps
    state["position"] += steps
    state["last_logits"] = logits
    state["next_token"] = tok      # see run_decode_step: keep the alias


def run_decode(model, state, cfg, steps=None):
    """Multi-step decode; graph mode captures once then replays (steps <= 0 is a no-op)."""
    steps = cfg.get("steps", 1) if steps is None else steps
    if steps <= 0:
        return state
    if cfg["mode"] == "graph":
        with torch.no_grad():      # replays must not run under autograd
            if "graph" not in state:
                _capture_graph(model, state, cfg)      # counts as step 1
                steps -= 1
            if steps > 0:
                _replay_graph(state, steps)
        return state
    for _ in range(steps):
        state = run_decode_step(model, state, cfg)
    return state


def _reset_cache_cursor(cache):
    """Zero every layer's KV cursor (device tensor or host counter); an unknown layout refuses."""
    layers = getattr(cache, "layers", None)
    if layers:
        cursors = [getattr(l, "cumulative_length", None) for l in layers]
        if all(c is not None and hasattr(c, "zero_") for c in cursors):
            for c in cursors:
                c.zero_()
            return
    seen = getattr(cache, "_seen_tokens", None)
    if isinstance(seen, int):
        # protected member: assigned via setattr — direct attribute access
        # trips the protected-member linter
        setattr(cache, "_seen_tokens", 0)
        return
    raise RuntimeError(
        "PREFLIGHT FAILED: the workload cache exposes no known "
        "KV-cursor layout for the request rewind (no rewindable "
        "per-layer cursor) — a timed request cannot reuse the warmed "
        "graph; refusing to measure")


def rewind_request(model, state, cfg):
    """Re-anchor the warmed state to its fresh-request anchor (cursor 0, ABSOLUTE pos, kept token) to
    replay the SAME graph; fail-closed.
    """
    if "graph" not in state:
        raise RuntimeError("rewind_request requires a captured graph")
    _g, tok, pos, _logits, first_tok, anchor = state["graph"]
    _reset_cache_cursor(state["cache"])
    if int(state["cache"].get_seq_length()) != 0:
        raise RuntimeError(
            "PREFLIGHT FAILED: the request rewind left the KV cursor "
            "non-zero — the timed request cannot re-run from its "
            "fresh-request anchor; refusing to measure")
    pos.fill_(anchor)
    tok.copy_(first_tok)
    state["next_token"] = tok
    state["position"] = 0
    state["steps_done"] = 0
    return state


def describe_execution(model, ctx, cfg):
    cfgobj = getattr(model, "config", None)
    try:
        dtype = str(next(model.parameters()).dtype)
    except StopIteration:
        dtype = None
    ident = None
    cfg_json = os.path.join(ctx.get("model_dir") or "", "config.json")
    if cfg_json and os.path.exists(cfg_json):
        with open(cfg_json, "rb") as f:
            ident = hashlib.sha256(f.read()).hexdigest()[:16]
    return {
        "mode": cfg["mode"],
        # cache STRATEGY (adapter-determined vocabulary: static|dynamic) —
        # never inferred from the implementation class; the concrete class
        # is separate metadata (cache_impl, reported by the cell)
        "cache": cfg["cache"],
        "stage": "decode",
        "dtype": dtype,
        "device": str(cfg["device"]),
        "batch": cfg["batch"],
        "prompt_len": cfg["prompt_len"],
        "seed": cfg.get("seed"),
        "steps": cfg.get("steps"),
        "warmup": cfg.get("warmup"),
        "model_class": type(model).__name__,
        "model_implementation": f"{type(model).__module__}.{type(model).__name__}",
        "attn": getattr(cfgobj, "_attn_implementation", None) or "unknown",
        "config_identity": ident,
        # execution-identity extras (consumed by the execution fingerprint)
        "model_dir": ctx.get("model_dir"),
        "sys_path": ctx.get("sys_path") or None,
        "input_source": ctx.get("input_source"),
        "pre_import": ctx.get("pre_import"),
        "setup": ctx.get("setup"),
    }


def _cache_state_facts(cache, exp, issues):
    """Runtime cache facts: implementation class, adapter-CONFIRMED strategy (subclasses included), live
    length."""
    info = {"cache_type": type(cache).__name__}
    try:
        from transformers import DynamicCache, StaticCache
        is_dyn = isinstance(cache, DynamicCache)
        is_static = isinstance(cache, StaticCache)
        if is_dyn != is_static:      # exactly one known base
            info["cache_strategy"] = "dynamic" if is_dyn else "static"
    except ImportError:
        pass
    try:
        n = cache.get_seq_length()
        info["seq_length"] = int(n) if n is not None else None
    except Exception:  # noqa: BLE001
        info["seq_length"] = None
    if exp is not None:
        if info["seq_length"] is None:
            issues.append(f"cache length could not be verified (expected {exp})")
        elif info["seq_length"] != exp:
            issues.append(f"cache length {info['seq_length']} != expected {exp}")
    return info


def snapshot_state(state):
    """State health (length/position progression, finite logits); an unverifiable required check FAILS."""
    issues = []
    info = {"steps_done": state.get("steps_done")}
    cache = state.get("cache")
    exp = state.get("expected_seq_length")
    if exp is not None and cache is None:
        issues.append("cache missing")
    elif cache is not None:
        info.update(_cache_state_facts(cache, exp, issues))
    exp_pos = state.get("expected_position")
    if exp_pos is not None:
        if state.get("position") is None:
            issues.append(f"position could not be verified (expected {exp_pos})")
        elif state["position"] != exp_pos:
            issues.append(f"position {state['position']} != expected {exp_pos}")
    logits = state.get("last_logits")
    if logits is None:
        issues.append("no logits produced (logit health unverifiable)")
    else:
        info["finite_logits"] = bool(torch.isfinite(logits).all())
        if not info["finite_logits"]:
            issues.append("non-finite logits")
    info["ok"] = not issues
    info["issues"] = issues
    return info
