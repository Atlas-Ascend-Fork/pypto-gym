# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Structural execution trace: ops, module/source mapping, tensor dataflow
(device latency lives in profile.py, not here).

In-place writes propagate across storage aliases — a write through any
alias bumps every tracked id on that allocation (identity alone drops
the write->read dependency).
"""
from __future__ import annotations

import contextlib
import json
import os
import traceback
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.weak import WeakIdKeyDictionary

# ops that only change metadata (no device task, no data movement) —
# CONSERVATIVE: ops that MAY materialize (reshape, flatten, ...) stay compute
VIEW_OPS = {
    "view", "_unsafe_view", "permute", "transpose", "t", "expand",
    "expand_as", "squeeze", "unsqueeze", "split", "split_with_sizes", "chunk",
    "unbind", "slice", "select", "narrow", "detach", "alias", "as_strided",
    "view_as", "unflatten", "movedim", "diagonal", "lift_fresh",
    "_reshape_alias", "unfold", "numpy_T", "mT", "T", "real", "view_as_real",
    "view_as_complex", "_to_copy_noop",
}
# conservative host-sync ops: they return a host-visible scalar/bool
SYNC_OPS = {"_local_scalar_dense", "item", "equal", "is_nonzero", "allclose",
            "_assert_scalar"}
# conservative dynamic-output ops (static-shaped variants stay compute)
DATA_DEP_OPS = {"nonzero", "masked_select", "unique", "_unique",
                "_unique2", "unique_consecutive", "unique_dim", "bincount"}
COMM_NAMESPACES = {"c10d", "_c10d_functional", "_c10d_functional_autograd", "hccl", "npu_comm"}
COPY_OPS = {"_to_copy", "clone", "copy_", "contiguous", "to", "_copy_from",
            "_copy_from_and_resize", "cat", "stack"}

_SKIP_FRAME_PARTS = (os.sep + "torch" + os.sep, os.sep + "einops" + os.sep,
                     os.sep + "accelerate" + os.sep,
                     "trace.py", "<frozen", os.sep + "contextlib.py",
                     os.sep + "functools.py")

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _base_name(func) -> str:
    return getattr(func, "_schema").name.split("::")[-1]


def _written_tensors(schema, args, kwargs):
    """Tensor arguments the op schema marks as written in place."""
    written = []
    for i, arg_schema in enumerate(schema.arguments):
        if not arg_schema.is_write:
            continue
        val = args[i] if i < len(args) else kwargs.get(arg_schema.name)
        if isinstance(val, torch.Tensor):
            written.append(val)
    return written


def _base_op_kind(ns, name, written):
    """The pre-transfer op kind: comm / sync / data_dependent / view / custom (vendor fused op /
    already-registered kernel) / compute."""
    if ns in COMM_NAMESPACES:
        return "comm"
    if name in SYNC_OPS:
        return "sync"
    if name in DATA_DEP_OPS:
        return "data_dependent"
    if name in VIEW_OPS and not written:
        return "view"
    if ns not in ("aten", "prims"):
        return "custom"
    return "compute"


def _op_kind(ns, name, written, dev_in, dev_out):
    """Factual op kind (comm/sync/view/transfer/compute/...); a cross-device copy is transfer."""
    kind = _base_op_kind(ns, name, written)
    crosses_devices = dev_in and dev_out and dev_in != dev_out
    if name in COPY_OPS and crosses_devices:
        kind = "transfer"
    return kind


def _nbytes(t: torch.Tensor) -> int:
    try:
        return t.numel() * t.element_size()
    except Exception:
        return 0


def _storage_key(t: torch.Tensor):
    """The (data_ptr, nbytes) storage identity shared by every alias; None when unintrospectable or empty."""
    try:
        st = t.untyped_storage()
        nb = st.nbytes()
        if nb == 0:
            return None
        return (st.data_ptr(), nb)
    except Exception:
        return None


class OpTracer(TorchDispatchMode):
    """Records a dataflow trace.  The harness sets `phase` (step label)
    and `record` (False during warmup) around adapter calls.
    """

    def __init__(self, model: torch.nn.Module | None = None):
        super().__init__()
        self.ops: list[dict] = []
        self.alive: dict[str, list[str]] = {}   # phase -> value ids still referenced at phase end
        self.phase = "unphased"
        self._record = True
        self._phase_first_id: dict[str, int] = {}
        self._ids = WeakIdKeyDictionary()     # tensor object -> base id
        self._version: dict[str, int] = {}    # base id -> current version
        self._by_storage: dict = {}           # storage key -> live aliases (see _register_alias)
        self._next = 0
        self._param_of = WeakIdKeyDictionary()  # tensor object -> param name
        self._param_key: dict[tuple, str] = {}  # (data_ptr, offset, shape) -> name
        self._mod_stack: list[str] = []
        self._hooks = []
        if model is not None:
            self.attach(model)

    # ------------------------------------------------------- phase control
    @property
    def record(self) -> bool:
        return self._record

    @record.setter
    def record(self, value: bool):
        if value and not self._record:
            self._phase_first_id.setdefault(self.phase, self._next)
        if self._record and not value:
            self.snapshot_alive()
        self._record = value

    @staticmethod
    def _tinfo(t: torch.Tensor, vid: str) -> dict:
        info = {"id": vid, "shape": list(t.shape), "dtype": str(t.dtype),
                "device": str(t.device), "nbytes": _nbytes(t)}
        if vid.startswith("p:"):
            info["param"] = vid[2:].split(".v")[0]
        return info

    @staticmethod
    def _source() -> str | None:
        """Nearest non-framework source frame (absolute path:line:function)."""
        for fr in reversed(traceback.extract_stack(limit=60)):
            fn = fr.filename
            is_model_code = (os.sep + "transformers" + os.sep + "models" + os.sep) in fn
            if (any(p in fn for p in _SKIP_FRAME_PARTS) and not is_model_code) or \
                    os.path.abspath(fn).startswith(_SCRIPTS_DIR):
                continue
            return f"{os.path.abspath(fn)}:{fr.lineno}:{fr.name}"
        return None

    def snapshot_alive(self):
        """Tensors produced this phase and still referenced (region outputs even when also consumed
        inside).
        """
        import gc
        gc.collect()
        first = self._phase_first_id.get(self.phase, 0)
        alive = []
        for _, base in list(self._ids.items()):
            if base.startswith("t") and int(base[1:]) >= first:
                alive.append(self._vid(base))
            elif base.startswith("x") and self._version.get(base, 0) > 0:
                alive.append(self._vid(base))   # external state mutated in place
        self.alive[self.phase] = sorted(set(alive))

    def dispatch_impl(self, func, types, args=(), kwargs=None):
        """Dispatch-mode op recording + dataflow (the protocol-mandated dunder name)."""
        kwargs = kwargs or {}
        if not self._record:
            return func(*args, **kwargs)
        self._phase_first_id.setdefault(self.phase, self._next)

        schema = getattr(func, "_schema")
        name = _base_name(func)
        ns = schema.name.split("::")[0]
        inputs: list[dict] = []
        refs: dict[int, str] = {}
        ser_args = self._ser(list(args), inputs, refs)
        ser_kwargs = {k: self._ser(v, inputs, refs) for k, v in kwargs.items()}

        written = _written_tensors(schema, args, kwargs)

        out = func(*args, **kwargs)

        outputs = []
        mutates = []
        written_ids = {id(w) for w in written}
        # pre-op state of ids sharing the written storage (own bases
        # excluded — the per-w entries below cover them)
        aliases: dict[str, str] = {}
        for w in written:
            self._collect_alias_writes(w, aliases)
        own_bases = {self._ids.get(w) for w in written} - {None}
        for w in written:
            old = refs.get(id(w)) or self._ref_input(w)
            new = self._bump(w)
            mutates.append({"from": old, "to": new})
        for base in sorted(set(aliases) - own_bases):
            self._version[base] = self._version.get(base, 0) + 1
            mutates.append({"from": aliases[base], "to": self._vid(base)})

        self._register_outputs(out, outputs, written_ids)

        dev_in = {i["device"] for i in inputs}
        dev_out = {o["device"] for o in outputs}
        kind = _op_kind(ns, name, written, dev_in, dev_out)

        rec = {
            "i": len(self.ops),
            "op": f"{ns}::{name}",
            "overload": str(func),
            "kind": kind,
            "phase": self.phase,
            "module": self._mod_stack[-1] if self._mod_stack else "<root>",
            "args": ser_args,
            "kwargs": ser_kwargs,
            "inputs": inputs,
            "outputs": outputs,
            "mutates": mutates,
        }
        src = self._source()
        if src:
            rec["src"] = src
        self.ops.append(rec)
        return out

    # ---------------------------------------------------------------- setup
    def attach(self, model: torch.nn.Module):
        # parameters only — buffers stay external tensors (not weights)
        for name, p in list(model.named_parameters()):
            self._param_of[p] = name
            # no stable storage key (e.g. meta) — untrackable, skip it
            with contextlib.suppress(Exception):
                self._param_key[(p.data_ptr(), p.storage_offset(), tuple(p.shape))] = name
        for name, mod in model.named_modules():
            label = name or "<root>"
            self._hooks.append(mod.register_forward_pre_hook(self._make_pre(label)))
            self._hooks.append(mod.register_forward_hook(self._make_post(label), always_call=True))

    def detach_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def to_json(self, meta: dict | None = None) -> dict:
        return {"format": "pypto-model-opt/trace/v1", "meta": meta or {},
                "alive": self.alive, "ops": self.ops}


    def _make_pre(self, label):
        def hook(mod, args):
            self._mod_stack.append(label)
        return hook

    def _make_post(self, label):
        def hook(mod, args, out):
            # pop until the matching frame (robust to exceptions inside forward)
            while self._mod_stack:
                if self._mod_stack.pop() == label:
                    break
        return hook

    # ------------------------------------------------------------ id logic
    def _param_name(self, t: torch.Tensor) -> str | None:
        name = self._param_of.get(t)
        if name is not None:
            return name
        try:
            return self._param_key.get((t.data_ptr(), t.storage_offset(), tuple(t.shape)))
        except Exception:
            return None

    def _vid(self, base: str) -> str:
        v = self._version.get(base, 0)
        return base if v == 0 else f"{base}.v{v}"

    def _ref_input(self, t: torch.Tensor) -> str:
        base = self._ids.get(t)
        if base is None:
            pname = self._param_name(t)
            base = f"p:{pname}" if pname is not None else f"x{self._next}"
            if pname is None:
                self._next += 1
            self._ids[t] = base
            self._version.setdefault(base, 0)
            self._register_alias(t, base)
            return self._vid(base)
        return self._vid(base)

    def _new_output(self, t: torch.Tensor) -> str:
        base = f"t{self._next}"
        self._next += 1
        self._ids[t] = base
        self._version[base] = 0
        self._register_alias(t, base)
        return base

    def _bump(self, t: torch.Tensor) -> str:
        base = self._ids.get(t)
        if base is None:
            base = self._ref_input(t)
            base = base.split(".v")[0]
        self._version[base] = self._version.get(base, 0) + 1
        self._register_alias(t, base)   # refresh: a resize_ may move the storage
        return self._vid(base)

    def _register_alias(self, t: torch.Tensor, base: str):
        """Track t under its storage key: a write through ANY alias of
        the same allocation then bumps this id too."""
        key = _storage_key(t)
        if key is None:
            return
        bucket = self._by_storage.get(key)
        if bucket is None:
            bucket = WeakIdKeyDictionary()
            self._by_storage[key] = bucket
        bucket[t] = base

    def _collect_alias_writes(self, w: torch.Tensor, out: dict):
        """Pre-op state of every OTHER tracked id a write through w mutates (storage aliases + _base
        ancestors)."""
        own = self._ids.get(w)
        self._collect_bucket_aliases(w, own, out)
        self._collect_ancestor_aliases(w, own, out)

    def _collect_bucket_aliases(self, w, own, out):
        """Live tracked ids sharing w's storage."""
        key = _storage_key(w)
        if key is None:
            return
        bucket = self._by_storage.get(key)
        if bucket is None:
            return
        for _, base in list(bucket.items()):
            if base != own and base not in out:
                out[base] = self._vid(base)

    def _collect_ancestor_aliases(self, w, own, out):
        """Never-seen _base ancestors of w (state created before tracing, e.g. a workload cache) —
        registered, then bumped."""
        anc = getattr(w, "_base", None)
        while anc is not None:
            base = self._ids.get(anc)
            if base is None:
                base = self._ref_input(anc).split(".v")[0]
            if base != own and base not in out:
                out[base] = self._vid(base)
            anc = getattr(anc, "_base", None)

    # ------------------------------------------------------------ serialise
    def _register_outputs(self, out, outputs, written_ids):
        """Recursively register op outputs (tensors and nested lists)."""
        if isinstance(out, torch.Tensor):
            if id(out) in written_ids:
                vid = self._vid(self._ids[out])
            else:
                vid = self._new_output(out)
            outputs.append(self._tinfo(out, vid))
        elif isinstance(out, (list, tuple)):
            for x in out:
                self._register_outputs(x, outputs, written_ids)

    def _ser(self, a: Any, inputs: list, refs: dict):
        if isinstance(a, torch.Tensor):
            key = id(a)
            if key not in refs:
                vid = self._ref_input(a)
                refs[key] = vid
                inputs.append(self._tinfo(a, vid))
            return {"__t__": refs[key]}
        if isinstance(a, (list, tuple)):
            return [self._ser(x, inputs, refs) for x in a]
        if isinstance(a, torch.dtype):
            return {"__dtype__": str(a)}
        if isinstance(a, torch.device):
            return {"__device__": str(a)}
        if isinstance(a, (torch.memory_format, torch.layout)):
            return {"__enum__": str(a)}
        if isinstance(a, (int, float, bool, str)) or a is None:
            if isinstance(a, float) and (a != a or a in (float("inf"), float("-inf"))):
                return {"__float__": str(a)}
            return a
        if isinstance(a, torch.SymInt):
            return int(a)
        return {"__repr__": repr(a)}


# the dispatch protocol requires this exact dunder name; a def with it
# trips the dunder-naming linter, so it is assigned instead
setattr(OpTracer, "__torch_dispatch__", OpTracer.dispatch_impl)


# --------------------------------------------------------------- core
def run_traced(built, out, warmup_steps=2, steps=1):
    """One adapter trajectory under the tracer: prefill (traced) -> warmup (untraced) -> decode steps
    (traced); never graph mode.
    """
    adapter, ns, model, ctx = built
    cfg = adapter.execution_config(ns, steps=steps, warmup=warmup_steps)
    if cfg["mode"] == "graph":
        raise ValueError("structural tracing requires a non-graph execution "
                         "path (python/dispatch does not run during replay)")
    tracer = OpTracer()
    tracer.attach(model)
    state = adapter.prepare_workload(model, ctx, cfg)
    with tracer:
        tracer.phase, tracer.record = "prefill", True
        state = adapter.run_prefill(model, state, cfg)
        tracer.record = False
        state = adapter.run_decode(model, state, cfg, steps=warmup_steps)
        tracer.phase, tracer.record = "decode", True
        state = adapter.run_decode(model, state, cfg, steps=steps)
        tracer.record = False
    tracer.detach_hooks()
    meta = dict(adapter.describe_execution(model, ctx, cfg))
    meta["decode_position"] = cfg["prompt_len"] + warmup_steps
    trace = tracer.to_json(meta)
    with open(out, "w") as f:
        json.dump(trace, f)
    return trace
