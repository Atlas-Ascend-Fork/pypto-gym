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

"""Structural region/dataflow analysis over a trace — FACTS ONLY.

Hard boundaries: host sync/transfer, data-dependent shape, communication,
opaque arguments.  Weight reads and custom/vendor ops are ordinary region
members (the agent decides — references/optimization-workflow.md).
Dataflow-connected ops form regions; identical regions across layers are
grouped.  NO candidate classes, NO ranking or gain estimates (that is
_lib/profile.py); groups are listed in execution order.  API:
analyse_trace(trace) / analyse_phase(ops).
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter, defaultdict

PROJ_OPS = {"mm", "addmm", "bmm", "baddbmm", "matmul", "linear", "_addmm_activation",
            "npu_linear", "npu_grouped_matmul", "_scaled_mm"}
CONV_OPS = {"conv1d", "conv2d", "convolution", "_convolution"}
LOOKUP_OPS = {"embedding", "embedding_bag", "index_select"}
FACTORY_OPS = {"zeros", "ones", "full", "empty", "arange", "eye", "zeros_like", "ones_like",
               "full_like", "empty_like", "new_zeros", "new_ones", "new_full", "new_empty",
               "scalar_tensor", "tril", "triu", "empty_strided", "linspace", "rand", "randn"}
CAST_OPS = {"_to_copy", "to", "type"}
COPY_OPS = {"clone", "contiguous", "_to_copy", "cat", "stack", "copy_", "index_copy_",
            "index_copy", "slice_scatter", "select_scatter"}
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)(?:\.|$)")


def opname(op):
    return op["op"].split("::")[-1]


def layer_of(module):
    m = LAYER_RE.search(module)
    return int(m.group(1)) if m else None


def strip_layer(module):
    return LAYER_RE.sub(lambda m: m.group(0).replace(m.group(1), "*"), module)


# --------------------------------------------------------------------- classify
def _opaque(a):
    if isinstance(a, dict):
        return "__repr__" in a or any(_opaque(v) for v in a.values())
    if isinstance(a, list):
        return any(_opaque(v) for v in a)
    return False


def _op_class(op, kind):
    """The non-transfer class of one op: hard boundary (sync /
    data_dependent / comm / opaque), view, or compute — weight reads and
    custom ops are region facts, never universal boundaries.
    """
    if kind in ("sync", "transfer", "data_dependent", "comm"):
        return "boundary:" + kind
    if _opaque(op["args"]) or _opaque(op["kwargs"]):
        return "boundary:opaque"
    if kind == "view":
        return "view"
    return "compute"


def classify(ops):
    """Factual op classes.  Returns (op_index -> class, param_derived ids).

    boundary:sync|transfer|data_dependent|comm|opaque (hard), view
    (metadata-only), compute — weight reads and custom ops included as
    facts, never universal boundaries.
    """
    param_derived = set()
    cls = {}
    for op in ops:
        tin = op["inputs"]
        ins_param = [i for i in tin if i["id"].startswith("p:") or i["id"] in param_derived]
        ins_other = [i for i in tin if not (i["id"].startswith("p:") or i["id"] in param_derived)]
        kind = op["kind"]
        cls[op["i"]] = _op_class(op, kind)
        weight_only = (ins_param and not ins_other
                       and kind in ("view", "compute")
                       and not op["mutates"])
        if weight_only:
            # function of weights only: factual "weight-only preparation"
            for o in op["outputs"]:
                param_derived.add(o["id"])
    return cls, param_derived


def is_weight_read(op, param_ids):
    """Factual: this op reads a >=2-D parameter (a projection / lookup)."""
    name = opname(op)
    if name in LOOKUP_OPS and any(i["id"].startswith("p:") for i in op["inputs"]):
        return True
    if name in PROJ_OPS and any(len(i["shape"]) >= 2 and i["id"] in param_ids
                                for i in op["inputs"]):
        return True
    return name in CONV_OPS and any(i["id"] in param_ids for i in op["inputs"])


# ------------------------------------------------------------------ dataflow
def dataflow(ops):
    producer, consumers = {}, defaultdict(list)
    for op in ops:
        for i in op["inputs"]:
            consumers[i["id"]].append(op["i"])
        for m in op["mutates"]:
            consumers[m["from"]].append(op["i"])
            producer[m["to"]] = op["i"]
        for o in op["outputs"]:
            producer.setdefault(o["id"], op["i"])
    return producer, consumers


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def components(ops, cls, producer, allowed):
    dsu = DSU()
    for op in ops:
        if cls[op["i"]] not in allowed:
            continue
        dsu.find(op["i"])
        srcs = [i["id"] for i in op["inputs"]] + [m["from"] for m in op["mutates"]]
        for vid in srcs:
            p = producer.get(vid)
            if p is not None and p in cls and cls[p] in allowed:
                dsu.union(op["i"], p)
    groups = defaultdict(list)
    for op in ops:
        if cls[op["i"]] in allowed:
            groups[dsu.find(op["i"])].append(op["i"])
    return [sorted(g) for g in groups.values()]


# ----------------------------------------------------------------- metrics
@dataclasses.dataclass(frozen=True)
class RegionFacts:
    """Analysis facts region metrics are computed from."""

    ops_by_i: dict
    cls: dict
    producer: dict
    consumers: dict
    param_derived: set
    alive: set | None = None


def _produced_ids(rops):
    """Every tensor id produced or mutated inside the region."""
    produced = set()
    for o in rops:
        produced.update(x["id"] for x in o["outputs"])
        produced.update(m["to"] for m in o["mutates"])
    return produced


def _weight_label(x, vid, facts):
    pname = x.get("param")
    if pname is None:
        pname = f"<weight-prep t@{facts.producer.get(vid)}>"
    return pname


def _region_inputs(rops, produced, facts):
    """External inputs + weight reads of the region."""
    inputs, weights = [], {}
    seen = set()
    for o in rops:
        for x in o["inputs"]:
            vid = x["id"]
            if vid in produced or vid in seen:
                continue
            seen.add(vid)
            if vid.startswith("p:") or vid in facts.param_derived:
                weights[_weight_label(x, vid, facts)] = x["nbytes"]
                continue
            p = facts.producer.get(vid)
            src_kind = "external" if p is None else f"from:{facts.cls.get(p, '?')}"
            inputs.append({"id": vid, "shape": x["shape"], "dtype": x["dtype"],
                           "nbytes": x["nbytes"], "source": src_kind})
    return inputs, weights


def _region_outputs(rops, in_region, produced, facts):
    """Region outputs (consumed after / kept alive), external in-place
    mutations and intermediate bytes.
    """
    outputs, mutated_ext, inter_bytes = [], [], 0
    for o in rops:
        for m in o["mutates"]:
            if m["from"] not in produced:
                mutated_ext.append(m)
        for x in o["outputs"]:
            vid = x["id"]
            outside = [c for c in facts.consumers.get(vid, []) if c not in in_region]
            if facts.alive is not None:
                escapes = vid in facts.alive and not outside
            else:
                escapes = not facts.consumers.get(vid) and o["kind"] != "view"
            if outside or escapes:
                outputs.append({"id": vid, "shape": x["shape"], "dtype": x["dtype"],
                                "nbytes": x["nbytes"],
                                "use": "consumed_after" if outside else "kept_alive (cache/state)"})
                continue
            if o["kind"] != "view":
                inter_bytes += x["nbytes"]
    return outputs, mutated_ext, inter_bytes


def _is_dtype_cast(o):
    """Cast op whose output dtype set differs from its input dtype set."""
    return opname(o) in CAST_OPS and \
        {i["dtype"] for i in o["inputs"]} != {x["dtype"] for x in o["outputs"]}


def _is_copy(o, casts):
    """Copy op that is not already counted as a dtype cast."""
    return opname(o) in COPY_OPS and o not in casts


def _region_opmix(rops, dev, facts):
    """Factual op mixes: casts / copies / factories / weight reads / custom
    ops + source, module and dtype counters.
    """
    param_ids = set()
    for o in rops:
        for x in o["inputs"]:
            if x["id"].startswith("p:"):
                param_ids.add(x["id"])
    casts = [o for o in dev if _is_dtype_cast(o)]
    copies = [o for o in dev if _is_copy(o, casts)]
    factories = [o for o in dev if opname(o) in FACTORY_OPS]
    weight_reads = [o for o in dev if is_weight_read(o, param_ids | facts.param_derived)]
    custom = [o for o in dev if o["kind"] == "custom"]
    src_funcs = Counter()
    for o in rops:
        s = o.get("src")
        if s:
            f, _, fn = s.split(":", 2)
            src_funcs[f"{f}:{fn}"] += 1
    return {
        "casts": casts, "copies": copies, "factories": factories,
        "weight_reads": weight_reads, "custom": custom, "src_funcs": src_funcs,
        "modules": Counter(strip_layer(o["module"]) for o in rops),
        "dtypes": Counter(x["dtype"] for o in dev for x in o["outputs"]),
    }


def region_metrics(region, facts):
    """Factual metadata for one region instance."""
    in_region = set(region)
    rops = [facts.ops_by_i[i] for i in region]
    dev = [o for o in rops if o["kind"] != "view"]
    produced = _produced_ids(rops)
    inputs, weights = _region_inputs(rops, produced, facts)
    outputs, mutated_ext, inter_bytes = _region_outputs(
        rops, in_region, produced, facts)
    mix = _region_opmix(rops, dev, facts)
    return {
        "kind": "compute",
        "n_ops": len(rops),
        "n_device_ops": len(dev),
        "op_hist": dict(Counter(opname(o) for o in dev).most_common()),
        "inputs": inputs,
        "weights": weights,
        "reads_weights": bool(weights),
        "parameter_bytes": sum(weights.values()),
        "weight_read_ops": sorted({opname(o) for o in mix["weight_reads"]}),
        "state_inplace_to": [m["to"] for m in mutated_ext],
        "outputs": outputs,
        "state_inplace": mutated_ext,
        "custom_op": bool(mix["custom"]),
        "custom_ops": sorted({o["op"] for o in mix["custom"]}),
        "intermediate_bytes": inter_bytes,
        "casts": len(mix["casts"]),
        "cast_bytes": sum(x["nbytes"] for o in mix["casts"] for x in o["outputs"]),
        "copies": len(mix["copies"]),
        "copy_bytes": sum(x["nbytes"] for o in mix["copies"] for x in o["outputs"]),
        "factories": len(mix["factories"]),
        "src_functions": dict(mix["src_funcs"].most_common(8)),
        "modules": dict(mix["modules"].most_common(6)),
        "dtypes": dict(mix["dtypes"]),
        "op_range": [region[0], region[-1]],
        "ops": list(region),
    }


def signature(region, ops_by_i):
    sig = []
    for i in region:
        o = ops_by_i[i]
        sig.append((opname(o), tuple((len(x["shape"]), x["dtype"]) for x in o["inputs"]),
                    strip_layer(o["module"])))
    return tuple(sig)


# -------------------------------------------------------------------- main
def shape_key(m):
    return tuple(tuple(i["shape"]) for i in m["inputs"])


def _weight_only_inputs(o, pderived):
    """Every input is a weight (parameter or parameter-derived)."""
    for i in o["inputs"]:
        if not (i["id"].startswith("p:") or i["id"] in pderived):
            return False
    return bool(o["inputs"]) and not o["mutates"]


def _phase_counts(ops, cls, pderived):
    """Blocker / weight-prep / custom op counts (facts)."""
    blockers, weight_prep, custom_ops = Counter(), Counter(), Counter()
    for o in ops:
        c = cls[o["i"]]
        if c.startswith("boundary:"):
            key = (c, opname(o), strip_layer(o["module"]), o.get("src"))
            blockers[key] += 1
        elif o["kind"] != "view" and _weight_only_inputs(o, pderived):
            weight_prep[(opname(o), strip_layer(o["module"]), o.get("src"))] += 1
        if o["kind"] == "custom":
            custom_ops[(o["op"], strip_layer(o["module"]))] += 1
    return blockers, weight_prep, custom_ops


def _merge_groups(groups):
    """Merge identical regions across layers into group records."""
    out_groups = []
    for _, g in groups.items():
        inst = g["instances"]
        first = inst[0]
        rec = dict(first)
        rec["layers"] = [x["layer"] for x in inst]
        rec["repeats"] = len(inst)
        rec["module_pattern"] = next(iter(first["modules"]))
        variants = {}
        for x in inst:
            variants.setdefault(shape_key(x), []).append(x["layer"])
        rec["shape_variants"] = [{"input_shapes": [list(s) for s in k], "layers": v}
                                 for k, v in variants.items()]
        rec["instances"] = [{"layer": x["layer"], "op_range": x["op_range"], "ops": x["ops"],
                             "inputs": [i["id"] for i in x["inputs"]],
                             "outputs": [o["id"] for o in x["outputs"]]} for x in inst]
        out_groups.append(rec)
    # stable order by first op index — NOT a priority (ranking comes only
    # from measured device evidence)
    out_groups.sort(key=lambda r: r["op_range"][0])
    for k, r in enumerate(out_groups):
        r["id"] = f"G{k}"
    return out_groups


def analyse_phase(ops, alive=None):
    ops_by_i = {o["i"]: o for o in ops}
    by_layer = defaultdict(list)
    for o in ops:
        by_layer[layer_of(o["module"])].append(o)

    # global provenance/dataflow, built ONCE (weight-prep outside layers.*
    # stays visible to consumers); the layer split only groups instances
    cls, pderived = classify(ops)
    producer, consumers = dataflow(ops)
    blockers, weight_prep, custom_ops = _phase_counts(ops, cls, pderived)

    # regions = dataflow-connected op groups; identical ones across layers
    # merge below by signature
    groups = {}
    facts = RegionFacts(ops_by_i, cls, producer, consumers, pderived, alive)
    for layer, lops in sorted(by_layer.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
        for comp in components(lops, cls, producer, {"compute", "view"}):
            m = region_metrics(comp, facts)
            sig = (signature(comp, ops_by_i), len(m["inputs"]), len(m["outputs"]),
                   len(m["weights"]))
            m["layer"] = layer
            g = groups.setdefault(sig, {"instances": []})
            g["instances"].append(m)

    out_groups = _merge_groups(groups)
    read = {}
    for o in ops:
        for x in o["inputs"]:
            if x["id"].startswith("p:"):
                read[x["id"].split(".v")[0]] = x["nbytes"]
    return {
        "unique_parameter_bytes": sum(read.values()),
        "groups": out_groups,
        "blockers": [{"class": k[0], "op": k[1], "module": k[2], "src": k[3], "count": v}
                     for k, v in blockers.most_common()],
        "weight_prep": [{"op": k[0], "module": k[1], "src": k[2], "count": v}
                        for k, v in weight_prep.most_common()],
        "custom_ops": [{"op": k[0], "module": k[1], "count": v}
                       for k, v in custom_ops.most_common()],
        "n_ops": len(ops),
        "n_device_ops": sum(1 for o in ops if o["kind"] != "view"),
    }


def analyse_trace(trace, phases=None):
    """Analyse a structural trace (all or selected phases)."""
    phases = phases or sorted({o["phase"] for o in trace["ops"]})
    return {"meta": trace.get("meta", {}), "phases": {
        ph: analyse_phase([o for o in trace["ops"] if o["phase"] == ph],
                          alive=set(trace.get("alive", {}).get(ph, [])) or None)
        for ph in phases}}
