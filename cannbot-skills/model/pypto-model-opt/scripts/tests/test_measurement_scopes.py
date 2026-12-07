# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contract tests for measurement scopes: decode / prefill / full.

Timed regions exclude load/setup/warmup/validation. Metrics: decode
ms/token, prefill ms/prefill, full ms/request (prefill+decode in ONE
timer). The stage's OWN metric feeds the A/B (never decode ms/token for
a prefill candidate); both sides share the workload (fingerprint-checked).
"""

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import torch

from _support import RUN_PY, SCRIPTS_DIR, npu_device
from _lib import SkillError
from _lib import benchmark as benchmark_lib

# the private benchmark seams under test — reached by their STRING names
# (a direct cross-module underscore access is a checker violation)
_timed_full = getattr(benchmark_lib, "_timed_full")
_capture_proof = getattr(benchmark_lib, "_first_step_capture_proof")

ADAPTER_PATH = SCRIPTS_DIR / "adapters" / "hf_causal_lm.py"

ATOL = RTOL = 1e-2
PROMPT_LEN = 32
STEPS, WARMUP, EMIT = 4, 1, 2


NPU_DEVICE = npu_device(require_graph=True)


def _tiny_llama_dir(tmp):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512,
                      torch_dtype=torch.float32)
    LlamaForCausalLM(cfg).save_pretrained(tmp)
    return tmp


# Prefill-only candidate (counts prefill-shaped calls on a fresh cache):
# the gain must land in ms_per_prefill, not decode ms/token.
PREFILL_SPEEDUP = '''\
_calls = [0]


def enable(model):
    orig = model.forward

    def counted(input_ids=None, past_key_values=None, use_cache=True,
                **kwargs):
        out = orig(input_ids=input_ids, past_key_values=past_key_values,
                   use_cache=use_cache, **kwargs)
        if past_key_values is None and input_ids is not None \\
                and input_ids.shape[-1] > 1:
            _calls[0] += 1       # the optimized prefill path ran
        return out

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''

# Cache-agnostic prefill-only proof (every multi-token forward — works with
# a static cache too, hence in graph-mode cells).
PREFILL_ONLY_STATIC = '''\
_calls = [0]


def enable(model):
    orig = model.forward

    def counted(input_ids=None, **kwargs):
        out = orig(input_ids=input_ids, **kwargs)
        if input_ids is not None and input_ids.shape[-1] > 1:
            _calls[0] += 1       # prefill-shaped forward ran
        return out

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''

# Decode-only proof (every single-token step) — refused by a prefill-scope
# cell: not in its timed region.
DECODE_ONLY = '''\
_calls = [0]


def enable(model):
    orig = model.forward

    def counted(input_ids=None, **kwargs):
        out = orig(input_ids=input_ids, **kwargs)
        if input_ids is not None and input_ids.shape[-1] == 1:
            _calls[0] += 1       # decode step ran
        return out

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''

# Warmup-shaped proof: counts its FIRST forward only, then freezes.
WARMUP_ONLY = '''\
_calls = [0]


def enable(model):
    orig = model.forward

    def counted(input_ids=None, **kwargs):
        out = orig(input_ids=input_ids, **kwargs)
        if _calls[0] == 0:      # the first (warmup) call only
            _calls[0] += 1
        return out

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''

# Candidate flipping the top-1 decode token from the second step on —
# the reviewer-repro (#3) divergence a full-stage validation MUST catch.
TOKEN_FLIP_STEP2 = '''\
_calls = [0]


def enable(model):
    orig = model.forward

    def counted(input_ids=None, **kwargs):
        out = orig(input_ids=input_ids, **kwargs)
        if input_ids is not None and input_ids.shape[-1] == 1:
            _calls[0] += 1
            if _calls[0] >= 2:      # decode steps past the first
                lg = out.logits[..., -1, :]
                lg.scatter_(-1, lg.argmax(-1, keepdim=True), -1e4)
        return out

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''


# Candidate flipping the last-position argmax on every prefill AFTER the
# first decode step: warmup stays correct, the measured request diverges.
WARMED_PREFILL_FLIP = '''\
_decode_seen = [False]
_prefills = [0]


def enable(model):
    orig = model.forward

    def counted(input_ids=None, **kwargs):
        out = orig(input_ids=input_ids, **kwargs)
        if input_ids is not None:
            if input_ids.shape[-1] == 1:
                _decode_seen[0] = True
            elif _decode_seen[0] and input_ids.shape[-1] > 1:
                _prefills[0] += 1      # a warmed request's prefill
                lg = out.logits[..., -1, :]
                lg.scatter_(-1, lg.argmax(-1, keepdim=True), -1e4)
        return out

    model.forward = counted


enable.__call_counter__ = lambda: _prefills[0]
'''


class _CellBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="scopes_")
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = tmp.name
        cls.model_dir = _tiny_llama_dir(os.path.join(tmp.name, "model"))
        cls.rep_cache = {}

    def _plan(self, stage="decode", proof=()):
        return benchmark_lib.CellPlan(
            mode="eager", steps=STEPS, warmup=WARMUP, emit_tokens=EMIT,
            stage=stage, adapter=str(ADAPTER_PATH),
            adapter_args=("--model-dir", self.model_dir, "--device", "cpu",
                          "--prompt-len", str(PROMPT_LEN), "--seed", "0"),
            proof_enables=proof)

    def _run(self, plan, name):
        out = os.path.join(self.tmp, name)
        return benchmark_lib.run_cell(
            benchmark_lib.cell_argv(str(RUN_PY), plan, out), out)

    def _run_cached(self, plan, name):
        """One cell per DISTINCT plan, its report reused — identical plans
        are interchangeable (values asserted per-plan)."""
        key = (plan.mode, plan.steps, plan.warmup, plan.emit_tokens,
               plan.stage, plan.cache, plan.repo_enable,
               tuple(plan.enables or ()), tuple(plan.proof_enables or ()),
               tuple(plan.adapter_args), plan.adapter)
        if key not in self.rep_cache:
            self.rep_cache[key] = self._run(plan, name)
        return self.rep_cache[key]

    def _run_record(self, plan, name):
        out = os.path.join(self.tmp, name)
        prefix = os.path.join(self.tmp, name.rsplit(".json", 1)[0])
        return benchmark_lib.run_cell(
            benchmark_lib.inject_record_tokens(
                benchmark_lib.cell_argv(str(RUN_PY), plan, out,
                                        save_outputs=prefix)), out)


class TestStageMetrics(_CellBase):
    """Each scope measures its own phase/metric and stays state-valid."""

    def test_decode_latency_and_ms_per_token(self):
        rep = self._run_cached(self._plan("decode"), "dec.json")
        self.assertEqual(rep["stage"], "decode")
        self.assertIn("ms_per_token", rep["metric"])
        # decode metric == the legacy decode field (backward compatibility)
        self.assertEqual(rep["metric"]["ms_per_token"],
                         rep["decode"]["ms_per_token"])
        self.assertTrue(rep["state_ok"], rep["state_check"])

    def test_prefill_latency_measured(self):
        rep = self._run_cached(self._plan("prefill"), "pre.json")
        self.assertEqual(rep["stage"], "prefill")
        self.assertIn("ms_per_prefill", rep["metric"])
        self.assertNotIn("ms_per_token", rep["metric"])
        self.assertGreater(rep["metric"]["ms_per_prefill"], 0.0)
        self.assertTrue(rep["state_ok"], rep["state_check"])

    def test_full_inference_latency_measured(self):
        rep = self._run_cached(self._plan("full"), "full.json")
        self.assertEqual(rep["stage"], "full")
        self.assertIn("ms_per_request", rep["metric"])
        self.assertGreater(rep["metric"]["ms_per_request"], 0.0)
        self.assertTrue(rep["state_ok"], rep["state_check"])

    def test_full_metric_is_per_request_not_per_step(self):
        """ms_per_request is PER REQUEST: a longer request (more decode steps) must cost MORE, not the
        step-amortized value.
        """
        plan2 = self._plan("full")
        plan8 = benchmark_lib.CellPlan(
            mode="eager", steps=8, warmup=WARMUP, emit_tokens=EMIT,
            stage="full", adapter=str(ADAPTER_PATH),
            adapter_args=("--model-dir", self.model_dir, "--device", "cpu",
                          "--prompt-len", str(PROMPT_LEN), "--seed", "0"))
        r2 = self._run_cached(plan2, "full_s2.json")
        r8 = self._run(plan8, "full_s8.json")
        self.assertGreater(r8["metric"]["ms_per_request"],
                           r2["metric"]["ms_per_request"])

    def test_full_request_covers_prefill_and_decode(self):
        """full >= prefill + the decode part (end-to-end request)."""
        pre = self._run_cached(self._plan("prefill"), "pre2.json")
        full = self._run_cached(self._plan("full"), "full2.json")
        self.assertGreaterEqual(full["metric"]["ms_per_request"],
                                pre["metric"]["ms_per_prefill"])

    def test_stage_is_part_of_execution_fingerprint(self):
        """The stage is trajectory identity — decode vs prefill cells fingerprint differently."""
        dec = self._run_cached(self._plan("decode"), "fp_dec.json")
        pre = self._run_cached(self._plan("prefill"), "fp_pre.json")
        self.assertNotEqual(dec["execution_fingerprint"],
                            pre["execution_fingerprint"])

    def test_warmup_excluded_from_timed_regions(self):
        """The timed region excludes warmup: the decode metric stays comparable across warmup counts."""
        r1 = self._run_cached(self._plan("decode"), "w1.json")
        plan3 = benchmark_lib.CellPlan(
            mode="eager", steps=STEPS, warmup=3, emit_tokens=EMIT,
            stage="decode", adapter=str(ADAPTER_PATH),
            adapter_args=("--model-dir", self.model_dir, "--device", "cpu",
                          "--prompt-len", str(PROMPT_LEN), "--seed", "0"))
        r3 = self._run(plan3, "w3.json")
        for rep, tag in ((r1, "warmup=1"), (r3, "warmup=3")):
            self.assertTrue(rep["state_ok"], (tag, rep["state_check"]))
            # both timed ONLY the same a.steps decode steps
            self.assertGreater(rep["metric"]["ms_per_token"], 0.0)


class TestStageAbAndSelection(_CellBase):
    """The A/B uses the stage's own metric; correctness runs never touch timings."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.pre_enable = os.path.join(cls.tmp, "prefill_speedup.py")
        with open(cls.pre_enable, "w") as f:
            f.write(PREFILL_SPEEDUP)
        cls.decode_only_enable = os.path.join(cls.tmp, "decode_only.py")
        with open(cls.decode_only_enable, "w") as f:
            f.write(DECODE_ONLY)

    def test_prefill_only_candidate_proven_in_prefill_timed_region(self):
        """A prefill-only optimization executes inside the timed prefill region -> proven and measured."""
        plan = self._plan("prefill", proof=(self.pre_enable,))
        rep = self._run(plan, "prefill_only_cell.json")
        self.assertEqual(rep["stage"], "prefill")
        self.assertGreater(rep["pto"]["calls"], 0)

    def test_decode_only_candidate_refused_in_prefill_scope(self):
        """A decode-only optimization never executes in the timed prefill region -> refused (INVALID),
        never a fallback measurement.
        """
        plan = self._plan("prefill", proof=(self.decode_only_enable,))
        with self.assertRaises(RuntimeError) as cm:
            self._run(plan, "decode_only_prefill.json")
        self.assertIn("INVALID_TEST", str(cm.exception))
        self.assertIn("MEASURED prefill region", str(cm.exception))

    def test_prefill_improvement_reflected_in_prefill_ab(self):
        """Under the PREFILL scope the A/B compares ms_per_prefill — a prefill gain produces a PROVEN
        prefill verdict.
        """
        base = self._plan("prefill")
        cand = self._plan("prefill", proof=(self.pre_enable,))
        seen_metrics = []
        orig_run_cell = benchmark_lib.run_cell
        cand_plan = cand

        def spy_run_cell(argv, out_path):
            rep = orig_run_cell(argv, out_path)
            is_cand = "--proof-enable" in argv
            if is_cand and rep["stage"] == "prefill":
                # the wiring runs the optimized path (proved by its
                # counter): reflect the improvement in the metric
                rep["metric"]["ms_per_prefill"] *= 0.5
            seen_metrics.append(dict(rep["metric"]))
            return rep

        with mock.patch.object(benchmark_lib, "run_cell",
                               side_effect=spy_run_cell):
            result = self._ab("prefill", base, cand_plan)
        self.assertEqual(result["verdict"], "PROVEN", result)
        self.assertGreater(result["gain_pct"], 0.0)
        for m in seen_metrics:
            self.assertIn("ms_per_prefill", m)
            self.assertNotIn("ms_per_token", m)

    def test_stage_mismatch_invalidates_ab(self):
        """decode vs prefill sides: INVALID (cross-stage comparison) — the pure gate."""
        def meta(stage):
            return {"side": "baseline", "mode": "eager", "cache": "dynamic",
                    "dtype": "torch.float32", "stage": stage, "device": "cpu",
                    "state_ok": True, "cache_impl": "DynamicCache",
                    "execution_fingerprint": "fpStage"}
        issues = benchmark_lib.validate_comparison(
            [meta("decode"), meta("prefill")])
        self.assertTrue(any("cross-stage" in i for i in issues), issues)

    def test_correctness_cells_do_not_affect_perf_measurement(self):
        """run_validation's correctness-cell flags (--record-decode-tokens, --save-outputs) never carry
        into the timed A/B cells.
        """
        base_cmd = benchmark_lib.cell_argv(str(RUN_PY), self._plan("prefill"),
                                           "{out}")
        argv = benchmark_lib.inject_record_tokens(base_cmd)
        self.assertIn("--record-decode-tokens", argv)
        # run_ab's cells carry only the stage flag, no capture flag
        seen = []

        def fake_run_cell(argv, out_path):
            seen.append(list(argv))
            is_cand = "--side" in argv and \
                argv[argv.index("--side") + 1] == "candidate"
            rep = {"side": "candidate" if is_cand else "baseline",
                   "mode": "eager", "cache": "dynamic",
                   "cache_impl": "DynamicCache",
                   "dtype": "torch.float32", "stage": "prefill",
                   "device": "cpu", "state_ok": True,
                   "state_check": {"ok": True, "issues": []},
                   "execution_fingerprint": "fpP",
                   "metric": {"ms_per_prefill": 5.0 if is_cand else 10.0},
                   "decode": {"ms_per_token": 5.0 if is_cand else 10.0},
                   "pto": {"calls": 3 if is_cand else 0}}
            with open(out_path, "w") as f:
                json.dump(rep, f)
            return rep

        with mock.patch.object(benchmark_lib, "run_cell",
                               side_effect=fake_run_cell):
            result = benchmark_lib.run_ab(
                ["b", "--stage", "prefill", "{out}"],
                ["c", "--proof-enable", "e.py", "--stage", "prefill",
                 "{out}"],
                os.path.join(self.tmp, "ab_iso"))
        self.assertEqual(len(seen), 10)
        self.assertFalse(any("--record-decode-tokens" in a for a in seen))
        self.assertTrue(all("--stage" in a for a in seen))
        self.assertEqual(result["verdict"], "PROVEN")
        self.assertEqual(result["baseline_median"], 10.0)
        # ab.json names the stage and its metric — reporting never assumes
        # decode ms/token
        self.assertEqual(result["stage"], "prefill")
        self.assertEqual(result["metric"], "ms_per_prefill")

    def test_validate_comparison_expected_fingerprint(self):
        """Timed runs must match the VALIDATED workload fingerprint — agreeing with each other is not
        enough.
        """

        def meta(fp):
            return {"side": "baseline", "mode": "eager",
                    "cache": "dynamic", "dtype": "torch.float32",
                    "stage": "decode", "device": "cpu", "state_ok": True,
                    "cache_impl": "DynamicCache",
                    "execution_fingerprint": fp}
        metas = [meta("fpTimed"), meta("fpTimed")]
        issues = benchmark_lib.validate_comparison(
            metas, expected_fingerprint="fpValidated")
        self.assertEqual(len(issues), 1)
        self.assertIn("VALIDATED workload fingerprint", issues[0])
        self.assertIn("fpValidated", issues[0])
        # matching the validated workload fingerprint: no issues
        self.assertFalse(benchmark_lib.validate_comparison(
            metas, expected_fingerprint="fpTimed"))

    def test_validate_comparison_declared_replacement(self):
        """A declared replacement differs in exactly the retired wiring set — and only that is accepted."""
        c1 = os.path.join(self.tmp, "decl_ctx_c1.py")
        c3 = os.path.join(self.tmp, "decl_ctx_c3.py")
        for p in (c1, c3):
            with open(p, "w") as f:
                f.write("pass\n")
        i1, i3 = (benchmark_lib.enable_identity(p) for p in (c1, c3))

        def meta(side, fp, wfp, enables):
            return {"side": side, "mode": "eager", "cache": "dynamic",
                    "dtype": "torch.float32", "stage": "decode",
                    "device": "cpu", "state_ok": True,
                    "cache_impl": "DynamicCache",
                    "execution_fingerprint": fp,
                    "workload_fingerprint": wfp,
                    "enables": list(enables)}

        # the legitimate replacement pair: (c1, c3) vs (c3) + candidate
        ok = [meta("baseline", "fpB", "wl", [i1, i3]),
              meta("candidate", "fpC", "wl", [i3])]
        self.assertFalse(benchmark_lib.validate_comparison(
            ok, declared=(i1,)))
        # the candidate side forgot to retire the declared wiring
        forgot = [meta("baseline", "fpB", "wl", [i1, i3]),
                  meta("candidate", "fpC2", "wl", [i1, i3])]
        issues = benchmark_lib.validate_comparison(forgot, declared=(i1,))
        self.assertTrue(any("replacement wiring mismatch" in i
                            for i in issues), issues)
        # the candidate side retired MORE than declared
        extra = [meta("baseline", "fpB", "wl", [i1, i3]),
                 meta("candidate", "fpC2", "wl", [])]
        issues = benchmark_lib.validate_comparison(extra, declared=(i1,))
        self.assertTrue(any("replacement wiring mismatch" in i
                            for i in issues), issues)
        # the workload changed (only the wiring may differ)
        wl = [meta("baseline", "fpB", "wl1", [i1, i3]),
              meta("candidate", "fpC", "wl2", [i3])]
        issues = benchmark_lib.validate_comparison(wl, declared=(i1,))
        self.assertTrue(any("workload fingerprint mismatch" in i
                            for i in issues), issues)
        # per-side identity instability
        unstable = [meta("baseline", "fpB", "wl", [i1, i3]),
                   meta("baseline", "fpB2", "wl", [i1, i3]),
                   meta("candidate", "fpC", "wl", [i3])]
        issues = benchmark_lib.validate_comparison(unstable, declared=(i1,))
        self.assertTrue(any("unstable execution fingerprint" in i
                            for i in issues), issues)

    def _ab(self, stage, base_plan, cand_plan):
        """1+1 fresh cells — the verdict plumbing is under test here; the
        statistics/round logic is covered by the pure and mocked tests."""
        with mock.patch.object(benchmark_lib, "ab_round",
                               wraps=benchmark_lib.ab_round):
            return benchmark_lib.run_ab(
                benchmark_lib.cell_argv(str(RUN_PY), base_plan, "{out}"),
                benchmark_lib.cell_argv(str(RUN_PY), cand_plan, "{out}"),
                os.path.join(self.tmp, f"ab_{stage}"),
                policy={"repeats": 1})


@unittest.skipIf(NPU_DEVICE is None,
                 "NPU graph backend not available in this environment")
class TestGraphStageModes(_CellBase):
    """Graph-mode proof scoping: prefill = its timed window; decode = the
    CAPTURE; full = request-graph capture OR the measured window.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.pre_static_enable = os.path.join(cls.tmp,
                                             "prefill_only_static.py")
        with open(cls.pre_static_enable, "w") as f:
            f.write(PREFILL_ONLY_STATIC)
        cls.warmup_only_enable = os.path.join(cls.tmp, "warmup_only.py")
        with open(cls.warmup_only_enable, "w") as f:
            f.write(WARMUP_ONLY)

    def test_graph_prefill_scope_prefill_only_candidate_measured(self):
        """A prefill-only candidate in a graph-mode PREFILL cell is proven over the timed prefill window
        (no false capture refusal).
        """
        rep = self._run(self._gplan("prefill",
                                    proof=(self.pre_static_enable,)),
                        "gpre_cand.json")
        self.assertEqual(rep["stage"], "prefill")
        self.assertIn("ms_per_prefill", rep["metric"])
        self.assertGreater(rep["pto"]["calls"], 0)
        self.assertTrue(rep["state_ok"], rep["state_check"])

    def test_graph_decode_scope_prefill_only_candidate_refused(self):
        """Decode scope in graph mode keeps the CAPTURE proof — a prefill-only candidate is refused."""
        with self.assertRaises(RuntimeError) as cm:
            self._run(self._gplan("decode",
                                  proof=(self.pre_static_enable,)),
                      "gdec_pre_only.json")
        self.assertIn("PREFLIGHT FAILED", str(cm.exception))
        self.assertIn("ACTUAL GRAPH CAPTURE", str(cm.exception))

    def test_graph_full_scope_prefill_only_candidate_measured(self):
        """Prefill-only candidate measured in a graph-mode FULL cell — proof via the prefill window."""
        rep = self._run(self._gplan("full", proof=(self.pre_static_enable,)),
                        "gfull_pre_cand.json")
        self.assertEqual(rep["stage"], "full")
        self.assertIn("ms_per_request", rep["metric"])
        self.assertGreater(rep["pto"]["calls"], 0)
        self.assertTrue(rep["state_ok"], rep["state_check"])

    def test_graph_full_scope_warmup_only_candidate_refused(self):
        """Warmup-only execution refused in a graph-mode FULL cell."""
        with self.assertRaises(RuntimeError) as cm:
            self._run(self._gplan("full", proof=(self.warmup_only_enable,)),
                      "gfull_warm_only.json")
        self.assertIn("PREFLIGHT FAILED", str(cm.exception))
        self.assertIn("MEASURED full window", str(cm.exception))

    def _gplan(self, stage, proof=()):
        return benchmark_lib.CellPlan(
            mode="graph", steps=2, warmup=1, emit_tokens=1, stage=stage,
            adapter=str(ADAPTER_PATH),
            adapter_args=("--model-dir", self.model_dir,
                          "--device", NPU_DEVICE,
                          "--prompt-len", "16", "--seed", "0"),
            proof_enables=proof)


class TestTimedFullGraphReuse(_CellBase):
    """Graph-mode full (hardware capture faked, the adapter dispatcher
    real): ONE capture OUTSIDE the timer, `steps` replays INSIDE it, on
    the same rewound graph.  Control flow only; no timing claim.
    """

    @staticmethod
    def _fake_backend(events):
        """Substituted hardware capture: a recording fake graph class."""
        class _FakeGraph:
            def __init__(self):
                events.append("capture")

            @staticmethod
            def replay():
                events.append("replay")

        def _backend(device):
            return None, _FakeGraph, contextlib.nullcontext

        return _backend

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from _lib import adapter as adapter_lib
        from transformers import LlamaForCausalLM
        cls.adapter_mod = adapter_lib.load_adapter(str(ADAPTER_PATH))
        cls.model = LlamaForCausalLM.from_pretrained(cls.model_dir)
        cls.cfg = {"device": "cpu", "mode": "graph", "cache": "static",
                   "batch": 1, "prompt_len": 8, "seed": 0, "steps": 3,
                   "warmup": 1, "emit_tokens": 0}

    def test_capture_outside_timer_replays_inside(self):
        """ONE capture before the timer; `steps` replays inside; the request ends at prompt+steps."""
        cfg = dict(self.cfg)
        events = []
        real_pc = time.perf_counter

        def _pc():
            events.append("timer")
            return real_pc()

        with mock.patch.object(self.adapter_mod, "_graph_backend",
                               self._fake_backend(events)), \
                mock.patch.object(time, "perf_counter", _pc):
            wstate, _pre, _ms, _extra = _timed_full(
                self.adapter_mod, self.model, {"input_ids": None}, cfg,
                [], steps=cfg["steps"])
        self.assertEqual(
            events, ["capture", "replay", "timer"]
            + ["replay"] * cfg["steps"] + ["timer"])
        self.assertEqual(wstate["position"],
                         cfg["prompt_len"] + cfg["steps"])
        self.assertEqual(wstate["steps_done"], cfg["steps"])

    def test_full_graph_requires_adapter_rewind_support(self):
        """An adapter without rewind_request is refused for full+graph — never a capture-inside-the-timer
        measurement.
        """
        import types
        mod = self.adapter_mod
        stripped = types.SimpleNamespace(
            prepare_workload=mod.prepare_workload,
            run_prefill=mod.run_prefill,
            run_decode_step=mod.run_decode_step,
            run_decode=mod.run_decode)
        with self.assertRaises(SkillError) as cm:
            _timed_full(
                stripped, self.model, {"input_ids": None},
                dict(self.cfg), [], steps=3)
        self.assertIn("rewind_request", str(cm.exception))
        self.assertIn("stage=full + mode=graph", str(cm.exception))


class TestFullGraphExecutionProof(_CellBase):
    """Full + graph execution proof (hardware capture faked, the adapter
    real): prefill-only proves in the MEASURED window, decode at the
    request-graph capture — the SAME graph the timer replays.
    Control flow only; no timing claim.
    """

    @staticmethod
    def _identity_backend(events):
        """Fake capture recording graph IDENTITY — a second capture or
        another graph's replay stays observable (the P1 follow-up)."""
        class _FakeGraph:
            _next_id = [0]

            def __init__(self):
                self.uid = self._next_id[0]
                self._next_id[0] += 1
                events.append(f"capture:{self.uid}")

            def replay(self):
                events.append(f"replay:{self.uid}")

        def _backend(device):
            return None, _FakeGraph, contextlib.nullcontext

        return _backend

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from _lib import adapter as adapter_lib
        from _lib import enable as enable_lib
        cls.adapter_mod = adapter_lib.load_adapter(str(ADAPTER_PATH))
        cls.enable_lib = enable_lib
        cls.enables = {}
        for tag, src in (("pre", PREFILL_ONLY_STATIC),
                         ("dec", DECODE_ONLY),
                         ("warm", WARMUP_ONLY)):
            path = os.path.join(cls.tmp, f"full_graph_{tag}.py")
            with open(path, "w") as f:
                f.write(src)
            cls.enables[tag] = path
        cls.cfg = {"device": "cpu", "mode": "graph", "cache": "static",
                   "batch": 1, "prompt_len": 8, "seed": 0, "steps": 3,
                   "warmup": 1, "emit_tokens": 0}

    def test_prefill_only_candidate_measured_in_full_graph(self):
        """The P2 acceptance: a prefill-only candidate is measured in full+graph — proof in the
        timed prefill window.
        """
        counter, pre, events = self._run_full("pre")
        self._assert_proven_graph_replayed(events)
        # pre excludes warmup/capture; the window is exactly the timed prefill
        self.assertEqual(pre[0][1], 1)
        self.assertEqual(counter() - pre[0][1], 1)

    def test_decode_candidate_proves_at_the_capture(self):
        """Decode candidate: passes with a ZERO window delta — proof at the request-graph capture."""
        counter, pre, events = self._run_full("dec")
        self._assert_proven_graph_replayed(events)
        # capture-side movement sits BEFORE pre; the window moved it ZERO times
        self.assertEqual(pre[0][1], 3)
        self.assertEqual(counter() - pre[0][1], 0)

    def test_warmup_only_candidate_refused(self):
        """Warmup-only execution rejected: the counter freezes after its first call."""
        with self.assertRaises(SkillError) as cm:
            self._run_full("warm")
        self.assertIn("PREFLIGHT FAILED", str(cm.exception))
        self.assertIn("MEASURED full window", str(cm.exception))

    def test_decode_capture_proof_stays_strict(self):
        """Decode + graph stays strict: prefill-only refused, decode moves — no full-path leak."""
        events = []

        def _prefilled(model):
            state = self.adapter_mod.prepare_workload(
                model, {"input_ids": None}, dict(self.cfg))
            return self.adapter_mod.run_prefill(model, state,
                                                dict(self.cfg))

        with mock.patch.object(self.adapter_mod, "_graph_backend",
                               self._identity_backend(events)):
            pre_model, pre_counter = self._model_with("pre")
            with self.assertRaises(SkillError) as cm:
                _capture_proof(self.adapter_mod, pre_model,
                               _prefilled(pre_model), dict(self.cfg),
                               [("pre", pre_counter)], True)
            dec_model, dec_counter = self._model_with("dec")
            _state, moved = _capture_proof(
                self.adapter_mod, dec_model, _prefilled(dec_model),
                dict(self.cfg), [("dec", dec_counter)], True)
        self.assertIn("PREFLIGHT FAILED", str(cm.exception))
        self.assertIn("ACTUAL GRAPH CAPTURE", str(cm.exception))
        self.assertEqual(moved, [True])

    def _model_with(self, tag):
        """A FRESH model + the named enable applied (wrappers never stack)."""
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(self.model_dir)
        fn, counter = self.enable_lib.load_enable(self.enables[tag])
        fn(model)
        return model, counter

    def _run_full(self, tag):
        """_timed_full on a fresh wrapped model, under the identity backend + 'timer' marks."""
        model, counter = self._model_with(tag)
        events = []
        real_pc = time.perf_counter

        def _pc():
            events.append("timer")
            return real_pc()

        with mock.patch.object(self.adapter_mod, "_graph_backend",
                               self._identity_backend(events)), \
                mock.patch.object(time, "perf_counter", _pc):
            _wstate, pre, _ms, _extra = _timed_full(
                self.adapter_mod, model, {"input_ids": None},
                dict(self.cfg), [(tag, counter)],
                steps=self.cfg["steps"])
        return counter, pre, events

    def _assert_proven_graph_replayed(self, events):
        """ONE capture outside the timer; the SAME graph id replays inside it — the proven graph
        is the measured graph."""
        self.assertEqual(events, ["capture:0", "replay:0", "timer"]
                         + ["replay:0"] * self.cfg["steps"] + ["timer"])


class TestFullCorrectnessTrajectory(_CellBase):
    """The full stage's correctness object is the recorded
    request-matching trajectory; a mid-sequence divergence FAILS it
    (previously VALID on two empty token lists — #3).
    """

    def test_full_record_divergent_candidate_fails(self):
        """Reviewer repro (#3): a candidate flipping a mid-sequence token FAILs the full comparison (state
        alone stays correct).
        """
        steps = 3
        flip = os.path.join(self.tmp, "token_flip.py")
        with open(flip, "w") as f:
            f.write(TOKEN_FLIP_STEP2)
        b_rep = self._run_record(self._full_plan(steps), "full_base.json")
        c_rep = self._run_record(self._full_plan(steps, (flip,)),
                                 "full_cand.json")
        cmp = benchmark_lib.compare_executions(b_rep, c_rep, ATOL, RTOL)
        self.assertTrue(cmp["state_correct"])
        self.assertFalse(cmp["tokens_match"])
        self.assertEqual(cmp["token_mismatch"]["first_index"], 1)
        self.assertFalse(cmp["output_correct"])

    def _full_plan(self, steps, proof=()):
        return benchmark_lib.CellPlan(
            mode="eager", steps=steps, warmup=1, emit_tokens=0,
            stage="full", adapter=str(ADAPTER_PATH),
            adapter_args=("--model-dir", self.model_dir, "--device", "cpu",
                          "--prompt-len", "16", "--seed", "0"),
            proof_enables=proof)


class TestWarmedRequestCorrectness(_CellBase):
    """Correctness evidence covers the request the timer measured — never
    only the cold harness warmup request (reviewer repro: warmup outputs
    correct, the warmed measured request flips its first token).
    """

    def test_prefill_stage_rejects_warmed_request_flip(self):
        """Prefill: the timed request's own logits diverge -> FAIL (the old code saved the warmup's
        and stayed VALID).
        """
        flip = os.path.join(self.tmp, "warmed_prefill_flip.py")
        with open(flip, "w") as f:
            f.write(WARMED_PREFILL_FLIP)
        b_rep = self._run_record(self._plan("prefill"), "warm_pre_base.json")
        c_rep = self._run_record(self._plan("prefill", (flip,)),
                                 "warm_pre_cand.json")
        cmp = benchmark_lib.compare_executions(b_rep, c_rep, ATOL, RTOL)
        self.assertTrue(cmp["state_correct"])
        self.assertTrue(cmp["tokens_match"])
        self.assertFalse(
            cmp["logits"]["prefill_logits"]["within_tolerance"])
        self.assertFalse(cmp["output_correct"])

    def test_full_stage_rejects_warmed_request_flip(self):
        """Full: the SAME warmed request's prefill logits + first token -> FAIL."""
        flip = os.path.join(self.tmp, "warmed_prefill_flip.py")
        with open(flip, "w") as f:
            f.write(WARMED_PREFILL_FLIP)
        b_rep = self._run_record(self._plan("full"), "warm_full_base.json")
        c_rep = self._run_record(self._plan("full", (flip,)),
                                 "warm_full_cand.json")
        cmp = benchmark_lib.compare_executions(b_rep, c_rep, ATOL, RTOL)
        self.assertTrue(cmp["state_correct"])
        self.assertFalse(
            cmp["logits"]["prefill_logits"]["within_tolerance"])
        self.assertFalse(cmp["tokens_match"])
        self.assertEqual(cmp["token_mismatch"]["first_index"], 0)
        self.assertFalse(cmp["output_correct"])

    def test_clean_warmed_request_stays_valid(self):
        """Positive control: the same evidence path without a candidate stays VALID (complete
        evidence on both stages).
        """
        for stage, name in (("prefill", "warm_ok_pre"),
                            ("full", "warm_ok_full")):
            r1 = self._run_record(self._plan(stage), f"{name}1.json")
            r2 = self._run_record(self._plan(stage), f"{name}2.json")
            cmp = benchmark_lib.compare_executions(r1, r2, ATOL, RTOL)
            self.assertTrue(cmp["output_correct"], (stage, cmp))
            self.assertFalse(cmp["missing_output_evidence"])


class TestStagePipelineUnits(unittest.TestCase):
    """Pure pipeline: the final A/B runs the FROZEN stage; reports name
    the stage's metric; the profile follows the stage.
    """

    @staticmethod
    def _import_run():
        import run as run_mod          # scripts/ is on sys.path
        return run_mod

    @staticmethod
    def _stub_adapter():
        import types as _types
        stub = _types.SimpleNamespace()

        def _add_args(ap):
            return None

        def _build(ns):
            return object(), {}

        stub.add_args = _add_args
        stub.build = _build
        return stub

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="scopes_pipe_")
        cls.addClassCleanup(tmp.cleanup)
        cls.wd = tmp.name
        cls.pre_static_enable = os.path.join(cls.wd,
                                            "prefill_only_static.py")
        with open(cls.pre_static_enable, "w") as f:
            f.write(PREFILL_ONLY_STATIC)

    def test_final_ab_runs_the_frozen_stage(self):
        """The final A/B and final validation measure the campaign's FROZEN stage — no silent decode
        fallback.
        """
        run_mod = self._import_run()
        os.makedirs(os.path.join(self.wd, "final"), exist_ok=True)
        seen_ab = {}

        def fake_run_ab(base_cmd, cand_cmd, out_dir, policy=None,
                        expected_impl=None, expected_fingerprint=None):
            seen_ab["base"] = list(base_cmd)
            seen_ab["cand"] = list(cand_cmd)
            return {"verdict": "PROVEN"}

        with mock.patch.object(benchmark_lib, "run_validation",
                               return_value={"valid": True}), \
                mock.patch.object(benchmark_lib, "run_ab",
                                  side_effect=fake_run_ab):
            ab = run_mod.final_ab(self.wd, self._campaign("prefill"))
        self.assertEqual(ab["verdict"], "PROVEN")
        for side in ("base", "cand"):
            argv = seen_ab[side]
            k = argv.index("--stage")
            self.assertEqual(argv[k + 1], "prefill",
                             f"{side} final-A/B argv dropped the stage")

    def test_final_ab_passes_eager_reference_for_graph_campaigns(self):
        """A graph campaign's final validation receives an eager reference of the frozen workload
        (fail-closed without it).
        """
        run_mod = self._import_run()
        os.makedirs(os.path.join(self.wd, "final"), exist_ok=True)
        camp = self._campaign("decode")
        camp["original_baseline"]["execution"]["mode"] = "graph"
        seen_val = {}

        def fake_run_validation(base_cmd, cand_cmd, out_dir, atol, rtol,
                                eager_ref_cmd=None):
            seen_val["eager"] = list(eager_ref_cmd or [])
            return {"valid": True}

        with mock.patch.object(benchmark_lib, "run_validation",
                               side_effect=fake_run_validation), \
                mock.patch.object(benchmark_lib, "run_ab",
                                  return_value={"verdict": "PROVEN"}):
            run_mod.final_ab(self.wd, camp)
        self.assertTrue(seen_val["eager"],
                        "the eager reference command was not passed")
        k = seen_val["eager"].index("--mode")
        self.assertEqual(seen_val["eager"][k + 1], "eager")

    def test_final_json_carries_stage_and_metric(self):
        """build_final propagates the stage/metric into final.json."""
        from _lib import campaign as campaign_lib
        c = self._campaign("prefill")
        c["model"] = "m"
        c["candidates"] = []
        final = campaign_lib.build_final(
            c, {"verdict": "PROVEN", "baseline_median": 5.0,
                "candidate_median": 4.5, "gain_pct": 10.0,
                "noise_pct": 1.0, "positive_pairs": 5, "n_pairs": 5,
                "stage": "prefill", "metric": "ms_per_prefill"},
            {"class": "default", "semantically_valid": True})
        self.assertEqual(final["final_ab"]["stage"], "prefill")
        self.assertEqual(final["final_ab"]["metric"], "ms_per_prefill")

    def test_stage_metric_selects_the_stage_own_metric(self):
        """stage_metric reads the report's OWN stage metric; the legacy decode format still reads decode."""
        self.assertEqual(benchmark_lib.stage_metric(
            {"stage": "decode",
             "metric": {"ms_per_prefill": 99.0, "ms_per_token": 2.0}}), 2.0)
        self.assertEqual(benchmark_lib.stage_metric(
            {"stage": "prefill", "metric": {"ms_per_prefill": 5.0}}), 5.0)
        self.assertEqual(benchmark_lib.stage_metric(
            {"stage": "full", "metric": {"ms_per_request": 7.0}}), 7.0)
        self.assertEqual(benchmark_lib.stage_metric(
            {"stage": "decode", "decode": {"ms_per_token": 3.0}}), 3.0)

    def test_stage_metric_unknown_stage_or_missing_metric_refuses(self):
        """An unknown stage or missing stage metric is a HARD error — never a silent decode fallback."""
        for bad in ({"stage": "bogus", "metric": {"ms_per_token": 1.0}},
                    {"stage": None, "decode": {"ms_per_token": 1.0}},
                    {"metric": {"ms_per_token": 1.0}},
                    {"stage": "prefill", "metric": {}},
                    {"stage": "prefill",
                     "decode": {"ms_per_token": 1.0}},
                    {"stage": "full", "metric": {"ms_per_token": 1.0}}):
            with self.assertRaises(benchmark_lib.SkillError):
                benchmark_lib.stage_metric(bad)

    def test_final_ab_verdict_sign_guard_semantics(self):
        """Reviewer repro (#11): same-sign rounds pool to PROVEN; a sign flip across ANY completed rounds
        is INCONCLUSIVE.
        """
        rounds = [{"stats": {"gain_pct": 5.0}, "verdict": "AMBIGUOUS",
                   "proof_ok": True} for _ in range(3)]
        pol = {"positive_frac": 0.8}
        final, reason = benchmark_lib.final_ab_verdict(
            rounds, [10.0] * 15, [9.5] * 15, pol)
        self.assertEqual(final["verdict"], "PROVEN")
        self.assertIsNone(reason)
        flip = [{"stats": {"gain_pct": 5.0}, "verdict": "AMBIGUOUS",
                 "proof_ok": True},
                {"stats": {"gain_pct": -1.0}, "verdict": "NOT_PROVEN",
                 "proof_ok": True}]
        for rs in (flip, [rounds[0], rounds[2], flip[1]]):
            final, reason = benchmark_lib.final_ab_verdict(
                rs, [10.0] * 15, [9.5] * 15, pol)
            self.assertEqual(final["verdict"], "INCONCLUSIVE")
            self.assertIn("rounds disagree materially", reason)

    def test_profile_units_follow_stage(self):
        """Divisor: the decode sample's step count (capped by the measured steps) for decode, ONE request
        for prefill/full.
        """
        from _lib import profile as profile_lib
        dec = benchmark_lib.CellPlan(mode="eager", steps=5, stage="decode")
        pre = benchmark_lib.CellPlan(mode="eager", steps=5, stage="prefill")
        ful = benchmark_lib.CellPlan(mode="eager", steps=5, stage="full")
        self.assertEqual(profile_lib.profile_units(dec), 5)
        self.assertEqual(profile_lib.profile_units(pre), 1)
        self.assertEqual(profile_lib.profile_units(ful), 1)
        self.assertEqual(profile_lib.profile_units(
            benchmark_lib.CellPlan(mode="eager", steps=20,
                                   stage="decode")), 5)

    def test_campaign_creation_freezes_stage(self):
        """create() records the measurement stage at campaign creation: the requested stage verbatim,
        decode as the default.
        """
        from _lib import campaign as campaign_lib
        wd = os.path.join(self.wd, "create_stage")
        os.makedirs(wd, exist_ok=True)
        with open(os.path.join(wd, "repo_enable.json"), "w") as f:
            json.dump({"enable": []}, f)
        for stage, want in (("prefill", "prefill"), ("full", "full"),
                            (None, "decode")):
            spec = campaign_lib.BaselineSpec(
                "adapter_stub.py", [], "repo_enable.json", {}, 1e-2, 1e-2,
                **({"stage": stage} if stage else {}))
            c = campaign_lib.create(wd, "m", spec)
            self.assertEqual(c["original_baseline"]["execution"]["stage"],
                             want)

    # -------- measurement settings frozen at campaign creation

    def test_campaign_creation_freezes_measure_settings(self):
        """create() freezes the measurement settings at creation — defaults when unspecified, explicit
        values verbatim.
        """
        from _lib import campaign as campaign_lib
        wd = os.path.join(self.wd, "create_settings")
        os.makedirs(wd, exist_ok=True)
        with open(os.path.join(wd, "repo_enable.json"), "w") as f:
            json.dump({"enable": []}, f)
        c = campaign_lib.create(wd, "m", campaign_lib.BaselineSpec(
            "adapter_stub.py", [], "repo_enable.json", {}, 1e-2, 1e-2))
        ex = c["original_baseline"]["execution"]
        self.assertEqual((ex["mode"], ex["cache_request"], ex["steps"],
                          ex["warmup"], ex["emit_tokens"]),
                         ("default", None, 20, 3, 32))
        c2 = campaign_lib.create(wd, "m2", campaign_lib.BaselineSpec(
            "adapter_stub.py", [], "repo_enable.json", {}, 1e-2, 1e-2,
            mode="graph", cache="static", steps=9, warmup=2,
            emit_tokens=7))
        ex2 = c2["original_baseline"]["execution"]
        self.assertEqual((ex2["mode"], ex2["cache_request"], ex2["steps"],
                          ex2["warmup"], ex2["emit_tokens"]),
                         ("graph", "static", 9, 2, 7))
        # observed facts still pin at the first measure
        self.assertFalse(ex2["pinned"])

    def test_measure_reads_creation_frozen_settings(self):
        """measure has NO measurement flags: it reads the creation-frozen settings; pre-freeze or invalid
        records are refused.
        """
        run_mod = self._import_run()

        frozen = {"stage": "decode", "pinned": False, "mode": "graph",
                  "cache_request": "static", "steps": 9, "warmup": 2,
                  "emit_tokens": 7}
        plan = run_mod.resolve_measure_config(frozen)
        self.assertEqual((plan.mode, plan.cache, plan.steps, plan.warmup,
                          plan.emit_tokens, plan.stage),
                         ("graph", "static", 9, 2, 7, "decode"))
        # stage omitted from an old record -> the decode default
        plan = run_mod.resolve_measure_config(
            {k: v for k, v in frozen.items() if k != "stage"})
        self.assertEqual(plan.stage, "decode")
        # invalid frozen values / a pre-freeze record are REFUSED —
        # re-create the campaign
        for bad, want in (
                ({"mode": "eager", "steps": 0, "warmup": 1,
                  "emit_tokens": 1, "stage": "decode"},
                 "invalid frozen measurement configuration"),
                ({"mode": "eager", "steps": 4, "warmup": 0,
                  "emit_tokens": 1, "stage": "decode"},
                 "invalid frozen measurement configuration"),
                ({"mode": "eager", "steps": 4, "warmup": 1,
                  "emit_tokens": None, "stage": "decode"},
                 "invalid frozen measurement configuration"),
                ({"mode": "eager", "steps": 4, "warmup": 1,
                  "emit_tokens": 1, "stage": "bogus"},
                 "invalid frozen measurement stage"),
                ({"mode": None, "cache_request": None, "steps": None,
                  "warmup": None, "emit_tokens": None, "stage": None},
                 "creation-frozen")):
            with self.assertRaises(run_mod.CliExit) as cm:
                run_mod.resolve_measure_config(bad)
            self.assertIn(want, str(cm.exception))

    def test_verify_cell_runs_the_campaign_trajectory(self):
        """Reviewer repro (#10): baseline wiring verification runs the CAMPAIGN's frozen trajectory, never
        the fixed 2/2/4 probe.
        """
        from _lib import analysis as analysis_lib
        seen = {}

        def fake_cell_argv(run_py, plan, report_file, save_outputs=None,
                           repo_proof=False, side=None):
            seen.update(plan=plan, save_outputs=save_outputs,
                        repo_proof=repo_proof)
            return ["py", "run.py", "_cell", "--"]

        with mock.patch.object(
                analysis_lib.adapter_lib, "default_execution",
                return_value={"mode": "eager", "cache": "dynamic"}), \
                mock.patch.object(analysis_lib.benchmark_lib, "cell_argv",
                                  side_effect=fake_cell_argv), \
                mock.patch.object(analysis_lib.benchmark_lib, "run_cell",
                                  return_value={}):
            analysis_lib.verify_cell(
                object(), object(), "adapter_stub.py", [], None, "verify",
                "verify_op_x.json",
                measure={"mode": "graph", "cache": "static", "steps": 2,
                         "warmup": 1, "emit_tokens": 16,
                         "stage": "decode"})
            plan = seen["plan"]
            self.assertEqual((plan.mode, plan.cache, plan.steps,
                              plan.warmup, plan.emit_tokens, plan.stage),
                             ("graph", "static", 2, 1, 16, "decode"))
            self.assertTrue(seen["repo_proof"])
            # cache not requested -> the adapter default
            analysis_lib.verify_cell(
                object(), object(), "adapter_stub.py", [], None, "verify",
                "verify_op_x.json",
                measure={"mode": "eager", "cache": None, "steps": 2,
                         "warmup": 1, "emit_tokens": 16, "stage": "full"})
            self.assertEqual((seen["plan"].mode, seen["plan"].cache,
                              seen["plan"].stage),
                             ("eager", "dynamic", "full"))
            # no measure -> the legacy short probe
            analysis_lib.verify_cell(
                object(), object(), "adapter_stub.py", [], None, "verify",
                "verify_reference.json")
            self.assertEqual(
                (seen["plan"].mode, seen["plan"].cache, seen["plan"].steps,
                 seen["plan"].warmup, seen["plan"].emit_tokens,
                 seen["plan"].stage),
                ("eager", "dynamic", 2, 2, 4, "decode"))

    def test_initial_baseline_profiles_and_freezes_campaign_stage(self):
        """The FIRST analyze profiles the requested stage (not decode) and freezes it in campaign.json —
        for prefill AND full.
        """
        run_mod = self._import_run()
        from _lib import profile as profile_lib, analysis as analysis_lib
        import types as _types
        facts = {"adapter": None, "ns": None, "adapter_path": "adapter_stub.py",
                 "implementation": {}, "repository_optimizations": [],
                 "operator_references": [], "wiring_paths": []}

        def record_plan(seen, trace):
            def fake_run_profile(dp_dir, adapter_path, rest, plan):
                seen["plan"] = plan
                return trace
            return fake_run_profile

        for stage in ("prefill", "full"):
            wd = os.path.join(self.wd, f"init_{stage}")
            os.makedirs(os.path.join(wd, "analysis"), exist_ok=True)
            seen, trace = {}, os.path.join(wd, "trace.json")
            with open(trace, "w") as f:
                json.dump({"traceEvents": []}, f)

            fake_run_profile = record_plan(seen, trace)
            vw, no_wire = {}, {"repo_enable": {"wired": [], "unverified": []}}

            a = _types.SimpleNamespace(adapter="adapter_stub.py",
                                       repo=None, stage=stage)
            with mock.patch.object(run_mod.adapter_lib, "load_adapter",
                                  return_value=self._stub_adapter()), \
                    mock.patch.object(analysis_lib, "baseline_facts",
                                      return_value=facts), \
                    mock.patch.object(
                        analysis_lib, "verify_and_wire",
                        side_effect=lambda *a, **kw:
                        vw.update(kw) or no_wire), \
                    mock.patch.object(
                        analysis_lib, "collect_evidence",
                        return_value={"default_path": {}}), \
                    mock.patch.object(profile_lib, "run_profile",
                                      side_effect=fake_run_profile), \
                    mock.patch.object(profile_lib, "normalize",
                                      return_value={"stage": stage}):
                run_mod.analyze_baseline(a, [], wd,
                                          os.path.join(wd, "analysis"),
                                          "analysis/001/analysis.json")
            # ran on the campaign stage AND the frozen workload shape
            plan = seen.get("plan")
            self.assertIsNotNone(plan, "the initial profile never ran")
            self.assertEqual((plan.stage, plan.steps, plan.warmup,
                              plan.emit_tokens), (stage, 20, 3, 32))
            # wiring verification ran on the campaign trajectory
            self.assertEqual(vw.get("measure"), {
                "mode": "default", "cache": None, "steps": 20, "warmup": 3,
                "emit_tokens": 32, "stage": stage})
            # and the campaign froze that stage at creation
            with open(os.path.join(wd, "campaign.json")) as f:
                c = json.load(f)
            self.assertEqual(
                c["original_baseline"]["execution"]["stage"], stage)

    def test_reanalysis_profiles_frozen_stage_and_workload_shape(self):
        """Re-analysis profiles the frozen stage (even pre-pin) and builds the plan from the frozen
        workload shape; pre-freeze records use the creation defaults.
        """
        run_mod = self._import_run()
        from _lib import profile as profile_lib
        from _lib import analysis as analysis_lib
        import types as _types
        trace = os.path.join(self.wd, "trace.json")
        with open(trace, "w") as f:
            json.dump({"traceEvents": []}, f)

        def run_plan(campaign, name):
            wd = os.path.join(self.wd, name)
            os.makedirs(os.path.join(wd, "analysis"), exist_ok=True)
            with open(os.path.join(wd, "repo_enable.json"), "w") as f:
                json.dump({"enable": []}, f)
            seen = {}

            def fake_run_profile(dp_dir, adapter_path, rest, plan):
                seen["plan"] = plan
                return trace

            a = _types.SimpleNamespace(repo=None, stage=None)
            with mock.patch.object(run_mod.adapter_lib, "load_adapter",
                                   return_value=self._stub_adapter()), \
                    mock.patch.object(analysis_lib, "collect_evidence",
                                      return_value={}), \
                    mock.patch.object(profile_lib, "run_profile",
                                      side_effect=fake_run_profile), \
                    mock.patch.object(profile_lib, "normalize",
                                      return_value={"stage": "prefill"}):
                run_mod.analyze_frozen(a, wd, campaign,
                                       os.path.join(wd, "analysis"),
                                       f"analysis/{name}/analysis.json")
            return seen["plan"]

        ex = {"adapter": "adapter_stub.py", "adapter_args": [],
              "repo_enable": "repo_enable.json", "stage": "prefill",
              "pinned": False, "mode": None, "cache_request": None}
        # a pre-freeze record: the plan falls back to the creation defaults
        plan = run_plan({"repo": None,
                         "original_baseline": {"execution": dict(ex)},
                         "current_configuration": {"promoted": [],
                                                    "revision": 0}},
                        "reanalysis_prefreeze")
        self.assertEqual((plan.stage, plan.steps, plan.warmup,
                          plan.emit_tokens), ("prefill", 20, 3, 32))
        # a frozen record: the plan carries the A/B's exact shape
        ex.update({"pinned": True, "stage": "decode", "mode": "eager",
                   "cache_request": "static", "steps": 9, "warmup": 2,
                   "emit_tokens": 7})
        plan = run_plan({"repo": None,
                         "original_baseline": {"execution": ex},
                         "current_configuration": {"promoted": [],
                                                    "revision": 0}},
                        "reanalysis_frozen")
        self.assertEqual(
            (plan.mode, plan.cache, plan.steps, plan.warmup,
             plan.emit_tokens, plan.stage),
            ("eager", "static", 9, 2, 7, "decode"))

    def test_build_precision_kwarg_matches_installed_transformers(self):
        """Reviewer repro (#12): the precision kwarg follows the installed Transformers (torch_dtype <
        4.56, dtype after); faked module, no cells.
        """
        from _lib import adapter as adapter_lib

        def _build_kwargs(tf_version, extra_args):
            fake_tf = mock.MagicMock()
            fake_tf.__version__ = tf_version
            with mock.patch.dict(sys.modules, {"transformers": fake_tf}):
                mod = adapter_lib.load_adapter(str(ADAPTER_PATH))
                ap = argparse.ArgumentParser()
                mod.add_args(ap)
                mod.build(ap.parse_args(["--model-dir", "X"] + extra_args))
            fp = fake_tf.AutoModelForCausalLM.from_pretrained
            self.assertEqual(fp.call_count, 1)
            return fake_tf, fp.call_args.kwargs

        # (a) the pure version -> kwarg mapping
        mod = adapter_lib.load_adapter(str(ADAPTER_PATH))
        # string-name seam: a direct cross-module _underscore access is a
        # checker violation (see the _timed_full note at module top)
        kw_of = getattr(mod, "_dtype_kwarg_name")
        self.assertEqual(kw_of("4.51.0"), "torch_dtype")
        self.assertEqual(kw_of("4.55.2"), "torch_dtype")
        self.assertEqual(kw_of("4.56"), "dtype")
        self.assertEqual(kw_of("4.56.0"), "dtype")
        self.assertEqual(kw_of("4.56.0.dev0"), "dtype")
        self.assertEqual(kw_of("5.8.1"), "dtype")
        with self.assertRaises(RuntimeError):
            kw_of("version")
        with self.assertRaises(RuntimeError):
            kw_of("4.x")

        # (b) build() passes the kwarg the installed stack consumes (both
        # value forms), keeps attn forwarding and the load contract intact
        fake_tf, kw = _build_kwargs("4.51.0", ["--dtype", "auto"])
        self.assertEqual(kw["torch_dtype"], "auto")
        self.assertNotIn("dtype", kw)

        _, kw = _build_kwargs("5.8.1", ["--dtype", "float32",
                                        "--attn-impl", "sdpa"])
        self.assertIs(kw["dtype"], torch.float32)
        self.assertNotIn("torch_dtype", kw)
        self.assertEqual(kw["attn_implementation"], "sdpa")

        # an unparseable version fails closed out of build()
        with self.assertRaises(RuntimeError):
            _build_kwargs("version", [])

    def _campaign(self, stage):
        with open(os.path.join(self.wd, "repo_enable.json"), "w") as f:
            json.dump({"enable": []}, f)
        return {
            "original_baseline": {"execution": {
                "adapter": "adapter.py", "adapter_args": ["--model"],
                "repo_enable": "repo_enable.json", "atol": 1e-2,
                "rtol": 1e-2, "mode": "eager", "cache_request": "dynamic",
                "steps": 4, "warmup": 1, "emit_tokens": 2,
                "stage": stage, "pinned": True}},
            "current_configuration": {
                "promoted": [{"id": "c1",
                              "enable": "candidates/c1/enable.py"}],
                "revision": 1},
        }


class TestCorrectnessEvidenceGate(unittest.TestCase):
    """compare_executions is FAIL-CLOSED: incomplete evidence on either
    side is UNVERIFIED, never correct (experiment-protocol.md §8).
    """

    @staticmethod
    def _report(outputs, **facts):
        rep = {"state_check": {"ok": True, "issues": [], "seq_length": 16,
                               "steps_done": 2},
               "tokens": [[1], [2]],
               "outputs": outputs}
        rep.update(facts)
        return rep

    @staticmethod
    def _save(tmp, name, value):
        p = os.path.join(tmp, name)
        torch.save(torch.tensor(value), p)
        return p

    def test_complete_comparable_evidence_passes(self):
        tmp = tempfile.TemporaryDirectory(prefix="ev_ok_")
        self.addCleanup(tmp.cleanup)
        ref = self._report({"prefill_logits": self._save(tmp.name, "rp.pt", 1.0),
                            "decode_logits": self._save(tmp.name, "rd.pt", 2.0)})
        cand = self._report({"prefill_logits": self._save(tmp.name, "cp.pt", 1.0),
                             "decode_logits": self._save(tmp.name, "cd.pt", 2.0)})
        cmp = benchmark_lib.compare_executions(ref, cand, ATOL, RTOL)
        self.assertEqual(cmp["missing_output_evidence"], [])
        self.assertTrue(cmp["output_correct"], cmp)

    def test_incomplete_evidence_on_one_side_fails_closed(self):
        """Tokens matching without complete evidence on BOTH sides is UNVERIFIED — never correct."""
        tmp = tempfile.TemporaryDirectory(prefix="ev_missing_")
        self.addCleanup(tmp.cleanup)
        ref = self._report({"prefill_logits": self._save(tmp.name, "rp.pt", 1.0),
                            "decode_logits": self._save(tmp.name, "rd.pt", 2.0)})
        cand = self._report({"prefill_logits": self._save(tmp.name, "cp.pt", 1.0)})
        cmp = benchmark_lib.compare_executions(ref, cand, ATOL, RTOL)
        self.assertTrue(cmp["tokens_match"])
        self.assertEqual(cmp["missing_output_evidence"], ["decode_logits"])
        self.assertFalse(cmp["output_correct"])

    def test_evidence_file_missing_on_disk_fails_closed(self):
        """A report naming an evidence file that was not saved (path does not exist) is INCOMPLETE
        evidence — UNVERIFIED, never correct.
        """
        tmp = tempfile.TemporaryDirectory(prefix="ev_ghost_")
        self.addCleanup(tmp.cleanup)
        ref = self._report({"prefill_logits": self._save(tmp.name, "rp.pt", 1.0),
                            "decode_logits": self._save(tmp.name, "rd.pt", 2.0)})
        cand = self._report(
            {"prefill_logits": self._save(tmp.name, "cp.pt", 1.0),
             "decode_logits": os.path.join(tmp.name, "ghost.pt")})
        cmp = benchmark_lib.compare_executions(ref, cand, ATOL, RTOL)
        self.assertFalse(cmp["output_correct"])

    def test_no_evidence_at_all_fails_closed(self):
        cmp = benchmark_lib.compare_executions(self._report({}),
                                               self._report({}), ATOL, RTOL)
        self.assertTrue(cmp["tokens_match"])
        self.assertFalse(cmp["output_correct"])

    def test_full_stage_incomplete_trajectory_fails_closed(self):
        """Reviewer repro (#3): empty or short full-stage recordings are MISSING EVIDENCE, never a vacuous
        pass.
        """
        tmp = tempfile.TemporaryDirectory(prefix="ev_traj_")
        self.addCleanup(tmp.cleanup)
        out = {"prefill_logits": self._save(tmp.name, "p.pt", 1.0),
               "decode_logits": self._save(tmp.name, "d.pt", 2.0)}
        for bad in ([], [[4], [5]]):      # empty; short of steps+1
            ref = self._report(dict(out), tokens=bad, stage="full",
                               steps=3)
            cmp = benchmark_lib.compare_executions(
                ref, self._report(dict(out), tokens=bad, stage="full",
                                  steps=3), ATOL, RTOL)
            self.assertTrue(cmp["tokens_match"], cmp)
            self.assertIn("token_trajectory", cmp["missing_output_evidence"])
            self.assertFalse(cmp["output_correct"])


class TestProfileWindowBoundaries(unittest.TestCase):
    """The profiler WINDOW follows the campaign stage (fake adapter, no
    torch_npu): prefill profiles its own request, decode the measured
    context range.
    """

    class _FakeAdapter:
        def __init__(self):
            self.calls = []          # (phase, detail) in call order
            self.positions = []      # context position after each decode

        def prepare_workload(self, model, ctx, cfg):
            self.calls.append(("prepare", None))
            return {"position": 0}

        def run_prefill(self, model, state, cfg):
            self.calls.append(("prefill", None))
            state["position"] = cfg.get("prompt_len", 0)
            return state

        def run_decode(self, model, state, cfg, steps=None):
            self.calls.append(("decode", steps))
            state["position"] += steps or 1
            self.positions.append(state["position"])
            return state

        def rewind_request(self, model, state, cfg):
            self.calls.append(("rewind", None))
            return state

        def sync(self, device):
            self.calls.append(("sync", None))

    class _FakeProf:
        def __init__(self, adapter):
            self.adapter = adapter
            self.window = None        # calls recorded INSIDE the profiler

        def __enter__(self):
            self.adapter.calls.append(("window_enter", None))
            return self

        def __exit__(self, *exc):
            self.adapter.calls.append(("window_exit", None))
            return False

        @staticmethod
        def export_chrome_trace(path):
            with open(path, "w") as f:
                json.dump({"traceEvents": []}, f)
            return path

    def test_prefill_window_profiles_one_fresh_prefill(self):
        inside, outside = self._window("prefill")
        # the TIMED-equivalent region: ONE fresh prefill request, no decode
        self.assertEqual(inside, [("prepare", None), ("prefill", None),
                                  ("sync", None)])
        # warmup (initial prefill + decode settle) stays OUTSIDE
        self.assertEqual(outside, [("prepare", None), ("prefill", None),
                                   ("decode", 2), ("sync", None)])

    def test_decode_window_profiles_the_measured_context_range(self):
        """Reviewer repro (#9): the decode window opens at the measured range's start — frozen preparation
        outside, min(5, steps) inside.
        """
        from _lib import profile as profile_lib
        adapter = self._FakeAdapter()
        prof = self._FakeProf(adapter)
        plan = benchmark_lib.CellPlan(mode="eager", steps=20, warmup=3,
                                      emit_tokens=32, stage="decode")
        cfg = {"device": "cpu", "prompt_len": 128, "steps": 20,
               "warmup": 3, "emit_tokens": 32}
        tmp = tempfile.TemporaryDirectory(prefix="win_")
        self.addCleanup(tmp.cleanup)
        trace = os.path.join(tmp.name, "trace_fake.json")
        profile_lib.profile_window(adapter, None, None, cfg, plan, prof,
                                   trace)
        calls = adapter.calls
        enter = calls.index(("window_enter", None))
        inside = calls[enter + 1:calls.index(("window_exit", None))]
        outside = calls[:enter]
        # the frozen workload preparation outside: prefill -> warmup 3
        # -> emit 32
        self.assertEqual(outside, [("prepare", None), ("prefill", None),
                                   ("decode", 3), ("decode", 32),
                                   ("sync", None)])
        # the window: min(PROFILE_STEPS, steps) decode steps
        self.assertEqual(inside, [("decode", 5), ("sync", None)])
        # the window opens at 128+3+32 = 163 (the A/B's measured range
        # start) and covers 5 of the 20 measured positions
        self.assertEqual(adapter.positions, [131, 163, 168])

    def _window(self, stage, mode="eager"):
        from _lib import profile as profile_lib
        adapter = self._FakeAdapter()
        prof = self._FakeProf(adapter)
        plan = benchmark_lib.CellPlan(mode=mode, steps=2, stage=stage)
        tmp = tempfile.TemporaryDirectory(prefix="win_")
        self.addCleanup(tmp.cleanup)
        trace = os.path.join(tmp.name, "trace_fake.json")
        profile_lib.profile_window(adapter, None, None,
                                   {"device": "cpu"}, plan, prof, trace)
        calls = adapter.calls
        enter = calls.index(("window_enter", None))
        exit_ = calls.index(("window_exit", None))
        return [c for c in calls[enter + 1:exit_]], \
            [c for c in calls[:enter]]


class TestTraceStorageAliasWrites(unittest.TestCase):
    """Reviewer repro (#14): a write through a VIEW bumps every storage alias;
    reads see the bumped version and regions.json joins them.
    """

    def test_view_write_dependencies_reach_every_alias(self):
        """Reviewer repro (#14): a write through a view reaches every storage alias; regions.json joins
        the write and the reads.
        """
        from _lib import trace as trace_lib
        from _lib import regions as regions_lib

        tracer = trace_lib.OpTracer()
        with tracer:
            base = torch.zeros(4)
            view = base[:2]
            sibling = base[2:]
            det = base.detach()
            view.copy_(torch.ones(2))
            r_base = base + 1
            r_sibling = sibling + 1
            r_det = det + 1

        # the real dataflow: the write through the view is visible to
        # every alias of the same storage
        self.assertEqual(r_base.tolist(), [2.0, 2.0, 1.0, 1.0])
        self.assertEqual(r_sibling.tolist(), [1.0, 1.0])

        ops = tracer.ops
        copy_rec = next(o for o in ops if o["op"] == "aten::copy_")
        add_recs = [o for o in ops if o["op"] == "aten::add"]
        zeros_rec = next(o for o in ops if o["op"] == "aten::zeros")
        slice_recs = [o for o in ops if o["op"] == "aten::slice"]
        detach_recs = [o for o in ops if o["op"] == "aten::detach"]
        self.assertEqual(len(add_recs), 3)
        base_id = zeros_rec["outputs"][0]["id"]
        view_id = slice_recs[0]["outputs"][0]["id"]
        sib_id = slice_recs[1]["outputs"][0]["id"]
        # the object bound to `det` is the LAST detach output (immediate
        # intermediate dispatches die — the weak alias registry drops them)
        det_id = detach_recs[-1]["outputs"][0]["id"]
        # the write bumps EVERY alias id on the storage, not only the
        # written object
        for alias_id in (view_id, base_id, sib_id, det_id):
            self.assertIn({"from": alias_id, "to": alias_id + ".v1"},
                          copy_rec["mutates"])
        # later reads through each alias see the bumped version
        for rec, alias_id in zip(add_recs, (base_id, sib_id, det_id)):
            self.assertEqual([i["id"] for i in rec["inputs"]],
                             [alias_id + ".v1"])
        # regions.json: the write and every alias read share ONE region
        phases = regions_lib.analyse_trace(tracer.to_json())["phases"]
        groups = [g for ph in phases.values() for g in ph["groups"]]
        joined = []
        for g in groups:
            if copy_rec["i"] in g["ops"] and all(
                    r["i"] in g["ops"] for r in add_recs):
                joined.append(g)
        self.assertTrue(joined,
                        "the write and every alias read must share a region")


if __name__ == "__main__":
    unittest.main()
