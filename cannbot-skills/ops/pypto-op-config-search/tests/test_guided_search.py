# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Guided search and refinement of kernel settings (CPU only)."""

from __future__ import annotations

import json
import math


from fake_search import span_row
from guided_drivers import drive
from helpers import toy_tc
from impl_sources import ROW_IMPL
from config_search.guided_search import build_coordinates, GuidedSearch
from config_search.tune_task import run_task


def _tc(tmp_path, impl_src=ROW_IMPL, **kw):
    """Toy TuneConfig over ``impl_src`` (the row kernel by default)."""
    return toy_tc(tmp_path, impl_src, **kw)


# --------------------------------------------------------------------------- #
# guided search
# --------------------------------------------------------------------------- #
def _toy_space():
    """Search space of the guided-search toy problem."""
    return {
        "unroll_list@0": [None, [2], [2, 1], [4, 2, 1], [8, 4, 2, 1], [16, 4, 1]],
        "vec_nbuffer": [None, 1, 2, 3, 4],
        "device_sched_mode": [None, 0, 1, 2, 3],
        "cache_policy@0": [None, "NONE_CACHEABLE"],
    }


def _toy_objective(cfg):
    """Synthetic objective over unroll, buffering, scheduling, and cache settings."""
    ul = {None: 1.0, "[2]": 0.9, "[2, 1]": 0.85, "[4, 2, 1]": 0.7}.get(
        json.dumps(cfg["unroll_list@0"]) if cfg["unroll_list@0"] else None, math.inf
    )
    nb = {None: 1.0, 1: 1.0, 2: 0.9, 3: 0.8, 4: 0.95}[cfg["vec_nbuffer"]]
    sm = {None: 1.0, 0: 1.0, 1: 0.97, 2: 0.9, 3: 1.05}[cfg["device_sched_mode"]]
    cp = 1.0 if cfg["cache_policy@0"] is None else 1.2
    return 1000 * ul * nb * sm * cp


def test_guided_search_respects_its_share_of_the_budget():
    """Guided search respects its share of the budget."""
    space = _toy_space()
    base = {k: v[0] for k, v in space.items()}
    gs = GuidedSearch(space, base, build_coordinates(space, base), budget=10, share=0.5)
    calls = drive(gs, _toy_objective, start=base)
    assert len([c for c in calls if math.isfinite(_toy_objective(c))]) <= 4
    assert "share" in gs.stop_reason


def test_identical_sources_are_answered_without_a_measurement():
    """Identical sources are answered without a measurement."""
    space = {"vec_nbuffer": [None, 1, 2, 3], "cache_policy@0": [None, "NONE_CACHEABLE"]}
    base = {"vec_nbuffer": None, "cache_policy@0": None}

    # nbuffer None and 1 patch to the same source
    def src(cfg):
        """Patched source text carrying the wanted estimate for ``cfg``."""
        return f"nb={cfg['vec_nbuffer'] or 1} cp={cfg['cache_policy@0']}"

    gs = GuidedSearch(space, base, build_coordinates(space, base), budget=100, share=1.0, source_fn=src)
    measured = []

    def f(cfg):
        """Objective returning the measured span of a configuration."""
        measured.append(dict(cfg))
        return 100.0 - (5 if cfg["vec_nbuffer"] == 2 else 0)

    drive(gs, f, start=base)
    assert all(m["vec_nbuffer"] != 1 for m in measured[1:])
    assert gs.answered_from_cache >= 1


# --------------------------------------------------------------------------- #
# end to end with a fake evaluator
# --------------------------------------------------------------------------- #
def _unroll_trial_span(cfg):
    """Prefer a short unroll list and two Vector buffers."""
    unroll = tuple(cfg.get("unroll_list") or ())
    span = {(2,): 700.0, (2, 1): 600.0, (4, 2, 1): 500.0}.get(unroll, 1000.0)
    return span * 0.9 if cfg.get("vec_nbuffer") == 2 else span


def test_run_task_full_search_runs_guided_moves_then_tpe(tmp_path):
    """Run task full search runs guided moves then TPE."""
    tc = _tc(tmp_path, option_level="full", budget=40, finalist_top_k=0)
    seen = []

    def ev(cfg, label, timeout_s, device_id=None):
        """Fake evaluator returning a synthetic measurement row for ``cfg``."""
        seen.append((label, dict(cfg)))
        return span_row(cfg, label, _unroll_trial_span(cfg))

    res = run_task(tc, evaluator=ev)
    r = res["optuna"]
    assert r["guided_search"]["proposed"] > 0
    kinds = [t.get("seed_kind") for t in r["trials"]]
    assert "guided" in kinds
    assert r["best"]["config"]["unroll_list"] == [4, 2, 1]
    assert r["best"]["device_span_us"] <= 450.0
    log = (tc.out_dir / "optuna.log").read_text()
    assert "guided:" in log and "ACCEPT" in log
    saved = json.loads((tc.out_dir / "optuna_result.json").read_text())
    assert saved["failure_handling"]["guided_search"] is True
    best_src = (tc.out_dir / "best_impl.py").read_text()
    assert "unroll_list=[4, 2, 1]" in best_src


def test_run_task_full_search_refines_at_the_end(tmp_path):
    """Run task full search refines at the end."""
    tc = _tc(tmp_path, option_level="full", budget=40, finalist_top_k=0)

    def ev(cfg, label, timeout_s, device_id=None):
        """Fake evaluator returning a synthetic measurement row for ``cfg``."""
        return span_row(cfg, label, _unroll_trial_span(cfg))

    res = run_task(tc, evaluator=ev)
    r = res["optuna"]
    ref = r["refine"]
    assert ref["enabled"] and ref["start_valid"] == 34
    assert ref["proposed"] > 0 and ref["started_at_valid"] >= 34
    assert r["guided_search"]["max_sweeps"] == 1
    kinds = [t.get("seed_kind") for t in r["trials"]]
    assert "refine" in kinds and "guided" in kinds
    first_refine = kinds.index("refine")
    assert sum(1 for t in r["trials"][:first_refine] if t["valid"]) >= 34
    led = json.loads((tc.out_dir / "search_ledger.json").read_text())["entries"]
    assert sum(1 for e in led if e.get("kind") == "refine") == ref["proposed"]
    assert "refine: from" in (tc.out_dir / "optuna.log").read_text()
    assert r["valid_measurements"] == 40
