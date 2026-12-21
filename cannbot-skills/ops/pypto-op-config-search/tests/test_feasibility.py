# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pre-compile feasibility check and failure labels.

Candidates that break a rule the PyPTO compiler enforces (Cube L1/L0
relation, kL0/nL0 alignment, split-K output dtype) or the unroll budget
are skipped without compiling. A candidate that fails on the NPU keeps
its real cause (compiler message, timeout, on-chip OOM) instead of the
generic "bubble_analysis.log not found".
"""

from __future__ import annotations


from fake_search import recording_evaluator, run_fake_optuna
from helpers import toy_tc
from config_search.feasibility import (
    check_candidate,
    CubeSite,
    FeasibilityContext,
    LoopSite,
    RULE_CUBE_TILE_ALIGNMENT,
    RULE_CUBE_TILE_RELATION,
    RULE_SPLIT_K_OUT_DTYPE,
    RULE_UNROLL_PRODUCT,
    unroll_product,
)
from config_search.ledger import classify_attempt, LEDGER_OOM
from config_search.tune_task.console.worker_logs import _worker_root_cause
from config_search.tune_task.patching.callsite_values import feasibility_context
from config_search.tune_task.patching.materialize import materialize_implicit_options
from config_search.tune_task.space.resolved import _feasibility_context_for
from config_search.tune_task.worker.evaluate import _measure_via_perf_analyzer


_AXES = ("cube_mL0", "cube_mL1", "cube_kL0", "cube_kL1", "cube_nL0", "cube_nL1")


def _site(index=0, n=1, value=64, **kw):
    """A CubeSite with every axis at ``value``."""
    return CubeSite(index=index, n_sites=n, impl={a: value for a in _AXES}, **kw)


def _rules(cfg, ctx):
    """Sorted rule names that reject ``cfg``."""
    return sorted({rule for rule, _text in check_candidate(cfg, ctx)})


# --------------------------------------------------------------------------- #
# Rules (copied from CheckCubeTiling / CheckGmAccumulationParam)
# --------------------------------------------------------------------------- #
def test_cube_l1_l0_relation_matches_compiler_rule():
    """Cube L1 L0 relation matches compiler rule."""
    ctx = FeasibilityContext(cube=[_site()])
    assert _rules({"cube_mL0": 128, "cube_mL1": 128}, ctx) == []
    assert _rules({"cube_mL0": 128, "cube_mL1": 512}, ctx) == []
    bad = check_candidate({"cube_nL0": 512, "cube_nL1": 128}, ctx)
    assert [r for r, _ in bad] == [RULE_CUBE_TILE_RELATION]
    assert "nL0=512, nL1=128" in bad[0][1]
    # Divisibility, not only order: 320 % 128 != 0.
    assert _rules({"cube_kL0": 128, "cube_kL1": 320}, ctx) == [RULE_CUBE_TILE_RELATION]
    # The impl value is the other side when only one axis is requested.
    assert _rules({"cube_mL0": 128}, ctx) == [RULE_CUBE_TILE_RELATION]  # 128 > impl 64


def test_split_k_only_on_fp32_or_int32_outputs():
    """Split k only on fp32 or int32 outputs."""
    bf16 = FeasibilityContext(cube=[_site(out_dtype="BF16")])
    assert _rules({"enable_split_k": True}, bf16) == [RULE_SPLIT_K_OUT_DTYPE]
    assert _rules({"enable_split_k": False}, bf16) == []
    assert _rules({"enable_split_k": True}, FeasibilityContext(cube=[_site(out_dtype="FP32")])) == []
    assert _rules({"enable_split_k": True}, FeasibilityContext(cube=[_site(out_dtype=None)])) == []
    # A cloned setter carries the split flag of the call it was copied from.
    clone = CubeSite(index=0, n_sites=1, inserted=True, out_dtype="BF16", impl_split=True, impl={a: 64 for a in _AXES})
    assert _rules({"cube_mL1": 128}, FeasibilityContext(cube=[clone])) == [RULE_SPLIT_K_OUT_DTYPE]


def test_unroll_budget_is_the_product_over_all_loops():
    """Unroll budget is the product over all loops."""
    loops = [LoopSite(0, 3, [1]), LoopSite(1, 3, [1]), LoopSite(2, 3, [1])]
    ctx = FeasibilityContext(loops=loops, max_unroll_product=256)
    assert _rules({"unroll_list@0": [16, 4, 1], "unroll_list@1": [16, 4, 1]}, ctx) == []
    deep = {"unroll_list@0": [64, 16, 4, 1], "unroll_list@1": [16, 4, 1]}
    assert unroll_product(deep, ctx) == 1024
    assert _rules(deep, ctx) == [RULE_UNROLL_PRODUCT]
    # Sibling loops count too: their compile time adds up.
    siblings = {"unroll_list@0": [64, 16, 4, 1], "unroll_list@2": [32, 8, 2, 1]}
    assert _rules(siblings, ctx) == [RULE_UNROLL_PRODUCT]
    # None strips unroll_list (factor 1); 0 disables the rule.
    assert _rules({"unroll_list@0": None, "unroll_list@1": [64, 16, 4, 1]}, ctx) == []
    off = FeasibilityContext(loops=loops, max_unroll_product=0)
    assert _rules(deep, off) == []


# --------------------------------------------------------------------------- #
# Static facts read from the impl
# --------------------------------------------------------------------------- #
CTX_IMPL = """\
import pypto
K_T = 128


@pypto.frontend.jit(runtime_options={"run_mode": 1})
def ctx_kernel(a, b, c, out):
    for bi in pypto.loop(4, name="b_loop", unroll_list=[1]):
        for si in pypto.loop(8, name="s_loop"):
            pypto.set_cube_tile_shapes([16, 16], [K_T, 256, 512], [64, 64])
            x = pypto.matmul(a, b, pypto.DT_FP32, b_trans=True)
            y = pypto.matmul(x, c, out_dtype=pypto.DT_BF16)
    for ti in pypto.loop(2, name="tail"):
        pypto.assemble(y, [0, 0], out)
"""


def _ctx_tc(tmp_path, **kw):
    """Toy TuneConfig over the context kernel (option level 3 unless overridden)."""
    return toy_tc(tmp_path, CTX_IMPL, option_level=kw.pop("option_level", 3), **kw)


def test_feasibility_context_matches_materialized_source(tmp_path):
    """Feasibility context matches materialized source."""
    tc = _ctx_tc(tmp_path)
    mat = materialize_implicit_options(CTX_IMPL, tc.spec)
    ctx = feasibility_context(mat, tc.spec)
    assert len(ctx.cube) == mat.count("pypto.set_cube_tile_shapes(")


# --------------------------------------------------------------------------- #
# Search loop: infeasible candidates never reach the NPU
# --------------------------------------------------------------------------- #
def test_optuna_skips_infeasible_candidates(tmp_path):
    """Optuna skips infeasible candidates."""
    tc = _ctx_tc(tmp_path, budget=12)
    ctx = _feasibility_context_for(tc)
    ev, calls = recording_evaluator()
    result = run_fake_optuna(tc, ev, tmp_path, "opt.log", baseline_span=1000.0)
    assert calls, "nothing was evaluated"
    assert all(check_candidate(cfg, ctx) == [] for cfg in calls)
    pre = result["precheck"]
    assert pre["enabled"] is True
    assert pre["rejected_sampled"] + pre["skipped_seeds"] > 0
    assert set(pre["rejected_by_rule"]) <= {
        RULE_CUBE_TILE_RELATION,
        RULE_CUBE_TILE_ALIGNMENT,
        RULE_SPLIT_K_OUT_DTYPE,
        RULE_UNROLL_PRODUCT,
    }
    # Skipped candidates do not debit the budget.
    assert result["valid_measurements"] == tc.budget
    assert "SKIPPED precheck:" in (tmp_path / "opt.log").read_text()


# --------------------------------------------------------------------------- #
# Failure labels: the real cause, not "bubble_analysis.log not found"
# --------------------------------------------------------------------------- #
UB_TRACEBACK = """\
Traceback (most recent call last):
RuntimeError: ErrCode: F40005! Enum: TensorErr::TENSOR_MEMORY_ALLOCATION. \
[OoOScheduleBase.Operation]:Alloc tensor [1255] size [409600] exceeds MEM_UB size [196608]!
"""


def _failed_worker(error, **extra):
    """Worker function that reports a failed run with the given error."""
    def worker(workdir, timeout_s, tc):
        """Fake worker returning an invalid result."""
        return {"is_valid": 0.0, "error": error, **extra}

    return worker


def test_on_chip_overflow_is_classified_oom(tmp_path):
    """On chip overflow is classified OOM."""
    (tmp_path / "_worker_error.txt").write_text(UB_TRACEBACK, encoding="utf-8")
    assert "exceeds MEM_UB" in _worker_root_cause(tmp_path)
    tc = _ctx_tc(tmp_path / "k")
    res = _measure_via_perf_analyzer(tmp_path, 10.0, tc, _failed_worker("worker exit 3, no metrics"))
    assert classify_attempt({**res, "valid": False}) == LEDGER_OOM
