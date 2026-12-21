# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Opt-in failure handling: on-chip memory pre-check,
late metrics, early worker kill and joint Cube (L0, L1) sampling.
"""

from __future__ import annotations

import json
import math
import sys

from helpers import write_toy_triple
from config_search import onchip_memory
from config_search.feasibility import check_candidate, RULE_ONCHIP_MEMORY
from config_search.ledger import classify_attempt, LEDGER_OK, LEDGER_TIMEOUT
from config_search.tune_task import TuneConfig
from config_search.tune_task.space.resolved import _feasibility_context_for
from config_search.tune_task.worker.run import run_worker


# --------------------------------------------------------------------------- #
# Static on-chip memory rule
# --------------------------------------------------------------------------- #
VEC_IMPL = """\
import pypto
import torch


@pypto.frontend.jit(runtime_options={"run_mode": 1})
def toy_kernel(x: pypto.Tensor([256, 512], pypto.DT_FP32),
               y: pypto.Tensor([256, 512], pypto.DT_FP32),
               out: pypto.Tensor([256, 512], pypto.DT_FP32)):
    pypto.set_vec_tile_shapes(16, 512)
    for i in pypto.loop(4, name="b_loop"):
        a = pypto.view(x, [64, 512], [i * 64, 0])
        b = pypto.view(y, [64, 512], [i * 64, 0])
        c = pypto.add(a, b)
        pypto.assemble(c, [i * 64, 0], out)


def toy_wrapper(x, y):
    out = torch.empty_like(x)
    toy_kernel(x, y, out)
    return out
"""

VEC_TEST = """\
import torch
from toy_impl import toy_wrapper

ATOL = 1e-3
RTOL = 1e-3


def make_inputs(device):
    x = torch.randn(256, 512, device=device)
    y = torch.randn(256, 512, device=device)
    return (x, y), {}
"""


def test_onchip_memory_rule_never_rejects_what_it_cannot_resolve(hardware):
    # Without annotations and without the test's make_inputs the dtypes are
    # unknown, so nothing can be rejected.
    """Onchip memory rule never rejects what it cannot resolve."""
    unannotated = VEC_IMPL.replace("(16, 512)", "(64, 512)")
    for ann in (
        "x: pypto.Tensor([256, 512], pypto.DT_FP32)",
        "y: pypto.Tensor([256, 512], pypto.DT_FP32)",
        "out: pypto.Tensor([256, 512], pypto.DT_FP32)",
    ):
        unannotated = unannotated.replace(ann, ann.split(":")[0])
    assert onchip_memory.check(unannotated, hw=hardware.limits) == []
    assert onchip_memory.check("this is not python", hw=hardware.limits) == []


def _vec_tc(tmp_path, **kw):
    """Toy TuneConfig over the vec kernel with its own test file."""
    impl, golden, test = write_toy_triple(tmp_path, impl_src=VEC_IMPL)
    test.write_text(VEC_TEST, encoding="utf-8")
    return TuneConfig.from_env(
        impl=impl,
        golden=golden,
        test=test,
        output_dir=tmp_path / "out",
        option_level=kw.pop("option_level", 3),
        heuristic_tiles=False,
        **kw,
    )


def _vec_knobs(tc):
    """Vec knobs of the resolved space of ``tc``."""
    from config_search.tune_task.space.resolved import _get_resolved_space
    from config_search.tune_task.util import _impl_src_for

    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    return {k: v for k, v in resolved.knobs.items() if k.startswith("vec_")}


def test_oom_precheck_rejects_the_overflowing_tile(tmp_path):
    """OOM precheck rejects the overflowing tile."""
    tc = _vec_tc(tmp_path, oom_precheck=True)
    ctx = _feasibility_context_for(tc)
    assert [name for name, _fn in ctx.source_checks] == ["onchip_memory"]
    knobs = _vec_knobs(tc)
    m_key = next(k for k in knobs if k.startswith("vec_m"))
    n_key = next(k for k in knobs if k.startswith("vec_n"))
    found = check_candidate({m_key: 64, n_key: 512}, ctx)
    assert found and found[0][0] == RULE_ONCHIP_MEMORY
    assert "262144 B of UB > 196608 B" in found[0][1]
    assert check_candidate({m_key: 16, n_key: 512}, ctx) == []


# --------------------------------------------------------------------------- #
# Late metrics and early worker kill
# --------------------------------------------------------------------------- #
LATE_WORKER = """\
import json, os, sys, time
out = sys.argv[sys.argv.index("--output") + 1]
print("[config-search step] perf-analyzer t=0.0s", flush=True)
tmp = out + ".tmp"
with open(tmp, "w") as fh:
    json.dump({"is_valid": 1.0, "device_span_us": 123.0, "correctness": True,
               "max_abs_error": 0.0}, fh)
os.replace(tmp, out)
time.sleep(60)   # slow interpreter / runtime teardown
"""


def _late_tc(tmp_path, **kw):
    """TuneConfig whose worker writes its metrics late and then lingers."""
    (tmp_path / "late_worker.py").write_text(LATE_WORKER, encoding="utf-8")
    impl, golden, test = write_toy_triple(tmp_path / "k")
    tc = TuneConfig.from_env(impl=impl, golden=golden, test=test, output_dir=tmp_path / "out", **kw)
    tc.worker_module = "late_worker"
    tc.python_executable = sys.executable
    return tc


def test_metrics_written_before_the_timeout_are_kept(tmp_path):
    """Metrics written before the timeout are kept."""
    tc = _late_tc(tmp_path, accept_late_metrics=True)
    res = run_worker(tmp_path, 2.0, tc)
    assert math.isclose(res["is_valid"], 1.0, rel_tol=0.0, abs_tol=0.0) and math.isclose(
        res["device_span_us"], 123.0, rel_tol=0.0, abs_tol=0.0
    )
    assert "timeout" in res["worker_exit"] and res.get("stage") != "timeout"
    assert classify_attempt({**res, "valid": True}) == LEDGER_OK


def test_without_the_flag_a_late_measurement_is_a_timeout(tmp_path):
    """Without the flag a late measurement is a timeout."""
    res = run_worker(tmp_path, 2.0, _late_tc(tmp_path))
    assert res["stage"] == "timeout"
    assert classify_attempt({**res, "valid": False}) == LEDGER_TIMEOUT


# --------------------------------------------------------------------------- #
# Joint Cube (L0, L1) sampling
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Option level 5: the level-4 space plus failure handling
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Review fixes
# --------------------------------------------------------------------------- #
def test_stale_metrics_from_an_earlier_run_are_ignored(tmp_path):
    """Stale metrics from an earlier run are ignored."""
    (tmp_path / "metrics.json").write_text(json.dumps({"is_valid": 1.0, "device_span_us": 1.0}))
    (tmp_path / "never_writes.py").write_text("import time; time.sleep(60)\n")
    impl, golden, test = write_toy_triple(tmp_path / "k")
    tc = TuneConfig.from_env(
        impl=impl,
        golden=golden,
        test=test,
        output_dir=tmp_path / "out",
        kill_after_metrics_s=0.5,
        accept_late_metrics=True,
    )
    tc.worker_module = "never_writes"
    tc.python_executable = sys.executable
    res = run_worker(tmp_path, 2.0, tc)
    assert res["stage"] == "timeout" and math.isclose(res["is_valid"], 0.0, rel_tol=0.0, abs_tol=0.0)
