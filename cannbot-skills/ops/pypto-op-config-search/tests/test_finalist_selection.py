# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Finalist remeasurement and promotion."""

from __future__ import annotations


from fake_search import finalist_result, table_evaluator
from helpers import toy_tc
from config_search.tune_task.search.finalist import _remeasure_finalists
from config_search.tune_task.search.jobs import _resolve_evaluator
from config_search.tune_task.task import _measure_baseline, _save_best_impl
from config_search.tune_task.space.resolved import _get_resolved_space
from config_search.tune_task.util import _impl_src_for


CUBE_IMPL = """\
import pypto


@pypto.frontend.jit(runtime_options={"run_mode": 1})
def toy_wrapper(a, b, c, out):
    for bi in pypto.loop(4, name="b_loop", unroll_list=[1]):
        pypto.set_cube_tile_shapes([64, 64], [64, 128], [64, 64])
        x = pypto.matmul(a, b, pypto.DT_FP32)
"""


def _tc(tmp_path, **kw):
    """Toy TuneConfig over the cube kernel (or ``impl_src``)."""
    return toy_tc(tmp_path, kw.pop("impl_src", CUBE_IMPL), **kw)


def test_finalists_are_picked_by_median_not_by_a_lucky_measurement(tmp_path):
    """Finalists are picked by median not by a lucky measurement."""
    tc = _tc(tmp_path, option_level=6)
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    ev, calls = table_evaluator(
        {"t_lucky": [130.0, 140.0], "t_steady": [104.0, 106.0], "t_third": [120.0, 119.0], "original": [200.0, 201.0]}
    )
    r = finalist_result(("t_lucky", 100.0), ("t_steady", 105.0), ("t_third", 118.0), ("t_slow", 300.0))
    fin = _remeasure_finalists(tc, ev, resolved, r, baseline_span=199.0)
    assert fin["delivered_label"] == "t_steady" and fin["delivered_median_us"] == 105.0
    assert [f["label"] for f in fin["finalists"]] == ["original", "t_lucky", "t_steady", "t_third"]
    # round-robin: every finalist once before any is measured a second time
    assert calls[:4] == ["finalist_r0_original", "finalist_r0_t_lucky", "finalist_r0_t_steady", "finalist_r0_t_third"]
    assert len(calls) == 8


def test_original_is_byte_identical_for_baseline_repeats_and_delivery(tmp_path, monkeypatch):
    """An unfaithful patch must never enter the original's median."""
    tc = _tc(tmp_path, option_level=6)
    source = CUBE_IMPL.replace("\n", "\r\n").encode()
    tc.generated_impl_path.write_bytes(source)
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    seen = {}

    def patch(src, cfg, spec):
        return src + "# patched\n"

    def measure(workdir, timeout_s, config, worker):
        seen[workdir.name] = (workdir / config.spec.impl_file).read_bytes()
        return {"is_valid": 1.0, "device_span_us": 100.0}

    monkeypatch.setattr("config_search.tune_task.worker.run.patch_impl_source", patch)
    ev = _resolve_evaluator(None, tc, measurement_fn=measure)
    baseline = _measure_baseline(tc, ev, resolved)
    _remeasure_finalists(tc, ev, resolved, finalist_result(("trial", 100.0)), baseline_span=baseline)
    assert seen["baseline_generated"] == source
    for r in range(tc.finalist_remeasures):
        assert seen[f"finalist_r{r}_original"] == source
        assert seen[f"finalist_r{r}_trial"].endswith(b"# patched\n")
    _save_best_impl(tc, tc.spec.baseline_config, tmp_path)
    assert (tmp_path / "best_impl.py").read_bytes() == source


def test_the_original_wins_when_every_finalist_re_measures_slower(tmp_path):
    """The original wins when every finalist re measures slower."""
    tc = _tc(tmp_path, option_level=6)
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    ev, _calls = table_evaluator({"t_a": [130.0, 131.0], "original": [110.0, 111.0]})
    fin = _remeasure_finalists(tc, ev, resolved, finalist_result(("t_a", 90.0)), baseline_span=112.0)
    assert fin["delivered_label"] == "original"
