# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Late retries of tile moves, more rounds for noisy finalists (CPU only)."""

from __future__ import annotations

from dataclasses import replace

from fake_search import measurement_row, span_row, timeout_row
from helpers import toy_tc
from impl_sources import ROW_IMPL
from config_search.tune_task import run_task
from config_search.tune_task.search.finalist import _remeasure_finalists, FINALIST_NOISY_CV
from config_search.tune_task.space.resolved import _get_resolved_space
from config_search.tune_task.util import _impl_src_for


def _tc(tmp_path, **kw):
    """Toy TuneConfig over the row kernel."""
    return toy_tc(tmp_path, ROW_IMPL, **kw)


def test_run_task_retries_a_timed_out_tile_pair_at_twice_the_timeout(tmp_path):
    """A timed-out tile pair is retried once during refinement and becomes the best."""
    source = ROW_IMPL.replace("X_TILE = 64", "X_TILE = 64\nY_TILE = 2")
    source = source.replace("set_vec_tile_shapes(1, X_TILE)", "set_vec_tile_shapes(Y_TILE, X_TILE)")
    tc = toy_tc(tmp_path, source, option_level="full", budget=120, finalist_top_k=0)
    change = {"tile_const@0": 128, "tile_const@1": 4}
    retries = []

    def ev(cfg, label, timeout_s, device_id=None):
        """Only the winning pair needs longer than the normal worker timeout."""
        if not all(cfg.get(key) == value for key, value in change.items()):
            return span_row(cfg, label, 1000.0)
        if timeout_s < 500:
            return timeout_row(cfg, label, timeout_s)
        retries.append((label, timeout_s))
        return span_row(cfg, label, 300.0)

    r = run_task(tc, evaluator=ev)["optuna"]
    late = r["refine"]["late"][0]
    assert late["why"] == "timeout" and late["change"] == change
    assert late["outcome"] == "ok" and late["new_best"]
    assert retries == [(late["label"], 2 * tc.worker_timeout_s)]
    assert r["best"]["device_span_us"] == 300.0


# --------------------------------------------------------------------------- noisy finalists
def _ev_rounds(table):
    """Evaluator serving the finalist re-measure rounds from ``table``."""
    def ev(cfg, label, timeout_s, device_id=None):
        """Fake evaluator returning a synthetic measurement row for ``cfg``."""
        _f, rnd, name = label.split("_", 2)  # finalist_r{round}_{label}
        span = table[name][int(rnd[1:])]
        return measurement_row(cfg, label, span)

    return ev


def _fin(tc, table):
    """Re-measure the finalists of a toy result."""
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    r = {
        "trials": [
            {"label": lab, "config": {"vec_nbuffer": i + 1}, "device_span_us": s, "valid": True}
            for i, (lab, s) in enumerate((("t_fast", 100.0), ("t_mid", 110.0), ("t_slow", 120.0)))
        ]
    }
    return _remeasure_finalists(tc, _ev_rounds(table), resolved, r, baseline_span=200.0)


def test_noisy_finalists_get_more_rounds_before_the_median_decides(tmp_path):
    """Noisy finalists get more rounds before the median decides."""
    tc = _tc(tmp_path, option_level="full", delivery_test=False)
    assert tc.finalist_noisy_extra == 2 and tc.finalist_remeasures == 2
    table = {
        "t_fast": [150.0, 150.0, 100.0, 100.0],
        "t_mid": [111.0, 112.0, 111.0, 110.0],
        "t_slow": [120.0] * 4,
        "original": [200.0] * 4,
    }
    fin = _fin(tc, table)
    assert fin["extra_rounds"] == 2 and fin["noise_cv"] >= FINALIST_NOISY_CV
    assert all(len(f["spans"]) == 5 for f in fin["finalists"])
    assert fin["delivered_label"] == "t_fast"  # 100 / 150 / 150 / 100 / 100: median 100
    off = _fin(replace(tc, finalist_noisy_extra=0), table)
    assert off["extra_rounds"] == 0 and off["delivered_label"] == "t_mid"


# --------------------------------------------------------------------------- settings
