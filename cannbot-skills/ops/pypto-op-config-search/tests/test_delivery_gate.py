# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The delivery gate: a failed candidate is never delivered, delivery status, fallbacks."""

from __future__ import annotations

import sys

import pytest

from config_search.delivery_test import run_test_file
from fake_search import finalist_result, measurement_row
from helpers import toy_tc
from config_search.report import _DELIVERY_VERDICTS, _ReportData, _comparison_section, _search_phases
from config_search.tune_task.search.finalist import _pick_tested, _remeasure_finalists
from config_search.tune_task.space.resolved import _get_resolved_space
from config_search.tune_task.util import _impl_src_for
from config_search.tune_task.search.finalist import DELIVERY_BLOCKED, _fallback_candidates

CUBE_IMPL = """\
import pypto


@pypto.frontend.jit(runtime_options={"run_mode": 1})
def toy_wrapper(a, b, c, out):
    for bi in pypto.loop(4, name="b_loop", unroll_list=[1]):
        pypto.set_cube_tile_shapes([64, 64], [64, 128], [64, 64])
        x = pypto.matmul(a, b, pypto.DT_FP32)
"""
SPANS = {"t_fast": 100.0, "t_mid": 110.0, "t_slow": 120.0, "t_far": 130.0, "t_farther": 140.0, "t_worse": 260.0}


def _evaluator(spans=None):
    """Evaluator answering by label suffix; the original (and anything unknown) measures 200 us."""
    table = dict(SPANS if spans is None else spans)

    def ev(cfg, label, timeout_s, device_id=None):
        """Measure ``cfg`` with the span registered for the label's suffix."""
        span = next((s for key, s in table.items() if label.endswith(key)), 200.0)
        return measurement_row(cfg, label, span)

    return ev


def _tester(results):
    """Fake delivery test answering by label (missing labels pass), with its call log."""
    calls = []

    def fn(cfg, label, patch):
        """Record the call and answer for ``label``."""
        calls.append(label)
        return {"label": label, "passed": results.get(label, True)}

    return fn, calls


def _fin(tmp_path, results, labels=("t_fast", "t_mid", "t_slow"), **tc_kw):
    """Re-measure and test the finalists of a toy result holding ``labels``."""
    tc = toy_tc(tmp_path, CUBE_IMPL, option_level="full", **tc_kw)
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    fn, calls = _tester(results)
    result = finalist_result(*((lab, SPANS[lab]) for lab in labels))
    fin = _remeasure_finalists(tc, _evaluator(), resolved, result, baseline_span=200.0, delivery_test_fn=fn)
    return fin, calls


# --------------------------------------------------------------------------- a failed candidate is never delivered
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("", None),
        ("def test_skip(): pytest.skip()", None),
        ("@pytest.mark.skip\ndef test_skip(): pass", None),
        ("def test_pass(): pass", True),
        ("def test_skip(): pytest.skip()\ndef test_pass(): pass", True),
        ("def test_pass(): pass\ndef test_fail(): assert False", False),
        ("if __name__ == '__main__': print('ok')", True),
        ("if __name__ == '__main__': print('PRECISION_FAIL')", False),
    ],
)
def test_delivery_requires_a_passing_pytest_call(tmp_path, body, expected):
    """Use a real subprocess for both the pytest and script runners."""
    test = tmp_path / "test_op.py"
    test.write_text("import pytest\n" + body + "\n", encoding="utf-8")
    result = run_test_file(tmp_path, test.name, python=sys.executable, device_id=0)
    assert result["passed"] is expected, result
    if expected is None:
        assert result["error"] == "no passing pytest calls"


def test_pick_tested_keeps_the_original_when_the_original_fails_too():
    """The reviewer's case: the candidate fails (wrong output), the original fails (out of memory)."""
    order = [{"label": "t_fast", "config": {"k": 1}}, {"label": "original", "config": {}}]
    fn, calls = _tester({"t_fast": False, "original": False})
    checks = []
    entry, status = _pick_tested(order, fn, checks)
    assert entry["label"] == "original" and status == DELIVERY_BLOCKED
    assert calls == ["t_fast", "original"] and len(checks) == 2


def test_a_failed_finalist_is_not_delivered_when_the_original_fails_too(tmp_path):
    """Through the finalist step: the delivered kernel is the original and the status says blocked."""
    fin, calls = _fin(tmp_path, {"t_fast": False, "original": False})
    assert fin["delivered_label"] == "original" and fin["delivery_status"] == "blocked"
    assert calls == ["t_fast", "original"]


def test_statuses_of_the_ordinary_outcomes(tmp_path):
    """Passed, unverified (the test could not judge) and original (the original is the fastest)."""
    fin, _calls = _fin(tmp_path / "a", {})
    assert (fin["delivered_label"], fin["delivery_status"]) == ("t_fast", "passed")
    fin, calls = _fin(tmp_path / "b", {"t_fast": None})
    assert (fin["delivered_label"], fin["delivery_status"]) == ("t_fast", "unverified") and calls == ["t_fast"]
    fin, calls = _fin(tmp_path / "c", {}, labels=("t_worse",))
    assert (fin["delivered_label"], fin["delivery_status"]) == ("original", "original") and calls == []


def test_the_test_can_be_off(tmp_path):
    """Without a delivery test the status is not_tested."""
    tc = toy_tc(tmp_path, CUBE_IMPL, option_level="full")
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    fin = _remeasure_finalists(tc, _evaluator(), resolved, finalist_result(("t_fast", 100.0)), baseline_span=200.0)
    assert (fin["delivered_label"], fin["delivery_status"]) == ("t_fast", "not_tested")


# --------------------------------------------------------------------------- fallbacks
ALL_FAIL = {"t_fast": False, "t_mid": False, "t_slow": False}


def test_a_fallback_is_delivered_when_every_finalist_fails(tmp_path):
    """Three finalists fail, the original passes: the next candidate away from them is tested and delivered."""
    labels = ("t_fast", "t_mid", "t_slow", "t_far", "t_farther")
    fin, calls = _fin(tmp_path, ALL_FAIL, labels=labels)
    assert (fin["delivered_label"], fin["delivery_status"]) == ("t_far", "passed")
    assert calls == ["t_fast", "original", "t_mid", "t_slow", "t_far"]
    row = next(f for f in fin["finalists"] if f["label"] == "t_far")
    assert row["fallback"] is True and len(row["spans"]) == 3  # the search sample and two re-measurements
    assert fin["delivered_median_us"] == 130.0


def test_a_failing_fallback_gives_way_to_the_next_one(tmp_path):
    """A fallback that fails its test is skipped; the next one is tried."""
    labels = ("t_fast", "t_mid", "t_slow", "t_far", "t_farther")
    fin, calls = _fin(tmp_path, {**ALL_FAIL, "t_far": False}, labels=labels)
    assert (fin["delivered_label"], fin["delivery_status"]) == ("t_farther", "passed")
    assert calls[-2:] == ["t_far", "t_farther"]


def test_fallbacks_stop_at_the_original_speed_and_can_be_off(tmp_path):
    """A candidate slower than the original is no fallback; ``delivery_fallbacks=0`` turns them off."""
    fin, calls = _fin(tmp_path / "a", ALL_FAIL, labels=("t_fast", "t_mid", "t_slow", "t_worse"))
    assert (fin["delivered_label"], fin["delivery_status"]) == ("original", "original")
    assert "t_worse" not in calls
    labels = ("t_fast", "t_mid", "t_slow", "t_far")
    fin, calls = _fin(tmp_path / "b", ALL_FAIL, labels=labels, delivery_fallbacks=0)
    assert fin["delivered_label"] == "original" and "t_far" not in calls


def test_fallbacks_keep_away_from_the_failed_candidates():
    """A fallback differs from every failed candidate in three knobs or more."""
    failed = {"a": 1, "b": 1, "c": 1, "d": 1}
    near = {"a": 1, "b": 1, "c": 2, "d": 2}
    far = {"a": 2, "b": 2, "c": 2, "d": 1}
    trials = [
        {"label": lab, "config": cfg, "device_span_us": span, "valid": True}
        for lab, cfg, span in (("t_failed", failed, 100.0), ("t_near", near, 110.0), ("t_far", far, 120.0))
    ]
    entries = [{"label": "original", "config": {}}, {"label": "t_failed", "config": failed}]

    class Settings:
        """The one setting the candidate list reads."""

        delivery_fallbacks = 4

    picked = _fallback_candidates(Settings(), {"trials": trials}, entries, 200.0)
    assert [e["label"] for e in picked] == ["t_far"]


def test_cli_and_defaults_of_the_fallbacks(tmp_path):
    """Default 4 at the full search, 0 below it, and the CLI flag."""
    from helpers import parse_tune_args

    assert toy_tc(tmp_path / "a", CUBE_IMPL, option_level="full").delivery_fallbacks == 4
    assert toy_tc(tmp_path / "b", CUBE_IMPL, option_level=5).delivery_fallbacks == 0
    assert parse_tune_args("--delivery-fallbacks", "2").delivery_fallbacks == 2
    assert parse_tune_args().delivery_fallbacks is None


# --------------------------------------------------------------------------- report
def test_the_report_row_names_an_unverified_delivery():
    """The delivered row of the report carries the delivery status."""
    assert "could not judge" in _DELIVERY_VERDICTS.get("unverified", "")
    assert "original kept" in _DELIVERY_VERDICTS.get("blocked", "")


def test_torch_comparisons_require_a_measured_reference(tmp_path):
    """Check generated, optional skill, optimizer and delivered rows together."""
    result = {
        "method": "optuna", "best": {"device_span_us": 50.0},
        "candidates_evaluated": 1, "early_stop_reason": None,
        "finalist": {"delivered_label": "t_fast", "delivered_median_us": 80.0},
    }
    data = _ReportData(toy_tc(tmp_path, CUBE_IMPL), result, 200.0)
    data.sk_us = 100.0
    for reference in (data.t_us, -1.0, float("nan"), float("inf")):
        data.t_us = reference
        rows = _comparison_section(data)[3:7]
        assert all("| N/A |" in row for row in rows)
        assert [row.split("|")[6].strip() for row in rows] == ["1.000×", "2.000×", "4.000×", "2.500×"]
    data.t_us = 400.0
    assert "| 5.000× | 2.500× |" in _comparison_section(data)[6]


def test_the_report_names_the_phases_that_ran(tmp_path):
    """The overview lists guided moves and refinement only when the settings switch them on."""
    full = toy_tc(tmp_path / "a", CUBE_IMPL, option_level="full")
    assert _search_phases(full) == "warmup, guided configuration moves, Optuna TPE, refinement"
    plain = toy_tc(tmp_path / "b", CUBE_IMPL, option_level=1)
    assert _search_phases(plain) == "warmup, Optuna TPE"
