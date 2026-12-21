# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Finalist re-measurement and the delivery test."""

from __future__ import annotations

import math
import os
import shutil
import statistics
from typing import Any, Callable
from ...delivery_test import run_test_file_retrying
from ...search_space import ResolvedSpace
from ..console.worker_logs import _isolate_worker_env
from ..settings.tune_config import TuneConfig
from ..worker.run import _prune_attempt_build_dirs, materialize_candidate
from ..space.prechecks import _candidate_config, _cfg_key
from ..bookkeeping import _worker_timeout
from .jobs import _eval_error_result, _invoke_evaluator


# --------------------------------------------------------------------------- #
# Best-impl + report wiring.
# --------------------------------------------------------------------------- #
DeliveryTestFn = Callable[[dict[str, Any], str, bool], dict[str, Any]]


def _delivery_test_candidate(tc: TuneConfig, cfg: dict[str, Any], label: str, patch: bool = True) -> dict[str, Any]:
    """Run the op's own test file on one finalist (config_search.delivery_test)."""
    workdir = (tc.workdir_root / f"delivery_test_{label}").resolve()
    if workdir.exists():
        shutil.rmtree(workdir)
    materialize_candidate(workdir, cfg, tc, patch=patch)
    env = os.environ.copy()
    _isolate_worker_env(env, workdir)
    res = run_test_file_retrying(
        workdir, tc.spec.test_file, python=tc.python_executable, device_id=tc.device_id, env=env
    )
    res["label"] = label
    if not tc.keep_attempt_output:
        _prune_attempt_build_dirs(workdir)
    return res


# Delivery status of the finalist step (``finalist.delivery_status`` in the result JSON).
DELIVERY_PASSED = "passed"  # the delivered finalist passed the op's own test
DELIVERY_UNVERIFIED = "unverified"  # the test could not judge (not runnable, or the device stayed busy)
DELIVERY_ORIGINAL = "original"  # the original is delivered: fastest, or every faster finalist failed
DELIVERY_BLOCKED = "blocked"  # a finalist failed and the original did not pass either; original kept
DELIVERY_NOT_TESTED = "not_tested"  # the delivery test is off

# A fallback candidate must differ from every candidate that failed the delivery test in at
# least this many knobs: the refinement's neighbours of a failed candidate (one or two knobs
# away) tend to fail the same way (three near-identical finalists, one out-of-memory error).
DELIVERY_FALLBACK_MIN_DIFF = 3


def _pick_tested(
    order: list[dict[str, Any]], test_fn: DeliveryTestFn, checks: list[dict[str, Any]]
) -> tuple[dict[str, Any], str]:
    """The first finalist (by median) whose delivery test passes, with the delivery status.

    A finalist whose test failed is never delivered. A test that cannot judge (``passed``
    None) keeps the pick and marks it :data:`DELIVERY_UNVERIFIED`. After the first failure
    the original kernel is tested once: when it does not pass either, the test cannot judge
    here, no candidate is verified, and the original is kept (:data:`DELIVERY_BLOCKED`).
    """
    orig = next((e for e in order if e["label"] == "original"), None)
    if orig is None:
        raise ValueError("the finalist order has no original entry")
    orig_tested = False
    for e in order:
        if e["label"] == "original":
            break
        r = test_fn(e["config"], e["label"], True)
        checks.append(r)
        if r.get("passed") is True:
            return e, DELIVERY_PASSED
        if r.get("passed") is None:
            return e, DELIVERY_UNVERIFIED
        if not orig_tested:
            orig_tested = True
            ro = test_fn(orig["config"], "original", False)
            checks.append(ro)
            if ro.get("passed") is not True:
                return orig, DELIVERY_BLOCKED
    return orig, DELIVERY_ORIGINAL


def _knob_diff(a: dict[str, Any], b: dict[str, Any]) -> int:
    """The number of knobs whose value differs between two configs."""
    return sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k))


def _fallback_candidates(
    tc: TuneConfig, optuna_r: dict[str, Any], entries: list[dict[str, Any]], limit_us: float
) -> list[dict[str, Any]]:
    """Up to ``delivery_fallbacks`` further candidates, best first, away from the failed finalists.

    Each is faster than ``limit_us`` (the original's median) in the search and differs from
    every finalist, and from the fallbacks chosen before it, in at least
    :data:`DELIVERY_FALLBACK_MIN_DIFF` knobs.
    """
    taken = [e["config"] for e in entries if e["label"] != "original"]
    out: list[dict[str, Any]] = []
    trials = list(optuna_r.get("trials") or [])
    for t in _select_top_k(trials, k=len(trials)) if trials else []:
        cfg = t.get("config") or {}
        if len(out) >= int(getattr(tc, "delivery_fallbacks", 0) or 0):
            break
        if float(t["device_span_us"]) >= limit_us:
            break
        need = min(DELIVERY_FALLBACK_MIN_DIFF, max(1, len(cfg)))
        if any(_knob_diff(cfg, other) < need for other in taken):
            continue
        taken.append(cfg)
        out.append({"label": t["label"], "config": cfg, "spans": [float(t["device_span_us"])], "fallback": True})
    return out


def _pick_fallback(
    tc: TuneConfig, ev: Any, search: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]],
    test_fn: DeliveryTestFn, logs: tuple[list[str], list[dict[str, Any]]],
) -> dict[str, Any] | None:
    """A further candidate that is faster than the original by median and passes the delivery test.

    Used when every finalist failed its test and the original passed. ``search`` is
    ``(optuna result, finalist entries, original entry)``; ``logs`` is ``(errors, checks)``.
    Each fallback is re-measured like a finalist, then tested; the first pass is delivered.
    """
    optuna_r, entries, orig = search
    errors, checks = logs
    for e in _fallback_candidates(tc, optuna_r, entries, orig["median"]):
        for r in range(int(tc.finalist_remeasures)):
            _finalist_round(tc, ev, [e], errors, r)
        e["median"] = statistics.median(e["spans"])
        entries.append(e)
        if len(e["spans"]) < 2 or e["median"] >= orig["median"]:
            continue
        res = test_fn(e["config"], e["label"], True)
        checks.append(res)
        if res.get("passed") is True:
            return e
    return None


# If any finalist (including the original) reaches this coefficient of
# variation, repeat all finalists to keep the sample counts comparable.
FINALIST_NOISY_CV = 0.05


def _finalist_noise(entries: list[dict[str, Any]]) -> float:
    """The largest coefficient of variation among entries with two or more samples."""
    cvs = []
    for e in entries:
        xs = e.get("spans") or []
        if len(xs) >= 2:
            m = statistics.mean(xs)
            cvs.append(statistics.stdev(xs) / m if m > 0 else 0.0)
    return max(cvs) if cvs else 0.0


def _select_top_k(trials: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Return the top ``k`` valid trials by ascending ``device_span_us``."""
    valid = [t for t in trials if t.get("valid") and math.isfinite(float(t.get("device_span_us", math.inf)))]
    valid.sort(key=lambda t: float(t["device_span_us"]))
    return valid[:k]


def _top_finalists(tc: TuneConfig, optuna_r: dict[str, Any]) -> list[dict[str, Any]]:
    """The ``finalist_top_k`` best trials with distinct configs."""
    top = []
    seen: set[str] = set()
    for t in _select_top_k(list(optuna_r.get("trials") or []), k=10 * int(tc.finalist_top_k)):
        key = _cfg_key(t.get("config") or {})
        if key in seen:
            continue
        seen.add(key)
        top.append(t)
        if len(top) == int(tc.finalist_top_k):
            break
    return top


def _finalist_round(
    tc: TuneConfig, ev: Any, entries: list[dict[str, Any]], errors: list[str], r: int
) -> None:
    """Re-measure every entry once (round ``r``), adding valid spans and recording failures."""
    for e in entries:
        label = f"finalist_r{r}_{e['label']}"
        try:
            res = _invoke_evaluator(
                ev, e["config"], label, _worker_timeout(tc, tc.worker_timeout_s), tc.device_id,
                original_source=e.get("original_source", False),
            )
        except Exception as exc:  # one failed re-measure is not fatal
            res = _eval_error_result(e["config"], label, exc)
        span = res.get("device_span_us")
        if res.get("valid") and span is not None and math.isfinite(float(span)):
            e["spans"].append(float(span))
        else:
            errors.append(f"{label}: {str(res.get('error'))[:200]}")


def _noisy_extra_rounds(tc: TuneConfig, noise: float) -> int:
    """Extra re-measure rounds owed to a noisy sample (0 when the noise is below the threshold)."""
    if noise < FINALIST_NOISY_CV:
        return 0
    return int(getattr(tc, "finalist_noisy_extra", 0) or 0)


def _finalist_row(e: dict[str, Any]) -> dict[str, Any]:
    """One finalist of the result JSON; a delivery fallback is marked."""
    row = {"label": e["label"], "spans": e["spans"], "median_us": e["median"]}
    if e.get("fallback"):
        row["fallback"] = True
    return row


def _finalist_record(
    tc: TuneConfig, entries: list[dict[str, Any]], best: dict[str, Any], info: dict[str, Any]
) -> dict[str, Any]:
    """The ``finalist`` entry of the result JSON (``info``: noise_cv, extra_rounds, errors, checks, status)."""
    return {
        "top_k": int(tc.finalist_top_k),
        "remeasures": int(tc.finalist_remeasures),
        "noise_cv": info["noise_cv"],
        "extra_rounds": info["extra_rounds"],
        "finalists": [_finalist_row(e) for e in entries],
        "errors": info["errors"],
        "delivery_tests": info["checks"],
        "delivery_status": info["status"],
        "delivered_label": best["label"] if math.isfinite(best["median"]) else None,
        "delivered_median_us": best["median"],
        "delivered_config": best["config"],
    }


def _finalist_rank(e: dict[str, Any]) -> tuple[float, bool]:
    """Sort key: lowest median first, an entry with only its search sample after equals."""
    return (e["median"], len(e["spans"]) == 1)


def _remeasure_finalists(
    tc: TuneConfig,
    ev: Any,
    resolved: ResolvedSpace,
    optuna_r: dict[str, Any],
    baseline_span: float,
    delivery_test_fn: DeliveryTestFn | None = None,
) -> dict[str, Any]:
    """Re-measure the top-k valid candidates and the original kernel; pick by median.

    Selecting the minimum of many noisy measurements can favor a lucky
    sample. Re-measure each finalist and the unpatched original in round-robin
    order to spread drift across entries. Rank by the median of the initial
    sample and the valid repeats, keeping the original as a fallback.
    When any entry's samples vary by :data:`FINALIST_NOISY_CV` or more,
    ``finalist_noisy_extra`` more rounds follow. A finalist that fails the delivery
    test is never delivered; when all of them fail and the original passes, up to
    ``delivery_fallbacks`` further candidates are re-measured and tested.
    Runs after the search; does not use ``--budget``.
    """
    top = _top_finalists(tc, optuna_r)
    original = _candidate_config(tc.spec, resolved, {})
    entries = [{"label": "original", "original_source": True, "config": original, "spans": [float(baseline_span)]}]
    entries += [{"label": t["label"], "config": t["config"], "spans": [float(t["device_span_us"])]} for t in top]
    errors: list[str] = []
    rounds = int(tc.finalist_remeasures)
    for r in range(rounds):
        _finalist_round(tc, ev, entries, errors, r)
    # Noisy samples get more rounds before the median decides.
    noise = _finalist_noise(entries)
    extra = _noisy_extra_rounds(tc, noise)
    for r in range(rounds, rounds + extra):
        _finalist_round(tc, ev, entries, errors, r)
    for e in entries:
        e["median"] = statistics.median(e["spans"]) if e["spans"] else math.inf
    # A finalist whose every re-measurement failed has only its (selected,
    # optimistic) search measurement: not eligible. The original always is.
    eligible = [e for e in entries if e["label"] == "original" or len(e["spans"]) >= 2]
    best = min(eligible, key=_finalist_rank)
    # The op's own test file decides between finalists of similar speed.
    checks: list[dict[str, Any]] = []
    status = DELIVERY_NOT_TESTED
    if delivery_test_fn is not None and math.isfinite(best["median"]):
        best, status = _deliver_tested(tc, ev, (optuna_r, entries, eligible), delivery_test_fn, (errors, checks))
    info = {"noise_cv": noise, "extra_rounds": extra, "errors": errors, "checks": checks, "status": status}
    return _finalist_record(tc, entries, best, info)


def _deliver_tested(
    tc: TuneConfig, ev: Any, search: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]],
    test_fn: DeliveryTestFn, logs: tuple[list[str], list[dict[str, Any]]],
) -> tuple[dict[str, Any], str]:
    """The entry to deliver after the delivery tests, with the delivery status.

    ``search`` is ``(optuna result, all finalist entries, eligible entries)``; ``logs`` is
    ``(errors, checks)``. When every faster finalist failed and the original passed, further
    candidates away from the failed ones are tried (:func:`_pick_fallback`).
    """
    optuna_r, entries, eligible = search
    best, status = _pick_tested(sorted(eligible, key=_finalist_rank), test_fn, logs[1])
    if status == DELIVERY_ORIGINAL and logs[1]:
        fallback = _pick_fallback(tc, ev, (optuna_r, entries, best), test_fn, logs)
        if fallback is not None:
            return fallback, DELIVERY_PASSED
    return best, status
