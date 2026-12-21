# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fake evaluators and search drivers for NPU-free tests."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Callable

from config_search.tune_task import TuneConfig
from config_search.tune_task.search.optuna.driver import run_optuna
from config_search.tune_task.util import _dump_json


BASELINE_SPAN = 1410.0
NO_DEADLINE = 1e18


def measurement_row(cfg: dict, label: str, span: float, *, aiv_span_us: float = 1.0, **extra: Any) -> dict:
    """A valid synthetic measurement of ``cfg`` with the given device span."""
    row = {
        "config": cfg,
        "label": label,
        "valid": True,
        "device_span_us": span,
        "aic_span_us": 1.0,
        "aiv_span_us": aiv_span_us,
        "max_abs_error": 0.0,
        "correctness": True,
        "error": None,
        "stage": "measure",
    }
    row.update(extra)
    return row


def span_row(cfg: dict, label: str, span: float) -> dict:
    """A measurement that is valid when ``span`` is finite and an OOM failure otherwise."""
    if math.isfinite(span):
        return measurement_row(cfg, label, span)
    return measurement_row(cfg, label, span, valid=False, correctness=False, error="oom")


def timeout_row(cfg: dict, label: str, timeout_s: float) -> dict:
    """A worker-timeout failure row."""
    return {
        "config": cfg,
        "label": label,
        "valid": False,
        "device_span_us": math.inf,
        "error": f"worker timeout {timeout_s}s during: kernel call",
        "stage": "timeout",
    }


def recording_evaluator() -> tuple[Callable[..., dict], list[dict]]:
    """Evaluator that records every config it sees and improves by 1 us per call."""
    calls: list[dict] = []

    def ev(cfg, label, timeout_s, device_id=None):
        """Measure ``cfg`` (recorded in ``calls``)."""
        calls.append(dict(cfg))
        return measurement_row(cfg, label, 1000.0 - len(calls))

    return ev, calls


def fake_evaluator_factory(start: float = 1000.0, step: float = 100.0) -> Callable[..., dict]:
    """Evaluator yielding a strictly decreasing span per call, independent of the config."""
    state = {"n": 0}
    lock = threading.Lock()

    def ev(cfg, label, timeout_s, device_id=None):
        """Measure ``cfg`` with the next span of the sequence."""
        with lock:
            span = start - step * state["n"]
            state["n"] += 1
        return measurement_row(cfg, label, span, aiv_span_us=2.0, npu_device_id=device_id)

    return ev


def table_evaluator(spans_by_label: dict) -> tuple[Callable[..., dict], list[str]]:
    """Evaluator picking the span by label suffix (a list is consumed; None means failure); records labels."""
    calls: list[str] = []

    def ev(cfg, label, timeout_s, device_id=None):
        """Measure ``cfg`` with the span registered for the label's suffix."""
        calls.append(label)
        for key, span in spans_by_label.items():
            if label.endswith(key):
                value = span.pop(0) if isinstance(span, list) else span
                if value is None:
                    return measurement_row(cfg, label, math.inf, valid=False, correctness=False)
                return measurement_row(cfg, label, value)
        raise AssertionError(label)

    return ev, calls


def finalist_result(*trials: tuple[str, float]) -> dict:
    """An Optuna result holding one valid trial per (label, span) pair."""
    return {
        "trials": [
            {"label": lab, "config": {"cube_mL0": i}, "device_span_us": s, "valid": True}
            for i, (lab, s) in enumerate(trials)
        ]
    }


def counting_evaluator() -> tuple[Callable[..., dict], dict]:
    """Evaluator whose call count lives in the returned ``state['n']``."""
    state = {"n": 0}

    def ev(cfg, label, timeout):
        """Measure ``cfg`` (counted in ``state``)."""
        state["n"] += 1
        return measurement_row(cfg, label, 1000.0 - state["n"], aiv_span_us=2.0)

    return ev, state


def constant_evaluator(span: float = 700.0) -> Callable[..., dict]:
    """Evaluator returning the same valid span for every config."""

    def ev(cfg, label, timeout):
        """Measure ``cfg`` at the fixed span."""
        return measurement_row(cfg, label, span, aiv_span_us=2.0)

    return ev


def run_fake_optuna(
    tc: TuneConfig, evaluator: Callable[..., dict], tmp_path: Path, log: str = "optuna.log", **kw: Any
) -> dict:
    """Run ``run_optuna`` with the fake evaluator, no deadline and the shared baseline span."""
    kw.setdefault("baseline_span", BASELINE_SPAN)
    return run_optuna(tc, deadline=NO_DEADLINE, log_path=tmp_path / log, evaluator=evaluator, **kw)


def store_prior_result(tc: TuneConfig, result: dict, *, keep_ledger: bool = False) -> None:
    """Persist ``result`` as the prior optuna_result.json and (by default) drop the search ledger."""
    tc.out_dir.mkdir(parents=True, exist_ok=True)
    _dump_json(result, tc.out_dir / "optuna_result.json")
    ledger = tc.out_dir / "search_ledger.json"
    if ledger.is_file() and not keep_ledger:
        ledger.unlink()
