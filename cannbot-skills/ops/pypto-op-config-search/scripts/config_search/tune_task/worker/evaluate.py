# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Evaluate one candidate: patch, ``py_compile`` and measure through perf-analyzer."""

from __future__ import annotations

import math
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable
from ... import perf_analyzer_meas
from ...fast_measure import FULL_MEASURE_PREFIXES
from ...ledger import classify_attempt
from ..settings.constants import (
    MEASUREMENT_PROVENANCE_FIELDS,
    MEASUREMENT_SKILL_DEFAULT,
    SUPPORTED_MEASUREMENT_BACKENDS,
)
from ..console.tee import _append_console, _console_log_path
from ..console.worker_logs import _worker_root_cause
from ..settings.tune_config import TuneConfig
from .run import _keep_profile_files, _prune_attempt_build_dirs, materialize_candidate, py_compile_check, run_worker


def _check_measurement_settings(tc: TuneConfig) -> None:
    """Refuse an unsupported measurement backend or skill (no inline parser fallback)."""
    if tc.measurement_backend not in SUPPORTED_MEASUREMENT_BACKENDS:
        raise ValueError(
            f"unsupported measurement_backend {tc.measurement_backend!r}; "
            f"supported: {list(SUPPORTED_MEASUREMENT_BACKENDS)}. Config-level "
            f"search refuses to fall back to an inline parser."
        )
    if tc.measurement_skill != MEASUREMENT_SKILL_DEFAULT:
        raise ValueError(
            f"unsupported measurement_skill {tc.measurement_skill!r}; the agent "
            f"must invoke the {MEASUREMENT_SKILL_DEFAULT!r} skill for timing "
            f"(no inline parser fallback)."
        )


def _py_compile_failure(cfg: dict[str, Any], label: str, err: str, prov: dict[str, Any]) -> dict[str, Any]:
    """Ledger record of a candidate whose impl does not byte-compile."""
    res = {
        "config": cfg,
        "label": label,
        "valid": False,
        "device_span_us": math.inf,
        "aic_span_us": 0.0,
        "aiv_span_us": 0.0,
        "max_abs_error": None,
        "correctness": False,
        "error": f"py_compile: {err[:1000]}",
        "stage": "py_compile",
        **prov,
    }
    res["status"] = classify_attempt(res)
    return res


def _trial_record(cfg: dict[str, Any], label: str, m: dict[str, Any], workdir: Path, tc: TuneConfig) -> dict[str, Any]:
    """Ledger record of a measured candidate, built from the measurement ``m``."""
    valid = float(m.get("is_valid", 0.0)) == 1.0
    span = float(m.get("device_span_us", 0.0))
    objective = span if (valid and span > 0) else math.inf
    wall_time_s = float(m.get("wall_time_s", 0.0))
    estimated_cost_usd = float(m.get("estimated_cost_usd", wall_time_s * tc.npu_cost_usd_per_s))
    trial = {
        "config": cfg,
        "label": label,
        "valid": valid,
        "device_span_us": objective,
        "aic_span_us": float(m.get("aic_span_us", 0.0)),
        "aiv_span_us": float(m.get("aiv_span_us", 0.0)),
        "max_abs_error": m.get("max_abs_error"),
        "correctness": valid,
        "error": m.get("error"),
        "stage": m.get("stage") or "measure",
        "candidate_code_path": str(workdir / tc.spec.impl_file),
        "metrics_path": str(workdir / "metrics.json"),
        "wall_time_s": wall_time_s,
        "estimated_cost_usd": estimated_cost_usd,
    }
    for k in (
        "bubble_log_path",
        "perf_analyzer_metrics",
        "worker_stderr_tail",
        "worker_stdout_tail",
        "worker_exit",
        "worker_returncode",
        "stage_times_s",
        "measurement_path",
        *MEASUREMENT_PROVENANCE_FIELDS,
    ):
        if k in m:
            trial[k] = m[k]
    trial["status"] = classify_attempt(trial)
    return trial


def evaluate_candidate(
    cfg: dict[str, Any],
    label: str,
    timeout_s: float,
    tc: TuneConfig,
    workdir_root: Path | None = None,
    *,
    worker_fn: "Callable[[Path, float, TuneConfig], dict[str, Any]] | None" = None,
    measurement_fn: "Callable[[Path, float, TuneConfig, Callable], dict[str, Any]] | None" = None,
    device_id: int | None = None,
    original_source: bool = False,
) -> dict[str, Any]:
    """Full config-search evaluation: patch -> py_compile -> measure."""
    tc = _tune_config_for_device(tc, device_id)
    _check_measurement_settings(tc)
    prov = perf_analyzer_meas.measurement_provenance()
    spec = tc.spec
    wroot = workdir_root if workdir_root is not None else tc.workdir_root
    workdir = (wroot / label).resolve()
    if workdir.exists():
        shutil.rmtree(workdir)
    # Baseline is the original impl (implicit compiler defaults). Search
    # candidates materialize those options into explicit literals, then patch.
    materialize_candidate(workdir, cfg, tc, patch=not original_source)
    try:
        ok, err = py_compile_check(workdir, spec.impl_file, tc.python_executable)
        if not ok:
            _append_console(_console_log_path(tc), f"----- py_compile {label} -----\n{err}\n")
            return _py_compile_failure(cfg, label, err, prov)
        wf = worker_fn if worker_fn is not None else run_worker
        if measurement_fn is not None:
            m = measurement_fn(workdir, timeout_s, tc, wf)
        else:
            m = _measure_via_perf_analyzer(workdir, timeout_s, tc, wf)
        return _trial_record(cfg, label, m, workdir, tc)
    finally:
        if label.startswith(FULL_MEASURE_PREFIXES):
            _keep_profile_files(workdir)
        if not tc.keep_attempt_output:
            _prune_attempt_build_dirs(workdir)


def _explain_failure(
    base: dict[str, Any], worker_metrics: dict[str, Any], workdir: Path, max_abs_error: Any
) -> None:
    """Fill ``base["error"]`` of an invalid attempt: precision failure text or the worker's root cause."""
    if worker_metrics.get("correctness") is False and not base.get("error"):
        base["error"] = f"precision check failed " f"(max_abs_error={max_abs_error})"
    else:
        cause = _worker_root_cause(workdir)
        if cause and cause not in str(base.get("error") or ""):
            base["error"] = f"{base['error']}: {cause}" if base.get("error") else cause


def _timing_fields(timing: dict[str, Any]) -> dict[str, Any]:
    """Record fields from a parsed perf-analyzer timing."""
    return {
        "device_span_us": float(timing["device_span_us"]),
        "aic_span_us": float(timing["aic_span_us"]),
        "aiv_span_us": float(timing["aiv_span_us"]),
        "bubble_log_path": timing.get("bubble_log_path"),
        "measurement_artifact_path": timing.get("measurement_artifact_path", timing.get("bubble_log_path")),
        "perf_analyzer_metrics": timing.get("perf_analyzer_metrics"),
    }


def _fast_timing_fields(worker_metrics: dict[str, Any], is_valid: bool) -> dict[str, Any]:
    """Record fields of a fast-measure attempt: the framework end-to-end time as DEVICE-SPAN."""
    span = float(worker_metrics.get("device_span_us") or 0.0)
    return {
        "device_span_us": span if (is_valid and span > 0) else math.inf,
        "aic_span_us": 0.0,
        "aiv_span_us": 0.0,
        "measurement_path": "fast_e2e",
    }


def _measure_via_perf_analyzer(
    workdir: Path,
    timeout_s: float,
    tc: TuneConfig,
    worker_fn: "Callable[[Path, float, TuneConfig], dict[str, Any]]",
) -> dict[str, Any]:
    """Default production measurement: worker (correctness) + perf-analyzer (timing)."""
    t0 = time.monotonic()
    worker_metrics = worker_fn(workdir, timeout_s, tc)
    wall_time_s = time.monotonic() - t0
    prov = perf_analyzer_meas.measurement_provenance()
    is_valid = float(worker_metrics.get("is_valid", 0.0)) == 1.0
    max_abs_error = worker_metrics.get("max_abs_error")
    base = {
        "is_valid": 1.0 if is_valid else 0.0,
        "max_abs_error": max_abs_error,
        "correctness": is_valid,
        "error": worker_metrics.get("error"),
        "worker_returncode": worker_metrics.get("worker_returncode"),
        "wall_time_s": float(worker_metrics.get("wall_time_s", wall_time_s)),
        "estimated_cost_usd": float(worker_metrics.get("estimated_cost_usd", wall_time_s * tc.npu_cost_usd_per_s)),
        **prov,
    }
    # The worker's own diagnosis decides the ledger status: classify_attempt
    # reads the stage ("timeout") and the stream tails (OOM text).
    for key in ("stage", "stage_times_s", "worker_stdout_tail", "worker_stderr_tail", "worker_exit"):
        if worker_metrics.get(key):
            base[key] = worker_metrics[key]
    if not is_valid:
        _explain_failure(base, worker_metrics, workdir, max_abs_error)
    if worker_metrics.get("fast_e2e"):
        base.update(_fast_timing_fields(worker_metrics, is_valid))
        return base
    try:
        timing = perf_analyzer_meas.parse_device_span(workdir)
    except FileNotFoundError as exc:
        base.update(
            {
                "device_span_us": math.inf,
                "aic_span_us": 0.0,
                "aiv_span_us": 0.0,
            }
        )
        # When the worker already failed (compile error, timeout, OOM) the
        # missing profile is a consequence: keep the worker's cause.
        if not base.get("error"):
            base["error"] = f"perf-analyzer: {exc}"
        return base
    base.update(_timing_fields(timing))
    return base


def _tune_config_for_device(tc: TuneConfig, device_id: int | None) -> TuneConfig:
    """``tc`` pinned to ``device_id`` (``tc`` itself when nothing changes)."""
    if device_id is None:
        return tc
    dev = int(device_id)
    if int(tc.device_id) == dev and tuple(tc.device_ids) == (dev,):
        return tc
    return replace(tc, device_id=dev, device_ids=(dev,))
