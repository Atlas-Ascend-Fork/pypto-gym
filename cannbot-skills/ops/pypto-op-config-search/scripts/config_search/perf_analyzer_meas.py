# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""perf-analyzer measurement backend for the config-level search.

This module routes search candidate timing through the **same** DEVICE-SPAN
measurement path that the ``pypto-op-perf-tune`` / ``perf-analyzer`` skill uses:
parsing ``bubble_analysis.log`` with the perf-analyzer's committed
``analyze_perf.py`` script, reusing its :func:`parse_bubble_analysis` and
:func:`calculate_performance_metrics` functions to derive:

* ``device_span_us``  -- ``max_work_time`` over all cores (the perf-analyzer's
  "算子实际执行时间" / operator actual execution time),
* ``aic_span_us``     -- max AIC core total work time,
* ``aiv_span_us``     -- max AIV core total work time.

We deliberately **load and call** the perf-analyzer script's functions via
:mod:`importlib` rather than duplicating the DEVICE-SPAN formula, so the
config-level search stays in lock-step with the PyPTO perf optimizer's timing
definition. Config-level search MUST NOT re-implement the inline parser.

The script is located via (in priority order):

1. ``PYPTO_PERF_ANALYZER_SCRIPT`` env var (absolute path to ``analyze_perf.py``).
2. ``<repo_root>/cannbot-skills/ops/pypto-op-perf-tune/perf-analyzer/scripts/analyze_perf.py``
   (the committed skill script -- the same file ``perf-analyzer/SKILL.md`` tells
   the perf optimizer to invoke).

This module reuses the pypto-gym in-repo perf-analyzer skill script. It does
NOT copy a second perf-analyzer implementation.
"""

from __future__ import annotations

__all__ = [
    "MEASUREMENT_SKILL",
    "MEASUREMENT_BACKEND",
    "MEASUREMENT_CONTRACT",
    "MEASUREMENT_OBJECTIVE",
    "MEASUREMENT_ENTRYPOINT_FN",
    "perf_analyzer_script_path",
    "load_perf_analyzer_module",
    "measurement_provenance",
    "parse_device_span",
]

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from .paths import perf_analyzer_script

# --------------------------------------------------------------------------- #
# Provenance -- recorded into every result JSON so the measurement path is
# auditable and provably routed through the perf-analyzer skill.
# --------------------------------------------------------------------------- #
MEASUREMENT_SKILL = "perf-analyzer"
MEASUREMENT_BACKEND = "pypto-op-perf-tune/perf-analyzer"
MEASUREMENT_CONTRACT = "DEVICE-SPAN"
MEASUREMENT_OBJECTIVE = "device_span_us"
MEASUREMENT_ENTRYPOINT_FN = "calculate_performance_metrics"

_DEFAULT_SCRIPT = perf_analyzer_script()

_PA_MODULE_CACHE: dict[str, Any] = {}


def perf_analyzer_script_path() -> Path:
    """Resolve the perf-analyzer ``analyze_perf.py`` script path."""
    env = os.environ.get("PYPTO_PERF_ANALYZER_SCRIPT")
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise FileNotFoundError(
            f"PYPTO_PERF_ANALYZER_SCRIPT={env!r} is not a file; cannot route "
            f"search timing through pypto-op-perf-tune / perf-analyzer."
        )
    if _DEFAULT_SCRIPT.is_file():
        return _DEFAULT_SCRIPT
    raise FileNotFoundError(
        f"perf-analyzer script not found (default={_DEFAULT_SCRIPT}). Set "
        f"PYPTO_PERF_ANALYZER_SCRIPT to analyze_perf.py. Cannot route "
        f"search timing through pypto-op-perf-tune / perf-analyzer."
    )


def load_perf_analyzer_module():
    """Load ``analyze_perf.py`` as an importable module (cached)."""
    script = perf_analyzer_script_path()
    key = str(script)
    cached = _PA_MODULE_CACHE.get(key)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("pypto_perf_analyzer", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load perf-analyzer module from {script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pypto_perf_analyzer"] = mod
    spec.loader.exec_module(mod)
    _PA_MODULE_CACHE[key] = mod
    return mod


def measurement_provenance() -> dict[str, str]:
    """Provenance dict persisted into every result JSON."""
    try:
        script = str(perf_analyzer_script_path())
    except FileNotFoundError as exc:
        script = f"<unresolved: {exc}>"
    return {
        "measurement_skill": MEASUREMENT_SKILL,
        "measurement_backend": MEASUREMENT_BACKEND,
        "measurement_contract": MEASUREMENT_CONTRACT,
        "measurement_objective": MEASUREMENT_OBJECTIVE,
        "measurement_entrypoint": f"{script}::{MEASUREMENT_ENTRYPOINT_FN}",
    }


def parse_device_span(output_dir: str | Path) -> dict[str, Any]:
    """Parse ``bubble_analysis.log`` under ``output_dir`` via the perf-analyzer."""
    mod = load_perf_analyzer_module()
    log_path = mod.find_bubble_analysis_log(str(output_dir))
    if log_path is None:
        raise FileNotFoundError(
            f"bubble_analysis.log not found under {output_dir}; cannot run the "
            f"perf-analyzer DEVICE-SPAN measurement. The worker must run the "
            f"kernel with debug_options={{'runtime_debug_mode': 1}} first "
            f"(same path as pypto-op-perf-tune step 2)."
        )
    cores = mod.parse_bubble_analysis(log_path)
    metrics = mod.calculate_performance_metrics(cores)
    aic_works = [c.total_work_time for c in cores if c.core_name.startswith("AIC")]
    aiv_works = [c.total_work_time for c in cores if c.core_name.startswith("AIV")]
    device_span = float(metrics["max_work_time"])
    aic_span = float(max(aic_works)) if aic_works else 0.0
    aiv_span = float(max(aiv_works)) if aiv_works else 0.0
    result: dict[str, Any] = {
        "device_span_us": device_span,
        "aic_span_us": aic_span,
        "aiv_span_us": aiv_span,
        "bubble_log_path": log_path,
        "measurement_artifact_path": log_path,
        "perf_analyzer_metrics": {
            "avg_core_utilization": metrics["avg_core_utilization"],
            "avg_bubble_rate": metrics["avg_bubble_rate"],
            "load_balance": metrics["load_balance"],
            "num_cores": len(cores),
        },
    }
    result.update(measurement_provenance())
    return result
