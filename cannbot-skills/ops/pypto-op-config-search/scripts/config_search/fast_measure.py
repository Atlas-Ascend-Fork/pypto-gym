# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fast measure: time search candidates from the framework end-to-end line, without swimlane files.

Enabling ``--fast-measure`` (or ``PYPTO_OP_CONFIG_SEARCH_FAST_MEASURE``) uses a PyPTO build that
honours ``PYPTO_DUMP_E2E_TIME`` and ``PYPTO_SKIP_PROGRAM_JSON`` (``--fast-pypto DIR`` puts that
build first on the worker ``PYTHONPATH``). The worker then prints ``AICore End-to-End Time: <us>``
and writes no ``program.json``, profile JSON, swimlane or ``bubble_analysis.log``; that line matches
the perf-analyzer DEVICE-SPAN.

Finalist re-measurements never use it: the delivered kernel is still timed by perf-analyzer on the
installed PyPTO.
"""

from __future__ import annotations

__all__ = [
    "ENV_FLAG",
    "ENV_PYPTO",
    "FULL_MEASURE_PREFIXES",
    "WORKER_E2E_ENV",
    "WORKER_SKIP_JSON_ENV",
    "apply_fast_e2e",
    "apply_fast_measure",
    "check_fast_pypto",
    "fast_measure_enabled",
    "parse_e2e_us",
    "uses_fast_measure",
]

import os
import re
from pathlib import Path
from typing import Any, Mapping

ENV_FLAG = "PYPTO_OP_CONFIG_SEARCH_FAST_MEASURE"
ENV_PYPTO = "PYPTO_OP_CONFIG_SEARCH_FAST_PYPTO"
WORKER_E2E_ENV = "PYPTO_DUMP_E2E_TIME"
WORKER_SKIP_JSON_ENV = "PYPTO_SKIP_PROGRAM_JSON"
# Attempt labels that keep the full perf-analyzer measurement.
FULL_MEASURE_PREFIXES = ("finalist_",)
_TRUE_WORDS = ("1", "true", "yes", "on")
_E2E_RE = re.compile(r"AICore End-to-End Time:\s*([0-9]+(?:\.[0-9]+)?)")


def fast_measure_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when the fast-measure switch is enabled in ``environ``."""
    env = os.environ if environ is None else environ
    return str(env.get(ENV_FLAG, "")).strip().lower() in _TRUE_WORDS


def uses_fast_measure(label: str, environ: Mapping[str, str] | None = None) -> bool:
    """Return True when attempt ``label`` uses the fast path (finalists never do)."""
    return fast_measure_enabled(environ) and not str(label).startswith(FULL_MEASURE_PREFIXES)


def check_fast_pypto(path: str | None) -> str | None:
    """Return an error string if ``path`` cannot serve as the fast PyPTO build, else None."""
    if not path:
        return None
    if not (Path(path) / "pypto" / "__init__.py").is_file():
        return f"--fast-pypto {path}: no pypto package there"
    return None


def apply_fast_measure(env: dict[str, str]) -> dict[str, str]:
    """Add fast-measure settings to worker environment ``env`` and return what was set."""
    applied = {WORKER_E2E_ENV: "1", WORKER_SKIP_JSON_ENV: "1"}
    pypto_dir = env.get(ENV_PYPTO, "").strip()
    if pypto_dir:
        applied["PYTHONPATH"] = os.pathsep.join([pypto_dir, env.get("PYTHONPATH", "")])
    env.update(applied)
    return applied


def parse_e2e_us(stdout: str) -> float | None:
    """Return the last ``AICore End-to-End Time`` in microseconds, or None if absent or zero."""
    found = _E2E_RE.findall(stdout or "")
    if not found:
        return None
    value = float(found[-1])
    return value if value > 0 else None


def apply_fast_e2e(metrics: dict[str, Any], stdout: str) -> None:
    """Populate ``device_span_us`` of fast-measure worker metrics from stdout, in place."""
    if not metrics.get("fast_e2e"):
        return
    e2e = parse_e2e_us(stdout)
    if e2e is None:
        metrics["is_valid"] = 0.0
        metrics["error"] = metrics.get("error") or "fast measure: no AICore End-to-End Time line in the worker output"
        return
    metrics["device_span_us"] = e2e
