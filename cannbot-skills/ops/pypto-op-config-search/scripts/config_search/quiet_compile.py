# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Quiet compile: switch off PyPTO host logs and compile-stage dumps in candidate workers.

Enabling ``--quiet-compile`` (or ``PYPTO_OP_CONFIG_SEARCH_QUIET_COMPILE``) changes only the worker
subprocess environment: the host log level, and a copy of ``tile_fwk_config.json`` with the keys of
:func:`quiet_config_overrides` disabled. Runtime profiling stays enabled so DEVICE-SPAN can still be
measured.
"""

from __future__ import annotations

__all__ = [
    "CONFIG_ENV",
    "ENV_FLAG",
    "LOG_LEVEL_ENV",
    "apply_quiet_compile",
    "quiet_compile_enabled",
    "quiet_config_overrides",
    "write_quiet_config",
]

import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Mapping

ENV_FLAG = "PYPTO_OP_CONFIG_SEARCH_QUIET_COMPILE"
CONFIG_ENV = "TILEFWK_CONFIG_PATH"
LOG_LEVEL_ENV = "ASCEND_GLOBAL_LOG_LEVEL"
# PyPTO ``LogLevel.EVENT``: DEBUG / INFO / WARN / ERROR host log lines are dropped.
QUIET_LOG_LEVEL = "4"
QUIET_CONFIG_NAME = "tile_fwk_config.quiet.json"
_TRUE_WORDS = ("1", "true", "yes", "on")


def quiet_compile_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when the quiet-compile switch is enabled in ``environ``."""
    env = os.environ if environ is None else environ
    return str(env.get(ENV_FLAG, "")).strip().lower() in _TRUE_WORDS


def quiet_config_overrides() -> dict[str, Any]:
    """Return leaf keys of ``tile_fwk_config.json`` and their quiet-compile values.

    A key is matched by name wherever it occurs in the file. An empty dict leaves the config
    untouched, so quiet compile then changes the host log level only.
    """
    return {
        "dump_source_location": False,
        "dump_pass_time_cost": False,
        "draw_function_graph": False,
    }


def _default_config_path() -> Path | None:
    """Return the installed PyPTO ``tile_fwk_config.json`` without importing ``pypto``."""
    try:
        spec = importlib.util.find_spec("pypto")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    path = Path(spec.origin).parent / "lib" / "configs" / "tile_fwk_config.json"
    return path if path.is_file() else None


def _set_leaves(node: Any, overrides: Mapping[str, Any]) -> int:
    """Replace every key of ``overrides`` found in nested dict ``node`` and return the count."""
    if not isinstance(node, dict):
        return 0
    changed = 0
    for key, value in node.items():
        if isinstance(value, dict):
            changed += _set_leaves(value, overrides)
        elif key in overrides and value != overrides[key]:
            node[key] = overrides[key]
            changed += 1
    return changed


def write_quiet_config(dest_dir: Path, source: Path | None = None) -> Path | None:
    """Write a quiet copy of the PyPTO config into ``dest_dir`` and return its path, or None."""
    overrides = quiet_config_overrides()
    src = source if source is not None else _default_config_path()
    if not overrides or src is None:
        return None
    try:
        config = json.loads(Path(src).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if _set_leaves(config, overrides) == 0:
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / QUIET_CONFIG_NAME
    dest.write_text(json.dumps(config, indent=4), encoding="utf-8")
    return dest


def apply_quiet_compile(env: dict[str, str], scratch_dir: Path) -> dict[str, str]:
    """Add quiet-compile settings to worker environment ``env`` and return what was set."""
    applied = {LOG_LEVEL_ENV: QUIET_LOG_LEVEL}
    given = env.get(CONFIG_ENV)
    quiet = write_quiet_config(scratch_dir, Path(given) if given else None)
    if quiet is not None:
        applied[CONFIG_ENV] = str(quiet)
    env.update(applied)
    return applied
