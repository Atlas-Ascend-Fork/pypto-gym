# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Small file and JSON helpers shared by the tune_task subpackages."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

from ..delivery_test import imported_siblings


def _impl_src_for(tc: "TuneConfig") -> str | None:
    """Source text of the task's impl file, or None when it is missing."""
    path = tc.generated_impl_path
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return None


def _read_optional(path: Path) -> str | None:
    """Text of ``path``, or None when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _json_safe(obj: Any) -> Any:
    """Copy of ``obj`` with NaN/inf floats replaced by None and tuples turned into lists."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _dump_json(obj: Any, path: Path) -> None:
    """Write ``obj`` as sorted, indented JSON to ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_json_safe(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _file_sha256(path: Path) -> str | None:
    """SHA-256 hex digest of a file, or None when it is missing."""
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _impl_sha256(tc: "TuneConfig") -> str | None:
    """SHA-256 hex digest of the task's impl file, or None when it is missing."""
    return _file_sha256(tc.generated_impl_path)


def _candidate_helpers(tc: "TuneConfig") -> dict[str, Path]:
    """Find direct and indirect sibling imports in order of distance from the test or golden.

    The candidate directory has one file per module name. Direct helpers take precedence
    over indirect helpers with the same name. At equal distance, test helpers come first.
    """
    spec = tc.spec
    seen = {spec.impl_file, spec.golden_file, spec.test_file, "program.py", "_measure.py"}
    helpers: dict[str, Path] = {}
    pending = deque((tc.generated_test_path, tc.generated_golden_path))
    while pending:
        source = pending.popleft()
        for helper in imported_siblings(source):
            if helper.name in seen:
                continue
            seen.add(helper.name)
            helpers[helper.name] = helper
            pending.append(helper)
    return helpers


def _workload_sha256(tc: "TuneConfig") -> dict[str, str | dict[str, str | None] | None]:
    """Hash the test, golden and the local helper files that each candidate uses."""
    return {
        "test_sha256": _file_sha256(tc.generated_test_path),
        "golden_sha256": _file_sha256(tc.generated_golden_path),
        "helper_sha256": {name: _file_sha256(path) for name, path in _candidate_helpers(tc).items()},
    }
