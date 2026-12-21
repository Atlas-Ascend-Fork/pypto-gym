# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Interruptible search ledger: planned configs stay on disk until finished.

``tune`` writes warmup configs to this file *before* measuring them. A killed
run reloads the file instead of regenerating warmup. Missing or empty files
start from scratch. A corrupt or incompatible file refuses to start.

Entry status
------------
``pending``  -- not finished (queued or killed mid-attempt); retried on resume
``timeout``  -- compilation / worker wall-clock timeout
``oom``      -- compile- or run-time out of memory / cache pressure
``ok``       -- DEVICE-SPAN (and later metrics) were readable
``error``    -- finished other failure (py_compile, golden, …); not retried
``skipped``  -- rejected by the pre-compile feasibility check (breaks a known
                compiler rule); never compiled or run, not retried
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .search_space import configs_equivalent

LEDGER_KIND = "config_search_ledger"
LEDGER_VERSION = 1
LEDGER_PENDING = "pending"
LEDGER_TIMEOUT = "timeout"
LEDGER_OOM = "oom"
LEDGER_OK = "ok"
LEDGER_ERROR = "error"
LEDGER_SKIPPED = "skipped"
# Legacy v1 files used a single "done" status.
LEDGER_LEGACY_DONE = "done"
LEDGER_TERMINAL = frozenset(
    {
        LEDGER_TIMEOUT,
        LEDGER_OOM,
        LEDGER_OK,
        LEDGER_ERROR,
        LEDGER_SKIPPED,
        LEDGER_LEGACY_DONE,
    }
)
LEDGER_STATUSES = frozenset({LEDGER_PENDING}) | LEDGER_TERMINAL
DEFAULT_LEDGER_NAME = "search_ledger.json"
_WORKLOAD_HASHES = ("impl_sha256", "test_sha256", "golden_sha256")

_OOM_RE = re.compile(
    r"out of memory|\booms?\b|bad_alloc|failed to allocate|"
    r"insufficient memory|memory allocation failed|cannot allocate|"
    r"npu out of memory|cuda.?out of memory|hip out of memory|"
    r"memory exceed|(?:l0|l1|ub|l2)\s*(?:buffer )?overflow|"
    r"buffer overflow|tiling failed|resource not enough|"
    r"ge error.*memory|cann.*memory|"
    # PyPTO on-chip buffer overflow: "Alloc tensor ... exceeds MEM_UB size".
    r"tensor_memory_allocation|exceeds mem_(?:ub|l0a|l0b|l0c|l1)\b",
    re.IGNORECASE,
)
_TIMEOUT_RE = re.compile(
    r"\btimeout\b|timed?\s*out|time[ -]?out|deadline exceeded",
    re.IGNORECASE,
)


def classify_attempt(res: dict[str, Any] | None) -> str:
    """Map a measurement result to a terminal ledger status.

    ``ok`` requires a readable finite DEVICE-SPAN. ``timeout`` / ``oom``
    are detected from error text (worker timeout, CANN OOM / cache pressure).
    Anything else finished is ``error`` so resume will not retry it.
    """
    res = res or {}
    span = res.get("device_span_us")
    try:
        span_f = float(span) if span is not None else math.inf
    except (TypeError, ValueError):
        span_f = math.inf
    if bool(res.get("valid")) and math.isfinite(span_f) and span_f > 0:
        return LEDGER_OK
    parts = (
        res.get("error"),
        res.get("stage"),
        res.get("worker_stderr_tail"),
        res.get("worker_stdout_tail"),
    )
    blob = " ".join(str(part) for part in parts if part)
    if _OOM_RE.search(blob):
        return LEDGER_OOM
    if _TIMEOUT_RE.search(blob) or str(res.get("stage") or "") == "timeout":
        return LEDGER_TIMEOUT
    return LEDGER_ERROR


def _normalize_status(status: Any, row: dict[str, Any]) -> str:
    """Map a stored status to a current one (legacy ``done`` becomes ok or a failure class)."""
    text = str(status or LEDGER_PENDING)
    if text == LEDGER_LEGACY_DONE:
        if row.get("valid") and row.get("device_span_us") is not None:
            return LEDGER_OK
        return classify_attempt(row)
    return text


class LedgerError(Exception):
    """Checkpoint exists but cannot be used (corrupt or incompatible)."""


def _json_safe(obj: Any) -> Any:
    """Return ``obj`` with NaN/inf floats replaced by None, recursively, so it can be written as JSON."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as JSON to ``path`` through a temporary file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _empty_file(path: Path) -> bool:
    """Return True when ``path`` is missing or holds only an empty JSON value."""
    if not path.is_file():
        return True
    text = path.read_text(encoding="utf-8").strip()
    return text == "" or text in ("{}", "[]", "null")


def fingerprint(
    *,
    task: str | None,
    option_level: int | None,
    heuristic_tiles: bool,
    resolve_identifiers: bool,
    impl_sha256: str | None,
    search_space_keys: list[str],
    search_space_shape: list[int],
    method: str | None = None,
    hardware: dict[str, Any],
    workload_sha256: dict[str, str | dict[str, str | None] | None] | None = None,
) -> dict[str, Any]:
    """Return the identity dict that decides whether a saved ledger fits the current run.

    ``workload_sha256`` holds the test, golden and copied helper hashes.
    """
    workload = workload_sha256 or {}
    return {
        "task": task,
        "option_level": option_level,
        "heuristic_tiles": bool(heuristic_tiles),
        "resolve_identifiers": bool(resolve_identifiers),
        "impl_sha256": impl_sha256,
        "search_space_keys": list(search_space_keys),
        "search_space_shape": list(search_space_shape),
        "method": method,
        "hardware": hardware,
        "test_sha256": workload.get("test_sha256"),
        "golden_sha256": workload.get("golden_sha256"),
        "helper_sha256": workload.get("helper_sha256"),
    }


def _validate_payload(payload: Any, path: Path) -> dict[str, Any]:
    """Check the structure of a loaded ledger and normalise its statuses; raise LedgerError when corrupt."""
    if not isinstance(payload, dict):
        raise LedgerError(f"{path} is corrupt: top-level value is not an object")
    if payload.get("kind") != LEDGER_KIND:
        raise LedgerError(f"{path} is corrupt: expected kind={LEDGER_KIND!r}, " f"got {payload.get('kind')!r}")
    if int(payload.get("version") or 0) != LEDGER_VERSION:
        raise LedgerError(f"{path} is corrupt: unsupported version {payload.get('version')!r}")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise LedgerError(f"{path} is corrupt: 'entries' must be a list")
    for i, row in enumerate(entries):
        if not isinstance(row, dict):
            raise LedgerError(f"{path} is corrupt: entries[{i}] is not an object")
        if "config" not in row or not isinstance(row.get("config"), dict):
            raise LedgerError(f"{path} is corrupt: entries[{i}] missing config object")
        raw_status = row.get("status")
        if raw_status not in LEDGER_STATUSES:
            raise LedgerError(
                f"{path} is corrupt: entries[{i}] status {raw_status!r} " f"not in {sorted(LEDGER_STATUSES)}"
            )
        row["status"] = _normalize_status(raw_status, row)
    return payload


def workload_mismatch(saved: dict[str, Any], current: dict[str, Any]) -> str | None:
    """Explain why saved measurements cannot be reused for the current files."""
    for name in _WORKLOAD_HASHES:
        if not saved.get(name) or not current.get(name):
            return f"{name} missing"
        if saved[name] != current[name]:
            return f"{name} mismatch"
    saved_helpers, current_helpers = saved.get("helper_sha256"), current.get("helper_sha256")
    for hashes in (saved_helpers, current_helpers):
        if not isinstance(hashes, dict) or not all(hashes.values()):
            return "helper_sha256 missing"
    if saved_helpers != current_helpers:
        return "helper_sha256 mismatch"
    return None


def _check_fingerprint(payload: dict[str, Any], ident: dict[str, Any], path: Path) -> None:
    """Raise LedgerError when the saved ledger's identity differs from ``ident``."""
    workload_reason = workload_mismatch(payload, ident)
    if workload_reason is not None:
        raise LedgerError(f"{path} is incompatible: {workload_reason}")
    if not ident.get("hardware") or payload.get("hardware") != ident["hardware"]:
        raise LedgerError(f"{path} is incompatible: hardware mismatch")
    for field in ("task", "option_level", "heuristic_tiles", "resolve_identifiers",
                  "search_space_keys", "search_space_shape", "method"):
        saved = payload.get(field)
        current = ident.get(field)
        if saved is None or current is None:
            continue
        if field in ("heuristic_tiles", "resolve_identifiers"):
            if bool(saved) != bool(current):
                raise LedgerError(f"{path} is incompatible: {field} {saved!r} != {current!r}")
            continue
        if isinstance(current, (list, tuple)) or isinstance(saved, (list, tuple)):
            if list(saved) != list(current):
                raise LedgerError(f"{path} is incompatible: {field} mismatch")
            continue
        if saved != current:
            raise LedgerError(f"{path} is incompatible: {field} mismatch")


class SearchLedger:
    """On-disk queue of search configs with pending/done status."""

    def __init__(self, path: Path, payload: dict[str, Any]):
        """Keep the ledger file path and its parsed payload."""
        self.path = Path(path)
        self.payload = payload

    @property
    def entries(self) -> list[dict[str, Any]]:
        """Return a copy of all ledger rows."""
        return list(self.payload.get("entries") or [])

    def pending(self) -> list[dict[str, Any]]:
        """Return the rows that still wait for a measurement."""
        return [e for e in self.entries if e.get("status") == LEDGER_PENDING]

    def done(self) -> list[dict[str, Any]]:
        """Finished entries (ok / timeout / oom / error). Not retried."""
        return [e for e in self.entries if e.get("status") in LEDGER_TERMINAL]

    def save(self) -> None:
        """Write the ledger to its file."""
        _atomic_write(self.path, self.payload)

    def append_pending(self, *, kind: str, config: dict[str, Any]) -> dict[str, Any]:
        """Add a pending row for ``config`` (or return the equivalent existing row) and save."""
        for row in self.entries:
            if configs_equivalent(row.get("config") or {}, config):
                return row
        row = {
            "id": len(self.payload["entries"]),
            "kind": str(kind),
            "config": dict(config),
            "status": LEDGER_PENDING,
            "valid": None,
            "device_span_us": None,
            "label": None,
            "error": None,
        }
        self.payload["entries"].append(row)
        self.save()
        return row

    def mark_done(
        self,
        entry_id: int,
        *,
        valid: bool,
        device_span_us: float | None,
        label: str | None,
        error: str | None = None,
        status: str | None = None,
    ) -> None:
        """Record the outcome of entry ``entry_id`` and save; the status is classified when not given."""
        if status is None:
            status = classify_attempt(
                {
                    "valid": valid,
                    "device_span_us": device_span_us,
                    "error": error,
                }
            )
        if status == LEDGER_PENDING or status not in LEDGER_STATUSES:
            raise LedgerError(f"refusing to mark entry {entry_id} {status!r}")
        for row in self.payload["entries"]:
            if int(row.get("id", -1)) != int(entry_id):
                continue
            row["status"] = status
            row["valid"] = bool(valid)
            span = device_span_us
            if isinstance(span, float) and (math.isnan(span) or math.isinf(span)):
                span = None
            row["device_span_us"] = span
            row["label"] = label
            row["error"] = error
            self.save()
            return
        raise LedgerError(f"checkpoint {self.path} has no entry id={entry_id}")


def load_or_create(
    path: Path | str,
    *,
    identity: dict[str, Any],
    warmup: list[dict[str, Any]],
    budget: int,
    force_new: bool = False,
) -> tuple[SearchLedger, str]:
    """Return ``(ledger, source)`` where source is ``new`` or ``resume``.

    ``new``: file missing/empty (or ``force_new``); warmup is written as pending.
    ``resume``: valid existing file; warmup is ignored.
    Raises :class:`LedgerError` when the file is corrupt or incompatible.
    """
    path = Path(path)
    if force_new or _empty_file(path):
        payload = {
            "kind": LEDGER_KIND,
            "version": LEDGER_VERSION,
            "budget": int(budget),
            "entries": [],
            **identity,
        }
        ledger = SearchLedger(path, payload)
        for seed in warmup:
            ledger.append_pending(
                kind=str(seed.get("kind") or "warmup"),
                config=dict(seed.get("config") or {}),
            )
        # append_pending already saved; ensure file exists even with no warmup
        if not warmup:
            ledger.save()
        return ledger, "new"

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LedgerError(f"{path} is corrupt: invalid JSON ({exc})") from exc
    payload = _validate_payload(raw, path)
    _check_fingerprint(payload, identity, path)
    return SearchLedger(path, payload), "resume"
