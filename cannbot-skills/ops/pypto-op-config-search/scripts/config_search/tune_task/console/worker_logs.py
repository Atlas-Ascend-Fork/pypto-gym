# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker stream capture, root-cause extraction and process isolation helpers."""

from __future__ import annotations

import os
import re
import signal
from pathlib import Path
from typing import Any
from .tee import _WORKER_LOG_TAIL, _append_console


def _decode_captured(blob: Any) -> str:
    """Decode captured subprocess output (bytes, str or None) to text."""
    if blob is None:
        return ""
    if isinstance(blob, bytes):
        return blob.decode("utf-8", errors="replace")
    return str(blob)


def _record_worker_streams(
    workdir: Path,
    *,
    stdout: Any,
    stderr: Any,
    console: Path | None,
    label: str,
) -> tuple[str, str]:
    """Save the worker's stdout/stderr in ``workdir`` and the console log; return their last 2000 characters."""
    out = _decode_captured(stdout)
    err = _decode_captured(stderr)
    if out:
        (workdir / "worker.stdout").write_text(out, encoding="utf-8")
    if err:
        (workdir / "worker.stderr").write_text(err, encoding="utf-8")
    if console is not None and (out or err):
        chunks = [f"----- worker {label} stdout/stderr -----\n"]
        if out:
            chunks.append(out[-_WORKER_LOG_TAIL:])
            if not out.endswith("\n"):
                chunks.append("\n")
        if err:
            chunks.append(err[-_WORKER_LOG_TAIL:])
            if not err.endswith("\n"):
                chunks.append("\n")
        _append_console(console, "".join(chunks))
    return out[-2000:], err[-2000:]


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


_ERRCODE_RE = re.compile(r"ErrCode:\s*\w+!")


_SOURCE_CONTEXT_RE = re.compile(r"^(\d+\s*\||\^+$|~+$)")


_EXCEPTION_LINE_RE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b.*")


_WORKER_STEP_RE = re.compile(r"\[config-search step\]\s*(.+?)\s+t=")


_ROOT_CAUSE_LIMIT = 400


def _errcode_cause(lines: list[str]) -> str | None:
    """The first ``ErrCode: ...!`` assertion line (plus its detail line), or None."""
    for i, line in enumerate(lines):
        m = _ERRCODE_RE.search(line)
        if not m:
            continue
        cause = line[m.start():]
        if len(cause) < 120:  # message continues on the next line
            detail = next(
                (
                    ln
                    for ln in lines[i + 1:i + 4]
                    if ln and not _SOURCE_CONTEXT_RE.match(ln) and not ln.startswith("ERROR ")
                ),
                "",
            )
            if detail:
                cause = f"{cause} | {detail}"
        return cause[:_ROOT_CAUSE_LIMIT]
    return None


def _last_exception_line(lines: list[str]) -> str | None:
    """The last line that looks like an exception message, or None."""
    for line in reversed(lines):
        if _EXCEPTION_LINE_RE.match(line):
            return line[:_ROOT_CAUSE_LIMIT]
    return None


def _worker_root_cause(workdir: Path) -> str | None:
    """First-hand failure cause from the worker's traceback or stderr.

    PyPTO assertions carry ``ErrCode: <code>! Enum: <enum>`` plus a message
    (``Invalid L1/L0 relation: ...``, ``Alloc tensor ... exceeds MEM_UB``);
    otherwise the final exception line of the traceback is returned.
    """
    for name in ("_worker_error.txt", "worker.stderr"):
        path = workdir / name
        if not path.is_file():
            continue
        try:
            text = _ANSI_RE.sub("", path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        lines = [ln.strip() for ln in text.splitlines()]
        cause = _errcode_cause(lines) or _last_exception_line(lines)
        if cause is not None:
            return cause
    return None


def _last_worker_step(stdout: str) -> str | None:
    """Last ``[config-search step]`` marker the measurement adapter printed."""
    steps = _WORKER_STEP_RE.findall(stdout or "")
    return steps[-1] if steps else None


def _kill_process_group(pgid: int) -> None:
    """SIGKILL every process in ``pgid`` (CANN grandchildren included)."""
    if pgid <= 0:
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def _isolate_worker_env(env: dict[str, str], workdir: Path) -> Path:
    """Give this attempt its own tmp/cache so parallel JIT jobs do not share files."""
    scratch = workdir / ".worker_scratch"
    tmp_dir = scratch / "tmp"
    cache_dir = scratch / "cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir)
    return scratch
