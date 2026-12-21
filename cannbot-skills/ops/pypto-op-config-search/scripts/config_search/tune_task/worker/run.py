# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Write a candidate's files and run its worker subprocess."""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from ...fast_measure import WORKER_E2E_ENV, WORKER_SKIP_JSON_ENV, apply_fast_e2e, apply_fast_measure, uses_fast_measure
from ...paths import scripts_dir
from ...quiet_compile import apply_quiet_compile, quiet_compile_enabled
from ...stage_times import collect_stage_times
from ..settings.constants import ATTEMPT_LABEL_DIGITS, WORKER_POLL_S
from ..console.tee import _console_log_path
from ..console.worker_logs import (
    _decode_captured,
    _isolate_worker_env,
    _kill_process_group,
    _last_worker_step,
    _record_worker_streams,
)
from ..settings.tune_config import TuneConfig
from ..patching.patch import patch_impl_source
from ..util import _candidate_helpers
from .templates import _measure_text, _program_text


# --------------------------------------------------------------------------- #
# Candidate evaluation (parameterized; NPU subprocess).
# --------------------------------------------------------------------------- #
def materialize_candidate(
    workdir: Path,
    cfg: dict[str, Any],
    tc: TuneConfig,
    *,
    patch: bool = True,
) -> Path:
    """Write the candidate's impl, golden, test and worker programs to ``workdir``; return ``program.py``.

    The helper modules that the test or the golden import from their own folder are copied
    too, so the baseline, every search candidate and the delivery test see the same files.
    """
    spec = tc.spec
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / spec.impl_file
    if patch:
        src = tc.generated_impl_path.read_text(encoding="utf-8")
        target.write_text(patch_impl_source(src, cfg, spec), encoding="utf-8")
    else:
        shutil.copyfile(tc.generated_impl_path, target)
    shutil.copy2(tc.generated_golden_path, workdir / spec.golden_file)
    test_src = tc.generated_test_path
    if test_src.is_file():
        shutil.copy2(test_src, workdir / spec.test_file)
    for name, helper in _candidate_helpers(tc).items():
        shutil.copy2(helper, workdir / name)
    (workdir / "program.py").write_text(_program_text(spec, tc.device_id), encoding="utf-8")
    (workdir / "_measure.py").write_text(_measure_text(spec), encoding="utf-8")
    return workdir / "program.py"


def py_compile_check(workdir: Path, impl_file: str, python: str) -> tuple[bool, str]:
    """Byte-compile the candidate impl; return (ok, stderr)."""
    proc = subprocess.run(
        [python, "-m", "py_compile", str(workdir / impl_file)], capture_output=True, text=True, timeout=60
    )
    return proc.returncode == 0, proc.stderr


def _read_metrics(path: Path) -> dict[str, Any] | None:
    """The worker's complete ``metrics.json``, or None (absent or half-written)."""
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) and "is_valid" in m else None


def _communicate_until_metrics(
    proc: "subprocess.Popen[str]",
    pgid: int,
    metrics_path: Path,
    timeout_s: float,
    grace_s: float,
) -> tuple[str, str, bool, bool]:
    """Wait for the worker; kill it ``grace_s`` after metrics.json is complete.

    The worker writes metrics.json as its last action, so what follows is
    interpreter and runtime teardown outside the measurement. Returns
    ``(stdout, stderr, timed_out, killed_after_metrics)``; a worker still
    alive at the deadline after its metrics were written counts as killed
    after metrics, not as a timeout.
    """
    box: dict[str, str] = {}

    def _reader() -> None:
        """Collect the worker's output (thread body)."""
        try:
            box["out"], box["err"] = proc.communicate()
        except Exception:
            # Streams are diagnostics only: an unreadable stream just stays empty.
            box.setdefault("out", "")
            box.setdefault("err", "")

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout_s
    seen_at: float | None = None
    timed_out = killed = False
    while reader.is_alive():
        reader.join(WORKER_POLL_S)
        if not reader.is_alive():
            break
        now = time.monotonic()
        if seen_at is None and _read_metrics(metrics_path) is not None:
            seen_at = now
        if seen_at is not None and (now - seen_at >= grace_s or now >= deadline):
            killed = True
            _kill_process_group(pgid)
            break
        if now >= deadline:
            timed_out = True
            _kill_process_group(pgid)
            break
    reader.join(5)
    return box.get("out", ""), box.get("err", ""), timed_out, killed


def _spawn_worker(workdir: Path, tc: TuneConfig, metrics_path: Path) -> "subprocess.Popen[str]":
    """Start the worker subprocess for ``workdir`` in a new session."""
    program = workdir / "program.py"
    env = os.environ.copy()
    env["TILE_FWK_DEVICE_ID"] = str(tc.device_id)
    env["ASCEND_DEVICE_ID"] = str(tc.device_id)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(workdir),
            str(scripts_dir()),
            env.get("PYTHONPATH", ""),
        ]
    )
    scratch = _isolate_worker_env(env, workdir)
    if quiet_compile_enabled(env):
        apply_quiet_compile(env, scratch)
    if uses_fast_measure(workdir.name, env):
        apply_fast_measure(env)
    else:
        env.pop(WORKER_E2E_ENV, None)
        env.pop(WORKER_SKIP_JSON_ENV, None)
    # Never mistake a file from an earlier run in this workdir for this attempt's.
    for stale in (metrics_path, metrics_path.with_name(metrics_path.name + ".tmp")):
        with contextlib.suppress(OSError):
            stale.unlink()
    cmd = [tc.python_executable, "-m", tc.worker_module, "--program", str(program), "--output", str(metrics_path)]
    return subprocess.Popen(
        cmd,
        cwd=str(workdir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def _communicate_plain(proc: "subprocess.Popen[str]", pgid: int, timeout_s: float) -> tuple[str, str, bool]:
    """Wait ``timeout_s`` for the worker; on a timeout kill its group. Returns (stdout, stderr, timed_out)."""
    stdout = stderr = ""
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_process_group(pgid)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except Exception:
            stdout = stdout or ""
            stderr = stderr or ""
        return stdout, stderr, True
    return stdout, stderr, False


def _wait_for_worker(
    proc: "subprocess.Popen[str]", pgid: int, metrics_path: Path, timeout_s: float, tc: TuneConfig
) -> tuple[str, str, bool, bool]:
    """Wait for the worker, then kill whatever is left of its group.

    Returns ``(stdout, stderr, timed_out, killed_after_metrics)``.
    """
    timed_out = False
    killed_after_metrics = False
    stdout = stderr = ""
    try:
        if float(tc.kill_after_metrics_s) >= 0:
            stdout, stderr, timed_out, killed_after_metrics = _communicate_until_metrics(
                proc, pgid, metrics_path, timeout_s, float(tc.kill_after_metrics_s)
            )
        else:
            stdout, stderr, timed_out = _communicate_plain(proc, pgid, timeout_s)
    finally:
        _kill_process_group(pgid)
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
    return stdout, stderr, timed_out, killed_after_metrics


def _worker_metrics(
    proc: "subprocess.Popen[str]", metrics_path: Path, late: dict[str, Any] | None, timeout_s: float
) -> dict[str, Any]:
    """The metrics dict of a finished worker: late metrics, ``metrics.json``, or an error record."""
    if late is not None:
        m = dict(late)
        m["worker_exit"] = f"killed at the {timeout_s}s timeout after writing metrics.json"
    elif metrics_path.is_file():
        try:
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            m = {"is_valid": 0.0, "error": f"bad metrics json: {exc}"}
    else:
        m = {"is_valid": 0.0, "error": f"worker exit {proc.returncode}, no metrics"}
    return m


def _apply_exit_status(m: dict[str, Any], returncode: int | None, tc: TuneConfig) -> None:
    """Record a non-zero worker exit in ``m``; it invalidates the attempt unless metrics are trusted."""
    # With late metrics / early kill on, a complete valid metrics.json is the
    # measurement whatever happens to the process afterwards (killed by this
    # coordinator, or dying in teardown); the exit code is only recorded.
    # Without them, a non-zero exit still invalidates the attempt.
    trust_metrics = bool(tc.accept_late_metrics) or float(tc.kill_after_metrics_s) >= 0
    if returncode != 0 and float(m.get("is_valid", 0.0)) == 1.0:
        if trust_metrics:
            m.setdefault("worker_exit", f"exit {returncode} after writing metrics.json")
        else:
            m["is_valid"] = 0.0
            m["error"] = f"worker exit {returncode}"


def _timeout_result(
    timeout_s: float, decoded_out: str, stages: dict[str, float], out_tail: str, err_tail: str
) -> dict[str, Any]:
    """Return the metrics dict for a worker that timed out without late metrics."""
    step = _last_worker_step(decoded_out)
    where = f" during: {step}" if step else " before the kernel call started"
    return {
        "is_valid": 0.0,
        "device_span_us": 0.0,
        "error": f"worker timeout {timeout_s}s{where}",
        "worker_returncode": -1,
        "stage": "timeout",
        "stage_times_s": stages,
        "worker_stdout_tail": out_tail,
        "worker_stderr_tail": err_tail,
    }


def run_worker(workdir: Path, timeout_s: float, tc: TuneConfig) -> dict[str, Any]:
    """Run one candidate in a new process group, then kill that group.

    Sequential ``tune`` already started a new ``python -m ...inrepo_worker``
    per attempt. Parallel coordinators must do the same, and must also kill
    compiler grandchildren -- ``subprocess.run`` only waits on the Python
    child, so leftover CANN processes can corrupt the next compile on that
    NPU.

    ``tc.kill_after_metrics_s >= 0`` kills the worker that long after it wrote
    metrics.json. ``tc.accept_late_metrics`` keeps a valid metrics.json that
    was written before the timeout kill, even if teardown missed the deadline.

    Tests inject a fake ``worker_fn`` and never reach this subprocess.
    """
    metrics_path = workdir / "metrics.json"
    started = time.time()
    proc = _spawn_worker(workdir, tc, metrics_path)
    pgid = int(proc.pid)
    stdout, stderr, timed_out, killed_after_metrics = _wait_for_worker(proc, pgid, metrics_path, timeout_s, tc)
    decoded_out = _decode_captured(stdout)
    stages = collect_stage_times(workdir, started, time.time(), decoded_out)
    late: dict[str, Any] | None = None
    if timed_out and tc.accept_late_metrics:
        late = _read_metrics(metrics_path)
        if late is not None and float(late.get("is_valid", 0.0)) != 1.0:
            late = None
    out_tail, err_tail = _record_worker_streams(
        workdir, stdout=stdout, stderr=stderr, console=_console_log_path(tc), label=workdir.name
    )
    if timed_out and late is None:
        return _timeout_result(timeout_s, decoded_out, stages, out_tail, err_tail)
    m = _worker_metrics(proc, metrics_path, late, timeout_s)
    apply_fast_e2e(m, decoded_out)
    if killed_after_metrics:
        m["worker_exit"] = "killed after writing metrics.json"
    m.setdefault("worker_returncode", proc.returncode)
    _apply_exit_status(m, proc.returncode, tc)
    m["stage_times_s"] = stages
    m["worker_stdout_tail"] = out_tail
    m["worker_stderr_tail"] = err_tail
    return m


def _attempt_dir_label(kind: str, n: int) -> str:
    """Attempt workdir name: ``optuna_t0000`` … ``optuna_t0100`` (4 digits)."""
    num = f"{int(n):0{ATTEMPT_LABEL_DIGITS}d}"
    if kind:
        return f"{kind}_t{num}"
    return f"t{num}"


def _keep_profile_files(workdir: Path) -> int:
    """Save this attempt's bubble analysis and gzipped swimlane next to its metrics."""
    kept = 0
    for src in sorted(workdir.glob("output/*/bubble_analysis.log"))[-1:]:
        shutil.copy2(src, workdir / src.name)
        kept += 1
    for src in sorted(workdir.glob("output/*/merged_swimlane.json"))[-1:]:
        with open(src, "rb") as fin, gzip.open(workdir / (src.name + ".gz"), "wb") as fout:
            shutil.copyfileobj(fin, fout)
        kept += 1
    return kept


def _prune_attempt_build_dirs(workdir: Path) -> int:
    """Delete this attempt's compiler ``output/`` and ``__pycache__/``.

    Called as soon as the attempt finishes (ok / timeout / oom / error),
    not after the whole search. Impl, metrics, and worker logs stay.
    """
    n = 0
    if not workdir.is_dir():
        return 0
    dump = workdir / "output"
    if dump.is_dir():
        shutil.rmtree(dump, ignore_errors=True)
        n += 1
    scratch = workdir / ".worker_scratch"
    if scratch.is_dir():
        shutil.rmtree(scratch, ignore_errors=True)
        n += 1
    for path in list(workdir.rglob("__pycache__")):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            n += 1
    return n
