# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Delivery test: the op's own test file, run on the kernel about to be delivered.

Search and finalist measurements cover one fixed shape. The operator's test
may exercise additional shapes or allocate tensors in a different order,
changing peak memory use. Run it before delivering a candidate and try the
next eligible candidate if verification fails.

A test that could not attach to its NPU (``MAP_REG_ADDR_FAILED``) is run
once more after a pause, and counts as "could not judge" when it fails that way again.

This module only runs a prepared work dir (impl, golden, test and the helper
modules the test imports); ``tune_task`` writes the candidate into it.
"""

from __future__ import annotations

__all__ = [
    "BUSY_RETRY_WAIT_S",
    "DELIVERY_TEST_TIMEOUT_S",
    "imported_siblings",
    "run_test_file",
    "run_test_file_retrying",
    "runner_command",
]

import ast
import contextlib
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .paths import scripts_dir

DELIVERY_TEST_TIMEOUT_S = 1800.0
LOG_NAME = "delivery_test.log"
_TAIL = 4000
_MAIN_RE = re.compile(r"""__name__\s*==\s*['"]__main__['"]""")
_FAIL_MARK = "PRECISION_FAIL"
_PYTEST_NO_TESTS = 5
# A test that could not attach to its NPU says nothing about the kernel.
_BUSY_MARK = "MAP_REG_ADDR_FAILED"
BUSY_RETRY_WAIT_S = 20.0
BUSY_LOG_NAME = "delivery_test_busy.log"


def imported_siblings(test_path: Path) -> list[Path]:
    """Modules next to the test file that it imports (e.g. ``detailed_tensor_compare``)."""
    try:
        tree = ast.parse(Path(test_path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return []
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    out = []
    for name in sorted(names):
        p = Path(test_path).parent / f"{name}.py"
        if p.is_file():
            out.append(p)
    return out


class _DeliveryResults:
    """Translate a successful pytest session with no passing calls to the existing no-tests outcome."""

    def __init__(self):
        self.any_passed = False

    def pytest_runtest_logreport(self, report):
        """Successful setup and teardown reports do not verify a kernel."""
        if report.when == "call" and report.passed:
            self.any_passed = True

    def pytest_sessionfinish(self, session, exitstatus):
        """Keep real pytest errors and failures intact."""
        if exitstatus == 0 and not self.any_passed:
            session.exitstatus = _PYTEST_NO_TESTS


def pytest_configure(config):
    """Register a fresh call tracker in the delivery pytest subprocess."""
    config.pluginmanager.register(_DeliveryResults())


def runner_command(test_path: Path, python: str) -> list[str]:
    """``python test.py`` when the file has a main block, else pytest on it."""
    try:
        src = Path(test_path).read_text(encoding="utf-8")
    except OSError:
        src = ""
    if _MAIN_RE.search(src):
        return [python, str(test_path)]
    return [python, "-m", "pytest", "-p", "config_search.delivery_test", "-x", "-q", str(test_path)]


def _kill_group(pgid: int) -> None:
    """Send SIGKILL to the process group ``pgid``, ignoring errors."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGKILL)


def _delivery_env(workdir: Path, device_id: int, env: dict[str, str] | None, cmd: list[str]) -> dict[str, str]:
    """Make the delivery plugin importable for pytest without changing standalone scripts."""
    run_env = dict(os.environ if env is None else env)
    run_env["TILE_FWK_DEVICE_ID"] = str(device_id)
    run_env["ASCEND_DEVICE_ID"] = str(device_id)
    paths = [str(workdir), run_env.get("PYTHONPATH", "")]
    if "pytest" in cmd:
        paths.insert(1, str(scripts_dir()))
    run_env["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
    return run_env


def run_test_file(
    workdir: Path,
    test_file: str,
    *,
    python: str,
    device_id: int,
    timeout_s: float = DELIVERY_TEST_TIMEOUT_S,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``workdir/test_file`` on NPU ``device_id`` in its own process group.

    Passes when the process exits 0 and prints no ``PRECISION_FAIL`` marker.
    ``passed`` is None when the test could not judge: no such file, or pytest
    ran no passing test calls and reported no failures. ``device_busy`` marks a failure to attach to the NPU
    (``MAP_REG_ADDR_FAILED``); :func:`run_test_file_retrying` runs those once more.
    """
    test = Path(workdir) / test_file
    if not test.is_file():
        return {
            "passed": None,
            "returncode": None,
            "error": f"no test file {test_file}",
            "wall_s": 0.0,
            "timed_out": False,
            "tail": "",
        }
    cmd = runner_command(test, python)
    run_env = _delivery_env(workdir, device_id, env, cmd)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    out, timed_out = _collect_output(proc, timeout_s)
    out = out or ""
    with contextlib.suppress(OSError):
        (Path(workdir) / LOG_NAME).write_text(out, encoding="utf-8")
    rc = None if timed_out else proc.returncode
    return _test_result(Path(workdir), cmd, out, rc, timed_out, (timeout_s, t0))


def _collect_output(proc: subprocess.Popen, timeout_s: float) -> tuple[str, bool]:
    """Wait for ``proc`` up to ``timeout_s``; return (its output, whether it timed out) and kill its group."""
    timed_out = False
    out = ""
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc.pid)
        with contextlib.suppress(Exception):
            out, _ = proc.communicate(timeout=10)
    finally:
        _kill_group(proc.pid)
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
    return out, timed_out


def _test_result(
    workdir: Path, cmd: list[str], out: str, rc: int | None, timed_out: bool, timing: tuple[float, float]
) -> dict[str, Any]:
    """Build the result dict of one test run; ``timing`` is (timeout seconds, start time)."""
    timeout_s, t0 = timing
    passed: bool | None = (rc == 0) and _FAIL_MARK not in out
    if rc == _PYTEST_NO_TESTS and "pytest" in cmd and _FAIL_MARK not in out:
        passed = None
    return {
        "passed": passed,
        "returncode": rc,
        "timed_out": timed_out,
        "device_busy": passed is False and _BUSY_MARK in out,
        "wall_s": round(time.monotonic() - t0, 1),
        "tail": "" if passed else out[-_TAIL:],
        "log": str(workdir / LOG_NAME),
        "error": (
            f"timeout after {timeout_s:.0f}s"
            if timed_out
            else (None if passed else ("no passing pytest calls" if passed is None else f"exit {rc}"))
        ),
    }


def run_test_file_retrying(
    workdir: Path,
    test_file: str,
    *,
    python: str,
    device_id: int,
    timeout_s: float = DELIVERY_TEST_TIMEOUT_S,
    env: dict[str, str] | None = None,
    wait_s: float = BUSY_RETRY_WAIT_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """:func:`run_test_file`, run once more after ``wait_s`` when the NPU was busy.

    A busy device can prevent a valid kernel from running. Preserve the
    first attempt's log as ``delivery_test_busy.log`` before retrying.
    When the second attempt is busy too, ``passed`` is None (the test could not judge), so
    the finalist step keeps its pick instead of blaming the kernel.
    """
    kw = {"python": python, "device_id": device_id, "timeout_s": timeout_s, "env": env}
    res = run_test_file(workdir, test_file, **kw)
    if not res.get("device_busy"):
        return res
    with contextlib.suppress(OSError):
        (Path(workdir) / LOG_NAME).replace(Path(workdir) / BUSY_LOG_NAME)
    first = {k: res.get(k) for k in ("returncode", "wall_s", "error")}
    sleep(wait_s)
    res = run_test_file(workdir, test_file, **kw)
    res["retried"] = {"reason": "device busy", "wait_s": wait_s, "first": first}
    if res.get("device_busy"):
        res["passed"] = None
        res["error"] = "device busy twice (MAP_REG_ADDR_FAILED); the test could not judge"
    return res
