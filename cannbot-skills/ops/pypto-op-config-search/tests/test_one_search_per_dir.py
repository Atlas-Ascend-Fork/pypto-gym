# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""one search per output dir (launch_tune.sh) and the delivery test's retry on a busy NPU (CPU only)."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from helpers import required_executable, write_script
from config_search import delivery_test as dt


LAUNCH = Path(__file__).resolve().parents[1] / "scripts" / "launch_tune.sh"
# Device contention can make the delivery test fail before the kernel runs.
BUSY = (
    "ErrCode: F71008! Enum: HostLauncherErr::MAP_REG_ADDR_FAILED. Map reg addr fail, maybe others are "
    "using current device. (ret=13, DEVICE_ID=2)."
)


# --------------------------------------------------------------------------- launch_tune.sh guard
def _fake_python(tmp_path):
    """A stand-in interpreter for launch_tune.sh: records its arguments and exits."""
    marker = tmp_path / "launched.txt"
    fake = tmp_path / "fakepy"
    fake.write_text(f'#!/bin/sh\necho "$@" > "{marker}"\n', encoding="utf-8")
    fake.chmod(0o755)
    return fake, marker


def _launch(out, fake):
    """Run launch_tune.sh for ``out`` with a fake Python."""
    env = {**os.environ, "PYTHON": str(fake)}
    return subprocess.run(
        [required_executable("bash"), str(LAUNCH), "--impl", "x.py", "--output-dir", str(out)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def _wait_for(path, timeout=10.0):
    """Wait until ``path`` exists and is non-empty; return whether it did."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if path.exists() and path.read_text().strip():
            return True
        time.sleep(0.05)
    return False


def test_busy_startup_lock_refuses_before_pid_publication(tmp_path):
    """While a launcher owns the lock, even an absent PID file cannot allow a launch."""
    fake, marker = _fake_python(tmp_path)
    with (tmp_path / ".tune.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert _launch(tmp_path, fake).returncode == 3
        assert not (tmp_path / "tune.pid").exists()
        assert not marker.exists()


def test_simultaneous_launches_start_one_worker(tmp_path):
    """Two launchers contend for a single PID file and only the winner starts a worker."""
    out = tmp_path / "tune_out"
    marker = tmp_path / "workers"
    fake = tmp_path / "fakepy"
    fake.write_text(
        f'#!/bin/sh\necho $$ >> "{marker}"\n'
        f'while [ ! -e "{tmp_path}/done" ]; do sleep 0.1; done\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            launches = [pool.submit(_launch, out, fake) for _ in range(2)]
        assert sorted(job.result().returncode for job in launches) == [0, 3]
        assert _wait_for(marker)
        assert marker.read_text().splitlines() == [(out / "tune.pid").read_text().strip()]
        # The background worker must not keep the startup lock.
        subprocess.run([required_executable("flock"), "-n", str(out / ".tune.lock"), "true"], check=True)
    finally:
        (tmp_path / "done").touch()


def test_launch_refuses_while_the_same_output_dirs_search_runs(tmp_path):
    """Launch refuses while the same output dirs search runs."""
    out = tmp_path / "tune_out"
    out.mkdir()
    fake, marker = _fake_python(tmp_path)
    # a running search: its command line names config_search.py tune
    run = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "config_search.py", "tune"])
    try:
        (out / "tune.pid").write_text(f"{run.pid}\n")
        r = _launch(out, fake)
        assert r.returncode == 3, r.stderr
        assert "already running" in r.stderr and str(run.pid) in r.stderr
        time.sleep(0.5)
        assert not marker.exists()  # nothing was started
        assert (out / "tune.pid").read_text().strip() == str(run.pid)
    finally:
        run.kill()
        run.wait()


def test_launch_starts_or_resumes_when_no_search_of_that_dir_runs(tmp_path):
    """Launch starts or resumes when no search of that dir runs."""
    fake, marker = _fake_python(tmp_path)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    other = subprocess.Popen([required_executable("sleep"), "60"])  # alive, but not a search
    try:
        # no pid file (first launch), a dead search (resume), a reused PID, an unreadable pid file
        for i, pid in enumerate((None, dead.pid, other.pid, "garbage")):
            out = tmp_path / f"out{i}"
            out.mkdir()
            if pid is not None:
                (out / "tune.pid").write_text(f"{pid}\n")
            if marker.exists():
                marker.unlink()
            r = _launch(out, fake)
            assert r.returncode == 0, (pid, r.stderr)
            assert _wait_for(marker), pid
            assert "config_search.py tune --impl x.py --output-dir" in marker.read_text()
            assert (out / "tune.pid").read_text().strip() not in ("", str(pid))
    finally:
        other.kill()
        other.wait()


# --------------------------------------------------------------------------- delivery test on a busy NPU
def _busy_then_pass(tmp_path, name, n_busy):
    """A test file that fails with the device-busy error on its first ``n_busy`` runs, then passes."""
    counter = tmp_path / f"{name}.count"
    return write_script(
        tmp_path,
        name,
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                f"c = Path({str(counter)!r})",
                "n = int(c.read_text()) if c.exists() else 0",
                "c.write_text(str(n + 1))",
                "if __name__ == '__main__':",
                f"    if n < {n_busy}:",
                f"        print({BUSY!r})",
                "        sys.exit(1)",
                "    print('[PRECISION_PASS]')",
                "",
            ]
        ),
    )


def test_a_busy_device_is_retried_once(tmp_path):
    """A busy device is retried once."""
    waits = []
    _busy_then_pass(tmp_path, "t_once.py", 1)
    r = dt.run_test_file_retrying(tmp_path, "t_once.py", python=sys.executable, device_id=2, sleep=waits.append)
    assert r["passed"] is True and waits == [dt.BUSY_RETRY_WAIT_S]
    assert r["retried"]["reason"] == "device busy" and r["retried"]["first"]["returncode"] == 1
    assert "MAP_REG_ADDR_FAILED" in (tmp_path / dt.BUSY_LOG_NAME).read_text()
    assert "PRECISION_PASS" in (tmp_path / dt.LOG_NAME).read_text()


def test_busy_twice_cannot_judge_and_other_failures_are_not_retried(tmp_path):
    """Busy twice cannot judge and other failures are not retried."""
    waits = []
    _busy_then_pass(tmp_path, "t_twice.py", 5)
    r = dt.run_test_file_retrying(tmp_path, "t_twice.py", python=sys.executable, device_id=2, sleep=waits.append)
    assert r["passed"] is None and "busy twice" in r["error"] and len(waits) == 1
    write_script(
        tmp_path,
        "t_bad.py",
        "import sys\nif __name__ == '__main__':\n    print('[PRECISION_FAIL]')\n" "    sys.exit(1)\n",
    )
    waits.clear()
    r = dt.run_test_file_retrying(tmp_path, "t_bad.py", python=sys.executable, device_id=2, sleep=waits.append)
    assert r["passed"] is False and waits == [] and "retried" not in r
