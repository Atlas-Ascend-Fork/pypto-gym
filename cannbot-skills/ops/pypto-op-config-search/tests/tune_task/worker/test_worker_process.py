# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker process helpers: module lookup, process-group kill, timeouts."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time

from helpers import make_kernel
from config_search.tune_task import TuneConfig
from config_search.tune_task.console.worker_logs import _kill_process_group
from config_search.tune_task.worker.run import _attempt_dir_label, run_worker


def assert_process_gone(pid):
    """Wait up to two seconds for ``pid`` to disappear; fail if it is still alive."""
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.05)
    raise AssertionError(f"grandchild {pid} still alive")


def test_default_worker_module_is_importable():
    """Default worker module is importable."""
    import importlib

    mod = importlib.import_module("config_search.inrepo_worker")
    assert hasattr(mod, "main")


def test_kill_process_group_reaps_grandchild(tmp_path):
    """Kill process group reaps grandchild."""
    marker = tmp_path / "grandchild.pid"
    script = tmp_path / "tree.py"
    script.write_text(
        "import os, sys, time\n"
        "child = os.fork()\n"
        "if child == 0:\n"
        "    while True:\n"
        "        time.sleep(0.2)\n"
        "open(sys.argv[1], 'w').write(str(child))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, str(script), str(marker)],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    gpid = None
    for _ in range(50):
        if marker.is_file() and marker.read_text(encoding="utf-8").strip().isdigit():
            gpid = int(marker.read_text(encoding="utf-8").strip())
            break
        time.sleep(0.05)
    assert gpid is not None
    os.kill(gpid, 0)
    _kill_process_group(proc.pid)
    with contextlib.suppress(Exception):
        proc.wait(timeout=2)
    assert_process_gone(gpid)


def test_run_worker_timeout_kills_process_tree(tmp_path):
    """Run worker timeout kills process tree."""
    workdir = tmp_path / "attempt"
    workdir.mkdir()
    (workdir / "program.py").write_text("# unused\n", encoding="utf-8")
    (workdir / "sleepy_worker.py").write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "child = os.fork()\n"
        "if child == 0:\n"
        "    while True:\n"
        "        time.sleep(0.2)\n"
        "Path('grandchild.pid').write_text(str(child))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    tc = TuneConfig(
        spec=make_kernel(name="swi_glu"),
        output_dir=tmp_path / "out",
        device_id=0,
        worker_module="sleepy_worker",
        python_executable=sys.executable,
    )
    res = run_worker(workdir, 0.4, tc)
    assert res["stage"] == "timeout"
    gfile = workdir / "grandchild.pid"
    assert gfile.is_file()
    gpid = int(gfile.read_text(encoding="utf-8").strip())
    assert_process_gone(gpid)


def test_attempt_dir_label_uses_four_digits():
    """Attempt dir label uses four digits."""
    assert _attempt_dir_label("optuna", 0) == "optuna_t0000"
    assert _attempt_dir_label("optuna", 99) == "optuna_t0099"
    assert _attempt_dir_label("optuna", 100) == "optuna_t0100"
    assert _attempt_dir_label("optuna", 1000) == "optuna_t1000"
    assert _attempt_dir_label("", 12) == "t0012"
