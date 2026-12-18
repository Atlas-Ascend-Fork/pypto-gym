# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Optional Ascend profiler stage that emits kernel-evo-style mutation ideas.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


def _environment(problem_dir: Path) -> dict[str, str]:
    """The worker's environment: the repository and the problem first on ``PYTHONPATH``, then what is there.
    """
    env = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[2]
    parts = [part for part in (str(repo_root), str(problem_dir), env.get("PYTHONPATH", "")) if part]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _worker_command(runner: str, candidate: Path, problem_dir: Path, out_dir: Path) -> list[str]:
    """The command line of one profiling worker.
    """
    return [
        sys.executable,
        "-m",
        "gigaevo.npu.profile_worker",
        "--runner",
        runner,
        "--candidate",
        str(candidate),
        "--problem-dir",
        str(problem_dir),
        "--out-dir",
        str(out_dir),
    ]


def _fresh_directory(out_dir: Path, runner: str) -> None:
    """Keep a previous attempt for diagnosis, and give the worker an empty directory.
    """
    if out_dir.exists():
        out_dir.rename(out_dir.parent / f"{runner}-previous-{time.time_ns()}")
    out_dir.mkdir(parents=True, exist_ok=True)


def _stop(process) -> None:
    """End a worker that ran out of time: terminate its process group, and kill it if that is not enough.
    """
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()


def _collect_output(process, out_dir: Path, remaining: float) -> None:
    """Wait for the worker for at most ``remaining`` seconds, then keep the ends of what it printed.
    """
    try:
        stdout, stderr = process.communicate(timeout=remaining)
    except subprocess.TimeoutExpired:
        _stop(process)
        raise
    (out_dir / "stdout.txt").write_text(stdout[-12000:], encoding="utf-8")
    (out_dir / "stderr.txt").write_text(stderr[-12000:], encoding="utf-8")


def _worker_summary(process, summary_path: Path, runner: str) -> dict[str, Any]:
    """The summary the worker wrote; a worker that exited badly, or wrote none, failed.
    """
    if not summary_path.exists():
        return {
            "status": "failed",
            "source": runner,
            "error": f"worker exit {process.returncode}; no summary.json",
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if process.returncode != 0 and summary.get("status") == "completed":
        return {
            "status": "failed",
            "source": runner,
            "error": f"worker exit {process.returncode}",
        }
    return summary


def _profile_one(command, out_dir: Path, env: dict, remaining: float, runner: str) -> dict[str, Any]:
    """Run one profiling worker and give its summary; a failure of the run is the summary's error.
    """
    summary_path = out_dir / "summary.json"
    try:
        process = subprocess.Popen(
            command,
            cwd=out_dir,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        _collect_output(process, out_dir, remaining)
        return _worker_summary(process, summary_path, runner)
    except subprocess.TimeoutExpired:
        return {
            "status": "failed",
            "source": runner,
            "error": f"profiler timed out after {remaining:.0f}s",
        }
    except Exception as exc:
        return {
            "status": "failed",
            "source": runner,
            "error": f"{type(exc).__name__}: {exc}",
        }


def collect_profile_report(
    *,
    candidate: Path,
    problem_dir: Path,
    artifact_dir: Path,
    runners: tuple[str, ...],
    timeout: float,
) -> dict[str, Any]:
    """The stage's profiler tool call; raw data remains in artifact_dir.

    The workers share one time budget: each gets what is left of ``timeout`` when it starts.
    """
    env = _environment(problem_dir)
    deadline = time.monotonic() + timeout
    results: dict[str, Any] = {}
    for runner in runners:
        out_dir = artifact_dir / runner
        _fresh_directory(out_dir, runner)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            results[runner] = {
                "status": "failed",
                "source": runner,
                "error": "profiler budget exhausted",
            }
            continue
        command = _worker_command(runner, candidate, problem_dir, out_dir)
        results[runner] = _profile_one(command, out_dir, env, remaining, runner)
    report = {
        "schema_version": 2,
        "status": "completed"
        if all(item.get("status") == "completed" for item in results.values())
        else "failed",
        "runners": results,
    }
    (artifact_dir / "profile_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


async def inspect_capture(model_call, messages, artifact_dir, historical_captures):
    """Inspect raw data from the selected source and explicitly registered ancestors.
    """
    from langchain_core.messages import HumanMessage, ToolMessage

    from gigaevo.npu.profile_tools import PROFILE_TOOLS, ProfileArtifactTools

    access = ProfileArtifactTools(artifact_dir, historical_captures)
    audit_path = artifact_dir / "profile_tool_calls.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else []
    messages.append(
        HumanMessage(
            content=(
                "Inspect supporting artifacts using read-only tools as needed. Current facts "
                "belong to the selected source. Historical capture facts require a fresh binding."
            )
        )
    )
    for _ in range(16):
        response = await model_call(messages, tools=PROFILE_TOOLS)
        messages.append(response)
        if not response.tool_calls:
            break
        for call in response.tool_calls:
            try:
                result = access.call(call["name"], call["args"])
            except (KeyError, OSError, ValueError, TypeError) as exc:
                result = {"error": str(exc)}
            messages.append(
                ToolMessage(content=json.dumps(result), tool_call_id=call["id"])
            )
            audit.append(
                {"name": call["name"], "arguments": call["args"], "result": result}
            )
        audit_path.write_text(json.dumps(audit, indent=2))
    return messages
