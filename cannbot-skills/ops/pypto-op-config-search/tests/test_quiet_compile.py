# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Quiet compile: worker environment changes, and per-stage wall times of an attempt."""

from __future__ import annotations

import json
import os
from pathlib import Path

from config_search import quiet_compile, stage_times


def _noisy_override():
    """Return a synthetic single-key override for config-patching tests."""
    return {"noisy": False}


def test_switch_is_off_unless_the_flag_is_set():
    """Quiet compile stays disabled unless the env switch is truthy."""
    assert not quiet_compile.quiet_compile_enabled({})
    assert not quiet_compile.quiet_compile_enabled({quiet_compile.ENV_FLAG: "0"})
    assert quiet_compile.quiet_compile_enabled({quiet_compile.ENV_FLAG: "1"})


def test_apply_sets_log_level_and_a_patched_config_copy(tmp_path, monkeypatch):
    """Applying quiet compile sets host log level and writes an isolated config copy."""
    source = tmp_path / "tile_fwk_config.json"
    source.write_text(json.dumps({"a": {"noisy": True, "keep": 3}, "b": {"c": {"noisy": True}}}), encoding="utf-8")
    monkeypatch.setattr(quiet_compile, "quiet_config_overrides", _noisy_override)
    env = {quiet_compile.CONFIG_ENV: str(source)}
    applied = quiet_compile.apply_quiet_compile(env, tmp_path / "scratch")
    assert env.get(quiet_compile.LOG_LEVEL_ENV) == quiet_compile.QUIET_LOG_LEVEL
    cfg_path = applied.get(quiet_compile.CONFIG_ENV)
    assert cfg_path is not None
    patched = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    assert patched == {"a": {"noisy": False, "keep": 3}, "b": {"c": {"noisy": False}}}
    original = json.loads(source.read_text(encoding="utf-8"))
    assert original.get("a", {}).get("noisy") is True


def test_no_overrides_leaves_the_config_alone(tmp_path, monkeypatch):
    """When override map is empty, quiet compile leaves TILEFWK_CONFIG_PATH unset."""
    monkeypatch.setattr(quiet_compile, "quiet_config_overrides", dict)
    env: dict[str, str] = {}
    applied = quiet_compile.apply_quiet_compile(env, tmp_path)
    assert quiet_compile.CONFIG_ENV not in applied and quiet_compile.CONFIG_ENV not in env


def test_stage_durations_follow_markers_and_file_times(tmp_path):
    """Stage durations follow the golden-first step markers and compiler artifact mtimes."""
    out = tmp_path / "output" / "output_x"
    (out / "kernel_aicore").mkdir(parents=True)
    files = {
        "program.json": 170.0,
        "kernel_aicore/k.o": 184.0,
        "tilefwk_L1_prof_data.json": 186.0,
        "merged_swimlane.json": 196.0,
    }
    for name, mtime in files.items():
        (out / name).write_text("x", encoding="utf-8")
        os.utime(out / name, (mtime, mtime))
    (tmp_path / "metrics.json").write_text("{}", encoding="utf-8")
    os.utime(tmp_path / "metrics.json", (199.0, 199.0))
    stdout = (
        "[config-search step] make inputs t=0.0s wall=110.000\n"
        "[config-search step] golden warmup t=1.5s wall=111.500\n"
        "[config-search step] kernel call (JIT compile + profiled run) t=2.0s wall=112.000\n"
        "[config-search step] precision check t=87.0s wall=197.000\n"
        "[config-search step] perf-analyzer t=88.0s wall=198.000\n"
    )
    stages = stage_times.collect_stage_times(tmp_path, 100.0, 201.0, stdout)
    assert stages == {
        "startup_imports": 10.0,
        "make_inputs": 1.5,
        "golden_warmup": 0.5,
        "frontend_passes": 58.0,
        "codegen_kernel_compile": 14.0,
        "device_run": 2.0,
        "swimlane_merge": 10.0,
        "return_to_python": 1.0,
        "precision_check": 1.0,
        "perf_analyzer": 1.0,
        "teardown": 2.0,
        "total": 101.0,
    }
    assert json.loads((tmp_path / stage_times.STAGE_FILE).read_text(encoding="utf-8")) == stages


def test_a_timed_out_attempt_keeps_the_stages_it_reached(tmp_path):
    """A timed-out attempt still records the stages whose markers it reached."""
    stdout = "[config-search step] make inputs t=0.0s wall=105.000\n"
    stages = stage_times.stage_durations(100.0, 400.0, stage_times.step_wall_times(stdout), {})
    assert stages == {"startup_imports": 5.0, "teardown": 295.0, "total": 300.0}
