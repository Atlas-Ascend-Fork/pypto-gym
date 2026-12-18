# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""`run.py` drives the profile-guided search from the configuration it composed.

Nothing here touches a device or a real endpoint: the search is either stopped by the
run directory's lock, or refused before it is built.
"""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
import pytest

from gigaevo.config.resolvers import register_resolvers
from gigaevo.npu.pypto_devspan import PyptoDevspanMeasurer
from gigaevo.npu.pypto_devspan_dynamic import PyptoDevspanDynamicMeasurer
from gigaevo.npu.rewrite_search import (
    ProfileSearch,
    fitness_measurer,
    run_profile_guided,
)

ROOT = Path(__file__).resolve().parents[2]
PROBLEM = "pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax"
CANN = "gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer"
SWIMLANE = "gigaevo.npu.pypto_devspan.PyptoDevspanMeasurer"
DEAD_ENDPOINT = "http://127.0.0.1:1/v1"
LAUNCH = [  # the skill's launch line, up to the keys under test
    f"problem.name={PROBLEM}",
    "pipeline=pypto_tune",
    "memory=none",
    "llm=api",
]


def config(*overrides):
    """What `run.py` composes for a launch from the runtime root.
    """
    register_resolvers()
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg = compose(config_name="config", overrides=[*LAUNCH, *overrides])
    # `hydra:runtime.cwd`, hence `problem.dir`, resolves only inside a running app; a
    # launch from the runtime root finds the problem there.
    cfg.problem.dir = str(ROOT / "problems" / PROBLEM)
    return cfg


@pytest.fixture
def launch_env(monkeypatch):
    """What a launch needs from the environment: no real key, no proxy, device 0.
    """
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    for name in ("OPENAI_BASE_URL", "PYPTO_PERF_SKILL_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("TILE_FWK_DEVICE_ID", "0")
    # The search publishes the golden module and its lock file; undo both afterwards.
    golden_was_loaded, golden = "golden" in sys.modules, sys.modules.get("golden")
    lock_was_unset = "GIGAEVO_NPU_LOCK_FILE" not in os.environ
    yield
    if golden_was_loaded:
        sys.modules["golden"] = golden
    else:
        sys.modules.pop("golden", None)
    if lock_was_unset:
        os.environ.pop("GIGAEVO_NPU_LOCK_FILE", None)


@pytest.fixture
def sibling_skill(tmp_path):
    """The files of the sibling skill that the profiler arm's manifest hashes.
    """
    from gigaevo.npu.profile_interpretation import _FILES

    for relative in _FILES.values():
        path = tmp_path / "skill" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n")
    return tmp_path / "skill"


def test_fitness_is_the_pipeline_measurer(launch_env):
    cfg = config("pypto_atol=2e-3", "pypto_rtol=7.8125e-3")
    measurer = fitness_measurer(cfg)
    assert measurer.__class__ is PyptoDevspanMeasurer  # the swimlane one is the default
    assert measurer.atol == 2e-3
    assert measurer.rtol == 7.8125e-3
    assert measurer.pypto_warmup_iters == 2  # the measurers' default: the config carries no copy
    assert measurer.pypto_flush_l2 is True
    assert measurer.pypto_reference_baseline == f"{cfg.problem.dir}/initial_programs/baseline.py"


def test_the_cann_only_option_follows_the_launch_line(launch_env):
    cann = fitness_measurer(config(f"pypto_measurer_target={CANN}"))
    assert cann.__class__ is PyptoDevspanDynamicMeasurer
    assert cann.pypto_flush_l2 is True
    for target, kind in ((SWIMLANE, PyptoDevspanMeasurer), (CANN, PyptoDevspanDynamicMeasurer)):
        slower_warmup = fitness_measurer(
            config(
                f"pypto_measurer_target={target}",
                "+dag_blueprint.nodes.CallProgramFunction.worker_side_eval.pypto_warmup_iters=3",
            )
        )
        assert slower_warmup.__class__ is kind
        assert slower_warmup.pypto_warmup_iters == 3  # one knob for both measurers


def test_the_search_is_built_from_the_run_settings(launch_env, tmp_path):
    """One launch line: what the engine would use is what the search gets.
    """
    cfg = config(
        "pypto_profile_arm=control",
        "max_mutants=4",
        "model_name=chosen-model",
        f"llm_base_url={DEAD_ENDPOINT}",
        "llm_reasoning_effort=high",
        "max_tokens=4321",
        "pypto_atol=2e-3",
    )
    study = ProfileSearch.from_config(
        cfg, tmp_path / "run", ["max_mutants=4", "model_name=chosen-model"]
    )
    assert study.args.candidates == cfg.max_mutants == 4
    assert study.args.atol == study.measurer.atol == 2e-3
    assert study.problem == Path(str(cfg.problem.dir)).resolve()
    assert study.measurer.pypto_readonly_input_keys == study.golden.READONLY_INPUT_KEYS
    assert study.llm_settings["model"] == "chosen-model"
    assert study.llm_settings["base_url"] == DEAD_ENDPOINT
    assert study.llm_settings["max_tokens"] == 4321
    assert study.llm_settings["extra_body"] == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }
    assert "api_key" not in study.llm_settings
    protocol = json.loads((tmp_path / "run" / "protocol.json").read_text())
    assert protocol["command_overrides"] == ["max_mutants=4", "model_name=chosen-model"]
    assert protocol["budget"] == 4
    assert protocol["atol"] == 2e-3
    assert protocol["llm"] == study.llm_settings


def test_the_search_reads_the_model_node_the_router_is_built_from(
    launch_env, tmp_path, monkeypatch
):
    """`llm._target_` (the router) takes `llm.models`; the search is handed `llm.models[0]`.
    """
    from omegaconf import OmegaConf

    import gigaevo.npu.rewrite_search as search

    cfg = config("pypto_profile_arm=control", "max_mutants=1", f"llm_base_url={DEAD_ENDPOINT}")
    handed = {}

    def record(node):
        handed.update(OmegaConf.to_container(node, resolve=True))
        return object(), {}

    monkeypatch.setattr(search, "model_from_config", record)
    study = ProfileSearch.from_config(cfg, tmp_path / "run")
    assert handed["base_url"] == DEAD_ENDPOINT
    assert handed == OmegaConf.to_container(cfg.llm.models[0], resolve=True)
    assert study.model is not None


def test_the_profiler_arm_reads_the_sibling_skill_the_launch_line_names(
    launch_env, tmp_path, sibling_skill
):
    cfg = config("max_mutants=0", f"pypto_profile_skill_dir={sibling_skill}")
    study = ProfileSearch.from_config(cfg, tmp_path / "run")
    assert study.args.arm == "profiler"
    assert study.args.skill_dir == sibling_skill
    assert study.model is None  # a budget of zero only probes the seed: no model
    manifest = json.loads((tmp_path / "run" / "protocol.json").read_text())["native_skill"]
    assert all((sibling_skill / relative).is_file() for relative in manifest)
    assert len(manifest) >= 5

    monkey = pytest.MonkeyPatch()
    try:
        monkey.setenv("PYPTO_PERF_SKILL_DIR", str(sibling_skill))
        assert config("max_mutants=0").pypto_profile_skill_dir == str(sibling_skill)
    finally:
        monkey.undo()


def test_the_profiler_arm_refuses_to_start_without_the_sibling_skill(launch_env, tmp_path):
    (tmp_path / "run").mkdir()
    cfg = config()
    assert cfg.pypto_profile_guidance == "on"
    assert cfg.pypto_profile_arm == "profiler"
    with pytest.raises(ValueError, match="pypto_profile_skill_dir"):
        run_profile_guided(cfg, tmp_path / "run")
    failure = json.loads((tmp_path / "run" / "failure.json").read_text())
    assert failure["type"] == "ValueError"
    assert "pypto_profile_skill_dir" in failure["error"]
    assert not (tmp_path / "run" / "protocol.json").exists()  # nothing was started


def test_a_negative_budget_is_refused_before_anything_is_built(launch_env, tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(ValueError, match="nonnegative budget"):
        run_profile_guided(config("pypto_profile_arm=control", "max_mutants=-1"), tmp_path / "run")
    assert json.loads((tmp_path / "run" / "failure.json").read_text())["type"] == "ValueError"
    assert not (tmp_path / "run" / "protocol.json").exists()


def test_a_held_run_directory_is_refused_and_named(launch_env, tmp_path):
    """A second launch on a run directory must not interleave with the first.
    """
    (tmp_path / "run").mkdir()
    with (tmp_path / "run" / ".run.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="holds") as caught:
            run_profile_guided(config("pypto_profile_arm=control", "max_mutants=0"), tmp_path / "run")
    assert str(tmp_path / "run") in str(caught.value)
    failure = json.loads((tmp_path / "run" / "failure.json").read_text())
    assert failure["type"] == "RuntimeError"
    assert json.loads((tmp_path / "run" / "status.json").read_text())["phase"] == "failed"


def run_py(run_dir, *overrides):
    """`python run.py …` as the skill launches it: no reachable endpoint, and a device
    id no host has, so that even a missed stop could not reach a card.
    """
    env = {
        **os.environ,
        "OPENAI_API_KEY": "dummy",
        "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1",
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
        "TILE_FWK_DEVICE_ID": "99",
    }
    env.pop("OPENAI_BASE_URL", None)
    env.pop("PYPTO_PERF_SKILL_DIR", None)
    return subprocess.run(
        [sys.executable, "run.py", *LAUNCH, *overrides, f"hydra.run.dir={run_dir}"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_run_py_hands_its_launch_line_to_the_search(tmp_path):
    """The real entry point builds the search from the command line; the run directory's
    lock then stops it before any device or model work.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with (run_dir / ".run.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        proc = run_py(
            run_dir,
            "pypto_profile_arm=control",
            # The search ignores the memory preset. Should the dispatch ever fail, the
            # engine path stops at this guard instead of starting a run.
            "memory=v2",
            "max_mutants=4",
            "model_name=chosen-model",
            f"llm_base_url={DEAD_ENDPOINT}",
            "llm_reasoning_effort=high",
            "max_tokens=4321",
            "pypto_atol=2e-3",
        )
    assert proc.returncode != 0, proc.stdout + proc.stderr
    failure = json.loads((run_dir / "failure.json").read_text())
    assert ".run.lock" in failure["error"]
    status = json.loads((run_dir / "status.json").read_text())
    assert status["phase"] == "failed"
    assert status["budget"] == 4  # the search ran, with nothing named `pypto_profile_guidance`
    protocol = json.loads((run_dir / "protocol.json").read_text())
    assert "max_mutants=4" in protocol["command_overrides"]
    assert "pypto_atol=2e-3" in protocol["command_overrides"]
    assert protocol["atol"] == 2e-3
    assert protocol["llm"]["model"] == "chosen-model"
    assert protocol["llm"]["base_url"] == DEAD_ENDPOINT
    assert protocol["llm"]["max_tokens"] == 4321
    assert protocol["llm"]["extra_body"]["reasoning_effort"] == "high"
    assert "api_key" not in protocol["llm"]
    assert (run_dir / ".hydra" / "overrides.yaml").is_file()  # the run dir is Hydra's


def test_run_py_leaves_the_engine_path_only_when_guidance_is_off(tmp_path):
    """`pypto_profile_guidance=off` is `run.py`'s own path. The engine stops there at its
    memory/pipeline guard — its first check — before any device or model work.
    """
    off = run_py(tmp_path / "off", "pypto_profile_guidance=off", "memory=v2")
    assert off.returncode != 0, off.stdout + off.stderr
    assert "does not read external memory cards" in off.stderr
    assert not (tmp_path / "off" / "failure.json").exists()  # the search never ran
