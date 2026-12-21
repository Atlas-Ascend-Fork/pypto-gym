# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Optuna driver with a fake evaluator (no NPU)."""

from __future__ import annotations

import json
import threading
import time

from helpers import make_tc, swi_glu_tc
from fake_search import (
    constant_evaluator,
    counting_evaluator,
    fake_evaluator_factory,
    measurement_row,
    run_fake_optuna,
)
from config_search.search_space import build_search_seeds, configs_equivalent
from config_search.tune_task.bookkeeping import _optuna_n_trials
from config_search.tune_task.search.optuna.codec import _OptunaCodec, _tell_study
from config_search.tune_task.search.optuna.driver import _load_optuna, _make_sampler
from config_search.tune_task.settings.constants import OPTUNA_N_TRIALS_CAP
from config_search.tune_task.space.history import HISTORY_FIELDS
from config_search.tune_task.space.resolved import _get_resolved_space


def test_optuna_ask_tell_with_one_fixed_categorical():
    """Exercise the driver's positional ask call during startup and TPE sampling."""
    optuna, tpe_sampler = _load_optuna()
    sampler, _, _ = _make_sampler(tpe_sampler, seed=42, n_startup=1, multivariate=False)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    codec = _OptunaCodec({"vec_nbuffer": [1, 2]})

    for cost in (2, 1):
        trial = study.ask(codec.distributions)
        assert codec.to_cfg(trial.params)["vec_nbuffer"] in (1, 2)
        _tell_study(study, trial, cost)

    assert [t.state for t in study.trials] == [optuna.trial.TrialState.COMPLETE] * 2
    assert study.best_trial.number == 1


def test_run_optuna_with_fake_evaluator(tmp_path):
    """A four-candidate Optuna run records history fields and a monotone best-so-far."""
    # thresholds set high so no early-stop -> full budget runs.
    tc = make_tc(tmp_path)
    ev = fake_evaluator_factory(start=1000.0, step=100.0)
    result = run_fake_optuna(tc, ev, tmp_path, baseline_span=1410.88)
    assert result["method"] == "optuna"
    assert result["candidates_evaluated"] == tc.budget
    for t in result["trials"]:
        for f in HISTORY_FIELDS:
            assert f in t, f"missing history field {f}"
        assert t["task"] == "swi_glu"
    bests = [t["best_so_far_us"] for t in result["trials"]]
    # strictly decreasing spans -> monotone non-increasing best_so_far.
    assert all(bests[i] >= bests[i + 1] for i in range(len(bests) - 1))
    assert result["best"] is not None
    assert result["best"]["device_span_us"] <= 1000.0
    log = tmp_path / "optuna.log"
    assert log.is_file() and log.read_text().strip() != ""
    assert result["n_jobs"] == 1
    assert result["device_ids"] == [0]


def test_run_optuna_parallel_uses_all_devices_and_warmup_first(tmp_path):
    """Two devices run in parallel and the warm-up seeds are evaluated first."""
    tc = make_tc(tmp_path, device_ids=(0, 1), budget=6)
    resolved = _get_resolved_space(tc.spec, tc=tc)
    seeds = build_search_seeds(resolved, heuristic_tiles=False, rng_seed=tc.optuna_seed, n_random=None)
    lock = threading.Lock()
    started = []
    devices_seen = []
    active = {"n": 0, "max": 0}

    def ev(cfg, label, timeout_s, device_id=None):
        """Sleep briefly while tracking concurrency and the devices used."""
        with lock:
            started.append(dict(cfg))
            devices_seen.append(device_id)
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
        time.sleep(0.04)
        with lock:
            n = len(started)
            active["n"] -= 1
            span = 1000.0 - 10.0 * n
        return measurement_row(cfg, label, span, aiv_span_us=2.0)

    result = run_fake_optuna(tc, ev, tmp_path, baseline_span=1410.88)
    assert result["n_jobs"] == 2
    assert result["device_ids"] == [0, 1]
    assert set(devices_seen) == {0, 1}
    assert active["max"] >= 2
    n_seeds = len(seeds)
    assert n_seeds >= 1
    prefix = started[: min(n_seeds, len(started))]
    for cfg in prefix:
        assert any(configs_equivalent(cfg, seed["config"]) for seed in seeds)
    kinds = [t.get("seed_kind") for t in result["trials"]]
    assert any(k != "sampled" for k in kinds)
    assert result["candidates_evaluated"] == tc.budget


def test_optuna_n_trials_capped_for_huge_space(tmp_path):
    """The number of Optuna trials grows with the space but is capped."""
    tc = swi_glu_tc(tmp_path, budget=4)
    assert _optuna_n_trials(tc, 40) == 320  # max(4*16, 40*8, 128)
    assert _optuna_n_trials(tc, 18_895_680) == OPTUNA_N_TRIALS_CAP


def test_optuna_passes_n_startup_trials_into_sampler(tmp_path):
    """A budget above the startup count uses the TPE sampler with that startup count."""
    tc = make_tc(tmp_path, budget=8, optuna_n_startup_trials=3)
    result = run_fake_optuna(tc, constant_evaluator(), tmp_path, "opt.log")
    assert result["n_startup_trials"] == 3
    assert result["sampler_mode"] == "tpe"
    assert result["sampler"] == "TPESampler"


def test_optuna_labels_random_when_budget_at_or_below_startup(tmp_path):
    """A budget not above the startup count is labelled random with a warning."""
    tc = make_tc(tmp_path, optuna_n_startup_trials=10)
    result = run_fake_optuna(tc, constant_evaluator(), tmp_path, "opt.log")
    assert result["sampler_mode"] == "random"
    assert result["optuna_startup_warning"] is not None


def test_optuna_first_trial_is_baseline_seed(tmp_path):
    """The first evaluated candidate is the baseline seed."""
    tc = make_tc(tmp_path)
    resolved = _get_resolved_space(tc.spec, tc=tc)
    seeds = build_search_seeds(resolved)
    assert seeds[0]["kind"] == "baseline"
    seen = []
    inner = constant_evaluator()

    def ev(cfg, label, timeout):
        """Record the config and delegate to the constant evaluator."""
        seen.append(dict(cfg))
        return inner(cfg, label, timeout)

    result = run_fake_optuna(tc, ev, tmp_path, "opt.log")
    assert seen
    assert configs_equivalent(seen[0], seeds[0]["config"])
    assert result["trials"][0]["seed_kind"] == "baseline"
    assert result["search_seeds"][0]["kind"] == "baseline"


def test_optuna_writes_console_log(tmp_path):
    """A run writes console.log and a ledger whose entries carry known statuses."""
    tc = make_tc(tmp_path, budget=2)
    ev, _state = counting_evaluator()
    run_fake_optuna(tc, ev, tmp_path, "opt.log")
    console = tc.out_dir / "console.log"
    assert console.is_file()
    text = console.read_text(encoding="utf-8")
    assert "trial " in text
    payload = json.loads((tc.out_dir / "search_ledger.json").read_text())
    assert any(e["status"] == "ok" for e in payload["entries"])
    assert all(e["status"] in ("pending", "timeout", "oom", "ok", "error") for e in payload["entries"])
