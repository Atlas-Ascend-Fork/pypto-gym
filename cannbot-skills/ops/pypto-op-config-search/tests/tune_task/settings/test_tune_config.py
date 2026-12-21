# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""TuneConfig.from_env, CLI flags and NPU device-id parsing."""

from __future__ import annotations

import threading
import time


from helpers import parse_tune_args, write_toy_triple
from config_search.npu_pool import run_npu_pool
from config_search.tune_task import TuneConfig


def test_tune_config_from_env(monkeypatch, tmp_path):
    """Tune config from env."""
    monkeypatch.setenv("TILE_FWK_DEVICE_ID", "7")
    monkeypatch.setenv("PYPTO_OP_CONFIG_SEARCH_BUDGET", "3")
    monkeypatch.setenv("PYPTO_OP_CONFIG_SEARCH_EARLY_STOP_PCT", "12.5")
    impl, golden, test = write_toy_triple(tmp_path / "triple")
    out = tmp_path / "inside_repo_out"
    tc = TuneConfig.from_env(impl=impl, golden=golden, test=test, output_dir=out)
    assert tc.task == "toy"
    assert tc.device_id == 7
    assert tc.device_ids == (7,)
    assert tc.budget == 3
    assert tc.early_stop_pct == 12.5
    assert tc.out_dir == out.resolve()
    assert tc.workdir_root == tc.out_dir / "candidates"
    assert tc.reuse is True
    assert "hardware" not in vars(tc)  # Config construction is CPU-only.
    monkeypatch.setenv("PYPTO_OP_CONFIG_SEARCH_REUSE", "0")
    monkeypatch.setenv("PYPTO_OP_CONFIG_SEARCH_WORKER_TIMEOUT_S", "12")
    tc_fresh = TuneConfig.from_env(impl=impl, golden=golden, test=test, output_dir=out)
    assert tc_fresh.reuse is False
    assert tc_fresh.worker_timeout_s == 12.0


def test_cli_accepts_device_id_list():
    """The tune parser accepts a comma-separated --device-id list as a tuple."""
    args = parse_tune_args("--device-id", "0,1,2")
    assert args.device_id == (0, 1, 2)


def test_run_npu_pool_claims_atomically():
    """Run NPU pool claims atomically."""
    claimed = []
    lock = threading.Lock()
    jobs = list(range(6))

    def claim():
        """Claim the next job under the lock, or None when none are left."""
        with lock:
            if not jobs:
                return None
            return jobs.pop(0)

    def run(job, device_id):
        """Run one job on a device."""
        time.sleep(0.02)
        with lock:
            claimed.append((job, device_id))
        return job

    run_npu_pool((0, 1), claim_job=claim, run_job=run)
    assert sorted(c[0] for c in claimed) == list(range(6))
    assert {c[1] for c in claimed} == {0, 1}
