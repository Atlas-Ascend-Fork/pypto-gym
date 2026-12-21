# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Optuna checkpoint handling: corrupt, empty, resumed and custom paths."""

from __future__ import annotations

import json

import pytest

from helpers import RICH_IMPL, make_tc, toy_tc
from fake_search import counting_evaluator, run_fake_optuna
from config_search.ledger import LedgerError


def test_corrupt_checkpoint_refuses_optuna(tmp_path):
    """Corrupt checkpoint refuses Optuna."""
    tc = make_tc(tmp_path, budget=2)
    tc.out_dir.mkdir(parents=True, exist_ok=True)
    (tc.out_dir / "search_ledger.json").write_text("{not json", encoding="utf-8")
    ev, _state = counting_evaluator()
    with pytest.raises(LedgerError, match="corrupt"):
        run_fake_optuna(tc, ev, tmp_path, "opt.log")


def test_optuna_resume_mid_warmup(tmp_path):
    """Optuna resume mid warmup."""
    tc = toy_tc(tmp_path, RICH_IMPL, budget=4)
    ev, state = counting_evaluator()
    first = run_fake_optuna(tc, ev, tmp_path, "opt1.log")
    ledger_path = tc.out_dir / "search_ledger.json"
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    reset = 0
    for entry in payload["entries"]:
        if entry.get("status") != "ok":
            continue
        if reset >= 2:
            break
        entry["status"] = "pending"
        entry["valid"] = None
        entry["device_span_us"] = None
        entry["error"] = None
        reset += 1
    assert reset == 2
    ledger_path.write_text(json.dumps(payload), encoding="utf-8")

    state["n"] = 0
    second = run_fake_optuna(tc, ev, tmp_path, "opt2.log")
    assert second["checkpoint_source"] == "resume"
    assert state["n"] == 2
    assert second["valid_measurements"] == first["valid_measurements"]
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert sum(1 for e in payload["entries"] if e["status"] == "ok") >= 2
