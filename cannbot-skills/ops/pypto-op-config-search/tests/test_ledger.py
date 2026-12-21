# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for the interruptible search ledger."""

from __future__ import annotations

import json

import pytest

from config_search.ledger import (
    LEDGER_KIND,
    LedgerError,
    classify_attempt,
    fingerprint,
    load_or_create,
)


def _ident(**overrides):
    """Ledger fingerprint of swi_glu at level 1 with ``overrides``."""
    base = fingerprint(
        task="swi_glu",
        option_level=1,
        heuristic_tiles=False,
        resolve_identifiers=True,
        impl_sha256="abc",
        search_space_keys=["unroll_list", "stitch_function_max_num"],
        search_space_shape=[4, 2],
        hardware={"soc": "test-soc", "cube_cores": 2},
        workload_sha256={"test_sha256": "1" * 64, "golden_sha256": "2" * 64, "helper_sha256": {}},
    )
    base.update(overrides)
    return base


def test_missing_and_empty_start_from_scratch(tmp_path):
    """Missing and empty start from scratch."""
    warmup = [
        {"kind": "baseline", "config": {"unroll_list": None}},
        {"kind": "cover", "config": {"unroll_list": 1}},
    ]
    missing = tmp_path / "missing.json"
    ledger, source = load_or_create(missing, identity=_ident(), warmup=warmup, budget=4)
    assert source == "new"
    assert [e["status"] for e in ledger.entries] == ["pending", "pending"]
    assert missing.is_file()

    empty = tmp_path / "empty.json"
    empty.write_text("\n", encoding="utf-8")
    ledger2, source2 = load_or_create(empty, identity=_ident(), warmup=warmup, budget=4)
    assert source2 == "new"
    assert len(ledger2.pending()) == 2


def test_resume_ignores_new_warmup(tmp_path):
    """Resume ignores new warmup."""
    path = tmp_path / "search_ledger.json"
    first, source = load_or_create(path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)
    assert source == "new"
    first.mark_done(0, valid=True, device_span_us=12.5, label="optuna_t00")
    assert first.entries[0]["status"] == "ok"

    second, source = load_or_create(
        path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 99}}], budget=8
    )
    assert source == "resume"
    assert len(second.entries) == 1
    assert second.entries[0]["config"] == {"a": 1}
    assert second.entries[0]["status"] == "ok"
    assert second.entries[0]["device_span_us"] == 12.5


def test_corrupt_json_refuses(tmp_path):
    """Corrupt JSON refuses."""
    path = tmp_path / "search_ledger.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(LedgerError, match="corrupt"):
        load_or_create(path, identity=_ident(), warmup=[], budget=4)


def test_wrong_kind_refuses(tmp_path):
    """Wrong kind refuses."""
    path = tmp_path / "search_ledger.json"
    path.write_text(
        json.dumps(
            {
                "kind": "nope",
                "version": 1,
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LedgerError, match="corrupt"):
        load_or_create(path, identity=_ident(), warmup=[], budget=4)


def test_incompatible_identity_refuses(tmp_path):
    """Incompatible identity refuses."""
    path = tmp_path / "search_ledger.json"
    load_or_create(path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)
    with pytest.raises(LedgerError, match="incompatible"):
        load_or_create(path, identity=_ident(task="other"), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)


def test_hardware_mismatch_refuses(tmp_path):
    """Hardware mismatch refuses."""
    path = tmp_path / "search_ledger.json"
    load_or_create(path, identity=_ident(hardware="910B"), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)
    with pytest.raises(LedgerError, match="hardware"):
        load_or_create(
            path, identity=_ident(hardware="A5"), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4
        )


def test_old_ledger_without_hardware_refuses_resume(tmp_path):
    """Old ledgers cannot identify the device that produced their measurements."""
    path = tmp_path / "search_ledger.json"
    first, source = load_or_create(path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)
    assert source == "new"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.pop("hardware", None)
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(LedgerError, match="hardware mismatch"):
        load_or_create(path, identity=_ident(), warmup=[], budget=4)


def test_force_new_overwrites(tmp_path):
    """Force new overwrites."""
    path = tmp_path / "search_ledger.json"
    load_or_create(path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)
    ledger, source = load_or_create(
        path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 2}}], budget=4, force_new=True
    )
    assert source == "new"
    assert ledger.entries[0]["config"] == {"a": 2}
    assert ledger.entries[0]["status"] == "pending"


def test_payload_kind_and_pending_to_done(tmp_path):
    """Payload kind and pending to done."""
    path = tmp_path / "search_ledger.json"
    ledger, _ = load_or_create(path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["kind"] == LEDGER_KIND
    assert raw["entries"][0]["status"] == "pending"
    row = ledger.append_pending(kind="sampled", config={"a": 2})
    assert row["status"] == "pending"
    ledger.mark_done(row["id"], valid=False, device_span_us=None, label="x", error="boom")
    assert ledger.entries[1]["status"] == "error"
    assert ledger.entries[1]["error"] == "boom"


def test_classify_attempt_ok_timeout_oom():
    """Classify attempt ok timeout OOM."""
    assert classify_attempt({"valid": True, "device_span_us": 12.5}) == "ok"
    assert (
        classify_attempt({"valid": False, "device_span_us": None, "error": "worker timeout 300s", "stage": "timeout"})
        == "timeout"
    )
    assert classify_attempt({"valid": False, "error": "std::bad_alloc: out of memory"}) == "oom"
    assert classify_attempt({"valid": False, "error": "py_compile: syntax"}) == "error"


def test_legacy_done_normalizes_to_ok(tmp_path):
    """Legacy done normalizes to ok."""
    path = tmp_path / "search_ledger.json"
    load_or_create(path, identity=_ident(), warmup=[{"kind": "baseline", "config": {"a": 1}}], budget=4)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["entries"][0]["status"] = "done"
    payload["entries"][0]["valid"] = True
    payload["entries"][0]["device_span_us"] = 3.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    ledger, source = load_or_create(path, identity=_ident(), warmup=[], budget=4)
    assert source == "resume"
    assert ledger.entries[0]["status"] == "ok"
