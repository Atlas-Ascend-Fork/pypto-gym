# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device-specific capabilities through inspection, tuning rules and cached measurements."""

import json
import sys
from dataclasses import asdict, replace

import pytest

from helpers import run_cli_script, toy_tc, write_rich_triple
from config_search.heuristic_tiles import choose_cube_tiles, cube_tile_candidates, score_cube_tile
from config_search.hw_profile import HardwareQueryError, query_device
from config_search.ledger import LedgerError, load_or_create
from config_search.onchip_memory import check
from config_search.tune_task.bookkeeping import _space_provenance
from config_search.tune_task.ledger_io.ledger import _ledger_identity
from config_search.tune_task.ledger_io.reuse import _reuse_identity_skip
from config_search.tune_task.space.resolved import _get_resolved_space


def test_probe_selects_device_and_queries_its_soc(tmp_path, monkeypatch):
    """Exercise the child interpreter, selection order, SDK keys and byte units."""
    (tmp_path / "torch_npu.py").write_text(
        "import os\n"
        "from types import SimpleNamespace\n"
        "def select(device):\n    global selected\n    selected = device\n"
        "def props(device):\n    assert selected == device == 7\n"
        "    assert os.environ['ASCEND_DEVICE_ID'] == os.environ['TILE_FWK_DEVICE_ID'] == str(device)\n"
        "    return SimpleNamespace(name='test-soc', cube_core_num=19)\n"
        "npu = SimpleNamespace(set_device=select, get_device_properties=props)\n"
    )
    package = tmp_path / "tbe" / "common"
    package.mkdir(parents=True)
    (package / "platform.py").write_text(
        "def set_current_compile_soc_info(soc):\n    global target\n    target = soc\n"
        "def get_soc_spec(key):\n    assert target == 'test-soc'\n"
        "    return {'UB_SIZE': 123456, 'L0A_SIZE': 45678, 'L0B_SIZE': 34567, 'L0C_SIZE': 98765}[key]\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    hw = query_device(7, sys.executable)
    assert hw.soc == "test-soc" and hw.cube_cores == 19
    assert hw.limits == {"UB": 123456, "L0A": 45678, "L0B": 34567, "L0C": 98765}
    with pytest.raises(HardwareQueryError, match="Cannot query NPU 0"):
        query_device(0, sys.executable)


def test_pool_queries_all_logical_devices_once_per_config(tmp_path, monkeypatch, hardware):
    """A shared space accepts matching hardware and rejects a smaller partition."""
    calls = []

    def probe(device, python):
        """A smaller logical partition shares the same SoC name."""
        calls.append(device)
        return replace(hardware, cube_cores=10) if device == 2 else hardware

    monkeypatch.setattr("config_search.hw_profile.query_device", probe)
    tc = toy_tc(tmp_path, device_id="5,3")
    assert tc.hardware == hardware
    assert tc.hardware == hardware
    assert calls == [5, 3]
    with pytest.raises(HardwareQueryError, match="NPU 2"):
        replace(tc, device_ids=(5, 2)).hardware


def test_256_kib_matmul_exceeds_128_kib_l0c(hardware):
    """At exactly 256 KiB the old profile admitted this matmul."""
    source = """import pypto

@pypto.frontend.jit()
def kernel(a: pypto.Tensor([256, 64], pypto.DT_FP16), b: pypto.Tensor([64, 256], pypto.DT_FP16)):
    pypto.set_cube_tile_shapes([256, 256], [64, 64], [256, 256])
    return pypto.matmul(a, b, pypto.DT_FP32)
"""
    larger = replace(hardware, l0c_max_size=256 * 1024)
    assert not check(source, hw=larger.limits)
    violation, = check(source, hw=hardware.limits)
    assert (violation["mem"], violation["need_bytes"], violation["limit"]) == ("L0C", 262144, 131072)
    tile = (256, 64, 256)
    assert tile in cube_tile_candidates(*tile, 2, hw=larger)
    assert tile not in cube_tile_candidates(*tile, 2, hw=hardware)
    m, _, n = choose_cube_tiles(*tile, in_dtype="fp16", hw=hardware)
    assert m * n * 4 <= hardware.l0c_max_size


def test_cube_count_drives_task_score(hardware):
    """Changing only the Cube count changes the task component of the same tile's score."""
    args = dict(m=320, k=16, n=16, in_bytes=2)
    tile = (16, 16, 16)  # 20 tasks fit exactly on the 20-core NPU
    score20 = score_cube_tile(tile, **args, hw=hardware)
    score24 = score_cube_tile(tile, **args, hw=replace(hardware, cube_cores=24))
    assert score20 > score24


@pytest.mark.parametrize("key", ["ub_bytes", "l0a_max_size", "l0b_max_size", "l0c_max_size", "cube_cores"])
def test_missing_reading_cannot_become_a_capacity(hardware, key):
    """The query rejects zero and absent values before the run can construct its space."""
    for value in (None, 0):
        with pytest.raises(ValueError, match=key):
            replace(hardware, **{key: value})


@pytest.mark.parametrize("old", [None, "910B", {"cube_cores": 24}, {"l0c_max_size": 262144}, {"soc": "other"}])
def test_ledger_and_result_reject_unverified_or_different_hardware(tmp_path, hardware, old):
    """Legacy measurements and changes in capacity, SKU or partition cannot be reused."""
    tc = toy_tc(tmp_path)
    resolved = _get_resolved_space(tc.spec, tc=tc)
    current = asdict(hardware)
    ident = _ledger_identity(tc, resolved, method="optuna")
    result = _space_provenance(tc.spec, resolved, tc=tc)
    assert result["hardware"] == ident["hardware"] == current
    saved = {**current, **old} if isinstance(old, dict) else old
    ledger = tmp_path / "search_ledger.json"
    load_or_create(ledger, identity={**ident, "hardware": saved}, warmup=[], budget=2)
    with pytest.raises(LedgerError, match="hardware mismatch"):
        load_or_create(ledger, identity=ident, warmup=[], budget=2)
    assert _reuse_identity_skip({**result, "hardware": saved}, resolved, tc) == "hardware mismatch"


def test_offline_inspection_and_missing_device(tmp_path, monkeypatch):
    """Only an explicit device preview needs the runtime. Tune fails before measuring."""
    (tmp_path / "torch_npu.py").write_text("raise ImportError('test runtime unavailable')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    impl, golden, test = write_rich_triple(tmp_path / "src")
    files = ("--impl", str(impl), "--golden", str(golden), "--test", str(test))
    for command in ("inspect-space", "validate-space"):
        run = run_cli_script(command, *files, "--json", "--heuristic-tiles")
        assert run.returncode == 0, run.stderr
        report = json.loads(run.stdout)
        assert report["valid"] and report["hardware"] is None
        assert report["pinned_by_heuristic"] and report["search_seeds"] == []
        assert any("--device-id" in warning for warning in report["warnings"])
    out = tmp_path / "run"
    run = run_cli_script("tune", *files, "--device-id", "3", "--output-dir", str(out))
    assert run.returncode == 1 and "Cannot query NPU 3" in run.stderr
    assert not (out / "search_ledger.json").exists()
