# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The L2 flush, run under no_grad: sized from the L2 of the device's own platform description.

bootstrap_runtime.sh records that size, and without the record the measurer reads the description itself.
"""

import json

import pytest
import torch

from gigaevo.npu import tile_helpers
from gigaevo.npu.pypto_devspan import (
    _FLUSH_MIN_BYTES,
    _flush_l2,
    _flush_numel,
    _l2_bytes,
    _runtime_env_file,
)

MB = 1024 * 1024


def test_runtime_env_is_looked_up_inside_the_runtime_not_next_to_a_temp_dir():
    path = _runtime_env_file()
    assert path.endswith("/_runtime/runtime_env.json")
    assert "/gigaevo/npu/" not in path


class _Description:
    """A stand-in for what ``find_l2_bytes`` returns: the L2 the description states, or nothing.
    """

    def __init__(self, l2=None, stated=True):
        self.l2, self.stated = l2, stated

    def read(self):
        if not self.stated:
            raise LookupError(
                "the CANN toolkit has no platform description named for 'Ascend910B4' "
                "(looked under /toolkit)"
            )
        return self.l2, "/toolkit/aarch64-linux/data/platform_config/Ascend910B4.ini"


def no_record(tmp_path, monkeypatch, description):
    """No record anywhere, and the device's description as given: the path of the absent record.
    """
    monkeypatch.setattr(tile_helpers, "find_l2_bytes", lambda device=None, roots=None: description.read())
    return str(tmp_path / "absent.json")


def test_without_the_record_the_size_is_read_from_the_devices_own_description(tmp_path, monkeypatch):
    assert _l2_bytes(no_record(tmp_path, monkeypatch, _Description(96 * MB))) == 96 * MB


def test_the_recorded_l2_of_the_target_device_is_used(tmp_path, monkeypatch):
    def not_asked(device=None, roots=None):  # the record is there: the device's own description must not be read
        return _Description(96 * MB).read()

    monkeypatch.setattr(tile_helpers, "find_l2_bytes", not_asked)
    env = tmp_path / "runtime_env.json"
    for recorded in (0, 96 * MB, 112 * MB, 128 * MB, 192 * MB, 300 * MB):
        env.write_text(json.dumps({"l2_bytes": recorded}))
        assert _l2_bytes(str(env)) == recorded


def test_an_unusable_record_falls_back_to_the_description(tmp_path, monkeypatch):
    absent = no_record(tmp_path, monkeypatch, _Description(96 * MB))
    env = tmp_path / "runtime_env.json"
    for content in ("", "[]", "{}", '{"l2_bytes": "big"}', '{"l2_bytes": null}'):
        env.write_text(content)
        assert _l2_bytes(str(env)) == 96 * MB
    assert _l2_bytes(absent) == 96 * MB


def test_a_device_no_description_states_an_l2_for_is_refused_and_nothing_is_assumed(tmp_path, monkeypatch):
    with pytest.raises(LookupError, match="no platform description named for"):
        _l2_bytes(no_record(tmp_path, monkeypatch, _Description(stated=False)))


def test_the_flush_covers_a_device_with_half_the_l2_as_well():
    """A chip of the family with 96 MiB and one with 192 MiB: the floor flushes both.
    """
    assert _flush_numel(96 * MB) == _flush_numel(192 * MB) == _FLUSH_MIN_BYTES // 4


def test_the_measurer_types_no_l2_of_its_own():
    """Only the record and the device's description say how large the L2 is.
    """
    import gigaevo.npu.pypto_devspan as m

    assert not [n for n in vars(m) if n.startswith("_L2_")]


def test_flush_is_twice_the_l2_with_a_384mb_floor():
    assert _FLUSH_MIN_BYTES == 384 * MB
    assert _flush_numel(112 * MB) == _flush_numel(192 * MB) == _FLUSH_MIN_BYTES // 4
    assert _flush_numel(300 * MB) == 600 * MB // 4


def test_the_flush_runs_under_no_grad(monkeypatch):
    """``sum`` is an autograd op: the flush must not run through autograd.
    """
    npu = getattr(torch, "npu", None)
    if npu is None:
        pytest.skip("torch_npu not installed")
    grad_mode = {}
    real_sum = torch.Tensor.sum

    def randn(*args, **kwargs):
        grad_mode["randn"] = torch.is_grad_enabled()
        return torch.ones(4)  # 16 bytes instead of the 384 MB sweep buffer

    def sum_(self, *args, **kwargs):
        grad_mode["sum"] = torch.is_grad_enabled()
        return real_sum(self, *args, **kwargs)

    monkeypatch.setattr(torch, "randn", randn)
    monkeypatch.setattr(torch.Tensor, "sum", sum_)
    monkeypatch.setattr(npu, "synchronize", lambda *args, **kwargs: None)
    assert torch.is_grad_enabled()  # the worker does not disable grad globally
    _flush_l2(torch.device("cpu"))
    assert grad_mode == {"randn": False, "sum": False}
    assert torch.is_grad_enabled()  # and the flush leaves the mode as it found it
