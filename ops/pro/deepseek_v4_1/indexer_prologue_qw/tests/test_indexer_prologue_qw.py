#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""IndexerPrologueQw golden tests; --mode selects the JIT or ACLNN entry."""

import os
import sys
from pathlib import Path

import pytest
import torch
import torch_npu

_THIS_DIR = Path(__file__).resolve().parent
_OP_DIR = _THIS_DIR.parent
for _path in (_THIS_DIR, _THIS_DIR / "assets", _OP_DIR / "op_kernel"):
    _path_str = str(_path)
    while _path_str in sys.path:
        sys.path.remove(_path_str)
    sys.path.insert(0, _path_str)

from op_caller import get_mode, get_op_caller  # noqa: E402
import indexer_prologue_qw_golden_cpu as golden  # noqa: E402
import indexer_prologue_qw_precision as verify  # noqa: E402

pytestmark = pytest.mark.soc("950")

_NAMES = ("x", "qr", "wqb", "ww", "descale_qr", "descale_wqb", "rope_sin", "rope_cos")
_FRACTAL_NZ = 29


def _device():
    device = torch.device(f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', '0'))}")
    torch.npu.set_device(device)
    return device


def _as_e4m3(args):
    out = list(args)
    out[1] = out[1].view(torch.float8_e4m3fn)
    out[2] = out[2].view(torch.float8_e4m3fn)
    return out


def _base_device_args(args, device):
    dev = [a.contiguous().to(device) for a in _as_e4m3(args)]
    dev[2] = torch_npu.npu_format_cast(dev[2], _FRACTAL_NZ)
    dev[3] = torch_npu.npu_format_cast(dev[3], _FRACTAL_NZ)
    return dev


def _as_e8m0(args):
    out = list(args)
    out[4] = out[4].view(torch.float8_e8m0fnu)
    out[5] = out[5].view(torch.float8_e8m0fnu)
    return out


def _case(t, seed, with_want=True):
    cpu_args, kwargs = golden.make_case(t, torch.device("cpu"), seed=seed)
    e4 = _as_e4m3(cpu_args)
    inputs = verify.IndexerPrologueQwInputs(
        softmax_scale=kwargs["softmax_scale"], **dict(zip(_NAMES, e4))
    )
    want = verify.indexer_prologue_qw_golden(inputs) if with_want else None
    return cpu_args, kwargs, inputs, want


_CHUNK_ROWS = 1024
_INDEX_OF = {t: i for i, (_, t) in enumerate(golden.P0_CASES)}

#: 性能目标 24 个 decode shape 的 (batch, seq)；T = batch * seq。
BATCHES = (1, 4, 6, 8, 12, 16, 24, 32, 48, 72, 96, 192)
SEQS = (5, 6)
_DECODE_CASES = tuple((batch, seq) for batch in BATCHES for seq in SEQS)


def _check_case(t, seed, device, chunk_rows=_CHUNK_ROWS):
    """构造一个 case，在设备上跑完整 ``T``，再按行分块与 CPU golden 比较。

    参数：``t`` 本 case 的 ``T``；``seed`` golden 的随机种子；``device`` 目标 NPU；
    ``chunk_rows`` 每次比较的行数上限。

    数据流：``golden.make_case`` 造输入 → 设备张量（``wqb``/``ww`` 转 FRACTAL_NZ；
    aclnn 模式另把 descale 视图转 E8M0）→ ``get_op_caller`` 调用当前模式入口 →
    逐块 ``verify.compare``。
    """
    cpu_args, kwargs = golden.make_case(t, torch.device("cpu"), seed=seed)
    e4_args = _as_e4m3(cpu_args)
    inputs = verify.IndexerPrologueQwInputs(
        softmax_scale=kwargs["softmax_scale"], **dict(zip(_NAMES, e4_args))
    )
    mode = get_mode()
    base = _base_device_args(cpu_args, device)
    dev = _as_e8m0(base) if mode == "aclnn" else base
    got = get_op_caller("indexer_prologue_qw")(
        *dev, softmax_scale=kwargs["softmax_scale"]
    )
    torch.npu.synchronize()
    got_cpu = tuple(o.cpu() for o in got)
    for start in range(0, t, chunk_rows):
        stop = min(t, start + chunk_rows)
        subset = verify.select_rows(inputs, slice(start, stop))
        want = verify.indexer_prologue_qw_golden(subset)
        verify.compare(tuple(o[start:stop] for o in got_cpu), want, subset)


@pytest.mark.parametrize(
    ("case_name", "t"), golden.P0_CASES, ids=[n for n, _ in golden.P0_CASES]
)
def test_precision_p0(case_name, t):
    _check_case(t, _INDEX_OF[t] + 1, _device())


@pytest.mark.parametrize(
    ("batch", "seq"), _DECODE_CASES, ids=[f"b{b}-s{s}" for b, s in _DECODE_CASES]
)
def test_precision_decode(batch, seq):
    """24 个性能目标 decode shape 的精度（与 perf 输入同一 seed 规则）。"""
    _check_case(batch * seq, 2026 + batch * 100003 + seq, _device())


@pytest.mark.parametrize(("t", "seed"), [(512, 13), (1024, 13)])
def test_golden(t, seed):
    device = _device()
    cpu_args, kwargs, inputs, want = _case(t, seed)
    mode = get_mode()
    base = _base_device_args(cpu_args, device)
    dev = _as_e8m0(base) if mode == "aclnn" else base
    got = get_op_caller("indexer_prologue_qw")(
        *dev, softmax_scale=kwargs["softmax_scale"]
    )
    torch.npu.synchronize()
    verify.compare(tuple(o.cpu() for o in got), want, inputs)


def _run_default_scale(t, seed, extra_rows=0):
    device = _device()
    cpu_args, kwargs, inputs, want = _case(t, seed)
    if extra_rows:
        extra = torch.randn((extra_rows, 5120), dtype=torch.float32) * 0.1
        cpu_args[0] = torch.cat([cpu_args[0].float(), extra], dim=0).to(torch.bfloat16)
    mode = get_mode()
    base = _base_device_args(cpu_args, device)
    dev = _as_e8m0(base) if mode == "aclnn" else base
    got = get_op_caller("indexer_prologue_qw")(*dev)
    torch.npu.synchronize()
    verify.compare(tuple(o.cpu() for o in got), want, inputs)


def test_softmax_scale_default():
    _run_default_scale(512, 13)


def test_extra_x_rows_ignored():
    _run_default_scale(512, 13, extra_rows=3)


@pytest.mark.skipif(get_mode() == "jit", reason="dtype-B contract is not exercised by the JIT wrapper")
def test_b_dtype_uint8():
    t, seed = 512, 13
    device = _device()
    cpu_args, kwargs, inputs, want = _case(t, seed)
    dev = [a.contiguous().to(device) for a in cpu_args]
    dev[2] = torch_npu.npu_format_cast(dev[2], _FRACTAL_NZ)
    dev[3] = torch_npu.npu_format_cast(dev[3], _FRACTAL_NZ)
    got = get_op_caller("indexer_prologue_qw")(
        *dev, softmax_scale=kwargs["softmax_scale"]
    )
    torch.npu.synchronize()
    verify.compare(tuple(o.cpu() for o in got), want, inputs)


@pytest.mark.skipif(get_mode() == "jit", reason="invalid-input checks use the ACLNN/Torch contract")
def test_rejects_t0():
    device = _device()
    cpu_args, kwargs, _, _ = _case(4, 3, with_want=False)
    dev = _as_e8m0(_base_device_args(cpu_args, device))
    for idx in (0, 1, 4, 6, 7):
        dev[idx] = dev[idx][:0]
    with pytest.raises(RuntimeError):
        get_op_caller("indexer_prologue_qw")(*dev, softmax_scale=kwargs["softmax_scale"])
        torch.npu.synchronize()


@pytest.mark.skipif(get_mode() == "jit", reason="invalid-input checks use the ACLNN/Torch contract")
def test_rejects_short_x():
    device = _device()
    cpu_args, kwargs, _, _ = _case(4, 3, with_want=False)
    cpu_args[0] = cpu_args[0][:3]
    dev = _as_e8m0(_base_device_args(cpu_args, device))
    with pytest.raises(RuntimeError):
        get_op_caller("indexer_prologue_qw")(*dev, softmax_scale=kwargs["softmax_scale"])
        torch.npu.synchronize()


@pytest.mark.skipif(get_mode() == "jit", reason="invalid-input checks use the ACLNN/Torch contract")
def test_rejects_bad_qr_dtype():
    device = _device()
    cpu_args, kwargs, _, _ = _case(4, 3, with_want=False)
    dev = _as_e8m0(_base_device_args(cpu_args, device))
    dev[1] = dev[1].float()
    with pytest.raises(RuntimeError):
        get_op_caller("indexer_prologue_qw")(*dev, softmax_scale=kwargs["softmax_scale"])
        torch.npu.synchronize()


@pytest.mark.skipif(get_mode() == "jit", reason="invalid-input checks use the ACLNN/Torch contract")
def test_rejects_bad_descale_shape():
    device = _device()
    cpu_args, kwargs, _, _ = _case(4, 3, with_want=False)
    dev = _as_e8m0(_base_device_args(cpu_args, device))
    dev[4] = dev[4][:, :, :1]
    with pytest.raises(RuntimeError):
        get_op_caller("indexer_prologue_qw")(*dev, softmax_scale=kwargs["softmax_scale"])
        torch.npu.synchronize()


@pytest.mark.skipif(get_mode() == "jit", reason="invalid-input checks use the ACLNN/Torch contract")
def test_rejects_non_nz_wqb():
    device = _device()
    cpu_args, kwargs, _, _ = _case(4, 3, with_want=False)
    dev = _as_e8m0(_base_device_args(cpu_args, device))
    dev[2] = _as_e4m3(cpu_args)[2].contiguous().to(device)
    with pytest.raises(RuntimeError):
        get_op_caller("indexer_prologue_qw")(*dev, softmax_scale=kwargs["softmax_scale"])
        torch.npu.synchronize()


def _device_case(t, seed):
    cpu_args, kwargs = golden.make_case(t, torch.device("cpu"), seed=seed)
    return _base_device_args(cpu_args, _device()), kwargs["softmax_scale"]


@pytest.mark.skipif(get_mode() != "torch", reason="torch binding entry check")
def test_torch_packet_matches_frontend():
    """The two formal Torch entries run the same binary and agree bit-exactly."""
    import pypto_gym

    dev, scale = _device_case(96, 2026)
    front = pypto_gym.indexer_prologue_qw(*dev, softmax_scale=scale)
    packet = torch.ops.pypto_gym.indexer_prologue_qw(*dev, softmax_scale=scale)
    torch.npu.synchronize()
    for got, want in zip(packet, front):
        assert torch.equal(got, want)


@pytest.mark.skipif(get_mode() != "torch", reason="torch binding contract check")
def test_binding_rejects_bad_scale():
    """The frontend rejects non-scalar/non-finite values; the op rejects NaN."""
    import pypto_gym

    dev, _ = _device_case(4, 3)
    for bad in (float("nan"), float("inf"), True, "0.1"):
        with pytest.raises(ValueError):
            pypto_gym.indexer_prologue_qw(*dev, softmax_scale=bad)
    with pytest.raises(RuntimeError):
        torch.ops.pypto_gym.indexer_prologue_qw(*dev, softmax_scale=float("nan"))


@pytest.mark.skipif(get_mode() != "torch", reason="torch binding meta check")
def test_meta_shape_inference():
    """The registered Meta kernel derives all three outputs from qr's T."""
    import pypto_gym

    t = 3

    def meta(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    pypto_gym.indexer_prologue_qw
    out = torch.ops.pypto_gym.indexer_prologue_qw(
        meta((t, 5120), torch.bfloat16),
        meta((t, 1280), torch.float8_e4m3fn),
        meta((4096, 1280), torch.float8_e4m3fn),
        meta((32, 5120), torch.bfloat16),
        meta((t, 20, 2), torch.float8_e8m0fnu),
        meta((4096, 20, 2), torch.float8_e8m0fnu),
        meta((t, 64), torch.float32),
        meta((t, 64), torch.float32),
    )
    assert [tuple(o.shape) for o in out] == [(t, 32, 64), (t, 32, 2, 2), (t, 32)]
    assert [o.dtype for o in out] == [torch.uint8, torch.uint8, torch.float32]
    assert all(o.device.type == "meta" for o in out)
