# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega MLA inputs, independent CPU and Torch NPU references, and accuracy checks."""

import logging
import os
from typing import NamedTuple

import torch

CASES = {f"t{t}_h{h}": (t, h) for t in (32, 64, 128) for h in (8, 16, 64)}


class Inputs(NamedTuple):
    hidden: torch.Tensor
    gamma_q: torch.Tensor
    gamma_kv: torch.Tensor
    qa: torch.Tensor
    kv: torch.Tensor
    qb: torch.Tensor
    qa_scale: torch.Tensor
    kv_scale: torch.Tensor
    qb_scale: torch.Tensor
    window: torch.Tensor
    compressed: torch.Tensor
    wi: torch.Tensor
    ci: torch.Tensor
    sink: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    slots: torch.Tensor


D = 512
FP8_DATA, FP8_SCALE, FP8_RECORD = 512, 32, 544
FP4_DATA, FP4_SCALE, FP4_RECORD = 256, 64, 320
_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _cache_scale(x: torch.Tensor, qmax: float, group: int) -> torch.Tensor:
    amax = x.float().abs().reshape(*x.shape[:-1], D // group, group).amax(-1)
    exponent = torch.ceil(torch.log2(torch.clamp_min(amax / qmax, 1e-4)))
    exponent = exponent.clamp(-127, 127).to(torch.int32)
    return torch.exp2(exponent.float())


def _pack_page(data: torch.Tensor, scale: torch.Tensor, record: int) -> torch.Tensor:
    blocks, page = data.shape[:2]
    return torch.cat((data, scale), -1).reshape(blocks, page, 1, record)


def quantize_fp8(x: torch.Tensor) -> torch.Tensor:
    """BF16/FP32 [..., 512] -> uint8 [..., 544], page-major planes."""
    if x.ndim != 4 or x.shape[-2:] != (1, D):
        raise ValueError("expected [blocks,page,1,512]")
    y = x.squeeze(-2).float()
    s = _cache_scale(y, 448.0, 32)
    q = (y.reshape(*y.shape[:-1], 16, 32) / s[..., None]).clamp(-448, 448)
    data = q.reshape(*y.shape).to(torch.float8_e4m3fn).view(torch.uint8)
    return _pack_page(data, s.to(torch.bfloat16).view(torch.uint8), FP8_RECORD)


def quantize_fp4(x: torch.Tensor) -> torch.Tensor:
    """BF16/FP32 [..., 512] -> packed E2M1 and BF16 scale."""
    if x.ndim != 4 or x.shape[-2:] != (1, D):
        raise ValueError("expected [blocks,page,1,512]")
    y = x.squeeze(-2).float()
    s = _cache_scale(y, 6.0, 16)
    v = (y.reshape(*y.shape[:-1], 32, 16) / s[..., None]).reshape(*y.shape)
    mag = _FP4_VALUES.to(v.device)
    dist = (v.abs().unsqueeze(-1) - mag).abs()
    min_dist = dist.amin(-1, keepdim=True)
    even = torch.arange(8, device=v.device) % 2 == 0
    code = (
        torch.where(dist == min_dist, torch.where(even, 0, 1), 2)
        .argmin(-1)
        .to(torch.uint8)
    )
    code |= torch.signbit(v).to(torch.uint8) << 3
    data = code[..., 0::2] | (code[..., 1::2] << 4)
    return _pack_page(data, s.to(torch.bfloat16).view(torch.uint8), FP4_RECORD)


def _planes(
    cache: torch.Tensor, data_bytes: int, scale_bytes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    blocks, page, heads, record = cache.shape
    if heads != 1 or record != data_bytes + scale_bytes or cache.dtype != torch.uint8:
        raise ValueError("cache shape/dtype mismatch")
    rows = cache.reshape(blocks, page, record)
    return rows[..., :data_bytes], rows[..., data_bytes:]


def dequantize_fp8(cache: torch.Tensor) -> torch.Tensor:
    data, scales = _planes(cache, FP8_DATA, FP8_SCALE)
    v = data.view(torch.float8_e4m3fn).float().reshape(*data.shape[:2], 16, 32)
    s = scales.contiguous().view(torch.bfloat16).float()
    return (v * s[..., None]).reshape(*data.shape[:2], 1, D).to(torch.bfloat16)


def dequantize_fp4(cache: torch.Tensor, magnitudes: torch.Tensor) -> torch.Tensor:
    data, scales = _planes(cache, FP4_DATA, FP4_SCALE)
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    mag = magnitudes[(codes & 7).long()]
    v = torch.where((codes & 8) != 0, -mag, mag)
    s = scales.contiguous().view(torch.bfloat16).float()
    return (
        (v.reshape(*data.shape[:2], 32, 16) * s[..., None])
        .reshape(*data.shape[:2], 1, D)
        .to(torch.bfloat16)
    )


def _mx_round(x):
    """Round groups of 32 values using an E8M0 shared scale."""

    grouped = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = grouped.abs().amax(-1)
    # For finite positive FP32, these are the biased exponent bits; zero=0.
    biased = torch.where(amax > 0, torch.floor(torch.log2(amax)) + 127, 0)
    exponent = (biased - 8).clamp_min(0) - 127
    scale = torch.exp2(exponent)
    q = (grouped / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.float() * scale[..., None]).reshape_as(x)


def _rope(x, cos, sin):
    y = x.float().clone()
    even, odd = y[..., -64::2].clone(), y[..., -63::2].clone()
    y[..., -64::2] = even * cos - odd * sin
    y[..., -63::2] = even * sin + odd * cos
    return y.to(torch.bfloat16)


def _rms_reference(accumulator, gamma):
    """Round the completed FP32 projection to BF16 before FP32 RMS math."""

    rounded = accumulator.to(torch.bfloat16).float()
    return (
        rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-20) * gamma
    )


def _attention_reference(q, gathered, invalid, sink):
    values = gathered.float()
    score = (q.float() @ values.transpose(1, 2)).masked_fill(
        invalid[:, None, :], -1.7e38
    )
    maximum = torch.maximum(score.amax(-1, keepdim=True), sink[:, :, None])
    exp = torch.exp(score - maximum)
    prob = (
        exp / (exp.sum(-1, keepdim=True) + torch.exp(sink[:, :, None] - maximum))
    ).to(torch.bfloat16)
    return (prob.float() @ values).to(torch.bfloat16)


def make_inputs(t, h):
    """Build identical physical-index decode inputs for both implementations."""
    torch.manual_seed(31)
    p, d = 128, 512
    nw, nc, pc = 2, 5, 128
    shapes = [(1280, 5120), (512, 5120), (h * d, 1280)]
    x = (torch.randn(t, 5120) * 0.1).to(torch.bfloat16)
    gamma = [torch.rand(1, 1280) + 0.5, torch.rand(1, 512) + 0.5]
    weights = [(torch.randn(*s) * 0.05).to(torch.float8_e4m3fn) for s in shapes]
    scales = [
        torch.full((n, w // 64, 2), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        for n, w in shapes
    ]
    theta = torch.randn(t, 32)
    win = quantize_fp8((torch.randn(nw, p, 1, d) * 0.1).to(torch.bfloat16))
    cmp = quantize_fp4((torch.randn(nc, pc, 1, d) * 0.1).to(torch.bfloat16))
    wi = torch.randint(p, nw * p, (t, p), dtype=torch.int32)
    ci = torch.randint(p, nc * p, (t, 512), dtype=torch.int32)
    wi[:, ::7], ci[:, ::11] = -1, -1
    slots = torch.arange(p, p + t, dtype=torch.int32)
    sink = torch.randn(1, h)
    return Inputs(
        x,
        *gamma,
        *weights,
        *scales,
        win,
        cmp,
        wi,
        ci,
        sink,
        theta.cos(),
        theta.sin(),
        slots,
    )


def _expand_mx(data, scale, dtype):
    groups = data.to(dtype).reshape(data.shape[0], -1, 32)
    factors = scale.view(torch.float8_e8m0fnu).to(dtype).reshape(data.shape[0], -1, 1)
    return (groups * factors).flatten(1)


def _cpu_projection(data):
    x = _mx_round(data.hidden)
    qa = x @ _expand_mx(data.qa, data.qa_scale, torch.float32).T
    # KV is stored as bytes. Avoid CPU GEMM reduction-order changes at
    # BF16 midpoints by accumulating in FP64 before rounding the FP32 result.
    kv = (x.double() @ _expand_mx(data.kv, data.kv_scale, torch.float64).T).float()
    qr = _mx_round(_rms_reference(qa, data.gamma_q))
    q = qr @ _expand_mx(data.qb, data.qb_scale, torch.float32).T
    return q.bfloat16(), kv


def _quant_mm(activation, weight, scales):
    import torch_npu

    values, factors = activation
    return torch_npu.npu_quant_matmul(
        values,
        weight.T,
        scales.transpose(0, 1),
        pertoken_scale=factors.view(torch.float8_e8m0fnu),
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )


def _npu_projection(data):
    import torch_npu

    x = torch_npu.npu_dynamic_mx_quant(data.hidden, dst_type=292)
    qa = _quant_mm(x, data.qa, data.qa_scale)
    kv = _quant_mm(x, data.kv, data.kv_scale)
    qr = torch_npu.npu_dynamic_mx_quant(_rms_reference(qa, data.gamma_q), dst_type=292)
    return _quant_mm(qr, data.qb, data.qb_scale), kv


def _rotate(data, q, kv):
    t = data.hidden.shape[0]
    q = _rope(q.reshape(t, -1, D), data.cos[:, None], data.sin[:, None])
    kv = _rope(_rms_reference(kv, data.gamma_kv).bfloat16(), data.cos, data.sin)
    return (q.float() / D**0.5).bfloat16(), quantize_fp8(
        kv.reshape(t, 1, 1, D)
    ).reshape(t, FP8_RECORD)


def oracle(data):
    """Compute the CPU oracle without mutating the fixture or calling the kernel."""
    q, encoded = _rotate(data, *_cpu_projection(data))
    updated = data.window.clone()
    page = updated.shape[1]
    for row, slot in enumerate(data.slots.tolist()):
        if page <= slot < updated.shape[0] * page:
            updated[slot // page, slot % page, 0] = encoded[row]
    win = dequantize_fp8(updated).reshape(-1, D)
    cmp = dequantize_fp4(data.compressed, _FP4_VALUES).reshape(-1, D)
    gathered = torch.cat(
        (win[data.wi.clamp_min(0).long()], cmp[data.ci.clamp_min(0).long()]), 1
    )
    invalid = torch.cat((data.wi < 0, data.ci < 0), 1)
    gathered[invalid] = 0
    return _attention_reference(q, gathered, invalid, data.sink), updated


def torch_reference(data, magnitudes):
    """NPU small operators for the nine direct cases with valid, distinct write slots."""
    q, encoded = _rotate(data, *_npu_projection(data))
    data.window.view(-1, FP8_RECORD).index_copy_(0, data.slots.long(), encoded)
    win = dequantize_fp8(data.window).view(-1, D)
    cmp = dequantize_fp4(data.compressed, magnitudes).view(-1, D)
    idx = torch.cat((data.wi, data.ci + win.shape[0]), 1)
    gathered = torch.index_select(torch.cat((win, cmp)), 0, idx.clamp_min(0).flatten())
    invalid = torch.cat((data.wi < 0, data.ci < 0), 1)
    return _attention_reference(q, gathered.view(q.shape[0], -1, D), invalid, data.sink)


def to_device(data):
    """Convert the three immutable projection weights to the operator's NZ layout."""
    import torch_npu

    device = int(os.getenv("TILE_FWK_DEVICE_ID", "0"))
    torch.npu.set_device(device)
    args = [v.npu() for v in data]
    for i in range(3, 6):
        args[i] = torch_npu.npu_format_cast(args[i], torch_npu.Format.FRACTAL_NZ)
    return Inputs(*args)


def reference_inputs(dev):
    """Isolate the mutable cache while sharing the three NZ weights."""
    return dev._replace(window=dev.window.clone()), _FP4_VALUES.to(dev.hidden.device)


def assert_close(actual, expected, window):
    output, cache = expected
    actual = actual.cpu()
    torch.testing.assert_close(actual, output, rtol=0.01, atol=0.002)
    torch.testing.assert_close(window.cpu(), cache, rtol=0, atol=0)
    return float((actual.float() - output.float()).abs().max())


def native_cache_tensor(value, padding, offset=0, device=None):
    """Build the caller's native allocation, with sentinel page gaps and prefix."""
    pages, rows, heads, record = value.shape
    if heads != 1 or padding < 0 or offset < 0:
        raise ValueError("invalid test cache geometry")
    pitch = rows * record + padding
    backing = torch.full(
        (offset + pages * pitch + 64,),
        193,
        dtype=torch.uint8,
        device=value.device if device is None else device,
    )
    view = backing.as_strided(
        (pages, rows, 1, record), (pitch, record, record, 1), offset
    )
    view.copy_(value.to(view.device))
    return view, backing


def assert_cache_padding(view, backing):
    actual = backing.cpu()
    padding = torch.ones(actual.numel(), dtype=torch.bool)
    for page in range(view.shape[0]):
        begin = view.storage_offset() + page * view.stride(0)
        end = begin + view.shape[1] * view.shape[3]
        padding[begin:end] = False
    if not torch.all(actual[padding] == 193):
        raise AssertionError("cache padding or prefix was overwritten")


def make_packed_inputs():
    torch.manual_seed(73)
    t, h, p, cp, d = 8, 16, 128, 64, 512
    shapes = [(1280, 5120), (512, 5120), (h * d, 1280)]
    weights = [(torch.randn(*s) * 0.04).to(torch.float8_e4m3fn) for s in shapes]
    scales = [
        torch.full((n, k // 64, 2), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        for n, k in shapes
    ]
    win = quantize_fp8((torch.randn(5, p, 1, d) * 0.1).bfloat16())
    cmp = quantize_fp4((torch.randn(5, cp, 1, d) * 0.1).bfloat16())
    wi = torch.randint(-5, 3 * p, (t, 128), dtype=torch.int32)
    ci = torch.randint(-5, 3 * cp, (t, 512), dtype=torch.int32)
    slot = torch.arange(p, p + t, dtype=torch.int32)
    slot[0] = 0
    theta = torch.randn(t, 32)
    args = Inputs(
        (torch.randn(t, 5120) * 0.1).bfloat16(),
        torch.rand(1, 1280) + 0.5,
        torch.rand(1, 512) + 0.5,
        *weights,
        *scales,
        win,
        cmp,
        wi,
        ci,
        torch.randn(1, h),
        theta.cos(),
        theta.sin(),
        slot,
    )
    kwargs = {
        "cu_seqlens_qo": torch.tensor([0, 2, 2, 5, 8], dtype=torch.int32),
        "seqused_q": torch.tensor([1, 0, 2, 1], dtype=torch.int32),
        "block_table": torch.tensor(
            [[1, 3, 4], [0, 0, 0], [2, -1, 4], [4, 5, 1]], dtype=torch.int32
        ),
        "extra_block_table": torch.tensor(
            [[4, 1, 2], [0, 0, 0], [3, 5, -1], [1, 3, 2]], dtype=torch.int32
        ),
        "cache_seqlens": torch.tensor([129, 0, 3 * p, 65], dtype=torch.int32),
        "extra_cache_seqlens": torch.tensor([2 * cp, 0, 3 * cp, 1], dtype=torch.int32),
        "topk_length": torch.tensor([64, 0, 128, 3], dtype=torch.int32),
        "extra_topk_length": torch.arange(t, dtype=torch.int32) * 73,
    }
    return args, kwargs


def _physical_rows(idx, table, lengths, prefix, cache, batch):
    pages, page = cache.shape[:2]
    rows = torch.full_like(idx, -1)
    for r, b in enumerate(batch):
        if b < 0:
            continue
        active = prefix[r] if prefix.numel() == len(batch) else prefix[b]
        width = int(active)
        columns = idx[r, :width].long()
        live = (columns >= 0) & (columns < lengths[b])
        offsets = columns[live]
        physical = table[b, offsets // page]
        keep = (physical >= 0) & (physical < pages)
        rows[r, torch.arange(width)[live][keep]] = (
            physical[keep] * page + offsets[keep] % page
        ).int()
    return rows


def packed_oracle(data, opts):
    # The fixed packed fixture includes an empty request and inactive rows.
    batch = [-1] * data.slots.numel()
    starts = opts["cu_seqlens_qo"].tolist()
    for request, used in enumerate(opts["seqused_q"].tolist()):
        begin = starts[request]
        end = min(starts[request + 1], begin + used)
        batch[begin:end] = [request] * (end - begin)
    wi = _physical_rows(
        data.wi,
        opts["block_table"],
        opts["cache_seqlens"],
        opts["topk_length"],
        data.window,
        batch,
    )
    ci = _physical_rows(
        data.ci,
        opts["extra_block_table"],
        opts["extra_cache_seqlens"],
        opts["extra_topk_length"],
        data.compressed,
        batch,
    )
    slots = data.slots.clone()
    slots[torch.tensor(batch) < 0] = -1
    return oracle(data._replace(wi=wi, ci=ci, slots=slots))


def workload(data):
    """Effective FLOPs and logical bytes. Count each selected KV record once."""
    t, h = data.hidden.shape[0], data.sink.numel()
    selected = tuple(ids[ids >= 0] for ids in (data.wi, data.ci))
    projection = 2 * t * (5120 * (1280 + 512) + 1280 * h * 512)
    attention = 4 * h * 512 * sum(idx.numel() for idx in selected)
    inputs = sum(
        x.numel() * x.element_size()
        for x in data
        if x is not data.window and x is not data.compressed
    )
    reads = sum(
        idx.unique().numel() * cache.shape[-1]
        for idx, cache in zip(selected, (data.window, data.compressed), strict=True)
    )
    writes = t * (data.window.shape[-1] + h * 512 * 2)
    return projection + attention, inputs + reads + writes


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(4)
    for name, (tokens, heads) in CASES.items():
        cpu = make_inputs(tokens, heads)
        ref, values = reference_inputs(to_device(cpu))
        error = assert_close(torch_reference(ref, values), oracle(cpu), ref.window)
        logging.getLogger(__name__).info(
            "%s torch_max_abs=%.9g cache_diff=0", name, error
        )
