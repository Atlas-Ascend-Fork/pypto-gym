# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU golden and input builder for mega_full_index tests."""

from __future__ import annotations
from types import SimpleNamespace
import torch
import torch_npu

MX_GROUP_SIZE = 32
MX_SCALE_PAIR = 2
MX_K_ALIGN = 64
FP4_E2M1_MAX = 6.0
E8M0_BIAS = 127
FP32_SHIFT_BITS = 23
FP32_MANTISSA_MASK = 8388607
E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def to_nz(weight):
    """Test-only, one-time static weight preparation."""
    return torch_npu.npu_format_cast(weight, 29)


def as_nd_cpu(weight):
    return torch_npu.npu_format_cast(weight, 2).cpu()


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def paired_scale_groups(length: int) -> int:
    return ceil_div(length, MX_K_ALIGN)


def _decode_e8m0_scale(scale: torch.Tensor, outer_size: int, k: int) -> torch.Tensor:
    """Decode public [outer, G, 2] E8M0 bytes to one FP32 scale per 32 elements."""
    valid = ceil_div(k, MX_GROUP_SIZE)
    exponent_bytes = scale.contiguous().view(torch.uint8).reshape(outer_size, -1)
    exponents = exponent_bytes[:, :valid].to(torch.int16) - E8M0_BIAS
    return torch.pow(2.0, exponents.float())


def _fp32_scale_to_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Round FP32 scales up to the next power of two and store IEEE exponent bytes.

    Matches kv_compress_epilog: if the mantissa is nonzero, increment the exponent.
    """
    bits = scale.to(torch.float32).view(torch.int32).to(torch.int64)
    exp_bits = bits >> FP32_SHIFT_BITS & 255
    mantissa = bits & FP32_MANTISSA_MASK
    exp_bits = torch.where(mantissa != 0, exp_bits + 1 & 255, exp_bits)
    zero = scale <= 0
    return torch.where(zero, torch.zeros_like(exp_bits), exp_bits).to(torch.uint8)


def mx_matmul_fp32(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    scale_lhs: torch.Tensor,
    scale_rhs: torch.Tensor,
) -> torch.Tensor:
    """Dequantised fp32 matmul of the two MX operands."""
    m, k = lhs.shape
    n = rhs.shape[0]
    scale_a = _decode_e8m0_scale(scale_lhs, m, k).repeat_interleave(
        MX_GROUP_SIZE, dim=1
    )[:, :k]
    scale_b = _decode_e8m0_scale(scale_rhs, n, k).repeat_interleave(
        MX_GROUP_SIZE, dim=1
    )[:, :k]
    return lhs.float() * scale_a @ (rhs.float() * scale_b).T


def fp32_to_e2m1_nibble(values: torch.Tensor) -> torch.Tensor:
    """Independent distance reference: exact midpoint chooses the even code."""
    codebook = torch.tensor(E2M1_POS, dtype=torch.float64, device=values.device)
    sign = torch.signbit(values)
    dist = (values.abs().double().unsqueeze(-1) - codebook).abs()
    tied = dist == dist.min(dim=-1, keepdim=True).values
    codes = torch.arange(8, device=values.device, dtype=torch.int64)
    even_tied = tied & (codes % 2 == 0)
    eligible = torch.where(even_tied.any(dim=-1, keepdim=True), even_tied, tied)
    idx = torch.where(eligible, codes, torch.full_like(codes, 8)).min(dim=-1).values
    nibble = idx.to(torch.uint8)
    return torch.where(sign, nibble | 8, nibble)


def pack_e2m1_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    """Pack (..., D) nibbles into (..., D/2) bytes. D must be even."""
    if nibbles.shape[-1] % 2 != 0:
        raise ValueError(f"D must be even to pack e2m1, got {nibbles.shape[-1]}")
    low = nibbles[..., 0::2].to(torch.int16)
    high = nibbles[..., 1::2].to(torch.int16)
    return (low | high << 4).to(torch.uint8).contiguous()


def unpack_e2m1_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack (..., D/2) bytes into (..., D) nibbles."""
    low = packed & 15
    high = (packed.to(torch.int16) >> 4).to(torch.uint8)
    slice_bound_1 = -1
    return torch.stack((low, high), dim=-1).reshape(
        *packed.shape[:slice_bound_1], packed.shape[-1] * 2
    )


def e2m1_nibble_to_fp32(nibbles: torch.Tensor) -> torch.Tensor:
    codebook = torch.tensor(E2M1_POS, dtype=torch.float32, device=nibbles.device)
    mag = codebook[(nibbles & 7).long()]
    sign = torch.where(nibbles & 8 != 0, -1.0, 1.0)
    return mag * sign


def mx_quant_along_last(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize (T, N, D) FP32 to MXFP4 along D.

    Returns:
        q: uint8 packed e2m1, shape (T, N, D/2)
        descale: uint8 E8M0 packed as (T, N, ceil(D/64), 2)
    """
    t, n, d = x.shape
    if d % 2 != 0:
        raise ValueError(f"D must be even for FP4 packing, got {d}")
    n_groups = ceil_div(d, MX_GROUP_SIZE)
    pad = n_groups * MX_GROUP_SIZE - d
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    grouped = x.reshape(t, n, n_groups, MX_GROUP_SIZE)
    amax = grouped.abs().amax(dim=-1).clamp_min(FP4_E2M1_MAX * 2.0 ** (-126))
    raw_scale = amax / FP4_E2M1_MAX
    e8m0 = _fp32_scale_to_e8m0(raw_scale)
    decoded = torch.pow(2.0, e8m0.to(torch.float32) - E8M0_BIAS)
    q_fp32 = grouped / decoded.unsqueeze(-1)
    nibbles = fp32_to_e2m1_nibble(
        q_fp32.reshape(t, n, n_groups * MX_GROUP_SIZE)[..., :d]
    )
    q = pack_e2m1_nibbles(nibbles)
    pair_groups = paired_scale_groups(d)
    pair_elems = pair_groups * MX_SCALE_PAIR
    if n_groups < pair_elems:
        e8m0 = torch.nn.functional.pad(
            e8m0, (0, pair_elems - n_groups), value=E8M0_BIAS
        )
    descale = e8m0.reshape(t, n, pair_groups, MX_SCALE_PAIR).contiguous()
    return (q, descale)


def _pack_mxfp4(key):
    """Return signed-E2M1 packed data and UE8M0 scale bytes."""
    t, d = key.shape
    groups = key.float().view(t, d // 32, 32)
    amax = groups.abs().amax(dim=-1).clamp_min(6.0 * 2.0 ** (-126))
    scale = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
    code = fp32_to_e2m1_nibble(groups / scale.unsqueeze(-1)).to(torch.int64)
    packed = code[..., 0::2] | code[..., 1::2] << 4
    packed_data = packed.flatten(1).to(torch.uint8)
    packed_scale = (torch.log2(scale).to(torch.int64) + 127).to(torch.uint8)
    return (packed_data, packed_scale)


def pack_cache(data, scale):
    """Test-only byte packing; no quantization or production dependency."""
    pages = data.shape[0]
    return torch.cat(
        (data.reshape(pages, 16, 512), scale.reshape(pages, 16, 32)), dim=-1
    )


def unpack_cache(cache):
    """Independent CPU interpretation of the documented 512+32 byte rows."""
    if cache.device.type != "cpu":
        cache = cache.cpu()
    pages = cache.shape[0]
    data = cache[:, :, :512].contiguous().view(pages, 128, 1, 64)
    scale = cache[:, :, 512:].contiguous().view(pages, 128, 1, 4)
    return (data, scale)


def project_key_reference(latent, wk):
    """CPU FP32 matmul, then the kernel's BF16 projection boundary."""
    projected_fp32 = latent.float() @ wk.float().T
    return projected_fp32.to(torch.bfloat16)


def key_cache_reference(
    latent, wk, norm_weight, norm_eps, rope_sin, rope_cos, k_cache, cache_index
):
    """CPU math plus scalar combined-byte addressing, in input order."""
    key_fp32 = project_key_reference(latent, wk).float()
    inverse_rms = torch.rsqrt(key_fp32.square().mean(dim=-1, keepdim=True) + norm_eps)
    key = (key_fp32 * inverse_rms * norm_weight).to(torch.bfloat16)
    dr = rope_sin.shape[-1]
    slice_bound_6 = -dr
    tail = key[:, slice_bound_6:].float()
    even, odd = (tail[:, 0::2], tail[:, 1::2])
    rotated = torch.empty_like(tail)
    rotated[:, 0::2] = even * rope_cos[:, 0::2] - odd * rope_sin[:, 0::2]
    rotated[:, 1::2] = odd * rope_cos[:, 1::2] + even * rope_sin[:, 1::2]
    slice_bound_7 = -dr
    key[:, slice_bound_7:] = rotated.to(torch.bfloat16)
    data, scale = _pack_mxfp4(key)
    expected = k_cache.clone()
    for row, slot in enumerate(cache_index.tolist()):
        if slot != -1:
            page, position = divmod(slot, 128)
            group, subslot = divmod(position, 8)
            slice_bound_2 = subslot * 64
            slice_bound_3 = (subslot + 1) * 64
            expected[page, group, slice_bound_2:slice_bound_3] = data[row]
            slice_bound_4 = 512 + subslot * 4
            slice_bound_5 = 512 + (subslot + 1) * 4
            expected[page, group, slice_bound_4:slice_bound_5] = scale[row]
    return expected


def _make_inputs_step_1(active_q, capacity, kv, seed, seq):
    """Execute the step phase in its original operation order."""
    if seq not in (6, 8, 16) or not 1 <= kv <= 1024 * 1024:
        raise ValueError((seq, kv))
    capacity = ceil_div(kv if capacity is None else capacity, 128) * 128
    active_q = min(seq, kv) if active_q is None else active_q
    if not kv <= capacity <= 1024 * 1024 or not 1 <= active_q <= min(seq, kv):
        raise ValueError((kv, capacity, active_q))
    torch.manual_seed(seed)
    dev = "npu"
    x = torch.randn((seq, 5120), dtype=torch.bfloat16, device=dev)
    latent = torch.randn((seq, 512), dtype=torch.bfloat16, device=dev)
    qr = (torch.randn((seq, 1280), device=dev) * 0.25).to(torch.float8_e4m3fn)
    wqb = to_nz((torch.randn((4096, 1280), device=dev) * 0.25).to(torch.float8_e4m3fn))
    return SimpleNamespace(
        active_q=active_q,
        capacity=capacity,
        dev=dev,
        latent=latent,
        qr=qr,
        wqb=wqb,
        x=x,
    )


def _make_inputs_step_2_step_1(kv, scenario, seed, seq, active_q, capacity):
    """Execute the step phase in its original operation order."""
    phase_1 = _make_inputs_step_1(active_q, capacity, kv, seed, seq)
    x = phase_1.x
    ww_nd = torch.randn((32, 5120), dtype=torch.bfloat16, device=phase_1.dev)
    if scenario == "ties":
        ww_nd = torch.zeros_like(ww_nd)
    elif scenario == "negative":
        x = torch.ones_like(x)
        ww_nd = -ww_nd.abs()
    elif scenario != "random":
        raise ValueError(scenario)
    return (phase_1, ww_nd, x)


def _make_inputs_step_2(active_q, capacity, kv, scenario, seed, seq):
    """Execute the step phase in its original operation order."""
    phase_1, ww_nd, x = _make_inputs_step_2_step_1(
        kv, scenario, seed, seq, active_q, capacity
    )
    return SimpleNamespace(
        active_q=phase_1.active_q,
        capacity=phase_1.capacity,
        dev=phase_1.dev,
        latent=phase_1.latent,
        qr=phase_1.qr,
        wqb=phase_1.wqb,
        ww_nd=ww_nd,
        x=x,
    )


def _make_inputs_step_3(phase_2):
    """Execute the step phase in its original operation order."""
    return (phase_2.active_q, phase_2.capacity, phase_2.dev, phase_2.latent, phase_2.qr)


def _make_inputs_step_4(active_q, dev, kv, phase_2, seq):
    """Execute the step phase in its original operation order."""
    ww = to_nz(phase_2.ww_nd)
    wk = to_nz(torch.randn((128, 512), dtype=torch.bfloat16, device=dev))
    descale_qr = torch.full((seq, 20, 2), 127, dtype=torch.uint8, device=dev)
    descale_wqb = torch.full((4096, 20, 2), 127, dtype=torch.uint8, device=dev)
    positions = torch.zeros((seq, 1), device=dev, dtype=torch.float32)
    positions[:active_q, 0] = torch.arange(
        kv - active_q, kv, device=dev, dtype=torch.float32
    )
    frequencies = (torch.arange(32, device=dev, dtype=torch.float32) + 1)[
        None, :
    ] / 10000
    return SimpleNamespace(
        descale_qr=descale_qr,
        descale_wqb=descale_wqb,
        frequencies=frequencies,
        positions=positions,
        wk=wk,
        wqb=phase_2.wqb,
        ww=ww,
        x=phase_2.x,
    )


def _make_inputs_step_5(phase_4):
    """Execute the step phase in its original operation order."""
    return (
        phase_4.descale_qr,
        phase_4.descale_wqb,
        phase_4.frequencies,
        phase_4.positions,
        phase_4.wk,
    )


def _make_inputs_step_6(frequencies, phase_4, positions):
    """Execute the step phase in its original operation order."""
    angle = positions * frequencies
    rope_sin = angle.sin().repeat_interleave(2, dim=1).contiguous()
    rope_cos = angle.cos().repeat_interleave(2, dim=1).contiguous()
    return (rope_cos, rope_sin, phase_4.wqb, phase_4.ww, phase_4.x)


def _make_inputs_step_7(active_q, capacity, dev, kv, permute, seq):
    """Execute the step phase in its original operation order."""
    norm = torch.ones((128,), device=dev, dtype=torch.float32)
    pages = capacity // 128
    k_cache = torch.randint(0, 256, (pages, 128, 1, 64), device=dev, dtype=torch.uint8)
    k_scale_cache = torch.full((pages, 128, 1, 4), 127, device=dev, dtype=torch.uint8)
    k_cache = pack_cache(k_cache, k_scale_cache)
    k_scale_cache = None
    table = (
        torch.randperm(pages, device=dev)
        if permute
        else torch.arange(pages, device=dev)
    )
    logical = torch.arange(kv - active_q, kv, device=dev, dtype=torch.int64)
    cache_index = torch.full((seq,), -1, device=dev, dtype=torch.int64)
    cache_index[:active_q] = table[logical // 128] * 128 + logical % 128
    return SimpleNamespace(
        cache_index=cache_index,
        k_cache=k_cache,
        k_scale_cache=k_scale_cache,
        norm=norm,
        pages=pages,
        table=table,
    )


def _make_inputs_step_8(active_q, capacity, dev, kv, padded_stride, permute, seq):
    """Execute the step phase in its original operation order."""
    phase_7 = _make_inputs_step_7(active_q, capacity, dev, kv, permute, seq)
    k_cache = phase_7.k_cache
    if padded_stride:
        stride = (k_cache.stride(0) + 64, *k_cache.stride()[1:])
        span = (phase_7.pages - 1) * stride[0] + k_cache[0].numel()
        storage = torch.full((span,), 165, device=dev, dtype=k_cache.dtype)
        view = torch.as_strided(storage, k_cache.shape, stride)
        view.copy_(k_cache)
        k_cache = view
    cu_seqlens_q = torch.tensor([0, seq], device=dev, dtype=torch.int32)
    seqused_q = torch.tensor([active_q], device=dev, dtype=torch.int32)
    return SimpleNamespace(
        cache_index=phase_7.cache_index,
        cu_seqlens_q=cu_seqlens_q,
        k_cache=k_cache,
        k_scale_cache=phase_7.k_scale_cache,
        norm=phase_7.norm,
        seqused_q=seqused_q,
        table=phase_7.table,
    )


def _make_inputs_step_9(active_q, capacity, dev, kv, padded_stride, permute, seq):
    """Execute the step phase in its original operation order."""
    phase_8 = _make_inputs_step_8(
        active_q, capacity, dev, kv, padded_stride, permute, seq
    )
    return (
        phase_8.cache_index,
        phase_8.cu_seqlens_q,
        phase_8.k_cache,
        phase_8.k_scale_cache,
        phase_8,
    )


def _make_inputs_step_10(
    active_q, capacity, dev, kv, latent, padded_stride, permute, phase_4, qr, seq
):
    """Execute the step phase in its original operation order."""
    descale_qr, descale_wqb, frequencies, positions, wk = _make_inputs_step_5(phase_4)
    rope_cos, rope_sin, wqb, ww, x = _make_inputs_step_6(
        frequencies, phase_4, positions
    )
    cache_index, cu_seqlens_q, k_cache, k_scale_cache, phase_8 = _make_inputs_step_9(
        active_q, capacity, dev, kv, padded_stride, permute, seq
    )
    seqused_k = torch.tensor([kv], device=dev, dtype=torch.int32)
    block_table = phase_8.table.to(torch.int32)[None, :].contiguous()
    metadata = None
    inputs = dict(
        x=x,
        qr=qr,
        wqb=wqb,
        ww=ww,
        descale_qr=descale_qr,
        descale_wqb=descale_wqb,
        q_rope_sin=rope_sin,
        q_rope_cos=rope_cos,
        latent=latent,
        wk=wk,
        norm_weight=phase_8.norm,
        k_rope_sin=rope_sin,
        k_rope_cos=rope_cos,
        k_cache=k_cache,
        k_scale_cache=k_scale_cache,
        cache_index=cache_index,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=None,
        seqused_q=phase_8.seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=None,
        block_table=block_table,
        output_idx_offset=None,
        metadata=metadata,
    )
    return inputs


def make_inputs(
    seq: int,
    kv: int,
    *,
    seed: int = 2026,
    capacity=None,
    active_q=None,
    permute=False,
    padded_stride=False,
    scenario="random",
):
    phase_2 = _make_inputs_step_2(active_q, capacity, kv, scenario, seed, seq)
    active_q, capacity, dev, latent, qr = _make_inputs_step_3(phase_2)
    phase_4 = _make_inputs_step_4(active_q, dev, kv, phase_2, seq)
    inputs = _make_inputs_step_10(
        active_q, capacity, dev, kv, latent, padded_stride, permute, phase_4, qr, seq
    )
    return inputs


def query_reference(inputs):
    """FP32 MX projection and model adjacent-pair RoPE, then MXFP4."""
    q = mx_matmul_fp32(
        inputs["qr"].cpu().view(torch.float8_e4m3fn),
        as_nd_cpu(inputs["wqb"]).view(torch.float8_e4m3fn),
        inputs["descale_qr"].cpu(),
        inputs["descale_wqb"].cpu(),
    ).reshape(-1, 32, 128)
    tail = q[..., 64:].clone()
    sin = inputs["q_rope_sin"].cpu()[:, None, :]
    cos = inputs["q_rope_cos"].cpu()[:, None, :]
    q[..., 64::2] = tail[..., 0::2] * cos[..., 0::2] - tail[..., 1::2] * sin[..., 0::2]
    q[..., 65::2] = tail[..., 1::2] * cos[..., 1::2] + tail[..., 0::2] * sin[..., 1::2]
    return mx_quant_along_last(q)


def decode_mxfp4(data, scale):
    values = e2m1_nibble_to_fp32(unpack_e2m1_nibbles(data))
    slice_bound_8 = -1
    exponents = scale.reshape(*values.shape[:slice_bound_8], -1).float() - 127
    return values * torch.pow(2.0, exponents).repeat_interleave(32, dim=-1)


def candidate_reference(scores, visible, topk=2048, block_size=8):
    """CPU block-max reference; no dependency on radix keys or device selection."""
    count = ceil_div(visible, block_size)
    if count == 0:
        return (torch.empty(0, dtype=torch.float32), 0)
    padded = torch.full((count * block_size,), float("-inf"), dtype=torch.float32)
    padded[:visible] = scores[:visible].float()
    blocks = padded.reshape(count, block_size).amax(dim=1)
    blocks[-1] = float("inf")
    return (blocks, min(count, topk))


def check_candidates(candidate, length, scores, visible):
    blocks, expected_count = candidate_reference(scores, visible)
    if not int(length) == expected_count:
        raise AssertionError("candidate length mismatch")
    chosen = candidate[:expected_count].long()
    if not bool((candidate[expected_count:] == -1).all()):
        raise AssertionError("candidate padding mismatch")
    if not chosen.numel() == chosen.unique().numel():
        raise AssertionError("duplicate candidate")
    if not bool(((chosen >= 0) & (chosen < blocks.numel())).all()):
        raise AssertionError("candidate out of range")
    if not expected_count:
        return
    if not bool((chosen == blocks.numel() - 1).any()):
        raise AssertionError("latest candidate missing")
    if blocks.numel() <= 2048:
        if not torch.equal(chosen.sort().values, torch.arange(blocks.numel())):
            raise AssertionError("candidate set mismatch")
    else:
        threshold = blocks.topk(expected_count).values[-1]
        selected = torch.zeros(blocks.numel(), dtype=torch.bool)
        selected[chosen] = True
        if not bool(selected[blocks > threshold].all()):
            raise AssertionError("high-score candidate missing")
        if not bool((blocks[chosen] >= threshold).all()):
            raise AssertionError("candidate below TopK threshold")


def qli_score_reference(case, chunk_size=4096):
    """Bounded CPU QK storage; preserves the current ordered BF16 algorithm."""
    o, i = (case.stage.outputs, case.inputs)
    length = int(i["seqused_k"].cpu()[0])
    q = decode_mxfp4(o[0].cpu(), o[1].cpu()).reshape(case.seq * 32, 128)
    packed_k, packed_scale = (
        unpack_cache(i["k_cache"])
        if i["k_scale_cache"] is None
        else (i["k_cache"].cpu(), i["k_scale_cache"].cpu())
    )
    table = i["block_table"].cpu()[0].long()
    weights = o[2].cpu().to(torch.bfloat16)
    score = torch.empty((case.seq, length), dtype=torch.bfloat16)
    for begin in range(0, length, chunk_size):
        end = min(length, begin + chunk_size)
        slice_bound_9 = begin // 128
        slice_bound_10 = ceil_div(end, 128)
        pages = table[slice_bound_9:slice_bound_10]
        slice_bound_11 = end - begin
        k = decode_mxfp4(packed_k[pages], packed_scale[pages]).reshape(-1, 128)[
            :slice_bound_11
        ]
        dot = (q @ k.T).to(torch.bfloat16).reshape(case.seq, 32, end - begin)
        acc = torch.zeros((case.seq, end - begin), dtype=torch.bfloat16)
        for head in range(32):
            product = (dot[:, head].clamp_min(0) * weights[:, head, None]).to(
                torch.bfloat16
            )
            acc = (acc + product).to(torch.bfloat16)
        score[:, begin:end] = acc
    return score
