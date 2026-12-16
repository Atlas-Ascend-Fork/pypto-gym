# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent PyTorch reference for BF16 mega compressor."""

from __future__ import annotations

from typing import NamedTuple

import torch

H = 5120
D = 512

# B, S, compression ratio, absolute start position
CASES = {
    "decode_r1": (4, 8, 1, 8192),
    "decode_r2": (4, 8, 2, 8192),
    "decode_r2_odd": (4, 8, 2, 8193),
    "prefill_r1": (1, 8192, 1, 0),
    "prefill_r2": (1, 8192, 2, 0),
    "prefill_r2_odd": (1, 8192, 2, 1),
}


class CompressorInputs(NamedTuple):
    """CPU tensors for the two projections, normalization and ring state."""

    x: torch.Tensor
    wkv: torch.Tensor
    wgate: torch.Tensor
    state: torch.Tensor
    gamma: torch.Tensor | None
    table: torch.Tensor


def inputs(tokens, batch, slots=8, seed=13):
    """Generate CPU inputs without consulting the kernel or its tiling configuration."""
    rng = torch.Generator().manual_seed(seed)
    x = (torch.randn(tokens, H, generator=rng) * 0.5).bfloat16()
    kv = (torch.randn(D, H, generator=rng) * 0.02).bfloat16()
    gate = (torch.randn(D, H, generator=rng) * 0.02).bfloat16()
    state = torch.randn(batch + 1, slots, 2 * D, generator=rng)
    gamma = (torch.rand(D, generator=rng) + 0.5).bfloat16()
    table = torch.arange(batch, 0, -1, dtype=torch.int32)
    return CompressorInputs(x, kv, gate, state, gamma, table)


def make_inputs(name, device):
    """Build a full BSH case, keeping the initial ring and the reference on CPU."""
    batch, seq, ratio, start = CASES[name]
    raw = inputs(batch * seq, batch, seed=106)
    data = raw._replace(
        x=raw.x.view(batch, seq, H), state=raw.state[:batch], table=torch.arange(batch, dtype=torch.int32)
    )
    starts = [start] * batch
    offsets = list(range(0, (batch + 1) * seq, seq))
    expected = reference(data, ratio, starts, [seq] * batch, offsets, 1e-6)
    kwargs = {
        "norm_weight": data.gamma.to(device),
        "cmp_ratio": ratio,
        "state_block_table": data.table.to(device),
        "start_pos": torch.tensor(starts, dtype=torch.int32, device=device),
    }
    args = (data.x.to(device), data.wkv.to(device), data.wgate.to(device))
    return args, kwargs, data.state, expected


def _pool(window, ratio, gamma, eps):
    pairs = window.reshape(-1, ratio, D * 2)
    kv, score = pairs.split(D, dim=-1)
    pooled = (torch.softmax(score, dim=1) * kv).sum(dim=1).bfloat16()
    if gamma is None:
        return pooled
    rounded = pooled.float()
    inv = torch.rsqrt(rounded.square().mean(dim=-1, keepdim=True) + eps)
    return (rounded * inv * gamma.float()).bfloat16()


def reference(data, ratio, starts, lengths, offsets, eps):
    """Evaluate on CPU using the original state, physical offsets and each valid prefix."""
    x, wkv, wgate, state, gamma, table = data
    flat = x.reshape(-1, H).float()
    proj = torch.cat([flat @ wkv.float().T, flat @ wgate.float().T], dim=-1)
    batch, slots = len(lengths), state.shape[1]
    if x.ndim == 3:
        shape = (batch, (x.shape[1] + ratio - 1) // ratio, D)
    else:
        shape = (min(x.shape[0], x.shape[0] // ratio + batch), D)
    out = torch.zeros(shape, dtype=torch.bfloat16)
    expected = state.clone()
    written = torch.zeros(state.shape[:2], dtype=torch.bool)
    cursor = 0
    groups = []
    for b, (start, used, block) in enumerate(zip(starts, lengths, table.tolist())):
        rows = proj.narrow(0, offsets[b], used)
        prefix = state[block, (start - 1) % slots].unsqueeze(0)
        window = torch.cat([prefix, rows]) if start % ratio else rows
        count = window.shape[0] // ratio
        groups.append((count, bool(start % ratio)))
        if count:
            result = _pool(window[: count * ratio], ratio, gamma, eps)
            if x.ndim == 3:
                out[b, :count] = result
            else:
                end = cursor + count
                out[cursor:end] = result
                cursor = end
        for token in range(max(0, used - slots), used):
            slot = (start + token) % slots
            expected[block, slot] = rows[token]
            written[block, slot] = True
    return out, expected, written, groups


def _check_output(actual, expected, groups):
    if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
        raise AssertionError("wrong output shape or dtype")
    if not torch.isfinite(actual).all():
        raise AssertionError("nonfinite compressor output")
    matches = []
    cursor = 0
    for b, (count, uses_history) in enumerate(groups):
        if actual.ndim == 3:
            got, ref = actual[b, :count], expected[b, :count]
            if torch.count_nonzero(actual[b, count:]):
                raise AssertionError(f"nonzero BSH padding in batch {b}")
        else:
            end = cursor + count
            got, ref = actual[cursor:end], expected[cursor:end]
            cursor = end
        if count:
            hit = torch.isclose(got.float(), ref.float(), atol=1e-4, rtol=0.0078125).float()
            matches.append(hit.mean().item())
            if matches[-1] < 0.995:
                raise AssertionError(f"batch {b} has {matches[-1]:.8f} matched elements")
            if uses_history and hit[0].mean() < 0.995:
                raise AssertionError(f"batch {b} has an incorrect first group with history")
    if actual.ndim == 2 and torch.count_nonzero(actual[cursor:]):
        raise AssertionError("nonzero TH padding")
    return min(matches, default=1.0)


def check(out, state, original, golden):
    """Compare all valid values, zero padding, both projections and untouched state bits."""
    expected, cache, written, groups = golden
    match = _check_output(out, expected, groups)
    torch.testing.assert_close(state, cache, atol=2e-5, rtol=2e-4)
    if not torch.equal(state[~written].view(torch.int32), original[~written].view(torch.int32)):
        raise AssertionError("a state slot outside the valid prefix changed")
    return {
        "min_match": match,
        "max_out": (out.float() - expected.float()).abs().max().item(),
        "max_state": (state - cache).abs().max().item(),
    }


def torch_typical(x, wkv, wgate, state, gamma, ratio, start):
    """Torch NPU baseline for the full-length, even-sized BSH cases in CASES."""
    batch, seq, _ = x.shape
    slots = state.shape[1]
    flat = x.view(-1, H)
    kv = torch.mm(flat, wkv.T, out_dtype=torch.float32).view(batch, seq, D)
    score = torch.mm(flat, wgate.T, out_dtype=torch.float32).view(batch, seq, D)
    tails = (kv[:, -slots:], score[:, -slots:])
    if start % ratio:
        # Consume the old slot before the last token overwrites it. That token waits for the next call.
        slot = (start - 1) % slots
        history = state.narrow(1, slot, 1)
        kv = torch.cat((history[:, :, :D], kv[:, :-1]), dim=1)
        score = torch.cat((history[:, :, D:], score[:, :-1]), dim=1)
    shift = (start + seq) % slots
    for dest, tail in zip(state.split(D, dim=-1), tails):
        dest[:, shift:].copy_(tail[:, : slots - shift])
        if shift:
            dest[:, :shift].copy_(tail[:, -shift:])
    if ratio == 2:
        scores = score.view(batch, -1, ratio, D).softmax(dim=2)
        kv = (scores * kv.view(batch, -1, ratio, D)).sum(dim=2)
    rounded = kv.bfloat16().float()
    inv = torch.rsqrt(rounded.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (rounded * inv * gamma.float()).bfloat16()
