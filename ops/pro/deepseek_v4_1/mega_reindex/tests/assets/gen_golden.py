# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Seeded CPU data and a PyTorch implementation of the operator equations."""

from functools import lru_cache
import math
from typing import NamedTuple

import torch


class FrontInputs(NamedTuple):
    x: torch.Tensor
    wa: torch.Tensor
    sa: torch.Tensor
    ww: torch.Tensor
    gamma: torch.Tensor
    wb: torch.Tensor
    sb: torch.Tensor
    rope: torch.Tensor


@lru_cache(maxsize=1)
def front_inputs():
    generator = torch.Generator().manual_seed(2026)
    x = torch.randint(-4, 5, (8, 5120), generator=generator).bfloat16() / 4
    wa = torch.zeros((1280, 5120))
    wb = torch.zeros((4096, 1280))
    # Dyadic coefficients keep the two sparse projections exact in FP32.
    for weight in (wa, wb):
        row = torch.arange(weight.shape[0])
        weight[row, (37 * row) % weight.shape[1]] = 1
        weight[row, (37 * row + 31) % weight.shape[1]] = -0.5
    sa = torch.full((1280, 80, 2), 127, dtype=torch.uint8)
    sb = torch.full((4096, 20, 2), 127, dtype=torch.uint8)
    sa[::3, ::2] = 126
    sb[::3, ::2] = 128
    ww = torch.zeros((32, 5120), dtype=torch.bfloat16)
    head = torch.arange(32)
    ww[head, 512 + head] = 2
    ww[head, 4096 + head] = -1
    gamma = torch.where(torch.arange(1280) % 3 == 0, 0.5, 1.0).bfloat16()
    rope = torch.zeros((8, 32, 2))
    rope[..., 0] = 1
    rope[:, 1::2, 0] = 0
    rope[:, 1::2, 1] = 1
    return FrontInputs(x, wa.to(torch.float8_e4m3fn), sa, ww, gamma, wb.to(torch.float8_e4m3fn), sb, rope)


def make_keys(tokens):
    generator = torch.Generator().manual_seed(2027)
    payload = torch.randint(0, 256, (tokens, 1, 64), dtype=torch.uint8, generator=generator)
    scale = torch.randint(126, 129, (tokens, 1, 2, 2), dtype=torch.uint8, generator=generator)
    return payload, scale


def _scale_for(groups, maximum, floor):
    ratio = groups.abs().amax(-1, keepdim=True).clamp_min(floor) / maximum
    fraction, exponent = torch.frexp(ratio)
    power = exponent - (fraction == 0.5).int()
    return torch.exp2(power.float()), (power.squeeze(-1) + 127).to(torch.uint8)


def _mx8(values):
    groups = values.float().unflatten(-1, (-1, 32))
    scale, encoded_scale = _scale_for(groups, 448, 1e-4)
    fp8 = (groups / scale).to(torch.float8_e4m3fn)
    return (fp8.float() * scale).flatten(-2), fp8.view(torch.uint8).flatten(-2), encoded_scale


def _decode_groups(values, scale):
    return (values.float().unflatten(-1, (-1, 32)) * torch.exp2(scale.float().flatten(-2) - 127).unsqueeze(-1)).flatten(
        -2
    )


_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _mx4(values):
    groups = values.unflatten(-1, (-1, 32))
    scale, encoded_scale = _scale_for(groups, 6, 6 * 2**-126)
    scaled = groups / scale
    magnitude = scaled.abs()
    midpoints = (_FP4[:-1] + _FP4[1:]) / 2
    code = torch.bucketize(magnitude.contiguous(), midpoints)
    # bucketize puts midpoint ties in the lower bucket. Keep the even code.
    odd_tie = ((code % 2) == 1) & (magnitude == midpoints[code.clamp(max=6)])
    code = (code + odd_tie.long() + 8 * (scaled < 0)).to(torch.uint8).flatten(-2)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed, encoded_scale.unflatten(-1, (2, 2))


def _decode_mx4(payload, scale):
    code = torch.stack((payload & 15, payload >> 4), dim=-1).flatten(-2).long()
    value = _FP4[code & 7] * torch.where(code < 8, 1, -1)
    return _decode_groups(value, scale)


@lru_cache(maxsize=1)
def golden_front():
    x, wa, sa, ww, gamma, wb, sb, rope = front_inputs()
    quant_x, xq, xs = _mx8(x)
    qa = (quant_x @ _decode_groups(wa, sa).T).bfloat16()
    raw = qa.float()
    qr = (raw * (raw.square().mean(dim=-1, keepdim=True) + 1e-20).rsqrt() * gamma.float()).bfloat16()
    quant_qr, rq, rs = _mx8(qr)
    projected = (quant_qr @ _decode_groups(wb, sb).T).bfloat16().float().reshape(-1, 32, 128)
    even, odd = projected[..., 64::2], projected[..., 65::2]
    cos, sin = rope[:, None, :, 0], rope[:, None, :, 1]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    q, q_scale = _mx4(torch.cat((projected[..., :64], rotated), dim=-1).bfloat16().float())
    w_raw = x.float() @ ww.float().T
    w = (w_raw / 64).bfloat16()
    front = dict(
        xq=xq, xs=xs.unflatten(-1, (80, 2)), qa=qa, qr=qr, rq=rq, rs=rs.unflatten(-1, (20, 2)), w_raw=w_raw, w=w
    )
    return front, q, q_scale


def golden_tail(batch, seq, capacity, topk, key, scales, blocks, counts, usedq, usedk, *, page_size=0, table=None):
    rows = batch * seq
    storage = min(capacity, 16384)
    width = math.ceil(storage / 256) * 256
    compact = capacity > storage
    front, q, q_scale = golden_front()
    row_ids = torch.arange(rows) % q.shape[0]
    queries = _decode_mx4(q[row_ids], q_scale[row_ids])
    keys = _decode_mx4(key.squeeze(1), scales.squeeze(1))
    weights = front["w"][row_ids].float()
    score = torch.full((rows, width), -torch.inf, dtype=torch.bfloat16)
    indices = torch.full((rows, topk), -1, dtype=torch.int32)
    block_mask = torch.zeros((rows, width // 8), dtype=torch.uint8)
    visible = torch.empty(rows, dtype=torch.int32)
    for row in range(rows):
        b, local = divmod(row, seq)
        limit = max(0, int(usedk[b]) - int(usedq[b]) + local + 1) if local < usedq[b] else 0
        visible[row] = storage if compact else limit
        block_ids = blocks[row, 0, : counts[row]].long().sort().values
        live = (limit - block_ids * 8).clamp(0, 8)
        slots = torch.arange(block_ids.numel()) if compact else block_ids
        block_mask[row, slots] = live.to(torch.uint8) if compact else 1
        offsets = torch.arange(8)
        valid = offsets[None, :] < live[:, None]
        logical = (block_ids[:, None] * 8 + offsets)[valid]
        columns = (slots[:, None] * 8 + offsets)[valid]
        if page_size:
            physical = table[b, logical // page_size].long() * page_size + logical % page_size
        else:
            physical = b * capacity + logical
        dots = (queries[row] @ keys[physical].T).bfloat16().float().clamp_min(0)
        reduced = torch.zeros_like(logical, dtype=torch.bfloat16)
        for head in range(32):
            reduced = (reduced.float() + dots[head] * weights[row, head]).bfloat16()
        score[row, columns] = reduced
        chosen = logical[reduced.argsort(descending=True, stable=True)[:topk]]
        indices[row, : chosen.numel()] = chosen.sort().values.to(torch.int32)
    return dict(
        q=q[row_ids], q_scale=q_scale[row_ids], score=score, indices=indices, block_mask=block_mask,
        visible_lengths=visible,
    )
