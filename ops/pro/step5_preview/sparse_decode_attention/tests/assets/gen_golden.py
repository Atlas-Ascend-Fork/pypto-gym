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
"""Benchmark inputs, Torch references and precision checks for Step-5-Preview."""

from typing import NamedTuple

import torch


BENCHMARK_CASES = {
    # 请求数、query_len、KV group、heads、每请求页数、页大小、region 数、dtype。
    "qlen1-fp16": (1, 1, 4, 16, 512, 128, 512, "float16"),
    "qlen4-fp16": (1, 4, 4, 16, 512, 128, 512, "float16"),
    "qlen8-fp16": (1, 8, 4, 16, 512, 128, 512, "float16"),
    "g4-fp16": (1, 16, 4, 16, 512, 128, 512, "float16"),
    "g4-bf16": (1, 16, 4, 16, 512, 128, 512, "bfloat16"),
    "qlen32-fp16": (1, 32, 4, 16, 512, 128, 512, "float16"),
    "g2-fp16": (2, 8, 2, 16, 257, 128, 512, "float16"),
    "requests2-fp16": (2, 16, 4, 16, 512, 128, 512, "float16"),
    "page64-fp16": (1, 16, 4, 16, 1024, 64, 512, "float16"),
    "context16k-fp16": (1, 16, 4, 16, 128, 128, 512, "float16"),
    "regions128-fp16": (1, 16, 4, 16, 512, 128, 128, "float16"),
    "regions256-fp16": (1, 16, 4, 16, 512, 128, 256, "float16"),
}


def reference(query, cache, regions, table, positions, active, *, scale, query_len=1):
    """Evaluate sparse attention over the selected KV with FP64 Torch operations."""
    rows, heads, dim = query.shape
    _, groups, block_size, _ = cache.shape
    output_dtype = query.dtype
    result = torch.zeros((rows, heads, dim), dtype=torch.float64)
    for row in range(rows):
        position = int(positions[row])
        count = min(max(position, 0) // 8 + 1, regions.shape[1])
        if not active[row] or position < 0 or not count:
            continue
        slots = regions[row, regions.shape[1] - count:].to(torch.int64)
        tokens = (slots[:, None] * 8 + torch.arange(8)).flatten()
        valid = (tokens >= 0) & (tokens <= position)
        if not valid.any():
            continue
        tokens = tokens[valid]
        pages = table[row // (groups * query_len), tokens // block_size].long()
        keys, values = cache[pages, row % groups, tokens % block_size].double().split(dim, dim=-1)
        q = query[row].double()
        result[row] = ((q @ keys.T) * scale).softmax(dim=-1) @ values
    return result.to(output_dtype)


def check(actual, expected, *, atol=3e-3, rtol=1e-2):
    """Check every element and return the max absolute and floored relative errors."""
    actual, expected = actual.cpu(), expected.cpu()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    error = (actual.float() - expected.float()).abs()
    return {
        "max_abs_error": error.max().item() if error.numel() else 0.0,
        "max_floored_relative_error": (error / expected.float().abs().clamp_min(1e-3)).max().item()
        if error.numel() else 0.0,
    }


class AttentionInputs(NamedTuple):
    """The Q, KV and metadata tensors shared by the test and profiler."""

    query: torch.Tensor
    cache: torch.Tensor
    regions: torch.Tensor
    table: torch.Tensor
    positions: torch.Tensor
    active: torch.Tensor


def benchmark_inputs(case):
    """Generate the same independently sampled inputs for regression and profiling."""
    requests, query_len, groups, heads, pages, block, rc, dtype = BENCHMARK_CASES[case]
    rows = requests * query_len * groups
    dim = 192
    dtype = getattr(torch, dtype)
    generator = torch.Generator().manual_seed(30781)
    q = torch.randn(rows, heads, dim, generator=generator, dtype=torch.float16).to(dtype)
    cache = torch.randn(requests * pages, groups, block, 2 * dim, generator=generator, dtype=torch.float16)
    cache = cache.to(dtype)
    table = torch.randperm(requests * pages, generator=generator, dtype=torch.int32).view(requests, pages)
    # Sampling is independent for each query/group row and is without replacement within a row.
    regions = torch.stack([
        torch.randperm(pages * block // 8, generator=generator, dtype=torch.int64)[:rc]
        for _ in range(rows)
    ])
    positions = torch.full((rows,), pages * block - 1, dtype=torch.int64)
    active = torch.ones((rows,), dtype=torch.int32)
    return AttentionInputs(q, cache, regions, table, positions, active)


def make_torch_npu_reference(query, regions, table, positions, active, query_len, groups, block, scale):
    """Bind the Torch NPU composition and stage its constant indices before profiling."""
    device = query.device
    rows, _, dim = query.shape
    rc = regions.shape[1]
    pages = table.shape[1]
    lanes = torch.arange(8, device=device, dtype=torch.int32)
    slots = torch.arange(rc, device=device, dtype=torch.int32)
    row_ids = torch.arange(rows, device=device, dtype=torch.int32)
    row_groups = row_ids % groups
    table_offsets = row_ids // (query_len * groups) * pages

    def run(kv, output):
        flat_cache = kv.view(-1, 2 * dim)
        live = (positions.clamp_min(0) // 8 + 1).clamp_max(rc)
        selected = (slots[None, :] >= rc - live[:, None]) & (regions >= 0)
        token = regions[:, :, None] * 8 + lanes
        valid = (selected[:, :, None] & (token <= positions[:, None, None])
                 & (active[:, None, None] != 0)).flatten(1)
        safe_token = torch.where(valid, token.flatten(1), 0)
        page_ids = (table_offsets[:, None] + safe_token // block).flatten()
        physical_pages = torch.index_select(table.flatten(), 0, page_ids).view_as(safe_token)
        indices = ((physical_pages * groups + row_groups[:, None]) * block + safe_token % block).flatten()
        packed = torch.index_select(flat_cache, 0, indices).view(rows, rc * 8, 2 * dim)
        key, value = packed.split(dim, dim=-1)
        logits = torch.bmm(query, key.transpose(1, 2), out_dtype=torch.float32)
        logits.mul_(scale).masked_fill_(~valid[:, None, :], -torch.inf)
        prob = torch.softmax(logits, dim=-1).masked_fill_(~valid[:, None, :], 0).to(value.dtype)
        acc = torch.bmm(prob, value, out_dtype=torch.float32)
        output.copy_(acc)

    return run
