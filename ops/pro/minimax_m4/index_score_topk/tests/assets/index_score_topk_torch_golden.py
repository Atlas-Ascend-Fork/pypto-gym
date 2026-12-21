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
"""MiniMax M4 index_score_topk reference composed of eager PyTorch operations.

The benchmark supplies all six tensors on the same NPU. The eager
reference reads integer metadata on the host for validation and grouping.
Run with autocast disabled and synchronize outside this function.
"""

import torch


TOP_K = 128
HEADS = 16
DIM = 128
CENTERS = 4
SCALE = DIM ** -0.5
MAX_DOC = 1_048_576
# Bound a single FP32 dot-product temporary to 128 MiB, independently of Tq.
DOT_ELEMENTS = (128 << 20) // 4
INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


def _metadata(value, name):
    if not isinstance(value, torch.Tensor) or value.dtype not in INT_DTYPES:
        raise TypeError(f"{name} must be an integer tensor")
    return value.to(device="cpu", dtype=torch.int64)


def _winners(scores, slots):
    """Exact lexicographic selection, including ties at the K-th score.

    The first topk supplies only a threshold, never its arbitrary tie indices.
    Strict winners outrank ties. Within each band smaller column IDs win.
    All integer priority keys are exact FP32 values (at most 2 * 65536).
    """
    width = scores.shape[1]
    cutoff = scores.topk(slots, dim=1, sorted=False).values.amin(1, keepdim=True)
    col = torch.arange(width, device=scores.device, dtype=torch.float32)
    keys = torch.where(scores > cutoff, 2 * width - col,
                       torch.where(scores == cutoff, width - col, 0.0))
    chosen = keys.topk(slots, dim=1, sorted=False).indices
    return chosen.to(torch.float32).sort(dim=1).values.to(torch.int32)


def _long_rows(q, k, visible, init, local, fp16):
    """One document, any query order. k begins at this document's first center."""
    slots = TOP_K - init - local
    tail = visible - local
    width = int(tail.max()) - init
    device = q.device
    ends = tail.to(device=device, dtype=torch.int32).view(-1, 1)
    prefix = torch.arange(init, dtype=torch.int32, device=device) if init else None
    suffix = torch.arange(local, dtype=torch.int32, device=device)
    cols = torch.arange(width, device=device, dtype=torch.int32)
    # local >= 1, so all blocks in this interval have four complete centers.
    kt = k[init * CENTERS:(init + width) * CENTERS, 0, :].float().t()
    rows_per_chunk = max(1, DOT_ELEMENTS // (HEADS * width * CENTERS))
    parts = []
    for start in range(0, q.shape[0], rows_per_chunk):
        query = q[start:start + rows_per_chunk]
        size = query.shape[0]
        end = ends[start:start + size]
        # Keep the product in FP32 even in FP16 ranking mode. Rounding a
        # BF16 matmul output before the max would change the selected blocks.
        dots = torch.mm(query.reshape(-1, DIM).float(), kt)
        scores = dots.view(size, HEADS, width, CENTERS).amax(dim=(1, 3))
        del dots
        scores = scores * SCALE
        if fp16:
            scores = scores.half().float()
        # Invalid candidates are a suffix. Even if valid scores become -inf
        # in FP16, smaller valid column IDs take priority over this suffix.
        scores = scores.masked_fill(cols >= end - init, -torch.inf)
        selected = _winners(scores, slots) + init
        fields = [selected, end + suffix]
        if prefix is not None:
            fields.insert(0, prefix.expand(size, -1))
        parts.append(torch.cat(fields, dim=1))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _validate_qk(index_q, index_k, use_fp16_score):
    """Check the ranking mode and dense BF16 inputs."""
    if not isinstance(use_fp16_score, bool):
        raise TypeError("use_fp16_score must be a bool")
    if not isinstance(index_q, torch.Tensor) or not isinstance(index_k, torch.Tensor):
        raise TypeError("index_q and index_k must be torch tensors")
    if index_q.dtype != torch.bfloat16 or index_k.dtype != torch.bfloat16:
        raise TypeError("index_q and index_k must be bfloat16")
    if index_q.device != index_k.device:
        raise ValueError("index_q and index_k must be on the same device")
    if not index_q.is_contiguous() or not index_k.is_contiguous():
        raise ValueError("index_q and index_k must be contiguous")
    if index_q.ndim != 3 or index_q.shape[1:] != (HEADS, DIM):
        raise ValueError("index_q must have shape [Tq, 16, 128]")
    if index_k.ndim != 3 or index_k.shape[1:] != (1, DIM):
        raise ValueError("index_k must have shape [Tw, 1, 128]")


def _validate_inputs(index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
                     init_blocks, local_blocks, use_fp16_score):
    """Validate the input contract and return metadata for grouping."""
    _validate_qk(index_q, index_k, use_fp16_score)
    tq = index_q.shape[0]
    pos = _metadata(positions, "positions")
    doc = _metadata(query_docs, "query_docs")
    lengths = _metadata(doc_lengths, "doc_lengths")
    offsets = _metadata(cu_centers, "cu_centers")
    if pos.shape != (tq,) or doc.shape != (tq,):
        raise ValueError("provide one position and document per query")
    if lengths.ndim != 1 or ((lengths < 0) | (lengths > MAX_DOC)).any():
        raise ValueError("document lengths must be in [0, 1048576] original tokens")
    expected = torch.cat((lengths.new_zeros(1), ((lengths + 3) // 4).cumsum(0)))
    if not torch.equal(expected, offsets) or int(offsets[-1]) != index_k.shape[0]:
        raise ValueError("provide compact center offsets without inter-document padding")
    if type(init_blocks) is not int or type(local_blocks) is not int:
        raise TypeError("forced-block counts must be integers")
    if init_blocks < 0 or local_blocks < 1 or init_blocks + local_blocks > TOP_K:
        raise ValueError("invalid forced-block budget")
    active = pos != -1
    docs = doc[active]
    if ((docs < 0) | (docs >= lengths.numel())).any() or (
            (pos[active] < 0) | (pos[active] >= lengths[docs])).any():
        raise ValueError("active query position must be inside its document")
    return pos, doc, offsets


@torch.no_grad()
def index_score_topk(index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
                     *, init_blocks=1, local_blocks=9, use_fp16_score=False):
    """Return INT32 block_ids[Tq,128] and valid_block_counts[Tq] on Q's device."""
    pos, doc, offsets = _validate_inputs(
        index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
        init_blocks, local_blocks, use_fp16_score,
    )
    tq = index_q.shape[0]
    device = index_q.device
    visible = pos // 16 + 1
    counts = visible.clamp_max(TOP_K).to(device=device, dtype=torch.int32)
    if not tq:
        return torch.empty((0, TOP_K), dtype=torch.int32, device=device), counts
    long_rows = visible > TOP_K
    slots = TOP_K - init_blocks - local_blocks
    if slots == 0 or not long_rows.all():
        col = torch.arange(TOP_K, dtype=torch.int32, device=device)
        ids = torch.where(col < counts[:, None], col, -1)
        if slots == 0:
            # Shift the tail of a long row to its last local_blocks positions.
            extra = (visible - TOP_K).clamp_min(0).to(device=device, dtype=torch.int32)
            return ids + torch.where(col >= init_blocks, extra[:, None], 0), counts
        if not long_rows.any():
            return ids, counts
    if long_rows.all() and (doc == doc[0]).all():
        start = int(offsets[int(doc[0])])
        return _long_rows(index_q, index_k[start:], visible, init_blocks,
                          local_blocks, use_fp16_score), counts
    if long_rows.all():
        ids = torch.empty((tq, TOP_K), device=device, dtype=torch.int32)
    # Group only the long rows, never using an invalid row's document ID.
    rows = long_rows.nonzero().flatten()
    rows = rows[doc[rows].argsort()]
    unique, sizes = torch.unique_consecutive(doc[rows], return_counts=True)
    row_map = rows.to(device=device)
    first = 0
    for d, n in zip(unique.tolist(), sizes.tolist()):
        idx = row_map[first:first + n]
        q = index_q.index_select(0, idx)
        k = index_k[int(offsets[d]):int(offsets[d + 1])]
        packed = _long_rows(q, k, visible[rows[first:first + n]], init_blocks,
                            local_blocks, use_fp16_score)
        ids.index_copy_(0, idx, packed)
        first += n
    return ids, counts
