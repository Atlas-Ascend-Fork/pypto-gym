# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify
# it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file
# except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF
# ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
# FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text
# of the License.
"""Element offsets shared by the host workspace and the device views.

Kinds, in order: dem, rem, order, loads, jrep, overflow, counts, pcnt, dpre,
fixed, ord_rank, ord_end, state, zero, errors, padded_tpe, hist_error,
validation.
"""


def _step(offset, size):
    return (offset + size + 127) // 128 * 128


def count_stride(experts, routes):
    if experts != 16:
        return experts
    if routes <= 256:
        return experts
    if routes > 4096:
        return experts
    return 128


def route_count(tokens, choices):
    return tokens * choices


def chunk_count(routes):
    return (routes + 255) // 256


def padded_experts(experts):
    return (experts + 7) // 8 * 8


def cu_elems(ranks, experts):
    return 2 * (experts // ranks)


def etc_end(ranks, experts):
    return cu_elems(ranks, experts) + experts


def public_elems(ranks, experts, routes):
    return etc_end(ranks, experts) + routes


def offset_low(kind, ranks, experts, tokens, choices):
    """Offsets of dem through dpre. ``kind`` is 0..8."""
    routes = route_count(tokens, choices)
    chunks = chunk_count(routes)
    stride = count_stride(experts, routes)
    offset = 0
    if kind == 0:
        return offset
    offset = _step(offset, ranks * experts)
    if kind == 1:
        return offset
    offset = _step(offset, experts * ranks)
    if kind == 2:
        return offset
    offset = _step(offset, experts * ranks)
    if kind == 3:
        return offset
    offset = _step(offset, ranks)
    if kind == 4:
        return offset
    offset = _step(offset, ranks * experts)
    if kind == 5:
        return offset
    offset = _step(offset, ranks)
    if kind == 6:
        return offset
    offset = _step(offset, chunks * stride)
    if kind == 7:
        return offset
    return _step(offset, experts * chunks)


def offset_high(kind, ranks, experts, tokens, choices):
    """Offsets of fixed through validation. ``kind`` is 9..17."""
    routes = route_count(tokens, choices)
    offset = _step(offset_low(8, ranks, experts, tokens, choices), experts)
    if kind == 9:
        return offset
    offset = _step(offset, experts)
    if kind == 10:
        return offset
    offset = _step(offset, experts * (ranks + 1))
    if kind == 11:
        return offset
    offset = _step(offset, experts * (ranks + 1))
    if kind == 12:
        return offset
    offset = _step(offset, 1)
    if kind == 13:
        return offset
    offset = _step(offset, routes)
    if kind == 14:
        return offset
    offset = _step(offset, 1)
    if kind == 15:
        return offset
    offset = _step(offset, padded_experts(experts))
    if kind == 16:
        return offset
    return _step(offset, 1)


def workspace_offset(kind, ranks, experts, tokens, choices):
    if kind <= 8:
        return offset_low(kind, ranks, experts, tokens, choices)
    return offset_high(kind, ranks, experts, tokens, choices)


def workspace_total(ranks, experts, tokens, choices):
    return _step(workspace_offset(17, ranks, experts, tokens, choices), tokens)


def _span_shape(kind, ranks, experts, tokens, choices):
    routes = route_count(tokens, choices)
    chunks = chunk_count(routes)
    stride = count_stride(experts, routes)
    epn = experts // ranks
    if kind == 0:
        return (ranks, experts), ranks * experts
    if kind == 1:
        return (experts, ranks), experts * ranks
    if kind == 2:
        return (experts, ranks), experts * ranks
    if kind == 3:
        return (ranks,), ranks
    if kind == 4:
        return (ranks, experts), ranks * experts
    if kind == 5:
        return (ranks,), ranks
    if kind == 6:
        return (chunks, stride), chunks * stride
    if kind == 7:
        return (experts, chunks), experts * chunks
    if kind == 8:
        return (experts,), experts
    if kind == 9:
        return (experts,), experts
    if kind == 10:
        return (experts, ranks + 1), experts * (ranks + 1)
    if kind == 11:
        return (experts, ranks + 1), experts * (ranks + 1)
    if kind == 12:
        return (1, 1, 1), 1
    if kind == 13:
        return (routes,), routes
    if kind == 14:
        return (1,), 1
    if kind == 15:
        return (1, padded_experts(experts)), padded_experts(experts)
    if kind == 16:
        return (1,), 1
    return (tokens,), tokens


_SPAN_NAMES = (
    "dem",
    "rem",
    "order",
    "loads",
    "jrep",
    "overflow",
    "counts",
    "pcnt",
    "dpre",
    "fixed",
    "ord_rank",
    "ord_end",
    "state",
    "zero",
    "errors",
    "padded_tpe",
    "hist_error",
    "validation",
)


def workspace_spans(ranks, experts, tokens, choices):
    """Return device-order spans (name, shape, offset, size) and total size."""
    spans = []
    for kind, name in enumerate(_SPAN_NAMES):
        shape, size = _span_shape(kind, ranks, experts, tokens, choices)
        spans.append(
            (
                name,
                shape,
                workspace_offset(kind, ranks, experts, tokens, choices),
                size,
            )
        )
    return spans, workspace_total(ranks, experts, tokens, choices)
