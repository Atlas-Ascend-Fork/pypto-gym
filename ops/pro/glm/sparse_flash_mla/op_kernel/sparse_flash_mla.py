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

"""PyPTO-Pro implementation of ``sparse_flash_mla`` (Ascend 950DT).

Contract
--------
For each query and head, gather its valid sparse KV entries and compute::

    score[j] = softmax_scale * dot(q, kv[index[j]])
    denominator = exp(sink) + sum(exp(score[j]))
    out = sum(exp(score[j]) * kv[index[j]]) / denominator
    lse = log(denominator)

Q/KV and out are BF16; denominator and PV accumulation are FP32. The
probability entering PV is rounded to BF16. KV is shared by all 64 heads
and serves as both K and V. Inputs are read-only; out and lse are returned.

Design
------
* One Cube work item owns one query's 64 heads, with key tiles of 128.
* Vector gathers KV through UB, packs NZ, and commits it to shared L1.
* Three KV slots and two score/probability slots overlap gather, QK,
  exponentiation, and PV. Cross-core events protect ready and free slots.
* Eight 64-column PV stripes retain separate FP32 L0C accumulators.
* TopK=2051 uses sixteen full tiles and three valid entries in the last
  16-row fragment. Invalid indices and per-query prefix lengths are masked.

Configuration
-------------
The kernel builder specializes query count, KV length, and sparse width.
Device math and transfers remain in the builder; the public wrapper pads
indices, caches the specialization, allocates optional outputs, and launches.
See README.md for the interface and DESIGN.md for tiling and synchronization.

CodeCheck exceptions
--------------------
* G.FNM.03: PyPTO kernel helpers take tile groups, static buffers, and event
  state positionally; packing them into a dataclass would hide buffer
  ownership and is not supported by the JIT trace.
* Large function / complexity / depth: keep static buffer ownership and
  cross-core event order visible in the single-kernel pipeline. SIMD VF
  helpers are void-only; register weights and masks remain with their
  consumers rather than adding UB round trips only to shorten a function.
* Duplicate code: post-update VF stores remain in their owning row loops
  because VF callees receive tile pointers by value. The remaining pipeline
  call sites follow the explicit positional buffer ABI and hot-path dataflow.
"""

from typing import Callable, NamedTuple

import pypto_pro.language as pl
import torch
from pypto_pro.language import Vf
from pypto_pro.runtime.platform import get_platform_info

BF16 = pl.DT_BF16
FP32 = pl.DT_FP32
I32 = pl.DT_INT32
D = 512
H = 64


class _VectorFunctions(NamedTuple):
    """Vector functions produced by :func:`_make_vector_functions`."""

    initialize_denominators: Callable
    softmax_tile: Callable
    normalize_output: Callable
    pack_key_value_chunk: Callable
    pack_key_value_tail: Callable
    compute_short_query: Callable
    clear_short_query_buffers: Callable


class _BufferAddresses(NamedTuple):
    """L1 and UB byte offsets for one kernel specialization."""

    shared_input: int
    query: int
    shared_p: int
    sinks: int
    denominators: int
    l_snapshot: int
    lse_local: int
    shared_score: int
    result_local: int
    output_local: int
    staging: int
    gather: int
    p_low: int
    topk: int
    idxchk: int


def _align_buffer_bytes(n):
    return (n + 63) // 64 * 64


def _plan_buffers(key_block, kvdepth, half_rows, pitch):
    shared_input = 0
    query = shared_input + key_block * D * 2 * kvdepth
    shared_p = query + H * D * 2
    sinks = 0
    denominators = sinks + _align_buffer_bytes(H * 4)
    l_snapshot = denominators + _align_buffer_bytes(half_rows * 4)
    lse_local = l_snapshot + _align_buffer_bytes(half_rows * 4 * 2)
    shared_score = lse_local + _align_buffer_bytes(half_rows * 4)
    result_local = shared_score + 2 * _align_buffer_bytes(half_rows * key_block * 4)
    output_local = result_local + _align_buffer_bytes(half_rows * D * 4)
    staging = output_local + _align_buffer_bytes(half_rows * D * 2)
    gather = staging + 2 * _align_buffer_bytes(32 * 272 * 2) + 2 * _align_buffer_bytes(16 * D * 2)
    p_low = gather + _align_buffer_bytes(key_block * 4)
    topk = p_low + _align_buffer_bytes(pitch * key_block * 2)
    idxchk = topk + _align_buffer_bytes(32)
    return _BufferAddresses(
        shared_input, query, shared_p, sinks, denominators, l_snapshot, lse_local,
        shared_score, result_local, output_local, staging, gather, p_low, topk, idxchk,
    )


def _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, offset, first, last):
    qa = left_qk.next()
    kb = right_qk.next()
    pl.set_validshape(qa, [H, 64])
    pl.set_validshape(kb, [64, active_keys])
    pl.move(qa, loaded_query, [0, offset])
    pl.move(kb, transposed, [offset, 0])
    if first:
        pl.matmul(acc, qa, kb, phase=pl.AccPhase.Partial)
    elif last:
        pl.matmul_acc(acc, acc, qa, kb, phase=pl.AccPhase.Final)
    else:
        pl.matmul_acc(acc, acc, qa, kb, phase=pl.AccPhase.Partial)


def _load_short_query_kv(si, sk, kv_frag, length, kv_count):
    for key in pl.range(4):
        if key < length:
            selected = pl.min(pl.max(pl.getval(si, key), 0), kv_count - 1)
            key_end = key + 1
            pl.load(sk[key:key_end, :], kv_frag, [selected, 0])


def _accumulate_value_stripe(
    block, active_keys, column, probability, values, right_pv, accumulator, result, blocks
):
    acc = accumulator.current()
    value = right_pv.next()
    pl.set_validshape(value, [active_keys, 64])
    pl.move(value, values, [0, column])
    if block == 0:
        pl.matmul(acc, probability, value, phase=pl.AccPhase.Partial)
    elif block == blocks - 1:
        pl.matmul_acc(acc, acc, probability, value, phase=pl.AccPhase.Final)
    else:
        pl.matmul_acc(acc, acc, probability, value, phase=pl.AccPhase.Partial)
    if block == blocks - 1:
        column_end = column + 64
        dst = result[:, column:column_end]
        pl.move(dst, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final)


@pl.vector_function
def _accumulate_short_query_values(
    weight0, weight1, weight2, weight3, denominator, kv_short, result_out, row, length
):
    mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    one = Vf.full(1.0, mask, dtype=FP32)
    tiny = Vf.full(1e-30, mask, dtype=FP32)
    safe = Vf.max(denominator, tiny, mask)
    inverse = Vf.div(one, safe, mask)
    for d in pl.range(D // 64):
        numerator = Vf.full(0.0, mask, dtype=FP32)
        if length > 0:
            value_b0 = Vf.load_align(kv_short, [0, d * 64])
            value_packed0, _ = Vf.interleave(value_b0, value_b0)
            value_f0 = Vf.astype(value_packed0, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
            term0 = Vf.mul(weight0, value_f0, mask)
            numerator = Vf.add(numerator, term0, mask)
        if length > 1:
            value_b1 = Vf.load_align(kv_short, [1, d * 64])
            value_packed1, _ = Vf.interleave(value_b1, value_b1)
            value_f1 = Vf.astype(value_packed1, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
            term1 = Vf.mul(weight1, value_f1, mask)
            numerator = Vf.add(numerator, term1, mask)
        if length > 2:
            value_b2 = Vf.load_align(kv_short, [2, d * 64])
            value_packed2, _ = Vf.interleave(value_b2, value_b2)
            value_f2 = Vf.astype(value_packed2, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
            term2 = Vf.mul(weight2, value_f2, mask)
            numerator = Vf.add(numerator, term2, mask)
        if length > 3:
            value_b3 = Vf.load_align(kv_short, [3, d * 64])
            value_packed3, _ = Vf.interleave(value_b3, value_b3)
            value_f3 = Vf.astype(value_packed3, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
            term3 = Vf.mul(weight3, value_f3, mask)
            numerator = Vf.add(numerator, term3, mask)
        answer = Vf.mul(numerator, inverse, mask)
        narrow = Vf.astype(answer, mask, dtype=BF16, layout=pl.CastLayout.ZERO)
        Vf.store_align(result_out, narrow, mask, [row, d * 64], dist=pl.StoreDist.PACK_B32)


# Vector functions: masking, softmax, NZ packing, and output normalization.
def _make_vector_functions(key_block, kv_count, masked=True, check_index=True):
    """Keep post-update stores in their owning VF loop: callee pointers are by value."""
    half_rows = H // 2
    pitch = half_rows + 1
    nchunk = key_block // 64

    @pl.vector_function
    def _initialize_denominators(sinks_tile, denominators, sink_base):
        mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        for row in pl.range(half_rows):
            s = Vf.load_align(sinks_tile, sink_base + row, dist=pl.LoadDist.BRC_B32)
            e = Vf.exp(s, mask)
            Vf.store_align(denominators, e, mask, row, dist=pl.StoreDist.FIRST_ELEMENT)
        Vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    @pl.vector_function
    def _softmax_tile(score, low, denominators, l_snapshot, scale, v0, v1, idxf, normalize_before_cast, sorted_mode):
        mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        half_mask = Vf.update_mask(key_block, dtype=BF16)
        neg = Vf.full(-1e30, mask, dtype=FP32)
        if masked:
            mv0 = Vf.update_mask(v0, dtype=FP32)
            if nchunk == 2:
                mv1 = Vf.update_mask(v1, dtype=FP32)
        if sorted_mode:
            izero = Vf.full(0, mask, dtype=I32)
            ione = Vf.full(1, mask, dtype=I32)
            itop = Vf.full(kv_count - 1, mask, dtype=I32)
            ix0 = Vf.load_align(idxf, [0, 0])
            ix1 = Vf.load_align(idxf, [0, 64])
            ca0 = Vf.max(Vf.min(ix0, itop, mask), izero, mask)
            ca1 = Vf.max(Vf.min(ix1, itop, mask), izero, mask)
            valid0 = Vf.move(ione, mask)
            valid1 = Vf.move(ione, mask)
            if check_index:
                ibad0 = Vf.ne(ix0, ca0, mask)
                ibad1 = Vf.ne(ix1, ca1, mask)
                valid0 = Vf.select(izero, valid0, ibad0)
                valid1 = Vf.select(izero, valid1, ibad1)
            if masked:
                valid0 = Vf.select(valid0, izero, mv0)
                valid1 = Vf.select(valid1, izero, mv1)
            even_valid, odd_valid = Vf.de_interleave(valid0, valid1)
            even_addr, odd_addr = Vf.de_interleave(ca0, ca1)
            swap = Vf.lt(odd_addr, even_addr, mask)
            sorted_even = Vf.select(odd_valid, even_valid, swap)
            sorted_odd = Vf.select(even_valid, odd_valid, swap)
            physical0, physical1 = Vf.interleave(sorted_even, sorted_odd)
            bad0 = Vf.eq(physical0, izero, mask)
            bad1 = Vf.eq(physical1, izero, mask)
        elif check_index:
            zero = Vf.full(0.0, mask, dtype=FP32)
            top = Vf.full(float(kv_count - 1), mask, dtype=FP32)
            i0 = Vf.astype(Vf.load_align(idxf, [0, 0]), mask, dtype=FP32)
            bad0 = Vf.ne(i0, Vf.max(Vf.min(i0, top, mask), zero, mask), mask)
            if nchunk == 2:
                i1 = Vf.astype(Vf.load_align(idxf, [0, 64]), mask, dtype=FP32)
                bad1 = Vf.ne(i1, Vf.max(Vf.min(i1, top, mask), zero, mask), mask)
        for row in pl.range(half_rows):
            s0 = Vf.load_align(score, [row, 0])
            s0 = Vf.muls(s0, scale, mask)
            if sorted_mode:
                s0 = Vf.select(neg, s0, bad0)
            else:
                if masked:
                    s0 = Vf.select(s0, neg, mv0)
                if check_index:
                    s0 = Vf.select(neg, s0, bad0)
            p0 = Vf.exp(s0, mask)
            sum_lanes = Vf.move(p0, mask)
            if nchunk == 2:
                s1 = Vf.load_align(score, [row, 64])
                s1 = Vf.muls(s1, scale, mask)
                if sorted_mode:
                    s1 = Vf.select(neg, s1, bad1)
                else:
                    if masked:
                        s1 = Vf.select(s1, neg, mv1)
                    if check_index:
                        s1 = Vf.select(neg, s1, bad1)
                p1 = Vf.exp(s1, mask)
                sum_lanes = Vf.add(p0, p1, mask)
            else:
                p1 = p0
            sum_scalar = Vf.reduce_sum(sum_lanes, mask)
            block_sum = Vf.full(sum_scalar, mask)
            old_sum = Vf.load_align(denominators, row, dist=pl.LoadDist.BRC_B32)
            new_sum = Vf.add(old_sum, block_sum, mask)
            Vf.store_align(denominators, new_sum, mask, row, dist=pl.StoreDist.FIRST_ELEMENT)
            Vf.store_align(l_snapshot, new_sum, mask, row, dist=pl.StoreDist.FIRST_ELEMENT)
            if normalize_before_cast:
                tiny = Vf.full(1e-30, mask, dtype=FP32)
                safe_sum = Vf.max(new_sum, tiny, mask)
                p0 = Vf.div(p0, safe_sum, mask)
                if nchunk == 2:
                    p1 = Vf.div(p1, safe_sum, mask)
            h0 = Vf.astype(p0, mask, dtype=BF16, layout=pl.CastLayout.ZERO)
            if nchunk == 2:
                h1 = Vf.astype(p1, mask, dtype=BF16, layout=pl.CastLayout.ZERO)
                packed, _ = Vf.de_interleave(h0, h1)
            else:
                packed, _ = Vf.de_interleave(h0, h0)
            Vf.store_align(
                low, packed, half_mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=pitch, repeat_stride=1, post_update=True,
            )
        Vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    @pl.vector_function
    def _normalize_output(result, l_snapshot, result_out, lse_tile, short_query):
        mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        one = Vf.full(1.0, mask, dtype=FP32)
        for row in pl.range(half_rows):
            denom = Vf.load_align(l_snapshot, row, dist=pl.LoadDist.BRC_B32)
            lse_val = Vf.log(denom, mask)
            tiny = Vf.full(1e-30, mask, dtype=FP32)
            safe_denom = Vf.max(denom, tiny, mask)
            if short_query:
                inverse = Vf.move(one, mask)
            else:
                inverse = Vf.div(one, safe_denom, mask)
            Vf.store_align(lse_tile, lse_val, mask, row, dist=pl.StoreDist.FIRST_ELEMENT)
            for chunk in pl.range(D // 64):
                partial = Vf.load_align(result, [row, chunk * 64])
                normalized = Vf.mul(partial, inverse, mask)
                narrow = Vf.astype(normalized, mask, dtype=BF16, layout=pl.CastLayout.ZERO)
                Vf.store_align(result_out, narrow, mask, [row, chunk * 64], dist=pl.StoreDist.PACK_B32)
        Vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    @pl.vector_function
    def _pack_key_value_chunk(source, target0, target1, target2, target3):
        mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
        for row in pl.range(16):
            value0 = Vf.load_align(source, [row, 0])
            value1 = Vf.load_align(source, [row, 128])
            value2 = Vf.load_align(source, [row, 256])
            value3 = Vf.load_align(source, [row, 384])
            Vf.store_align(
                target0, value0, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            Vf.store_align(
                target1, value1, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            Vf.store_align(
                target2, value2, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            Vf.store_align(
                target3, value3, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
        Vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    # TopK=2051 has three real rows in its final 16-row Cube fragment.
    @pl.vector_function
    def _pack_key_value_tail(source, target0, target1, target2, target3):
        mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
        zeros = Vf.full(0.0, mask, dtype=BF16)
        for row in pl.range(3):
            value0 = Vf.load_align(source, [row, 0])
            Vf.store_align(
                target0, value0, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            value1 = Vf.load_align(source, [row, 128])
            Vf.store_align(
                target1, value1, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            value2 = Vf.load_align(source, [row, 256])
            Vf.store_align(
                target2, value2, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            value3 = Vf.load_align(source, [row, 384])
            Vf.store_align(
                target3, value3, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
        for _zero_row in pl.range(13):
            value0 = Vf.move(zeros, mask)
            Vf.store_align(
                target0, value0, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            value1 = Vf.move(zeros, mask)
            Vf.store_align(
                target1, value1, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            value2 = Vf.move(zeros, mask)
            Vf.store_align(
                target2, value2, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
            value3 = Vf.move(zeros, mask)
            Vf.store_align(
                target3, value3, mask, data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=17, repeat_stride=1, post_update=True,
            )
        Vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    @pl.vector_function
    def _clear_short_query_buffers(q_short, kv_short):
        mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
        zero = Vf.full(0.0, mask, dtype=BF16)
        for chunk in pl.range(33 * D // 128):
            Vf.store_align(q_short, zero, mask, chunk * 128)
        for chunk in pl.range(5 * D // 128):
            Vf.store_align(kv_short, zero, mask, chunk * 128)
        Vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    @pl.vector_function
    def _compute_short_query(q_short, kv_short, indices, sinks_tile, sink_base, length, scale, result_out, lse_tile):
        mask = Vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        zero = Vf.full(0.0, mask, dtype=FP32)
        index_lo = Vf.full(0, mask, dtype=I32)
        index_hi = Vf.full(kv_count - 1, mask, dtype=I32)
        for row in pl.range(half_rows):
            sink = Vf.load_align(sinks_tile, sink_base + row, dist=pl.LoadDist.BRC_B32)
            denominator = Vf.exp(sink, mask)
            if length > 0:
                lanes0 = Vf.full(0.0, mask, dtype=FP32)
                for d in pl.range(D // 64):
                    qb0 = Vf.load_align(q_short, [row, d * 64])
                    qpacked0, _ = Vf.interleave(qb0, qb0)
                    qf0 = Vf.astype(qpacked0, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    kb0 = Vf.load_align(kv_short, [0, d * 64])
                    kpacked0, _ = Vf.interleave(kb0, kb0)
                    kf0 = Vf.astype(kpacked0, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    product0 = Vf.mul(qf0, kf0, mask)
                    lanes0 = Vf.add(lanes0, product0, mask)
                reduced0 = Vf.reduce_sum(lanes0, mask)
                score0 = Vf.full(reduced0, mask)
                score0 = Vf.muls(score0, scale, mask)
                weight0 = Vf.exp(score0, mask)
                raw_index0 = Vf.load_align(indices, 0, dist=pl.LoadDist.BRC_B32)
                clipped0 = Vf.max(Vf.min(raw_index0, index_hi, mask), index_lo, mask)
                bad0 = Vf.ne(raw_index0, clipped0, mask)
                weight0 = Vf.select(zero, weight0, bad0)
            else:
                weight0 = Vf.full(0.0, mask, dtype=FP32)
            denominator = Vf.add(denominator, weight0, mask)
            if length > 1:
                lanes1 = Vf.full(0.0, mask, dtype=FP32)
                for d in pl.range(D // 64):
                    qb1 = Vf.load_align(q_short, [row, d * 64])
                    qpacked1, _ = Vf.interleave(qb1, qb1)
                    qf1 = Vf.astype(qpacked1, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    kb1 = Vf.load_align(kv_short, [1, d * 64])
                    kpacked1, _ = Vf.interleave(kb1, kb1)
                    kf1 = Vf.astype(kpacked1, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    product1 = Vf.mul(qf1, kf1, mask)
                    lanes1 = Vf.add(lanes1, product1, mask)
                reduced1 = Vf.reduce_sum(lanes1, mask)
                score1 = Vf.full(reduced1, mask)
                score1 = Vf.muls(score1, scale, mask)
                weight1 = Vf.exp(score1, mask)
                raw_index1 = Vf.load_align(indices, 1, dist=pl.LoadDist.BRC_B32)
                clipped1 = Vf.max(Vf.min(raw_index1, index_hi, mask), index_lo, mask)
                bad1 = Vf.ne(raw_index1, clipped1, mask)
                weight1 = Vf.select(zero, weight1, bad1)
            else:
                weight1 = Vf.full(0.0, mask, dtype=FP32)
            denominator = Vf.add(denominator, weight1, mask)
            if length > 2:
                lanes2 = Vf.full(0.0, mask, dtype=FP32)
                for d in pl.range(D // 64):
                    qb2 = Vf.load_align(q_short, [row, d * 64])
                    qpacked2, _ = Vf.interleave(qb2, qb2)
                    qf2 = Vf.astype(qpacked2, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    kb2 = Vf.load_align(kv_short, [2, d * 64])
                    kpacked2, _ = Vf.interleave(kb2, kb2)
                    kf2 = Vf.astype(kpacked2, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    product2 = Vf.mul(qf2, kf2, mask)
                    lanes2 = Vf.add(lanes2, product2, mask)
                reduced2 = Vf.reduce_sum(lanes2, mask)
                score2 = Vf.full(reduced2, mask)
                score2 = Vf.muls(score2, scale, mask)
                weight2 = Vf.exp(score2, mask)
                raw_index2 = Vf.load_align(indices, 2, dist=pl.LoadDist.BRC_B32)
                clipped2 = Vf.max(Vf.min(raw_index2, index_hi, mask), index_lo, mask)
                bad2 = Vf.ne(raw_index2, clipped2, mask)
                weight2 = Vf.select(zero, weight2, bad2)
            else:
                weight2 = Vf.full(0.0, mask, dtype=FP32)
            denominator = Vf.add(denominator, weight2, mask)
            if length > 3:
                lanes3 = Vf.full(0.0, mask, dtype=FP32)
                for d in pl.range(D // 64):
                    qb3 = Vf.load_align(q_short, [row, d * 64])
                    qpacked3, _ = Vf.interleave(qb3, qb3)
                    qf3 = Vf.astype(qpacked3, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    kb3 = Vf.load_align(kv_short, [3, d * 64])
                    kpacked3, _ = Vf.interleave(kb3, kb3)
                    kf3 = Vf.astype(kpacked3, mask, dtype=FP32, layout=pl.CastLayout.ZERO)
                    product3 = Vf.mul(qf3, kf3, mask)
                    lanes3 = Vf.add(lanes3, product3, mask)
                reduced3 = Vf.reduce_sum(lanes3, mask)
                score3 = Vf.full(reduced3, mask)
                score3 = Vf.muls(score3, scale, mask)
                weight3 = Vf.exp(score3, mask)
                raw_index3 = Vf.load_align(indices, 3, dist=pl.LoadDist.BRC_B32)
                clipped3 = Vf.max(Vf.min(raw_index3, index_hi, mask), index_lo, mask)
                bad3 = Vf.ne(raw_index3, clipped3, mask)
                weight3 = Vf.select(zero, weight3, bad3)
            else:
                weight3 = Vf.full(0.0, mask, dtype=FP32)
            denominator = Vf.add(denominator, weight3, mask)
            if length == 0:
                lse_value = Vf.move(sink, mask)
            else:
                lse_value = Vf.log(denominator, mask)
            Vf.store_align(lse_tile, lse_value, mask, row, dist=pl.StoreDist.FIRST_ELEMENT)
            _accumulate_short_query_values(
                weight0, weight1, weight2, weight3, denominator, kv_short, result_out, row, length
            )
        Vf.mem_bar(mode=pl.MemBarMode.VST_VLD)

    return _VectorFunctions(
        _initialize_denominators,
        _softmax_tile,
        _normalize_output,
        _pack_key_value_chunk,
        _pack_key_value_tail,
        _compute_short_query,
        _clear_short_query_buffers,
    )


def _make_sparse_flash_mla_kernel(
    query_count,
    kv_count,
    index_span,
    key_block=128,
    l2_hint=None,
    q_l2_hint=None,
    store_l2_hint=None,
    kvdepth=3,
    topk_max=None,
    masked=True,
    check_index=None,
):
    if key_block % 64 != 0:
        raise ValueError("key_block must be a multiple of 64")
    if check_index is None:
        check_index = True
    _valid_max = index_span if topk_max is None else min(int(topk_max), index_span)
    blocks = (_valid_max + key_block - 1) // key_block
    use_tail16 = _valid_max == 2051 and key_block == 128
    use_prefetch = use_tail16 and kv_count in (32768, 65536, 131072, 262144, 524288, 1048576)
    query_depth = 2 if use_prefetch else 1
    use_intra = use_tail16 and kv_count in (65536, 131072, 262144, 524288)
    if blocks < 1:
        raise ValueError("at least one key block is required")
    half_rows = H // 2
    half_keys = key_block // 2
    pitch = half_rows + 1
    strip = 64
    (
        _initialize_denominators,
        _softmax_tile,
        _normalize_output,
        _pack_key_value_chunk,
        _pack_key_value_tail,
        _compute_short_query,
        _clear_short_query_buffers,
    ) = _make_vector_functions(key_block, kv_count, masked=masked, check_index=check_index)
    _l2h, _q_l2h, _store_l2h = l2_hint, q_l2_hint, store_l2_hint
    # L1: three KV tiles, then Q and two probability tiles. UB: 64-byte-aligned
    # regions; keep producer/consumer aliases and event ownership.
    (
        a_shared_input, a_query, a_shared_p, a_sinks, a_denominators,
        a_l_snapshot, a_lse_local, a_shared_score, a_result_local,
        a_output_local, a_staging, a_gather, a_p_low, a_topk, a_idxchk,
    ) = _plan_buffers(key_block, kvdepth, half_rows, pitch)

    def _load_pair(raw, addr0, addr1, kv_frag):
        pair_ptr = pl.addptr(pl.make_ptr(kv_frag), pl.min(addr0, addr1) * D)
        pair_src = pl.make_tensor(
            pair_ptr,
            [2, D],
            stride=[(pl.max(addr0, addr1) - pl.min(addr0, addr1)) * D, 1],
            dtype=BF16,
        )
        pl.load(raw, pair_src, [0, 0], l2_cache_mode=_l2h)

    # Keep 16 index reads ahead of eight pair-DMA issues; do not serialize into a scalar loop.
    def _gather_key_value_rows(block, sub, row_base0, kv_frag, index_tile, raw0):
        index0_0 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 0)
        address0_0 = pl.min(pl.max(index0_0, 0), kv_count - 1)
        index0_1 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 1)
        address0_1 = pl.min(pl.max(index0_1, 0), kv_count - 1)
        index0_2 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 2)
        address0_2 = pl.min(pl.max(index0_2, 0), kv_count - 1)
        index0_3 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 3)
        address0_3 = pl.min(pl.max(index0_3, 0), kv_count - 1)
        index0_4 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 4)
        address0_4 = pl.min(pl.max(index0_4, 0), kv_count - 1)
        index0_5 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 5)
        address0_5 = pl.min(pl.max(index0_5, 0), kv_count - 1)
        index0_6 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 6)
        address0_6 = pl.min(pl.max(index0_6, 0), kv_count - 1)
        index0_7 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 7)
        address0_7 = pl.min(pl.max(index0_7, 0), kv_count - 1)
        index0_8 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 8)
        address0_8 = pl.min(pl.max(index0_8, 0), kv_count - 1)
        index0_9 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 9)
        address0_9 = pl.min(pl.max(index0_9, 0), kv_count - 1)
        index0_10 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 10)
        address0_10 = pl.min(pl.max(index0_10, 0), kv_count - 1)
        index0_11 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 11)
        address0_11 = pl.min(pl.max(index0_11, 0), kv_count - 1)
        index0_12 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 12)
        address0_12 = pl.min(pl.max(index0_12, 0), kv_count - 1)
        index0_13 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 13)
        address0_13 = pl.min(pl.max(index0_13, 0), kv_count - 1)
        index0_14 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 14)
        address0_14 = pl.min(pl.max(index0_14, 0), kv_count - 1)
        index0_15 = pl.getval(index_tile, block * key_block + sub * half_keys + row_base0 + 15)
        address0_15 = pl.min(pl.max(index0_15, 0), kv_count - 1)
        _load_pair(raw0[0:2, :], address0_0, address0_1, kv_frag)
        _load_pair(raw0[2:4, :], address0_2, address0_3, kv_frag)
        _load_pair(raw0[4:6, :], address0_4, address0_5, kv_frag)
        _load_pair(raw0[6:8, :], address0_6, address0_7, kv_frag)
        _load_pair(raw0[8:10, :], address0_8, address0_9, kv_frag)
        _load_pair(raw0[10:12, :], address0_10, address0_11, kv_frag)
        _load_pair(raw0[12:14, :], address0_12, address0_13, kv_frag)
        _load_pair(raw0[14:16, :], address0_14, address0_15, kv_frag)

    def _gather_key_value_half(block, part, kv_frag, raw_chunks, query_indices, queryslot):
        sub = pl.get_subblock_idx()
        index_tile = query_indices[queryslot]
        _gather_key_value_rows(block, sub, part * 32, kv_frag, index_tile, raw_chunks[0])
        _gather_key_value_rows(block, sub, part * 32 + 16, kv_frag, index_tile, raw_chunks[1])

    # The same UB-to-NZ-to-L1 commit serves current-tile and prefetched halves.
    def _commit_key_value_half(tick, part, staging, raw_chunks, shared_input):
        target = shared_input[tick % 3]
        target_nd = pl.reinterpret(target, shape=[32, key_block * 16], layout=pl.ND)
        sub = pl.get_subblock_idx()
        raw0 = raw_chunks[0]
        raw1 = raw_chunks[1]
        row_base0 = part * 32
        row_base1 = part * 32 + 16
        packed0 = staging[0]
        _pack_key_value_chunk(raw0, packed0[0:8, :], packed0[8:16, :], packed0[16:24, :], packed0[24:32, :])
        pl.set_validshape(packed0, [32, 256])
        pl.insert(target_nd, packed0, [0, (sub * half_keys + row_base0) * 16])
        packed1 = staging[1]
        _pack_key_value_chunk(raw1, packed1[0:8, :], packed1[8:16, :], packed1[16:24, :], packed1[24:32, :])
        pl.set_validshape(packed1, [32, 256])
        pl.insert(target_nd, packed1, [0, (sub * half_keys + row_base1) * 16])

    def _prepare_key_value_tile(
        item, block, tick,
        kv_frag, staging, raw_chunks, query_indices, shared_input,
        part, topk_flat, topk_tile, queryslot,
    ):
        if use_tail16 and block == blocks - 1:
            if pl.get_subblock_idx() == 0 and part == 0:
                raw = raw_chunks[0]
                index_tile = query_indices[queryslot]
                idx0 = pl.getval(index_tile, block * key_block + 0)
                addr0 = pl.min(pl.max(idx0, 0), kv_count - 1)
                pl.load(raw[0:1, :], kv_frag, [addr0, 0], l2_cache_mode=_l2h)
                idx1 = pl.getval(index_tile, block * key_block + 1)
                addr1 = pl.min(pl.max(idx1, 0), kv_count - 1)
                pl.load(raw[1:2, :], kv_frag, [addr1, 0], l2_cache_mode=_l2h)
                idx2 = pl.getval(index_tile, block * key_block + 2)
                addr2 = pl.min(pl.max(idx2, 0), kv_count - 1)
                pl.load(raw[2:3, :], kv_frag, [addr2, 0], l2_cache_mode=_l2h)
                packed = staging[0]
                _pack_key_value_tail(raw, packed[0:8, :], packed[8:16, :], packed[16:24, :], packed[24:32, :])
                pl.set_validshape(packed, [32, 256])
                target = shared_input[tick % 3]
                target_nd = pl.reinterpret(target, shape=[32, key_block * 16], layout=pl.ND)
                pl.insert(target_nd, packed, [0, 0])
        else:
            length_tile = topk_tile[queryslot]
            if block == 0 and part == 0:
                pl.set_validshape(length_tile, [1, 1])
                pl.load(length_tile, topk_flat, [item])
            _gather_key_value_half(block, part, kv_frag, raw_chunks, query_indices, queryslot)
            _commit_key_value_half(tick, part, staging, raw_chunks, shared_input)

    def _prefetch_next_query_half(item, kv_frag, raw_chunks, query_indices, topk_flat, topk_tile, queryslot):
        length_tile = topk_tile[queryslot]
        pl.set_validshape(length_tile, [1, 1])
        pl.load(length_tile, topk_flat, [item])
        _gather_key_value_half(0, 0, kv_frag, raw_chunks, query_indices, queryslot)

    def _compute_query_key(
        item, block, tick, q2d, transposed_input, query_local, left_qk, right_qk, acc1, shared_score
    ):
        score = shared_score[tick % 2]
        loaded_query = query_local.current()
        if block == 0:
            pl.load(loaded_query, q2d, [item * H, 0], l2_cache_mode=_q_l2h)
        active_keys = key_block
        if use_tail16 and block == blocks - 1:
            active_keys = 16
        acc = acc1.current()
        transposed = transposed_input[tick % 3]
        pl.set_validshape(acc, [H, active_keys])
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 0, True, False)
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 64, False, False)
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 128, False, False)
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 192, False, False)
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 256, False, False)
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 320, False, False)
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 384, False, False)
        _qk_chunk(loaded_query, transposed, left_qk, right_qk, acc, active_keys, 448, False, True)
        pl.set_validshape(score, [half_rows, active_keys])
        pl.move(score, acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM, phase=pl.STPhase.Final)

    def _compute_attention_weights(
        block, tick, scale,
        shared_score, sinks_tile, p_low, denominators, l_snapshot,
        shared_p, topk_tile, query_indices, queryslot,
    ):
        score = shared_score[tick % 2]
        p = shared_p[tick % 2]
        low = p_low.current()
        denom = denominators.current()
        lsnap = l_snapshot[tick % 2]
        sinks_cur = sinks_tile.current()
        sub = pl.get_subblock_idx()
        if block == 0:
            _initialize_denominators(sinks_cur, denom, sub * half_rows)
        ntile = topk_tile[queryslot]
        valid = pl.min(pl.max(pl.getval(ntile, 0) - block * key_block, 0), key_block)
        v0 = pl.min(valid, 64)
        v1 = pl.min(pl.max(valid - 64, 0), 64)
        full_index = query_indices[queryslot]
        key_start = block * key_block
        key_end = key_start + key_block
        idxchk = full_index[:, key_start:key_end]
        query_length = pl.getval(ntile, 0)
        short_query = query_length <= key_block
        if use_tail16 and block == blocks - 1:
            _softmax_tile(score, low, denom, lsnap, scale, v0, v1, idxchk, short_query, False)
        elif short_query:
            _softmax_tile(score, low, denom, lsnap, scale, v0, v1, idxchk, True, True)
        else:
            _softmax_tile(score, low, denom, lsnap, scale, v0, v1, idxchk, False, True)
        pl.set_validshape(low, [half_rows, key_block])
        pl.insert(p, low, [sub * half_rows, 0])

    def _accumulate_weighted_values(
        block, tick, shared_p, shared_input, left, right_pv,
        acc20, acc21, acc22, acc23, acc24, acc25, acc26, acc27,
        result_local,
    ):
        active_keys = key_block
        if use_tail16 and block == blocks - 1:
            active_keys = 16
        p = shared_p[tick % 2]
        values = shared_input[tick % 3]
        result = result_local.next()
        probability = left.next()
        pl.set_validshape(probability, [H, active_keys])
        pl.move(probability, p, [0, 0])
        _accumulate_value_stripe(block, active_keys, 0, probability, values, right_pv, acc20, result, blocks)
        _accumulate_value_stripe(block, active_keys, 64, probability, values, right_pv, acc21, result, blocks)
        _accumulate_value_stripe(block, active_keys, 128, probability, values, right_pv, acc22, result, blocks)
        _accumulate_value_stripe(block, active_keys, 192, probability, values, right_pv, acc23, result, blocks)
        _accumulate_value_stripe(block, active_keys, 256, probability, values, right_pv, acc24, result, blocks)
        _accumulate_value_stripe(block, active_keys, 320, probability, values, right_pv, acc25, result, blocks)
        _accumulate_value_stripe(block, active_keys, 384, probability, values, right_pv, acc26, result, blocks)
        _accumulate_value_stripe(block, active_keys, 448, probability, values, right_pv, acc27, result, blocks)

    def _write_short_query_output(
        item, q2d, kv_frag, idx_flat, sinks_tile, scale, result_out, lse_tile, query_length
    ):
        sub = pl.get_subblock_idx()
        short_q = pl.make_tile_group(
            type=pl.TileType(shape=[33, D], dtype=BF16, target_memory=pl.MemorySpace.Vec),
            addrs=a_staging,
            mutex_ids=None,
            depth=1,
        )
        short_kv = pl.make_tile_group(
            type=pl.TileType(shape=[5, D], dtype=BF16, target_memory=pl.MemorySpace.Vec),
            addrs=a_staging + 2 * 32 * 272 * 2,
            mutex_ids=None,
            depth=1,
        )
        short_idx = pl.make_tile_group(
            type=pl.TileType(shape=[1, 8], dtype=I32, target_memory=pl.MemorySpace.Vec),
            addrs=a_staging + 2 * 32 * 272 * 2 + 16 * D * 2,
            mutex_ids=None,
            depth=1,
        )
        pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=5)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=5)
        sq = short_q.current()
        sk = short_kv.current()
        si = short_idx.current()
        length = pl.max(query_length, 0)
        pl.set_validshape(sq, [33, D])
        _clear_short_query_buffers(sq, sk)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=5)
        pl.set_validshape(sq, [half_rows, D])
        pl.load(sq, q2d, [item * H + sub * half_rows, 0])
        pl.load(si, idx_flat, [item * index_span])
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=5)
        _load_short_query_kv(si, sk, kv_frag, length, kv_count)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=5)
        _compute_short_query(
            sq, sk, si, sinks_tile.current(), sub * half_rows, length, scale, result_out, lse_tile
        )
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE2, event_id=5)

    def _write_output(
        item, block, tick, result_local, l_snapshot, output_local,
        out2d, lse_flat, lse_local, topk_tile, queryslot,
        q2d, kv_frag, idx_flat, sinks_tile, scale,
    ):
        sub = pl.get_subblock_idx()
        if block == blocks - 1:
            result = result_local.next()
            lsnap = l_snapshot[tick % 2]
            result_out = output_local.current()
            lse_tile = lse_local.current()
            query_length = pl.getval(topk_tile[queryslot], 0)
            short_query = query_length <= key_block
            if masked and check_index and (query_length <= 4):
                _write_short_query_output(
                    item, q2d, kv_frag, idx_flat, sinks_tile, scale, result_out, lse_tile, query_length
                )
            else:
                _normalize_output(result, lsnap, result_out, lse_tile, short_query)
            pl.store(lse_flat, lse_tile, [item * H + sub * half_rows])
            pl.store(out2d, result_out, [item * H + sub * half_rows, 0], l2_cache_mode=_store_l2h)

    name = f"sparse_flash_mla_b{key_block}_t{query_count}k{kv_count}o{index_span}"
    if _l2h is not None:
        name += f"_lh{getattr(_l2h, 'name', 'x')}"

    # Cube computes QK(b+1) before PV(b); Vector overlaps gather and softmax.
    @pl.jit(arch="3510", name=name, auto_mutex=True)
    def sparse_flash_mla_kernel(
        q: pl.Tensor[[query_count, H, D], BF16],
        ori_kv: pl.Tensor[[kv_count, 1, D], BF16],
        indices: pl.Tensor[[query_count, 1, index_span], I32],
        topk_len: pl.Tensor[[query_count, 1], I32],
        sinks: pl.Tensor[[H], FP32],
        out: pl.Tensor[[query_count, H, D], BF16],
        lse: pl.Tensor[[1, query_count, H], FP32],
        scale: pl.DT_FP32,
    ):
        q2d = pl.make_tensor(q, [query_count * H, D], dtype=BF16)
        kv_frag = pl.make_tensor(ori_kv, [kv_count, D], dtype=BF16)
        idx_flat = pl.make_tensor(indices, [query_count * index_span], dtype=I32)
        topk_flat = pl.make_tensor(topk_len, [query_count], dtype=I32)
        out2d = pl.make_tensor(out, [query_count * H, D], dtype=BF16)
        lse_flat = pl.make_tensor(lse, [query_count * H], dtype=FP32)
        shared_input = pl.make_tile_group(
            type=pl.TileType(shape=[key_block, D], dtype=BF16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=a_shared_input,
            mutex_ids="auto",
            depth=kvdepth,
        )
        query_local = pl.make_tile_group(
            type=pl.TileType(shape=[H, D], dtype=BF16, target_memory=pl.MemorySpace.Mat),
            addrs=a_query,
            mutex_ids="auto",
            depth=1,
        )
        shared_p = pl.make_tile_group(
            type=pl.TileType(shape=[H, key_block], dtype=BF16, target_memory=pl.MemorySpace.Mat, layout=pl.NZ),
            addrs=a_shared_p,
            mutex_ids="auto",
            depth=2,
        )
        left = pl.make_tile_group(
            type=pl.TileType(shape=[H, key_block], dtype=BF16, target_memory=pl.MemorySpace.Left),
            addrs=0,
            mutex_ids="auto",
            depth=4,
        )
        right = pl.make_tile_group(
            type=pl.TileType(shape=[key_block, strip], dtype=BF16, target_memory=pl.MemorySpace.Right),
            addrs=0,
            mutex_ids="auto",
            depth=4,
        )
        acc1 = pl.make_tile_group(
            type=pl.TileType(shape=[H, key_block], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=0,
            mutex_ids="auto",
            depth=1,
        )
        acc20 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 0 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        acc21 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 1 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        acc22 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 2 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        acc23 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 3 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        acc24 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 4 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        acc25 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 5 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        acc26 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 6 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        acc27 = pl.make_tile_group(
            type=pl.TileType(shape=[H, 64], dtype=FP32, target_memory=pl.MemorySpace.Acc),
            addrs=H * key_block * 4 + 7 * H * 64 * 4,
            mutex_ids="auto",
            depth=1,
        )
        shared_score = pl.make_tile_group(
            type=pl.TileType(shape=[half_rows, key_block], dtype=FP32, target_memory=pl.MemorySpace.Vec),
            addrs=a_shared_score,
            mutex_ids="auto",
            depth=2,
        )
        result_local = pl.make_tile_group(
            type=pl.TileType(shape=[half_rows, D], dtype=FP32, target_memory=pl.MemorySpace.Vec),
            addrs=a_result_local,
            mutex_ids="auto",
            depth=1,
        )
        output_local = pl.make_tile_group(
            type=pl.TileType(shape=[half_rows, D], dtype=BF16, target_memory=pl.MemorySpace.Vec),
            addrs=a_output_local,
            mutex_ids="auto",
            depth=1,
        )
        staging = pl.make_tile_group(
            type=pl.TileType(shape=[32, 272], dtype=BF16, target_memory=pl.MemorySpace.Vec),
            addrs=a_staging,
            mutex_ids="auto",
            depth=2,
        )
        raw_chunks = pl.make_tile_group(
            type=pl.TileType(shape=[16, D], dtype=BF16, target_memory=pl.MemorySpace.Vec),
            addrs=a_staging + 2 * 32 * 272 * 2,
            mutex_ids="auto",
            depth=2,
        )
        topk_tile = pl.make_tile_group(
            type=pl.TileType(shape=[1, 8], dtype=I32, target_memory=pl.MemorySpace.Vec),
            addrs=a_topk,
            mutex_ids="auto",
            depth=query_depth,
        )
        query_indices = pl.make_tile_group(
            type=pl.TileType(shape=[1, index_span], dtype=I32, target_memory=pl.MemorySpace.Vec),
            addrs=a_idxchk,
            mutex_ids=None,
            depth=query_depth,
        )
        if use_prefetch:
            next_raw = pl.make_tile_group(
                type=pl.TileType(shape=[16, D], dtype=BF16, target_memory=pl.MemorySpace.Vec),
                addrs=a_idxchk + 2 * _align_buffer_bytes(index_span * 4),
                mutex_ids="auto",
                depth=2,
            )
        else:
            next_raw = raw_chunks
        p_low = pl.make_tile_group(
            type=pl.TileType(
                shape=[pitch, key_block], dtype=BF16, target_memory=pl.MemorySpace.Vec, layout=pl.NZ, compact=0
            ),
            addrs=a_p_low,
            mutex_ids="auto",
            depth=1,
        )
        denominators = pl.make_tile_group(
            type=pl.TileType(shape=[1, half_rows], dtype=FP32, target_memory=pl.MemorySpace.Vec),
            addrs=a_denominators,
            mutex_ids="auto",
            depth=1,
        )
        l_snapshot = pl.make_tile_group(
            type=pl.TileType(shape=[1, half_rows], dtype=FP32, target_memory=pl.MemorySpace.Vec),
            addrs=a_l_snapshot,
            mutex_ids="auto",
            depth=2,
        )
        lse_local = pl.make_tile_group(
            type=pl.TileType(shape=[1, half_rows], dtype=FP32, target_memory=pl.MemorySpace.Vec),
            addrs=a_lse_local,
            mutex_ids="auto",
            depth=1,
        )
        sinks_tile = pl.make_tile_group(
            type=pl.TileType(shape=[1, H], dtype=FP32, target_memory=pl.MemorySpace.Vec),
            addrs=a_sinks,
            mutex_ids="auto",
            depth=1,
        )
        transposed_input = pl.reinterpret(shared_input, shape=[D, key_block], layout=pl.ZN)
        left_qk = pl.reinterpret(left, shape=[H, 64])
        right_qk = pl.reinterpret(right, shape=[64, key_block])
        right_pv = pl.reinterpret(right, shape=[key_block, strip])
        core = pl.get_block_idx() // pl.get_subblock_num()
        cores = pl.get_block_num()
        count = (query_count - core + cores - 1) // cores
        with pl.section_vector():
            st = sinks_tile.current()
            pl.load(st, sinks, [0])
        for owner_step in pl.range(count):
            item = core + owner_step * cores
            base_tick = owner_step * blocks
            queryslot = owner_step % 2 if use_prefetch else 0
            if not use_prefetch or owner_step == 0:
                with pl.section_vector():
                    cached_indices = query_indices[queryslot]
                    pl.load(cached_indices, idx_flat, [item * index_span])
                    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=6)
                    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=6)
                    _prepare_key_value_tile(
                        item, 0, base_tick,
                        kv_frag, staging, raw_chunks, query_indices, shared_input,
                        0, topk_flat, topk_tile, queryslot,
                    )
                    _prepare_key_value_tile(
                        item, 0, base_tick,
                        kv_frag, staging, raw_chunks, query_indices, shared_input,
                        1, topk_flat, topk_tile, queryslot,
                    )
                    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=0)
            with pl.section_vector():
                if use_intra:
                    _gather_key_value_half(1, 0, kv_frag, next_raw, query_indices, queryslot)
            with pl.section_cube():
                if use_prefetch and owner_step > 0:
                    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=4)
                else:
                    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=0)
                _compute_query_key(
                    item, 0, base_tick, q2d, transposed_input, query_local, left_qk, right_qk, acc1, shared_score
                )
                pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=1)
            for block in pl.range(blocks):
                tick = base_tick + block
                with pl.section_vector():
                    if block + 1 < blocks:
                        if block + 1 >= 3:
                            pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=6 + (block + 1) % 3)
                        if use_intra and block + 1 < blocks - 1:
                            _commit_key_value_half(tick + 1, 0, staging, next_raw, shared_input)
                        else:
                            _prepare_key_value_tile(
                                item, block + 1, tick + 1,
                                kv_frag, staging, raw_chunks, query_indices, shared_input,
                                0, topk_flat, topk_tile, queryslot,
                            )
                        _prepare_key_value_tile(
                            item, block + 1, tick + 1,
                            kv_frag, staging, raw_chunks, query_indices, shared_input,
                            1, topk_flat, topk_tile, queryslot,
                        )
                        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=0)
                    if use_intra and block + 2 < blocks - 1:
                        _gather_key_value_half(block + 2, 0, kv_frag, next_raw, query_indices, queryslot)
                    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=1)
                    if block >= 2:
                        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=12 + block % 2)
                    _compute_attention_weights(
                        block, tick, scale,
                        shared_score, sinks_tile, p_low, denominators, l_snapshot,
                        shared_p, topk_tile, query_indices, queryslot,
                    )
                    if block + 2 < blocks:
                        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=10 + block % 2)
                    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=2)
                    if use_prefetch and block == blocks - 3 and (owner_step + 1 < count):
                        nextslot = (owner_step + 1) % 2
                        next_indices = query_indices[nextslot]
                        pl.load(next_indices, idx_flat, [(item + cores) * index_span])
                        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=6)
                        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=6)
                        _prefetch_next_query_half(
                            item + cores, kv_frag, next_raw, query_indices, topk_flat, topk_tile, nextslot
                        )
                    if use_prefetch and block == blocks - 2 and (owner_step + 1 < count):
                        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=9)
                        nextslot = (owner_step + 1) % 2
                        _commit_key_value_half(base_tick + blocks, 0, staging, next_raw, shared_input)
                        _prepare_key_value_tile(
                            item + cores, 0, base_tick + blocks,
                            kv_frag, staging, raw_chunks, query_indices, shared_input,
                            1, topk_flat, topk_tile, nextslot,
                        )
                        pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=4)
                with pl.section_cube():
                    if block + 1 < blocks:
                        if block + 1 >= 2:
                            pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=10 + (block + 1) % 2)
                        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=0)
                        _compute_query_key(
                            item,
                            block + 1,
                            tick + 1,
                            q2d,
                            transposed_input,
                            query_local,
                            left_qk,
                            right_qk,
                            acc1,
                            shared_score,
                        )
                        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=1)
                    pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=2)
                    _accumulate_weighted_values(
                        block, tick, shared_p, shared_input, left, right_pv,
                        acc20, acc21, acc22, acc23, acc24, acc25, acc26, acc27,
                        result_local,
                    )
                    if use_prefetch and block == blocks - 3 and (owner_step + 1 < count):
                        pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=9)
                    if block + 3 < blocks:
                        pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=6 + block % 3)
                    if block + 2 < blocks:
                        pl.system.set_cross_core(pipe=pl.PipeType.MTE1, event_id=12 + block % 2)
                    if block == blocks - 1:
                        pl.system.set_cross_core(pipe=pl.PipeType.FIX, event_id=3)
                with pl.section_vector():
                    if block == blocks - 1:
                        pl.system.wait_cross_core(pipe=pl.PipeType.S, event_id=3)
                        _write_output(
                            item, block, tick, result_local, l_snapshot, output_local,
                            out2d, lse_flat, lse_local, topk_tile, queryslot,
                            q2d, kv_frag, idx_flat, sinks_tile, scale,
                        )

    return sparse_flash_mla_kernel


_KERNEL_CACHE = {}


def _validate_tensor(name, tensor, shape, dtype, device):
    """Validate tensor metadata without reading any device value."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_inputs(inputs):
    """Check the public BF16/NPU contract and return its static dimensions."""
    q, kv, indices, lengths, sinks = inputs
    for name, tensor in (("q", q), ("ori_kv", kv), ("ori_sparse_indices", indices)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.ndim != 3:
            raise ValueError(f"{name} must be rank 3")
    query_count = q.shape[0]
    kv_count = kv.shape[0]
    width = indices.shape[-1]
    if query_count <= 0 or kv_count <= 0 or width <= 0:
        raise ValueError("query count, KV count and sparse width must be positive")
    if q.device.type != "npu":
        raise ValueError("inputs must be on an NPU")
    for name, tensor, shape, dtype in (
        ("q", q, (query_count, H, D), torch.bfloat16),
        ("ori_kv", kv, (kv_count, 1, D), torch.bfloat16),
        ("ori_sparse_indices", indices, (query_count, 1, width), torch.int32),
        ("ori_topk_length", lengths, (query_count, 1), torch.int32),
        ("sinks", sinks, (H,), torch.float32),
    ):
        _validate_tensor(name, tensor, shape, dtype, q.device)
    return query_count, kv_count, width


def sparse_flash_mla(
    q,
    ori_kv,
    ori_sparse_indices,
    ori_topk_length,
    sinks,
    softmax_scale,
    out=None,
    lse=None,
    block_dim=None,
    key_block=None,
    store_l2_hint=None,
    l2_hint=None,
    q_l2_hint=None,
):
    """Run forward attention. K includes every valid column, including K=2051.

    Tail indices are padded with -1; valid lengths remain unchanged. No inferred
    2048-key limit or device-to-host length reduction is used.
    """
    kvdepth = 3
    query_count, kv_count, width = _validate_inputs((q, ori_kv, ori_sparse_indices, ori_topk_length, sinks))
    if out is not None:
        _validate_tensor("out", out, tuple(q.shape), torch.bfloat16, q.device)
    if lse is not None:
        _validate_tensor("lse", lse, (1, query_count, H), torch.float32, q.device)
    key_block = 128 if key_block is None else key_block
    if key_block != 128:
        raise ValueError("key_block must be 128")
    span = (width + key_block - 1) // key_block * key_block
    indices = ori_sparse_indices
    if span != width:
        indices = torch.full((query_count, 1, span), -1, dtype=indices.dtype, device=indices.device)
        indices[..., :width] = ori_sparse_indices
    if store_l2_hint is None:
        store_l2_hint = pl.TStoreL2Hint.NotAllocClean
    if out is None:
        out = torch.empty_like(q)
    if lse is None:
        lse = torch.empty((1, query_count, H), dtype=torch.float32, device=q.device)
    key = (query_count, kv_count, width, span, key_block, store_l2_hint, l2_hint, q_l2_hint)
    sparse_flash_mla_kernel = _KERNEL_CACHE.get(key)
    if sparse_flash_mla_kernel is None:
        sparse_flash_mla_kernel = _make_sparse_flash_mla_kernel(
            query_count,
            kv_count,
            span,
            key_block=key_block,
            kvdepth=kvdepth,
            store_l2_hint=store_l2_hint,
            l2_hint=l2_hint,
            q_l2_hint=q_l2_hint,
            topk_max=width,
            check_index=True,
            masked=True,
        )
        _KERNEL_CACHE[key] = sparse_flash_mla_kernel
    if block_dim is None:
        block_dim = int(get_platform_info().core_num)
    if not isinstance(block_dim, int) or isinstance(block_dim, bool) or block_dim <= 0:
        raise ValueError("block_dim must be a positive integer")
    sparse_flash_mla_kernel[None, block_dim](q, ori_kv, indices, ori_topk_length, sinks, out, lse, float(softmax_scale))
    return (out, lse)
