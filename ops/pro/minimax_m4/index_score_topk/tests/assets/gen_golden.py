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
"""Independent NumPy reference and deterministic input helpers."""

import logging
import sys

import numpy as np

logger = logging.getLogger(__name__)

NUM_INDEX_HEADS = 16
HEAD_DIM = 128
TOKENS_PER_CENTER = 4
TOKENS_PER_BLOCK = 16
CENTERS_PER_BLOCK = TOKENS_PER_BLOCK // TOKENS_PER_CENTER
TOP_K = 128
MAX_TOKENS = 1_048_576
SCORE_SCALE = np.float32(HEAD_DIM ** -0.5)


def select_scored_blocks(scores, block_ids, slots, use_fp16_score):
    """Return the selected IDs in ascending logical block order."""
    if use_fp16_score:
        scores = scores.astype(np.float16)
    rank = np.lexsort((block_ids, -scores))
    return np.sort(block_ids[rank[:slots]])


def _validate_inputs(qi, ki, positions, query_docs, doc_lengths, cu_centers, init_blocks, local_blocks):
    """Validate shapes, compact center offsets and the forced-block budget."""
    if qi.ndim != 3 or qi.shape[1:] != (NUM_INDEX_HEADS, HEAD_DIM):
        raise ValueError("index_q must have shape [Tq, 16, 128]")
    if ki.ndim != 3 or ki.shape[1:] != (1, HEAD_DIM):
        raise ValueError("index_k must have shape [Tw, 1, 128]")
    if positions.shape != (len(qi),) or query_docs.shape != positions.shape:
        raise ValueError("provide one position and document per query")
    if doc_lengths.ndim != 1 or np.any((doc_lengths < 0) | (doc_lengths > MAX_TOKENS)):
        raise ValueError("document lengths must be in [0, 1048576] original tokens")
    center_counts = (doc_lengths + TOKENS_PER_CENTER - 1) // TOKENS_PER_CENTER
    expected_offsets = np.r_[0, np.cumsum(center_counts)]
    if not np.array_equal(cu_centers, expected_offsets) or cu_centers[-1] != len(ki):
        raise ValueError("provide compact center offsets without inter-document padding")
    if type(init_blocks) is not int or type(local_blocks) is not int:
        raise TypeError("forced-block counts must be integers")
    if not (0 <= init_blocks and 1 <= local_blocks and init_blocks + local_blocks <= TOP_K):
        raise ValueError("invalid forced-block budget")


def index_score_topk(
    index_q,
    index_k,
    positions,
    query_docs,
    doc_lengths,
    cu_centers,
    *,
    init_blocks=1,
    local_blocks=9,
    use_fp16_score=False,
):
    """M4 selection over dequantized Q and compact same-document K."""
    if not isinstance(use_fp16_score, bool):
        raise TypeError("use_fp16_score must be a bool")
    qi = np.asarray(index_q, dtype=np.float32)
    ki = np.asarray(index_k, dtype=np.float32)
    positions = np.asarray(positions, dtype=np.int64)
    query_docs = np.asarray(query_docs, dtype=np.int64)
    doc_lengths = np.asarray(doc_lengths, dtype=np.int64)
    cu_centers = np.asarray(cu_centers, dtype=np.int64)

    _validate_inputs(qi, ki, positions, query_docs, doc_lengths, cu_centers, init_blocks, local_blocks)

    block_ids = np.full((len(qi), TOP_K), -1, dtype=np.int32)
    counts = np.zeros(len(qi), dtype=np.int32)
    for row, (position, doc) in enumerate(zip(positions, query_docs)):
        if position == -1:
            continue
        if not (0 <= doc < len(doc_lengths) and 0 <= position < doc_lengths[doc]):
            raise ValueError("active query position must be inside its document")

        visible = (position + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
        count = min(visible, TOP_K)
        counts[row] = count
        if visible <= TOP_K:
            block_ids[row, :count] = np.arange(visible, dtype=np.int32)
            continue

        # With >128 visible blocks, the forced prefix and tail are disjoint.
        last_scored = visible - local_blocks
        candidate_ids = np.arange(init_blocks, last_scored, dtype=np.int32)
        center_base = cu_centers[doc]
        lo = center_base + init_blocks * CENTERS_PER_BLOCK
        hi = center_base + last_scored * CENTERS_PER_BLOCK

        # Every competing block is fully in the past and has four valid centers.
        dots = qi[row] @ ki[lo:hi, 0, :].T
        scores = dots.reshape(NUM_INDEX_HEADS, -1, CENTERS_PER_BLOCK).max(axis=(0, 2))
        scores *= SCORE_SCALE
        slots = TOP_K - init_blocks - local_blocks
        winners = select_scored_blocks(scores, candidate_ids, slots, use_fp16_score)
        block_ids[row] = np.concatenate((
            np.arange(init_blocks, dtype=np.int32),
            winners,
            np.arange(last_scored, visible, dtype=np.int32),
        ))
    return block_ids, counts


def check_packed_boundaries():
    qi = np.zeros((5, NUM_INDEX_HEADS, HEAD_DIM), dtype=np.float32)
    ki = np.zeros((13, 1, HEAD_DIM), dtype=np.float32)
    ids, counts = index_score_topk(
        qi, ki, [15, 16, 0, 31, -1], [0, 0, 1, 1, -1], [17, 32], [0, 5, 13]
    )
    expected = np.full((5, TOP_K), -1, dtype=np.int32)
    expected[:, :2] = [[0, -1], [0, 1], [0, -1], [0, 1], [-1, -1]]
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(counts, np.array([1, 2, 1, 2, 0], dtype=np.int32))
    np.testing.assert_equal(ids.dtype, np.dtype(np.int32))
    np.testing.assert_equal(counts.dtype, np.dtype(np.int32))


def check_max_max_and_forced_blocks():
    # A 17-token document makes the second document start at center offset 5.
    qi = np.zeros((2, NUM_INDEX_HEADS, HEAD_DIM), dtype=np.float32)
    qi[:, 0, 0] = 1
    qi[:, 15, 1] = 1
    ki = np.zeros((522, 1, HEAD_DIM), dtype=np.float32)
    for block in range(1, 120):
        ki[5 + 4 * block, 0, 0] = block
    # Block 1 wins via index head 15 and its fourth center.
    ki[5 + 4 * 1 + 3, 0, 1] = 128
    # The last visible blocks have low scores. A future block scores high.
    ki[5 + 4 * 120:5 + 4 * 129, 0, :2] = -1024
    ki[5 + 4 * 129, 0, 0] = 4096
    args = (qi, ki, [2047, 2048], [1, 1], [17, 2065], [0, 5, 522])
    with np.testing.assert_raises(TypeError):
        index_score_topk(*args, use_fp16_score="False")
    for use_fp16_score in (False, True):
        ids, counts = index_score_topk(*args, use_fp16_score=use_fp16_score)
        np.testing.assert_array_equal(counts, [128, 128])
        np.testing.assert_array_equal(ids[0], np.arange(128))
        np.testing.assert_array_equal(ids[1], [0, 1, *range(3, 129)])

    ids, counts = index_score_topk(*args, init_blocks=0, local_blocks=1, use_fp16_score=True)
    np.testing.assert_array_equal(counts, [128, 128])
    np.testing.assert_array_equal(ids[1], [*range(127), 128])


def check_score_precision():
    # Two distinct FP32 scores round to the same FP16 score.
    scores = np.array([1, 1.0001], dtype=np.float32)
    candidate_ids = np.array([118, 119], dtype=np.int32)
    np.testing.assert_array_equal(select_scored_blocks(scores, candidate_ids, 1, False), [119])
    np.testing.assert_array_equal(select_scored_blocks(scores, candidate_ids, 1, True), [118])

    negative_scores = np.array([-3, -1, -2], dtype=np.float32)
    high_ids = np.array([65533, 65534, 65535], dtype=np.int32)
    np.testing.assert_array_equal(
        select_scored_blocks(negative_scores, high_ids, 2, True), [65534, 65535]
    )


# Input-construction helpers moved from the device test (numpy only; this file
# stays independent of the op_kernel implementation and remains runnable alone).
def bf16_round(x):
    """Round FP32 to BF16 with round-to-nearest-even; return the widened FP32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32).copy()


def long_doc_k(tw, max_block=None, base=0, value=lambda b: float(b)):
    """K rows for one document: block b center 0 dim 0 = value(b), rows base+4*b."""
    if not 0 <= base <= tw:
        raise ValueError("base must be between 0 and tw")
    k = np.zeros((tw, 1, HEAD_DIM), dtype=np.float32)
    # Only the first center of each block is written, including a partial tail.
    limit = (tw - base - 1) // CENTERS_PER_BLOCK
    if max_block is not None:
        limit = min(limit, max_block)
    for b in range(1, limit + 1):
        k[base + CENTERS_PER_BLOCK * b, 0, 0] = value(b)
    return k


def tie_case_inputs():
    """Two candidate blocks whose FP32 scores differ but FP16 scores tie.

    q head0: dim0 = 1.0, dim1 = 2^-11. Block A center0: dim0 = bf16(0.01) -> dot a.
    Block B center0: dim0 = a, dim1 = 2^-11 -> dot a + 2^-22 (verified below).
    """
    a = float(bf16_round(np.array([0.01], dtype=np.float32))[0])
    delta = 2.0 ** -11
    scale = np.float32(128 ** -0.5)
    s_a = np.float32(np.float32(a) * scale)
    s_b = np.float32(np.float32(np.float32(a) + np.float32(delta * delta)) * scale)
    if s_a == s_b:
        raise AssertionError("FP32 scores must differ")
    np.testing.assert_equal(np.float16(s_a), np.float16(s_b), "FP16 scores must tie")
    q = np.zeros((1, 16, 128), dtype=np.float32)
    q[0, 0, 0] = 1.0
    q[0, 0, 1] = delta
    tw = 530
    k = np.zeros((tw, 1, 128), dtype=np.float32)
    k[4 * 1, 0, 0] = a            # block 1 (A): dot = a
    k[4 * 2, 0, 0] = a            # block 2 (B): dot = a + 2^-22
    k[4 * 2, 0, 1] = delta
    return q, k


def check_long_doc_k_bounds():
    np.testing.assert_array_equal(long_doc_k(512)[4::4, 0, 0], np.arange(1, 128))
    shifted = long_doc_k(525, base=5, max_block=131)
    np.testing.assert_array_equal(shifted[9::4, 0, 0], np.arange(1, 130))
    np.testing.assert_equal(long_doc_k(513)[512, 0, 0], 128)
    np.testing.assert_equal(long_doc_k(5, base=5).sum(), 0)
    with np.testing.assert_raises(ValueError):
        long_doc_k(5, base=-1)


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s", level=logging.INFO, stream=sys.stdout, force=True)
    check_packed_boundaries()
    check_max_max_and_forced_blocks()
    check_score_precision()
    check_long_doc_k_bounds()
    logger.info("M4 index_score_topk golden: 4 groups passed")
