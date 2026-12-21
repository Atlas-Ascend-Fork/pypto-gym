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
# ruff: noqa: F821
"""MiniMax M4 block selection for sparse attention on Ascend 950.

All six tensors (Q, K, positions, query_docs, doc_lengths, cu_centers)
must live on the same NPU device.  The device-side metadata_validate_kernel
validates metadata and identifies batches with long rows. All-short batches
and batches with no free slots use dedicated Vector kernels.
The mixed kernel passes Cube scores to Vector for selection and refines
ambiguous candidates near the cutoff.  See ../DESIGN.md for layout and
numerical details.
"""

from contextlib import nullcontext

import numpy as np
import torch
import torch_npu  # noqa: F401  (registers NPU ops)

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.tilingkey import TilingKeyField

HEADS = 16
DIM = 128
TOKENS_PER_BLOCK = 16
CENTERS_PER_BLOCK = 4
TOPK = 128
BLOCK = 64                     # candidate blocks scored per tile
PREP_BLOCK = 256               # preprocessing chunk: 4×BLOCK rows (64KB BF16)
LANES = 64
SORT_RUN_SLOTS = 64            # one sort32 run = 32 records x 2 slots; mrgsort merges 4 such runs
GROUP_TILES = 8                # tiles accumulated per group buffer (512 records)
GROUP_RECS = GROUP_TILES * BLOCK  # records per group sort = 512
ROW_GROUP = 8                  # max rows per kernel-side sub-group (folded gemm M = 8*16)
NEG_INF = float("-inf")
PAD_KEY = -1.0e30              # id-sort padding: below every real key -id (id < 65536)
PAD_SCORE_KEY = float("-inf")  # score-sort padding: below every real score
PAD_TIE = 65536                # pad tie value (informational; sort32/mrgsort
                               # do not compare the uint32 tie as a secondary
                               # key, so overflow sentinels ±65536 in the key
                               # are the real disambiguator)
FP16_CLAMP_HI = 65536.0        # clamp +inf (FP16 overflow) to this finite value
FP16_CLAMP_LO = -65536.0       # clamp -inf (FP16 overflow) to this finite value
SCORE_SCALE = float(np.float32(DIM ** -0.5))  # 0x3DB504F3 = 1/sqrt(128)
GAMMA128 = 128.0 * 2.0 ** -24          # ≈ 7.63e-6, FP32 norm accumulation slack (γ₁₂₈)
NORM_INFLATE = 1.0 + 2.0 * GAMMA128
# A lower bound on both norms keeps the error window positive even
# if all 128 squared terms underflow. The relative loss is at most
# two to the power of -23, within the margin in NORM_INFLATE.
NORM_FLOOR = 2.0 ** -48

# Bound the scaled dot error once per row using the product of the
# inflated Q and K norms. FP16 selection also includes rounding error
# at the largest score allowed by the Cauchy-Schwarz inequality.
BOUND_CAP = GROUP_RECS              # near-boundary buffer capacity (matches the pool capacity)
STATE_STRIDE = LANES                # state tile: 64 INT32 lanes = 256 B per logical scalar block
NORM_STRIDE = LANES                 # norm tile: 64 FP32 lanes = 256 B per row slot
NORM_SLOTS = 8                      # one slot per group row (ROW_GROUP = 8)
U32 = 2.0 ** -24                    # FP32 unit roundoff u
GAMMA127 = 127.0 * U32 / (1.0 - 127.0 * U32)  # γ₁₂₇ = 127u/(1-127u)
K_BOUND = 2                         # safety factor for dot and scale errors
ULP16_REL = 2.0 ** -10              # ulp16(x) ≤ 2^-10·x for normal FP16
ULP16_ABS = 2.0 ** -24              # subnormal FP16 ulp floor

# UB per AIV: 512-byte aligned bases, highest end offset 0x3F600 (259584 B).
# Handover (m2dintlv): 2 groups (one per merged 2-center gemm), [64,128]
# FP32 = 32768 B per slot, depth 2 (pipeline distance 1 + 1); single shared
# event id per direction. Group 0 (centers {0,2}) slots at 0x0 / 0x8000;
# group 1 (centers {1,3}) slots at 0x10000 / 0x18000.
UB_HO0 = 0x00000               # [64,128] FP32, slots 0x0 / 0x8000
UB_HO1 = 0x10000               # [64,128] FP32, slots 0x10000 / 0x18000
UB_SCORE = 0x20000             # [2, 64]  FP32 = 512 B (row 0 score, row 1 uncertainty flag)
UB_KEYS_BUF = 0x20200          # [1, 512] FP32 = 2048 B, per-row (4 slots)
UB_TIES_BUF = 0x22200          # [1, 512] UINT32 = 2048 B, per-row (4 slots)
UB_RUNS_G = 0x24400            # [1, 1024] FP32 = 4096 B, group sort32 runs
UB_M1 = 0x25400                # [1, 1024] FP32 = 4096 B, mrgsort level 1
UB_M2 = 0x26400                # [1, 1024] FP32 = 4096 B, mrgsort level 2
UB_GROUP_CHAIN = 0x27400       # [1, 256] FP32 = 1024 B
UB_CUR = 0x27800               # [1, 256] FP32 = 1024 B, per-row (4 slots)
UB_MERGE_DST = 0x28800         # [1, 512] FP32 = 2048 B, mrgsort2 dst
UB_MERGE_TMP = 0x29000         # [1, 512] FP32 = 2048 B, mrgsort2 tmp
UB_OUT_IDX = 0x29800           # [1, 128] INT32 = 512 B
UB_KEYS = 0x29A00              # [1, 128] FP32 = 512 B
UB_TIES = 0x29C00              # [1, 128] UINT32 = 512 B
UB_RUNS = 0x29E00              # [1, 256] FP32 = 1024 B
UB_MERGED = 0x2A200            # [1, 256] FP32 = 1024 B
UB_WINNERS = 0x2A600           # [1, 128] INT32 = 512 B
UB_OUT_ROW = 0x2A800           # [1, 128] INT32 = 512 B
UB_COUNTS = 0x2AA00            # [1, 64] INT32 = 256 B, valid [1, 1]
UB_VALIDATE_ERR = 0x2AC00      # [1, 64] INT32 = 256 B, valid [1, 1] (metadata validate)
VALID_META_DTYPES = (torch.int64, torch.int32, torch.int16, torch.int8,
                     torch.uint8)
# near-boundary candidate buffers (per AIV): 4 rows × 512 records × 8 B
# (score FP32 + id INT32) = 16 KB, plus the per-row state tile: 12 logical
# scalars (4 rows × count/fallback/marked), each in its own 256 B aligned block
# (64 INT32 lanes) -- vector stores write one aligned block at a time, so every
# state store/load must land on a 256 B boundary.
UB_BOUND_SCORE = 0x2AC00       # [1, 512] FP32 per row (4 slots), 8192 B
UB_BOUND_ID = 0x2CC00          # [1, 512] INT32 per row (4 slots), 8192 B
UB_BOUND_STATE = 0x2EC00       # [1, 768] INT32 = 3072 B, 12 × 256 B blocks: slot i = lane 64·i
UB_SEQ_Q = 0x2F800             # [16,128] BF16 = 4096 B, epilogue native Q row (per AIV)
UB_SEQ_NAT = 0x31C00            # [4,128] BF16 = 1024 B, native-K block rows (per AIV)
SEQ_NAT_ROWS = 4                # the block's 4 center rows (gather indices <= 511)
UB_NORM_VAL = 0x32000           # [1,512] FP32 = 2048 B, 8 x 256 B row slots (per AIV)
UB_K_NORM_RUN = 0x3B400         # [1,64] FP32 = 256 B, running max K norm (per AIV)
UB_PARTIAL_MAX = 0x3B600        # [64,64] FP32 = 16384 B, partial max load (per AIV)

# L1 holds one Q tile and two K tiles, each [128,128] BF16 (96 KiB total).
L1_Q = 0x00000
L1_K = (0x08000, 0x10000)

LAUNCH_WORKERS = 32            # mixed path: execution groups (1 AIC + 2 AIV each)
LAUNCH_WORKERS_VEC = 64        # vector-only launch budget (short path)

# Direct integer format query (no IntEnum construction), not cached.
_get_npu_format = torch.ops.npu.get_npu_format


class IndexScoreKey:
    """Select FP32 or FP16 ranking at compile time."""

    ScoreMode = TilingKeyField(bits=1, values=[0, 1])

    @classmethod
    def is_valid(cls, key):
        (mode,) = key
        return mode in (0, 1)


@pl.vector_function
def _tile_records(score_tile, keys_buf, ties_buf, base, valid, slot):
    """Build 64 (key=score, tie=block_id) records into group-buffer block `slot`.

    Overhang lanes (lane >= valid) become pad records (key=-inf).
    FP16 overflow scores are replaced with finite ±65536 sentinels by
    _score_tile, so -inf padding always sorts below every real record.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    preg_u = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    active = vf.lt(lane, valid, preg_i)
    score = vf.load_align(score_tile, 0)
    tie_i = vf.arange(base, dtype=pl.DT_INT32)
    tie = vf.bit_cast(tie_i, dtype=pl.DT_UINT32)
    pad = vf.full(PAD_SCORE_KEY, preg_f, dtype=pl.DT_FP32)
    pad_tie = vf.full(PAD_TIE, preg_u, dtype=pl.DT_UINT32)
    key = vf.select(score, pad, active)
    tie = vf.select(tie, pad_tie, active)
    vf.store_align(keys_buf, key, preg_f, [0, slot * 64])
    vf.store_align(ties_buf, tie, preg_u, [0, slot * 64])


@pl.vector_function
def _init_state(state_tile):
    """zero the 12 block-aligned state slots. UB is not
    zero-initialized, so the per-row count / fallback flag / marked count must
    be cleared before the first getval read (t == 0). Each slot is a full
    256 B block (64 INT32 lanes at lane 64·i); the full-mask stores land on
    block boundaries, matching the read/write layout of _collect_boundary /
    _compact_boundary / _mark_boundary."""
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    zero = vf.full(0, preg_i, dtype=pl.DT_INT32)
    for i in pl.range(0, 12):
        vf.store_align(state_tile, zero, preg_i, [0, i * STATE_STRIDE])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _init_k_norm_run(run_tile):
    """zero the running K norm max tile (t == 0, before the first tile)."""
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    zero = vf.full(0.0, preg_f, dtype=pl.DT_FP32)
    one_lane = vf.update_mask(1, dtype=pl.DT_FP32)
    vf.store_align(run_tile, zero, one_lane, [0, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _partial_max_reduce_vf(pm_tile, run_tile, nrows):
    """Reduce partial K norms with NORM_FLOOR as the initial lower limit.

    Each row of pm_tile has the same value broadcast to all 64 lanes.
    Iterates over nrows rows, takes element-wise max, then stores lane 0.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    max_val = vf.full(NORM_FLOOR, preg_f, dtype=pl.DT_FP32)
    for r in pl.range(0, nrows):
        a = vf.load_align(pm_tile, [r, 0])
        max_val = vf.max(max_val, a, preg_f)
    one_lane = vf.update_mask(1, dtype=pl.DT_FP32)
    vf.store_align(run_tile, max_val, one_lane, [0, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _collect_boundary(score_tile, score_buf, id_buf, state_tile, lr, cnt, thr,
                      base, valid, do_fp16):
    """Collect scores at or above the running threshold B_run - 2*E_row.

    A prefix rank assigns each qualifying lane an offset from cnt.
    Scatter scores and block ids within BOUND_CAP and store the count
    in state slot lr. Overflow sets the fallback flag in slot 4 + lr.

    Block ids fit in 16 bits. For FP16 ranking, bit 31 carries the
    uncertainty flag from score_tile so reselection can identify which
    marked scores to recompute.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    score = vf.load_align(score_tile, 0)
    prefix = vf.update_mask(valid, dtype=pl.DT_FP32)
    hit = vf.ge(score, thr, preg_f)
    hit = vf.and_(hit, prefix, preg_f)
    one_i = vf.full(1, preg_i, dtype=pl.DT_INT32)
    zero_i = vf.full(0, preg_i, dtype=pl.DT_INT32)
    sel = vf.select(one_i, zero_i, hit)
    hit_i = vf.eq(sel, one_i, preg_i)
    rank = vf.unsqueeze(hit_i, dtype=pl.DT_INT32)
    dest_i = vf.adds(rank, cnt, preg_i)
    dest_u = vf.astype(dest_i, preg_i, dtype=pl.DT_UINT32)
    ids = vf.arange(base, dtype=pl.DT_INT32)
    ids_p = ids
    if do_fp16 != 0:
        flag_f = vf.load_align(score_tile, [1, 0])
        flag_i = vf.astype(flag_f, preg_i, dtype=pl.DT_INT32)
        ids_p = vf.add(ids, flag_i, preg_i)      # id | (flag << 31)
    dest_ok = vf.lt(dest_i, BOUND_CAP, preg_i)
    keep = vf.and_(hit_i, dest_ok, preg_i)
    vf.scatter(score_buf, score, dest_u, keep)
    vf.scatter(id_buf, ids_p, dest_u, keep)
    pc = vf.reduce_sum(sel, preg_i)
    pc_b = vf.full(pc, preg_i, pos=pl.DuplicatePos.LOWEST)
    new_cnt = vf.adds(pc_b, cnt, preg_i)
    ovf = vf.ge(dest_i, BOUND_CAP, preg_i)
    ovf_sel = vf.select(one_i, zero_i, ovf)
    any_ovf = vf.reduce_max(ovf_sel, preg_i)
    any_ovf_b = vf.full(any_ovf, preg_i, pos=pl.DuplicatePos.LOWEST)
    one_lane = vf.update_mask(1, dtype=pl.DT_INT32)
    vf.store_align(state_tile, new_cnt, one_lane, [0, STATE_STRIDE * lr])
    vf.store_align(state_tile, any_ovf_b, one_lane, [0, STATE_STRIDE * (4 + lr)])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _compact_boundary(score_buf, id_buf, state_tile, lr, cnt, thr):
    """buffer compaction: drop the records with score < thr and compact
    the survivors to the front. A dropped record lies
    below the current window's lower bound B_run - 2E_row, hence below the
    final marking window and can never be marked or win.

    Chunk-sequential in-place compaction (8 chunks of 64 lanes, loop-carried
    broadcast register carry): each chunk loads its source range before
    scattering, and every chunk's destinations stay strictly below the next
    chunk's source range, so no inter-chunk barrier is needed; the trailing
    VST_VLD bar publishes the new count (state slot lr, lane STATE_STRIDE·lr)
    and the compacted records to the stage body's getval reads.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    one_i = vf.full(1, preg_i, dtype=pl.DT_INT32)
    zero_i = vf.full(0, preg_i, dtype=pl.DT_INT32)
    carry_v = vf.full(0, preg_i, dtype=pl.DT_INT32)
    for c in pl.range(0, BOUND_CAP // LANES):
        off = c * LANES
        lane = vf.arange(off, dtype=pl.DT_INT32)
        score = vf.load_align(score_buf, [0, off])
        ids = vf.load_align(id_buf, [0, off])
        inbuf = vf.lt(lane, cnt, preg_i)
        hit = vf.ge(score, thr, preg_f)
        hit = vf.and_(hit, inbuf, preg_f)
        sel = vf.select(one_i, zero_i, hit)
        hit_i = vf.eq(sel, one_i, preg_i)
        rank = vf.unsqueeze(hit_i, dtype=pl.DT_INT32)
        dest_i = vf.add(rank, carry_v, preg_i)
        dest_u = vf.astype(dest_i, preg_i, dtype=pl.DT_UINT32)
        vf.scatter(score_buf, score, dest_u, hit_i)
        vf.scatter(id_buf, ids, dest_u, hit_i)
        pc = vf.reduce_sum(sel, preg_i)
        pc_b = vf.full(pc, preg_i, pos=pl.DuplicatePos.LOWEST)
        carry_v = vf.add(carry_v, pc_b, preg_i)
    one_lane = vf.update_mask(1, dtype=pl.DT_INT32)
    vf.store_align(state_tile, carry_v, one_lane, [0, STATE_STRIDE * lr])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _mark_boundary(score_buf, id_buf, state_tile, lr, cnt, b_lo, b_hi):
    """Compact candidates in the inclusive interval [b_lo, b_hi] in place.

    The caller sets the half-width to twice the dot error for FP32 and
    caps the local FP16 window at the collection window. Store the count
    in state slot 8 + lr, aligned to STATE_STRIDE lanes.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    one_i = vf.full(1, preg_i, dtype=pl.DT_INT32)
    zero_i = vf.full(0, preg_i, dtype=pl.DT_INT32)
    carry_v = vf.full(0, preg_i, dtype=pl.DT_INT32)
    for c in pl.range(0, BOUND_CAP // LANES):
        off = c * LANES
        lane = vf.arange(off, dtype=pl.DT_INT32)
        score = vf.load_align(score_buf, [0, off])
        ids = vf.load_align(id_buf, [0, off])
        inbuf = vf.lt(lane, cnt, preg_i)
        hit_lo = vf.ge(score, b_lo, preg_f)
        hit_hi = vf.le(score, b_hi, preg_f)
        hit = vf.and_(hit_lo, hit_hi, preg_f)
        hit = vf.and_(hit, inbuf, preg_f)
        sel = vf.select(one_i, zero_i, hit)
        hit_i = vf.eq(sel, one_i, preg_i)
        rank = vf.unsqueeze(hit_i, dtype=pl.DT_INT32)
        dest_i = vf.add(rank, carry_v, preg_i)
        dest_u = vf.astype(dest_i, preg_i, dtype=pl.DT_UINT32)
        vf.scatter(score_buf, score, dest_u, hit_i)
        vf.scatter(id_buf, ids, dest_u, hit_i)
        pc = vf.reduce_sum(sel, preg_i)
        pc_b = vf.full(pc, preg_i, pos=pl.DuplicatePos.LOWEST)
        carry_v = vf.add(carry_v, pc_b, preg_i)
    one_lane = vf.update_mask(1, dtype=pl.DT_INT32)
    vf.store_align(state_tile, carry_v, one_lane, [0, STATE_STRIDE * (8 + lr)])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _pool_chain(cur, keys_buf, ties_buf, b_lo, b_hi):
    """Copy the running chain into the first TOPK entries of the pool.

    Replace scores in [b_lo, b_hi] with padding. The caller appends each
    marked candidate once, using its cached or recomputed score.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_u = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    pad = vf.full(PAD_SCORE_KEY, preg_f, dtype=pl.DT_FP32)
    pad_tie = vf.full(PAD_TIE, preg_u, dtype=pl.DT_UINT32)
    for half in pl.range(0, 2):
        key, tie = vf.load_align(cur, [0, half * 128], dist=pl.LoadDist.DINTLV_B32)
        hit_lo = vf.ge(key, b_lo, preg_f)
        hit_hi = vf.le(key, b_hi, preg_f)
        hit = vf.and_(hit_lo, hit_hi, preg_f)
        key2 = vf.select(pad, key, hit)
        tie2 = vf.select(pad_tie, tie, hit)
        vf.store_align(keys_buf, key2, preg_f, [0, half * 64])
        vf.store_align(ties_buf, tie2, preg_u, [0, half * 64])


@pl.vector_function
def _append_pool(keys_buf, ties_buf, dest, seq, bid):
    """epilogue: append one marked record (seq score, block id) to the
    pool at slot `dest` (a scalar); lane 0 carries the single write."""
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    lane0 = vf.update_mask(1, dtype=pl.DT_INT32)
    seq_v = vf.full(seq, preg_f, dtype=pl.DT_FP32)
    bid_v = vf.full(bid, preg_i, dtype=pl.DT_INT32)
    bid_u = vf.astype(bid_v, preg_i, dtype=pl.DT_UINT32)
    dest_v = vf.full(dest, preg_i, dtype=pl.DT_INT32)
    dest_u = vf.astype(dest_v, preg_i, dtype=pl.DT_UINT32)
    vf.scatter(keys_buf, seq_v, dest_u, lane0)
    vf.scatter(ties_buf, bid_u, dest_u, lane0)


@pl.vector_function
def _fill_pads(keys_buf, ties_buf, first, last):
    """Fill group-buffer blocks [first, last) with pad records (-inf key)."""
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_u = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    pad = vf.full(PAD_SCORE_KEY, preg_f, dtype=pl.DT_FP32)
    pad_tie = vf.full(PAD_TIE, preg_u, dtype=pl.DT_UINT32)
    for b in pl.range(first, last):
        vf.store_align(keys_buf, pad, preg_f, [0, b * 64])
        vf.store_align(ties_buf, pad_tie, preg_u, [0, b * 64])


@pl.vector_function
def _init_cur(cur):
    """cur = 128 pad records (key=-inf).
    -inf sorts below every real score (overflow sentinels are ±65536)."""
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_u = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    lane = vf.arange(0, dtype=pl.DT_UINT32)
    one = vf.full(1, preg_u, dtype=pl.DT_UINT32)
    parity = vf.and_(lane, one, preg_u)
    zero_u = vf.full(0, preg_u, dtype=pl.DT_UINT32)
    is_even = vf.eq(parity, zero_u, preg_u)
    pad_f = vf.full(PAD_SCORE_KEY, preg_f, dtype=pl.DT_FP32)
    pad_tie_f = vf.full(float(PAD_TIE), preg_f, dtype=pl.DT_FP32)
    pair = vf.select(pad_f, pad_tie_f, is_even)
    for b in pl.range(0, 4):
        vf.store_align(cur, pair, preg_f, [0, b * 64])


@pl.vector_function
def _copy_prefix(src, dst):
    """Copy the first 256 slots (128 records) of src into dst [1,256]."""
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    for b in pl.range(0, 4):
        x = vf.load_align(src, [0, b * 64])
        vf.store_align(dst, x, preg_f, [0, b * 64])


@pl.vector_function
def _extract_winners(cur, out_ids):
    """De-interleave the running chain's first 128 records; ties -> INT32 ids.

    _build_keys keeps only the top slots records; the rest, whether
    eliminated candidates or padding, are masked.
    """
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    for half in pl.range(0, 2):
        _, tie = vf.load_align(cur, [0, half * 128], dist=pl.LoadDist.DINTLV_B32)
        tie_i = vf.bit_cast(tie, dtype=pl.DT_INT32)
        vf.store_align(out_ids, tie_i, preg_i, [0, half * 64])


@pl.vector_function
def _score_tile(ho0, ho1, score_tile, lr, do_fp16, e_dot):
    """Compute 64 block scores for row lr from two [64, 128] FP32 tiles.

    DINTLV loads split each head's row into center pairs {0, 2} from ho0
    and {1, 3} from ho1. Take the maximum over 16 heads and four centers
    per block, then multiply by SCORE_SCALE.

    The sequential score lies in [score - e_dot, score + e_dot]. In FP16
    mode, equal rounded endpoints guarantee that recomputing the dot
    product would yield the same rounded score. Row 1 stores -2^31 when
    the endpoints round differently and 0 otherwise. _collect_boundary
    converts the flag to INT32 and packs it into bit 31 of the block id.
    The FP32 reselection path recomputes all marked candidates.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_h = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    run0 = vf.full(NEG_INF, preg_f, dtype=pl.DT_FP32)
    run2 = vf.full(NEG_INF, preg_f, dtype=pl.DT_FP32)
    run1 = vf.full(NEG_INF, preg_f, dtype=pl.DT_FP32)
    run3 = vf.full(NEG_INF, preg_f, dtype=pl.DT_FP32)
    for h in pl.range(0, HEADS):
        v0, v2 = vf.load_align(ho0, [lr * HEADS + h, 0], dist=pl.LoadDist.DINTLV_B32)
        v1, v3 = vf.load_align(ho1, [lr * HEADS + h, 0], dist=pl.LoadDist.DINTLV_B32)
        run0 = vf.max(run0, v0, preg_f)
        run2 = vf.max(run2, v2, preg_f)
        run1 = vf.max(run1, v1, preg_f)
        run3 = vf.max(run3, v3, preg_f)
    g0 = vf.max(run0, run2, preg_f)
    g1 = vf.max(run1, run3, preg_f)
    run = vf.max(g0, g1, preg_f)
    score = vf.muls(run, SCORE_SCALE, preg_f)
    # uncertainty flag from the pre-rounding score (row 1 of the tile).
    # FP32 mode skips the flag entirely (no compute, no store); the
    # epilogue treats every marked candidate as uncertain and recomputes it.
    if do_fp16 != 0:
        hi_f = vf.adds(score, e_dot, preg_f)
        lo_f = vf.adds(score, -e_dot, preg_f)
        hi16 = vf.astype(hi_f, preg_f, dtype=pl.DT_FP16)
        lo16 = vf.astype(lo_f, preg_f, dtype=pl.DT_FP16)
        ne_m = vf.ne(hi16, lo16, preg_h)
        neg_flag = vf.full(-2147483648.0, preg_f, dtype=pl.DT_FP32)
        zero_f = vf.full(0.0, preg_f, dtype=pl.DT_FP32)
        flag_f = vf.select(neg_flag, zero_f, ne_m)
        vf.store_align(score_tile, flag_f, preg_f, [1, 0])
    if do_fp16 != 0:
        h16 = vf.astype(score, preg_f, dtype=pl.DT_FP16)
        score = vf.astype(h16, preg_f, dtype=pl.DT_FP32)
        # FP16 overflow → ±inf; clamp to finite ±65536 so padding (-inf)
        # always sorts below real overflow records and the marking window
        # has a finite boundary B.  Finite FP16 values (|x| ≤ 65504) are
        # unaffected.
        score = vf.mins(score, FP16_CLAMP_HI, preg_f)
        score = vf.maxs(score, FP16_CLAMP_LO, preg_f)
    vf.store_align(score_tile, score, preg_f, 0)


@pl.vector_function
def _row_norm_product(q_tile, norm_tile, lr, k_bound):
    """Cache the product of the inflated Q and K norms for one query.

    The global K bound already includes the floor and inflation. Reduce
    128 FP32 squares per head, take the largest head norm with the same
    floor, then inflate before multiplying by K. Only lane 0 is consumed.
    Each row has a separate 256-byte aligned slot.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    maxn = vf.full(NORM_FLOOR, preg_f, dtype=pl.DT_FP32)
    for h in pl.range(0, HEADS):
        off = h * DIM
        a = vf.load_align(q_tile, off, dist=pl.LoadDist.UNPK_B16)
        b = vf.load_align(q_tile, off + 64, dist=pl.LoadDist.UNPK_B16)
        af = vf.astype(a, preg_f, dtype=pl.DT_FP32)
        bf = vf.astype(b, preg_f, dtype=pl.DT_FP32)
        sa = vf.reduce_sum(vf.mul(af, af, preg_f), preg_f)
        sb = vf.reduce_sum(vf.mul(bf, bf, preg_f), preg_f)
        s = vf.add(sa, sb, preg_f)
        n = vf.sqrt(s, preg_f)
        maxn = vf.max(maxn, n, preg_f)
    q_bound = vf.muls(maxn, NORM_INFLATE, preg_f)
    product = vf.muls(q_bound, k_bound, preg_f)
    one_lane = vf.update_mask(1, dtype=pl.DT_FP32)
    vf.store_align(norm_tile, product, one_lane, [0, lr * NORM_STRIDE])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _tile_k_norm_vf(chunk_tile, run_tile, nrows, prev_run):
    """Update the maximum K norm over the even prefix of a chunk.

    Process rows in pairs. Add squares from the two 64-element halves
    lane by lane before reducing each row. Compare the resulting sums
    with prev_run squared, then take one square root for the chunk.
    The caller handles an odd trailing row separately.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    prev_vec = vf.full(prev_run, preg_f, dtype=pl.DT_FP32)
    prev_sq = vf.mul(prev_vec, prev_vec, preg_f)
    max_sq = prev_sq
    # Process the even prefix in pairs.
    for r in pl.range(0, nrows, 2):
        # Row r
        a0 = vf.load_align(chunk_tile, [r, 0], dist=pl.LoadDist.UNPK_B16)
        b0 = vf.load_align(chunk_tile, [r, 64], dist=pl.LoadDist.UNPK_B16)
        af0 = vf.astype(a0, preg_f, dtype=pl.DT_FP32)
        bf0 = vf.astype(b0, preg_f, dtype=pl.DT_FP32)
        sq0 = vf.add(vf.mul(af0, af0, preg_f),
                     vf.mul(bf0, bf0, preg_f), preg_f)
        s0 = vf.reduce_sum(sq0, preg_f)
        max_sq = vf.max(max_sq, s0, preg_f)
        # Row r+1
        a1 = vf.load_align(chunk_tile, [r + 1, 0], dist=pl.LoadDist.UNPK_B16)
        b1 = vf.load_align(chunk_tile, [r + 1, 64], dist=pl.LoadDist.UNPK_B16)
        af1 = vf.astype(a1, preg_f, dtype=pl.DT_FP32)
        bf1 = vf.astype(b1, preg_f, dtype=pl.DT_FP32)
        sq1 = vf.add(vf.mul(af1, af1, preg_f),
                     vf.mul(bf1, bf1, preg_f), preg_f)
        s1 = vf.reduce_sum(sq1, preg_f)
        max_sq = vf.max(max_sq, s1, preg_f)
    # ONE sqrt at the end: max norm = sqrt(max sum of squares)
    maxn = vf.sqrt(max_sq, preg_f)
    one_lane = vf.update_mask(1, dtype=pl.DT_FP32)
    vf.store_align(run_tile, maxn, one_lane, [0, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _tile_k_norm_single_row_vf(chunk_tile, run_tile, row, prev_run):
    """Compute the FP32 L2 norm of a single row and merge into run.

    This is the tail handler for odd nrows: _tile_k_norm_vf unrolls by 2
    and would read r+1 out of bounds.  This VF processes exactly one row
    (row index ``row``) so the last odd row is always legal.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    a = vf.load_align(chunk_tile, [row, 0], dist=pl.LoadDist.UNPK_B16)
    b = vf.load_align(chunk_tile, [row, 64], dist=pl.LoadDist.UNPK_B16)
    af = vf.astype(a, preg_f, dtype=pl.DT_FP32)
    bf = vf.astype(b, preg_f, dtype=pl.DT_FP32)
    sq = vf.add(vf.mul(af, af, preg_f), vf.mul(bf, bf, preg_f), preg_f)
    s = vf.reduce_sum(sq, preg_f)
    prev_vec = vf.full(prev_run, preg_f, dtype=pl.DT_FP32)
    prev_sq = vf.mul(prev_vec, prev_vec, preg_f)
    max_sq = vf.max(prev_sq, s, preg_f)
    maxn = vf.sqrt(max_sq, preg_f)
    one_lane = vf.update_mask(1, dtype=pl.DT_FP32)
    vf.store_align(run_tile, maxn, one_lane, [0, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _broadcast_max_store_vf(out_tile, max_val):
    """Broadcast max_val to all 64 lanes of out_tile."""
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    max_vec = vf.full(max_val, preg_f, dtype=pl.DT_FP32)
    all_lanes = vf.update_mask(LANES, dtype=pl.DT_FP32)
    vf.store_align(out_tile, max_vec, all_lanes, [0, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


@pl.vector_function
def _seq_score(q_t, k_nat, score_tile, do_fp16):
    """Recompute a candidate score in ascending dimension order.

    Lane h*4+c accumulates the FP32 dot product of head h and center c.
    At dimension k, gather the BF16 values at h*DIM+k in Q and c*DIM+k
    in K. The maximum indices are 2047 and 511, respectively.

    Reduce the 64 dots to their maximum, scale it, and apply the same
    optional FP16 rounding and overflow clamp as _score_tile. The caller
    reads the result from lane 0.
    """
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_u = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    lane = vf.arange(0, dtype=pl.DT_UINT32)
    three = vf.full(3, preg_u, dtype=pl.DT_UINT32)
    idx_q = vf.shift_right(lane, 2, preg_u)   # l // 4 = h
    c4 = vf.and_(lane, three, preg_u)         # l % 4 = c
    idx_base = vf.shift_left(c4, 7, preg_u)   # (l % 4) * 128
    idx_qbase = vf.shift_left(idx_q, 7, preg_u)  # h * 128
    acc = vf.full(0.0, preg_f, dtype=pl.DT_FP32)
    for k in pl.range(0, DIM):
        idx_qk = vf.adds(idx_qbase, k, preg_u)  # h * 128 + k
        qb = vf.gather(q_t, idx_qk, preg_f)     # Tile->Reg: qb[l] = q_t[l//4, k]
        qf = vf.astype(qb, preg_f, dtype=pl.DT_FP32)
        idx_k = vf.adds(idx_base, k, preg_u)    # (l % 4) * 128 + k
        kb = vf.gather(k_nat, idx_k, preg_f)    # Tile->Reg: kb[l] = k_nat[l%4, k]
        kf = vf.astype(kb, preg_f, dtype=pl.DT_FP32)
        prod = vf.mul(qf, kf, preg_f)
        acc = vf.add(acc, prod, preg_f)
    m = vf.reduce_max(acc, preg_f)
    score = vf.muls(m, SCORE_SCALE, preg_f)
    if do_fp16 != 0:
        h16 = vf.astype(score, preg_f, dtype=pl.DT_FP16)
        score = vf.astype(h16, preg_f, dtype=pl.DT_FP32)
        # Same FP16 overflow clamp as _score_tile: ±inf → ±65536.
        score = vf.mins(score, FP16_CLAMP_HI, preg_f)
        score = vf.maxs(score, FP16_CLAMP_LO, preg_f)
    vf.store_align(score_tile, score, preg_f, 0)


@pl.vector_function
def _build_keys(output_indices, keys_tile, ties_tile, slots):
    """Use negated block ids as sort keys and retain the original ids as payloads."""
    preg_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    preg_u = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    lane = vf.arange(0, dtype=pl.DT_INT32)
    pad = vf.full(PAD_KEY, preg_f, dtype=pl.DT_FP32)
    zero_u = vf.full(0, preg_u, dtype=pl.DT_UINT32)
    for half in pl.range(0, 2):
        idx = vf.load_align(output_indices, [0, half * LANES])
        valid = vf.lt(lane, slots - half * LANES, preg_i)
        widened = vf.astype(idx, preg_i, dtype=pl.DT_FP32)
        key = vf.neg(widened, preg_f)
        key = vf.select(key, pad, valid)
        tie = vf.bit_cast(idx, dtype=pl.DT_UINT32)
        tie = vf.select(tie, zero_u, valid)
        vf.store_align(keys_tile, key, preg_f, [0, half * LANES])
        vf.store_align(ties_tile, tie, preg_u, [0, half * LANES])


@pl.vector_function
def _extract_sorted(merged_tile, winners_tile):
    """De-interleave the merged records; the tie slots hold the ascending winner ids."""
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    for half in pl.range(0, 2):
        key, tie = vf.load_align(merged_tile, [0, half * 2 * LANES], dist=pl.LoadDist.DINTLV_B32)
        tie_i = vf.bit_cast(tie, dtype=pl.DT_INT32)
        vf.store_align(winners_tile, tie_i, preg_i, [0, half * LANES])


@pl.vector_function
def _pack_row_short(out_tile, counts_tile, count):
    """Short/invalid row: ids[0:count] = arange(count), rest -1; count written to [0,0].

    The [1,128] output row spans two 64-lane registers; both halves are stored.
    """
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    neg_one = vf.full(-1, preg_i, dtype=pl.DT_INT32)
    for half in pl.range(0, 2):
        lane = vf.arange(half * LANES, dtype=pl.DT_INT32)
        valid = vf.lt(lane, count, preg_i)
        out = vf.select(lane, neg_one, valid)
        vf.store_align(out_tile, out, preg_i, [0, half * LANES])
    cnt = vf.full(count, preg_i, dtype=pl.DT_INT32)
    vf.store_align(counts_tile, cnt, preg_i, [0, 0])


@pl.vector_function
def _pack_row_long(out_tile, winners_tile, counts_tile, init, tail_begin, slots, visible):
    """Long row: prefix, ascending winners, then the most recent blocks.

    tail_begin is an output column. Its block is visible - TOPK + tail_begin.

    The public entry routes zero remaining slots to a separate kernel.
    Clamp each gather to a valid winner even on prefix and tail lanes.
    """
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    for half in pl.range(0, 2):
        lane = vf.arange(half * LANES, dtype=pl.DT_INT32)
        is_prefix = vf.lt(lane, init, preg_i)
        widx = vf.adds(lane, -init, preg_i)
        widx = vf.mins(widx, slots - 1, preg_i)
        widx = vf.maxs(widx, 0, preg_i)
        widx_u = vf.astype(widx, preg_i, dtype=pl.DT_UINT32)
        win = vf.gather(winners_tile, widx_u, preg_i)
        tail_val = vf.adds(lane, visible - TOPK, preg_i)
        is_tail = vf.ge(lane, tail_begin, preg_i)
        inner = vf.select(tail_val, win, is_tail)
        out = vf.select(lane, inner, is_prefix)
        vf.store_align(out_tile, out, preg_i, [0, half * LANES])
    cnt = vf.full(TOPK, preg_i, dtype=pl.DT_INT32)
    vf.store_align(counts_tile, cnt, preg_i, [0, 0])


@pl.pipeline.stage
def cube_stage(kbase, kend, do_cube, t, k, q_g, k_g, k_zn, l0a_g, l0b_g,
               acc_g, ho_g0, ho_g1, init_blocks):
    """Two merged 2-center folded gemms [128,128] per (group, tile) + on-chip
    handover to both AIVs.

    GEMMs A and B read center pairs {0,2} and {1,3}. Each pair uses a
    single K view with row stride 2*DIM. Limit the block count so the
    higher center of each pair lies below kend. Vector de-interleaves
    the two centers with DINTLV loads in _score_tile.

    Both handover slots advance on every step, including subgroups with
    no long rows. Synchronization occurs at the stage boundaries.
    """
    ho0 = ho_g0.next()
    ho1 = ho_g1.next()
    if do_cube != 0:
        q_tile = q_g.current()
        k_ptr = pl.make_ptr(k)
        base_block = init_blocks + t * BLOCK
        # merged gemm A: centers {0, 2}
        k_tile = k_g.next()
        row0 = kbase + base_block * CENTERS_PER_BLOCK + 0
        vb = pl.min(BLOCK, (kend - row0 + 1) // CENTERS_PER_BLOCK)
        kview = pl.make_tensor(
            pl.addptr(k_ptr, row0 * DIM),
            [2 * BLOCK, DIM],
            [2 * DIM, 1],
            dtype=pl.DT_BF16,
        )
        pl.set_validshape(k_tile, [2 * vb, DIM])
        pl.load(k_tile, kview, [0, 0])
        la = l0a_g.next()
        lb = l0b_g.next()
        acc = acc_g.next()
        pl.gemm(acc, q_tile, k_zn.current(), l0a=la, l0b=lb)
        pl.move(ho0, acc, [0, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)
        pl.move(ho0, acc, [64, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec1)
        # merged gemm B: centers {1, 3}
        k_tile = k_g.next()
        row0 = kbase + base_block * CENTERS_PER_BLOCK + 1
        vb = pl.min(BLOCK, (kend - row0 + 1) // CENTERS_PER_BLOCK)
        kview = pl.make_tensor(
            pl.addptr(k_ptr, row0 * DIM),
            [2 * BLOCK, DIM],
            [2 * DIM, 1],
            dtype=pl.DT_BF16,
        )
        pl.set_validshape(k_tile, [2 * vb, DIM])
        pl.load(k_tile, kview, [0, 0])
        la = l0a_g.next()
        lb = l0b_g.next()
        acc = acc_g.next()
        pl.gemm(acc, q_tile, k_zn.current(), l0a=la, l0b=lb)
        pl.move(ho1, acc, [0, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)
        pl.move(ho1, acc, [64, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec1)


@pl.pipeline.stage
def vec_stage(start, extent, t, meta, ho_g0, ho_g1,
              keys_buf_g, ties_buf_g, cur_g, runs_g_g, m1_g, m2_g,
              group_chain_g, dst_g, tmp_g, out_idx_g, keys_g, ties_g, runs_g,
              merged_g, winners_g, out_row_g, counts_g, score_g,
              bound_state_g, bound_score_g, bound_id_g,
              block_ids, counts, init_blocks, local_blocks,
              q, kbase, kend, k, seq_q_g, seq_nat_g, norm_val_g,
              k_norm_run_g, pm_g, partial_max, nworkers):
    """Score, select and pack this AIV's four group rows.

    Each AIV owns group rows sb*4..sb*4+3 (sb = get_subblock_idx()); rows beyond
    the group extent are skipped. Short/invalid rows pack at the first beat;
    long rows score per tile, merge sorted candidates at group boundaries and pack at
    their last tile. The handover groups advance once per task (rotation model);
    the reads are conditional, which is safe (set/wait at stage boundaries).
    m2dintlv: two handover groups (ho_g0 = centers {0,2}, ho_g1 = centers
    {1,3}), each [64,128] FP32; _score_tile de-interleaves each 512 B row with
    DINTLV loads. The per-row state (group-buffer records, running chain) lives
    in the four fixed slots of keys_buf_g / ties_buf_g / cur_g, indexed by the
    owning row lr -- a per-invocation .next() would rotate the slot every beat
    and lose the row's accumulated records between tiles.

    After each chain update, collect near-boundary candidates with
    score >= B_run - 2·E_row into the row's UB buffers (one FP32 score
    and one INT32 id per entry). E_row uses the cached norm product
    for the entire query. B_run is the slots-th score of the running
    chain. Until that slot contains a real score, the threshold is -inf.
    When fewer than LANES entries are free, compact the buffer against
    the current threshold. An overflowing append triggers full rescoring.

    The final cutoff B is the slots-th score. The norm product bounds the
    dot error. In FP16 mode the marking window also accounts for rounding
    near B, capped by the global window. A single marked candidate needs
    no reranking. Otherwise recompute uncertain scores in increasing
    dimension order and merge them with the unmarked winners. If either
    buffer overflows, rescore all candidates in groups of 512.
    """
    sb = pl.get_subblock_idx()
    ho0 = ho_g0.next()
    ho1 = ho_g1.next()
    slots = TOPK - init_blocks - local_blocks
    score_tile = score_g.next()
    runs_g_tile = runs_g_g.next()
    m1_tile = m1_g.next()
    m2_tile = m2_g.next()
    group_chain_tile = group_chain_g.next()
    dst_tile = dst_g.next()
    tmp_tile = tmp_g.next()
    out_idx_tile = out_idx_g.next()
    keys_tile = keys_g.next()
    ties_tile = ties_g.next()
    runs_tile = runs_g.next()
    merged_tile = merged_g.next()
    winners_tile = winners_g.next()
    out_tile = out_row_g.next()
    counts_tile = counts_g.next()
    seq_q_tile = seq_q_g.next()
    seq_nat_tile = seq_nat_g.next()
    norm_val_tile = norm_val_g.next()
    k_norm_run_tile = k_norm_run_g.next()
    if t == 0:
        # UB is not zero-initialized; clear the 12
        # block-aligned state slots before the first getval read.
        _init_state(bound_state_g.current())
        # Reduce per-worker K maxima once. All tiles use the same global bound.
        pm_tile = pm_g.next()
        pl.set_validshape(pm_tile, [nworkers, LANES])
        pm_view = pl.make_tensor(
            pl.make_ptr(partial_max),
            [nworkers, LANES], [LANES, 1],
            dtype=pl.DT_FP32,
        )
        pl.load(pm_tile, pm_view, [0, 0])
        _partial_max_reduce_vf(pm_tile, k_norm_run_tile, nworkers)
    for lr in pl.range(0, 4):
        row_g = sb * 4 + lr
        if row_g < extent:
            row = start + row_g
            keys_buf_tile = keys_buf_g[lr]
            ties_buf_tile = ties_buf_g[lr]
            cur_tile = cur_g[lr]
            if row_g == 0:
                pos = meta.pos0
            elif row_g == 1:
                pos = meta.pos1
            elif row_g == 2:
                pos = meta.pos2
            elif row_g == 3:
                pos = meta.pos3
            elif row_g == 4:
                pos = meta.pos4
            elif row_g == 5:
                pos = meta.pos5
            elif row_g == 6:
                pos = meta.pos6
            else:
                pos = meta.pos7
            if pos == -1:
                if t == 0:
                    _pack_row_short(out_tile, counts_tile, 0)
                    pl.store(block_ids, out_tile, [row, 0])
                    pl.store(counts, counts_tile, [row])
            else:
                visible = (pos + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                if visible <= TOPK:
                    if t == 0:
                        _pack_row_short(out_tile, counts_tile, visible)
                        pl.store(block_ids, out_tile, [row, 0])
                        pl.store(counts, counts_tile, [row])
                else:
                    ntg = (visible - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                    if t == 0:
                        _init_cur(cur_tile)
                        # Cache the inflated norm product once for all tiles of this row.
                        q_view = pl.make_tensor(
                            pl.addptr(pl.make_ptr(q), row * HEADS * DIM),
                            [HEADS, DIM], [DIM, 1], dtype=pl.DT_BF16)
                        pl.set_validshape(seq_q_tile, [HEADS, DIM])
                        pl.load(seq_q_tile, q_view, [0, 0])
                        knorm = pl.getval(k_norm_run_tile, 0) * NORM_INFLATE
                        _row_norm_product(seq_q_tile, norm_val_tile, row_g, knorm)
                    if t < ntg:
                        # FP16 needs the error bound before rounding to flag uncertain scores.
                        if ScoreMode != 0:
                            csg = pl.getval(norm_val_tile, row_g * NORM_STRIDE)
                            msb = SCORE_SCALE * csg
                            e_dot = K_BOUND * (SCORE_SCALE * 2.0 * GAMMA127 * csg
                                               + 2.0 * U32 * msb)
                        else:
                            e_dot = 0.0
                        _score_tile(ho0, ho1, score_tile, lr, ScoreMode,
                                    e_dot)
                        valid = pl.min(BLOCK, visible - local_blocks - init_blocks
                                       - t * BLOCK)
                        base = init_blocks + t * BLOCK
                        g_idx = t // GROUP_TILES
                        slot = t - g_idx * GROUP_TILES
                        _tile_records(score_tile, keys_buf_tile, ties_buf_tile,
                                      base, valid, slot)
                        if slot == GROUP_TILES - 1 or t == ntg - 1:
                            if t == ntg - 1 and slot != GROUP_TILES - 1:
                                _fill_pads(keys_buf_tile, ties_buf_tile,
                                           slot + 1, GROUP_TILES)
                            pl.sort32(runs_g_tile, keys_buf_tile, ties_buf_tile)
                            pl.mrgsort(m1_tile, runs_g_tile, block_len=64)
                            pl.mrgsort(m2_tile, m1_tile, block_len=256)
                            _copy_prefix(m2_tile, group_chain_tile)
                            pl.mrgsort2(cur_tile, group_chain_tile, dst_tile, tmp_tile)
                            _copy_prefix(dst_tile, cur_tile)
                        # Use the latest merged cutoff to collect boundary candidates.
                        bound_score_tile = bound_score_g[lr]
                        bound_id_tile = bound_id_g[lr]
                        bound_state_tile = bound_state_g.current()
                        cnt = pl.getval(bound_state_tile, STATE_STRIDE * lr)
                        fb = pl.getval(bound_state_tile, STATE_STRIDE * (4 + lr))
                        if fb == 0:
                            if ScoreMode == 0:
                                # FP32 needs the bound only for candidate collection and marking.
                                csg_f32 = pl.getval(norm_val_tile, row_g * NORM_STRIDE)
                                msb_f32 = SCORE_SCALE * csg_f32
                                e_row = K_BOUND * (SCORE_SCALE * 2.0 * GAMMA127 * csg_f32
                                                   + 2.0 * U32 * msb_f32)
                            else:
                                e_row = e_dot + ULP16_REL * msb + ULP16_ABS
                            b_run = pl.getval(cur_tile, 2 * (slots - 1))
                            thr = b_run - 2.0 * e_row
                            if cnt > BOUND_CAP - LANES:
                                # Drop scores below the cutoff before appending up to LANES records.
                                _compact_boundary(bound_score_tile,
                                                  bound_id_tile,
                                                  bound_state_tile,
                                                  lr, cnt, thr)
                                cnt = pl.getval(bound_state_tile,
                                                STATE_STRIDE * lr)
                            _collect_boundary(score_tile, bound_score_tile,
                                              bound_id_tile, bound_state_tile,
                                              lr, cnt, thr, base, valid,
                                              ScoreMode)
                    if t == ntg - 1:
                        # Mark candidates near the cutoff, then select the final winners.
                        bound_score_tile = bound_score_g[lr]
                        bound_id_tile = bound_id_g[lr]
                        bound_state_tile = bound_state_g.current()
                        cnt = pl.getval(bound_state_tile, STATE_STRIDE * lr)
                        fb = pl.getval(bound_state_tile, STATE_STRIDE * (4 + lr))
                        b_final = pl.getval(cur_tile, 2 * (slots - 1))
                        # Same row bound as in the candidate collection pass.
                        csg = pl.getval(norm_val_tile, row_g * NORM_STRIDE)
                        msb = SCORE_SCALE * csg
                        e_dot = K_BOUND * (SCORE_SCALE * 2.0 * GAMMA127 * csg
                                           + 2.0 * U32 * msb)
                        if ScoreMode != 0:
                            # Bound FP16 rounding near the final cutoff. The absolute
                            # term covers subnormal values.
                            abs_b = pl.max(b_final, -b_final)
                            ulp_b = ULP16_REL * (1.005 * abs_b + 4.0 * e_dot) \
                                + 2.0 * ULP16_ABS
                            localized = 2.0 * e_dot + 2.0 * ulp_b
                            # Never widen beyond the collection window.
                            global_e = e_dot + ULP16_REL * msb + ULP16_ABS
                            global_window = 2.0 * global_e
                            window = pl.min(localized, global_window)
                        else:
                            # FP32: keep the non-negative norm-product term.
                            window = 2.0 * e_dot
                        b_lo = b_final - window
                        b_hi = b_final + window
                        _mark_boundary(bound_score_tile, bound_id_tile,
                                       bound_state_tile, lr, cnt, b_lo, b_hi)
                        n_marked = pl.getval(bound_state_tile,
                                             STATE_STRIDE * (8 + lr))
                        # Select full rescoring, boundary reselection or direct extraction.
                        run_seq = 1
                        if fb != 0:
                            run_seq = 0
                        if n_marked > BOUND_CAP - TOPK:
                            run_seq = 0
                        if run_seq != 0 and n_marked == 1:
                            run_seq = 2

                        if run_seq == 1:
                            # Reserve TOPK entries for the chain and append marked candidates after it.
                            _pool_chain(cur_tile, keys_buf_tile,
                                        ties_buf_tile, b_lo, b_hi)
                            _fill_pads(keys_buf_tile, ties_buf_tile, 2, 8)
                            # Load Q once per row for all marked candidates.
                            if n_marked > 0:
                                q_view = pl.make_tensor(
                                    pl.addptr(pl.make_ptr(q),
                                              row * HEADS * DIM),
                                    [HEADS, DIM], [DIM, 1],
                                    dtype=pl.DT_BF16,
                                )
                                pl.set_validshape(seq_q_tile,
                                                  [HEADS, DIM])
                                pl.load(seq_q_tile, q_view, [0, 0])
                            for j in pl.range(0, n_marked):
                                # Bit 31 marks uncertain FP16 scores for recomputation.
                                # Other FP16 candidates reuse their rounded scores.
                                bid_raw = pl.getval(bound_id_tile, j)
                                flag = 0
                                bid = bid_raw
                                if ScoreMode == 0:
                                    # FP32 packs no flag; every
                                    # marked candidate is uncertain and is
                                    # recomputed.
                                    flag = 1
                                else:
                                    if bid_raw < 0:
                                        flag = 1
                                        bid = bid_raw + 2147483648
                                if flag != 0:
                                    row0 = kbase + 4 * bid
                                    vb = pl.min(SEQ_NAT_ROWS, kend - row0)
                                    k_view = pl.make_tensor(
                                        pl.addptr(pl.make_ptr(k),
                                                  row0 * DIM),
                                        [SEQ_NAT_ROWS, DIM], [DIM, 1],
                                        dtype=pl.DT_BF16,
                                    )
                                    pl.set_validshape(seq_nat_tile,
                                                      [vb, DIM])
                                    pl.load(seq_nat_tile, k_view, [0, 0])
                                    _seq_score(seq_q_tile, seq_nat_tile,
                                               score_tile, ScoreMode)
                                    seq = pl.getval(score_tile, 0)
                                else:
                                    seq = pl.getval(bound_score_tile, j)
                                _append_pool(keys_buf_tile, ties_buf_tile,
                                             TOPK + j, seq, bid)
                            pl.sort32(runs_g_tile, keys_buf_tile,
                                      ties_buf_tile)
                            pl.mrgsort(m1_tile, runs_g_tile, block_len=64)
                            pl.mrgsort(m2_tile, m1_tile, block_len=256)
                            _extract_winners(m2_tile, out_idx_tile)
                            _build_keys(out_idx_tile, keys_tile,
                                        ties_tile, slots)
                            pl.sort32(runs_tile, keys_tile, ties_tile)
                            pl.mrgsort(merged_tile, runs_tile,
                                       block_len=SORT_RUN_SLOTS)
                            _extract_sorted(merged_tile, winners_tile)
                        elif run_seq == 2:
                            # A lone boundary candidate cannot swap rank with another block.
                            _extract_winners(cur_tile, out_idx_tile)
                            _build_keys(out_idx_tile, keys_tile,
                                        ties_tile, slots)
                            pl.sort32(runs_tile, keys_tile, ties_tile)
                            pl.mrgsort(merged_tile, runs_tile,
                                       block_len=SORT_RUN_SLOTS)
                            _extract_sorted(merged_tile, winners_tile)
                        else:
                            # On overflow, rescore every candidate in ascending block
                            # order. Each VF uses 64 head/center lanes and accumulates
                            # all 128 dimensions sequentially in FP32.
                            _init_cur(cur_tile)
                            nc = visible - local_blocks - init_blocks
                            # Defensive bound from the document's complete center groups.
                            nb_doc = pl.astype((kend - kbase) // 4,
                                               pl.DT_INT32)
                            q_view = pl.make_tensor(
                                pl.addptr(pl.make_ptr(q),
                                          row * HEADS * DIM),
                                [HEADS, DIM], [DIM, 1],
                                dtype=pl.DT_BF16,
                            )
                            pl.set_validshape(seq_q_tile, [HEADS, DIM])
                            pl.load(seq_q_tile, q_view, [0, 0])
                            n_chunks = (nc + GROUP_RECS - 1) // GROUP_RECS
                            for chunk in pl.range(0, n_chunks):
                                cbase = chunk * GROUP_RECS
                                for tile in pl.range(0, GROUP_TILES):
                                    tbase = cbase + tile * BLOCK
                                    valid = pl.min(BLOCK, nc - tbase)
                                    # clamp the
                                    # tile's candidate count to the
                                    # document's remaining complete
                                    # blocks; the over-range tail keeps
                                    # its pad fill (the else branch
                                    # pads whole tiles, the scatter
                                    # loop only covers [0, valid)).
                                    valid = pl.min(valid, nb_doc - tbase)
                                    if valid > 0:
                                        # whole-tile pad fill first, then
                                        # the candidate scatters overwrite
                                        # [0, valid): the tail stays pad.
                                        _fill_pads(keys_buf_tile,
                                                   ties_buf_tile,
                                                   tile, tile + 1)
                                        for j in pl.range(0, valid):
                                            bid = pl.astype(
                                                init_blocks + tbase + j,
                                                pl.DT_INT32)
                                            # Load the four contiguous K centers for this block.
                                            row0 = kbase + 4 * bid
                                            vb = pl.min(SEQ_NAT_ROWS,
                                                        kend - row0)
                                            k_view = pl.make_tensor(
                                                pl.addptr(
                                                    pl.make_ptr(k),
                                                    row0 * DIM),
                                                [SEQ_NAT_ROWS, DIM],
                                                [DIM, 1],
                                                dtype=pl.DT_BF16,
                                            )
                                            pl.set_validshape(seq_nat_tile,
                                                              [vb, DIM])
                                            pl.load(seq_nat_tile, k_view,
                                                    [0, 0])
                                            _seq_score(seq_q_tile,
                                                       seq_nat_tile,
                                                       score_tile, ScoreMode)
                                            seq = pl.getval(score_tile, 0)
                                            _append_pool(keys_buf_tile,
                                                         ties_buf_tile,
                                                         tile * BLOCK + j,
                                                         seq, bid)
                                    else:
                                        _fill_pads(keys_buf_tile,
                                                   ties_buf_tile,
                                                   tile, tile + 1)
                                pl.sort32(runs_g_tile, keys_buf_tile,
                                          ties_buf_tile)
                                pl.mrgsort(m1_tile, runs_g_tile,
                                           block_len=64)
                                pl.mrgsort(m2_tile, m1_tile,
                                           block_len=256)
                                _copy_prefix(m2_tile, group_chain_tile)
                                pl.mrgsort2(cur_tile, group_chain_tile,
                                            dst_tile, tmp_tile)
                                _copy_prefix(dst_tile, cur_tile)
                            _extract_winners(cur_tile, out_idx_tile)
                            _build_keys(out_idx_tile, keys_tile,
                                        ties_tile, slots)
                            pl.sort32(runs_tile, keys_tile, ties_tile)
                            pl.mrgsort(merged_tile, runs_tile,
                                       block_len=SORT_RUN_SLOTS)
                            _extract_sorted(merged_tile, winners_tile)
                        _pack_row_long(out_tile, winners_tile, counts_tile,
                                       init_blocks, TOPK - local_blocks, slots,
                                       visible)
                        pl.store(block_ids, out_tile, [row, 0])
                        pl.store(counts, counts_tile, [row])


@pl.jit(auto_mutex=True)
def k_norm_preprocess_kernel(
    k: pl.Tensor[[pl.DYNAMIC, 1, DIM], pl.DT_BF16],
    partial_max: pl.Tensor[[pl.DYNAMIC, LANES], pl.DT_FP32],
    total_centers: pl.DT_INT64,
):
    """Parallel K norm preprocessing: scan all K rows once, per-worker max.

    Each vector core (worker) scans a contiguous partition of the K tensor,
    computing FP32 row norms in chunks of PREP_BLOCK rows.
    The local max is broadcast to all 64 lanes and written to partial_max[wid, :].
    Empty partitions (start >= end) explicitly write 0.
    """
    wid = pl.get_block_idx()
    nworkers = pl.get_block_num()
    rows_per = (total_centers + nworkers - 1) // nworkers
    start = wid * rows_per
    end = pl.min(start + rows_per, total_centers)

    k_chunk_type = pl.TileType(
        shape=[PREP_BLOCK, DIM], dtype=pl.DT_BF16,
        target_memory=pl.MemorySpace.Vec,
    )
    k_chunk_g = pl.make_tile_group(
        type=k_chunk_type, addrs=[0x0], mutex_ids="auto", depth=1)
    run_type = pl.TileType(
        shape=[1, LANES], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
        valid_shape=[1, 1],
    )
    run_g = pl.make_tile_group(
        type=run_type, addrs=[0x10000], mutex_ids="auto", depth=1)
    out_type = pl.TileType(
        shape=[1, LANES], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
        valid_shape=[1, LANES],
    )
    out_g = pl.make_tile_group(
        type=out_type, addrs=[0x10200], mutex_ids="auto", depth=1)

    with pl.section_vector():
        k_chunk = k_chunk_g.next()
        run_tile = run_g.next()
        out_tile = out_g.next()
        _init_k_norm_run(run_tile)
        if start < end:
            t_max = (end - start + PREP_BLOCK - 1) // PREP_BLOCK
            for t in pl.range(0, t_max):
                row0 = start + t * PREP_BLOCK
                vb = pl.min(PREP_BLOCK, end - row0)
                k_view = pl.make_tensor(
                    pl.addptr(pl.make_ptr(k), row0 * DIM),
                    [PREP_BLOCK, DIM], [DIM, 1],
                    dtype=pl.DT_BF16,
                )
                pl.set_validshape(k_chunk, [vb, DIM])
                pl.load(k_chunk, k_view, [0, 0])
                # Process row pairs, then the last row if the chunk length is odd.
                vb_even = (vb // 2) * 2
                if vb_even > 0:
                    _tile_k_norm_vf(k_chunk, run_tile, vb_even,
                                    pl.getval(run_tile, 0))
                if vb > vb_even:
                    _tile_k_norm_single_row_vf(k_chunk, run_tile, vb_even,
                                               pl.getval(run_tile, 0))
        # Broadcast the local max to all 64 lanes and store the full row.
        max_val = pl.getval(run_tile, 0)
        _broadcast_max_store_vf(out_tile, max_val)
        pl.store(partial_max, out_tile, [wid, 0])


@pl.jit(auto_mutex=True, tiling_key=IndexScoreKey,
        pipeline=pl.pipeline.PipelineConfig(preload=0))
def index_score_topk_kernel(
    q: pl.Tensor[[pl.DYNAMIC, HEADS, DIM], pl.DT_BF16],
    k: pl.Tensor[[pl.DYNAMIC, 1, DIM], pl.DT_BF16],
    positions: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    query_docs: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    cu_centers: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    block_ids: pl.Tensor[[pl.DYNAMIC, TOPK], pl.DT_INT32],
    counts: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
    tq: pl.DT_INT64,
    target: pl.DT_INT64,
    num_docs: pl.DT_INT64,
    init_blocks: pl.DT_INT64,
    local_blocks: pl.DT_INT64,
    partial_max: pl.Tensor[[pl.DYNAMIC, LANES], pl.DT_FP32],
    nworkers: pl.DT_INT64,
):
    """Fused scoring+selection entry (preceded by the K-norm preprocessing
    kernel). The tiling key selects the FP16 score path.

    At t==0 reduce the global K norm from the worker maxima and cache
    its product with each row's largest Q head norm. Both norms are
    floored and inflated before multiplication.
    E_row = K·(SCALE·2γ₁₂₇·Σ + 2u·SCALE·Σ) + ulp16(SCALE·Σ)
    where Σ = q_norm[row]·k_norm_global and the ulp term is FP16-only.
    Candidates with score ≥ B_run − 2E_row are collected in per-row UB buffers.

    For sequential rescoring, load Q in [HEADS, DIM] order and the four
    K centers of block bid starting at (kbase + 4*bid)*DIM, bounded by kend.
    """
    # ---- cube-side groups ----
    q_type = pl.TileType(
        shape=[ROW_GROUP * HEADS, DIM], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat
    )
    k_type = pl.TileType(
        shape=[2 * BLOCK, DIM], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Mat
    )
    l0a_type = pl.TileType(
        shape=[ROW_GROUP * HEADS, DIM], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Left
    )
    l0b_type = pl.TileType(
        shape=[DIM, 2 * BLOCK], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Right
    )
    acc_type = pl.TileType(
        shape=[ROW_GROUP * HEADS, 2 * BLOCK], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc
    )
    q_g = pl.make_tile_group(type=q_type, addrs=[L1_Q], mutex_ids="auto", depth=1)
    k_g = pl.make_tile_group(type=k_type, addrs=list(L1_K), mutex_ids="auto", depth=2)
    k_zn = pl.reinterpret(k_g, shape=[DIM, 2 * BLOCK], layout=pl.ZN)
    l0a_g = pl.make_tile_group(type=l0a_type, addrs=0, mutex_ids="auto", depth=2)
    l0b_g = pl.make_tile_group(type=l0b_type, addrs=0, mutex_ids="auto", depth=2)
    acc_g = pl.make_tile_group(type=acc_type, addrs=0, mutex_ids="auto", depth=2)
    # ---- handover (m2dintlv): 2 groups (one per merged 2-center gemm),
    # [64,128] FP32, depth 2 ----
    ho_type = pl.TileType(
        shape=[ROW_GROUP // 2 * HEADS, 2 * BLOCK], dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec, layout=pl.ND,
    )
    ho_g0 = pl.make_tile_group(type=ho_type, addrs=[UB_HO0, UB_HO0 + 32768],
                               mutex_ids="auto", depth=2,
                               fwd_ids=[0], bwd_ids=[4])
    ho_g1 = pl.make_tile_group(type=ho_type, addrs=[UB_HO1, UB_HO1 + 32768],
                               mutex_ids="auto", depth=2,
                               fwd_ids=[1], bwd_ids=[5])
    # ---- vector-side groups ----
    # Row 0 holds scores. FP16 ranking uses row 1 for rounding uncertainty.
    # Both rows share a mutex and occupy 512 bytes before UB_KEYS_BUF.
    score_type = pl.TileType(
        shape=[2, LANES], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    keys_buf_type = pl.TileType(
        shape=[1, GROUP_RECS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    ties_buf_type = pl.TileType(
        shape=[1, GROUP_RECS], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec
    )
    runs_g_type = pl.TileType(
        shape=[1, 2 * GROUP_RECS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    chain_type = pl.TileType(
        shape=[1, 2 * TOPK], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    merge_type = pl.TileType(
        shape=[1, 4 * TOPK], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    out_idx_type = pl.TileType(
        shape=[1, TOPK], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    keys_type = pl.TileType(
        shape=[1, TOPK], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    ties_type = pl.TileType(
        shape=[1, TOPK], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec
    )
    runs_type = pl.TileType(
        shape=[1, 2 * TOPK], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    merged_type = pl.TileType(
        shape=[1, 2 * TOPK], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    winners_type = pl.TileType(
        shape=[1, TOPK], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    out_row_type = pl.TileType(
        shape=[1, TOPK], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    counts_type = pl.TileType(
        shape=[1, LANES],
        dtype=pl.DT_INT32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[1, 1],
    )
    score_g = pl.make_tile_group(
        type=score_type, addrs=[UB_SCORE], mutex_ids="auto", depth=1
    )
    keys_buf_g = pl.make_tile_group(
        type=keys_buf_type,
        addrs=[UB_KEYS_BUF + i * 2048 for i in range(4)],
        mutex_ids="auto", depth=4,
    )
    ties_buf_g = pl.make_tile_group(
        type=ties_buf_type,
        addrs=[UB_TIES_BUF + i * 2048 for i in range(4)],
        mutex_ids="auto", depth=4,
    )
    runs_g_g = pl.make_tile_group(
        type=runs_g_type, addrs=[UB_RUNS_G], mutex_ids="auto", depth=1
    )
    m1_g = pl.make_tile_group(
        type=runs_g_type, addrs=[UB_M1], mutex_ids="auto", depth=1
    )
    m2_g = pl.make_tile_group(
        type=runs_g_type, addrs=[UB_M2], mutex_ids="auto", depth=1
    )
    group_chain_g = pl.make_tile_group(
        type=chain_type, addrs=[UB_GROUP_CHAIN], mutex_ids="auto", depth=1
    )
    cur_g = pl.make_tile_group(
        type=chain_type,
        addrs=[UB_CUR + i * 1024 for i in range(4)],
        mutex_ids="auto", depth=4,
    )
    dst_g = pl.make_tile_group(
        type=merge_type, addrs=[UB_MERGE_DST], mutex_ids="auto", depth=1
    )
    tmp_g = pl.make_tile_group(
        type=merge_type, addrs=[UB_MERGE_TMP], mutex_ids="auto", depth=1
    )
    out_idx_g = pl.make_tile_group(
        type=out_idx_type, addrs=[UB_OUT_IDX], mutex_ids="auto", depth=1
    )
    keys_g = pl.make_tile_group(
        type=keys_type, addrs=[UB_KEYS], mutex_ids="auto", depth=1
    )
    ties_g = pl.make_tile_group(
        type=ties_type, addrs=[UB_TIES], mutex_ids="auto", depth=1
    )
    runs_g = pl.make_tile_group(
        type=runs_type, addrs=[UB_RUNS], mutex_ids="auto", depth=1
    )
    merged_g = pl.make_tile_group(
        type=merged_type, addrs=[UB_MERGED], mutex_ids="auto", depth=1
    )
    winners_g = pl.make_tile_group(
        type=winners_type, addrs=[UB_WINNERS], mutex_ids="auto", depth=1
    )
    out_row_g = pl.make_tile_group(
        type=out_row_type, addrs=[UB_OUT_ROW], mutex_ids="auto", depth=1
    )
    counts_g = pl.make_tile_group(
        type=counts_type, addrs=[UB_COUNTS], mutex_ids="auto", depth=1
    )
    # ---- near-boundary candidate buffers (per AIV) ----
    # the state tile is [1, 768] INT32 = 12 blocks of
    # 256 B (64 lanes each); slot i holds lane 64·i. Every store_align and
    # getval uses STATE_STRIDE-scaled lanes so all vector accesses land on
    # 256 B block boundaries.
    bound_state_type = pl.TileType(
        shape=[1, 12 * LANES], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    bound_score_type = pl.TileType(
        shape=[1, GROUP_RECS], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    bound_id_type = pl.TileType(
        shape=[1, GROUP_RECS], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    # Assign mutexes 21-22 to the Q/K rescore tiles, 23 to row state,
    # 24-27 to boundary scores and 28-31 to block ids. Keep these
    # separate from the active scoring and merge buffers. Tile groups
    # that reuse a mutex must release it before the next acquisition.
    bound_state_g = pl.make_tile_group(
        type=bound_state_type, addrs=[UB_BOUND_STATE],
        mutex_ids=[23], depth=1,
    )
    bound_score_g = pl.make_tile_group(
        type=bound_score_type,
        addrs=[UB_BOUND_SCORE + i * 2048 for i in range(4)],
        mutex_ids=[24, 25, 26, 27], depth=4,
    )
    bound_id_g = pl.make_tile_group(
        type=bound_id_type,
        addrs=[UB_BOUND_ID + i * 2048 for i in range(4)],
        mutex_ids=[28, 29, 30, 31], depth=4,
    )
    # ---- epilogue seq-recompute tiles (per AIV) ----
    # _seq_score gathers one Q head per four lanes.
    seq_q_type = pl.TileType(
        shape=[HEADS, DIM], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
    )
    seq_q_g = pl.make_tile_group(type=seq_q_type, addrs=[UB_SEQ_Q],
                                 mutex_ids=[21], depth=1)
    # native-K block rows [4,128] (the block's 4 center
    # rows); consumed by _seq_score's per-lane Tile->Reg gather (mutex 22:
    # MTE2 TLOAD write -> V gather read, program-order get/rls inside the
    # marked loop and the fallback).
    seq_nat_type = pl.TileType(
        shape=[SEQ_NAT_ROWS, DIM], dtype=pl.DT_BF16,
        target_memory=pl.MemorySpace.Vec,
    )
    seq_nat_g = pl.make_tile_group(type=seq_nat_type, addrs=[UB_SEQ_NAT],
                                   mutex_ids=[22], depth=1)
    # Cache the norm product at t == 0 for all tiles and final selection.
    # Each group row occupies one 256-byte aligned slot.
    norm_val_type = pl.TileType(
        shape=[1, NORM_SLOTS * NORM_STRIDE], dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec
    )
    norm_val_g = pl.make_tile_group(type=norm_val_type, addrs=[UB_NORM_VAL],
                                    mutex_ids="auto", depth=1)
    # running K-norm max tile: [1,64] FP32, initialized at t==0 from the
    # preprocessing kernel's partial_max output (_partial_max_reduce_vf).
    # The global max stays constant for all tiles (sound upper bound).
    k_norm_run_type = pl.TileType(
        shape=[1, LANES], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
        valid_shape=[1, 1],
    )
    k_norm_run_g = pl.make_tile_group(
        type=k_norm_run_type, addrs=[UB_K_NORM_RUN], mutex_ids="auto", depth=1)
    # Load nworkers rows. Each row broadcasts one worker's maximum over 64 lanes.
    pm_type = pl.TileType(
        shape=[64, LANES], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec,
    )
    pm_g = pl.make_tile_group(
        type=pm_type, addrs=[UB_PARTIAL_MAX], mutex_ids="auto", depth=1)
    # ---- driver: fixed row segments, kernel-side sub-group identification ----
    gid = pl.get_block_idx() // pl.get_subblock_num()
    group_count = pl.get_block_num()
    n_segments = (tq + target - 1) // target
    for si in pl.range(gid, n_segments, group_count):
        seg_start = si * target
        seg_extent = pl.min(target, tq - seg_start)
        # Count same-doc runs within this segment (scalar loop, no stages).
        n_runs = 0
        if seg_extent > 0:
            n_runs = 1
            prev_doc = pl.getval(query_docs, seg_start)
            for probe in pl.range(1, seg_extent):
                cur_doc = pl.getval(query_docs, seg_start + probe)
                if cur_doc != prev_doc:
                    n_runs = n_runs + 1
                    prev_doc = cur_doc
        # Process each sub-group with the multi-row pipeline.
        sub_start = 0
        for _ in pl.range(0, n_runs):
            start = seg_start + sub_start
            qd_cur = pl.getval(query_docs, start)
            # Find consecutive same-doc run length (bounded, at most 8).
            extent = 1
            for offset in pl.range(1, seg_extent - sub_start):
                if extent == offset:
                    qd_next = pl.getval(query_docs, start + offset)
                    if qd_next == qd_cur:
                        extent = extent + 1
            doc = qd_cur
            # Clamp to the valid document range: an all-invalid group may
            # carry an arbitrary doc id (the Golden contract ignores it),
            # and cu_centers has num_docs+1 entries, so an unclamped read
            # would go out of bounds.  Active rows always carry an
            # in-range doc, so the clamp never changes a valid row's
            # kbase/kend.
            doc = pl.min(pl.max(doc, 0), num_docs - 1)
            kbase = pl.getval(cu_centers, doc)
            kend = pl.getval(cu_centers, doc + 1)
            # per-row metadata: pos0..pos7 (only rows < extent are read)
            p0 = 0
            p1 = 0
            p2 = 0
            p3 = 0
            p4 = 0
            p5 = 0
            p6 = 0
            p7 = 0
            t_max_sub = 0
            if 0 < extent:
                p0 = pl.getval(positions, start + 0)
                if p0 != -1:
                    vis = (p0 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            if 1 < extent:
                p1 = pl.getval(positions, start + 1)
                if p1 != -1:
                    vis = (p1 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            if 2 < extent:
                p2 = pl.getval(positions, start + 2)
                if p2 != -1:
                    vis = (p2 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            if 3 < extent:
                p3 = pl.getval(positions, start + 3)
                if p3 != -1:
                    vis = (p3 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            if 4 < extent:
                p4 = pl.getval(positions, start + 4)
                if p4 != -1:
                    vis = (p4 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            if 5 < extent:
                p5 = pl.getval(positions, start + 5)
                if p5 != -1:
                    vis = (p5 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            if 6 < extent:
                p6 = pl.getval(positions, start + 6)
                if p6 != -1:
                    vis = (p6 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            if 7 < extent:
                p7 = pl.getval(positions, start + 7)
                if p7 != -1:
                    vis = (p7 + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                    if vis > TOPK:
                        nt = (vis - local_blocks - init_blocks + BLOCK - 1) // BLOCK
                        if nt > t_max_sub:
                            t_max_sub = nt
            meta = pl.struct("RowMeta", pos0=p0, pos1=p1, pos2=p2, pos3=p3,
                             pos4=p4, pos5=p5, pos6=p6, pos7=p7)
            # All-short or invalid subgroups still need one Vector pass.
            do_cube = 0
            if t_max_sub > 0:
                do_cube = 1
            # Q group: one contiguous [ROW_GROUP*HEADS, DIM] load.
            with pl.section_cube():
                q_view = pl.make_tensor(
                    pl.addptr(pl.make_ptr(q), start * HEADS * DIM),
                    [ROW_GROUP * HEADS, DIM], [DIM, 1], dtype=pl.DT_BF16,
                )
                q_tile = q_g.current()
                pl.set_validshape(q_tile, [extent * HEADS, DIM])
                pl.load(q_tile, q_view, [0, 0])
            t_max_eff = pl.max(t_max_sub, 1)
            for t in pl.range(0, t_max_eff):
                with pl.section_cube():
                    cube_stage(kbase, kend, do_cube, t, k, q_g, k_g, k_zn,
                               l0a_g, l0b_g, acc_g, ho_g0, ho_g1,
                               init_blocks)
                with pl.section_vector():
                    vec_stage(start, extent, t, meta, ho_g0, ho_g1,
                              keys_buf_g, ties_buf_g, cur_g, runs_g_g, m1_g,
                              m2_g, group_chain_g, dst_g, tmp_g, out_idx_g, keys_g,
                              ties_g, runs_g, merged_g, winners_g, out_row_g,
                              counts_g, score_g, bound_state_g, bound_score_g,
                              bound_id_g, block_ids, counts,
                              init_blocks, local_blocks,
                              q, kbase, kend, k, seq_q_g, seq_nat_g,
                              norm_val_g, k_norm_run_g,
                              pm_g, partial_max, nworkers)
            sub_start = sub_start + extent


@pl.jit(auto_mutex=True)
def index_score_topk_short_kernel(
    positions: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    block_ids: pl.Tensor[[pl.DYNAMIC, TOPK], pl.DT_INT32],
    counts: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
    tq: pl.DT_INT64,
):
    """Pack a batch with no long rows after metadata validation.

    Each Vector core scans rows in strides of the launch width. Valid
    rows receive consecutive ids starting at zero and -1 padding.
    Invalid rows receive only -1 and a zero count.
    """
    out_type = pl.TileType(
        shape=[1, TOPK], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    counts_type = pl.TileType(
        shape=[1, LANES], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec,
        valid_shape=[1, 1],
    )
    out_g = pl.make_tile_group(type=out_type, addrs=[UB_OUT_ROW],
                               mutex_ids=[0], depth=1)
    counts_g = pl.make_tile_group(type=counts_type, addrs=[UB_COUNTS],
                                  mutex_ids=[1], depth=1)
    with pl.section_vector():
        for row in pl.range(pl.get_block_idx(), tq, pl.get_block_num()):
            pos = pl.getval(positions, row)
            out_tile = out_g.next()
            counts_tile = counts_g.next()
            if pos == -1:
                _pack_row_short(out_tile, counts_tile, 0)
            else:
                visible = (pos + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                _pack_row_short(out_tile, counts_tile, visible)
            pl.store(block_ids, out_tile, [row, 0])
            pl.store(counts, counts_tile, [row])


@pl.vector_function
def _pack_row_slots0(out_tile, counts_tile, init, visible):
    """slots==0 long row: prefix [0,init) ++ tail [visible-TOPK+init, visible).
    Fills all 128 slots; count = TOPK.  Both 64-lane halves stored.
    """
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    for half in pl.range(0, 2):
        lane = vf.arange(half * LANES, dtype=pl.DT_INT32)
        is_prefix = vf.lt(lane, init, preg_i)
        tail_val = vf.adds(lane, visible - TOPK, preg_i)
        out = vf.select(lane, tail_val, is_prefix)
        vf.store_align(out_tile, out, preg_i, [0, half * LANES])
    cnt = vf.full(TOPK, preg_i, dtype=pl.DT_INT32)
    vf.store_align(counts_tile, cnt, preg_i, [0, 0])


@pl.jit(auto_mutex=True)
def index_score_topk_slots0_kernel(
    positions: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    block_ids: pl.Tensor[[pl.DYNAMIC, TOPK], pl.DT_INT32],
    counts: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
    tq: pl.DT_INT64,
    init_blocks: pl.DT_INT64,
):
    """Pack forced blocks for long rows and all visible blocks for short rows."""
    out_type = pl.TileType(
        shape=[1, TOPK], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    counts_type = pl.TileType(
        shape=[1, LANES], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec,
        valid_shape=[1, 1],
    )
    out_g = pl.make_tile_group(type=out_type, addrs=[UB_OUT_ROW],
                               mutex_ids=[0], depth=1)
    counts_g = pl.make_tile_group(type=counts_type, addrs=[UB_COUNTS],
                                  mutex_ids=[1], depth=1)
    with pl.section_vector():
        for row in pl.range(pl.get_block_idx(), tq, pl.get_block_num()):
            pos = pl.getval(positions, row)
            out_tile = out_g.next()
            counts_tile = counts_g.next()
            if pos == -1:
                _pack_row_short(out_tile, counts_tile, 0)
            else:
                visible = (pos + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                if visible <= TOPK:
                    _pack_row_short(out_tile, counts_tile, visible)
                else:
                    _pack_row_slots0(out_tile, counts_tile, init_blocks, visible)
            pl.store(block_ids, out_tile, [row, 0])
            pl.store(counts, counts_tile, [row])


@pl.vector_function
def _write_status(status_tile, status):
    """Write a single int32 status value to the per-core status tile."""
    preg_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    status_val = vf.full(status, preg_i, dtype=pl.DT_INT32)
    vf.store_align(status_tile, status_val, preg_i, [0, 0])


@pl.jit(auto_mutex=True)
def metadata_validate_kernel(
    positions: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    query_docs: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    doc_lengths: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    cu_centers: pl.Tensor[[pl.DYNAMIC], pl.DT_INT64],
    status_out: pl.Tensor[[pl.DYNAMIC], pl.DT_INT32],
    tq: pl.DT_INT64,
    tw: pl.DT_INT64,
    num_docs: pl.DT_INT64,
    check_long: pl.DT_INT64,
):
    """Lightweight Vector kernel: validate metadata + determine any_long.

    Each core scans its slice of dl, cc, and (position, query_docs) rows,
    then writes a single int32 status to its own slot (no race).
    Status priority (host takes max across cores):
      4 = dl range error, 3 = cc mismatch, 2 = invalid position/doc,
      1 = has long row, 0 = all short / normal.
    any_long is computed only when check_long != 0 (Tw > 512); for
    Tw <= 512 every row is short by definition.
    In-kernel boundary checks precede every GM access.
    """
    cid = pl.get_block_idx()
    ncores = pl.get_block_num()
    status_type = pl.TileType(
        shape=[1, LANES], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec,
        valid_shape=[1, 1],
    )
    status_g = pl.make_tile_group(type=status_type, addrs=[UB_VALIDATE_ERR],
                                  mutex_ids=[0], depth=1)
    with pl.section_vector():
        status = 0
        # Validate dl: 0 <= dl[i] <= 1048576 (priority 4)
        for d in pl.range(cid, num_docs, ncores):
            dl_val = pl.getval(doc_lengths, d)
            if dl_val < 0:
                status = 4
            if dl_val > 1048576:
                status = 4
        # Validate cc (priority 3): cc[0]==0, cc[i+1]==cc[i]+(dl[i]+3)//4, cc[-1]==tw
        if status < 3:
            if cid == 0:
                cc0 = pl.getval(cu_centers, 0)
                if cc0 != 0:
                    status = 3
            for d in pl.range(cid, num_docs, ncores):
                if status < 3:
                    cc_cur = pl.getval(cu_centers, d)
                    cc_next = pl.getval(cu_centers, d + 1)
                    dl_val = pl.getval(doc_lengths, d)
                    expected = cc_cur + (dl_val + 3) // 4
                    if cc_next != expected:
                        status = 3
            if cid == ncores - 1:
                if status < 3:
                    cc_last = pl.getval(cu_centers, num_docs)
                    if cc_last != tw:
                        status = 3
        # Validate positions and query_docs (priority 2)
        if status < 2:
            for row in pl.range(cid, tq, ncores):
                if status < 2:
                    pos = pl.getval(positions, row)
                    if pos != -1:
                        qd = pl.getval(query_docs, row)
                        qd_ok = 0
                        if qd >= 0:
                            if qd < num_docs:
                                qd_ok = 1
                        if qd_ok == 0:
                            status = 2
                        if qd_ok == 1:
                            if status < 2:
                                dl_val = pl.getval(doc_lengths, qd)
                                pos_ok = 0
                                if pos >= 0:
                                    if pos < dl_val:
                                        pos_ok = 1
                                if pos_ok == 0:
                                    status = 2
                                if check_long != 0:
                                    if status < 1:
                                        if pos_ok == 1:
                                            vis = (pos + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK
                                            if vis > TOPK:
                                                status = 1
        # Write per-core status (no race: each core writes its own slot)
        status_tile = status_g.next()
        _write_status(status_tile, status)
        pl.store(status_out, status_tile, [cid])


def _prep_meta(tensor):
    """Reuse contiguous INT64 metadata or normalize it on the input device."""
    if tensor.dtype == torch.int64 and tensor.is_contiguous():
        return tensor
    return tensor.to(torch.int64).contiguous()


def _check_dense_format(tensor, name):
    """Reject non-linear physical layouts (e.g. FRACTAL_NZ) before launch.

    torch.is_contiguous() also accepts logically contiguous FRACTAL_NZ,
    so the storage format is checked explicitly.  Dense formats NCHW (0),
    ND (2) and NCDHW (30) have linear strides that the kernel reads
    directly.  No caching — each call re-queries.
    """
    fmt = _get_npu_format(tensor)
    if fmt not in (0, 2, 30):
        raise ValueError(
            f"{name} requires NCHW/ND/NCDHW storage, got format {fmt}")


def _launch_width(limits, *, short_rows=None):
    """Compute width from a single stream snapshot. Only mixed work needs Cube."""
    if limits is None:
        raise ValueError("missing stream core limits")
    vector = limits.get("vector_core_num")
    if isinstance(vector, bool) or not isinstance(vector, int) or vector < 1:
        raise ValueError(f"invalid vector_core_num: {vector!r}")
    if short_rows is not None:
        return min(LAUNCH_WORKERS_VEC, vector, short_rows)
    cube = limits.get("cube_core_num")
    if isinstance(cube, bool) or not isinstance(cube, int) or cube < 1:
        raise ValueError(f"invalid cube_core_num: {cube!r}")
    width = min(LAUNCH_WORKERS, cube, vector // 2)
    if width < 1:
        raise ValueError(
            f"mixed path needs >= 2 vector cores, got {vector}")
    return width


def _validate_shapes_and_budget(index_q, index_k, positions, query_docs,
                                doc_lengths, cu_centers,
                                init_blocks, local_blocks):
    """Validate tensor shapes and forced-block budget.

    All four metadata tensors must be on the same NPU as index_q.
    Returns (tq, tw, num_docs).  Contiguity/INT64 preparation is done
    by the caller via _prep_meta on the original tensors.
    """
    q_shape = index_q.shape
    k_shape = index_k.shape
    if index_q.ndim != 3 or q_shape[1:] != (HEADS, DIM):
        raise ValueError("index_q must have shape [Tq, 16, 128]")
    if index_k.ndim != 3 or k_shape[1:] != (1, DIM):
        raise ValueError("index_k must have shape [Tw, 1, 128]")
    tq = int(q_shape[0])
    tw = int(k_shape[0])
    if doc_lengths.ndim != 1:
        raise ValueError(
            "document lengths must be in [0, 1048576] original tokens")
    num_docs = int(doc_lengths.shape[0])
    if cu_centers.ndim != 1 or cu_centers.shape[0] != num_docs + 1:
        raise ValueError(
            "provide compact center offsets without inter-document padding")
    if type(init_blocks) is not int or type(local_blocks) is not int:
        raise TypeError("forced-block counts must be integers")
    if not (0 <= init_blocks and 1 <= local_blocks
            and init_blocks + local_blocks <= TOPK):
        raise ValueError("invalid forced-block budget")
    if positions.shape != (tq,) or query_docs.shape != (tq,):
        raise ValueError("provide one position and document per query")
    return tq, tw, num_docs


def _validate_inputs(index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
                     init_blocks, local_blocks, use_fp16_score):
    """Check tensor placement, layouts and shapes before device dispatch."""
    if not isinstance(use_fp16_score, bool):
        raise TypeError("use_fp16_score must be a bool")
    if not isinstance(index_q, torch.Tensor) or not isinstance(index_k, torch.Tensor):
        raise TypeError("index_q and index_k must be torch tensors")
    if index_q.dtype != torch.bfloat16:
        raise TypeError("index_q must be bfloat16 (the device kernel reads BF16 dots)")
    if index_k.dtype != torch.bfloat16:
        raise TypeError("index_k must be bfloat16 (the device kernel reads BF16 dots)")
    device = index_q.device
    k_device = index_k.device
    if device.type != "npu" or k_device.type != "npu":
        raise ValueError("index_q and index_k must live on the NPU")
    if device != k_device:
        raise ValueError(
            "index_q and index_k must live on the same NPU device")
    if not index_q.is_contiguous() or not index_k.is_contiguous():
        raise ValueError("index_q and index_k must be contiguous")
    _check_dense_format(index_q, "index_q")
    _check_dense_format(index_k, "index_k")

    # Check all four metadata tensors before converting any of them.
    for name, tensor in (("positions", positions), ("query_docs", query_docs),
                         ("doc_lengths", doc_lengths), ("cu_centers", cu_centers)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch tensor")
        if tensor.dtype not in VALID_META_DTYPES:
            raise TypeError(f"{name} must have an integer dtype")
        if tensor.device != device:
            raise ValueError(
                f"{name} must be on the same NPU as index_q")
        _check_dense_format(tensor, name)

    return _validate_shapes_and_budget(
        index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
        init_blocks, local_blocks,
    )


def _prepare_metadata(positions, query_docs, doc_lengths, cu_centers, tq, num_docs):
    """Use the nonempty offsets as a placeholder for zero-length kernel inputs."""
    pos = _prep_meta(positions)
    docs = _prep_meta(query_docs)
    lengths = _prep_meta(doc_lengths)
    offsets = _prep_meta(cu_centers)
    return (pos if tq else offsets, docs if tq else offsets,
            lengths if num_docs else offsets, offsets)


def _check_metadata_status(status):
    """Report the highest-priority error returned by the Vector cores."""
    if status == 4:
        raise ValueError(
            "document lengths must be in [0, 1048576] original tokens")
    if status == 3:
        raise ValueError(
            "provide compact center offsets without inter-document padding")
    if status == 2:
        raise ValueError(
            "active query position must be inside its document")


def index_score_topk(index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
                     *, init_blocks=1, local_blocks=9, use_fp16_score=False):
    """Public host entry: validate, allocate on NPU, dispatch to kernel.

    All six tensors (index_q, index_k, positions, query_docs, doc_lengths,
    cu_centers) must be on the same NPU device.  Metadata tensors may have
    dtype int64/int32/int16/int8/uint8 and non-contiguous strides.
    All inputs must use ND, NCHW or NCDHW storage. Metadata is normalized
    to contiguous INT64 on the input device. use_fp16_score must be a bool.

    Dispatch paths:
      1. short_only  -> vector-only short kernel (no Cube, no K norm)
      2. slots==0    -> vector-only prefix+tail kernel (no Cube, no K norm)
      3. long        -> K-norm preprocessing + fused Cube+Vector kernel

    The entry decides slots==0 (init_blocks + local_blocks == TOPK);
    the device-side metadata_validate_kernel decides short vs long
    (status 1 = has long row). Only per-core status codes are read back
    for error reporting and path selection.

    The mixed kernel groups consecutive rows of the same document in
    input order. k_norm_preprocess_kernel writes one local K maximum
    per worker. The Vector stage reduces these maxima and caches the
    product of the global K bound and each scoring row's Q bound.

    Degenerate legal inputs: Tq == 0 validates metadata (including cc) then
    returns empty INT32 outputs on the device.  cu_centers is always at
    least [0] (length num_docs+1 >= 1) and is used as a read-only ABI
    placeholder for empty positions/query_docs/doc_lengths tensors, keeping
    the real tq/num_docs values in the kernel arguments to prevent
    out-of-bounds access.
    """
    tq, tw, num_docs = _validate_inputs(
        index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
        init_blocks, local_blocks, use_fp16_score,
    )
    device = index_q.device
    with (nullcontext() if torch.npu.current_device() == device.index
          else torch.npu.device(device)):
        pos_abi, qd_abi, dl_abi, cc_prep = _prepare_metadata(
            positions, query_docs, doc_lengths, cu_centers, tq, num_docs,
        )

        stream = torch.npu.current_stream(device)
        limits = torch.npu.get_stream_limit(stream)
        vector_width = _launch_width(limits, short_rows=max(tq, 1))

        # Launch metadata_validate_kernel with at least 1 core.
        status_out = index_q.new_empty((vector_width,), dtype=torch.int32)
        check_long = 0 if tw <= 512 else 1
        metadata_validate_kernel[stream, vector_width](
            pos_abi, qd_abi, dl_abi, cc_prep, status_out,
            tq, tw, num_docs, check_long)
        # Read only the per-core validation codes; highest error priority wins.
        status = int(status_out.item()) if vector_width == 1 else max(status_out.tolist())
        _check_metadata_status(status)
        short_only = (status != 1)

        block_ids = index_q.new_empty((tq, TOPK), dtype=torch.int32)
        counts = index_q.new_empty((tq,), dtype=torch.int32)

        if tq == 0:
            return block_ids, counts

        if short_only:
            index_score_topk_short_kernel[stream, vector_width](
                pos_abi, block_ids, counts, tq)
            return block_ids, counts

        if init_blocks + local_blocks == TOPK:
            index_score_topk_slots0_kernel[stream, vector_width](
                pos_abi, block_ids, counts, tq, init_blocks)
            return block_ids, counts

        group_count = _launch_width(limits)
        target = max(1, min(ROW_GROUP, (tq + group_count - 1) // group_count))

        if tw <= 0:
            raise ValueError(
                "long path requires a non-empty K tensor (tw > 0)")
        nworkers = min(2 * group_count, LAUNCH_WORKERS_VEC, tw)
        partial_max = index_k.new_empty((nworkers, LANES), dtype=torch.float32)
        k_norm_preprocess_kernel[stream, nworkers](index_k, partial_max, tw)
        args = (index_q, index_k, pos_abi, qd_abi, cc_prep,
                block_ids, counts,
                tq, target, num_docs, init_blocks, local_blocks,
                partial_max, nworkers)
        index_score_topk_kernel[stream, group_count, {"ScoreMode": 1 if use_fp16_score else 0}](*args)
        return block_ids, counts
