# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Request metadata, page addressing and snapshot layout."""

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf


# Page reads and physical record order for the six-query snapshot.
TILE_N = 512
LOGICAL_D = 128
PACKED_D = LOGICAL_D // 2
N1 = 32
HEADS_PER_GROUP = 4
SCALE_GROUP_SIZE = 32
SCALE_K = LOGICAL_D // SCALE_GROUP_SIZE
PA_CANDIDATE_BLOCK_SIZE = 8
PA_CANDIDATE_CAPACITY = 2048
BLOCKS_PER_TILE = TILE_N // PA_CANDIDATE_BLOCK_SIZE
ROWS_PER_STAGE = TILE_N // PA_CANDIDATE_BLOCK_SIZE
BLOCKS_PER_AIV = BLOCKS_PER_TILE // 2
KEY_BLOCK_BYTES = PA_CANDIDATE_BLOCK_SIZE * PACKED_D
SCALE_BLOCK_BYTES = PA_CANDIDATE_BLOCK_SIZE * SCALE_K
PACKED_BLOCK_BYTES = KEY_BLOCK_BYTES + SCALE_BLOCK_BYTES
STAGE_DEPTH = 4
BUF_DEPTH = 2
STAGE_MASK = STAGE_DEPTH - 1
BUF_MASK = BUF_DEPTH - 1
MAX_TOKENS = PA_CANDIDATE_CAPACITY * PA_CANDIDATE_BLOCK_SIZE
HALF_TOKENS = TILE_N // 2
PA_TABLE_CACHE_ENTRIES = 1024
EV_K_READY = 0
EV_RING_FREE = EV_K_READY + STAGE_DEPTH
SY_V_TO_MTE3 = 0
SY_MTE2_TO_V = 1
SY_V_TO_S = 2
SY_V_TO_MTE2 = 4


def _record_load(dst, src, offsets, stream):
    """Read K records into ``dst``.

    ``stream`` is a Python constant. When it is true the reads do not allocate in L2. That is
    for the case where the candidates are a small subset of a request's blocks: the records
    are read about once in the whole call, and allocating them only pushes the staging ring
    out of L2.
    """
    if stream:
        pl.load(dst, src, offsets, l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    else:
        pl.load(dst, src, offsets)


def _pair_load(slot, phys_tile, idx, key_ptr, pair_min, packed32, stream=False):
    if packed32:
        packed = pl.getval(phys_tile, idx)
        a0 = packed & 4294967295
        a1 = packed >> 32 & 4294967295
    else:
        a0 = pl.getval(phys_tile, idx)
        a1 = pl.getval(phys_tile, idx + 1)
    gap = a1 - a0
    if pair_min == 0:
        one0 = pl.make_tensor(pl.addptr(key_ptr, a0), [1, PACKED_BLOCK_BYTES], [PACKED_BLOCK_BYTES, 1])
        _record_load(slot[0:1, 0:PACKED_BLOCK_BYTES], one0, [0, 0], stream)
        one1 = pl.make_tensor(pl.addptr(key_ptr, a1), [1, PACKED_BLOCK_BYTES], [PACKED_BLOCK_BYTES, 1])
        _record_load(slot[1:2, 0:PACKED_BLOCK_BYTES], one1, [0, 0], stream)
    else:
        # Aliases use the aligned pair base in both lanes. The clamp selects
        # the second record in that group. The pair sort
        # puts the smaller address in lane 0, so the clamp never moves a valid
        # gap; it only keeps the strided descriptor from overlapping. Issuing
        # the pair unconditionally removes one data-dependent scalar branch
        # per pair from the DMA issue stream.
        gap = pl.max(gap, pair_min)
        view = pl.make_tensor(pl.addptr(key_ptr, a0), [2, PACKED_BLOCK_BYTES], [gap, 1])
        _record_load(slot, view, [0, 0], stream)


def _gather_pa(pair, phys_tile, key_ptr, base_idx, slot_base, pair_min, packed32=False, stream=False):
    h = base_idx >> 1 if packed32 else base_idx
    step = 1 if packed32 else 2
    _pair_load(pair[slot_base + 0], phys_tile, h + 0 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 1], phys_tile, h + 1 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 2], phys_tile, h + 2 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 3], phys_tile, h + 3 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 4], phys_tile, h + 4 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 5], phys_tile, h + 5 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 6], phys_tile, h + 6 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 7], phys_tile, h + 7 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 8], phys_tile, h + 8 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 9], phys_tile, h + 9 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 10], phys_tile, h + 10 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 11], phys_tile, h + 11 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 12], phys_tile, h + 12 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 13], phys_tile, h + 13 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 14], phys_tile, h + 14 * step, key_ptr, pair_min, packed32, stream)
    _pair_load(pair[slot_base + 15], phys_tile, h + 15 * step, key_ptr, pair_min, packed32, stream)


def snapshot_bytes(total_q):
    """Byte offset of the metadata following the K and scale planes."""
    return int(total_q) * PA_CANDIDATE_CAPACITY * PACKED_BLOCK_BYTES


PAGE_PARAMS = tuple(
    ((n.bit_length() - 1 if n and (not n & n - 1) else (1 << 32) // n + 1) if n else 0 for n in range(129))
)
_RING_IDS = [31, 30]
MX_PHYS = 26
_RING_ADDRS = [slot * 17408 for slot in range(BUF_DEPTH)]
_PAIR_ADDRS = [slot * 17408 + pair * 1088 for slot in range(BUF_DEPTH) for pair in range(BLOCKS_PER_AIV // 2)]


@pl.vector_function
def _prepare_addresses32_pow2_vf(
    phys_tile,
    cand_tile,
    table_tile,
    valid_blocks: pl.DT_INT64,
    stride_lo: pl.DT_INT64,
    stride_hi: pl.DT_INT64,
    tile_end: pl.DT_INT64,
    sub_base: pl.DT_INT64,
    blocks_per_page: pl.DT_INT64,
    page_param: pl.DT_INT64,
):
    preg32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    lane = vf.arange(0, dtype=pl.DT_UINT32)
    mask31 = vf.full(BLOCKS_PER_AIV - 1, preg32, dtype=pl.DT_UINT32)
    in_half = vf.and_(lane, mask31, preg32)
    hi = vf.shift_right(lane, 5, preg32)
    next_tile = vf.muls(hi, BLOCKS_PER_TILE, preg32)
    position_offsets = vf.add(in_half, next_tile, preg32)
    stride_lo_reg = vf.full(stride_lo, preg32, dtype=pl.DT_UINT32)
    even_mask = vf.full(4294967294, preg32, dtype=pl.DT_UINT32)
    even_lane = vf.and_(lane, even_mask, preg32)
    odd_lane = vf.adds(even_lane, 1, preg32)
    one32 = vf.full(1, preg32, dtype=pl.DT_UINT32)
    zero32 = vf.full(0, preg32, dtype=pl.DT_UINT32)
    page = vf.full(0, preg32, dtype=pl.DT_UINT32)
    within = vf.full(0, preg32, dtype=pl.DT_UINT32)
    for chunk in pl.range(0, tile_end, 2):
        base = chunk * BLOCKS_PER_TILE + sub_base
        logical = vf.adds(position_offsets, base, preg32)
        safe = vf.mins(logical, valid_blocks - 1, preg32)
        cand = vf.gather(cand_tile, safe, preg32)
        cand = vf.maxs(cand, 0, preg32)
        cand_u = vf.bit_cast(cand, dtype=pl.DT_UINT32)
        page_mask_reg = vf.full(blocks_per_page - 1, preg32, dtype=pl.DT_UINT32)
        page = vf.shift_right(cand_u, page_param, preg32)
        within = vf.and_(cand_u, page_mask_reg, preg32)
        phys_page = vf.gather(table_tile, page, preg32)
        phys_u = vf.bit_cast(phys_page, dtype=pl.DT_UINT32)
        addr = vf.mul(phys_u, stride_lo_reg, preg32)
        byte_off = vf.muls(within, PACKED_BLOCK_BYTES, preg32)
        addr = vf.add(addr, byte_off, preg32)
        even_addr = vf.gather(addr, even_lane)
        odd_addr = vf.gather(addr, odd_lane)
        gt = vf.gt(even_addr, odd_addr, preg32)
        swap = vf.select(one32, zero32, gt)
        permutation = vf.xor(lane, swap, preg32)
        addr = vf.gather(addr, permutation)
        # Aliased pages and padding can make a DMA pair address the same record.
        # Fetch its aligned two-record group within the physical page, then
        # select the original lane twice in the score and cached K mappings.
        same = vf.eq(even_addr, odd_addr, preg32)
        parity = vf.and_(within, one32, preg32)
        first_addr = vf.sub(even_addr, vf.muls(parity, PACKED_BLOCK_BYTES, preg32), preg32)
        addr = vf.select(first_addr, addr, same)
        addr_i = vf.bit_cast(addr, dtype=pl.DT_INT32)
        store_mask = vf.update_mask((tile_end - chunk) * BLOCKS_PER_AIV, dtype=pl.DT_UINT32)
        vf.store_align(phys_tile + chunk * BLOCKS_PER_AIV, addr_i, store_mask)
    vf.mem_bar()


# Request-level union construction and four-slot QK pipeline.


@pl.vector_function
def _reduce_heads_norelu_vf(
    qk_tile,
    w_bf16_tile,
    key_tile,
    key_off: pl.DT_INT64,
    q_base: pl.DT_INT64,
):
    # FixPipe `NormalRelu` already zeroed negatives in FP32 before the
    # BF16 cast, so the per-head `vf.maxs(..., 0.0, ...)` clamps are redundant.
    # `q_base` selects the 32-head row block of a [64, 256] BF16 tile
    # (0 for query qi rows 0..31, 32*HALF_TOKENS=8192 for query qi+1 rows 32..63),
    # so a single M=64 tile reduces either query with ZERO extra UB copies.
    preg16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    preg_u16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    acc0 = vf.full(0.0, preg16, dtype=pl.DT_BF16)
    acc1 = vf.full(0.0, preg16, dtype=pl.DT_BF16)
    for g in pl.range(0, N1 // HEADS_PER_GROUP):
        h = g * HEADS_PER_GROUP
        w0 = vf.load_align(w_bf16_tile, h, dist=pl.LoadDist.BRC_B16)
        qa0 = vf.load_align(qk_tile, q_base + h * HALF_TOKENS)
        qa1 = vf.load_align(qk_tile, q_base + h * HALF_TOKENS + 128)
        acc0 = vf.mul_add_dst(qa0, w0, preg16)
        acc1 = vf.mul_add_dst(qa1, w0, preg16)
        w1 = vf.load_align(w_bf16_tile, h + 1, dist=pl.LoadDist.BRC_B16)
        qb0 = vf.load_align(qk_tile, q_base + (h + 1) * HALF_TOKENS)
        qb1 = vf.load_align(qk_tile, q_base + (h + 1) * HALF_TOKENS + 128)
        acc0 = vf.mul_add_dst(qb0, w1, preg16)
        acc1 = vf.mul_add_dst(qb1, w1, preg16)
        w2 = vf.load_align(w_bf16_tile, h + 2, dist=pl.LoadDist.BRC_B16)
        qc0 = vf.load_align(qk_tile, q_base + (h + 2) * HALF_TOKENS)
        qc1 = vf.load_align(qk_tile, q_base + (h + 2) * HALF_TOKENS + 128)
        acc0 = vf.mul_add_dst(qc0, w2, preg16)
        acc1 = vf.mul_add_dst(qc1, w2, preg16)
        w3 = vf.load_align(w_bf16_tile, h + 3, dist=pl.LoadDist.BRC_B16)
        qd0 = vf.load_align(qk_tile, q_base + (h + 3) * HALF_TOKENS)
        qd1 = vf.load_align(qk_tile, q_base + (h + 3) * HALF_TOKENS + 128)
        acc0 = vf.mul_add_dst(qd0, w3, preg16)
        acc1 = vf.mul_add_dst(qd1, w3, preg16)
    vf.store_align(key_tile + key_off, vf.bit_cast(acc0, dtype=pl.DT_UINT16), preg_u16)
    vf.store_align(key_tile + key_off + 128, vf.bit_cast(acc1, dtype=pl.DT_UINT16), preg_u16)
    vf.mem_bar()


@pl.vector_function
def _reduce_both_rows(qk_tile, weight_a, weight_b, output_a, output_b):
    preg16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    preg_u16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    v0 = vf.full(0.0, preg16, dtype=pl.DT_BF16)
    v1 = vf.full(0.0, preg16, dtype=pl.DT_BF16)
    v2 = vf.full(0.0, preg16, dtype=pl.DT_BF16)
    v3 = vf.full(0.0, preg16, dtype=pl.DT_BF16)
    for g in pl.range(8):
        h = g * 4
        wa0 = vf.load_align(weight_a, h + 0, dist=pl.LoadDist.BRC_B16)
        wb0 = vf.load_align(weight_b, h + 0, dist=pl.LoadDist.BRC_B16)

        v0 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 0) * HALF_TOKENS + 0), wa0, preg16)
        v1 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 0) * HALF_TOKENS + 128), wa0, preg16)
        v2 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 0) * HALF_TOKENS + 8192), wb0, preg16)
        v3 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 0) * HALF_TOKENS + 8320), wb0, preg16)
        wa1 = vf.load_align(weight_a, h + 1, dist=pl.LoadDist.BRC_B16)
        wb1 = vf.load_align(weight_b, h + 1, dist=pl.LoadDist.BRC_B16)

        v0 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 1) * HALF_TOKENS + 0), wa1, preg16)
        v1 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 1) * HALF_TOKENS + 128), wa1, preg16)
        v2 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 1) * HALF_TOKENS + 8192), wb1, preg16)
        v3 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 1) * HALF_TOKENS + 8320), wb1, preg16)
        wa2 = vf.load_align(weight_a, h + 2, dist=pl.LoadDist.BRC_B16)
        wb2 = vf.load_align(weight_b, h + 2, dist=pl.LoadDist.BRC_B16)

        v0 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 2) * HALF_TOKENS + 0), wa2, preg16)
        v1 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 2) * HALF_TOKENS + 128), wa2, preg16)
        v2 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 2) * HALF_TOKENS + 8192), wb2, preg16)
        v3 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 2) * HALF_TOKENS + 8320), wb2, preg16)
        wa3 = vf.load_align(weight_a, h + 3, dist=pl.LoadDist.BRC_B16)
        wb3 = vf.load_align(weight_b, h + 3, dist=pl.LoadDist.BRC_B16)

        v0 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 3) * HALF_TOKENS + 0), wa3, preg16)
        v1 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 3) * HALF_TOKENS + 128), wa3, preg16)
        v2 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 3) * HALF_TOKENS + 8192), wb3, preg16)
        v3 = vf.mul_add_dst(vf.load_align(qk_tile, (h + 3) * HALF_TOKENS + 8320), wb3, preg16)
    vf.store_align(output_a + 0, vf.bit_cast(v0, dtype=pl.DT_UINT16), preg_u16)
    vf.store_align(output_a + 128, vf.bit_cast(v1, dtype=pl.DT_UINT16), preg_u16)
    vf.store_align(output_b + 0, vf.bit_cast(v2, dtype=pl.DT_UINT16), preg_u16)
    vf.store_align(output_b + 128, vf.bit_cast(v3, dtype=pl.DT_UINT16), preg_u16)
    vf.mem_bar()


UNION_MAX_S = 8
UNION_MAX_BLOCKS = 16384
UNION_MAX_TILES = UNION_MAX_BLOCKS // BLOCKS_PER_TILE  # 256
UNION_ROW_TILES = 128  # Row stride in 512-token panels
UNION_CHUNK_TILES = 32  # 32 tiles = 2048 blocks = 16384 tokens (fits the physical address buffer)
UNION_CHUNK_BLOCKS = UNION_CHUNK_TILES * BLOCKS_PER_TILE  # 2048


def _align512(v: int) -> int:
    return (v + 511) // 512 * 512


U_QK_DEPTH = 4
U_QK_MASK = U_QK_DEPTH - 1
U_EV_QK_READY = 8  # 8, 9, 10, 11
U_EV_QK_FREE = 12  # 12, 13, 14, 15


def _u_phase4a_layout() -> dict:
    off = {}
    cursor = [0]

    def alloc(name, nbytes, align=512):
        cursor[0] = (cursor[0] + align - 1) // align * align
        off[name] = cursor[0]
        cursor[0] += nbytes

    slot_bytes = BLOCKS_PER_AIV * PACKED_BLOCK_BYTES
    alloc("ring", BUF_DEPTH * slot_bytes)
    # qk slots are a 2-query [64, 256] BF16 tile (rows 0..31 = query qi,
    # rows 32..63 = query qi+1) so one MMA/pair covers two queries.
    alloc("qk", U_QK_DEPTH * 64 * HALF_TOKENS * 2)
    alloc("kscratch", 2 * HALF_TOKENS * 2)
    alloc("cand", PA_CANDIDATE_CAPACITY * 4)
    alloc("u_blk", UNION_CHUNK_BLOCKS * 2)
    # Align to the shared fallback tile boundary for the mutex allocator.
    alloc("phys", PA_CANDIDATE_CAPACITY * 4, align=16384)
    alloc("table", PA_TABLE_CACHE_ENTRIES * 4)
    alloc("w_bf16", UNION_MAX_S * 256)
    off["_total"] = cursor[0]
    return off


_U_LAYOUT = _u_phase4a_layout()


def union_meta_bytes(batch: int) -> int:
    """Combined size of the four aligned arrays before the row mapping."""
    b = max(1, int(batch))
    blk_off = 0
    mask_off = blk_off + _align512(b * UNION_MAX_BLOCKS * 2)
    tqmask_off = mask_off + _align512(b * UNION_MAX_BLOCKS * 2)
    len_off = tqmask_off + _align512(b * UNION_MAX_TILES * 2)
    return len_off + _align512(b * 64 * 4)


def union_workspace_layout(batch: int, total_q: int):
    """Return byte offsets and total size for the request score workspace."""
    b = max(1, int(batch))
    tq = max(1, int(total_q))
    cur = 0
    blk_off = cur
    cur += _align512(b * UNION_MAX_BLOCKS * 2)
    mask_off = cur
    cur += _align512(b * UNION_MAX_BLOCKS * 2)
    tqmask_off = cur
    cur += _align512(b * UNION_MAX_TILES * 2)
    len_off = cur
    cur += _align512(b * 64 * 4)
    key_off = cur
    cur += _align512(tq * UNION_ROW_TILES * 2 * HALF_TOKENS * 2)
    return dict(
        blk_off=blk_off, mask_off=mask_off, tqmask_off=tqmask_off, len_off=len_off, key_off=key_off,
        total_bytes=cur,
    )


@pl.vector_function
def _union_zero_u16_vf(buf, chunks: pl.DT_INT64):
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    z = vf.full(0, p16, dtype=pl.DT_UINT16)
    for c in pl.range(0, chunks):
        vf.store_align(buf + c * 128, z, p16)
    vf.mem_bar()


@pl.vector_function
def _union_mark_and_cache_vf(
    mask_u16,
    cand_cache_u16,
    cand_i32,
    n_blocks: pl.DT_INT64,
    max_blocks: pl.DT_INT64,
    base: pl.DT_INT64,
    bit_val: pl.DT_INT64,
):
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    p16 = vf.update_mask(64, dtype=pl.DT_UINT16)
    n_v = vf.full(n_blocks, p32, dtype=pl.DT_UINT32)
    max_v = vf.full(max_blocks, p32, dtype=pl.DT_INT32)
    z32 = vf.full(0, p32, dtype=pl.DT_UINT32)
    zi32 = vf.full(0, p32, dtype=pl.DT_INT32)
    one32 = vf.full(1, p32, dtype=pl.DT_UINT32)
    z16 = vf.full(0, p16, dtype=pl.DT_UINT16)
    bit16 = vf.full(bit_val, p16, dtype=pl.DT_UINT16)
    for c in pl.range(0, (n_blocks + 63) // 64):
        lane = vf.arange(c * 64, dtype=pl.DT_UINT32)
        inb = vf.lt(lane, n_v, p32)
        raw = vf.load_align(cand_i32, base + c * 64)
        valid0 = vf.ge(raw, zi32, inb)
        valid = vf.lt(raw, max_v, valid0)
        raw_u = vf.bit_cast(raw, dtype=pl.DT_UINT32)
        idx32 = vf.select(raw_u, z32, valid)
        idx16 = vf.pack(idx32, dtype=pl.DT_UINT16)
        vf.store_align(cand_cache_u16 + c * 64, idx16, p16)
        v_u32 = vf.select(one32, z32, valid)
        v_u16 = vf.pack(v_u32, dtype=pl.DT_UINT16)
        v_m16 = vf.gt(v_u16, z16, p16)
        old = vf.gather(mask_u16, idx16, p16)
        add_b = vf.select(bit16, z16, v_m16)
        new = vf.or_(old, add_b, p16)
        vf.scatter(mask_u16, new, idx16, p16)
    vf.mem_bar()


@pl.vector_function
def _union_extract_private_vf(
    out_blk_u16,
    out_mask_u16,
    out_cnt_i32,
    mask_u16,
    cand_cache_u16,
    n_blocks: pl.DT_INT64,
    qbit: pl.DT_INT64,
):
    """Extract private blocks for query qi by scanning only its 2048 cached candidates (16 iters!)."""
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    z16 = vf.full(0, p16, dtype=pl.DT_UINT16)
    one16 = vf.full(1, p16, dtype=pl.DT_UINT16)
    qbit16 = vf.full(qbit, p16, dtype=pl.DT_UINT16)
    nb16 = vf.full(n_blocks, p16, dtype=pl.DT_UINT16)
    cnt_acc = vf.full(0, p32, dtype=pl.DT_UINT32)
    vf.clear_spr()
    ar0 = vf.unalign_reg_for_store()
    for c in pl.range(0, (n_blocks + 127) // 128):
        lane = vf.arange(c * 128, dtype=pl.DT_UINT16)
        inb = vf.lt(lane, nb16, p16)
        blk = vf.load_align(cand_cache_u16, c * 128)
        m = vf.gather(mask_u16, vf.select(blk, z16, inb), p16)
        hit = vf.eq(m, qbit16, inb)
        sqz_b = vf.squeeze(blk, hit, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(out_blk_u16, sqz_b, ar0)
        h16 = vf.select(one16, z16, hit)
        cnt_acc = vf.add(cnt_acc, vf.unpack(h16, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32), p32)
        cnt_acc = vf.add(cnt_acc, vf.unpack(h16, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32), p32)
        vf.store_align(out_mask_u16 + c * 128, qbit16, p16)
    vf.squeeze_store_unalign_post(out_blk_u16, ar0)
    red = vf.reduce_sum(cnt_acc, p32)
    vf.store_align(out_cnt_i32, red, p32)
    vf.mem_bar()


@pl.vector_function
def _union_collect_shared_vf(
    sh_all_blk_u16,
    out_cnt_i32,
    mask_u16,
    chunks: pl.DT_INT64,
    lo_mask: pl.DT_INT64,
    hi_mask: pl.DT_INT64,
):
    """Single-scan (chunks iters) collector for all shared (popcount >= 2) blocks.

    Writes the sorted block IDs of every shared block into sh_all_blk_u16 and, at the
    same time, the four bucket totals:
      out_cnt_i32 +   0 -> sh_total   (popcount >= 2)
      out_cnt_i32 +  64 -> priv_total (popcount == 1)
      out_cnt_i32 + 128 -> lo_total   (shared, confined to the low half)
      out_cnt_i32 + 192 -> hi_total   (shared, confined to the high half)
    lo_total / hi_total fall out to 0 when lo_mask / hi_mask are 0 (s_len < 4).
    """
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    z16 = vf.full(0, p16, dtype=pl.DT_UINT16)
    one16 = vf.full(1, p16, dtype=pl.DT_UINT16)
    lo16 = vf.full(lo_mask, p16, dtype=pl.DT_UINT16)
    hi16 = vf.full(hi_mask, p16, dtype=pl.DT_UINT16)
    sh_acc = vf.full(0, p32, dtype=pl.DT_UINT32)
    priv_acc = vf.full(0, p32, dtype=pl.DT_UINT32)
    lo_acc = vf.full(0, p32, dtype=pl.DT_UINT32)
    hi_acc = vf.full(0, p32, dtype=pl.DT_UINT32)
    vf.clear_spr()
    ar0 = vf.unalign_reg_for_store()
    for c in pl.range(0, chunks):
        m = vf.load_align(mask_u16, c * 128)
        sh_m = vf.and_(m, vf.sub(m, one16, p16), p16)
        shared_mask = vf.gt(sh_m, z16, p16)
        nz = vf.gt(m, z16, p16)
        is_pr = vf.eq(sh_m, z16, nz)
        pos = vf.arange(c * 128, dtype=pl.DT_UINT16)
        sqz_p = vf.squeeze(pos, shared_mask, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(sh_all_blk_u16, sqz_p, ar0)
        sh16 = vf.select(one16, z16, shared_mask)
        sh_acc = vf.add(sh_acc, vf.unpack(sh16, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32), p32)
        sh_acc = vf.add(sh_acc, vf.unpack(sh16, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32), p32)
        pr16 = vf.select(one16, z16, is_pr)
        priv_acc = vf.add(priv_acc, vf.unpack(pr16, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32), p32)
        priv_acc = vf.add(priv_acc, vf.unpack(pr16, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32), p32)
        lo_nz = vf.gt(vf.and_(m, lo16, p16), z16, p16)
        hi_nz = vf.gt(vf.and_(m, hi16, p16), z16, p16)
        hi_eq0 = vf.eq(vf.and_(m, hi16, p16), z16, p16)
        lo_eq0 = vf.eq(vf.and_(m, lo16, p16), z16, p16)
        lo_sel = vf.and_(vf.and_(shared_mask, lo_nz, p16), hi_eq0, p16)
        hi_sel = vf.and_(vf.and_(shared_mask, hi_nz, p16), lo_eq0, p16)
        lo16c = vf.select(one16, z16, lo_sel)
        hi16c = vf.select(one16, z16, hi_sel)
        lo_acc = vf.add(lo_acc, vf.unpack(lo16c, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32), p32)
        lo_acc = vf.add(lo_acc, vf.unpack(lo16c, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32), p32)
        hi_acc = vf.add(hi_acc, vf.unpack(hi16c, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32), p32)
        hi_acc = vf.add(hi_acc, vf.unpack(hi16c, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32), p32)
    vf.squeeze_store_unalign_post(sh_all_blk_u16, ar0)
    vf.store_align(out_cnt_i32, vf.reduce_sum(sh_acc, p32), p32)
    vf.store_align(out_cnt_i32 + 64, vf.reduce_sum(priv_acc, p32), p32)
    vf.store_align(out_cnt_i32 + 128, vf.reduce_sum(lo_acc, p32), p32)
    vf.store_align(out_cnt_i32 + 192, vf.reduce_sum(hi_acc, p32), p32)
    vf.mem_bar()


@pl.vector_function
def _union_gather_masks_vf(
    out_mask_u16,
    mask_u16,
    blk_u16,
    n_elems: pl.DT_INT64,
):
    """Gather mask_u16 at the compact block IDs in blk_u16[0..n_elems) -> out_mask_u16."""
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    for c in pl.range(0, (n_elems + 127) // 128):
        b = vf.load_align(blk_u16, c * 128)
        live = vf.update_mask(n_elems - c * 128, dtype=pl.DT_UINT16)
        m = vf.gather(mask_u16, b, live)
        vf.store_align(out_mask_u16 + c * 128, m, p16)
    vf.mem_bar()


@pl.vector_function
def _union_filter_shared_vf(
    out_blk_u16,
    out_cnt_i32,
    sh_all_blk_u16,
    mask_u16,
    sh_total: pl.DT_INT64,
    mode: pl.DT_INT64,
    lo_mask: pl.DT_INT64,
    hi_mask: pl.DT_INT64,
):
    """Scan ONLY the sh_total shared IDs and compact one half-defined bucket.

      mode == 0: both-halves  ((m & lo) > 0 and (m & hi) > 0)
      mode == 2: lo-only      ((m & hi) == 0)
      mode == 3: hi-only      ((m & lo) == 0)
    Emits sorted block IDs to out_blk_u16 and the count to out_cnt_i32[0].
    Requires sh_total > 0 and lo_mask/hi_mask both non-zero (mode 0/2/3).
    """
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    z16 = vf.full(0, p16, dtype=pl.DT_UINT16)
    one16 = vf.full(1, p16, dtype=pl.DT_UINT16)
    lo16 = vf.full(lo_mask, p16, dtype=pl.DT_UINT16)
    hi16 = vf.full(hi_mask, p16, dtype=pl.DT_UINT16)
    sh_tot16 = vf.full(sh_total, p16, dtype=pl.DT_UINT16)
    cnt_acc = vf.full(0, p32, dtype=pl.DT_UINT32)
    vf.clear_spr()
    ar0 = vf.unalign_reg_for_store()
    for c in pl.range(0, (sh_total + 127) // 128):
        lane = vf.arange(c * 128, dtype=pl.DT_UINT16)
        inb = vf.lt(lane, sh_tot16, p16)
        blk = vf.load_align(sh_all_blk_u16, c * 128)
        m = vf.gather(mask_u16, vf.select(blk, z16, inb), p16)
        if mode == 0:
            lo_nz = vf.gt(vf.and_(m, lo16, p16), z16, p16)
            hi_nz = vf.gt(vf.and_(m, hi16, p16), z16, p16)
            hit = vf.and_(vf.and_(lo_nz, hi_nz, p16), inb, p16)
        elif mode == 2:
            hi_eq0 = vf.eq(vf.and_(m, hi16, p16), z16, p16)
            hit = vf.and_(hi_eq0, inb, p16)
        else:
            lo_eq0 = vf.eq(vf.and_(m, lo16, p16), z16, p16)
            hit = vf.and_(lo_eq0, inb, p16)
        sqz_b = vf.squeeze(blk, hit, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(out_blk_u16, sqz_b, ar0)
        h16 = vf.select(one16, z16, hit)
        cnt_acc = vf.add(cnt_acc, vf.unpack(h16, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32), p32)
        cnt_acc = vf.add(cnt_acc, vf.unpack(h16, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32), p32)
    vf.squeeze_store_unalign_post(out_blk_u16, ar0)
    red = vf.reduce_sum(cnt_acc, p32)
    vf.store_align(out_cnt_i32, red, p32)
    vf.mem_bar()


@pl.vector_function
def _union_pad_tail_vf(
    out_blk_u16,
    out_mask_u16,
    u_len: pl.DT_INT64,
    padded_len: pl.DT_INT64,
):
    """Zero mask & clamp blk for padded tail [u_len, padded_len)."""
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    z16 = vf.full(0, p16, dtype=pl.DT_UINT16)
    ulen16 = vf.full(u_len, p16, dtype=pl.DT_UINT16)
    first_blk = vf.load_align(out_blk_u16, 0, dist=pl.LoadDist.BRC_B16, dtype=pl.DT_UINT16)
    start_c = u_len // 128
    end_c = (padded_len + 127) // 128
    for c in pl.range(start_c, end_c):
        lane = vf.arange(c * 128, dtype=pl.DT_UINT16)
        valid = vf.lt(lane, ulen16, p16)
        b = vf.load_align(out_blk_u16, c * 128)
        m = vf.load_align(out_mask_u16, c * 128)
        vf.store_align(out_blk_u16 + c * 128, vf.select(b, first_blk, valid), p16)
        vf.store_align(out_mask_u16 + c * 128, vf.select(m, z16, valid), p16)
    vf.mem_bar()


@pl.vector_function
def _union_u16_to_i32_vf(dst_i32, src_u16, n_elems: pl.DT_INT64):
    """Unpack uint16 union block IDs [0..n_elems) into int32 for _prepare_addresses."""
    p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    for c in pl.range(0, (n_elems + 127) // 128):
        raw = vf.load_align(src_u16, c * 128)
        lo = vf.bit_cast(vf.unpack(raw, part=pl.PackPart.LOWER, dtype=pl.DT_UINT32), dtype=pl.DT_INT32)
        hi = vf.bit_cast(vf.unpack(raw, part=pl.PackPart.UPPER, dtype=pl.DT_UINT32), dtype=pl.DT_INT32)
        vf.store_align(dst_i32 + c * 128, lo, p32)
        vf.store_align(dst_i32 + c * 128 + 64, hi, p32)
    vf.mem_bar()


def _publish_bucket(ids, masks, blocks, members, request, offset, length):
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0)
    pl.set_validshape(ids, [1, length])
    pl.set_validshape(masks, [1, length])
    pl.store(blocks, ids, [request, offset])
    pl.store(members, masks, [request, offset])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=0)


def _filter_shared_bucket(mode, sh_total, lo_mask, hi_mask, sh_all_ub, ob_ub, cnt_buf, mask_ub, om_ub, output):
    tiles = 0
    _union_filter_shared_vf(ob_ub, cnt_buf, sh_all_ub, mask_ub, sh_total, mode, lo_mask, hi_mask)
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=0)
    length = pl.getval(cnt_buf, 0)
    if length > 0:
        _union_gather_masks_vf(om_ub, mask_ub, ob_ub, length)
        tiles = (length + BLOCKS_PER_TILE - 1) // BLOCKS_PER_TILE
        padded = tiles * BLOCKS_PER_TILE
        if padded > length:
            _union_pad_tail_vf(ob_ub, om_ub, length, padded)
        _publish_bucket(ob_ub, om_ub, output.ids, output.masks, output.request, output.offset, padded)

    return tiles


def _store_private_members(pr_len, ob_ub, om_ub, tq_ub, qbit, u_blk_gm, u_mask_gm, b, cur_tiles, cur_blocks):
    pr_tiles = (pr_len + BLOCKS_PER_TILE - 1) // BLOCKS_PER_TILE
    pr_pad = pr_tiles * BLOCKS_PER_TILE
    if pr_pad > pr_len:
        _union_pad_tail_vf(ob_ub, om_ub, pr_len, pr_pad)
    for dt in pl.range(0, pr_tiles):
        pl.setval(tq_ub, cur_tiles + dt, qbit)
    _publish_bucket(ob_ub, om_ub, u_blk_gm, u_mask_gm, b, cur_blocks, pr_pad)
    cur_tiles = cur_tiles + pr_tiles
    cur_blocks = cur_blocks + pr_pad
    return pr_tiles, cur_tiles, cur_blocks


def _extract_private_members(buffers, records, cur_tiles, cur_blocks):
    nb_q = pl.getval(buffers.nb_cache, buffers.qi)
    pr_tiles = 0
    pr_start = cur_tiles
    if nb_q > 0:
        qbit = 1 << buffers.qi
        _union_extract_private_vf(
            buffers.ob_ub, buffers.om_ub, buffers.cnt_buf, buffers.mask_ub, records.cand_cache[buffers.qi], nb_q, qbit
        )
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=0)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=0)
        pr_len = pl.getval(buffers.cnt_buf, 0)
        if pr_len > 0:
            pr_tiles, cur_tiles, cur_blocks = _store_private_members(
                pr_len, buffers.ob_ub, buffers.om_ub, buffers.tq_ub, qbit, records.u_blk_gm, records.u_mask_gm,
                buffers.b, cur_tiles, cur_blocks,
            )
    pl.setval(buffers.oc_ub, 4 + 2 * buffers.qi, pr_start)
    pl.setval(buffers.oc_ub, 5 + 2 * buffers.qi, pr_tiles)
    return cur_tiles, cur_blocks


def _private_buckets(buffers, s_len, records, cur_tiles, cur_blocks):
    # Initialize per-query private bucket metadata in oc_ub[4 + 2*qi ..]
    for qi in pl.range(0, UNION_MAX_S):
        pl.setval(buffers.oc_ub, 4 + 2 * qi, cur_tiles)
        pl.setval(buffers.oc_ub, 5 + 2 * qi, 0)
    # Buckets 3..3+S-1: private blocks per query via 16-iter cached cand_cache gather!
    if buffers.priv_total > 0:
        for qi in pl.range(0, s_len):
            cur_tiles, cur_blocks = _extract_private_members(
                pl.make_tuple(
                    nb_cache=buffers.nb_cache, qi=qi, ob_ub=buffers.ob_ub, om_ub=buffers.om_ub,
                    cnt_buf=buffers.cnt_buf, mask_ub=buffers.mask_ub, tq_ub=buffers.tq_ub, b=buffers.b,
                    oc_ub=buffers.oc_ub,
                ),
                records,
                cur_tiles,
                cur_blocks,
            )
    return cur_tiles, cur_blocks


def _shared_buckets(buffers, panel, records, cur_tiles, cur_blocks):
    b0_tiles = 0
    lo_tiles = 0
    hi_tiles = 0
    if buffers.sh_total > 0:
        if panel.lo_total == 0 and panel.hi_total == 0:
            # Every shared block spans both halves (or s_len < 4): Bucket 0 is
            # exactly sh_all_ub, so no extra filter scan is needed.
            _union_gather_masks_vf(buffers.om_ub, buffers.mask_ub, buffers.sh_all_ub, buffers.sh_total)
            b0_tiles = (buffers.sh_total + BLOCKS_PER_TILE - 1) // BLOCKS_PER_TILE
            b0_pad = b0_tiles * BLOCKS_PER_TILE
            if b0_pad > buffers.sh_total:
                _union_pad_tail_vf(buffers.sh_all_ub, buffers.om_ub, buffers.sh_total, b0_pad)
            _publish_bucket(
                buffers.sh_all_ub, buffers.om_ub, records.u_blk_gm, records.u_mask_gm, buffers.b, cur_blocks, b0_pad
            )
            cur_tiles = cur_tiles + b0_tiles
            cur_blocks = cur_blocks + b0_pad
        else:
            # Bucket 0: shared blocks spanning both halves
            if buffers.sh_total > panel.lo_total + panel.hi_total:
                b0_tiles = _filter_shared_bucket(
                    0, buffers.sh_total, panel.lo_mask, panel.hi_mask, buffers.sh_all_ub, buffers.ob_ub,
                    buffers.cnt_buf, buffers.mask_ub, buffers.om_ub,
                    pl.make_tuple(ids=records.u_blk_gm, masks=records.u_mask_gm, request=buffers.b, offset=cur_blocks),
                )
                cur_tiles = cur_tiles + b0_tiles
                cur_blocks = cur_blocks + b0_tiles * BLOCKS_PER_TILE
            # Bucket 1: shared blocks confined to the low half
            if panel.lo_total > 0:
                lo_tiles = _filter_shared_bucket(
                    2, buffers.sh_total, panel.lo_mask, panel.hi_mask, buffers.sh_all_ub, buffers.ob_ub,
                    buffers.cnt_buf, buffers.mask_ub, buffers.om_ub,
                    pl.make_tuple(ids=records.u_blk_gm, masks=records.u_mask_gm, request=buffers.b, offset=cur_blocks),
                )
                cur_tiles = cur_tiles + lo_tiles
                cur_blocks = cur_blocks + lo_tiles * BLOCKS_PER_TILE
            # Bucket 2: shared blocks confined to the high half
            if panel.hi_total > 0:
                hi_tiles = _filter_shared_bucket(
                    3, buffers.sh_total, panel.lo_mask, panel.hi_mask, buffers.sh_all_ub, buffers.ob_ub,
                    buffers.cnt_buf, buffers.mask_ub, buffers.om_ub,
                    pl.make_tuple(ids=records.u_blk_gm, masks=records.u_mask_gm, request=buffers.b, offset=cur_blocks),
                )
                cur_tiles = cur_tiles + hi_tiles
                cur_blocks = cur_blocks + hi_tiles * BLOCKS_PER_TILE
    return b0_tiles, lo_tiles, hi_tiles, cur_tiles, cur_blocks


def _publish_geometry_rows(buffers, panel, records):
    pl.setval(buffers.oc_ub, 0, panel.cur_blocks)
    pl.setval(buffers.oc_ub, 24, buffers.sh_total + buffers.priv_total)
    pl.setval(buffers.oc_ub, 1, panel.b0_tiles)
    pl.setval(buffers.oc_ub, 2, panel.lo_tiles)
    pl.setval(buffers.oc_ub, 3, panel.hi_tiles)
    pl.system.sync_src(set_pipe=pl.PipeType.S, wait_pipe=pl.PipeType.MTE3, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.S, wait_pipe=pl.PipeType.MTE3, event_id=0)
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=0)
    pl.set_validshape(buffers.oc_ub, [1, 64])
    pl.store(records.u_len_gm, buffers.oc_ub, [buffers.b, 0])
    pl.store(records.u_tqmask_gm, buffers.tq_ub, [buffers.b, 0])


def _cache_candidate_ids(cand_gm, q_begin, mask_ub, chunks, s_len, cand_len_gm, nb_cache, cand_cache, max_blocks):
    # The bucket output tiles are still free while the six input rows are marked.
    request_ids = pl.make_tile(
        pl.TileType(shape=[6, 2048], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=40960
    )
    pl.load(request_ids, cand_gm, [q_begin, 0])
    _union_zero_u16_vf(mask_ub, chunks)
    pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0)
    for qi in pl.range(0, s_len):
        row = q_begin + qi
        nb = pl.min(PA_CANDIDATE_CAPACITY, pl.max(0, pl.getval(cand_len_gm, row)))
        pl.setval(nb_cache, qi, nb)
        if nb > 0:
            _union_mark_and_cache_vf(mask_ub, cand_cache[qi], request_ids, nb, max_blocks, qi * 2048, 1 << qi)


def _build_union_row(buffers, records):
    q_begin = buffers.b * 6
    s_len = 6
    all_qmask = (1 << s_len) - 1
    # Split shared (popcount >= 2) blocks into both-halves / lo-only / hi-only.
    half = 0
    lo_mask = 0
    hi_mask = 0
    if s_len >= 4:
        half = s_len // 2
        lo_mask = (1 << half) - 1
        hi_mask = all_qmask ^ lo_mask
    _cache_candidate_ids(
        records.cand_gm, q_begin, buffers.mask_ub, buffers.chunks, s_len, records.cand_len_gm, buffers.nb_cache,
        records.cand_cache, buffers.max_blocks,
    )
    cur_tiles = 0
    cur_blocks = 0
    # One full scan of mask_ub: collect ALL shared (popcount >= 2) IDs into
    # sh_all_ub and tally the four bucket totals in a single pass.
    _union_collect_shared_vf(buffers.sh_all_ub, buffers.cnt_buf, buffers.mask_ub, buffers.chunks, lo_mask, hi_mask)
    pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=0)
    sh_total = pl.getval(buffers.cnt_buf, 0)
    priv_total = pl.getval(buffers.cnt_buf, 64)
    lo_total = pl.getval(buffers.cnt_buf, 128)
    hi_total = pl.getval(buffers.cnt_buf, 192)
    b0_tiles, lo_tiles, hi_tiles, cur_tiles, cur_blocks = _shared_buckets(
        pl.make_tuple(
            sh_total=sh_total, om_ub=buffers.om_ub, mask_ub=buffers.mask_ub, sh_all_ub=buffers.sh_all_ub,
            b=buffers.b, ob_ub=buffers.ob_ub, cnt_buf=buffers.cnt_buf,
        ),
        pl.make_tuple(lo_total=lo_total, hi_total=hi_total, lo_mask=lo_mask, hi_mask=hi_mask),
        records,
        cur_tiles,
        cur_blocks,
    )
    cur_tiles, cur_blocks = _private_buckets(
        pl.make_tuple(
            oc_ub=buffers.oc_ub, priv_total=priv_total, nb_cache=buffers.nb_cache, ob_ub=buffers.ob_ub,
            om_ub=buffers.om_ub, cnt_buf=buffers.cnt_buf, mask_ub=buffers.mask_ub, tq_ub=buffers.tq_ub, b=buffers.b,
        ),
        s_len,
        records,
        cur_tiles,
        cur_blocks,
    )
    _publish_geometry_rows(
        pl.make_tuple(oc_ub=buffers.oc_ub, sh_total=sh_total, priv_total=priv_total, b=buffers.b, tq_ub=buffers.tq_ub),
        pl.make_tuple(cur_blocks=cur_blocks, b0_tiles=b0_tiles, lo_tiles=lo_tiles, hi_tiles=hi_tiles), records,
    )


def _make_mask_ub():
    mask_ub = pl.make_tile(
        pl.TileType(shape=[1, UNION_MAX_BLOCKS], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=0,
    )
    return mask_ub


def _make_ob_ub():
    ob_ub = pl.make_tile(
        pl.TileType(
            shape=[1, UNION_MAX_BLOCKS], dtype=pl.DT_UINT16, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Vec,
        ),
        addr=40960,
    )
    return ob_ub


def _make_om_ub():
    om_ub = pl.make_tile(
        pl.TileType(
            shape=[1, UNION_MAX_BLOCKS], dtype=pl.DT_UINT16, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Vec,
        ),
        addr=73728,
    )
    return om_ub


def _make_oc_ub():
    oc_ub = pl.make_tile(
        pl.TileType(shape=[1, 128], dtype=pl.DT_INT32, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Vec),
        addr=106496,
    )
    return oc_ub


def _make_tq_ub():
    tq_ub = pl.make_tile(
        pl.TileType(shape=[1, UNION_MAX_TILES], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec), addr=107520,
    )
    return tq_ub


def _make_cand_cache():
    cand_cache = pl.make_tile_group(
        type=pl.TileType(shape=[1, PA_CANDIDATE_CAPACITY], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec),
        addrs=[108544 + i * 4096 for i in range(UNION_MAX_S)], mutex_ids=None, depth=UNION_MAX_S,
    )
    return cand_cache


def _make_nb_cache():
    nb_cache = pl.make_tile(
        pl.TileType(shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=141312,
    )
    return nb_cache


def _make_cnt_buf():
    cnt_buf = pl.make_tile(
        pl.TileType(shape=[1, 256], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec), addr=141568,
    )
    return cnt_buf


def _make_sh_all_ub():
    sh_all_ub = pl.make_tile(
        pl.TileType(
            shape=[1, UNION_MAX_BLOCKS], dtype=pl.DT_UINT16, valid_shape=[-1, -1], target_memory=pl.MemorySpace.Vec,
        ),
        addr=142848,
    )
    return sh_all_ub


def _build_native_union(
    cand_ptr,
    cand_len_ptr,
    ws_umeta_ptr,
    rt_batch,
    rt_total_q,
    rt_k_capacity,
    u_blk_off,
    u_mask_off,
    u_tqmask_off,
    u_len_off,
):
    """Build three shared buckets and per-query private buckets on AIVs 8 to 23.

    A shared block may span the two halves of a request or occur in only one.
    The snapshot holds the block IDs, exact memberships, panel masks and
    per-request geometry. REUSE reads this metadata without rebuilding it.
    """
    with pl.section_vector():
        aiv = pl.get_block_idx()
        if aiv >= 8 and aiv < 24:
            max_blocks = pl.min(UNION_MAX_BLOCKS, (rt_k_capacity + 7) // 8)
            max_blocks_128 = (max_blocks + 127) // 128 * 128
            chunks = max_blocks_128 // 128
            cand_gm = pl.make_tensor(
                pl.make_ptr(cand_ptr, pl.DT_INT32), [rt_total_q, PA_CANDIDATE_CAPACITY], [PA_CANDIDATE_CAPACITY, 1],
                dtype=pl.DT_INT32,
            )
            cand_len_gm = pl.make_tensor(pl.make_ptr(cand_len_ptr, pl.DT_INT32), [rt_total_q], [1], dtype=pl.DT_INT32)
            u_blk_gm = pl.make_tensor(
                pl.make_ptr(pl.addptr(ws_umeta_ptr, u_blk_off), pl.DT_UINT16), [rt_batch, UNION_MAX_BLOCKS],
                [UNION_MAX_BLOCKS, 1], dtype=pl.DT_UINT16,
            )
            u_mask_gm = pl.make_tensor(
                pl.make_ptr(pl.addptr(ws_umeta_ptr, u_mask_off), pl.DT_UINT16), [rt_batch, UNION_MAX_BLOCKS],
                [UNION_MAX_BLOCKS, 1], dtype=pl.DT_UINT16,
            )
            u_tqmask_gm = pl.make_tensor(
                pl.make_ptr(pl.addptr(ws_umeta_ptr, u_tqmask_off), pl.DT_UINT16), [rt_batch, UNION_MAX_TILES],
                [UNION_MAX_TILES, 1], dtype=pl.DT_UINT16,
            )
            u_len_gm = pl.make_tensor(
                pl.make_ptr(pl.addptr(ws_umeta_ptr, u_len_off), pl.DT_INT32), [rt_batch, 64], [64, 1],
                dtype=pl.DT_INT32,
            )
            mask_ub = _make_mask_ub()
            ob_ub = _make_ob_ub()
            om_ub = _make_om_ub()
            oc_ub = _make_oc_ub()
            tq_ub = _make_tq_ub()
            cand_cache = _make_cand_cache()
            nb_cache = _make_nb_cache()
            cnt_buf = _make_cnt_buf()
            sh_all_ub = _make_sh_all_ub()
            for b in pl.range(aiv - 8, rt_batch, 16):
                _build_union_row(
                    pl.make_tuple(
                        b=b, mask_ub=mask_ub, chunks=chunks, nb_cache=nb_cache, max_blocks=max_blocks,
                        sh_all_ub=sh_all_ub, cnt_buf=cnt_buf, om_ub=om_ub, ob_ub=ob_ub, oc_ub=oc_ub, tq_ub=tq_ub,
                    ),
                    pl.make_tuple(
                        cand_gm=cand_gm, cand_len_gm=cand_len_gm, cand_cache=cand_cache, u_blk_gm=u_blk_gm,
                        u_mask_gm=u_mask_gm, u_len_gm=u_len_gm, u_tqmask_gm=u_tqmask_gm,
                    ),
                )
            pl.system.bar_all()


def _union_stage_tile_pa(
    pair,
    ring,
    phys_tile,
    key_ptr,
    dst_k512,
    dst_s32,
    local_t,
    stage,
    dest_row,
    stream,
):
    pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=EV_RING_FREE + stage)
    if local_t & BUF_MASK == 0:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=6)
        _gather_pa(pair, phys_tile, key_ptr, local_t * BLOCKS_PER_AIV, 0, PACKED_BLOCK_BYTES, True, stream)
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=6)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=6)
        pl.store(
            dst_k512, ring[0][0:BLOCKS_PER_AIV, 0:KEY_BLOCK_BYTES], [dest_row, 0],
            l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
        )
        pl.store(
            dst_s32, ring[0][0:BLOCKS_PER_AIV, KEY_BLOCK_BYTES:PACKED_BLOCK_BYTES], [dest_row, 0],
            l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
        )
        pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=6)
    else:
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=7)
        _gather_pa(
            pair, phys_tile, key_ptr, local_t * BLOCKS_PER_AIV, BLOCKS_PER_AIV // 2, PACKED_BLOCK_BYTES, True,
            stream,
        )
        pl.system.sync_src(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=7)
        pl.system.sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=7)
        pl.store(
            dst_k512, ring[1][0:BLOCKS_PER_AIV, 0:KEY_BLOCK_BYTES], [dest_row, 0],
            l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
        )
        pl.store(
            dst_s32, ring[1][0:BLOCKS_PER_AIV, KEY_BLOCK_BYTES:PACKED_BLOCK_BYTES], [dest_row, 0],
            l2_cache_mode=pl.TStoreL2Hint.NormalLastVictim,
        )
        pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.MTE2, event_id=7)
    pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=EV_K_READY + stage)


_native_layout = union_workspace_layout(16, 96)
NATIVE_BLK = _native_layout["blk_off"]
NATIVE_MASK = _native_layout["mask_off"]
NATIVE_TILE_MASK = _native_layout["tqmask_off"]
NATIVE_LENGTH = _native_layout["len_off"]
NATIVE_SCORE = _native_layout["key_off"]
NATIVE_PAGE_PARAM = PAGE_PARAMS[16]
NATIVE_CACHE_BYTES = snapshot_bytes(96)
NATIVE_META_BYTES = union_meta_bytes(16)
NATIVE_REMAP_OFF = NATIVE_CACHE_BYTES + NATIVE_META_BYTES
NATIVE_REMAP_BYTES = 96 * 2048 * 2
