# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BF16 mega compressor with one mixed Cube/Vector entry for Ascend 950."""

from itertools import pairwise
from typing import TYPE_CHECKING

import pypto_pro.language as pl
import torch
import torch_npu
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.platform import get_platform_info
from pypto_pro.runtime.tilingkey import TilingKeyField

H = 5120
D = 512
INV_D = 1.0 / D
FP32 = pl.DT_FP32
BF16 = pl.DT_BF16
INT32 = pl.DT_INT32
LANES = 64
CHUNKS = D // LANES
DEPTH = 2
GATE_ROWS = 16
GATE_COLS = 32
GATE_PANEL = 1024


class CompressorKey:
    """The two projection schedules share the same data and state contract."""

    SMALL = (32, 16, 1024)
    LARGE = (128, 256, 128)

    Tile = TilingKeyField(bits=1, values=[32, 128])
    Width = TilingKeyField(bits=1, values=[16, 256])
    Panel = TilingKeyField(bits=1, values=[1024, 128])
    Ratio = TilingKeyField(bits=1, values=[1, 2])
    Norm = TilingKeyField(bits=1, values=[0, 1])

    @classmethod
    def is_valid(cls, fields):
        return tuple(fields[:3]) in (cls.SMALL, cls.LARGE)


# PyPTO resolves these compile-time values when lowering each tiling key.
if TYPE_CHECKING:
    Tile: int = 0
    Panel: int = 0
    Width: int = 0
    Ratio: int = 0
    Norm: int = 0


@pl.vector_function
def _rms_norm(out, gamma, sums, count, eps):
    """Compute all inverse RMS values of a row block with one vector sqrt."""
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
    active = vf.update_mask(count, dtype=FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    square = vf.load_align(sums, [0, 0])
    var = vf.adds(vf.muls(square, INV_D, active), eps, active)
    scale = vf.div(vf.full(1.0, p, dtype=FP32), vf.sqrt(var, active), active)
    vf.store_align(sums, scale, active, [0, 0])
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for row in pl.range(count):
        inv = vf.load_align(sums, row, dist=pl.LoadDist.BRC_B32)
        for c in pl.range(CHUNKS):
            v = vf.load_align(out, [row, c * LANES], dist=pl.LoadDist.UNPK_B16)
            x = vf.astype(v, p, dtype=FP32, layout=pl.CastLayout.ZERO)
            g = vf.load_align(gamma, [0, c * LANES], dist=pl.LoadDist.UNPK_B16)
            weight = vf.astype(g, p, dtype=FP32, layout=pl.CastLayout.ZERO)
            r = vf.mul(vf.mul(x, inv, p), weight, p)
            rb = vf.astype(r, p, dtype=BF16, layout=pl.CastLayout.ZERO)
            vf.store_align(out, rb, p16, [row, c * LANES], dist=pl.StoreDist.PACK_B32)


@pl.vector_function
def _pool_rows(first, second, gamma, sums, out, count, offset, eps):
    """A history pair has separate sources. Otherwise both rows live in a single UB block."""
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
    single = vf.update_mask(1, dtype=FP32)
    for row in pl.range(count):
        if Norm:
            total = vf.full(0.0, p, dtype=FP32)
        for c in pl.range(CHUNKS):
            k0 = vf.load_align(first, [row * Ratio, c * LANES])
            if Ratio == 2:
                k1 = vf.load_align(second, [row * Ratio + offset, c * LANES])
                s0 = vf.load_align(first, [row * Ratio, D + c * LANES])
                s1 = vf.load_align(second, [row * Ratio + offset, D + c * LANES])
                weight = vf.exp_sub(vf.min(s0, s1, p), vf.max(s0, s1, p), p)
                wins = vf.ge(s0, s1, p)
                high = vf.select(k0, k1, wins)
                low = vf.select(k1, k0, wins)
                # Scale before summing so even large, same-sign values stay in FP32 range.
                inv = vf.div(vf.full(1.0, p, dtype=FP32), vf.adds(weight, 1.0, p), p)
                val = vf.add(vf.mul(inv, high, p), vf.mul(vf.mul(weight, inv, p), low, p), p)
            else:
                val = k0
            b = vf.astype(val, p, dtype=BF16, layout=pl.CastLayout.ZERO)
            vf.store_align(out, b, p16, [row, c * LANES], dist=pl.StoreDist.PACK_B32)
            if Norm:
                rounded = vf.astype(b, p, dtype=FP32, layout=pl.CastLayout.ZERO)
                total = vf.add(total, vf.mul(rounded, rounded, p), p)
        if Norm:
            square = vf.reduce_sum(total, p)
            vf.store_align(sums, square, single, row, dist=pl.StoreDist.FIRST_ELEMENT_B32)
    if Norm:
        _rms_norm(out, gamma, sums, count, eps)


@pl.vector_function
def _zero_row(out):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    zero = vf.full(0, mask, dtype=pl.DT_UINT32)
    for chunk in pl.range(CHUNKS):
        vf.store_align(out, zero, mask, [0, chunk * LANES], dist=pl.StoreDist.PACK)


def _cube_buffers():
    # A has Tile rows, each transposed weight has Width columns. Reserve all L1 slots.
    depth = 3 if Tile == 128 else 4
    step = Panel // 2
    a_span = depth * Tile * Panel * 2
    b_span = depth * Width * Panel * 2
    a_type = pl.TileType(shape=[Tile, Panel], dtype=BF16, target_memory=pl.MemorySpace.Mat)
    b_type = pl.TileType(shape=[Panel, Width], dtype=BF16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN)
    left = pl.TileType(
        shape=[Tile, step], dtype=BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ, compact=1
    )
    right = pl.TileType(
        shape=[step, Width], dtype=BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN, compact=1
    )
    acc = pl.TileType(shape=[Tile, Width], dtype=FP32, target_memory=pl.MemorySpace.Acc, compact=1)
    return pl.make_tuple(
        panel=Panel,
        width=Width,
        base_col=0,
        a=pl.make_tile_group(type=a_type, addrs=0, mutex_ids="auto", depth=depth),
        kv=pl.make_tile_group(type=b_type, addrs=a_span, mutex_ids="auto", depth=depth),
        gate=pl.make_tile_group(type=b_type, addrs=a_span + b_span, mutex_ids="auto", depth=depth),
        left=pl.make_tile_group(type=left, addrs=0, mutex_ids="auto", depth=4 if Tile == 128 else DEPTH),
        right=pl.make_tile_group(type=right, addrs=0, mutex_ids="auto", depth=DEPTH if Tile == 128 else 4),
        key_acc=pl.make_tile_group(type=acc, addrs=0, mutex_ids="auto", depth=1),
        gate_acc=pl.make_tile_group(type=acc, addrs=4 * Tile * Width, mutex_ids="auto", depth=1),
    )


def _accumulate(acc, left, right, k, step):
    if k == 0:
        pl.matmul(acc, left, right, phase=pl.AccPhase.Partial)
    elif k == H - step:
        pl.matmul_acc(acc, acc, left, right, phase=pl.AccPhase.Final)
    else:
        pl.matmul_acc(acc, acc, left, right, phase=pl.AccPhase.Partial)


def _multiply_panel(buf, rows, k, offset, paired):
    left = buf.left.next()
    rk = buf.right.next()
    step = buf.panel // 2
    pl.set_validshape(left, [rows, step])
    pl.move(left, buf.a.current(), [0, offset])
    pl.move(rk, buf.kv.current(), [offset, 0])
    _accumulate(buf.key_acc.current(), left, rk, k + offset, step)
    if paired:
        rg = buf.right.next()
        pl.move(rg, buf.gate.current(), [offset, 0])
        _accumulate(buf.gate_acc.current(), left, rg, k + offset, step)


def _load_weight(tile, weight, col, k):
    # Favor the X panels shared across cores over the streaming weight tiles.
    if Tile == 32:
        pl.load(tile, weight, [col, k], order=[1, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    else:
        pl.load(tile, weight, [col, k], order=[1, 0])


def _project_tile(data, buf, row, col, rows, paired):
    kv = buf.key_acc.current()
    pl.set_validshape(kv, [rows, buf.width])
    if paired:
        gate = buf.gate_acc.current()
        pl.set_validshape(gate, [rows, buf.width])
    # Both L0 steps reuse the same L1 panel. KV and gate also share L0A.
    for k in pl.range(0, H, buf.panel):
        a = buf.a.next()
        wk = buf.kv.next()
        pl.set_validshape(a, [rows, buf.panel])
        pl.load(a, data.x, [row, k])
        _load_weight(wk, data.wkv, col, k)
        if paired:
            _load_weight(buf.gate.next(), data.wgate, col, k)
        _multiply_panel(buf, rows, k, 0, paired)
        _multiply_panel(buf, rows, k, buf.panel // 2, paired)
    pl.store(data.proj, kv, [row, buf.base_col + col], phase=pl.STPhase.Final)
    if paired:
        pl.store(data.proj, gate, [row, D + col], phase=pl.STPhase.Final)


def _gate_tail(data, buf):
    """Distribute only the live gate rows across narrow N tiles after the KV projection."""
    # Reuse L1, L0A/B and L0C in place. Drain the wide tiles before changing the views.
    pl.system.bar_all()
    tail = pl.make_tuple(
        panel=GATE_PANEL,
        width=GATE_COLS,
        base_col=D,
        a=pl.reinterpret(buf.a, shape=[GATE_ROWS, GATE_PANEL]),
        kv=pl.reinterpret(buf.kv, shape=[GATE_PANEL, GATE_COLS], layout=pl.ZN),
        left=pl.reinterpret(buf.left, shape=[GATE_ROWS, GATE_PANEL // 2]),
        right=pl.reinterpret(buf.right, shape=[GATE_PANEL // 2, GATE_COLS]),
        key_acc=pl.reinterpret(buf.key_acc, shape=[GATE_ROWS, GATE_COLS]),
    )
    inputs = pl.make_tuple(x=data.x, wkv=data.wgate, proj=data.proj)
    columns = D // GATE_COLS
    batches = data.x.shape[0] // data.seq
    for task in pl.range(pl.get_block_idx(), batches * columns, pl.get_block_num()):
        row = (task // columns + 1) * data.seq - data.slots
        col = (task % columns) * GATE_COLS
        _project_tile(inputs, tail, row, col, data.slots, False)


def _project(data):
    buf = _cube_buffers()
    total = data.x.shape[0]
    tiles = (total + Tile - 1) // Tile
    columns = D // Width
    # Only fixed-length BSH requests have a known ring suffix before projection.
    can_skip_gate = Ratio == 1 and Tile == 128 and data.seq > 0 and data.has_used == 0
    split_gate = can_skip_gate and data.seq >= Tile and data.slots <= GATE_ROWS
    for task in pl.range(pl.get_block_idx(), tiles * columns, pl.get_block_num()):
        row = (task // columns) * Tile
        col = (task % columns) * Width
        rows = pl.min(Tile, total - row)
        # Project KV alone when gate is handled separately or this tile precedes the live suffix.
        if split_gate or (can_skip_gate and row % pl.max(1, data.seq) + rows <= data.seq - data.slots):
            _project_tile(data, buf, row, col, rows, False)
        else:
            _project_tile(data, buf, row, col, rows, True)
    if split_gate:
        _gate_tail(data, buf)


def _vector_buffers():
    # At most 8 groups of 2 FP32 records per buffer (64 KiB).
    rows = 1 if Tile == 32 else 8
    gamma = pl.TileType(shape=[1, D], dtype=BF16, target_memory=pl.MemorySpace.Vec)
    sums = pl.TileType(shape=[1, LANES], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    block = pl.TileType(shape=[rows * Ratio, D * Ratio], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    out = pl.TileType(shape=[rows, D], dtype=BF16, target_memory=pl.MemorySpace.Vec)
    record = pl.TileType(shape=[1, D * 2], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    # Keep fixed, non-overlapping ranges for the largest shape at each address.
    return pl.make_tuple(
        rows=rows,
        gamma=pl.make_tile_group(type=gamma, addrs=0, mutex_ids="auto", depth=1),
        sums=pl.make_tile_group(type=sums, addrs=1024, mutex_ids="auto", depth=1),
        record=pl.make_tile_group(type=record, addrs=2048, mutex_ids="auto", depth=DEPTH),
        out=pl.make_tile_group(type=out, addrs=10240, mutex_ids="auto", depth=DEPTH),
        raw=pl.make_tile_group(type=block, addrs=26624, mutex_ids="auto", depth=DEPTH),
    )


def _sequence(data, b):
    first = b * data.seq
    length = data.seq
    if data.seq == 0:
        first = data.cu[b]
        length = data.cu[b + 1] - first
    if data.has_used:
        length = data.used[b]
    start = 0
    if data.has_start:
        start = data.starts[b]
    # Reduce before addition to keep INT32_MAX starts in range.
    prefix = start % Ratio
    return pl.make_tuple(
        first=first,
        length=length,
        prefix=prefix,
        groups=(length + prefix) // Ratio,
        base=data.table[b] * data.slots,
        slot=start % data.slots,
    )


def _pool_group(data, buf, seq, index, count, out):
    raw = buf.raw.next()
    pl.set_validshape(out, [count, D])
    token = index * Ratio - seq.prefix
    if Ratio == 2 and token < 0:
        # The caller isolates the odd first group before batching consecutive groups.
        old = seq.base + (seq.slot + data.slots - 1) % data.slots
        prior = buf.record.next()
        pl.load(prior, data.state, [old, 0])
        pl.set_validshape(raw, [1, D * Ratio])
        pl.load(raw, data.proj, [seq.first, 0])
        _pool_rows(prior, raw, buf.gamma.current(), buf.sums.current(), out, count, 0, data.eps)
    else:
        pl.set_validshape(raw, [count * Ratio, D * Ratio])
        pl.load(raw, data.proj, [seq.first + token, 0])
        _pool_rows(raw, raw, buf.gamma.current(), buf.sums.current(), out, count, 1, data.eps)


def _clear(data, buf, begin, end, lane, workers):
    for row in pl.range(begin + lane, end, workers):
        out = buf.out.next()
        pl.set_validshape(out, [1, D])
        _zero_row(out)
        pl.store(data.out, out, [row, 0])


def _sequence_outputs(data, buf, lane, workers):
    base = 0
    span = buf.rows
    capacity = (data.seq + Ratio - 1) // Ratio
    for b in pl.range(data.table.shape[0]):
        seq = _sequence(data, b)
        if Ratio == 2:
            history = pl.min(seq.prefix, seq.groups)
            if lane < history:
                out = buf.out.next()
                _pool_group(data, buf, seq, 0, 1, out)
                pl.store(data.out, out, [base, 0])
        else:
            history = 0
        for index in pl.range(history + lane * span, seq.groups, workers * span):
            out = buf.out.next()
            count = pl.min(seq.groups - index, span)
            _pool_group(data, buf, seq, index, count, out)
            pl.store(data.out, out, [base + index, 0])
        if data.seq == 0:
            base = base + seq.groups
        else:
            _clear(data, buf, base + seq.groups, base + capacity, lane, workers)
            base = base + capacity
    if data.seq == 0:
        _clear(data, buf, base, data.out.shape[0], lane, workers)


def _outputs(data, buf, lane, workers):
    if Norm:
        pl.load(buf.gamma.current(), data.gamma, [0])
    if Tile == 32 and data.seq > 0:
        capacity = (data.seq + Ratio - 1) // Ratio
        for task in pl.range(lane, data.out.shape[0], workers):
            seq = _sequence(data, task // capacity)
            index = task % capacity
            out = buf.out.next()
            if index < seq.groups:
                _pool_group(data, buf, seq, index, 1, out)
            else:
                _zero_row(out)
            pl.store(data.out, out, [task, 0])
    else:
        _sequence_outputs(data, buf, lane, workers)


def _store_record(data, buf, seq, token):
    dest = seq.base + (seq.slot + token) % data.slots
    record = buf.record.next()
    pl.load(record, data.proj, [seq.first + token, 0])
    pl.store(data.state, record, [dest, 0])


def _write_state(data, buf, lane, workers):
    if data.seq > 0:
        width = pl.min(data.seq, data.slots)
        for task in pl.range(lane, data.table.shape[0] * width, workers):
            seq = _sequence(data, task // width)
            count = pl.min(seq.length, width)
            if task % width < count:
                _store_record(data, buf, seq, seq.length - count + task % width)
    else:
        for b in pl.range(data.table.shape[0]):
            seq = _sequence(data, b)
            count = pl.min(seq.length, data.slots)
            for i in pl.range(lane, count, workers):
                _store_record(data, buf, seq, seq.length - count + i)


@pl.jit(arch="3510", auto_mutex=True, tiling_key=CompressorKey)
def mega_compressor_kernel(
    x: pl.Tensor[[pl.DYNAMIC, H], BF16],
    wkv: pl.Tensor[[D, H], BF16],
    wgate: pl.Tensor[[D, H], BF16],
    state: pl.Tensor[[pl.DYNAMIC, D * 2], FP32],
    gamma: pl.Tensor[[D], BF16],
    table: pl.Tensor[[pl.DYNAMIC], INT32],
    starts: pl.Tensor[[pl.DYNAMIC], INT32],
    used: pl.Tensor[[pl.DYNAMIC], INT32],
    cu: pl.Tensor[[pl.DYNAMIC], INT32],
    proj: pl.Tensor[[pl.DYNAMIC, D * 2], FP32],
    out: pl.Tensor[[pl.DYNAMIC, D], BF16],
    seq: pl.DT_INT64,
    slots: pl.DT_INT64,
    has_start: pl.DT_INT64,
    has_used: pl.DT_INT64,
    eps: pl.DT_FP32,
):
    """Project, consume all historical records, then update the ring in place."""
    with pl.section_cube():
        _project(pl.make_tuple(x=x, wkv=wkv, wgate=wgate, proj=proj, seq=seq, slots=slots, has_used=has_used))
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        data = pl.make_tuple(
            proj=proj,
            state=state,
            gamma=gamma,
            table=table,
            starts=starts,
            used=used,
            cu=cu,
            out=out,
            seq=seq,
            slots=slots,
            has_start=has_start,
            has_used=has_used,
            eps=eps,
        )
        buf = _vector_buffers()
        lane = pl.get_block_idx()
        workers = pl.get_block_num() * pl.get_subblock_num()
        _outputs(data, buf, lane, workers)
        # Only r=2 reads the old slot that another AIV may overwrite.
        if Ratio == 2:
            pl.system.bar_all()
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
        _write_state(data, buf, lane, workers)


def _check_tensor(name, tensor, dtype, device=None, shape=None):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous {dtype} tensor")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if shape is not None and tensor.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")


def _check_inputs(x, wkv, wgate, cache, weight, eps, ratio):
    _check_tensor("x", x, torch.bfloat16)
    if x.device.type != "npu":
        raise ValueError("x must be an NPU tensor")
    if x.ndim not in (2, 3) or x.shape[-1] != H or x.numel() == 0:
        raise ValueError("x must be nonempty [B,S,5120] or [T,5120]")
    _check_tensor("wkv", wkv, torch.bfloat16, x.device, (D, H))
    _check_tensor("wgate", wgate, torch.bfloat16, x.device, (D, H))
    if type(ratio) is not int or ratio not in (1, 2):
        raise ValueError("cmp_ratio must be 1 or 2")
    _check_tensor("state_cache", cache, torch.float32, x.device)
    if cache.ndim != 3 or cache.shape[-1] != D * 2:
        raise ValueError("state_cache must have shape [blocks,slots,1024]")
    if min(cache.shape[:2]) < 1:
        raise ValueError("state_cache needs at least one block and one slot")
    if weight is not None:
        _check_tensor("norm_weight", weight, torch.bfloat16, x.device, (D,))
    if (
        type(eps) not in (int, float)
        or not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max
    ):
        raise ValueError("norm_eps must be a positive normal FP32 value")


def _layout(x, cu_seqlens):
    if x.ndim == 3:
        if cu_seqlens is not None:
            raise ValueError("cu_seqlens is only valid for TH")
        return x.shape[0], x.shape[1], [x.shape[1]] * x.shape[0]
    _check_tensor("cu_seqlens", cu_seqlens, torch.int32, x.device)
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("TH requires cu_seqlens[B+1]")
    batch = cu_seqlens.numel() - 1
    cu = cu_seqlens.tolist()
    lengths = [end - begin for begin, end in pairwise(cu)]
    if cu[0] != 0 or cu[-1] != x.shape[0] or min(lengths) < 0:
        raise ValueError("cu_seqlens must be nondecreasing from 0 to T")
    return batch, 0, lengths


def _check_metadata(cache, table, start_pos, seqused, lengths):
    shape = (len(lengths),)
    _check_tensor("state_block_table", table, torch.int32, cache.device, shape)
    blocks = table.tolist()
    if min(blocks) < 0 or max(blocks) >= cache.shape[0] or len(set(blocks)) != len(blocks):
        raise ValueError("state_block_table requires a distinct in-range block per sequence")
    if start_pos is not None:
        _check_tensor("start_pos", start_pos, torch.int32, cache.device, shape)
        if min(start_pos.tolist()) < 0:
            raise ValueError("start_pos must be nonnegative")
    if seqused is not None:
        _check_tensor("seqused", seqused, torch.int32, cache.device, shape)
        if any(not 0 <= used <= capacity for used, capacity in zip(seqused.tolist(), lengths, strict=True)):
            raise ValueError("seqused exceeds the corresponding sequence capacity")


def _groups(device):
    with torch.npu.device(device):
        info = get_platform_info()
        limit = torch_npu.npu.get_stream_limit(torch.npu.current_stream(device))
    cube = min(int(info.cube_core_num), int(limit["cube_core_num"]))
    vector = min(int(info.vector_core_num), int(limit["vector_core_num"]))
    groups = min(32, cube, vector // 2)
    if groups < 1:
        raise RuntimeError("the current stream needs one Cube and two Vector cores")
    return groups


def _config(total, ratio, has_norm):
    tile, width, panel = CompressorKey.SMALL if total <= 128 else CompressorKey.LARGE
    return {"Tile": tile, "Width": width, "Panel": panel, "Ratio": ratio, "Norm": int(has_norm)}


def mega_compressor(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight=None,
    *,
    cmp_ratio=2,
    state_block_table=None,
    start_pos=None,
    norm_eps=1e-6,
    seqused=None,
    cu_seqlens=None,
):
    """Compress contiguous BF16 BSH or packed TH tokens and update the FP32 state in place."""
    _check_inputs(x, wkv, wgate, state_cache, norm_weight, norm_eps, cmp_ratio)
    batch, seq, lengths = _layout(x, cu_seqlens)
    _check_metadata(state_cache, state_block_table, start_pos, seqused, lengths)
    total = x.numel() // H
    if seq:
        shape = (batch, (seq + cmp_ratio - 1) // cmp_ratio, D)
    else:
        shape = (min(total, total // cmp_ratio + batch), D)
    out = torch.empty(shape, dtype=x.dtype, device=x.device)
    proj = torch.empty((total, 2 * D), dtype=torch.float32, device=x.device)
    # Missing operands are never read. No fill, subtraction or type conversion is launched.
    gamma = norm_weight if norm_weight is not None else torch.empty((D,), dtype=x.dtype, device=x.device)
    key = _config(total, cmp_ratio, norm_weight is not None)
    mega_compressor_kernel[None, _groups(x.device), key](
        x.view(-1, H),
        wkv,
        wgate,
        state_cache.view(-1, 2 * D),
        gamma,
        state_block_table,
        start_pos if start_pos is not None else state_block_table,
        seqused if seqused is not None else state_block_table,
        cu_seqlens if cu_seqlens is not None else state_block_table,
        proj,
        out.view(-1, D),
        seq,
        state_cache.shape[1],
        int(start_pos is not None),
        int(seqused is not None),
        float(norm_eps),
    )
    return out
