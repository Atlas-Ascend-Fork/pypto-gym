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
FP32 = pl.DT_FP32
BF16 = pl.DT_BF16
INT32 = pl.DT_INT32
LANES = 64
CHUNKS = D // LANES
DEPTH = 2


class CompressorKey:
    """The two projection schedules share the same data and state contract."""

    SMALL = (16, 512, 512)
    LARGE = (128, 256, 128)

    Tile = TilingKeyField(bits=1, values=[16, 128])
    Panel = TilingKeyField(bits=1, values=[512, 256])
    Step = TilingKeyField(bits=1, values=[512, 128])
    Ratio = TilingKeyField(bits=1, values=[1, 2])
    Norm = TilingKeyField(bits=1, values=[0, 1])

    @classmethod
    def is_valid(cls, fields):
        return tuple(fields[:3]) in (cls.SMALL, cls.LARGE)


# PyPTO resolves these compile-time values when lowering each tiling key.
if TYPE_CHECKING:
    Tile: int = 0
    Panel: int = 0
    Step: int = 0
    Ratio: int = 0
    Norm: int = 0


@pl.vector_function
def _rms_norm(pool, gamma, out, total, inv_d, eps):
    """Finish the row reduction and normalize the rounded BF16 values stored in UB."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    preg16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
    s = vf.reduce_sum(total, preg)
    sb = vf.full(s, preg)
    mean_square = vf.muls(sb, inv_d, preg)
    var = vf.adds(mean_square, eps, preg)
    one = vf.full(1.0, preg, dtype=FP32)
    rms = vf.sqrt(var, preg)
    scale = vf.div(one, rms, preg)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for c in pl.range(CHUNKS):
        v = vf.load_align(pool, [0, c * LANES], dist=pl.LoadDist.UNPK_B16)
        vf32 = vf.astype(v, preg, dtype=FP32, layout=pl.CastLayout.ZERO)
        g = vf.load_align(gamma, [0, c * LANES], dist=pl.LoadDist.UNPK_B16)
        gf = vf.astype(g, preg, dtype=FP32, layout=pl.CastLayout.ZERO)
        normalized = vf.mul(vf32, scale, preg)
        r = vf.mul(normalized, gf, preg)
        rb = vf.astype(r, preg, dtype=BF16, layout=pl.CastLayout.ZERO)
        vf.store_align(out, rb, preg16, [0, c * LANES], dist=pl.StoreDist.PACK_B32)


@pl.vector_function
def _pool_row(kv0, kv1, sc0, sc1, gamma, pool, out, inv_d, eps):
    """Ratio and Norm are tiling constants. Only the selected path is emitted."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    preg16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF16)
    if Norm:
        total = vf.full(0.0, preg, dtype=FP32)
    for c in pl.range(CHUNKS):
        k0 = vf.load_align(kv0, [0, c * LANES])
        if Ratio == 2:
            k1 = vf.load_align(kv1, [0, c * LANES])
            s0 = vf.load_align(sc0, [0, c * LANES])
            s1 = vf.load_align(sc1, [0, c * LANES])
            m = vf.max(s0, s1, preg)
            shift0 = vf.sub(s0, m, preg)
            e0 = vf.exp(shift0, preg)
            shift1 = vf.sub(s1, m, preg)
            e1 = vf.exp(shift1, preg)
            den = vf.add(e0, e1, preg)
            w0 = vf.div(e0, den, preg)
            w1 = vf.div(e1, den, preg)
            part0 = vf.mul(w0, k0, preg)
            part1 = vf.mul(w1, k1, preg)
            val = vf.add(part0, part1, preg)
        else:
            val = k0
        b = vf.astype(val, preg, dtype=BF16, layout=pl.CastLayout.ZERO)
        if Norm:
            vf.store_align(pool, b, preg16, [0, c * LANES], dist=pl.StoreDist.PACK_B32)
            valf = vf.astype(b, preg, dtype=FP32, layout=pl.CastLayout.ZERO)
            square = vf.mul(valf, valf, preg)
            total = vf.add(total, square, preg)
        else:
            vf.store_align(out, b, preg16, [0, c * LANES], dist=pl.StoreDist.PACK_B32)
    if Norm:
        _rms_norm(pool, gamma, out, total, inv_d, eps)


@pl.vector_function
def _zero_row(out):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    zero = vf.full(0, mask, dtype=pl.DT_UINT32)
    for chunk in pl.range(CHUNKS):
        vf.store_align(out, zero, mask, [0, chunk * LANES], dist=pl.StoreDist.PACK)


def _cube_buffers():
    # Each BF16 panel group owns both slots. The bases include the full group depth.
    span = DEPTH * Tile * Panel * 2
    a_type = pl.TileType(shape=[Tile, Panel], dtype=BF16, target_memory=pl.MemorySpace.Mat)
    b_type = pl.TileType(shape=[Panel, Tile], dtype=BF16, target_memory=pl.MemorySpace.Mat, layout=pl.ZN)
    left = pl.TileType(
        shape=[Tile, Step], dtype=BF16, target_memory=pl.MemorySpace.Left, layout=pl.NZ, compact=1
    )
    right = pl.TileType(
        shape=[Step, Tile], dtype=BF16, target_memory=pl.MemorySpace.Right, layout=pl.ZN, compact=1
    )
    acc = pl.TileType(shape=[Tile, Tile], dtype=FP32, target_memory=pl.MemorySpace.Acc, compact=1)
    return pl.make_tuple(
        a=pl.make_tile_group(type=a_type, addrs=0, mutex_ids="auto", depth=DEPTH),
        kv=pl.make_tile_group(type=b_type, addrs=span, mutex_ids="auto", depth=DEPTH),
        gate=pl.make_tile_group(type=b_type, addrs=2 * span, mutex_ids="auto", depth=DEPTH),
        left=pl.make_tile_group(type=left, addrs=0, mutex_ids="auto", depth=DEPTH),
        right=pl.make_tile_group(type=right, addrs=0, mutex_ids="auto", depth=DEPTH),
        key_acc=pl.make_tile_group(type=acc, addrs=0, mutex_ids="auto", depth=1),
        gate_acc=pl.make_tile_group(type=acc, addrs=4 * Tile * Tile, mutex_ids="auto", depth=1),
    )


def _project_panel(data, buf, row, col, rows, k):
    # The same L0A fragment feeds the KV and gate products at each K step.
    a = buf.a.next()
    wk = buf.kv.next()
    wg = buf.gate.next()
    pl.set_validshape(a, [rows, Panel])
    pl.load(a, data.x, [row, k])
    pl.load(wk, data.wkv, [col, k], order=[1, 0])
    pl.load(wg, data.wgate, [col, k], order=[1, 0])
    kv = buf.key_acc.current()
    gate = buf.gate_acc.current()
    for kk in pl.range(0, Panel, Step):
        left = buf.left.next()
        rk = buf.right.next()
        rg = buf.right.next()
        pl.set_validshape(left, [rows, Step])
        pl.move(left, a, [0, kk])
        pl.move(rk, wk, [kk, 0])
        pl.move(rg, wg, [kk, 0])
        if k == 0 and kk == 0:
            pl.matmul(kv, left, rk)
            pl.matmul(gate, left, rg)
        else:
            pl.matmul_acc(kv, kv, left, rk)
            pl.matmul_acc(gate, gate, left, rg)


def _project(data):
    buf = _cube_buffers()
    total = data.x.shape[0]
    tiles = (total + Tile - 1) // Tile
    columns = D // Tile
    for task in pl.range(pl.get_block_idx(), tiles * columns, pl.get_block_num()):
        row = (task // columns) * Tile
        col = (task % columns) * Tile
        rows = pl.min(Tile, total - row)
        kv = buf.key_acc.current()
        gate = buf.gate_acc.current()
        # FIX reads the valid extents of the accumulators, independently of L0A.
        pl.set_validshape(kv, [rows, Tile])
        pl.set_validshape(gate, [rows, Tile])
        for k in pl.range(0, H, Panel):
            _project_panel(data, buf, row, col, rows, k)
        pl.store(data.proj, kv, [row, col])
        pl.store(data.proj, gate, [row, D + col])


def _vector_buffers():
    bf16_row = pl.TileType(shape=[1, D], dtype=BF16, target_memory=pl.MemorySpace.Vec)
    fp32_row = pl.TileType(shape=[1, D], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    record = pl.TileType(shape=[1, D * 2], dtype=FP32, target_memory=pl.MemorySpace.Vec)
    return pl.make_tuple(
        gamma=pl.make_tile_group(type=bf16_row, addrs=0, mutex_ids="auto", depth=1),
        kv0=pl.make_tile_group(type=fp32_row, addrs=1024, mutex_ids="auto", depth=1),
        kv1=pl.make_tile_group(type=fp32_row, addrs=3072, mutex_ids="auto", depth=1),
        sc0=pl.make_tile_group(type=fp32_row, addrs=5120, mutex_ids="auto", depth=1),
        sc1=pl.make_tile_group(type=fp32_row, addrs=7168, mutex_ids="auto", depth=1),
        pool=pl.make_tile_group(type=bf16_row, addrs=9216, mutex_ids="auto", depth=1),
        out=pl.make_tile_group(type=bf16_row, addrs=10240, mutex_ids="auto", depth=1),
        record=pl.make_tile_group(type=record, addrs=11264, mutex_ids="auto", depth=1),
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


def _pool_group(data, buf, seq, index):
    kv0 = buf.kv0.current()
    kv1 = buf.kv1.current()
    sc0 = buf.sc0.current()
    sc1 = buf.sc1.current()
    if Ratio == 2:
        first = 2 * index - seq.prefix
        if first < 0:
            old = seq.base + (seq.slot + data.slots - 1) % data.slots
            pl.load(kv0, data.state, [old, 0])
            pl.load(sc0, data.state, [old, D])
        else:
            pl.load(kv0, data.proj, [seq.first + first, 0])
            pl.load(sc0, data.proj, [seq.first + first, D])
        pl.load(kv1, data.proj, [seq.first + first + 1, 0])
        pl.load(sc1, data.proj, [seq.first + first + 1, D])
    else:
        pl.load(kv0, data.proj, [seq.first + index, 0])
    _pool_row(
        kv0, kv1, sc0, sc1, buf.gamma.current(), buf.pool.current(), buf.out.current(), 1.0 / D, data.eps
    )


def _clear(data, buf, begin, end, lane, workers):
    for row in pl.range(begin + lane, end, workers):
        out = buf.out.current()
        _zero_row(out)
        pl.store(data.out, out, [row, 0])


def _outputs(data, buf, lane, workers):
    if Norm:
        pl.load(buf.gamma.current(), data.gamma, [0])
    base = 0
    capacity = (data.seq + Ratio - 1) // Ratio
    for b in pl.range(data.table.shape[0]):
        seq = _sequence(data, b)
        for index in pl.range(lane, seq.groups, workers):
            _pool_group(data, buf, seq, index)
            pl.store(data.out, buf.out.current(), [base + index, 0])
        if data.seq == 0:
            base = base + seq.groups
        else:
            _clear(data, buf, base + seq.groups, base + capacity, lane, workers)
            base = base + capacity
    if data.seq == 0:
        _clear(data, buf, base, data.out.shape[0], lane, workers)


def _write_state(data, buf, lane, workers):
    for b in pl.range(data.table.shape[0]):
        seq = _sequence(data, b)
        count = pl.min(seq.length, data.slots)
        for i in pl.range(lane, count, workers):
            token = seq.length - count + i
            dest = seq.base + (seq.slot + token) % data.slots
            record = buf.record.current()
            pl.load(record, data.proj, [seq.first + token, 0])
            pl.store(data.state, record, [dest, 0])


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
        _project(pl.make_tuple(x=x, wkv=wkv, wgate=wgate, proj=proj))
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
        # An odd first group may read the exact slot that another AIV will overwrite.
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
        _write_state(data, buf, lane, workers)


def _check_tensor(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f"{name} must be a {dtype} tensor of shape {shape}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")


def _check_inputs(x, wkv, wgate, cache, weight, eps, ratio):
    if not isinstance(x, torch.Tensor) or x.device.type != "npu":
        raise ValueError("x must be an NPU tensor")
    if x.ndim not in (2, 3) or x.shape[-1] != H or x.numel() == 0:
        raise ValueError("x must be nonempty [B,S,5120] or [T,5120]")
    _check_tensor("x", x, x.shape, torch.bfloat16, x.device)
    _check_tensor("wkv", wkv, (D, H), torch.bfloat16, x.device)
    _check_tensor("wgate", wgate, (D, H), torch.bfloat16, x.device)
    if type(ratio) is not int or ratio not in (1, 2):
        raise ValueError("cmp_ratio must be 1 or 2")
    if not isinstance(cache, torch.Tensor) or cache.ndim != 3 or cache.shape[-1] != D * 2:
        raise ValueError("state_cache must have shape [blocks,slots,1024]")
    if min(cache.shape[:2]) < 1:
        raise ValueError("state_cache needs at least one block and one slot")
    _check_tensor("state_cache", cache, cache.shape, torch.float32, x.device)
    if weight is not None:
        _check_tensor("norm_weight", weight, (D,), torch.bfloat16, x.device)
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
    if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("TH requires cu_seqlens[B+1]")
    batch = cu_seqlens.numel() - 1
    _check_tensor("cu_seqlens", cu_seqlens, (batch + 1,), torch.int32, x.device)
    cu = cu_seqlens.tolist()
    lengths = [end - begin for begin, end in pairwise(cu)]
    if cu[0] != 0 or cu[-1] != x.shape[0] or min(lengths) < 0:
        raise ValueError("cu_seqlens must be nondecreasing from 0 to T")
    return batch, 0, lengths


def _check_metadata(cache, table, start_pos, seqused, lengths):
    shape = (len(lengths),)
    _check_tensor("state_block_table", table, shape, torch.int32, cache.device)
    blocks = table.tolist()
    if min(blocks) < 0 or max(blocks) >= cache.shape[0] or len(set(blocks)) != len(blocks):
        raise ValueError("state_block_table requires a distinct in-range block per sequence")
    if start_pos is not None:
        _check_tensor("start_pos", start_pos, shape, torch.int32, cache.device)
        if min(start_pos.tolist()) < 0:
            raise ValueError("start_pos must be nonnegative")
    if seqused is not None:
        _check_tensor("seqused", seqused, shape, torch.int32, cache.device)
        if any(not 0 <= used <= capacity for used, capacity in zip(seqused.tolist(), lengths)):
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
    tile, panel, step = CompressorKey.SMALL if total <= 128 else CompressorKey.LARGE
    return {"Tile": tile, "Panel": panel, "Step": step, "Ratio": ratio, "Norm": int(has_norm)}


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
