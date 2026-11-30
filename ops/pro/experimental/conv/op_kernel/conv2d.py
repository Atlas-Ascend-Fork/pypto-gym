#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conv2D (PyPTO-Pro) — padding-runtime kernels and host helpers.

Two kernel builders:

* ``make_conv2d_kernel`` — chunked weight-resident multi-core kernel
  (v3, default). Loop order: c_out_chunk -> preload -> b ->
  o(grid-stride) -> w0 -> c_in -> c_out_tile-in-chunk. ``c_out_chunk``
  weight c_out tiles stay resident in L1 per pass (slots laid out
  [c_in][c_out-in-chunk]); the fmap window is loaded once per
  (b, o, w0, c_in) and reused across the chunk, so the fmap re-read
  factor drops from c_out_tiles to ceil(c_out_tiles / c_out_chunk).
  l0c keeps one FP32 accumulator per resident c_out tile; store runs on
  the last c_in step with the slot's own handle so all group cursors
  realign exactly once per cycle. fmap/l0B stay depth-2 ping-pong.

The padding of ``pl.Img2ColConfig`` accepts runtime integer scalars, so
one generic double loop serves every output position: per output row the
kernel computes the clamped load origin, the four runtime pads and the
im2col row offset at run time; kernel/stride/dilation/pad_value stay
compile-time constants.

Known limitation: BK == 16 or C_in % 16 == 0 (cross-frame C_in tail
zero-padding missing).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch_npu
import pypto_pro.language as pl


@dataclass
class ConvParams:
    batch_size: int
    input_shape: int[2]
    in_channels: int
    out_channels: int
    kernel_size: int[2]
    stride: int[2]
    padding: int[2]
    dilation: int[2]
    groups: int
    dtype: str
    tile_shape: int[3]  # [bm, bk, bn]
    core_num: int


def output_hw(conv_params: ConvParams):
    h, w = conv_params.input_shape
    f_h, f_w = conv_params.kernel_size
    s_h, s_w = conv_params.stride
    p_h, p_w = conv_params.padding
    d_h, d_w = conv_params.dilation
    out_h = (h + 2 * p_h - (d_h * (f_h - 1) + 1)) // s_h + 1
    out_w = (w + 2 * p_w - (d_w * (f_w - 1) + 1)) // s_w + 1
    return out_h, out_w


def make_conv2d_kernel(conv_params: ConvParams, *, double_buffer: bool = True,
                       c_out_chunk: int | None = None,
                       weight_l0_resident: bool = False,
                       l1_shape: int[2] | None = None,
                       l0_k: int | None = None):
    """Chunked weight-resident multi-core kernel with L1-level reuse knobs.

    ``l1_shape=[L1_M, L1_K]`` extends the tiling onto the L1 level:

    * ``L1_K`` — BK channel groups per fmap L1 load. One GM->L1 load
      brings ``L1_K`` channel groups of the window; group ``gi`` is
      expanded by ``pl.img2col(pos_k=gi*k_l1_full)``, so one MTE2 load
      feeds ``L1_K`` L1->L0A transfers (fmap MTE2 traffic / L1_K).
    * ``L1_M`` — BM output blocks per fmap L1 load. The L1 window is
      loaded wide enough to cover ``L1_M`` consecutive output blocks
      (width ``(L1_M*BM-1)*SW + DKW``); block ``j`` is expanded by
      ``pl.img2col(pos_m=pos_m_base + j*BM)``, so one MTE2 load feeds
      ``L1_M`` further L1->L0A transfers (spatial reuse).
    * min-window — when the ideal window exceeds the input width
      (``w_win > w_in``), the L1 load is clamped to one full input row
      (``w_win_eff = min(w_win, w_in)``) and the right shortfall is
      folded into the runtime ``pad_right``, so a ``BM > out_w`` tile
      loads each input row exactly once per (b, o, c_in) step.
    * ``l0_k`` — K extent per L0A/L0B step, decoupled from BK. K_L1 per
      channel group stays ``BK*KH*KW`` (GM->L1 granularity), but the
      L0 level iterates ``k_slices = BK*KH*KW / l0_k`` img2col+move+matmul
      steps with ``pos_k``/move-offset advancing through the K domain.
      This frees BM from the LOAD3D dst limit ``BM*K_L0 <= 16384`` even
      for large BK (the L0 K extent stays small), mirroring aclnn
      Conv2DV2's ``kAL1=288 / kL0=48`` strategy.

    With ``l1_shape=[1,1]`` the kernel reduces to the plain per-tile
    flow. l0c keeps ``chunk * L1_M`` FP32 accumulators (one per
    (c_out-tile-in-chunk, M-block)); every cursor realigns exactly once
    per cycle. ``weight_l0_resident=True``: when the per-core weight
    slice fits the 64KiB L0B, the weight is moved L1 -> L0B once per
    c_out tile and the main loop does no weight move (pairs with
    ``c_out_chunk=1``). None = auto-detect from the capacity rule.
    """
    bm, bk, bn = conv_params.tile_shape
    l1_m, l1_k = (1, 1) if l1_shape is None else (l1_shape[0], l1_shape[1])
    batch_size = conv_params.batch_size
    in_channels = conv_params.in_channels
    out_channels = conv_params.out_channels
    h_in, w_in = conv_params.input_shape
    kh, kw = conv_params.kernel_size
    sh, sw = conv_params.stride
    ph, pw = conv_params.padding
    dh, dw = conv_params.dilation
    dtype = pl.DT_BF16 if conv_params.dtype == "bfloat16" else pl.DT_FP16
    dtype_size = 2

    kernel_dim = kh * kw
    out_h, out_w = output_hw(conv_params)

    cin0 = 16
    cout0 = 16
    if conv_params.groups != 1:
        raise ValueError("groups != 1 not supported yet")
    if bm % 16 != 0 or bk % cin0 != 0 or bn % cout0 != 0:
        raise ValueError("BM/BK/BN must be 16-aligned (C0=16)")
    if l1_m < 1 or l1_k < 1:
        raise ValueError("l1_m/l1_k must be >= 1")
    if bk > cin0 and in_channels % cin0 != 0:
        raise AssertionError(
            "BK > 16 requires C_in % 16 == 0 (cross-frame C_in tail zero-padding missing)")

    c_in_tiles = (in_channels + bk - 1) // bk
    c_out_tiles = out_channels // bn
    if c_in_tiles % l1_k != 0:
        raise ValueError("l1_k must divide c_in_tiles")
    if bm * l1_m > out_w + ((bm - 1) * sw + (kw - 1) * dw + 1) // sw:
        raise ValueError("l1_m*BM coverage exceeds output width")

    dilated_k_h = (kh - 1) * dh + 1
    dilated_k_w = (kw - 1) * dw + 1
    w_win = (l1_m * bm - 1) * sw + dilated_k_w      # ideal L1 window covers l1_m blocks
    w_win_eff = min(w_win, w_in)                    # min-window: clamp to the input width
    short_win = max(0, w_win - w_win_eff)           # right shortfall folded into pad_right
    k_l1_full = bk * kernel_dim                     # K extent per L1 channel group (GM->L1)
    k_l0 = k_l1_full if l0_k is None else l0_k      # K extent per L0A/L0B step
    if k_l1_full % k_l0 != 0:
        raise ValueError("l0_k must divide BK*KH*KW")
    if bm * k_l0 > 16384:
        raise ValueError("LOAD3D dst limit: BM*K_L0 <= 16384")
    k_slices = k_l1_full // k_l0

    h_clamp_max = h_in - dilated_k_h
    w_clamp_max = w_in - w_win_eff

    fmap_l1_size = dilated_k_h * w_win_eff * bk * l1_k * dtype_size
    weight_l1_size = k_l1_full * bn * dtype_size
    # offset moves are range-checked by auto_mutex as [slot+off, slot+off+slot_size),
    # so pad the per-slot stride so the largest-offset move stays inside its slot
    weight_l1_stride = weight_l1_size + (k_slices - 1) * k_l0 * bn * dtype_size
    fmap_l0_size = bm * k_l0 * dtype_size
    weight_l0_size = k_l0 * bn * dtype_size
    l0c_size = bm * bn * 4

    l0_addr = 0x0000
    fmap_l1_base = 0x00000
    fmap_align = 32
    weight_l1_base = (fmap_l1_base + fmap_l1_size * 2 + fmap_align - 1) // fmap_align * fmap_align

    db = 2 if double_buffer else 1
    chunk = c_out_tiles if c_out_chunk is None else max(1, min(c_out_chunk, c_out_tiles))
    l0_resident = weight_l0_resident
    if l0_resident:
        chunk = 1          # L0B holds exactly one c_out tile's full c_in weights
    if l0_resident and l0_k is not None:
        raise ValueError("l0_k split is incompatible with weight_l0_resident (whole-slot move)")
    weight_slots = c_in_tiles * chunk
    weight_l0_slots = c_in_tiles if l0_resident else db
    # N-dim grid geometry (compile-time): cores map to c_out chunks in groups
    # of group_size; rows of a chunk split contiguously across its group
    c_out_chunks_ct = (c_out_tiles + chunk - 1) // chunk
    group_size = max(1, conv_params.core_num // c_out_chunks_ct)
    rows_per_core = (batch_size * out_h + group_size - 1) // group_size
    l0c_slots = chunk * l1_m

    if dilated_k_h >= h_in:
        raise ValueError("H window larger than input")
    if fmap_l1_size * db > weight_l1_base - fmap_l1_base:
        raise ValueError("L1 fmap region overflow")
    if weight_l1_base + weight_l1_stride * (weight_slots - 1) + weight_l1_size > 524288:
        raise ValueError("L1 overflow: fmap slots + resident weight slots exceed 512KiB")
    if fmap_l0_size * db > 65536:
        raise ValueError("L0A overflow")
    if weight_l0_size * weight_l0_slots > 65536:
        raise ValueError("L0B overflow")
    if l0c_size * l0c_slots > 262144:
        raise ValueError("L0C overflow (chunk*l1_m accumulators)")

    @pl.jit(auto_mutex=True)
    def conv2d_pypto_pro(
        input_tensor: pl.Tensor[[batch_size, in_channels, h_in, w_in], dtype],
        weights: pl.Tensor[[out_channels, in_channels, kh, kw], dtype],
        output_tensor: pl.Tensor[[batch_size, out_channels, out_h, out_w],
                                 dtype, pl.Layout.NCHW],
    ):
        fmap_l1_type = pl.TileType(shape=[1, bk * l1_k // cin0, dilated_k_h, w_win_eff, cin0],
                                   dtype=dtype,
                                   target_memory=pl.MemorySpace.Mat,
                                   layout=pl.NC1HWC0)
        weight_l1_type = pl.TileType(shape=[bk // cin0 * kernel_dim, bn // cout0, cout0, cin0],
                                     dtype=dtype,
                                     target_memory=pl.MemorySpace.Mat,
                                     layout=pl.FRACTAL_Z)
        fmap_l0_type = pl.TileType(shape=[bm, k_l0],
                                   dtype=dtype,
                                   target_memory=pl.MemorySpace.Left,
                                   layout=pl.NZ)
        weight_l0_type = pl.TileType(shape=[k_l0, bn],
                                     dtype=dtype,
                                     target_memory=pl.MemorySpace.Right,
                                     layout=pl.ZN)
        l0c_type = pl.TileType(shape=[bm, bn], dtype=pl.DT_FP32,
                               target_memory=pl.MemorySpace.Acc, layout=pl.NZ)

        fmap_l1_buffer = pl.make_tile_group(
            type=fmap_l1_type,
            addrs=[fmap_l1_base + i * fmap_l1_size for i in range(db)],
            mutex_ids='auto', depth=db)
        # resident weight slots, laid out [c_in][c_out-in-chunk]; the cursor
        # order matches the (c_in outer, c_out inner) loop pair and realigns
        # exactly once per (o, w0) tile
        weight_l1_buffer = pl.make_tile_group(
            type=weight_l1_type,
            addrs=[weight_l1_base + i * weight_l1_stride for i in range(weight_slots)],
            mutex_ids='auto', depth=weight_slots)
        fmap_l0_buffer = pl.make_tile_group(
            type=fmap_l0_type,
            addrs=[l0_addr + i * fmap_l0_size for i in range(db)],
            mutex_ids='auto', depth=db)
        weight_l0_buffer = pl.make_tile_group(
            type=weight_l0_type,
            addrs=[l0_addr + i * weight_l0_size for i in range(weight_l0_slots)],
            mutex_ids='auto', depth=weight_l0_slots)
        # one accumulator per (M-block, c_out-tile-in-chunk); the cursor
        # consumes l0c_slots per c_in step, realigning every step
        l0c_buffer = pl.make_tile_group(
            type=l0c_type,
            addrs=[l0_addr + i * l0c_size for i in range(l0c_slots)],
            mutex_ids='auto', depth=l0c_slots)

        core_id = pl.get_block_idx()
        num_cores = pl.get_block_num()
        c_out_chunks = (c_out_tiles + chunk - 1) // chunk
        c_in_groups = c_in_tiles // l1_k

        with pl.section_cube():
            # N-dim grid: each core owns ONE c_out chunk and a private row
            # range; the chunk's weight slots are preloaded once and reused
            # across every row the core processes (weight MTE2 traffic drops
            # from c_out_chunks preloads per core to exactly one). Cores map
            # to chunks in groups of group_size; rows of a chunk split across
            # its group contiguously. Idle cores (chunk_idx >= c_out_chunks
            # or empty row ranges) fall through with zero-iteration loops.
            total_row_units = batch_size * out_h
            chunk_idx = core_id // group_size
            co_base = chunk_idx * chunk
            row_begin = (core_id % group_size) * rows_per_core
            row_end = pl.min(row_begin + rows_per_core, total_row_units)

            # preload this core's (c_in, c_out) weight slots once; weights
            # are batch- and row-independent. After the loop the cursor is
            # back at slot 0, and the row loop below consumes exactly
            # c_in_tiles*chunk slots per row (realigns every row).
            for ci in pl.range(c_in_tiles):
                for co in pl.range(chunk):
                    w_slot = weight_l1_buffer.next()   # cursor advances unconditionally
                    if (co_base + co) < c_out_tiles:   # tail chunk: skip OOB slots
                        pl.load(w_slot, weights, [(co_base + co) * bn, ci * bk, 0, 0])
                        if l0_resident:
                            # adjacent L1->L0B move: RAW pattern proven in the
                            # non-resident path (auto_mutex tracks slot deps)
                            pl.move(weight_l0_buffer.next(), w_slot, [0, 0])

            for work in pl.range(row_begin, row_end):
                b_idx = work // out_h
                o = work % out_h
                # H direction: runtime load origin + top/bottom pads
                hs = o * sh - ph
                h_load = pl.min(pl.max(hs, 0), h_clamp_max)
                d_h = hs - h_load
                d_h_bot = pl.max(d_h, 0)
                align_h = (sh - d_h_bot % sh) % sh
                pad_top = pl.max(-d_h, 0) + align_h
                pad_bottom = d_h_bot
                pos_row = (d_h_bot + align_h) // sh

                for w0 in pl.range(0, out_w, bm * l1_m):
                    # W direction at L1-M super-block granularity; with
                    # min-window the load is clamped to the input width
                    # (one full row per MTE2 load) and the right
                    # shortfall (short_win) is folded into pad_right so
                    # wo_gen still covers the whole super-block.
                    ws = w0 * sw - pw
                    w_load = pl.min(pl.max(ws, 0), w_clamp_max)
                    d_w = ws - w_load
                    d_w_bot = pl.max(d_w, 0)
                    align_w = (sw - d_w_bot % sw) % sw
                    pad_left = pl.max(-d_w, 0) + align_w
                    pad_right = d_w_bot + short_win
                    pos_col = (d_w_bot + align_w) // sw
                    wo_gen = (w_win_eff + pad_left + pad_right - dilated_k_w) // sw + 1
                    pos_m_base = pos_row * wo_gen + pos_col

                    for cg in pl.range(c_in_groups):
                        # one MTE2 load: l1_k channel groups of the wide window
                        fmap_l1 = fmap_l1_buffer.next()
                        pl.load(fmap_l1, input_tensor,
                                [b_idx, cg * l1_k * bk, h_load, w_load])
                        for gi in pl.range(l1_k):
                            group_k_base = gi * k_l1_full
                            step = cg * l1_k + gi
                            for ks in pl.range(k_slices):
                                # K_L0 split: slice the group's K domain into
                                # k_l0-sized L0A/L0B steps (pos_k / move-offset
                                # advance through the K domain)
                                pos_k = group_k_base + ks * k_l0
                                for j in pl.range(l1_m):
                                    # spatial reuse: same L1 data, M-block j
                                    pos_m = pos_m_base + j * bm
                                    mc_j = pl.min(bm, out_w - (w0 + j * bm))
                                    fmap_l0 = fmap_l0_buffer.next()
                                    pl.set_validshape(fmap_l0, [mc_j, k_l0])
                                    pl.img2col(fmap_l0, fmap_l1,
                                               config=pl.Img2ColConfig(
                                                   kernel=[kh, kw], stride=[sh, sw],
                                                   dilation=[dh, dw],
                                                   padding=[pad_top, pad_bottom,
                                                            pad_left, pad_right]),
                                               pos_m=pos_m, pos_k=pos_k)
                                    for c_out_idx in pl.range(chunk):
                                        # resident cursors advance unconditionally so
                                        # every (o, w0) tile consumes exactly one full
                                        # cycle; the tail chunk skips OOB slots only.
                                        # the same (c_in, c_out) slot spans all K
                                        # slices: address it BY INDEX so every ks
                                        # re-reads the right slot (a linear cursor
                                        # would mis-address co>0 slots at ks>0).
                                        w_l1 = weight_l1_buffer[step * chunk + c_out_idx] \
                                            if not l0_resident else weight_l1_buffer.current()
                                        l0c = l0c_buffer.next()
                                        if (co_base + c_out_idx) < c_out_tiles:
                                            if mc_j > 0:
                                                weight_l0 = weight_l0_buffer.next() \
                                                    if not l0_resident else weight_l0_buffer.current()
                                                if not l0_resident:
                                                    pl.move(weight_l0, w_l1, [ks * k_l0, 0])
                                                pl.set_validshape(l0c, [mc_j, bn])
                                                if step == 0 and ks == 0:
                                                    pl.matmul(l0c, fmap_l0, weight_l0)
                                                else:
                                                    pl.matmul_acc(l0c, l0c, fmap_l0, weight_l0)
                                                if step == c_in_tiles - 1 \
                                                        and ks == k_slices - 1:
                                                    # accumulator complete on the last
                                                    # c_in step / K slice; store with
                                                    # this handle
                                                    pl.store(output_tensor, l0c,
                                                             [b_idx, (co_base + c_out_idx) * bn,
                                                              o, w0 + j * bm])

    return conv2d_pypto_pro




def torch_dtype(conv_params: ConvParams):
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    dt = dtype_map.get(conv_params.dtype)
    if dt is None:
        raise ValueError(f"unsupported dtype: {conv_params.dtype}")
    return dt


def generate_inputs(conv_params: ConvParams):
    h, w = conv_params.input_shape
    f_h, f_w = conv_params.kernel_size
    out_h, out_w = output_hw(conv_params)
    torch_dt = torch_dtype(conv_params)
    input_tensor = torch.randn(conv_params.batch_size, conv_params.in_channels, h, w,
                               dtype=torch_dt, device="npu")
    weights = torch.randn(conv_params.out_channels, conv_params.in_channels, f_h, f_w,
                          dtype=torch_dt, device="npu")
    output_tensor = torch.empty(conv_params.batch_size, conv_params.out_channels, out_h, out_w,
                                dtype=torch_dt, device="npu")
    return input_tensor, weights, output_tensor


def generate_golden(input_tensor, weights, conv_params: ConvParams):
    return torch.nn.functional.conv2d(
        input_tensor, weights,
        stride=tuple(conv_params.stride), padding=tuple(conv_params.padding),
        dilation=tuple(conv_params.dilation), groups=conv_params.groups)


def run_case(device_id, case_json, kernel_builder=make_conv2d_kernel, **builder_kwargs):
    torch_npu.npu.set_device(device_id)
    conv_params = ConvParams(
        batch_size=case_json["batch_size"],
        input_shape=case_json["input_shape"],
        in_channels=case_json["in_channels"],
        out_channels=case_json["out_channels"],
        kernel_size=case_json["kernel_size"],
        stride=case_json["stride"],
        padding=case_json["padding"],
        dilation=case_json["dilation"],
        groups=case_json["groups"],
        dtype=case_json["dtype"],
        tile_shape=case_json["tile_shape"],
        core_num=case_json["core_num"],
    )
    input_tensor, weights, output_tensor = generate_inputs(conv_params)
    golden = generate_golden(input_tensor, weights, conv_params)
    torch.npu.synchronize()

    conv2d_pypto_pro = kernel_builder(conv_params, **builder_kwargs)
    conv2d_pypto_pro[conv_params.core_num](input_tensor, weights, output_tensor)
    torch.npu.synchronize()

    torch.testing.assert_close(output_tensor.cpu(), golden.cpu(), atol=0.01, rtol=0.01)
    return True
