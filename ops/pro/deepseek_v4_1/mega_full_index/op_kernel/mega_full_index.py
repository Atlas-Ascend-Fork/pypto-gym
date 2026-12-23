# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DeepSeek V4.1 layer-20 Indexer fused operator (PyPTO-Pro).

One MIX kernel performs Query/Weight projection, Key projection+postprocess,
combined-cache unpack and Quant-Lightning-Indexer scoring/TopK/candidates.
Public entry: ``mega_full_index`` / ``prepare_mega_full_index``.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from inspect import Parameter, Signature
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pypto_pro.language as pl
import torch
import torch_npu
from pypto_pro.language.typing._tiling import tiling_instance_to_bytes
from pypto_pro.runtime.tilingkey import TilingKeyField

try:
    from . import mega_k as _mega_k
    from .mega_aux import run_unpack_phase
    from .mega_qli import run_qli_phase
    from .mega_qw import run_qw_phase
except ImportError:
    import mega_k as _mega_k
    from mega_aux import run_unpack_phase
    from mega_qli import run_qli_phase
    from mega_qw import run_qw_phase
make_fused_kernel_dynamic = _mega_k.make_fused_kernel_dynamic
U8 = pl.DT_UINT8
I64 = pl.DT_INT64
F32 = pl.DT_FP32
BF16 = pl.DT_BF16
FRACTAL_NZ = 29
DIM = 5120
QLORA = 1280
N_HEADS = 32
D = 128
DR = 64
HB_K = 16
SPLIT_W_TILES = 12
TOPK = 512
CANDIDATE_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8
PAGE_SIZE = 128
GROUP_SIZE = 8
WORKERS = 32
VECTOR_WORKERS = 64
_K_PHASE_1 = make_fused_kernel_dynamic(1, False)
_K_PHASE_0 = make_fused_kernel_dynamic(0, True)
if TYPE_CHECKING:
    STORAGE_MODE = 0


def _compute_tiling_and_plan_step_12(self):
    """Execute the step phase in its original operation order."""
    count = CANDIDATE_BLOCKS
    fused = count if self.select_width and 0 < count <= 8192 else 0
    offset_present = self.inputs["output_idx_offset"] is not None
    flags = (
        1
        | 2
        | (4 if offset_present else 0)
        | (8 if fused > 0 else 0)
        | (16 if count > 0 and fused == 0 else 0)
        | (32 if self.select_width else 0)
        | 64
    )
    total_tiles = (self.max_k + 127) // 128
    return SimpleNamespace(
        batches=self.batches,
        count=count,
        flags=flags,
        fused=fused,
        inp=self.inputs,
        max_k=self.max_k,
        t=self.t,
        total_tiles=total_tiles,
    )


def _compute_tiling_and_plan_step_13(self):
    """Execute the step phase in its original operation order."""
    phase_12 = _compute_tiling_and_plan_step_12(self)
    return (phase_12.batches, phase_12.count, phase_12.flags, phase_12.fused, phase_12)


def _compute_tiling_and_plan_step_14(batches, phase_12, self):
    """Execute the step phase in its original operation order."""
    qgroups = (self.seq_rows + 7) // 8
    groups = batches * qgroups
    split = max(1, min(phase_12.total_tiles, max(1, self.blocks // max(1, groups))))
    self.split = split
    plan_list, plan_elems = _build_plan_list(
        phase_12.t,
        batches,
        self.seq_rows,
        phase_12.max_k,
        split,
        self.blocks,
        self.blocks * 2,
    )
    self.plan_tensor = torch.tensor(
        plan_list, dtype=torch.int32, device=phase_12.inp["x"].device
    )
    return (phase_12.inp, phase_12.max_k, plan_elems, phase_12.t)


def _compute_tiling_and_plan_step_15(self):
    """Execute the step phase in its original operation order."""
    batches, count, flags, fused, phase_12 = _compute_tiling_and_plan_step_13(self)
    inp, max_k, plan_elems, t = _compute_tiling_and_plan_step_14(
        batches, phase_12, self
    )
    cols = max_k
    index_off = _align512(t * cols * 2)
    aux_off = index_off + 512
    aux_cols = (max_k + 7) // 8
    if fused > 0:
        end = aux_off + 512
    else:
        end = aux_off + _align512(t * aux_cols * 2)
    self.selection_parts = max(1, 2 * self.blocks // t) if max_k >= 65536 else 1
    self.histogram_offset = end
    if self.selection_parts > 1:
        end += t * self.selection_parts * 256 * 8
    return SimpleNamespace(
        aux_cols=aux_cols,
        aux_off=aux_off,
        batches=batches,
        cols=cols,
        count=count,
        end=end,
        flags=flags,
        index_off=index_off,
        inp=inp,
        max_k=max_k,
        plan_elems=plan_elems,
        t=t,
    )


def _compute_tiling_and_plan_step_16(self):
    """Execute the step phase in its original operation order."""
    phase_15 = _compute_tiling_and_plan_step_15(self)
    return (
        phase_15.aux_cols,
        phase_15.aux_off,
        phase_15.batches,
        phase_15.cols,
        phase_15,
    )


def _compute_tiling_and_plan_step_17(phase_15):
    """Execute the step phase in its original operation order."""
    return (
        phase_15.count,
        phase_15.end,
        phase_15.flags,
        phase_15.index_off,
        phase_15.inp,
    )


def _compute_tiling_and_plan_step_18_tiling_fields_3(batches, self, t):
    """Build the tiling fields record."""
    return {
        "t": t,
        "pages": self.pages,
        "softmax_scale": 1.0 / 64.0,
        "eps": 1e-20,
        "rows": t,
        "batches": batches,
    }


def _compute_tiling_and_plan_step_18_tiling_fields_4(max_k, self, t):
    """Build the tiling fields record."""
    return {
        "max_q": t,
        "max_k": max_k,
        "page_size": PAGE_SIZE,
        "cache_page_stride": self.cache_page_stride,
        "scale_page_stride": self.scale_page_stride,
        "k_rows": (self.pages - 1) * (self.cache_page_stride // 64) + 128
        if self.storage_mode == 0
        else self.pages * 128,
    }


def _compute_tiling_and_plan_step_18_tiling_fields_5(self):
    """Build the tiling fields record."""
    return {
        "s_rows": (self.pages - 1) * (self.scale_page_stride // 4) + 128
        if self.storage_mode == 0
        else self.pages * 128,
        "k_page_stride": self.cache_page_stride // 64
        if self.storage_mode == 0
        else 128,
        "ks_page_stride": self.scale_page_stride // 4
        if self.storage_mode == 0
        else 128,
        "k_stride": 64,
        "ks_stride": 4,
        "table_cols": self.table_cols,
    }


def _compute_tiling_and_plan_step_18_tiling_fields_6(count, flags, plan_elems, self):
    """Build the tiling fields record."""
    return {
        "cube": self.blocks,
        "vector_workers": self.blocks * 2,
        "plan_elems": plan_elems,
        "capacity": count,
        "flags": flags,
        "cmp_ratio": 1,
    }


def _compute_tiling_and_plan_step_18_tiling_fields_7(
    aux_cols, aux_off, cols, index_off
):
    """Build the tiling fields record."""
    return {
        "ws_scores": 0,
        "ws_index_map": index_off,
        "ws_partial": aux_off,
        "score_cols": cols,
        "aux_cols": aux_cols,
        "topk": TOPK,
    }


def _compute_tiling_and_plan_step_18_tiling_fields_8(self):
    """Build the tiling fields record."""
    return {
        "selection_parts": self.selection_parts,
        "histogram_offset": self.histogram_offset,
    }


def _compute_tiling_and_plan_step_18(self):
    """Execute the step phase in its original operation order."""
    aux_cols, aux_off, batches, cols, phase_15 = _compute_tiling_and_plan_step_16(self)
    count, end, flags, index_off, inp = _compute_tiling_and_plan_step_17(phase_15)
    self.qli_ws = torch.empty((end,), dtype=torch.uint8, device=inp["x"].device)
    self.tiling = MegaTiling(
        **_compute_tiling_and_plan_step_18_tiling_fields_3(batches, self, phase_15.t),
        **_compute_tiling_and_plan_step_18_tiling_fields_4(
            phase_15.max_k, self, phase_15.t
        ),
        **_compute_tiling_and_plan_step_18_tiling_fields_5(self),
        **_compute_tiling_and_plan_step_18_tiling_fields_6(
            count, flags, phase_15.plan_elems, self
        ),
        **_compute_tiling_and_plan_step_18_tiling_fields_7(
            aux_cols, aux_off, cols, index_off
        ),
        **_compute_tiling_and_plan_step_18_tiling_fields_8(self),
    )


def _build_args_step_19(self):
    """Execute the step phase in its original operation order."""
    wqb = self.inputs["wqb"]
    if wqb.dtype == torch.uint8:
        wqb_arg = wqb.view(torch.float8_e4m3fn)
    else:
        wqb_arg = wqb
    dwqb = self.inputs["descale_wqb"]
    if dwqb.dtype == torch.uint8:
        dwqb_arg = dwqb.view(torch.float8_e8m0fnu)
    else:
        dwqb_arg = dwqb
    _qli_k = (
        self.key_staging.data_ptr()
        if self.storage_mode == 1
        else self.inputs["k_cache"].data_ptr()
    )
    _qli_ks = (
        self.scale_staging.data_ptr()
        if self.storage_mode == 1
        else self.inputs["k_scale_cache"].data_ptr()
    )
    qli_k_arg = (
        self.key_staging.view(torch.uint8)
        if self.storage_mode == 1
        else self.inputs["k_cache"].view(torch.uint8)
    )
    return (dwqb_arg, self.inputs, self.outputs, qli_k_arg, wqb_arg)


def _build_args_step_20(self):
    """Execute the step phase in its original operation order."""
    dwqb_arg, inp, out, qli_k_arg, wqb_arg = _build_args_step_19(self)
    qli_ks_arg = (
        self.scale_staging.view(torch.uint8)
        if self.storage_mode == 1
        else inp["k_scale_cache"].view(torch.uint8)
    )
    cache_arg = inp["k_cache"].view(torch.uint8)
    scale_cache_arg = (
        self.dummy if self.storage_mode == 1 else inp["k_scale_cache"].view(torch.uint8)
    )
    offset_arg = (
        inp["output_idx_offset"].view(torch.uint8)
        if inp["output_idx_offset"] is not None
        else self.dummy
    )
    self.workspaces = _Workspaces(
        score_keys=self.qli_ws[: self.t * self.max_k * 2],
        projected_key=self.projected,
        query_partials=self.qws,
        key_staging=self.key_staging,
        scale_staging=self.scale_staging,
    )
    return SimpleNamespace(
        cache_arg=cache_arg,
        dwqb_arg=dwqb_arg,
        inp=inp,
        offset_arg=offset_arg,
        out=out,
        qli_k_arg=qli_k_arg,
        qli_ks_arg=qli_ks_arg,
        scale_cache_arg=scale_cache_arg,
        wqb_arg=wqb_arg,
    )


def _build_args_step_21(self):
    """Execute the step phase in its original operation order."""
    phase_20 = _build_args_step_20(self)
    return (
        phase_20.cache_arg,
        phase_20.dwqb_arg,
        phase_20.inp,
        phase_20.offset_arg,
        phase_20,
    )


def _build_args_step_22(phase_20):
    """Execute the step phase in its original operation order."""
    return (
        phase_20.out,
        phase_20.qli_k_arg,
        phase_20.qli_ks_arg,
        phase_20.scale_cache_arg,
        phase_20.wqb_arg,
    )


def _pack_kernel_args_step_23_step_1(self):
    """Execute the step phase in its original operation order."""
    self.argument_tensors = self.args[:36]
    pointer_indices = [
        0,
        1,
        4,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
    ]
    addresses = [self.argument_tensors[i].data_ptr() for i in pointer_indices]
    self.argument_descriptor = pl.make_list_tensor_desc(addresses).to(
        self.inputs["x"].device
    )
    data = bytearray(tiling_instance_to_bytes(self.tiling))
    return data


def _pack_kernel_args_step_23(self):
    """Execute the step phase in its original operation order."""
    data = _pack_kernel_args_step_23_step_1(self)
    return data


def _build_args_argument_batch_9(dwqb_arg, inp, wqb_arg):
    """Build the argument batch record."""
    return [
        inp["x"].view(torch.uint8),
        inp["qr"].view(torch.uint8),
        wqb_arg,
        inp["ww"],
        inp["descale_qr"].view(torch.uint8),
        dwqb_arg,
    ]


def _build_args_argument_batch_10(inp, out, self):
    """Build the argument batch record."""
    return [
        inp["q_rope_sin"].view(torch.uint8),
        inp["q_rope_cos"].view(torch.uint8),
        out[0].view(torch.uint8),
        out[1].view(torch.uint8),
        out[2].view(torch.uint8),
        self.qws.view(torch.uint8),
    ]


def _build_args_argument_batch_11(inp):
    """Build the argument batch record."""
    return [
        inp["latent"].view(torch.uint8),
        inp["wk"],
        inp["norm_weight"].view(torch.uint8),
        inp["k_rope_sin"].view(torch.uint8),
        inp["k_rope_cos"].view(torch.uint8),
        inp["cache_index"].view(torch.uint8),
    ]


def _build_args_argument_batch_12(cache_arg, qli_k_arg, scale_cache_arg, self):
    """Build the argument batch record."""
    return [
        cache_arg,
        scale_cache_arg,
        self.projected.view(torch.uint8),
        self.key_staging.view(torch.uint8) if self.storage_mode == 1 else self.dummy,
        self.scale_staging.view(torch.uint8) if self.storage_mode == 1 else self.dummy,
        qli_k_arg,
    ]


def _build_args_argument_batch_13(inp, offset_arg, qli_ks_arg):
    """Build the argument batch record."""
    return [
        qli_ks_arg,
        inp["cu_seqlens_q"].view(torch.uint8),
        inp["seqused_q"].view(torch.uint8),
        inp["seqused_k"].view(torch.uint8),
        inp["block_table"].view(torch.uint8),
        offset_arg,
    ]


def _build_args_argument_batch_14(self):
    """Build the argument batch record."""
    return [
        self.plan_tensor.view(torch.uint8),
        self.indices.view(torch.uint8),
        self.values_buf.view(torch.uint8),
        self.candidates.view(torch.uint8),
        self.lengths.view(torch.uint8),
        self.qli_ws.view(torch.uint8),
    ]


def _build_args_argument_batch_15(self):
    """Build the argument batch record."""
    return [
        self.tiling.t,
        self.tiling.pages,
        self.tiling.cache_page_stride,
        self.tiling.scale_page_stride,
        self.tiling.softmax_scale,
        self.tiling.eps,
    ]


def _build_args_argument_batch_16(self):
    """Build the argument batch record."""
    return [
        self.tiling.rows,
        self.tiling.batches,
        self.tiling.max_q,
        self.tiling.max_k,
        self.tiling.page_size,
        self.tiling.k_rows,
    ]


def _build_args_argument_batch_17(self):
    """Build the argument batch record."""
    return [
        self.tiling.s_rows,
        self.tiling.k_page_stride,
        self.tiling.ks_page_stride,
        self.tiling.k_stride,
        self.tiling.ks_stride,
        self.tiling.table_cols,
    ]


def _build_args_argument_batch_18(self):
    """Build the argument batch record."""
    return [
        self.tiling.cube,
        self.tiling.vector_workers,
        self.tiling.plan_elems,
        self.tiling.capacity,
        self.tiling.flags,
        self.tiling.cmp_ratio,
    ]


def _build_args_argument_batch_19(self):
    """Build the argument batch record."""
    return [
        self.tiling.ws_scores,
        self.tiling.ws_index_map,
        self.tiling.ws_partial,
        self.tiling.score_cols,
        self.tiling.aux_cols,
        self.tiling.topk,
    ]


def _build_args_argument_batch_20(self):
    """Build the argument batch record."""
    return [self.selection_parts, self.histogram_offset]


class MegaKey:
    """Compile-time specialization: storage mode and selected TopK width."""

    STORAGE_MODE = TilingKeyField(bits=1, values=[0, 1])
    SELECT_WIDTH = TilingKeyField(
        bits=4, values=[0, 256, 512, 1024, 1536, 2048, 4096, 8192, 16384]
    )
    RETURN_VALUES = TilingKeyField(bits=1, values=[0, 1])


@dataclass
class MegaTiling:
    t: int
    pages: int
    cache_page_stride: int
    scale_page_stride: int
    softmax_scale: float
    eps: float
    rows: int
    batches: int
    max_q: int
    max_k: int
    page_size: int
    k_rows: int
    s_rows: int
    k_page_stride: int
    ks_page_stride: int
    k_stride: int
    ks_stride: int
    table_cols: int
    cube: int
    vector_workers: int
    plan_elems: int
    capacity: int
    flags: int
    cmp_ratio: int
    ws_scores: int
    ws_index_map: int
    ws_partial: int
    score_cols: int
    aux_cols: int
    topk: int
    selection_parts: int
    histogram_offset: int


def _full_index_step_1(buffers, dwqb, tiling, wqb, ww):
    """Execute the step phase in its original operation order."""
    run_qw_phase(
        pl.make_tuple(
            x_ptr=pl.dynamic_input_ptr(buffers, 0),
            qr_ptr=pl.dynamic_input_ptr(buffers, 1),
            wqb=wqb,
            ww=ww,
            descale_qr_ptr=pl.dynamic_input_ptr(buffers, 2),
            descale_wqb=dwqb,
            rope_sin_ptr=pl.dynamic_input_ptr(buffers, 3),
        ),
        pl.make_tuple(
            rope_cos_ptr=pl.dynamic_input_ptr(buffers, 4),
            q_ptr=pl.dynamic_input_ptr(buffers, 5),
            descale_q_ptr=pl.dynamic_input_ptr(buffers, 6),
            w_ptr=pl.dynamic_input_ptr(buffers, 7),
            workspace_ptr=pl.dynamic_input_ptr(buffers, 8),
            t_live=tiling.t,
            softmax_scale=tiling.softmax_scale,
        ),
    )
    latent = pl.make_tensor(
        pl.dynamic_input_ptr(buffers, 9), [tiling.t, 512], dtype=BF16
    )
    gamma = pl.make_tensor(pl.dynamic_input_ptr(buffers, 10), [1, 128], dtype=F32)
    krs = pl.make_tensor(pl.dynamic_input_ptr(buffers, 11), [64, 64], dtype=F32)
    krc = pl.make_tensor(pl.dynamic_input_ptr(buffers, 12), [64, 64], dtype=F32)
    cache_index = pl.make_tensor(
        pl.dynamic_input_ptr(buffers, 13), [tiling.t], dtype=I64
    )
    projected = pl.make_tensor(
        pl.dynamic_input_ptr(buffers, 16), [tiling.t, 128], dtype=BF16
    )
    cache_k = pl.make_tensor(pl.dynamic_input_ptr(buffers, 14), [71303168], dtype=U8)
    return pl.make_tuple(
        cache_index=cache_index,
        cache_k=cache_k,
        gamma=gamma,
        krc=krc,
        krs=krs,
        latent=latent,
        projected=projected,
    )


def _full_index_step_2(buffers, dwqb, tiling, wk, wqb, ww):
    """Execute the step phase in its original operation order."""
    phase_1 = _full_index_step_1(buffers, dwqb, tiling, wqb, ww)
    if STORAGE_MODE == 1:
        scale_k = pl.make_tensor(pl.dynamic_input_ptr(buffers, 14), [4194304], dtype=U8)
    else:
        scale_k = pl.make_tensor(pl.dynamic_input_ptr(buffers, 15), [4194304], dtype=U8)
    key_data = pl.make_tuple(
        latent=phase_1.latent,
        wk=wk,
        gamma=phase_1.gamma,
        rope_sin=phase_1.krs,
        rope_cos=phase_1.krc,
        cache_index=phase_1.cache_index,
        cache=phase_1.cache_k,
    )
    return pl.make_tuple(
        key_data=key_data, projected=phase_1.projected, scale_k=scale_k
    )


def _full_index_step_3(buffers, dwqb, tiling, wk, wqb, ww):
    """Execute the step phase in its original operation order."""
    stage_record_1 = _full_index_step_2(buffers, dwqb, tiling, wk, wqb, ww)
    key_config = pl.make_tuple(
        scale_cache=stage_record_1.scale_k,
        projected=stage_record_1.projected,
        t_rows=tiling.t,
        page_stride=tiling.cache_page_stride,
        scale_page_stride=tiling.scale_page_stride,
        epsilon=tiling.eps,
    )
    if STORAGE_MODE == 1:
        _K_PHASE_1(stage_record_1.key_data, key_config)
    else:
        _K_PHASE_0(stage_record_1.key_data, key_config)
    with pl.section_cube():
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    if STORAGE_MODE == 1:
        run_unpack_phase(
            pl.dynamic_input_ptr(buffers, 14),
            pl.dynamic_input_ptr(buffers, 17),
            pl.dynamic_input_ptr(buffers, 18),
            tiling.pages,
            tiling.cache_page_stride,
        )
        with pl.section_cube():
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        with pl.section_vector():
            pl.system.bar_all()
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _indexer_data(buffers, tiling):
    return pl.make_tuple(
        q=pl.dynamic_input_ptr(buffers, 5),
        k=pl.dynamic_input_ptr(buffers, 19),
        w=pl.dynamic_input_ptr(buffers, 7),
        qs=pl.dynamic_input_ptr(buffers, 6),
        ks=pl.dynamic_input_ptr(buffers, 20),
        cu_q=pl.dynamic_input_ptr(buffers, 21),
        cu_k=pl.dynamic_input_ptr(buffers, 21),
        used_q=pl.dynamic_input_ptr(buffers, 22),
        used_k=pl.dynamic_input_ptr(buffers, 23),
        residual=pl.dynamic_input_ptr(buffers, 21),
        table=pl.dynamic_input_ptr(buffers, 24),
        offset=pl.dynamic_input_ptr(buffers, 25),
        plan=pl.dynamic_input_ptr(buffers, 26),
        indices=pl.dynamic_input_ptr(buffers, 27),
        values=pl.dynamic_input_ptr(buffers, 28),
        candidates=pl.dynamic_input_ptr(buffers, 29),
        lengths=pl.dynamic_input_ptr(buffers, 30),
        workspace=pl.dynamic_input_ptr(buffers, 31),
        rows=tiling.rows,
        batches=tiling.batches,
        max_q=tiling.max_q,
        max_k=tiling.max_k,
    )


def _indexer_geometry(buffers, tiling):
    return pl.make_tuple(
        page_size=tiling.page_size,
        k_rows=tiling.k_rows,
        s_rows=tiling.s_rows,
        k_page_stride=tiling.k_page_stride,
        ks_page_stride=tiling.ks_page_stride,
        k_stride=tiling.k_stride,
        ks_stride=tiling.ks_stride,
        table_cols=tiling.table_cols,
        cube=tiling.cube,
        vector_workers=tiling.vector_workers,
        plan_elems=tiling.plan_elems,
        capacity=tiling.capacity,
        flags=tiling.flags,
        cmp_ratio=tiling.cmp_ratio,
        topk=tiling.topk,
        ws_scores=tiling.ws_scores,
        ws_index_map=tiling.ws_index_map,
        ws_partial=tiling.ws_partial,
        score_cols=tiling.score_cols,
        aux_cols=tiling.aux_cols,
        selection_parts=tiling.selection_parts,
        histogram_offset=tiling.histogram_offset,
    )


def _run_indexer(buffers, tiling):
    run_qli_phase(_indexer_data(buffers, tiling), _indexer_geometry(buffers, tiling))


@pl.jit(arch="3510", auto_mutex=True, tiling_key=MegaKey)
def mega_full_index_kernel(
    buffers: pl.Ptr[U8],
    wqb: pl.Tensor[[4096, QLORA], pl.DT_FP8E4M3FN, pl.NZ],
    ww: pl.Tensor[[N_HEADS, DIM], pl.DT_BF16, pl.NZ],
    dwqb: pl.Tensor[[4096, 20, 2], pl.DT_FP8E8M0],
    wk: pl.Tensor[[128, 512], pl.DT_BF16, pl.NZ],
    tiling: MegaTiling,
):
    _full_index_step_3(buffers, dwqb, tiling, wk, wqb, ww)
    _run_indexer(buffers, tiling)


def _align512(value):
    return (value + 511) // 512 * 512


def _device_blocks(device):
    """Use the current stream's Cube and Vector quotas for MIX scheduling."""
    with torch.npu.device(device):
        limit = torch_npu.npu.get_stream_limit(torch.npu.current_stream(device))
    cube = int(limit["cube_core_num"])
    vector = int(limit["vector_core_num"])
    blocks = min(cube, vector // 2)
    if blocks < 1:
        raise RuntimeError("mega_full_index requires available AIC/AIV resources")
    return blocks


def _validate_input_devices(inputs_record):
    """Require every provided input tensor to share one NPU device."""
    tensors = [
        inputs_record.x,
        inputs_record.qr,
        inputs_record.wqb,
        inputs_record.ww,
        inputs_record.descale_qr,
        inputs_record.descale_wqb,
        inputs_record.q_rope_sin,
        inputs_record.q_rope_cos,
        inputs_record.latent,
        inputs_record.wk,
        inputs_record.norm_weight,
        inputs_record.k_rope_sin,
        inputs_record.k_rope_cos,
        inputs_record.k_cache,
        inputs_record.cache_index,
        inputs_record.cu_seqlens_q,
        inputs_record.seqused_q,
        inputs_record.seqused_k,
        inputs_record.block_table,
    ]
    if inputs_record.output_idx_offset is not None:
        tensors.append(inputs_record.output_idx_offset)
    if inputs_record.metadata is not None:
        tensors.append(inputs_record.metadata)
    if inputs_record.k_scale_cache is not None:
        tensors.append(inputs_record.k_scale_cache)
    if not all((t.device.type == "npu" for t in tensors)):
        raise ValueError("mega_full_index is NPU-only; all tensors must be on npu")
    if len({t.device for t in tensors}) != 1:
        raise ValueError("all mega_full_index inputs must be on the same device")


def _validate_combined_cache(inputs_record):
    """Validate the combined value/scale cache layout."""
    if inputs_record.k_scale_cache is not None:
        raise ValueError("k_scale_cache must be None when storage_mode=1")
    if inputs_record.k_cache.ndim != 3 or tuple(inputs_record.k_cache.shape[1:]) != (
        16,
        544,
    ):
        raise ValueError("mode 1 k_cache must have shape [P,16,544]")
    if inputs_record.k_cache.shape[0] < 1:
        raise ValueError("k_cache must contain at least one page")
    if (
        inputs_record.k_cache.stride(2) != 1
        or inputs_record.k_cache.stride(1) != 544
        or inputs_record.k_cache.stride(0) < 8704
    ):
        raise ValueError("mode 1 k_cache requires contiguous page interiors")


def _validate_separate_cache(inputs_record):
    """Validate separate value and scale cache layouts."""
    if inputs_record.k_scale_cache is None:
        raise ValueError("storage_mode=0 requires k_scale_cache")
    for name, tensor, width in (
        ("k_cache", inputs_record.k_cache, 64),
        ("k_scale_cache", inputs_record.k_scale_cache, 4),
    ):
        if tensor.dtype != torch.uint8:
            raise TypeError(f"{name} must be UINT8")
        if tensor.ndim != 4 or tuple(tensor.shape[1:]) != (128, 1, width):
            raise ValueError(f"{name} must have shape [P,128,1,{width}]")
        if (
            tuple(tensor.stride()[1:]) != (width, width, 1)
            or tensor.stride(0) < 128 * width
        ):
            raise ValueError(f"{name} requires contiguous page interiors")
        if tensor.stride(0) % width:
            raise ValueError(f"{name} page stride must be divisible by {width} bytes")
    if (
        inputs_record.k_scale_cache.shape[0] != inputs_record.k_cache.shape[0]
        or inputs_record.k_scale_cache.device != inputs_record.k_cache.device
    ):
        raise ValueError("K and scale caches must share page count and device")


def _validate_cache_inputs(inputs_record, storage_mode):
    """Validate the selected cache storage contract."""
    if inputs_record.k_cache.dtype != torch.uint8:
        raise TypeError("k_cache must be UINT8")
    if storage_mode == 1:
        _validate_combined_cache(inputs_record)
    elif storage_mode == 0:
        _validate_separate_cache(inputs_record)
    else:
        raise ValueError("storage_mode must be 0 or 1")


def _validate_query_inputs(inputs_record):
    """Validate query projection tensor shapes and storage types."""
    if (
        inputs_record.x.dtype != torch.bfloat16
        or inputs_record.x.ndim != 2
        or inputs_record.x.shape[1] != DIM
    ):
        raise ValueError(f"x must be [T,{DIM}] bfloat16")
    if (
        inputs_record.qr.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or inputs_record.qr.ndim != 2
        or inputs_record.qr.shape[1] != QLORA
    ):
        raise ValueError(f"qr must be [T,{QLORA}] E4M3/uint8")
    if tuple(inputs_record.wqb.shape) != (
        4096,
        QLORA,
    ) or inputs_record.wqb.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(f"wqb must be [4096,{QLORA}] E4M3/uint8")
    for name in ("x", "qr", "wqb"):
        if not getattr(inputs_record, name).is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def _validate_weight_inputs(inputs_record):
    """Validate weight, scale and query rotation tensors."""
    if (
        tuple(inputs_record.ww.shape) != (N_HEADS, DIM)
        or inputs_record.ww.dtype != torch.bfloat16
    ):
        raise ValueError(f"ww must be [{N_HEADS},{DIM}] bfloat16")
    if (
        tuple(inputs_record.descale_qr.shape) != (inputs_record.qr.shape[0], 20, 2)
        or inputs_record.descale_qr.dtype != torch.uint8
    ):
        raise ValueError("descale_qr must be [T,20,2] uint8")
    if (
        tuple(inputs_record.descale_wqb.shape) != (4096, 20, 2)
        or inputs_record.descale_wqb.dtype != torch.uint8
    ):
        raise ValueError("descale_wqb must be [4096,20,2] uint8")
    for name, tensor in (
        ("q_rope_sin", inputs_record.q_rope_sin),
        ("q_rope_cos", inputs_record.q_rope_cos),
    ):
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != (
            inputs_record.qr.shape[0],
            DR,
        ):
            raise ValueError(f"{name} must be [T,{DR}] float32")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    for name in ("ww", "descale_qr", "descale_wqb"):
        if not getattr(inputs_record, name).is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def _validate_key_inputs(inputs_record):
    """Validate key projection tensors and packed weight formats."""
    if (
        inputs_record.latent.dtype != torch.bfloat16
        or inputs_record.latent.ndim != 2
        or inputs_record.latent.shape[1] != 512
    ):
        raise ValueError("latent must be [T,512] bfloat16")
    if (
        tuple(inputs_record.wk.shape) != (128, 512)
        or inputs_record.wk.dtype != torch.bfloat16
    ):
        raise ValueError("wk must be [128,512] bfloat16")
    if inputs_record.norm_weight.dtype != torch.float32 or tuple(
        inputs_record.norm_weight.shape
    ) != (128,):
        raise ValueError("norm_weight must be float32 [128]")
    for name, tensor in (
        ("k_rope_sin", inputs_record.k_rope_sin),
        ("k_rope_cos", inputs_record.k_rope_cos),
    ):
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != (
            inputs_record.qr.shape[0],
            DR,
        ):
            raise ValueError(f"{name} must be [T,{DR}] float32")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if inputs_record.cache_index.dtype != torch.int64 or tuple(
        inputs_record.cache_index.shape
    ) != (inputs_record.qr.shape[0],):
        raise ValueError("cache_index must be int64 [T]")
    if (
        torch_npu.get_npu_format(inputs_record.wqb) != FRACTAL_NZ
        or torch_npu.get_npu_format(inputs_record.ww) != FRACTAL_NZ
        or torch_npu.get_npu_format(inputs_record.wk) != FRACTAL_NZ
    ):
        raise ValueError("wqb, ww and wk must be FRACTAL_NZ")
    for name in ("latent", "wk", "norm_weight", "cache_index"):
        if not getattr(inputs_record, name).is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def _validate_sequence_inputs(inputs_record):
    """Validate runtime sequence lengths and optional output metadata."""
    cu = inputs_record.cu_seqlens_q
    if cu is None or (cu.dtype, cu.ndim) != (torch.int32, 1):
        raise ValueError("cu_seqlens_q is required (int32 [B+1])")
    if not cu.is_contiguous():
        raise ValueError("cu_seqlens_q must be contiguous")
    for name, length in (
        ("seqused_q", inputs_record.seqused_q),
        ("seqused_k", inputs_record.seqused_k),
    ):
        if length is None:
            raise ValueError(f"{name} must be contiguous int32 [B]")
        if (
            length.dtype != torch.int32
            or not length.is_contiguous()
            or tuple(length.shape) != (inputs_record.cu_seqlens_q.numel() - 1,)
        ):
            raise ValueError(f"{name} must be contiguous int32 [B]")
    table = inputs_record.block_table
    if table is None or (table.ndim, table.dtype) != (2, torch.int32):
        raise ValueError("block_table is required (int32 [B,max_pages])")
    if not table.is_contiguous():
        raise ValueError("block_table must be contiguous")
    if inputs_record.metadata is not None:
        if (
            tuple(inputs_record.metadata.shape) != (1024,)
            or inputs_record.metadata.dtype != torch.int32
            or (not inputs_record.metadata.is_contiguous())
        ):
            raise ValueError("metadata must be contiguous int32 [1024]")
    if inputs_record.output_idx_offset is not None:
        if (
            tuple(inputs_record.output_idx_offset.shape)
            != (inputs_record.qr.shape[0], 1)
            or inputs_record.output_idx_offset.dtype != torch.int32
            or (not inputs_record.output_idx_offset.is_contiguous())
        ):
            raise ValueError("output_idx_offset must be contiguous int32 [T,1]")


def _validate_inputs(inputs_record, storage_mode):
    """Apply the full input contract before preparing a device launch."""
    _validate_input_devices(inputs_record)
    _validate_cache_inputs(inputs_record, storage_mode)
    _validate_query_inputs(inputs_record)
    _validate_weight_inputs(inputs_record)
    _validate_key_inputs(inputs_record)
    _validate_sequence_inputs(inputs_record)


def _build_plan_list_step_9(
    batches, qgroups, rows, split, total_tiles, vector_workers, workers
):
    """Execute the step phase in its original operation order."""
    shard_tiles = (total_tiles + split - 1) // split if split > 0 else 0
    tasks = batches * qgroups * split
    task_base = 1 + 3 * rows + 2 * vector_workers + 2 * workers
    plan = [0] * (task_base + 8 * tasks)
    rpw = rows // vector_workers
    extra = rows % vector_workers
    for core in range(vector_workers):
        first = core * rpw + min(core, extra)
        cnt = rpw + (1 if core < extra else 0)
        plan[1 + 3 * rows + 2 * core] = first
        plan[1 + 3 * rows + 2 * core + 1] = first + cnt
    tpw = tasks // workers
    ext = tasks % workers
    for core in range(workers):
        first = core * tpw + min(core, ext)
        cnt = tpw + (1 if core < ext else 0)
        plan[1 + 3 * rows + 2 * vector_workers + 2 * core] = first
        plan[1 + 3 * rows + 2 * vector_workers + 2 * core + 1] = first + cnt
    return SimpleNamespace(
        ext=ext,
        first=first,
        plan=plan,
        shard_tiles=shard_tiles,
        task_base=task_base,
        tasks=tasks,
        tpw=tpw,
    )


def _build_plan_list_step_10(
    batches, max_k, rows, seq_rows, split, vector_workers, workers
):
    """Execute the step phase in its original operation order."""
    qgroups = (seq_rows + 7) // 8
    tile_n = 128
    total_tiles = (max_k + tile_n - 1) // tile_n
    phase_9 = _build_plan_list_step_9(
        batches, qgroups, rows, split, total_tiles, vector_workers, workers
    )
    return (phase_9.ext, phase_9, qgroups, tile_n, total_tiles)


def _build_plan_list_step_11_step_3(
    batches, max_k, rows, seq_rows, split, vector_workers, workers
):
    """Execute the step phase in its original operation order."""
    ext, phase_9, qgroups, tile_n, total_tiles = _build_plan_list_step_10(
        batches, max_k, rows, seq_rows, split, vector_workers, workers
    )
    first = phase_9.first
    for b in range(batches):
        begin = b * seq_rows
        end = begin + seq_rows
        for qgroup in range(qgroups):
            qbase = begin + qgroup * 8
            qvalid = min(8, max(0, end - qbase))
            for shard in range(split):
                item = (b * qgroups + qgroup) * split + shard
                owner = item % workers
                first = owner * phase_9.tpw + min(owner, ext)
                packed = first + item // workers
                rec = phase_9.task_base + 8 * packed
                phase_9.plan[rec] = qbase
                phase_9.plan[rec + 1] = qvalid
                phase_9.plan[rec + 2] = 0
                phase_9.plan[rec + 3] = 0
                phase_9.plan[rec + 4] = shard
                phase_9.plan[rec + 5] = b
                phase_9.plan[rec + 6] = shard * phase_9.shard_tiles * tile_n
                phase_9.plan[rec + 7] = min(qvalid, 1) * max(
                    0,
                    min(phase_9.shard_tiles, total_tiles - shard * phase_9.shard_tiles),
                )
    return phase_9


def _build_plan_list_step_11(
    batches, max_k, rows, seq_rows, split, vector_workers, workers
):
    """Execute the step phase in its original operation order."""
    phase_9 = _build_plan_list_step_11_step_3(
        batches, max_k, rows, seq_rows, split, vector_workers, workers
    )
    return (phase_9.plan, phase_9.task_base, phase_9.tasks)


def _build_plan_list(rows, batches, seq_rows, max_k, split, workers, vector_workers):
    plan, task_base, tasks = _build_plan_list_step_11(
        batches, max_k, rows, seq_rows, split, vector_workers, workers
    )
    return (plan, task_base + 8 * tasks)


@dataclass
class _Workspaces:
    score_keys: object
    projected_key: object
    query_partials: object
    key_staging: object
    scale_staging: object


class PreparedMegaFullIndex:
    """Holds inputs, outputs and scratch for repeated invocation."""

    plan_tensor: object = None
    args: object = None
    argument_descriptor: object = None
    argument_tensors: object = None
    dummy: object = None
    histogram_offset: object = None
    kernel_tiling: object = None
    key_staging: object = None
    max_k: object = None
    projected: object = None
    qli_ws: object = None
    qws: object = None
    scale_staging: object = None
    select_width: object = None
    selection_parts: object = None
    split: object = None
    tiling: object = None
    workspaces: object = None

    def __init__(
        self,
        inputs,
        outputs,
        storage_mode,
        return_value,
        t,
        batches,
        seq_rows,
        pages,
        table_cols,
        blocks,
    ):
        self.inputs = inputs
        self.outputs = outputs
        self.storage_mode = storage_mode
        self.return_value = return_value
        self.t = t
        self.batches = batches
        self.seq_rows = seq_rows
        self.pages = pages
        self.table_cols = table_cols
        self.cache_page_stride = int(inputs["k_cache"].stride(0))
        self.scale_page_stride = (
            int(inputs["k_scale_cache"].stride(0))
            if storage_mode == 0
            else self.cache_page_stride * 16
        )
        self.blocks = blocks
        dev = inputs["x"].device
        self.indices = outputs[4]
        self.values_buf = (
            outputs[5]
            if return_value
            else torch.empty((t, 1, 512), dtype=torch.bfloat16, device=dev)
        )
        self.candidates = outputs[6]
        self.lengths = outputs[7]
        self._prepare_buffers()

    def run(self):
        self._refresh_launch_resources()
        key = {
            "STORAGE_MODE": int(self.storage_mode),
            "SELECT_WIDTH": int(self.select_width),
            "RETURN_VALUES": int(self.return_value),
        }
        mega_full_index_kernel[None, self.blocks, key](*self.args)
        return self.outputs

    def _refresh_launch_resources(self):
        """Rebuild the worker plan only when the current stream quota changes."""
        device = self.inputs["x"].device
        blocks = _device_blocks(device)
        if blocks == self.blocks:
            return
        with torch.npu.device(device):
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError(
                    "prepare or run with the current stream core limits before graph capture"
                )
        self.blocks = blocks
        self._build_args()

    def _prepare_buffers(self):
        dev = self.inputs["x"].device
        self.qws = torch.empty(
            (HB_K * self.t, N_HEADS), dtype=torch.float32, device=dev
        )
        self.projected = torch.empty((self.t, 128), dtype=torch.bfloat16, device=dev)
        if self.storage_mode == 1:
            self.key_staging = torch.empty(
                (self.pages, 128, 1, 64), dtype=torch.uint8, device=dev
            )
            self.scale_staging = torch.empty(
                (self.pages, 128, 1, 4), dtype=torch.uint8, device=dev
            )
        else:
            self.key_staging = None
            self.scale_staging = None
        self.dummy = torch.empty((1,), dtype=torch.uint8, device=dev)
        max_k = self.table_cols * PAGE_SIZE
        self.max_k = max_k
        self.select_width = next(
            (
                width
                for width in (256, 512, 1024, 1536, 2048, 4096, 8192, 16384)
                if width >= max_k
            ),
            0,
        )
        self.split = 1
        self._build_args()

    def _input_tensor(self, name):
        return self.inputs[name]

    def _compute_tiling_and_plan(self):
        _compute_tiling_and_plan_step_18(self)

    def _build_args(self):
        self._compute_tiling_and_plan()
        cache_arg, dwqb_arg, inp, offset_arg, phase_20 = _build_args_step_21(self)
        out, qli_k_arg, qli_ks_arg, scale_cache_arg, wqb_arg = _build_args_step_22(
            phase_20
        )
        self.args = tuple(
            _build_args_argument_batch_9(dwqb_arg, inp, wqb_arg)
            + _build_args_argument_batch_10(inp, out, self)
            + _build_args_argument_batch_11(inp)
            + _build_args_argument_batch_12(cache_arg, qli_k_arg, scale_cache_arg, self)
            + _build_args_argument_batch_13(inp, offset_arg, qli_ks_arg)
            + _build_args_argument_batch_14(self)
            + _build_args_argument_batch_15(self)
            + _build_args_argument_batch_16(self)
            + _build_args_argument_batch_17(self)
            + _build_args_argument_batch_18(self)
            + _build_args_argument_batch_19(self)
            + _build_args_argument_batch_20(self)
        )
        self._pack_kernel_args()

    def _pack_kernel_args(self):
        """Build the standard list-tensor descriptor and tiling buffer once."""
        data = _pack_kernel_args_step_23(self)
        self.kernel_tiling = torch.frombuffer(data, dtype=torch.uint8).to(
            self.inputs["x"].device
        )
        self.args = (
            self.argument_descriptor,
            self.argument_tensors[2],
            self.argument_tensors[3],
            self.argument_tensors[5],
            self.argument_tensors[13],
            self.kernel_tiling,
        )


def check_page_bounds(k_cache, block_table=None, cache_index=None):
    """One-time host validation that page ids and cache slots stay in range."""
    pages = int(k_cache.shape[0])
    if block_table is not None and block_table.numel():
        page_ids = block_table.cpu()
        if int(page_ids.min()) < 0 or int(page_ids.max()) >= pages:
            raise ValueError(f"block_table page ids must be in [0, {pages})")
    if cache_index is not None and cache_index.numel():
        slots = cache_index.cpu()
        bad = (slots < 0) & (slots != -1) | (slots >= pages * 128)
        if bool(bad.any()):
            raise ValueError(f"cache_index slots must be -1 or in [0, {pages * 128})")


@dataclass
class FullIndexInputs:
    x: object
    qr: object
    wqb: object
    ww: object
    descale_qr: object
    descale_wqb: object
    q_rope_sin: object
    q_rope_cos: object
    latent: object
    wk: object
    norm_weight: object
    k_rope_sin: object
    k_rope_cos: object
    k_cache: object
    k_scale_cache: object
    cache_index: object
    cu_seqlens_q: object = None
    cu_seqlens_k: object = None
    seqused_q: object = None
    seqused_k: object = None
    cmp_residual_k: object = None
    block_table: object = None
    output_idx_offset: object = None
    metadata: object = None


@dataclass
class FullIndexOptions:
    softmax_scale: object
    norm_eps: object
    storage_mode: object = 1
    topk: object = 512
    quant_mode: object = 1
    max_seqlen_q: object = -1
    mask_mode: object = 3
    cmp_ratio: object = 1
    layout_q: object = "TND"
    layout_k: object = "PA_BBND"
    return_value: object = False
    candidate_topk_blocks: object = 2048
    candidate_block_size: object = 8
    q: object = None
    descale_q: object = None
    w: object = None


def _bind_full_index_args(args, kwargs):
    values = {
        name: value
        for name, value in kwargs.items()
        if name in FullIndexInputs.__dataclass_fields__
    }
    options = {
        name: value
        for name, value in kwargs.items()
        if name not in FullIndexInputs.__dataclass_fields__
    }
    return (FullIndexInputs(*args, **values), FullIndexOptions(**options))


def _prepare_mega_full_index_step_24(args, kwargs):
    """Execute the step phase in its original operation order."""
    inputs_record, options_record = _bind_full_index_args(args, kwargs)
    if float(options_record.softmax_scale) != 1.0 / 64.0:
        raise ValueError("Layer 20 requires softmax_scale=1/64")
    if float(options_record.norm_eps) != 1e-20:
        raise ValueError("Layer 20 requires norm_eps=1e-20")
    if (options_record.mask_mode, options_record.cmp_ratio) != (3, 1):
        raise ValueError(
            "Layer 20 requires right-bottom causal mask_mode=3 and cmp_ratio=1"
        )
    if (
        options_record.topk,
        options_record.quant_mode,
        options_record.layout_q,
        options_record.layout_k,
        options_record.candidate_topk_blocks,
        options_record.candidate_block_size,
    ) != (512, 1, "TND", "PA_BBND", 2048, 8):
        raise ValueError("Unsupported layer-20 QLI configuration")
    if inputs_record.cmp_residual_k is not None:
        raise ValueError("cmp_residual_k must be None for cmp_ratio=1")
    if inputs_record.cu_seqlens_q is None:
        raise ValueError("cu_seqlens_q is required")
    _validate_inputs(inputs_record, options_record.storage_mode)
    t = int(inputs_record.qr.shape[0])
    batches = int(inputs_record.cu_seqlens_q.numel()) - 1
    return (batches, inputs_record, options_record, t)


def _prepare_mega_full_index_step_25(args, kwargs):
    """Execute the step phase in its original operation order."""
    batches, inputs_record, options_record, t = _prepare_mega_full_index_step_24(
        args, kwargs
    )
    if batches not in (1, 2, 3, 4) or t % batches != 0:
        raise ValueError(
            "Indexer requires B=1/2/3/4 with equal physical rows per sequence"
        )
    seq_rows = t // batches
    if seq_rows not in (6, 8, 16):
        raise ValueError("Indexer requires physical S=6/8/16 per sequence")
    if inputs_record.x.shape[0] < t:
        raise ValueError("x must have at least T rows")
    for name, tensor in (
        ("latent", inputs_record.latent),
        ("q_rope_sin", inputs_record.q_rope_sin),
        ("q_rope_cos", inputs_record.q_rope_cos),
        ("k_rope_sin", inputs_record.k_rope_sin),
        ("k_rope_cos", inputs_record.k_rope_cos),
        ("descale_qr", inputs_record.descale_qr),
        ("cache_index", inputs_record.cache_index),
    ):
        if tensor.shape[0] != t:
            raise ValueError(f"{name} must contain T={t} rows")
    q_shape = (t, 32, 64)
    dq_shape = (t, 32, 2, 2)
    w_shape = (t, 32)
    return SimpleNamespace(
        batches=batches,
        dev=inputs_record.x.device,
        dq_shape=dq_shape,
        inputs_record=inputs_record,
        name=name,
        options_record=options_record,
        q_shape=q_shape,
        seq_rows=seq_rows,
        t=t,
        w_shape=w_shape,
    )


def _prepare_mega_full_index_step_26(args, kwargs):
    """Execute the step phase in its original operation order."""
    phase_25 = _prepare_mega_full_index_step_25(args, kwargs)
    return (phase_25.batches, phase_25.dev, phase_25.dq_shape, phase_25)


def _prepare_mega_full_index_step_27_validity_21(dest, dev, dtype, shape):
    """Build the validity record."""
    return tuple(dest.shape) != shape or dest.dtype != dtype or dest.device != dev


def _prepare_mega_full_index_step_27(args, kwargs):
    """Execute the step phase in its original operation order."""
    batches, dev, dq_shape, phase_25 = _prepare_mega_full_index_step_26(args, kwargs)
    name = phase_25.name
    for name, dest, shape, dtype in (
        ("q", phase_25.options_record.q, phase_25.q_shape, torch.uint8),
        ("descale_q", phase_25.options_record.descale_q, dq_shape, torch.uint8),
        ("w", phase_25.options_record.w, phase_25.w_shape, torch.float32),
    ):
        if dest is not None and (
            _prepare_mega_full_index_step_27_validity_21(dest, dev, dtype, shape)
            or not dest.is_contiguous()
        ):
            raise ValueError(f"{name} destination must be contiguous {shape} {dtype}")
    q_out = (
        phase_25.options_record.q
        if phase_25.options_record.q is not None
        else torch.empty(phase_25.q_shape, dtype=torch.uint8, device=dev)
    )
    return SimpleNamespace(
        batches=batches,
        dev=dev,
        dq_shape=dq_shape,
        inputs_record=phase_25.inputs_record,
        options_record=phase_25.options_record,
        q_out=q_out,
        seq_rows=phase_25.seq_rows,
        t=phase_25.t,
        w_shape=phase_25.w_shape,
    )


def _prepare_mega_full_index_step_28(args, kwargs):
    """Execute the step phase in its original operation order."""
    phase_27 = _prepare_mega_full_index_step_27(args, kwargs)
    return (phase_27.batches, phase_27.dev, phase_27.dq_shape, phase_27)


def _prepare_mega_full_index_step_29(args, kwargs):
    """Execute the step phase in its original operation order."""
    batches, dev, dq_shape, phase_27 = _prepare_mega_full_index_step_28(args, kwargs)
    dq_out = (
        phase_27.options_record.descale_q
        if phase_27.options_record.descale_q is not None
        else torch.empty(dq_shape, dtype=torch.uint8, device=dev)
    )
    w_out = (
        phase_27.options_record.w
        if phase_27.options_record.w is not None
        else torch.empty(phase_27.w_shape, dtype=torch.float32, device=dev)
    )
    return SimpleNamespace(
        batches=batches,
        dev=dev,
        dq_out=dq_out,
        inputs_record=phase_27.inputs_record,
        k_cache_out=phase_27.inputs_record.k_cache,
        options_record=phase_27.options_record,
        q_out=phase_27.q_out,
        seq_rows=phase_27.seq_rows,
        t=phase_27.t,
        w_out=w_out,
    )


def _prepare_mega_full_index_step_30(args, kwargs):
    """Execute the step phase in its original operation order."""
    phase_29 = _prepare_mega_full_index_step_29(args, kwargs)
    return (phase_29.batches, phase_29.dev, phase_29.dq_out, phase_29)


def _prepare_mega_full_index_step_31(phase_29):
    """Execute the step phase in its original operation order."""
    return (phase_29.options_record, phase_29.q_out, phase_29.seq_rows, phase_29.t)


def _prepare_mega_full_index_step_32_step_4(dev, inputs_record, phase_29):
    """Execute the step phase in its original operation order."""
    options_record, q_out, seq_rows, t = _prepare_mega_full_index_step_31(phase_29)
    indices = torch.empty((t, 1, 512), dtype=torch.int32, device=dev)
    values = torch.empty((t, 1, 512), dtype=torch.bfloat16, device=dev)
    candidates = torch.empty((t, 1, 2048), dtype=torch.int32, device=dev)
    lengths = torch.empty((t, 1), dtype=torch.int32, device=dev)
    if inputs_record.metadata is None:
        inputs_record.metadata = torch.empty((1024,), dtype=torch.int32, device=dev)
    inputs = dict(
        x=inputs_record.x,
        qr=inputs_record.qr,
        wqb=inputs_record.wqb,
        ww=inputs_record.ww,
        descale_qr=inputs_record.descale_qr,
        descale_wqb=inputs_record.descale_wqb,
        q_rope_sin=inputs_record.q_rope_sin,
        q_rope_cos=inputs_record.q_rope_cos,
        latent=inputs_record.latent,
        wk=inputs_record.wk,
        norm_weight=inputs_record.norm_weight,
        k_rope_sin=inputs_record.k_rope_sin,
        k_rope_cos=inputs_record.k_rope_cos,
        k_cache=inputs_record.k_cache,
        k_scale_cache=inputs_record.k_scale_cache,
        cache_index=inputs_record.cache_index,
        cu_seqlens_q=inputs_record.cu_seqlens_q,
        seqused_q=inputs_record.seqused_q,
        seqused_k=inputs_record.seqused_k,
        block_table=inputs_record.block_table,
        output_idx_offset=inputs_record.output_idx_offset,
        metadata=inputs_record.metadata,
    )
    return SimpleNamespace(
        candidates=candidates,
        indices=indices,
        inputs=inputs,
        lengths=lengths,
        options_record=options_record,
        q_out=q_out,
        seq_rows=seq_rows,
        t=t,
        values=values,
    )


def _prepare_mega_full_index_step_32(dev, inputs_record, phase_29):
    """Execute the step phase in its original operation order."""
    phase_4 = _prepare_mega_full_index_step_32_step_4(dev, inputs_record, phase_29)
    return SimpleNamespace(
        candidates=phase_4.candidates,
        indices=phase_4.indices,
        inputs=phase_4.inputs,
        lengths=phase_4.lengths,
        options_record=phase_4.options_record,
        q_out=phase_4.q_out,
        seq_rows=phase_4.seq_rows,
        t=phase_4.t,
        values=phase_4.values,
        w_out=phase_29.w_out,
    )


def prepare_mega_full_index(*args, **kwargs):
    """Prepare the buffers and launch arguments for repeated Full Index calls."""
    batches, dev, dq_out, phase_29 = _prepare_mega_full_index_step_30(args, kwargs)
    phase_32 = _prepare_mega_full_index_step_32(dev, phase_29.inputs_record, phase_29)
    pages = int(phase_29.inputs_record.k_cache.shape[0])
    table_cols = int(phase_29.inputs_record.block_table.shape[1])
    blocks = _device_blocks(dev)
    values_out = (
        phase_32.values
        if phase_32.options_record.return_value
        else phase_32.values.reshape(-1)[:0]
    )
    outputs = (
        phase_32.q_out,
        dq_out,
        phase_32.w_out,
        phase_29.k_cache_out,
        phase_32.indices,
        values_out,
        phase_32.candidates,
        phase_32.lengths,
    )
    prepared = PreparedMegaFullIndex(
        phase_32.inputs,
        outputs,
        phase_32.options_record.storage_mode,
        phase_32.options_record.return_value,
        phase_32.t,
        batches,
        phase_32.seq_rows,
        pages,
        table_cols,
        blocks,
    )
    return prepared


def mega_full_index(*args, **kwargs):
    """Run Full Index with the documented positional inputs and keyword options."""
    kwargs.setdefault("softmax_scale", 1.0 / 64.0)
    kwargs.setdefault("norm_eps", 1e-20)
    return prepare_mega_full_index(*args, **kwargs).run()


def _public_signature(default_options):
    """Keep the documented call signature for introspection and input binding."""
    parameters = []
    for field in fields(FullIndexInputs):
        default = Parameter.empty if field.default is MISSING else field.default
        parameters.append(
            Parameter(field.name, Parameter.POSITIONAL_OR_KEYWORD, default=default)
        )
    for field in fields(FullIndexOptions):
        default = Parameter.empty if field.default is MISSING else field.default
        default = default_options.get(field.name, default)
        parameters.append(
            Parameter(field.name, Parameter.KEYWORD_ONLY, default=default)
        )
    return Signature(parameters)


prepare_mega_full_index.__signature__ = _public_signature({})
mega_full_index.__signature__ = _public_signature(
    {"softmax_scale": 1.0 / 64.0, "norm_eps": 1e-20}
)
