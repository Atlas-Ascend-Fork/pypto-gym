#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See the License in the root of the software repository for the full text of the License.
"""Benchmark harness for msprof kernel-stage profiling of DSV4 mixed_quant_sparse_flash_mla."""

import argparse
import logging
import os
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from typing import Optional

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "op_kernel"))
from mixed_quant_sparse_flash_mla import (  # noqa: E402
    HEAD_DIM,
    KV_RECORD_BYTES_QM1,
    _SideInputs,
    _build_side_offset_table,
    _flatten_kv_uint8,
    _planned_blocks,
    dsv4_mixed_quant_sparse_flash_mla_kernel,
    mixed_quant_sparse_flash_mla_metadata,
)

Q_HEADS = 64
_XLSX_DEFAULT = (
    "/home/zhouchunyi/.gemini/antigravity/brain/4d7abccb-8f3d-40d1-b410-93fe0d6e383a/"
    ".user_uploaded/media_1796698539654_e4b7dd17.xlsx"
)
SOFTMAX_SCALE = float((512 + 64) ** -0.5)
_LOG = logging.getLogger(__name__)

CASES = {
    1: dict(
        name="Case1_Decode_CSA",
        stage="Decode",
        template="CSA",
        T=42,
        B=7,
        ori_kv_shape=(3950, 128, 1, 608),
        cmp_kv_shape=(39497, 32, 1, 608),
        cmp_ratio=4,
        cmp_topk=512,
        S2=8192,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        ref_ascendc_us=34.7547,
        ref_prod_us=53.465,
    ),
    2: dict(
        name="Case2_Decode_HCA",
        stage="Decode",
        template="HCA",
        T=42,
        B=7,
        ori_kv_shape=(3950, 128, 1, 608),
        cmp_kv_shape=(2469, 16, 1, 608),
        cmp_ratio=128,
        cmp_topk=0,
        S2=8192,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        ref_ascendc_us=17.8743,
        ref_prod_us=19.221,
    ),
    3: dict(
        name="Case3_Decode_SWA",
        stage="Decode",
        template="SWA",
        T=42,
        B=7,
        ori_kv_shape=(3950, 128, 1, 608),
        cmp_kv_shape=None,
        cmp_ratio=1,
        cmp_topk=0,
        S2=8192,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        ref_ascendc_us=15.638,
        ref_prod_us=16.416,
    ),
    4: dict(
        name="Case4_Prefill_CSA",
        stage="Prefill",
        template="CSA",
        T=3584,
        B=1,
        ori_kv_shape=(5098, 128, 1, 608),
        cmp_kv_shape=(50974, 32, 1, 608),
        cmp_ratio=4,
        cmp_topk=512,
        S2=3584,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        ref_ascendc_us=1323.04,
        ref_prod_us=1784.111,
    ),
    5: dict(
        name="Case5_Prefill_HCA",
        stage="Prefill",
        template="HCA",
        T=3584,
        B=1,
        ori_kv_shape=(5098, 128, 1, 608),
        cmp_kv_shape=(3186, 16, 1, 608),
        cmp_ratio=128,
        cmp_topk=0,
        S2=3584,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        ref_ascendc_us=433.311,
        ref_prod_us=457.275,
    ),
    6: dict(
        name="Case6_Prefill_SWA",
        stage="Prefill",
        template="SWA",
        T=3584,
        B=1,
        ori_kv_shape=(5098, 128, 1, 608),
        cmp_kv_shape=None,
        cmp_ratio=1,
        cmp_topk=0,
        S2=3584,
        ori_mask_mode=4,
        cmp_mask_mode=0,
        ori_win_left=127,
        ori_win_right=0,
        ref_ascendc_us=401.6343,
        ref_prod_us=381.127,
    ),
}


def _alloc_kv_u8(shape: tuple[int, int, int, int], device) -> torch.Tensor:
    # Fast NPU allocation with finite bytes (0x38 = 1.0 in FP8 E4M3FN, 0x3838 is finite BF16)
    return torch.full(shape, 0x38, dtype=torch.uint8, device=device)


def _cell_text(cell, ns: dict) -> str:
    if cell.get("t") == "inlineStr":
        return "".join(x.text or "" for x in cell.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"))
    value = cell.find("s:v", ns)
    return value.text if value is not None else ""


def load_excel_case(xlsx_path: str, excel_id: int) -> dict:
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as z:
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    for row in root.findall(".//s:sheetData/s:row", ns):
        vals = [_cell_text(cell, ns) for cell in row.findall("s:c", ns)]
        if len(vals) < 17 or vals[0] != str(excel_id):
            continue
        num_tokens, batch = int(vals[3]), int(vals[4])
        cmp_shape = tuple(int(x) for x in vals[7].split(",")) if vals[7] else None
        return dict(
            name=f"Excel{excel_id}_{vals[1]}_{vals[2]}",
            stage=vals[1],
            template=vals[2],
            T=num_tokens,
            B=batch,
            ori_kv_shape=tuple(int(x) for x in vals[6].split(",")),
            cmp_kv_shape=cmp_shape,
            cmp_ratio=int(vals[8]),
            cmp_topk=int(vals[9]),
            S2=int(vals[10]),
            ori_mask_mode=4,
            cmp_mask_mode=3 if cmp_shape is not None else 0,
            ori_win_left=127,
            ori_win_right=0,
            ref_ascendc_us=float(vals[14]),
            ref_mfu_pct=float(vals[15]),
            ref_prod_us=float(vals[16]),
        )
    raise ValueError(f"Excel id {excel_id} not found in {xlsx_path}")


@dataclass
class _CommonInputs:
    """Inputs built the same way for both implementations."""

    num_tokens: int
    batch: int
    seq_kv: int
    seq_q: list
    cu_q_list: list
    cu_q_dev: torch.Tensor
    seq_q_dev: torch.Tensor
    q: torch.Tensor
    sinks: torch.Tensor
    ori_kv: torch.Tensor
    ori_bs: int
    ori_bt: torch.Tensor
    seq_ori: list
    seq_ori_dev: torch.Tensor


def _build_common_inputs(cfg: dict, device) -> _CommonInputs:
    """Q is split evenly over the batches; every batch uses the whole ori KV range."""
    num_tokens, batch, seq_kv = cfg["T"], cfg["B"], cfg["S2"]
    seq_q = [num_tokens // batch] * batch
    cu_q_list = [0]
    for length in seq_q:
        cu_q_list.append(cu_q_list[-1] + length)
    ori_bs = cfg["ori_kv_shape"][1]
    pages_per_batch = (seq_kv + ori_bs - 1) // ori_bs
    return _CommonInputs(
        num_tokens=num_tokens,
        batch=batch,
        seq_kv=seq_kv,
        seq_q=seq_q,
        cu_q_list=cu_q_list,
        cu_q_dev=torch.tensor(cu_q_list, dtype=torch.int32, device=device),
        seq_q_dev=torch.tensor(seq_q, dtype=torch.int32, device=device),
        q=torch.randn((num_tokens, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.1,
        sinks=torch.zeros((Q_HEADS,), dtype=torch.float32, device=device),
        ori_kv=_alloc_kv_u8(cfg["ori_kv_shape"], device),
        ori_bs=ori_bs,
        ori_bt=torch.arange(batch * pages_per_batch, dtype=torch.int32).reshape(batch, pages_per_batch).to(device),
        seq_ori=[seq_kv] * batch,
        seq_ori_dev=torch.tensor([seq_kv] * batch, dtype=torch.int32, device=device),
    )


@dataclass
class _CmpInputs:
    """Compressed-side KV, block table, lengths and optional sparse indices."""

    kv: torch.Tensor
    block_table: Optional[torch.Tensor]
    seq: list
    residual: list
    ratio: int
    seq_s2: int
    seq_dev: Optional[torch.Tensor]
    residual_dev: Optional[torch.Tensor]
    sparse_indices: Optional[torch.Tensor]


def _build_cmp_inputs(cfg: dict, common: _CommonInputs, device) -> _CmpInputs:
    if cfg["cmp_kv_shape"] is None:
        return _CmpInputs(None, None, [], [], cfg["cmp_ratio"], 0, None, None, None)
    ratio = cfg["cmp_ratio"]
    seq_s2 = common.seq_kv // ratio
    cmp_bs = cfg["cmp_kv_shape"][1]
    pages_per_batch = (seq_s2 + cmp_bs - 1) // cmp_bs
    sparse_indices = None
    if cfg["cmp_topk"] > 0:
        # Deterministic valid sparse indices in [0, seq_s2)
        base_idx = torch.arange(cfg["cmp_topk"], dtype=torch.int32) % max(1, seq_s2)
        sparse_indices = base_idx.view(1, 1, -1).expand(common.num_tokens, 1, -1).contiguous().to(device)
    return _CmpInputs(
        kv=_alloc_kv_u8(cfg["cmp_kv_shape"], device),
        block_table=torch.arange(common.batch * pages_per_batch, dtype=torch.int32)
        .reshape(common.batch, pages_per_batch)
        .to(device),
        seq=[seq_s2] * common.batch,
        residual=[common.seq_kv % ratio] * common.batch,
        ratio=ratio,
        seq_s2=seq_s2,
        seq_dev=torch.tensor([seq_s2] * common.batch, dtype=torch.int32, device=device),
        residual_dev=torch.tensor([common.seq_kv % ratio] * common.batch, dtype=torch.int32, device=device),
        sparse_indices=sparse_indices,
    )


def _ori_row_lengths(common: _CommonInputs, win_left: int) -> list[int]:
    """Valid ori KV count of every query row under the sliding window (matches the metadata planner)."""
    lens = []
    for act_q, kv_len in zip(common.seq_q, common.seq_ori):
        for i_s1 in range(act_q):
            threshold = kv_len - act_q + i_s1 + 1
            left = max(threshold - win_left - 1, 0) if win_left >= 0 else 0
            right = min(max(threshold, 0), kv_len)
            lens.append(max(0, right - min(left, kv_len)))
    return lens


def _cmp_row_lengths(common: _CommonInputs, cmp: _CmpInputs, mask_mode: int) -> list[int]:
    lens = []
    for act_q, seq_cmp, residual in zip(common.seq_q, cmp.seq, cmp.residual):
        restored = seq_cmp * cmp.ratio + residual
        cmp_act = restored // cmp.ratio
        for i_s1 in range(act_q):
            thr = (restored - act_q + i_s1 + 1) // cmp.ratio if mask_mode == 3 else cmp_act
            lens.append(max(0, min(thr, cmp_act)))
    return lens


def _ascendc_metadata(common: _CommonInputs, cmp: _CmpInputs, cfg: dict, device) -> torch.Tensor:
    empty_i32 = torch.tensor([], dtype=torch.int32, device=device)
    has_cmp = cmp.kv is not None
    return torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata(
        num_heads_q=Q_HEADS,
        num_heads_kv=1,
        head_dim=HEAD_DIM,
        cu_seqlens_q=common.cu_q_dev,
        cu_seqlens_ori_kv=empty_i32,
        cu_seqlens_cmp_kv=empty_i32,
        seqused_q=common.seq_q_dev,
        seqused_ori_kv=common.seq_ori_dev,
        seqused_cmp_kv=cmp.seq_dev,
        cmp_residual_kv=cmp.residual_dev,
        ori_topk_length=None,
        cmp_topk_length=None,
        quant_mode=1,
        batch_size=common.batch,
        max_seqlen_q=max(common.seq_q),
        max_seqlen_ori_kv=common.seq_kv,
        max_seqlen_cmp_kv=cmp.seq_s2,
        ori_topk=0,
        cmp_topk=cfg["cmp_topk"] if has_cmp else 0,
        rope_head_dim=64,
        cmp_ratio=cfg["cmp_ratio"],
        ori_mask_mode=cfg["ori_mask_mode"],
        cmp_mask_mode=cfg["cmp_mask_mode"],
        ori_win_left=cfg["ori_win_left"],
        ori_win_right=cfg["ori_win_right"],
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=has_cmp,
    )


def _ascendc_call(common: _CommonInputs, cmp: _CmpInputs, cfg: dict, md: torch.Tensor) -> None:
    torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla(
        q=common.q,
        ori_kv=common.ori_kv,
        cmp_kv=cmp.kv,
        ori_sparse_indices=None,
        cmp_sparse_indices=cmp.sparse_indices,
        ori_block_table=common.ori_bt,
        cmp_block_table=cmp.block_table,
        cu_seqlens_q=common.cu_q_dev,
        cu_seqlens_ori_kv=None,
        cu_seqlens_cmp_kv=None,
        seqused_q=common.seq_q_dev,
        seqused_ori_kv=common.seq_ori_dev,
        seqused_cmp_kv=cmp.seq_dev,
        cmp_residual_kv=cmp.residual_dev,
        ori_topk_length=None,
        cmp_topk_length=None,
        sinks=common.sinks,
        metadata=md,
        quant_mode=1,
        rope_head_dim=64,
        softmax_scale=SOFTMAX_SCALE,
        cmp_ratio=cfg["cmp_ratio"],
        ori_mask_mode=cfg["ori_mask_mode"],
        cmp_mask_mode=cfg["cmp_mask_mode"],
        ori_win_left=cfg["ori_win_left"],
        ori_win_right=cfg["ori_win_right"],
        layout_q="TND",
        layout_kv="PA_BBND",
        topk_value_mode=1,
        return_softmax_lse=True,
        key_dtype=None,
        value_dtype=None,
    )


def run_ascendc_case(cfg: dict, warmup: int, iters: int):
    import cann_ops_transformer  # noqa: F401

    device = torch.device("npu:0")
    common = _build_common_inputs(cfg, device)
    cmp = _build_cmp_inputs(cfg, common, device)
    md = _ascendc_metadata(common, cmp, cfg, device)
    torch.npu.synchronize()
    total_runs = warmup + iters
    for _ in range(total_runs):
        _ascendc_call(common, cmp, cfg, md)
    torch.npu.synchronize()
    _LOG.info("DONE AscendC %s total_runs=%d", cfg["name"], total_runs)


@dataclass
class _PyptoSide:
    """One KV side of the PyPTO launch: flattened pool, per-row byte offsets, lengths and stride."""

    kv_flat: Optional[torch.Tensor]
    offs: Optional[torch.Tensor]
    lens: Optional[torch.Tensor]
    stride: int


def _pypto_cmp_side(common: _CommonInputs, cmp: _CmpInputs, cfg: dict, device) -> tuple:
    """The cmp side plus the tiling-key bit that selects in-kernel page-table resolution."""
    if cmp.kv is None:
        return _PyptoSide(None, None, None, 0), 0
    kv_flat = _flatten_kv_uint8(cmp.kv)
    if cmp.sparse_indices is not None:
        side = _SideInputs(
            kv=cmp.kv,
            layout_kv="PA_BBND",
            layout_q="TND",
            cu_q=common.cu_q_list,
            seqused_q=common.seq_q,
            seqused_kv=cmp.seq,
            cu_kv=None,
            block_table=cmp.block_table,
            sparse_indices=cmp.sparse_indices,
            topk_length=None,
            mask_mode=cfg["cmp_mask_mode"],
            win_left=-1,
            win_right=-1,
            is_cmp=True,
            cmp_ratio=cmp.ratio,
            cmp_residual_kv=cmp.residual,
        )
        offs, lens, stride = _build_side_offset_table(side, device)
        return _PyptoSide(kv_flat, offs, lens, stride), 0
    lens = _cmp_row_lengths(common, cmp, cfg["cmp_mask_mode"])
    offs = torch.empty((1, 1), dtype=torch.int64, device=device)
    return _PyptoSide(kv_flat, offs, torch.tensor(lens, dtype=torch.int32, device=device), 1), 1


def _pypto_launch_args(cfg: dict, common: _CommonInputs, cmp: _CmpInputs, device) -> tuple:
    """Positional arguments of one kernel launch, in the kernel signature order."""
    ori = _PyptoSide(
        _flatten_kv_uint8(common.ori_kv),
        torch.empty((1, 1), dtype=torch.int64, device=device),
        torch.tensor(_ori_row_lengths(common, cfg["ori_win_left"]), dtype=torch.int32, device=device),
        1,
    )
    cmp_side, use_cmp_pa = _pypto_cmp_side(common, cmp, cfg, device)
    has_cmp = cmp.kv is not None
    md = mixed_quant_sparse_flash_mla_metadata(
        Q_HEADS,
        1,
        HEAD_DIM,
        quant_mode=1,
        cu_seqlens_q=common.cu_q_dev,
        seqused_ori_kv=common.seq_ori_dev,
        seqused_cmp_kv=cmp.seq_dev if has_cmp else None,
        cmp_residual_kv=cmp.residual_dev if has_cmp else None,
        batch_size=common.batch,
        cmp_topk=cfg["cmp_topk"] if has_cmp else None,
        cmp_ratio=cfg["cmp_ratio"],
        ori_mask_mode=cfg["ori_mask_mode"],
        cmp_mask_mode=cfg["cmp_mask_mode"],
        ori_win_left=cfg["ori_win_left"],
        ori_win_right=cfg["ori_win_right"],
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=has_cmp,
        device=device,
    )
    block_dim = _planned_blocks(md)
    out = torch.empty((common.num_tokens, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
    lse = torch.empty((1, common.num_tokens, Q_HEADS), dtype=torch.float32, device=device)
    key = {"HAS_CMP": int(has_cmp), "IN_KERNEL_PA": 1, "IN_KERNEL_CMP_PA": use_cmp_pa}
    args = (
        common.q,
        ori.kv_flat,
        ori.offs,
        ori.lens,
        cmp_side.kv_flat,
        cmp_side.offs,
        cmp_side.lens,
        common.sinks,
        md,
        common.cu_q_dev,
        out,
        lse,
        SOFTMAX_SCALE,
        ori.stride,
        cmp_side.stride,
        common.ori_bt,
        common.seq_ori_dev,
        int(common.ori_bt.shape[1]),
        int(common.ori_bs),
        int(common.ori_kv.stride(0)),
        int(cfg["ori_win_left"]),
        cmp.block_table,
        int(cmp.block_table.shape[1]) if cmp.block_table is not None else 0,
        int(cmp.kv.shape[1]) if cmp.kv is not None else 1,
        int(cmp.kv.stride(0)) if cmp.kv is not None else 0,
    )
    return block_dim, key, args


def run_case(cfg: dict, warmup: int, iters: int):
    device = torch.device("npu:0")
    common = _build_common_inputs(cfg, device)
    cmp = _build_cmp_inputs(cfg, common, device)
    block_dim, key, args = _pypto_launch_args(cfg, common, cmp, device)
    total_runs = warmup + iters
    for _ in range(total_runs):
        dsv4_mixed_quant_sparse_flash_mla_kernel[None, block_dim, key](*args)
    torch.npu.synchronize()
    _LOG.info("DONE %s block_dim=%d total_runs=%d", cfg["name"], block_dim, total_runs)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int, default=None, choices=sorted(CASES.keys()))
    p.add_argument("--excel-id", type=int, default=None)
    p.add_argument("--xlsx", type=str, default=_XLSX_DEFAULT)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--impl", type=str, default="pypto", choices=["pypto", "ascendc"])
    args = p.parse_args()
    if args.excel_id is not None:
        cfg = load_excel_case(args.xlsx, args.excel_id)
    elif args.case is not None:
        cfg = CASES[args.case]
    else:
        raise ValueError("Must specify --case or --excel-id")
    runner = run_ascendc_case if args.impl == "ascendc" else run_case
    runner(cfg, args.warmup, args.iters)


if __name__ == "__main__":
    main()
