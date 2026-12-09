# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent CPU FP32 golden reference for DeepSeek-V4 MixedQuantSparseFlashMla (quant_mode=1)."""

import math
from typing import Optional

import torch

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
GROUP_SIZE = 64
NUM_GROUPS = NOPE_DIM // GROUP_SIZE  # 7
RECORD_BYTES = 608  # 128B rope + 448B fp8 nope + 14B bf16 scale + 18B pad

_KEYWORD_ARGS = frozenset({
    "ori_sparse_indices", "cmp_kv", "cmp_sparse_indices", "ori_block_table", "cmp_block_table",
    "cu_seqlens_q", "cu_seqlens_ori_kv", "cu_seqlens_cmp_kv", "seqused_q", "seqused_ori_kv",
    "seqused_cmp_kv", "cmp_residual_kv", "ori_topk_length", "cmp_topk_length", "sinks", "softmax_scale",
    "cmp_ratio", "ori_mask_mode", "cmp_mask_mode", "ori_win_left", "ori_win_right", "layout_q", "layout_kv",
    "return_softmax_lse",
})


def pack_dsv4_qm1_kv(
    rope_bf16: torch.Tensor,
    nope_fp8: torch.Tensor,
    scales_bf16: torch.Tensor,
) -> torch.Tensor:
    """Pack logical (rope, nope_fp8, scales) into quant_mode=1 608-byte uint8 records.

    Args:
        rope_bf16: (..., 1, 64) bfloat16
        nope_fp8: (..., 1, 448) float8_e4m3fn
        scales_bf16: (..., 1, 7) bfloat16

    Returns:
        (..., 1, 608) uint8 tensor.
    """
    prefix = rope_bf16.shape[:-1]
    pad = torch.zeros((*prefix, 18), dtype=torch.uint8, device=rope_bf16.device)
    rope_u8 = rope_bf16.contiguous().view(torch.uint8)
    nope_u8 = nope_fp8.contiguous().view(torch.uint8)
    scale_u8 = scales_bf16.contiguous().view(torch.uint8)
    return torch.cat([rope_u8, nope_u8, scale_u8, pad], dim=-1).contiguous()


def dequant_dsv4_qm1_kv(kv_u8: torch.Tensor) -> torch.Tensor:
    """Decode quant_mode=1 608-byte records into logical [..., 512] FP32 ([nope(448), rope(64)])."""
    u8 = kv_u8.detach().cpu().view(torch.uint8).contiguous()
    prefix = u8.shape[:-1]
    rope_bf16 = u8[..., :128].contiguous().view(torch.bfloat16)  # (..., 64)
    nope_fp8 = u8[..., 128:576].contiguous().view(torch.float8_e4m3fn)  # (..., 448)
    scales_bf16 = u8[..., 576:590].contiguous().view(torch.bfloat16)  # (..., 7)

    # Match kernel order: fp8 -> fp32 -> bf16, then bf16 * scale_bf16
    nope_bf16 = nope_fp8.to(torch.float32).to(torch.bfloat16)
    nope_g = nope_bf16.view(*prefix, NUM_GROUPS, GROUP_SIZE)
    scales_g = scales_bf16.unsqueeze(-1)
    nope_deq = (nope_g * scales_g).view(*prefix, NOPE_DIM).to(torch.float32)
    rope_f32 = rope_bf16.to(torch.float32)
    return torch.cat([nope_deq, rope_f32], dim=-1)


def _cpu_or_none(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return tensor.detach().cpu() if tensor is not None else None


def _gather_physical_rows(
    kv_deq: torch.Tensor,
    logical_indices: list[int],
    b: int,
    layout_kv: str,
    block_table: Optional[torch.Tensor],
    cu_kv: Optional[list[int]],
) -> torch.Tensor:
    if not logical_indices:
        return torch.empty((0, HEAD_DIM), dtype=torch.float32)
    if layout_kv == "PA_BBND":
        bs = kv_deq.shape[1]
        bt = block_table[b]
        rows = [kv_deq[int(bt[idx // bs]), idx % bs, 0] for idx in logical_indices]
        return torch.stack(rows, dim=0)
    if layout_kv == "BSND":
        idx_t = torch.tensor(logical_indices, dtype=torch.long)
        return kv_deq[b, idx_t, 0]
    # TND
    base = cu_kv[b]
    idx_t = torch.tensor([base + i for i in logical_indices], dtype=torch.long)
    return kv_deq[idx_t, 0]


def _select_ids(
    indices_row: Optional[torch.Tensor],
    topk_row: Optional[torch.Tensor],
    valid_limit: int,
    index_lo: int,
    index_hi: int,
) -> list[int]:
    """Valid logical KV indices of one row: the whole range, or the sparse prefix inside [lo, hi)."""
    if indices_row is None:
        return list(range(index_lo, index_hi)) if index_lo < index_hi else []
    valid = min(int(indices_row.shape[0]), valid_limit)
    if topk_row is not None:
        valid = min(int(topk_row), valid)
    ids = []
    for j in range(max(0, valid)):
        cid = int(indices_row[j])
        if cid == -1:
            break
        if index_lo <= cid < index_hi:
            ids.append(cid)
    return ids


def _ori_window(ori_mask_mode: int, ori_win_left: int, ori_win_right: int, threshold: int, kv_len: int) -> tuple:
    """[left, right) range of the ori KV visible to one query row."""
    if ori_mask_mode == 3:
        left, right = 0, min(max(threshold, 0), kv_len)
    elif ori_mask_mode == 4:
        left = 0 if ori_win_left == -1 else max(threshold - ori_win_left - 1, 0)
        right = kv_len if ori_win_right == -1 else min(max(threshold + ori_win_right, 0), kv_len)
    else:
        left, right = 0, kv_len
    return min(left, kv_len), right


def _attend_row(q_row: torch.Tensor, kv_all: torch.Tensor, sinks_f32: torch.Tensor, scale: float) -> tuple:
    """Softmax attention of one query row; an empty KV set yields zeros and lse == sinks."""
    if kv_all.shape[0] == 0:
        return torch.zeros((q_row.shape[0], HEAD_DIM), dtype=torch.bfloat16), sinks_f32.clone()
    scores = (q_row @ kv_all.T) * scale  # [q_n, S_tot]
    sinks_col = sinks_f32.unsqueeze(1)
    m = torch.maximum(scores.max(dim=-1, keepdim=True).values, sinks_col)
    p = torch.exp(scores - m)
    denom = p.sum(dim=-1, keepdim=True) + torch.exp(sinks_col - m)
    o_row = ((p @ kv_all) / denom).to(torch.bfloat16)
    lse_row = (torch.log(denom) + m).squeeze(-1)
    return o_row, lse_row


class _GoldenContext:
    """Prepared CPU tensors and per-row index selection for the golden reference."""

    def __init__(self, q: torch.Tensor, ori_kv: torch.Tensor, kwargs: dict):
        self.layout_q = kwargs.get("layout_q", "TND")
        self.layout_kv = kwargs.get("layout_kv", "PA_BBND")
        self.cmp_ratio = kwargs.get("cmp_ratio", 1)
        self.ori_mask_mode = kwargs.get("ori_mask_mode", 0)
        self.cmp_mask_mode = kwargs.get("cmp_mask_mode", 0)
        self.ori_win_left = kwargs.get("ori_win_left", -1)
        self.ori_win_right = kwargs.get("ori_win_right", -1)
        softmax_scale = kwargs.get("softmax_scale")
        self.scale = float(1.0 / math.sqrt(HEAD_DIM) if softmax_scale is None else softmax_scale)

        self.q_cpu = q.detach().cpu().to(torch.float32)
        self.ori_deq = dequant_dsv4_qm1_kv(ori_kv)
        cmp_kv = kwargs.get("cmp_kv")
        self.cmp_deq = dequant_dsv4_qm1_kv(cmp_kv) if cmp_kv is not None else None
        self.ori_bt = _cpu_or_none(kwargs.get("ori_block_table"))
        self.cmp_bt = _cpu_or_none(kwargs.get("cmp_block_table"))
        self.ori_si = _cpu_or_none(kwargs.get("ori_sparse_indices"))
        self.cmp_si = _cpu_or_none(kwargs.get("cmp_sparse_indices"))
        self.ori_tl = _cpu_or_none(kwargs.get("ori_topk_length"))
        self.cmp_tl = _cpu_or_none(kwargs.get("cmp_topk_length"))
        self._resolve_lengths(kwargs)
        self._resolve_sinks(kwargs.get("sinks"))

    def _resolve_lengths(self, kwargs: dict) -> None:
        num_batch, seq_q, cu_q, self.out, self.lse = _resolve_batch(
            self.q_cpu, self.layout_q, kwargs.get("cu_seqlens_q"), kwargs.get("seqused_q")
        )
        self.num_batch, self.seq_q, self.cu_q = num_batch, seq_q, cu_q
        self.seq_ori, self.cu_ori = _resolve_kv_lengths(
            kwargs.get("seqused_ori_kv"), kwargs.get("cu_seqlens_ori_kv"), self.ori_deq.shape[1], num_batch
        )
        self.seq_cmp = self.cu_cmp = self.restored_cmp = None
        if self.cmp_deq is None:
            return
        self.seq_cmp, self.cu_cmp = _resolve_kv_lengths(
            kwargs.get("seqused_cmp_kv"), kwargs.get("cu_seqlens_cmp_kv"), self.cmp_deq.shape[1], num_batch
        )
        res_cmp = _cpu_or_none(kwargs.get("cmp_residual_kv"))
        res_list = [int(x) for x in res_cmp.tolist()] if res_cmp is not None else None
        self.restored_cmp = _restored_cmp_lengths(self.seq_cmp, res_list, self.cmp_ratio, self.cmp_mask_mode)

    def _resolve_sinks(self, sinks: Optional[torch.Tensor]) -> None:
        num_heads = self.q_cpu.shape[-2]
        if sinks is not None:
            self.sinks_f32 = sinks.detach().cpu().reshape(-1).to(torch.float32)
        else:
            self.sinks_f32 = torch.full((num_heads,), -1e38, dtype=torch.float32)

    def _row_of(self, tensor: Optional[torch.Tensor], b: int, i_s1: int, t_global: int) -> Optional[torch.Tensor]:
        if tensor is None:
            return None
        return tensor[b, i_s1, 0] if self.layout_q == "BSND" else tensor[t_global, 0]

    def _ori_ids(self, b: int, i_s1: int, t_global: int) -> list[int]:
        kv_len = self.seq_ori[b]
        threshold = kv_len - self.seq_q[b] + i_s1 + 1
        left, right = _ori_window(self.ori_mask_mode, self.ori_win_left, self.ori_win_right, threshold, kv_len)
        indices_row = self._row_of(self.ori_si, b, i_s1, t_global)
        topk_row = self._row_of(self.ori_tl, b, i_s1, t_global)
        return _select_ids(indices_row, topk_row, right, left, right)

    def _cmp_ids(self, b: int, i_s1: int, t_global: int) -> list[int]:
        restored = self.restored_cmp[b]
        cmp_act = restored // self.cmp_ratio
        if self.cmp_mask_mode == 3:
            thr = (restored - self.seq_q[b] + i_s1 + 1) // self.cmp_ratio
        else:
            thr = cmp_act
        thr = max(0, min(thr, cmp_act))
        indices_row = self._row_of(self.cmp_si, b, i_s1, t_global)
        topk_row = self._row_of(self.cmp_tl, b, i_s1, t_global)
        return _select_ids(indices_row, topk_row, thr, 0, thr)

    def kv_rows(self, b: int, i_s1: int, t_global: int) -> torch.Tensor:
        """Dequantized KV of one query row, ori columns first, as a [S_tot, 512] FP32 tensor."""
        ori_ids = self._ori_ids(b, i_s1, t_global)
        parts = [_gather_physical_rows(self.ori_deq, ori_ids, b, self.layout_kv, self.ori_bt, self.cu_ori)]
        if self.cmp_deq is not None:
            cmp_ids = self._cmp_ids(b, i_s1, t_global)
            parts.append(_gather_physical_rows(self.cmp_deq, cmp_ids, b, self.layout_kv, self.cmp_bt, self.cu_cmp))
        return torch.cat(parts, dim=0)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        for b in range(self.num_batch):
            for i_s1 in range(self.seq_q[b]):
                t_global = self.cu_q[b] + i_s1
                q_row = self.q_cpu[b, i_s1] if self.layout_q == "BSND" else self.q_cpu[t_global]
                o_row, lse_row = _attend_row(q_row, self.kv_rows(b, i_s1, t_global), self.sinks_f32, self.scale)
                if self.layout_q == "BSND":
                    self.out[b, i_s1] = o_row
                    self.lse[b, 0, i_s1] = lse_row
                else:
                    self.out[t_global] = o_row
                    self.lse[0, t_global] = lse_row
        return self.out, self.lse


def _resolve_batch(
    q_cpu: torch.Tensor,
    layout_q: str,
    cu_seqlens_q: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
) -> tuple:
    """Batch count, per-batch query lengths, query prefix sums and the zeroed output buffers."""
    if layout_q == "BSND":
        num_batch, seq_len, num_heads, _ = q_cpu.shape
        if seqused_q is not None:
            seq_q = [int(x) for x in seqused_q.detach().cpu().tolist()]
        else:
            seq_q = [seq_len] * num_batch
        cu_q = [0]
        for length in seq_q:
            cu_q.append(cu_q[-1] + length)
        out = torch.zeros((num_batch, seq_len, num_heads, HEAD_DIM), dtype=torch.bfloat16)
        lse = torch.zeros((num_batch, 1, seq_len, num_heads), dtype=torch.float32)
        return num_batch, seq_q, cu_q, out, lse

    num_tokens, num_heads, _ = q_cpu.shape
    if cu_seqlens_q is not None:
        cu_q = [int(x) for x in cu_seqlens_q.detach().cpu().tolist()]
        num_batch = len(cu_q) - 1
        seq_q = [cu_q[i + 1] - cu_q[i] for i in range(num_batch)]
    elif seqused_q is not None:
        seq_q = [int(x) for x in seqused_q.detach().cpu().tolist()]
        num_batch = len(seq_q)
        cu_q = [0]
        for length in seq_q:
            cu_q.append(cu_q[-1] + length)
    else:
        num_batch = 1
        seq_q = [num_tokens]
        cu_q = [0, num_tokens]
    out = torch.zeros((num_tokens, num_heads, HEAD_DIM), dtype=torch.bfloat16)
    lse = torch.zeros((1, num_tokens, num_heads), dtype=torch.float32)
    return num_batch, seq_q, cu_q, out, lse


def _resolve_kv_lengths(
    seqused: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
    default_length: int,
    num_batch: int,
) -> tuple:
    """Per-batch KV lengths and prefix sums; the sums are None when only lengths are known."""
    if seqused is not None:
        seq = [int(x) for x in seqused.detach().cpu().tolist()]
        if cu_seqlens is not None:
            return seq, [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        return seq, None
    if cu_seqlens is not None:
        cu = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        return [cu[i + 1] - cu[i] for i in range(num_batch)], cu
    return [default_length] * num_batch, None


def _restored_cmp_lengths(
    seq_cmp: list[int],
    res_cmp: Optional[list[int]],
    cmp_ratio: int,
    cmp_mask_mode: int,
) -> list[int]:
    if cmp_mask_mode == 0 or cmp_ratio == 1 or res_cmp is None:
        return [v * cmp_ratio for v in seq_cmp]
    return [v * cmp_ratio + r for v, r in zip(seq_cmp, res_cmp)]


def mixed_quant_sparse_flash_mla_golden_cpu(
    q: torch.Tensor,
    quant_mode: int = 1,
    *,
    ori_kv: torch.Tensor,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 CPU reference matching AscendC mixed_quant_sparse_flash_mla (quant_mode=1).

    ``kwargs`` carries the same keyword arguments as the operator entry; names outside the
    supported set are rejected.
    """
    if quant_mode != 1:
        raise ValueError(f"quant_mode must be 1, got {quant_mode}")
    unknown = set(kwargs) - _KEYWORD_ARGS
    if unknown:
        raise TypeError(f"unsupported arguments: {sorted(unknown)}")
    out, lse = _GoldenContext(q, ori_kv, kwargs).forward()
    if not kwargs.get("return_softmax_lse", False):
        lse = torch.empty((0,), dtype=torch.float32)
    return out, lse
