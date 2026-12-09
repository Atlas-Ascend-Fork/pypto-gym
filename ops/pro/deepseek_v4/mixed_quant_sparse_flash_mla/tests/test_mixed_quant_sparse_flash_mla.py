# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""On-board NPU tests for DeepSeek-V4 MixedQuantSparseFlashMla (PyPTO-Pro, quant_mode=1)."""

import math
import os
import sys
import pytest
import torch
import torch_npu  # noqa: F401

# tests/ , tests/assets/ and op_kernel/ all sit next to each other.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_OP_DIR = os.path.dirname(_THIS_DIR)
# 强制把本算子的目录放到 sys.path 最前: 根 conftest 已注入 deepseek_v4_1 下同名算子的 op_kernel 模块.
for _path in (_THIS_DIR, os.path.join(_THIS_DIR, "assets"), os.path.join(_OP_DIR, "op_kernel")):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
from mixed_quant_sparse_flash_mla import (  # noqa: E402
    mixed_quant_sparse_flash_mla,
    mixed_quant_sparse_flash_mla_metadata,
)
from mixed_quant_sparse_flash_mla_golden_cpu import (  # noqa: E402
    HEAD_DIM,
    NOPE_DIM,
    NUM_GROUPS,
    ROPE_DIM,
    mixed_quant_sparse_flash_mla_golden_cpu,
    pack_dsv4_qm1_kv,
)
from mixed_quant_sparse_flash_mla_precision import (  # noqa: E402
    assert_mqsmla_close,
)

pytestmark = pytest.mark.soc("950")


def _i32(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device="npu")


def _make_qm1_kv_pool(shape_prefix: tuple[int, ...], seed: int, device="npu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rope = (torch.randn((*shape_prefix, 1, ROPE_DIM), generator=g) * 0.5).to(torch.bfloat16)
    nope = (torch.randn((*shape_prefix, 1, NOPE_DIM), generator=g) * 1.5).to(torch.float8_e4m3fn)
    scales = (torch.rand((*shape_prefix, 1, NUM_GROUPS), generator=g) * 0.4 + 0.1).to(torch.bfloat16)
    return pack_dsv4_qm1_kv(rope, nope, scales).to(device=device)


def _make_q_sinks(shape: tuple[int, ...], seed: int, device="npu"):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(shape, generator=g) * 0.5).to(torch.bfloat16).to(device=device)
    q_n = shape[-2]
    sinks = (torch.randn((q_n,), generator=g) * 0.5).to(torch.float32).to(device=device)
    return q, sinks


def _make_block_table(batch: int, max_pages: int, total_pages: int, seed: int, device="npu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total_pages, generator=g, dtype=torch.int32)
    bt = perm[: batch * max_pages].reshape(batch, max_pages).contiguous()
    return bt.to(device=device)


def _make_sparse_indices(seq_q: list[int], seq_cmp: list[int], k_cmp: int, seed: int) -> torch.Tensor:
    """Per-row random cmp indices; the trailing columns stay -1 and every row keeps 4 of them."""
    g = torch.Generator().manual_seed(seed)
    si = torch.full((sum(seq_q), 1, k_cmp), -1, dtype=torch.int32)
    for t in range(sum(seq_q)):
        lim = seq_cmp[0] if t < seq_q[0] else seq_cmp[1]
        valid = min(k_cmp - 4, lim)
        si[t, 0, :valid] = torch.randperm(lim, generator=g, dtype=torch.int32)[:valid]
    return si.to("npu")


def _run_and_compare(q: torch.Tensor, **op_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the operator and the CPU golden with the same keyword arguments, then compare them."""
    golden_kwargs = {name: value for name, value in op_kwargs.items() if name not in ("metadata", "rope_head_dim")}
    out, lse = mixed_quant_sparse_flash_mla(q, quant_mode=1, **op_kwargs)
    ref_out, ref_lse = mixed_quant_sparse_flash_mla_golden_cpu(q, quant_mode=1, **golden_kwargs)
    assert_mqsmla_close(out, ref_out, lse, ref_lse)
    return out, lse


def test_swa_pa_bbnd_sliding_window():
    batch = 2
    seq_q, seq_ori = [3, 5], [180, 260]
    max_pages = 5
    q, sinks = _make_q_sinks((sum(seq_q), 64, HEAD_DIM), seed=101)
    ori_kv = _make_qm1_kv_pool((batch * max_pages + 2, 64), seed=102)
    plan = dict(
        cu_seqlens_q=_i32([0, 3, 8]),
        seqused_ori_kv=_i32(seq_ori),
        ori_mask_mode=4,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    md = mixed_quant_sparse_flash_mla_metadata(
        64, 1, HEAD_DIM, quant_mode=1, batch_size=batch, has_ori_kv=True, has_cmp_kv=False, **plan
    )
    ori_bt = _make_block_table(batch, max_pages, batch * max_pages + 2, seed=103)
    _run_and_compare(
        q, ori_kv=ori_kv, ori_block_table=ori_bt, sinks=sinks, metadata=md, return_softmax_lse=True, **plan
    )


def test_csa_pa_bbnd_c4_causal_and_residual():
    batch = 2
    seq_q, seq_ori, seq_cmp = [2, 4], [259, 515], [64, 128]  # 259 = 64*4 + 3, 515 = 128*4 + 3
    cmp_res, ori_pages, cmp_pages, k_cmp = [3, 3], 9, 3, 48
    q, sinks = _make_q_sinks((sum(seq_q), 64, HEAD_DIM), seed=201)
    ori_kv = _make_qm1_kv_pool((batch * ori_pages + 2, 64), seed=202)
    cmp_kv = _make_qm1_kv_pool((batch * cmp_pages + 2, 64), seed=203)
    ori_bt = _make_block_table(batch, ori_pages, batch * ori_pages + 2, seed=204)
    cmp_bt = _make_block_table(batch, cmp_pages, batch * cmp_pages + 2, seed=205)
    plan = dict(
        cu_seqlens_q=_i32([0, 2, 6]),
        seqused_ori_kv=_i32(seq_ori),
        seqused_cmp_kv=_i32(seq_cmp),
        cmp_residual_kv=_i32(cmp_res),
        cmp_ratio=4,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    md = mixed_quant_sparse_flash_mla_metadata(
        64, 1, HEAD_DIM, quant_mode=1, batch_size=batch, cmp_topk=k_cmp, has_ori_kv=True, has_cmp_kv=True, **plan
    )
    cmp_si = _make_sparse_indices(seq_q, seq_cmp, k_cmp, seed=206)
    _run_and_compare(
        q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        cmp_sparse_indices=cmp_si,
        ori_block_table=ori_bt,
        cmp_block_table=cmp_bt,
        sinks=sinks,
        metadata=md,
        return_softmax_lse=True,
        **plan,
    )


def test_hca_pa_bbnd_continuous_cmp():
    seq_cmp = [150]  # > 128: two tiles on the cmp side
    q, sinks = _make_q_sinks((4, 64, HEAD_DIM), seed=301)
    ori_kv = _make_qm1_kv_pool((12, 64), seed=302)
    cmp_kv = _make_qm1_kv_pool((4, 64), seed=303)
    plan = dict(
        cu_seqlens_q=_i32([0, 4]),
        seqused_ori_kv=_i32([600]),
        seqused_cmp_kv=_i32(seq_cmp),
        cmp_residual_kv=_i32([0]),
        cmp_ratio=4,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=127,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    _run_and_compare(
        q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_block_table=_make_block_table(1, 10, 12, seed=304),
        cmp_block_table=_make_block_table(1, 3, 4, seed=305),
        sinks=sinks,
        return_softmax_lse=True,
        **plan,
    )


def test_full_sparse_csa_with_topk_lengths_and_empty_row():
    num_tokens, k_ori, k_cmp = 4, 140, 160
    q, sinks = _make_q_sinks((num_tokens, 64, HEAD_DIM), seed=401)
    ori_kv = _make_qm1_kv_pool((4, 64), seed=402)
    cmp_kv = _make_qm1_kv_pool((4, 64), seed=403)
    g = torch.Generator().manual_seed(406)
    ori_si = torch.randint(0, 200, (num_tokens, 1, k_ori), generator=g, dtype=torch.int32).to("npu")
    cmp_si = torch.randint(0, 200, (num_tokens, 1, k_cmp), generator=g, dtype=torch.int32).to("npu")
    # Row 0: empty (0, 0); Row 1: single token (1, 0); Row 2: exact 128 (128, 0); Row 3: multi-tile both (135, 145)
    plan = dict(
        cu_seqlens_q=_i32([0, num_tokens]),
        seqused_ori_kv=_i32([200]),
        seqused_cmp_kv=_i32([200]),
        ori_topk_length=_i32([[0], [1], [128], [135]]),
        cmp_topk_length=_i32([[0], [0], [0], [145]]),
        ori_mask_mode=0,
        cmp_mask_mode=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    out, lse = _run_and_compare(
        q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_si,
        cmp_sparse_indices=cmp_si,
        ori_block_table=_make_block_table(1, 4, 4, seed=404),
        cmp_block_table=_make_block_table(1, 4, 4, seed=405),
        sinks=sinks,
        return_softmax_lse=True,
        **plan,
    )
    assert torch.all(out[0].cpu() == 0), "Empty row output must be strictly zero"
    assert torch.allclose(lse[0, 0].cpu(), sinks.cpu(), atol=1e-6), "Empty row LSE must equal sinks"


@pytest.mark.parametrize("q_n", [16, 128])
def test_bsnd_layout_and_head_counts(q_n):
    """BSND layout + non-64 head counts (16 and 128) + return_softmax_lse=False."""
    batch, seq_q, seq_kv = 2, 3, 150
    q, sinks = _make_q_sinks((batch, seq_q, q_n, HEAD_DIM), seed=500 + q_n)
    ori_kv = _make_qm1_kv_pool((batch, seq_kv), seed=600 + q_n)
    _run_and_compare(
        q,
        ori_kv=ori_kv,
        sinks=sinks,
        ori_mask_mode=3,
        layout_q="BSND",
        layout_kv="BSND",
        return_softmax_lse=False,
    )
