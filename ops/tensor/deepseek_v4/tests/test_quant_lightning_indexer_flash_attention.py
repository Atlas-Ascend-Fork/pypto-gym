#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
""" """
from collections import namedtuple
import logging
import math
import os
import sys

import pypto
import pytest
import torch
import torch_npu


_p = os.path.dirname(__file__)
while not os.path.isdir(os.path.join(_p, 'src')):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, 'ops', 'tensor'))
sys.path.insert(0, os.path.join(_p, 'tests', 'ops', 'tensor'))

from common_utils import gen_uniform_data
from deepseek_v4.op_kernel.quant_lightning_indexer_flash_attention_impl import (
    FusedLifaInputs,
    quant_lightning_indexer_flash_attention_graph,
)
from common_utils import compare


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, cos, sin):
    """
    q:   (t, n_q, rope_dim), bf16
    cos: (t, rope_dim), bf16
    sin: (t, rope_dim), bf16
    """
    input_dtype = q.dtype
    q_new = q.to(torch.float32)
    cos = cos.to(torch.float32)
    sin = sin.to(torch.float32)

    cos = torch.unsqueeze(cos, dim=1)  # [t, 1, rope_dim]
    sin = torch.unsqueeze(sin, dim=1)  # [t, 1, rope_dim]

    t, n, d = q_new.shape
    q_re = q_new.reshape(t, n, d // 2, 2)
    q_rotary = rotate_half(q_re).reshape(t, n, d)

    q_embed = (q_new * cos) + (q_rotary * -sin)

    if input_dtype != torch.float32:
        q_embed = q_embed.to(input_dtype)

    return q_embed


def quant_golden(x: torch.Tensor):
    x_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    max_value = torch.amax(torch.abs(x_fp32), dim=-1, keepdim=True)
    scale_quant = 127.0 / max_value
    y_fp32 = x_fp32 * scale_quant
    y_fp32 = y_fp32.view(x.shape)
    y_int32 = torch.round(y_fp32).to(torch.int32)  # rint mode
    y_int8 = torch.trunc(y_int32.to(x_dtype)).to(torch.int8)
    scale_dequant = 1.0 / scale_quant  # fp32
    return y_int8, scale_dequant


def compute_quant_lightning_indexer_prolog(inputs, params):
    qr = inputs[0]
    idx_wq_b = inputs[1]
    x = inputs[2]
    weights_proj = inputs[3]
    cos = inputs[4]
    sin = inputs[5]
    hadamard = inputs[6]
    qr_scale = inputs[7]
    idx_wq_b_scale = inputs[8]

    t = params.get("t")
    idx_nq = params.get("idx_nq")
    head_dim = params.get("head_dim")
    rope_dim = params.get("rope_dim")
    calc_dtype = torch.bfloat16

    q_fp32 = torch.matmul(qr.to(torch.int32), idx_wq_b.to(torch.int32)).to(torch.float32)  # (t, idx_nq * head_dim)
    q_fp32 = q_fp32 * qr_scale
    q_fp32 = q_fp32 * idx_wq_b_scale.reshape(1, idx_nq * head_dim)
    q_re = q_fp32.to(calc_dtype).reshape(t, idx_nq, head_dim)
    q_nope, q_rope = torch.split(q_re, [head_dim - rope_dim, rope_dim], dim=-1)
    q_roped = apply_rotary_pos_emb(q_rope, cos, sin)
    q = torch.cat([q_nope, q_roped], dim=-1)

    # matmul use float32 for arm: bfloat16 differs from x86, upcast for correctness
    # (t, idx_nq, head_dim) @ (1, head_dim, head_dim) -> (t, idx_nq, head_dim)
    q_hadamard = torch.matmul(q.to(torch.float32), hadamard.reshape(1, head_dim, head_dim).to(torch.float32)).to(
        calc_dtype
    )
    # dtype fp16, q_res (t, idx_nq, head_dim), q_scale (t, idx_nq, 1)
    q_int8, q_scale = quant_golden(q_hadamard)
    q_scale = q_scale.to(torch.float16).reshape(t, idx_nq)

    # matmul use float32 for arm: bfloat16 differs from x86, upcast for correctness
    weights = torch.matmul(x.to(torch.float32), weights_proj.to(torch.float32)).to(calc_dtype).to(torch.float32)
    weights = weights * (idx_nq**-0.5) * (head_dim**-0.5)
    weights = weights.to(torch.float16)

    return q_int8, weights, q_scale


def compute_quant_indexer_topk(inputs, params):
    """Return Top-K indices, shape (t, selected_count), int32."""
    q_int8, q_scale, weights, idx_key_cache, idx_key_scale, act_seq_key, block_table = inputs
    t = params.get("t")
    head_dim = params.get("head_dim")
    selected_count = params.get("selected_count")
    block_size = params.get("block_size")
    b = act_seq_key.shape[0]
    s1 = t // b
    key_2d = idx_key_cache.reshape(idx_key_cache.shape[0] * block_size, head_dim)
    k_scale_2d = idx_key_scale.reshape(idx_key_cache.shape[0], block_size)
    topk_res = torch.full((t, selected_count), -1, dtype=torch.int32)
    for b_idx in range(b):
        cur_seq = act_seq_key[b_idx].item()
        for s1_idx in range(s1):
            eff_seq = cur_seq - (s1 - s1_idx - 1)
            if eff_seq <= 0:
                continue
            t_idx = b_idx * s1 + s1_idx
            scores = torch.zeros(cur_seq, dtype=torch.float32)
            w_scale = (q_scale[t_idx, :].to(torch.float16) * weights[t_idx, :].to(torch.float16)).to(torch.float32)
            for block_idx in range((eff_seq + block_size - 1) // block_size):
                remain = min(block_size, eff_seq - block_idx * block_size)
                cbi = block_table[b_idx, block_idx].item()
                acc = torch.matmul(q_int8[t_idx, :, :].to(torch.int32),
                                    key_2d[cbi * block_size:cbi * block_size + remain, :].to(torch.int32).t())
                qk = torch.relu(acc.to(torch.float32) / 2048.0).to(torch.float16)
                w_qk = torch.matmul(w_scale.unsqueeze(0).to(torch.float32), qk.to(torch.float32)).squeeze(0)
                k_s = k_scale_2d[cbi, :remain].to(torch.float32)
                scores[block_idx * block_size:block_idx * block_size + remain] = w_qk * k_s
            k_num = min(selected_count, eff_seq)
            _, cur_index = torch.topk(scores[:eff_seq], k=k_num, largest=True)
            topk_res[t_idx, :k_num] = cur_index.to(torch.int32)
    return topk_res


def _compute_attention_s2_tile(input_data, params, s2_tile, ctx):
    """Per (b, s1, s2-tile) golden attention: gather sparse-compress KV via the
    topk indices, build ``kj`` (window + gathered), then run QK / softmax+sink /
    PV. Returns the partial attention output for this s2-tile."""
    (q, compress_kv, origin_kv, topk_indices, block_table, _, _,
     origin_block_table, _, atten_sink) = input_data
    block_size, scalar, topk, d_v, win_size = params
    b_idx, t_idx, cur_seq, s2_idx, start_block, end_block, start_offset, origin_cur_win_size = ctx
    _, n1, d = q.shape
    input_dtype = q.dtype
    kv_dtype = compress_kv.dtype
    atten_sink_2d = atten_sink.unsqueeze(-1)
    s2_tile_cur = min(s2_tile, cur_seq - s2_idx * s2_tile)
    s2_start = s2_tile * s2_idx
    topk_indices_tmp = topk_indices[t_idx, s2_start:s2_start + s2_tile_cur]
    slc_compress_kv = torch.zeros([s2_tile_cur, d_v], dtype=kv_dtype)
    for cur_s2_idx in range(s2_tile_cur):
        topk_index = topk_indices_tmp[cur_s2_idx]
        slc_block_idx = block_table[b_idx, topk_index // block_size]
        slc_compress_kv[cur_s2_idx, :] = compress_kv[slc_block_idx * block_size + topk_index % block_size, :]
    kv_list = []
    for block_idx in range(start_block, end_block + 1):
        pid = origin_block_table[b_idx, block_idx]
        kv_list.append(origin_kv[pid * block_size: (pid + 1) * block_size, :])
    win_kv_cache = torch.cat(kv_list, axis=0)[start_offset: start_offset + origin_cur_win_size, :]
    kj = torch.zeros([origin_cur_win_size + s2_tile_cur, d], dtype=kv_dtype)
    kj[:origin_cur_win_size, :] = win_kv_cache
    kj[origin_cur_win_size:, :] = slc_compress_kv
    qi = q[t_idx, :, :].reshape(n1, d)
    sij = torch.matmul(qi.to(torch.float32), kj.t().to(torch.float32))
    sij_scale = sij * scalar
    tilda_mij = sij_scale.amax(dim=-1, keepdims=True)
    tilda_pij = torch.exp(sij_scale - tilda_mij)
    tilda_lij = tilda_pij.sum(dim=-1, keepdims=True) + torch.exp(atten_sink_2d - tilda_mij)
    tmp_softmax = (tilda_pij / tilda_lij).to(input_dtype)
    return torch.matmul(tmp_softmax.to(torch.float32), kj.to(torch.float32))


def compute_attention_no_flash(input_data, params, s2_tile):
    (q, compress_kv, origin_kv, topk_indices, block_table, actual_seq_q, actual_seq,
     origin_block_table, origin_actual_seq, atten_sink) = input_data
    block_size, scalar, topk, d_v, win_size = params

    t, n1, d = q.shape
    t = actual_seq_q[-1]
    b = len(actual_seq)

    if topk_indices.ndim > 2:
        topk_indices = topk_indices.reshape(t, topk)

    atten_out_shape = [t, n1, d_v]
    input_dtype = q.dtype
    kv_dtype = compress_kv.dtype

    attention_output = torch.zeros(atten_out_shape, dtype=input_dtype)
    atten_sink_2d = atten_sink.unsqueeze(-1)

    for b_idx in range(b):
        cur_k_seq = actual_seq[b_idx]
        origin_cur_k_seq = origin_actual_seq[b_idx]
        s1 = actual_seq_q[b_idx + 1] - actual_seq_q[b_idx]

        for s1_idx in range(s1):
            t_idx = actual_seq_q[b_idx] + s1_idx
            cur_len = max(origin_cur_k_seq - s1 + 1 + s1_idx, 0)
            origin_cur_win_size = min(cur_len, win_size)
            valid_start_pos = cur_len - origin_cur_win_size
            valid_end_pos = cur_len - 1
            start_block = valid_start_pos // block_size
            start_offset = valid_start_pos % block_size
            end_block = valid_end_pos // block_size

            cur_seq = min(max(cur_k_seq - s1 + 1 + s1_idx, 0), topk)

            bn_per_batch = math.ceil(cur_seq / s2_tile)
            for s2_idx in range(bn_per_batch):
                ctx = (b_idx, t_idx, cur_seq, s2_idx, start_block, end_block,
                       start_offset, origin_cur_win_size)
                atten_out_part = _compute_attention_s2_tile(input_data, params, s2_tile, ctx)
            attention_output[t_idx, :, :] = atten_out_part.to(input_dtype)

    return attention_output


def gen_block_table(act_seq, block_size):
    block_num = 0
    block_num_each = []
    b = act_seq.shape[0]
    max_kv = max(act_seq)
    for cur_s in act_seq:
        cur_block_num = math.ceil(cur_s / block_size)
        block_num_each.append(cur_block_num)
        block_num += cur_block_num
    block_table_shape = [b, math.ceil(max_kv / block_size)]
    block_idx_list = torch.arange(0, block_num, 1)
    block_idx_list = block_idx_list[torch.randperm(block_idx_list.size(0))].to(torch.int32)

    block_table = -torch.ones(block_table_shape, dtype=torch.int32)

    block_table_bidx = 0
    block_idx = 0
    for cur_block in block_num_each:
        for j in range(cur_block):
            block_table[block_table_bidx, j] = block_idx_list[block_idx]
            block_idx += 1
        block_table_bidx += 1

    return block_num, block_table


PrologGolden = namedtuple(
    "PrologGolden",
    ["qr", "idx_wq_b", "x", "weights_proj", "cos", "sin", "hadamard", "qr_scale",
     "idx_wq_b_scale", "q_int8", "weights", "q_scale"],
)
IndexerGolden = namedtuple(
    "IndexerGolden",
    ["act_seq_key", "block_table", "idx_key_cache", "idx_key_scale", "block_num",
     "topk_indices"],
)
AttentionGolden = namedtuple(
    "AttentionGolden",
    ["query", "cmp_kv", "ori_kv", "ori_block_table", "atten_sink", "q_act_seqs",
     "softmax_scale", "golden"],
)


# Full golden: stage1 -> stage2 -> stage3
def _gen_prolog_golden(params):
    """Stage 1 golden: generate prolog inputs and compute q_int8/weights/q_scale."""
    t = params["t"]
    idx_nq = params["idx_nq"]
    head_dim = params["head_dim"]
    rope_dim = params["rope_dim"]
    q_lora_rank = params["q_lora_rank"]
    h = params["h"]
    qr_ori = gen_uniform_data([t, q_lora_rank], -127, 127, torch.int8)
    idx_wq_b_ori = gen_uniform_data([q_lora_rank, idx_nq * head_dim], -127, 127, torch.int8)
    x = gen_uniform_data([t, h], -1, 1, torch.bfloat16)
    weights_proj = gen_uniform_data([h, idx_nq], -0.1, 0.1, torch.bfloat16)
    cos = gen_uniform_data([t, rope_dim], -1, 1, torch.float32)
    sin = gen_uniform_data([t, rope_dim], -1, 1, torch.float32)
    hadamard = gen_uniform_data([head_dim, head_dim], -1, 1, torch.bfloat16)
    qr, qr_scale = quant_golden(qr_ori)
    idx_wq_b, idx_wq_b_scale = quant_golden(idx_wq_b_ori.t())
    idx_wq_b = idx_wq_b.t()
    prolog_inputs = [qr, idx_wq_b, x, weights_proj, cos, sin, hadamard, qr_scale, idx_wq_b_scale]
    q_int8, weights, q_scale = compute_quant_lightning_indexer_prolog(prolog_inputs, params)
    return PrologGolden(qr, idx_wq_b, x, weights_proj, cos, sin, hadamard, qr_scale,
                        idx_wq_b_scale, q_int8, weights, q_scale)


def _gen_indexer_golden(params, q_int8, q_scale, weights):
    """Stage 2 golden: generate indexer inputs and compute topk_indices."""
    b = params["b"]
    cur_seq = params["cur_seq"]
    block_size = params["block_size"]
    head_dim = params["head_dim"]
    act_seq_key = torch.tensor([cur_seq] * b, dtype=torch.int32)
    block_num, block_table = gen_block_table(act_seq_key, block_size)
    idx_key_cache = gen_uniform_data([block_num, block_size, 1, head_dim], -127, 127, torch.int8)
    idx_key_scale = gen_uniform_data([block_num, block_size, 1, 1], 0.1, 1.0, torch.float16)
    topk_inputs = (q_int8, q_scale, weights, idx_key_cache, idx_key_scale,
                   act_seq_key, block_table)
    topk_indices = compute_quant_indexer_topk(topk_inputs, params)
    return IndexerGolden(act_seq_key, block_table, idx_key_cache, idx_key_scale,
                         block_num, topk_indices)


def _gen_attention_golden(params, stage2):
    """Stage 3 golden: generate attention inputs, run no-flash golden attention."""
    act_seq_key, block_table, _, _, block_num, topk_indices = stage2
    t = params["t"]
    n_q = params["n_q"]
    d = params["d"]
    block_size = params["block_size"]
    win_size = params["win_size"]
    cmp_ratio = params["cmp_ratio"]
    cur_seq = params["cur_seq"]
    b = params["b"]
    s1 = params["s1"]
    selected_count = params["selected_count"]
    query_3d = gen_uniform_data([t, n_q, d], -1, 1, torch.bfloat16)
    query = query_3d.reshape(t * n_q, d)
    cmp_kv = gen_uniform_data([block_num * block_size, d], -1, 1, torch.bfloat16)
    ori_kv = gen_uniform_data([block_num * block_size, d], -1, 1, torch.bfloat16)
    _, ori_block_table = gen_block_table(act_seq_key, block_size)
    atten_sink = gen_uniform_data([n_q], -1, 1, torch.float32)
    q_act_seqs = torch.tensor([i * s1 for i in range(b + 1)], dtype=torch.int32)
    softmax_scale = d ** -0.5
    scfa_params = [block_size, softmax_scale, selected_count, d, win_size]
    origin_actual_seq = [cur_seq] * b
    actual_seq = [cur_seq // cmp_ratio] * b
    input_data = [query_3d, cmp_kv, ori_kv, topk_indices, block_table, q_act_seqs,
                  actual_seq, ori_block_table, origin_actual_seq, atten_sink]
    s2_tile = 512
    assert selected_count <= s2_tile, (
        f"selected_count ({selected_count}) must be <= s2_tile ({s2_tile}); "
        f"the golden attention assigns only the last s2-tile's result")
    atten_out = compute_attention_no_flash(input_data, scfa_params, s2_tile)
    golden = atten_out.reshape(t * n_q, d)
    return AttentionGolden(query, cmp_kv, ori_kv, ori_block_table, atten_sink,
                           q_act_seqs, softmax_scale, golden)


def gen_fused_golden(params):
    torch.manual_seed(42)
    stage1 = _gen_prolog_golden(params)
    (qr, idx_wq_b, x, weights_proj, cos, sin, hadamard, qr_scale, idx_wq_b_scale,
     q_int8, weights, q_scale) = stage1
    stage2 = _gen_indexer_golden(params, q_int8, q_scale, weights)
    attn = _gen_attention_golden(params, stage2)
    op_inputs = dict(
        qr=qr, idx_wq_b=idx_wq_b, x=x, weights_proj=weights_proj, cos=cos, sin=sin,
        hadamard=hadamard, qr_scale=qr_scale, idx_wq_b_scale=idx_wq_b_scale,
        idx_key_cache=stage2.idx_key_cache, idx_key_scale=stage2.idx_key_scale,
        act_seq_key=stage2.act_seq_key, block_table=stage2.block_table,
        query=attn.query, q_act_seqs=attn.q_act_seqs, ori_kv=attn.ori_kv,
        cmp_kv=attn.cmp_kv, ori_block_table=attn.ori_block_table,
        atten_sink=attn.atten_sink,
        selected_count=params["selected_count"], n_q=params["n_q"],
        softmax_scale=attn.softmax_scale, win_size=params["win_size"], cmp_ratio=params["cmp_ratio"],
    )
    return op_inputs, attn.golden


def do_test_fused(case_name, is_acl_graph=False):
    case_config = get_case_config(case_name)
    if not case_config:
        logging.error("Can't get config for Case(%s)", case_name)
        return False
    params = case_config
    logging.info(f"================ case_config: {case_config}")

    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    torch_npu.npu.config.allow_internal_format = True

    op_inputs, golden = gen_fused_golden(params)
    kwargs = dict(op_inputs)
    kwargs["idx_wq_b"] = torch_npu.npu_format_cast(op_inputs["idx_wq_b"].npu(), torch_npu.Format.FRACTAL_NZ)
    kwargs["weights_proj"] = torch_npu.npu_format_cast(op_inputs["weights_proj"].npu(), torch_npu.Format.FRACTAL_NZ)
    for k, v in list(kwargs.items()):
        if k not in ("selected_count", "n_q", "softmax_scale", "win_size", "cmp_ratio"):
            kwargs[k] = v.npu()
    inputs = FusedLifaInputs(**kwargs)

    if is_acl_graph:
        import torchair as tng
        from torchair.configs.compiler_config import CompilerConfig
        compiler_config = CompilerConfig()
        compiler_config.mode = "reduce-overhead"
        model = torch.compile(
            type("M", (torch.nn.Module,),
                 {"forward": lambda self, inputs: quant_lightning_indexer_flash_attention_graph(inputs)})(),
            dynamic=False, fullgraph=True,
            backend=tng.get_npu_backend(compiler_config=compiler_config))
        attention_out = model(inputs)
    else:
        attention_out = quant_lightning_indexer_flash_attention_graph(inputs)

    torch_npu.npu.synchronize()
    compare(attention_out.cpu(), golden.to(torch.bfloat16), "attention_out",
            atol=params.get("atol", 0.0001), rtol=params.get("rtol", 0.0078125),
            max_error_ratio=0.005)
    return True


def get_case_config(case_name: str):
    base = dict(
        idx_nq=64, head_dim=128, rope_dim=64, q_lora_rank=1024, h=4096,
        block_size=128, win_size=128, cmp_ratio=4, n_q=64, d=512,
    )
    configs = {
        "fused_b64_s2_seq8k_topk512_d": dict(base, b=64, s1=2, t=128, cur_seq=8192,
                                             selected_count=512, atol=0.005, rtol=0.0078125),
        "fused_b1_s1_seq130_topk64_d": dict(base, b=1, s1=1, t=1, cur_seq=130,
                                            selected_count=64, atol=0.0001, rtol=0.0078125),
        "fused_b1_s1_seq130_topk256_d": dict(base, b=1, s1=1, t=1, cur_seq=130,
                                             selected_count=256, atol=0.0001, rtol=0.0078125),
    }
    return configs.get(case_name)


@pytest.mark.skip(reason="large test case")
@pytest.mark.soc("950", "910")
def test_fused_b64_s2_seq8k_topk512_acl_graph():
    """fused decode acl_graph case."""
    do_test_fused("fused_b64_s2_seq8k_topk512_d", is_acl_graph=True)


@pytest.mark.skip(reason="large test case")
@pytest.mark.soc("950", "910")
def test_fused_b64_s2_seq8k_topk512_d():
    """fused decode case."""
    do_test_fused("fused_b64_s2_seq8k_topk512_d")


@pytest.mark.soc("950", "910")
def test_fused_b1_s1_seq130_topk64_d():
    """fused pure decode case."""
    do_test_fused("fused_b1_s1_seq130_topk64_d")


@pytest.mark.soc("950", "910")
def test_fused_b1_s1_seq130_topk256_d():
    """fused decode case, TOPK_LT_SC branch."""
    do_test_fused("fused_b1_s1_seq130_topk256_d")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(filename)s:%(lineno)d - %(levelname)s: %(message)s",
        level=logging.INFO,
    )
    test_fused_b1_s1_seq130_topk64_d()
