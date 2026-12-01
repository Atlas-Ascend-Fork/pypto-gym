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
"""Fused Lightning Indexer + Sparse-Compress Flash Attention.

Fuses Prolog (q_int8 dequant + Hadamard + RoPE), Indexer (fixpipe score +
topk), and SCFA (sparse-compress flash attention) into one PyPTO kernel.
q/q_scale/weights/topk_res stay as in-kernel scratch GM, never returned to eager.
"""
import logging
import sys
from collections import namedtuple
from dataclasses import dataclass

import pypto
import torch
from torch._dynamo import allow_in_graph
from torch._subclasses.fake_tensor import FakeTensor
from pypto.experimental import gather_in_ub

from deepseek_v4.common import PrologCtx, quant_lightning_indexer_prolog_compute


# indexer constants
MAX_LI_S1 = 4
MAX_LI_S2 = 128 * 1024

# sparse-compress flash attention constants
MAX_S2 = 131072
MAX_TOPK = 2048

REQUIRED_N_Q = 64
REQUIRED_WIN_SIZE = 128
REQUIRED_CMP_RATIO = 4

SHAPE_DIM1 = 1
SHAPE_DIM2 = 2


@dataclass
class FusedTileConfig:
    # indexer (prolog) tile config
    prolog_unroll_list: list
    # indexer (decode) tile config
    indexer_unroll_list: list
    cube_l1_reuse_setting: dict
    vec_nbuffer_setting: dict
    s1_tile: int
    topk_tile: int
    c1_tile: list
    c2_tile: list
    extend_param: dict
    # sparse-compress flash attention tile config
    scfa_g_tile: int
    scfa_c1_tile_shape: list
    scfa_v1_tile_shape: list
    scfa_c2_tile_shape: list
    scfa_cube_l1_reuse_setting: dict


@dataclass
class FusedLifaInputs:
    # indexer (prolog) inputs
    qr: torch.Tensor
    idx_wq_b: torch.Tensor
    x: torch.Tensor
    weights_proj: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    hadamard: torch.Tensor
    qr_scale: torch.Tensor
    idx_wq_b_scale: torch.Tensor
    # indexer (decode) inputs
    idx_key_cache: torch.Tensor
    idx_key_scale: torch.Tensor
    act_seq_key: torch.Tensor
    block_table: torch.Tensor
    # sparse-compress flash attention inputs
    query: torch.Tensor
    q_act_seqs: torch.Tensor
    ori_kv: torch.Tensor
    cmp_kv: torch.Tensor
    ori_block_table: torch.Tensor
    atten_sink: torch.Tensor
    # scalar params
    selected_count: int
    n_q: int
    softmax_scale: float
    win_size: int
    cmp_ratio: int


def check_input_shape_dtype(inputs: FusedLifaInputs):
    _check_prolog_input_shape(inputs)
    _check_indexer_decode_input_shape(inputs)
    _check_indexer_input_dtype(inputs)
    _check_attention_input_shape_dtype(inputs)


def _check_2d_shape(tensor, name, desc, dim0=None, dim1=None):
    """Raise ValueError unless ``tensor`` is 2D with the expected axis sizes.

    ``dim0``/``dim1`` are checked only when not None; ``desc`` is the symbolic
    expected shape used in the error message (e.g. ``(t, q_lora_rank)``)."""
    shape = tensor.shape
    if len(shape) != 2:
        raise ValueError(f"{name} shape need to be: {desc}, but got: {shape}")
    if dim0 is not None and shape[0] != dim0:
        raise ValueError(f"{name} shape need to be: {desc}, but got: {shape}")
    if dim1 is not None and shape[1] != dim1:
        raise ValueError(f"{name} shape need to be: {desc}, but got: {shape}")


def _check_prolog_input_shape(inputs: FusedLifaInputs):
    qr, idx_wq_b, x, weights_proj, cos, sin, hadamard, qr_scale, idx_wq_b_scale = (
        inputs.qr, inputs.idx_wq_b, inputs.x, inputs.weights_proj,
        inputs.cos, inputs.sin, inputs.hadamard, inputs.qr_scale, inputs.idx_wq_b_scale,
    )
    q_lora_rank = 1024
    idx_nq = 64
    head_dim = 128
    rope_dim = 64
    h = 4096
    t = qr.size(0)
    _check_2d_shape(qr, "qr", "(t, q_lora_rank)", dim1=q_lora_rank)
    _check_2d_shape(idx_wq_b, "idx_wq_b", "(q_lora_rank, idx_nq * head_dim)",
                    dim0=q_lora_rank, dim1=idx_nq * head_dim)
    _check_2d_shape(x, "x", "(t, h)", dim0=t, dim1=h)
    _check_2d_shape(weights_proj, "weights_proj", "(h, idx_nq)", dim0=h, dim1=idx_nq)
    _check_2d_shape(cos, "cos", "(t, rope_dim)", dim0=t, dim1=rope_dim)
    _check_2d_shape(sin, "sin", "(t, rope_dim)", dim0=t, dim1=rope_dim)
    _check_2d_shape(hadamard, "hadamard", "(head_dim, head_dim)", dim0=head_dim, dim1=head_dim)
    _check_2d_shape(qr_scale, "qr_scale", "(t, 1)", dim0=t, dim1=1)
    _check_2d_shape(idx_wq_b_scale, "idx_wq_b_scale", "(idx_nq * head_dim, 1)",
                    dim0=idx_nq * head_dim, dim1=1)


def _check_indexer_decode_input_shape(inputs: FusedLifaInputs):
    idx_key_cache, idx_key_scale, selected_count = (
        inputs.idx_key_cache, inputs.idx_key_scale, inputs.selected_count,
    )
    head_dim = 128
    block_size = 128
    if not (
        len(idx_key_cache.shape) == 4
        and idx_key_cache.size(2) == 1
        and idx_key_cache.size(3) == head_dim
        and idx_key_cache.size(1) == block_size
    ):
        raise ValueError(
            f"idx_key_cache shape need to be: (block_num, {block_size}, 1, {head_dim}), "
            f"but got: {idx_key_cache.shape}"
        )
    if not (len(idx_key_scale.shape) == 4 and idx_key_scale.size(2) == 1 and idx_key_scale.size(3) == 1):
        raise ValueError(
            f"idx_key_scale shape need to be: (block_num, block_size, 1, 1), "
            f"but got: {idx_key_scale.shape}"
        )
    if selected_count <= 0:
        raise ValueError(f"selected_count need to be positive, but got: {selected_count}")
    if selected_count > MAX_TOPK:
        raise ValueError(
            f"selected_count must be <= {MAX_TOPK} (SCFA gather is UB-limited; "
            f"only 512 is tested), but got: {selected_count}"
        )
    t = inputs.qr.size(0)
    b = inputs.act_seq_key.shape[0]
    if t % b != 0:
        raise ValueError(f"t ({t}) must be divisible by b ({b})")
    s1 = t // b
    if s1 > MAX_LI_S1:
        raise ValueError(
            f"s1 = t // b = {s1} must be <= MAX_LI_S1 ({MAX_LI_S1}), but got: {s1}"
        )


def _check_indexer_input_dtype(inputs: FusedLifaInputs):
    qr, idx_wq_b, x, weights_proj, cos, sin, hadamard, qr_scale, idx_wq_b_scale = (
        inputs.qr, inputs.idx_wq_b, inputs.x, inputs.weights_proj,
        inputs.cos, inputs.sin, inputs.hadamard, inputs.qr_scale, inputs.idx_wq_b_scale,
    )
    idx_key_cache, idx_key_scale, act_seq_key, block_table = (
        inputs.idx_key_cache, inputs.idx_key_scale, inputs.act_seq_key, inputs.block_table,
    )
    if not (qr.dtype == idx_wq_b.dtype == idx_key_cache.dtype == torch.int8):
        raise ValueError(
            f"expected qr, idx_wq_b and idx_key_cache dtype to be torch.int8, "
            f"but got: {qr.dtype}, {idx_wq_b.dtype} and {idx_key_cache.dtype}"
        )
    if not (x.dtype == weights_proj.dtype == hadamard.dtype == torch.bfloat16):
        raise ValueError(
            f"expected x, weights_proj and hadamard dtype to be torch.bfloat16 "
            f"but got: {x.dtype}, {weights_proj.dtype} and {hadamard.dtype}"
        )
    # cos/sin are consumed in fp32 by inverse_rope_3d anyway, so accept the
    # native fp32 RoPE tables and skip the lossy fp32->bf16->fp32 round-trip.
    if not (cos.dtype == sin.dtype == torch.float32):
        raise ValueError(f"expected cos and sin dtype to be torch.float32, but got: {cos.dtype} and {sin.dtype}")
    if not (qr_scale.dtype == idx_wq_b_scale.dtype == torch.float32):
        raise ValueError(
            f"expected qr_scale and idx_wq_b_scale dtype to be torch.float32, "
            f"but got: {qr_scale.dtype} and {idx_wq_b_scale.dtype}"
        )
    if not (idx_key_scale.dtype == torch.float16):
        raise ValueError(f"expected idx_key_scale dtype to be torch.float16, but got: {idx_key_scale.dtype}")
    if not (act_seq_key.dtype == torch.int32):
        raise ValueError(f"expected act_seq_key dtype to be torch.int32, but got: {act_seq_key.dtype}")
    if not (block_table.dtype == torch.int32):
        raise ValueError(f"expected block_table dtype to be torch.int32, but got: {block_table.dtype}")


def _check_attention_input_shape_dtype(inputs: FusedLifaInputs):
    query, q_act_seqs, ori_kv, cmp_kv, ori_block_table, atten_sink = (
        inputs.query, inputs.q_act_seqs, inputs.ori_kv, inputs.cmp_kv,
        inputs.ori_block_table, inputs.atten_sink,
    )
    n_q, win_size, cmp_ratio = inputs.n_q, inputs.win_size, inputs.cmp_ratio
    t = inputs.qr.size(0)
    if not (query.dtype == ori_kv.dtype == cmp_kv.dtype == torch.bfloat16):
        raise ValueError(
            f"expected query, ori_kv and cmp_kv dtype to be torch.bfloat16, "
            f"but got: {query.dtype}, {ori_kv.dtype} and {cmp_kv.dtype}"
        )
    if not (query.dim() == 2 and query.size(0) == t * n_q):
        raise ValueError(
            f"query shape need to be: (t*n_q, d) = ({t * n_q}, d), "
            f"but got: {query.shape} (n_q={n_q}, t={t})"
        )
    if not (ori_kv.dim() == 2 and ori_kv.size(1) == query.size(1)):
        raise ValueError(f"ori_kv shape need to be: (N, {query.size(1)}), but got: {ori_kv.shape}")
    if not (cmp_kv.dim() == 2 and cmp_kv.size(1) == query.size(1)):
        raise ValueError(f"cmp_kv shape need to be: (N, {query.size(1)}), but got: {cmp_kv.shape}")
    if not (atten_sink.dim() == 1 and atten_sink.dtype == torch.float32):
        raise ValueError(f"atten_sink need to be 1D fp32, but got: {atten_sink.shape} {atten_sink.dtype}")
    if not (q_act_seqs.dtype == torch.int32):
        raise ValueError(f"expected q_act_seqs dtype to be torch.int32, but got: {q_act_seqs.dtype}")
    if not (ori_block_table.dtype == torch.int32):
        raise ValueError(f"expected ori_block_table dtype to be torch.int32, but got: {ori_block_table.dtype}")
    if n_q != REQUIRED_N_Q:
        raise ValueError(f"n_q must be {REQUIRED_N_Q} (kernel hardcodes scfa_g_tile), but got: {n_q}")
    if win_size != REQUIRED_WIN_SIZE:
        raise ValueError(f"win_size must be {REQUIRED_WIN_SIZE}, but got: {win_size}")
    if cmp_ratio != REQUIRED_CMP_RATIO:
        raise ValueError(f"cmp_ratio must be {REQUIRED_CMP_RATIO}, but got: {cmp_ratio}")


_DEFAULT_TILE_CONFIG = FusedTileConfig(
    prolog_unroll_list=[128, 64, 32, 16, 8, 1],
    indexer_unroll_list=[128, 64, 32, 16, 8, 4, 1],
    cube_l1_reuse_setting={0: 16},
    vec_nbuffer_setting={-1: 16},
    s1_tile=2,
    topk_tile=8192,
    c1_tile=[64, 64, 128, 128, 128, 128],
    c2_tile=[128, 128, 64, 64, 128, 128],
    extend_param={"scale": 1 / 2048.0, "relu_type": pypto.ReLuType.RELU},
    scfa_g_tile=64,
    scfa_c1_tile_shape=[64, 64, 128, 512, 128, 128],
    scfa_v1_tile_shape=[32, 640],
    scfa_c2_tile_shape=[64, 64, 128, 640, 256, 256],
    scfa_cube_l1_reuse_setting={-1: 2, 0: 8},
)


@allow_in_graph
def npu_quant_lightning_indexer_flash_attention(inputs: FusedLifaInputs):
    """NPU interface for the fused Lightning Indexer + SCFA operator.

    Returns ``attention_out`` (bf16, ``(t*n_q, d)``).
    """

    t = inputs.qr.size(0)

    check_input_shape_dtype(inputs)

    idx_nq = inputs.weights_proj.size(1)
    head_dim = inputs.hadamard.size(0)

    q = torch.empty([t, idx_nq, head_dim], dtype=inputs.qr.dtype, device=inputs.qr.device)
    weights = torch.empty([t, idx_nq], dtype=torch.float16, device=inputs.qr.device)
    q_scale = torch.empty([t, idx_nq], dtype=torch.float16, device=inputs.qr.device)
    topk_res = torch.empty([t, 1, inputs.selected_count], dtype=torch.int32,
                            device=inputs.qr.device)
    attention_out = torch.empty(
        [t * inputs.n_q, inputs.query.size(1)], dtype=inputs.query.dtype,
        device=inputs.qr.device)

    if not isinstance(inputs.qr, FakeTensor):
        kernel_inputs = [
            inputs.qr, inputs.idx_wq_b, inputs.x, inputs.weights_proj,
            inputs.cos, inputs.sin, inputs.hadamard, inputs.qr_scale, inputs.idx_wq_b_scale,
            inputs.idx_key_cache, inputs.idx_key_scale, inputs.act_seq_key, inputs.block_table,
            inputs.query, inputs.q_act_seqs, inputs.ori_kv,
            inputs.cmp_kv, inputs.ori_block_table, inputs.atten_sink,
            q, weights, q_scale, topk_res, attention_out,
        ]
        quant_lightning_indexer_flash_attention_kernel(
            *kernel_inputs, _DEFAULT_TILE_CONFIG, inputs.selected_count, inputs.n_q,
            inputs.softmax_scale, inputs.win_size, inputs.cmp_ratio,
        )

    return attention_out


IndexerBlockCtx = namedtuple("IndexerBlockCtx", [
    "query_2d", "key_2d", "k_scale_2d", "block_table", "w_scale", "max_tensor",
    "b_idx", "s1_tile_idx", "q_offset", "cur_block", "cur_seq",
    "s1_tile", "idx_n_heads", "index_d", "block_size",
    "c1_tile", "c2_tile", "extend_param", "indexer_unroll_list",
])


def _indexer_qk_subblock(ctx, bn_idx, unroll_loop, first_mm_collect):
    for sub_bn_idx in range(unroll_loop):
        idx_in_block = bn_idx + sub_bn_idx
        cur_block_idx = ctx.block_table[ctx.b_idx, idx_in_block]
        tail_seq = pypto.min(ctx.block_size,
                             ctx.cur_seq - (idx_in_block * ctx.block_size))
        cur_q = pypto.view(ctx.query_2d,
                          [ctx.s1_tile * ctx.idx_n_heads, ctx.index_d],
                          [ctx.q_offset, 0])
        k_block = pypto.view(ctx.key_2d,
                            [ctx.block_size, ctx.index_d],
                            [cur_block_idx * ctx.block_size, 0],
                            valid_shape=[tail_seq, ctx.index_d])
        qk_dot = pypto.matmul(cur_q, k_block, pypto.DT_FP16,
                              a_trans=False, b_trans=True,
                              extend_params=ctx.extend_param)
        pypto.assemble(qk_dot, [0, sub_bn_idx * ctx.block_size],
                       first_mm_collect)


def _indexer_block_loop(ctx: IndexerBlockCtx):
    for bn_idx, unroll_loop in pypto.loop_unroll(
        0, ctx.cur_block, 1, name="LOOP_BLOCK_NUM", idx_name="bn_idx",
        unroll_list=ctx.indexer_unroll_list,):
        first_mm_collect = pypto.tensor(
            [ctx.s1_tile * ctx.idx_n_heads, ctx.block_size * unroll_loop],
            pypto.DT_FP16, "first_mm_collect")
        pypto.set_cube_tile_shapes([ctx.c1_tile[0], ctx.c1_tile[1]],
                                   [ctx.c1_tile[2], ctx.c1_tile[3]],
                                   [ctx.c1_tile[4], ctx.c1_tile[5]])
        _indexer_qk_subblock(ctx, bn_idx, unroll_loop, first_mm_collect)

        pypto.set_vec_tile_shapes(
            pypto.min(ctx.s1_tile * ctx.idx_n_heads, ctx.block_size),
            ctx.block_size)
        qk_3d = pypto.reshape(
            first_mm_collect,
            [ctx.s1_tile, ctx.idx_n_heads, unroll_loop * ctx.block_size],
            inplace=True)
        pypto.set_cube_tile_shapes(
            [ctx.c2_tile[0], ctx.c2_tile[1]], [ctx.c2_tile[2], ctx.c2_tile[3]],
            [ctx.c2_tile[4], ctx.c2_tile[5]])
        w_qk = pypto.matmul(ctx.w_scale, qk_3d, pypto.DT_FP32,
                            a_trans=False, b_trans=False)
        second_mm = pypto.reshape(
            w_qk, [ctx.s1_tile, unroll_loop * ctx.block_size], inplace=True)

        ks_assemble = pypto.tensor(
            [1, unroll_loop * ctx.block_size], pypto.DT_FP16, "ks_assemble")
        pypto.set_vec_tile_shapes(1, ctx.block_size)

        for idx in range(unroll_loop):
            cur_block_idx = ctx.block_table[ctx.b_idx, bn_idx + idx]
            k_s_block = pypto.view(
                ctx.k_scale_2d, [1, ctx.block_size], [cur_block_idx, 0],
                valid_shape=[1, pypto.min(
                    ctx.block_size,
                    ctx.cur_seq - (bn_idx + idx) * ctx.block_size)])
            pypto.assemble(pypto.clone(k_s_block),
                           [0, idx * ctx.block_size], ks_assemble)

        pypto.set_vec_tile_shapes(1, 16 * ctx.block_size)
        k_res = pypto.mul(second_mm, pypto.cast(ks_assemble, pypto.DT_FP32))
        pypto.assemble(k_res,
                       [ctx.s1_tile_idx * ctx.s1_tile, bn_idx * ctx.block_size],
                       ctx.max_tensor)


IndexerPhaseCtx = namedtuple("IndexerPhaseCtx", [
    "q", "q_scale", "weights", "idx_key_cache", "idx_key_scale", "act_seq_key",
    "block_table", "topk_res", "tile_config", "selected_count",
])

IndexerTopkCtx = namedtuple("IndexerTopkCtx", [
    "topk_res", "max_tensor", "selected_count", "topk_tile",
    "xdtype", "dxdtype", "pad_value", "pad_idx_value",
])


def _indexer_topk(ctx: IndexerTopkCtx, b_idx, s1, cur_seq, s1_idx):
    pypto.set_vec_tile_shapes(1, ctx.topk_tile)
    casual_offset = s1 - s1_idx - 1
    eff_seq = cur_seq - casual_offset
    src_offset = s1_idx
    dst_offset = b_idx * s1 + s1_idx
    pad_sc = pypto.tensor([1, ctx.selected_count], ctx.xdtype, "pad_sc")

    for _ in pypto.loop(eff_seq < ctx.selected_count, name="TOPK_LT_SC", idx_name="un_used"):
        # input pad -inf; res_value pad -inf; res_index pad -1
        pypto.set_pass_options(sg_set_scope=1)
        pypto.set_vec_tile_shapes(1, ctx.selected_count)
        ax = pypto.view(ctx.max_tensor, [1, ctx.selected_count], [src_offset, 0],
                        valid_shape=[1, eff_seq])
        bx = pypto.full([1, ctx.selected_count], ctx.pad_value, pypto.DT_FP32,
                        valid_shape=[1, ctx.selected_count - eff_seq])
        pypto.assemble(pypto.clone(ax), [0, 0], pad_sc)
        pypto.assemble(bx, [0, eff_seq], pad_sc)
        pypto.set_pass_options(sg_set_scope=-1)
        _, res_index = pypto.topk(pad_sc, k=ctx.selected_count, dim=-1, largest=True)
        index_valid = pypto.view(res_index, [1, ctx.selected_count], [0, 0],
                                 valid_shape=[1, eff_seq])
        pypto.set_vec_tile_shapes(1, 1, ctx.selected_count)
        index_3d = pypto.reshape(index_valid, [1, 1, ctx.selected_count],
                                 valid_shape=[1, 1, eff_seq])
        index_pad = pypto.full([1, 1, ctx.selected_count], ctx.pad_idx_value, ctx.dxdtype,
                               valid_shape=[1, 1, ctx.selected_count - eff_seq])
        pypto.assemble(pypto.clone(index_3d), [dst_offset, 0, 0], ctx.topk_res)
        pypto.assemble(index_pad, [dst_offset, 0, eff_seq], ctx.topk_res)

    for _ in pypto.loop(eff_seq >= ctx.selected_count, name="TOPK_GE_SC", idx_name="un_used"):
        pypto.set_vec_tile_shapes(1, ctx.topk_tile)
        eff_in = pypto.view(ctx.max_tensor, [1, MAX_LI_S2], [src_offset, 0],
                            valid_shape=[1, eff_seq])
        # RADIX_SELECT is A5-only; default topk keeps the kernel portable.
        _, res_index = pypto.topk(eff_in, k=ctx.selected_count, dim=-1, largest=True)
        pypto.set_vec_tile_shapes(1, 1, ctx.topk_tile)
        eff_3d = pypto.reshape(res_index, [1, 1, ctx.selected_count])
        pypto.assemble(pypto.clone(eff_3d), [dst_offset, 0, 0], ctx.topk_res)


def _indexer_phase(ctx: IndexerPhaseCtx):
    tile_config = ctx.tile_config
    # vector graph fuse optimization
    pypto.set_pass_options(vec_nbuffer_setting=tile_config.vec_nbuffer_setting)
    # cube graph fuse optimization
    pypto.set_pass_options(cube_l1_reuse_setting=tile_config.cube_l1_reuse_setting)

    t = ctx.q.shape[0]
    s1_tile = tile_config.s1_tile
    topk_tile = tile_config.topk_tile
    b = ctx.act_seq_key.shape[0]
    block_num = ctx.idx_key_cache.shape[0]
    idx_n_heads = ctx.q.shape[SHAPE_DIM1]
    index_d = ctx.q.shape[SHAPE_DIM2]
    block_size = ctx.idx_key_cache.shape[SHAPE_DIM1]

    s1 = t // b  # s1 of each batch is equal in decode process
    s1_loop = (s1 + s1_tile - 1) // s1_tile

    xdtype = pypto.DT_FP32
    dxdtype = pypto.DT_INT32
    pad_idx_value = -1
    pad_value = -sys.float_info.max

    # reshape will not generate real datamove; q stays 3D int8, q_scale /
    # weights stay fp16 and are only reinterpreted for the indexer matmul.
    query_2d = pypto.reshape(ctx.q, [t * idx_n_heads, index_d], inplace=True)
    q_scale_3d = pypto.reshape(ctx.q_scale, [t, 1, idx_n_heads], inplace=True)
    key_2d = pypto.reshape(ctx.idx_key_cache, [block_num * block_size, index_d], inplace=True)
    weight_3d = pypto.reshape(ctx.weights, [t, 1, idx_n_heads], inplace=True)
    k_scale_2d = pypto.reshape(ctx.idx_key_scale, [block_num, block_size], inplace=True)

    # static tensor for rawShape assemble: declared once and reused across batches
    max_tensor = pypto.tensor([MAX_LI_S1, MAX_LI_S2], pypto.DT_FP32, "max_tensor")
    topk_ctx = IndexerTopkCtx(
        ctx.topk_res, max_tensor, ctx.selected_count, topk_tile,
        xdtype, dxdtype, pad_value, pad_idx_value,
    )
    for b_idx in pypto.loop(0, b, 1, name="LI_LOOP_BATCH", idx_name="b_idx"):
        cur_seq = ctx.act_seq_key[b_idx]
        cur_block = (cur_seq + block_size - 1) // block_size
        for s1_tile_idx in pypto.loop(0, s1_loop, 1, name="LI_LOOP_S1", idx_name="s1_loop"):
            pypto.set_vec_tile_shapes(s1_tile, 1, idx_n_heads)
            cur_qs = pypto.view(q_scale_3d, [s1_tile, 1, idx_n_heads],
                                [b_idx * s1 + s1_tile * s1_tile_idx, 0, 0])
            cur_w = pypto.view(weight_3d, [s1_tile, 1, idx_n_heads],
                               [b_idx * s1 + s1_tile * s1_tile_idx, 0, 0])
            w_scale = pypto.mul(cur_qs, cur_w)  # (s1_tile, 1, idx_n_heads), fp16 * fp16
            q_offset = b_idx * s1 * idx_n_heads + s1_tile_idx * s1_tile * idx_n_heads
            _indexer_block_loop(IndexerBlockCtx(
                query_2d, key_2d, k_scale_2d, ctx.block_table, w_scale, max_tensor,
                b_idx, s1_tile_idx, q_offset, cur_block, cur_seq,
                s1_tile, idx_n_heads, index_d, block_size,
                tile_config.c1_tile, tile_config.c2_tile, tile_config.extend_param,
                tile_config.indexer_unroll_list,
            ))
        for s1_idx in pypto.loop(0, s1, 1, name="LOOP_TOPK_S1", idx_name="s1_idx"):
            _indexer_topk(topk_ctx, b_idx, s1, cur_seq, s1_idx)


ScfaPhaseCtx = namedtuple("ScfaPhaseCtx", [
    "query", "q_act_seqs", "act_seq_key", "ori_kv", "cmp_kv", "ori_block_table",
    "block_table", "atten_sink", "topk_res", "attention_out",
    "tile_config", "selected_count", "n_q", "softmax_scale", "win_size", "cmp_ratio",
])

ScfaTileCtx = namedtuple("ScfaTileCtx", [
    "query", "ori_kv", "cmp_kv", "ori_block_table", "block_table",
    "cmp_sparse_indices", "atten_sink_2d", "attention_out", "q_act_seqs",
    "d", "attn_dtype", "g_tile", "c1_tile", "v1_tile", "c2_tile",
    "topk_tile", "sel_tile", "kv_tile", "attn_block_size",
    "softmax_scale", "n_q", "win_size",
])


def _scfa_gather_kj(ctx: ScfaTileCtx, batch_idx, t_idx, cur_win_size,
                    start_block, start_offset, end_block, cur_topk_size):
    """Window select + sparse-compress gather: build the ``kj`` tile in UB."""
    physical_block_id_0 = ctx.ori_block_table[batch_idx, start_block]
    physical_block_id_1 = ctx.ori_block_table[batch_idx, end_block]
    kj = pypto.tensor([ctx.sel_tile, ctx.d], ctx.attn_dtype, "kj")
    pypto.set_semantic_label("Sa_V0")
    # ---- window select: GM --> UB  [win_tile, d]
    pypto.set_vec_tile_shapes(128, 512)
    cur_kv_block_0_size = cur_win_size - start_offset
    kv_block_0 = pypto.view(ctx.ori_kv, [ctx.win_size, ctx.d],
                            [physical_block_id_0 * ctx.attn_block_size + start_offset, 0],
                            valid_shape=[cur_kv_block_0_size, ctx.d])
    pypto.assemble(pypto.clone(kv_block_0), [0, 0], kj)
    if pypto.cond(start_block < end_block):
        pypto.set_vec_tile_shapes(128, 512)
        cur_kv_block_1_size = cur_win_size - cur_kv_block_0_size
        kv_block_1 = pypto.view(ctx.ori_kv, [ctx.win_size, ctx.d],
                                [physical_block_id_1 * ctx.attn_block_size, 0],
                                valid_shape=[cur_kv_block_1_size, ctx.d])
        pypto.assemble(pypto.clone(kv_block_1), [cur_kv_block_0_size, 0], kj)

    # ---- gather: GM --> UB  [topk_tile, d]
    pypto.set_vec_tile_shapes(128, 512)
    cur_cmp_sparse_indices = pypto.view(ctx.cmp_sparse_indices, [1, ctx.topk_tile],
                                        [t_idx, 0], valid_shape=[1, cur_topk_size])
    # View is wider than the actual row (max_blocks); only valid entries
    # are indexed via cur_cmp_sparse_indices, so the spill is benign.
    cur_block_table = pypto.view(ctx.block_table, [1, MAX_S2 // ctx.attn_block_size],
                                 [batch_idx, 0])
    cmp_kv_view = pypto.view(ctx.cmp_kv, [ctx.topk_tile, ctx.d], [0, 0],
                             valid_shape=[cur_topk_size, ctx.d])
    compress_kv = gather_in_ub(cmp_kv_view, cur_cmp_sparse_indices, cur_block_table,
                               ctx.attn_block_size, -2)
    pypto.assemble(compress_kv, [cur_win_size, 0], kj)
    return kj


def _scfa_tile(ctx: ScfaTileCtx, batch_idx, slc_idx, cur_win_size,
               start_block, start_offset, end_block, cur_topk_size):
    """Per-token sparse-compress flash attention for one query group."""
    t_idx = ctx.q_act_seqs[batch_idx] + slc_idx
    cur_offset = t_idx * ctx.n_q
    cur_s2_tile = cur_win_size + cur_topk_size
    kj = _scfa_gather_kj(ctx, batch_idx, t_idx, cur_win_size,
                         start_block, start_offset, end_block, cur_topk_size)

    pypto.set_semantic_label("Sa_C1")
    pypto.set_cube_tile_shapes([ctx.c1_tile[0], ctx.c1_tile[1]],
                               [ctx.c1_tile[2], ctx.c1_tile[3]],
                               [ctx.c1_tile[4], ctx.c1_tile[5]])
    qv = pypto.view(ctx.query, [ctx.g_tile, ctx.d], [cur_offset, 0],
                    valid_shape=[ctx.g_tile, ctx.d])
    kv_after_gather = pypto.view(kj, [ctx.kv_tile, ctx.d], [0, 0],
                                 valid_shape=[cur_s2_tile, ctx.d])
    sij = pypto.matmul(qv, kv_after_gather, pypto.DT_FP32, a_trans=False, b_trans=True)

    pypto.set_semantic_label("Sa_V1")
    pypto.set_vec_tile_shapes(ctx.v1_tile[0], ctx.v1_tile[1])
    sij_scale = pypto.mul(sij, ctx.softmax_scale)
    tilda_mij_reduce = pypto.amax(sij_scale, dim=-1, keepdim=True)
    t_sub = pypto.sub(sij_scale, tilda_mij_reduce)
    tilda_pij = pypto.exp(t_sub)
    tilda_lij_reduce = pypto.sum(tilda_pij, dim=-1, keepdim=True)
    sink_sub_res = pypto.sub(ctx.atten_sink_2d, tilda_mij_reduce)
    sink_exp_res = pypto.exp(sink_sub_res)
    tilda_lij_reduce = pypto.add(tilda_lij_reduce, sink_exp_res)
    t_softmax = pypto.div(tilda_pij, tilda_lij_reduce)
    tilda_pij_f16 = pypto.cast(t_softmax, ctx.attn_dtype)

    pypto.set_semantic_label("Sa_C2")
    pypto.set_cube_tile_shapes([ctx.c2_tile[0], ctx.c2_tile[1]],
                               [ctx.c2_tile[2], ctx.c2_tile[3]],
                               [ctx.c2_tile[4], ctx.c2_tile[5]])
    pypto.set_matrix_size([tilda_pij_f16.shape[0], tilda_pij_f16.shape[1], kj.shape[1]])
    vj = pypto.view(kj, [ctx.kv_tile, ctx.d], [0, 0], valid_shape=[cur_s2_tile, ctx.d])
    q1 = pypto.matmul(tilda_pij_f16, vj, ctx.attn_dtype)

    pypto.assemble(q1, [cur_offset, 0], ctx.attention_out)


def _scfa_phase(ctx: ScfaPhaseCtx):
    tile_config = ctx.tile_config
    # vector/cube graph fuse optimization tuned for the attention matmuls.
    pypto.set_pass_options(cube_l1_reuse_setting=tile_config.scfa_cube_l1_reuse_setting)
    pypto.experimental.set_operation_options(combine_axis=True)

    t = ctx.topk_res.shape[0]
    topk = ctx.selected_count
    attn_block_size = 128
    batch_size_sym = ctx.q_act_seqs.shape[0] - 1  # actual_seq_q has b+1 entries
    tile_ctx = ScfaTileCtx(
        query=ctx.query, ori_kv=ctx.ori_kv, cmp_kv=ctx.cmp_kv,
        ori_block_table=ctx.ori_block_table, block_table=ctx.block_table,
        # Reinterpret (t, 1, selected_count) -> (t, selected_count) in-place.
        cmp_sparse_indices=pypto.reshape(ctx.topk_res, [t, topk], inplace=True),
        atten_sink_2d=pypto.reshape(ctx.atten_sink, [ctx.atten_sink.shape[0], 1], inplace=True),
        attention_out=ctx.attention_out, q_act_seqs=ctx.q_act_seqs,
        d=ctx.query.shape[1], attn_dtype=ctx.query.dtype,
        g_tile=tile_config.scfa_g_tile, c1_tile=tile_config.scfa_c1_tile_shape,
        v1_tile=tile_config.scfa_v1_tile_shape, c2_tile=tile_config.scfa_c2_tile_shape,
        topk_tile=topk, sel_tile=ctx.win_size * 2 + topk, kv_tile=ctx.win_size + topk,
        attn_block_size=attn_block_size, softmax_scale=ctx.softmax_scale,
        n_q=ctx.n_q, win_size=ctx.win_size,
    )
    for batch_idx in pypto.loop(0, batch_size_sym, 1, name="SCFA_LOOP_BATCH", idx_name="bIdx"):
        cur_s1 = ctx.q_act_seqs[batch_idx + 1] - ctx.q_act_seqs[batch_idx]
        ori_act_seq = ctx.act_seq_key[batch_idx]
        for slc_idx in pypto.loop(0, cur_s1, 1, name="SCFA_LOOP_S1", idx_name="s1Idx"):
            cur_len = pypto.max(ori_act_seq - cur_s1 + 1 + slc_idx, 0)
            cur_win_size = pypto.min(cur_len, ctx.win_size)
            cur_valid_start_pos = cur_len - cur_win_size
            cur_valid_end_pos = cur_len - 1
            start_block = cur_valid_start_pos // attn_block_size
            start_offset = cur_valid_start_pos % attn_block_size
            end_block = cur_valid_end_pos // attn_block_size
            cur_topk_size = (ori_act_seq // ctx.cmp_ratio - cur_s1 + 1 + slc_idx).max(0).min(topk)
            _scfa_tile(tile_ctx, batch_idx, slc_idx, cur_win_size,
                       start_block, start_offset, end_block, cur_topk_size)


@pypto.frontend.jit(
    pass_options={
        "cube_l1_reuse_setting": {-1: 2, 1: 1},
        "vec_nbuffer_setting": {0: 2},
    },
    runtime_options={
        "stitch_function_max_num": 128,
        "device_sched_mode": 1,
        # Activate the runtime's memory-driven stitch mode.
        # Empirically 1GB gives the best decode perf (8 stitch funcs).
        "max_workspace_kb": 1048576,
        "ready_on_host_tensors": ["act_seq_key", "block_table", "q_act_seqs", "ori_block_table"],
    },
)
def quant_lightning_indexer_flash_attention_kernel(
    qr: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_INT8),
    idx_wq_b: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_INT8, format=pypto.TileOpFormat.TILEOP_NZ),
    x: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16),
    weights_proj: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_BF16, format=pypto.TileOpFormat.TILEOP_NZ),
    cos: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP32),
    sin: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP32),
    hadamard: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_BF16),
    qr_scale: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP32),
    idx_wq_b_scale: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_FP32),
    idx_key_cache: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC, pypto.STATIC], pypto.DT_INT8),
    idx_key_scale: pypto.Tensor([pypto.STATIC, pypto.STATIC, pypto.STATIC, pypto.STATIC], pypto.DT_FP16),
    act_seq_key: pypto.Tensor([pypto.DYNAMIC], pypto.DT_INT32),
    block_table: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_INT32),
    query: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16),
    q_act_seqs: pypto.Tensor([pypto.DYNAMIC], pypto.DT_INT32),
    ori_kv: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16),
    cmp_kv: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16),
    ori_block_table: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_INT32),
    atten_sink: pypto.Tensor([pypto.STATIC], pypto.DT_FP32),
    q: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC, pypto.STATIC], pypto.DT_INT8),
    weights: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP16),
    q_scale: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_FP16),
    topk_res: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC, pypto.STATIC], pypto.DT_INT32),
    attention_out: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16),
    tile_config, selected_count, n_q, softmax_scale, win_size, cmp_ratio,
):
    """JIT-compiled fused Lightning Indexer (Prolog + Indexer) + SCFA kernel.

    The decorator sets the pass/runtime options.  The body fuses three phases:
    Prolog (q_int8 dequant + Hadamard + RoPE), Indexer (fixpipe score +
    topk), and SCFA (sparse-compress flash attention).

    Per-tensor shape/dtype/format is declared by the ``pypto.Tensor`` args
    above; ``q``, ``weights``, ``q_scale``, ``topk_res`` and
    ``attention_out`` are scratch tensors allocated by the caller.
    """
    # ============================ Phase 1: Prolog ============================
    quant_lightning_indexer_prolog_compute(PrologCtx(
        qr, idx_wq_b, x, weights_proj, cos, sin, hadamard, qr_scale, idx_wq_b_scale,
        q, weights, q_scale, tile_config.prolog_unroll_list,
    ))
    # ============================ Phase 2: Indexer ============================
    _indexer_phase(IndexerPhaseCtx(
        q, q_scale, weights, idx_key_cache, idx_key_scale, act_seq_key, block_table,
        topk_res, tile_config, selected_count,
    ))
    # ============================ Phase 3: SCFA ============================
    _scfa_phase(ScfaPhaseCtx(
        query, q_act_seqs, act_seq_key, ori_kv, cmp_kv, ori_block_table, block_table,
        atten_sink, topk_res, attention_out, tile_config, selected_count, n_q,
        softmax_scale, win_size, cmp_ratio,
    ))


pyptolib = torch.library.Library("pypto", "FRAGMENT")
pyptolib.define(
    "quant_lightning_indexer_flash_attention(Tensor qr, Tensor idx_wq_b, Tensor x, Tensor weights_proj, "
    "Tensor cos, Tensor sin, Tensor hadamard, Tensor qr_scale, Tensor idx_wq_b_scale, Tensor idx_key_cache, "
    "Tensor idx_key_scale, Tensor act_seq_key, Tensor block_table, Tensor query, Tensor q_act_seqs, "
    "Tensor ori_kv, Tensor cmp_kv, Tensor ori_block_table, Tensor atten_sink, int selected_count, "
    "int n_q, float softmax_scale, int win_size, int cmp_ratio) -> (Tensor)"
)


@torch.library.impl(pyptolib, "quant_lightning_indexer_flash_attention", "Meta")
def quant_lightning_indexer_flash_attention(*args):
    inputs = FusedLifaInputs(*args)
    attention_out = torch.zeros(
        [inputs.qr.size(0) * inputs.n_q, inputs.query.size(1)],
        dtype=inputs.query.dtype, device=inputs.qr.device,
    )
    return attention_out


try:
    @torch.library.impl(pyptolib, "quant_lightning_indexer_flash_attention", "NPU")
    def quant_lightning_indexer_flash_attention(*args):
        return npu_quant_lightning_indexer_flash_attention(FusedLifaInputs(*args))
except Exception as e:
    if "could not parse dispatch key: NPU" in str(e):
        logging.warning("Skip: torchair not installed, skip NPU registration for "
                        "operator 'quant_lightning_indexer_flash_attention'")
    else:
        logging.warning(f"Skip: Unexpected error: {e}")


def quant_lightning_indexer_flash_attention_graph(inputs: FusedLifaInputs):
    return torch.ops.pypto.quant_lightning_indexer_flash_attention(
        inputs.qr, inputs.idx_wq_b, inputs.x, inputs.weights_proj,
        inputs.cos, inputs.sin, inputs.hadamard, inputs.qr_scale, inputs.idx_wq_b_scale,
        inputs.idx_key_cache, inputs.idx_key_scale, inputs.act_seq_key, inputs.block_table,
        inputs.query, inputs.q_act_seqs, inputs.ori_kv, inputs.cmp_kv,
        inputs.ori_block_table, inputs.atten_sink,
        inputs.selected_count, inputs.n_q, inputs.softmax_scale,
        inputs.win_size, inputs.cmp_ratio,
    )
