#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent Torch composition, CPU/NPU input generation and accuracy checks.

The BF16 reference rounds the intermediate probability before PV, then uses
FP32 accumulation and BF16 output. CPU FP64 mode omits that intermediate cast
and is a separate mathematical diagnostic. No PyPTO kernel code is reused.
"""

import importlib
import logging
import math
import os
import zlib
from pathlib import Path

import numpy as np
import torch

CASES = ((4096, 32768), (4096, 65536), (4096, 131072), (4096, 262144), (4096, 524288), (8192, 1048576))
NUM_HEADS = 64
HEAD_DIM = 512
TOPK = 2051
SCALE = 1 / math.sqrt(HEAD_DIM)
OUTPUT_REL_FLOOR = 0.05
OUTPUT_REL_TOL = 0.05
LSE_ABS_TOL = 0.01


def make_inputs(tokens, kv_tokens, seed=20261026, topk=TOPK):
    """Return CPU tensors; default seed reproduces the six shared input files."""
    name = f"s{tokens}_kv{kv_tokens}"
    shared = os.environ.get("SMLA_INPUT_DIR")
    if shared and seed == 20261026 and topk == TOPK:
        inputs = torch.load(Path(shared) / name / "inputs.pt", map_location="cpu", weights_only=True)
        q, kv, indices, sinks = (inputs[n] for n in ("q", "ori_kv", "ori_sparse_indices", "sinks"))
    else:
        rng = np.random.RandomState(seed + zlib.crc32(name.encode()) % 100000)
        q = torch.from_numpy(rng.uniform(-1, 1, (tokens, NUM_HEADS, HEAD_DIM)).astype(np.float32)).bfloat16()
        kv = torch.from_numpy(rng.uniform(-1, 1, (kv_tokens, 1, HEAD_DIM)).astype(np.float32)).bfloat16()
        indices = torch.from_numpy(rng.randint(0, min(kv_tokens, topk), (tokens, 1, topk), dtype=np.int32))
        sinks = torch.full((NUM_HEADS,), -float("inf"), dtype=torch.float32)
    lengths = torch.full((tokens, 1), topk, dtype=torch.int32)
    return q, kv, indices, lengths, sinks


def iter_reference(q, kv, indices, lengths, sinks, scale=SCALE, chunk_tokens=16, fp64=False):
    """Same Torch operator composition on CPU and NPU, with bounded KV workspace."""
    dtype = torch.float64 if fp64 else torch.float32
    topk = indices.shape[-1]
    keys = kv[:, 0]
    positions = torch.arange(topk, device=q.device).view(1, -1)
    for start in range(0, q.shape[0], chunk_tokens):
        end = min(q.shape[0], start + chunk_tokens)
        ids = indices[start:end, 0].long()
        valid = (positions < lengths[start:end].reshape(-1, 1)) & (ids >= 0) & (ids < kv.shape[0])
        selected = keys[ids.clamp(0, kv.shape[0] - 1)].to(dtype)
        scores = torch.bmm(q[start:end].to(dtype), selected.transpose(1, 2)) * scale
        scores = scores.masked_fill(~valid[:, None, :], -float("inf"))
        sink = sinks.to(dtype).view(1, NUM_HEADS, 1).expand(end - start, -1, -1)
        combined = torch.cat((scores, sink), dim=-1)
        lse = torch.logsumexp(combined, dim=-1)
        safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
        probability = torch.exp(scores - safe_lse.unsqueeze(-1))
        if not fp64:
            probability = probability.to(torch.bfloat16).float()
        result = torch.bmm(probability, selected)
        if not fp64:
            result = result.to(torch.bfloat16)
        yield start, end, result, lse if fp64 else lse.float()


def reference(q, kv, indices, lengths, sinks, scale=SCALE, chunk_tokens=16):
    """BF16 out / FP32 LSE; operations execute on the input tensors' device."""
    out = torch.empty_like(q)
    lse = torch.empty((1, q.shape[0], NUM_HEADS), dtype=torch.float32, device=q.device)
    for start, end, result, normalizer in iter_reference(q, kv, indices, lengths, sinks, scale, chunk_tokens):
        out[start:end] = result
        lse[0, start:end] = normalizer
    return out, lse


def assert_close(actual, expected):
    """Preserve the existing SMLA regression tolerances; not a GPU L2 verdict."""
    out, lse = (v.detach().cpu().float() for v in actual)
    ref_out, ref_lse = (v.detach().cpu().float() for v in expected)
    if out.shape != ref_out.shape or lse.shape != ref_lse.shape:
        raise AssertionError("accuracy comparison failed: out.shape == ref_out.shape and lse.shape == ref_lse.shape")
    if not (torch.isfinite(out).all() and torch.isfinite(ref_out).all()):
        raise AssertionError("accuracy comparison failed: torch.isfinite(out).all() and torch.isfinite(ref_out).all()")
    if not torch.equal(torch.isfinite(lse), torch.isfinite(ref_lse)):
        raise AssertionError("accuracy comparison failed: torch.equal(torch.isfinite(lse), torch.isfinite(ref_lse))")
    if not torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse)):
        raise AssertionError("accuracy comparison failed: torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse))")
    if torch.isnan(lse).any() or torch.isnan(ref_lse).any():
        raise AssertionError(
            "accuracy comparison failed: not torch.isnan(lse).any() and (not torch.isnan(ref_lse).any())"
        )
    relative = (out - ref_out).abs() / ref_out.abs().clamp_min(OUTPUT_REL_FLOOR)
    max_relative = float(relative.max())
    finite = torch.isfinite(ref_lse)
    max_lse = float((lse[finite] - ref_lse[finite]).abs().max()) if finite.any() else 0.0
    if not math.isfinite(max_relative) or max_relative >= OUTPUT_REL_TOL:
        raise AssertionError(max_relative)
    if not math.isfinite(max_lse) or max_lse >= LSE_ABS_TOL:
        raise AssertionError(max_lse)
    return {
        "out_floored_max_relative": max_relative,
        "out_max_absolute": float((out - ref_out).abs().max()),
        "lse_max_absolute": max_lse,
    }


# ===== self-check: NPU mode against CPU mode =====


def _validate(device=None):
    """Cross-check the single Torch reference on CPU and NPU."""
    log = logging.getLogger(__name__)
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        log.info("NPU backend unavailable; reference remains usable on CPU")
        return
    if not torch.npu.is_available() or torch.npu.device_count() == 0:
        log.info("NPU unavailable; reference remains usable on CPU")
        return
    device = device or f"npu:{os.environ.get('TILE_FWK_DEVICE_ID', '0')}"
    torch.set_num_threads(4)
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    for name, tokens, seed in (("full_topk", 8, 20261203), ("mixed_lengths", 7, 20261205)):
        inputs = list(make_inputs(tokens, 4096, seed=seed))
        if name == "mixed_lengths":
            inputs[3][:, 0] = torch.tensor([0, 1, 3, 4, 127, 128, 2051], dtype=torch.int32)
            inputs[2][4, 0, :3] = torch.tensor([-1, 9999, 2])
            inputs[4][::2] = 0.5
        expected = reference(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4])
        actual = reference(
            inputs[0].to(device), inputs[1].to(device), inputs[2].to(device), inputs[3].to(device), inputs[4].to(device)
        )
        torch.npu.synchronize()
        metrics = assert_close(actual, expected)
        log.info("[%s] %s", name, metrics)
    log.info("sparse_flash_mla golden NPU/CPU self-check passed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _validate()
