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
"""Shared shape definitions and input generation for the index_score_topk baseline.

Seven shapes (init_blocks=1, local_blocks=9), fixed seeds, nonzero reproducible
FP32 -> BF16 inputs. Each score mode regenerates identical values from the same seeds.
Inputs are generated on the host as numpy arrays; the benchmark script
transfers all six tensors to the same NPU device before timing, reusing
the same tensors for both the PyPTO-Pro entry and the Torch baseline.
"""
import random

import numpy as np
import torch

HEADS = 16
DIM = 128
TOKENS_PER_BLOCK = 16
TOKENS_PER_CENTER = 4


def _decode_lengths(rng_seed, lo, hi, count):
    rng = random.Random(rng_seed)
    return [rng.randint(lo, hi) for _ in range(count)]


SHAPES = [
    {"id": 1, "name": "short-boundary-S2048", "B": 1, "q": 1,
     "S": [2048], "seed_q": 101, "seed_k": 201, "samples": 100,
     "note": "Tq=1 Tw=512 visible=128 short path"},
    {"id": 2, "name": "long-boundary-S2049", "B": 1, "q": 1,
     "S": [2049], "seed_q": 102, "seed_k": 202, "samples": 100,
     "note": "Tq=1 Tw=513 visible=129 long path"},
    {"id": 3, "name": "mtp-decode-B8", "B": 8, "q": 8,
     "S": _decode_lengths(100, 1024, 262144, 8),
     "seed_q": 103, "seed_k": 203, "samples": 50,
     "note": "Tq=64 Tw=sum ceil(S_i/4); random.Random(100).randint(1024,262144) x8"},
    {"id": 4, "name": "mtp-decode-B32", "B": 32, "q": 8,
     "S": _decode_lengths(101, 1024, 524288, 32),
     "seed_q": 104, "seed_k": 204, "samples": 50,
     "note": "Tq=256 Tw=sum ceil(S_i/4); random.Random(101).randint(1024,524288) x32"},
    {"id": 5, "name": "extend-S32768", "B": 1, "q": 4096,
     "S": [32768], "seed_q": 105, "seed_k": 205, "samples": 30,
     "note": "Tq=4096 Tw=8192"},
    {"id": 6, "name": "extend-S131072", "B": 1, "q": 4096,
     "S": [131072], "seed_q": 106, "seed_k": 206, "samples": 30,
     "note": "Tq=4096 Tw=32768"},
    {"id": 7, "name": "interleaved-B2", "B": 2, "q": 4,
     "S": [2049, 2049], "seed_q": 107, "seed_k": 207, "samples": 30,
     "interleave": True,
     "note": "Tq=8 Tw=1026 interleaved documents (6 short rows, 2 long rows)"},
]


def build_metadata(shape):
    """Right-aligned positions (S includes the current query), doc ids, prefix sums."""
    q = shape["q"]
    lengths = [int(s) for s in shape["S"]]
    centers = [(s + TOKENS_PER_CENTER - 1) // TOKENS_PER_CENTER for s in lengths]
    cu = [0]
    for c in centers:
        cu.append(cu[-1] + c)
    positions, qdocs = [], []
    for doc, s in enumerate(lengths):
        for j in range(q):
            positions.append(s - q + j)
            qdocs.append(doc)
    if shape.get("interleave"):
        # Interleaved documents: shuffle the (position, doc) pairs with a
        # deterministic seed so the row order is NOT doc-contiguous and the
        # kernel handles interleaved rows in their original order.
        pairs = list(zip(positions, qdocs))
        random.Random(int(shape["seed_q"]) + 1).shuffle(pairs)
        positions = [p for p, _ in pairs]
        qdocs = [d for _, d in pairs]
    return (np.asarray(positions, dtype=np.int64),
            np.asarray(qdocs, dtype=np.int64),
            np.asarray(lengths, dtype=np.int64),
            np.asarray(cu, dtype=np.int64))


def generate_inputs(shape):
    """Fixed-seed nonzero FP32 normal data rounded to BF16 (torch RNE)."""
    tq = shape["B"] * shape["q"]
    tw = int(sum((s + 3) // 4 for s in shape["S"]))
    rng_q = np.random.default_rng(shape["seed_q"])
    rng_k = np.random.default_rng(shape["seed_k"])
    q32 = rng_q.standard_normal((tq, HEADS, DIM), dtype=np.float32)
    k32 = rng_k.standard_normal((tw, 1, DIM), dtype=np.float32)
    q = torch.from_numpy(np.ascontiguousarray(q32)).to(torch.bfloat16)
    k = torch.from_numpy(np.ascontiguousarray(k32)).to(torch.bfloat16)
    positions, qdocs, dl, cc = build_metadata(shape)
    meta = {
        "shape_id": shape["id"], "name": shape["name"], "B": shape["B"],
        "q": shape["q"], "S": [int(s) for s in shape["S"]],
        "Tq": tq, "Tw": tw, "seed_q": shape["seed_q"], "seed_k": shape["seed_k"],
        "init_blocks": 1, "local_blocks": 9,
        "visible": [int((p + TOKENS_PER_BLOCK) // TOKENS_PER_BLOCK)
                    if p != -1 else 0 for p in positions],
    }
    return dict(q=q, k=k, positions=torch.from_numpy(positions),
                query_docs=torch.from_numpy(qdocs), doc_lengths=torch.from_numpy(dl),
                cu_centers=torch.from_numpy(cc), meta=meta)
