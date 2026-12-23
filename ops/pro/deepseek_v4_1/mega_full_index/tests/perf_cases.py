# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""All CANNBotDSL mega_full_index performance cases and their input builders."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import sys
import torch

_TESTS = Path(__file__).resolve().parent
for _path in (str(_TESTS), str(_TESTS / "assets")):
    if _path not in sys.path:
        sys.path.insert(0, _path)
import mega_full_index_golden as golden  # noqa: E402


@dataclass(frozen=True)
class GuardCase:
    name: str
    seq: int
    kv: int
    storage_mode: int = 1
    return_value: bool = True
    scenario: str = "random"
    permute: bool = False
    padded_stride: bool = False
    duplicate_skip: bool = False
    output_guard: bool = False
    graph: bool = False
    offset: bool = False
    repeat: bool = False
    active_q: int | None = None
    runtime_lengths: tuple[int, int] | None = None
    zero_inputs: bool = False


MAIN_CASES = (
    GuardCase("s8-kv8192-m1-values", 8, 8192),
    GuardCase(
        "s8-kv8192-m0-index-only-repeat-negative",
        8,
        8192,
        storage_mode=0,
        return_value=False,
        scenario="negative",
        duplicate_skip=True,
        repeat=True,
    ),
    GuardCase(
        "s6-kv16384-m1-paged-guard",
        6,
        16384,
        permute=True,
        padded_stride=True,
        output_guard=True,
    ),
    GuardCase("s8-kv8191-m1-active3-tail", 8, 8191, active_q=3),
    GuardCase("s8-kv8192-m1-zero-inputs", 8, 8192, zero_inputs=True),
    GuardCase("s8-kv8192-m1-empty-kv", 8, 8192, runtime_lengths=(0, 0)),
    GuardCase("s16-kv8192-m1-graph-offset", 16, 8192, graph=True, offset=True),
    GuardCase("s8-kv131073-m1-candidate", 8, 131073),
    GuardCase("s8-kv1048576-m1-candidate-1m", 8, 1048576),
)


@dataclass(frozen=True)
class BatchCase:
    batch: int
    seq: int
    mode: int
    kv: int = 129
    graph: bool = False
    values: bool = True
    padded: bool = False

    @property
    def name(self):
        return f"b{self.batch}-s{self.seq}-kv{self.kv}-m{self.mode}"


def _batch_case_grid():
    """Build the small batch/mode cross product in a predictable order."""
    cases = []
    for batch in (2, 3, 4):
        for seq in (6, 8, 16):
            for mode in (0, 1):
                cases.append(
                    BatchCase(
                        batch,
                        seq,
                        mode,
                        graph=batch == 3 and seq == 16 and (mode == 1),
                        values=mode == 1,
                        padded=seq == 6,
                    )
                )
    return tuple(cases)


BATCH_CASES = (
    _batch_case_grid()
    + tuple((BatchCase(batch, 8, batch % 2, kv=8192) for batch in (2, 3, 4)))
    + (
        BatchCase(2, 6, 1, kv=16385),
        BatchCase(3, 8, 0, kv=131073),
        BatchCase(4, 16, 1, kv=1048576),
    )
)
ALL_CASES = tuple((("main", c.name, c) for c in MAIN_CASES)) + tuple(
    (("batch", c.name, c) for c in BATCH_CASES)
)


def _padded_cache(tensor):
    stride = (tensor.stride(0) + 64, *tensor.stride()[1:])
    span = (tensor.shape[0] - 1) * stride[0] + tensor[0].numel()
    backing = torch.full((span,), 165, device=tensor.device, dtype=tensor.dtype)
    view = torch.as_strided(backing, tensor.shape, stride)
    view.copy_(tensor)
    return (view, backing)


def build_main(case: GuardCase):
    opts = {}
    if case.active_q is not None:
        opts["active_q"] = case.active_q
    inp = golden.make_inputs(
        case.seq,
        case.kv,
        seed=2026,
        scenario=case.scenario,
        permute=case.permute,
        padded_stride=case.padded_stride,
        **opts,
    )
    if case.zero_inputs:
        for name in ("x", "qr", "latent"):
            inp[name].view(torch.uint8).zero_()
    if case.runtime_lengths is not None:
        active_q, used_k = case.runtime_lengths
        inp["seqused_q"].fill_(active_q)
        inp["seqused_k"].fill_(used_k)
        inp["cache_index"].fill_(-1)
    if case.duplicate_skip:
        inp["cache_index"][0] = -1
        inp["cache_index"][-1] = inp["cache_index"][1]
    if case.offset:
        inp["output_idx_offset"] = (
            torch.arange(case.seq, dtype=torch.int32, device=inp["x"].device) + 17
        )[:, None]
    if case.storage_mode == 0:
        data, scale = golden.unpack_cache(inp["k_cache"])
        inp["k_cache"], inp["k_scale_cache"] = (data.npu(), scale.npu())
        if case.padded_stride:
            for name in ("k_cache", "k_scale_cache"):
                tensor = inp[name]
                stride = (tensor.stride(0) + 64, *tensor.stride()[1:])
                span = (tensor.shape[0] - 1) * stride[0] + tensor[0].numel()
                storage = torch.full(
                    (span,), 165, dtype=torch.uint8, device=tensor.device
                )
                padded = torch.as_strided(storage, tensor.shape, stride)
                padded.copy_(tensor)
                inp[name] = padded
    return dict(
        inp,
        softmax_scale=1.0 / 64.0,
        norm_eps=1e-20,
        storage_mode=case.storage_mode,
        return_value=case.return_value,
    )


ROW_INPUTS = (
    "x",
    "qr",
    "descale_qr",
    "q_rope_sin",
    "q_rope_cos",
    "latent",
    "k_rope_sin",
    "k_rope_cos",
    "output_idx_offset",
)
SHARED_INPUTS = ("wqb", "ww", "descale_wqb", "wk", "norm_weight")


def _batch_inputs(case: BatchCase):
    singles = []
    for batch in range(case.batch):
        length = max(1, case.kv - batch * 17)
        active_q = max(1, min(case.seq - batch, length))
        inputs = golden.make_inputs(
            case.seq,
            length,
            seed=31415 + batch,
            capacity=case.kv,
            active_q=active_q,
            permute=True,
        )
        if singles:
            inputs.update({name: singles[0][name] for name in SHARED_INPUTS})
        inputs["output_idx_offset"] = (
            torch.arange(case.seq, dtype=torch.int32, device="npu") + batch * 101
        )[:, None]
        if batch == 1:
            inputs["cache_index"][0] = -1
            inputs["cache_index"][-1] = inputs["cache_index"][1]
        if batch == case.batch - 1 and case.kv == 129:
            inputs["seqused_q"].zero_()
            inputs["seqused_k"].zero_()
            inputs["cache_index"].fill_(-1)
        if case.mode == 0:
            data, scale = golden.unpack_cache(inputs["k_cache"])
            inputs["k_cache"], inputs["k_scale_cache"] = (data.npu(), scale.npu())
        singles.append(inputs)
    return singles


def build_batch(case: BatchCase):
    singles = _batch_inputs(case)
    combined = dict(singles[0])
    for name in ROW_INPUTS:
        combined[name] = torch.cat([x[name] for x in singles])
    pages = singles[0]["k_cache"].shape[0]
    combined["k_cache"] = torch.cat([x["k_cache"] for x in singles])
    combined["k_scale_cache"] = (
        torch.cat([x["k_scale_cache"] for x in singles]) if case.mode == 0 else None
    )
    combined["block_table"] = torch.cat(
        [x["block_table"] + b * pages for b, x in enumerate(singles)]
    )
    combined["cache_index"] = torch.cat(
        [
            torch.where(x["cache_index"] >= 0, x["cache_index"] + b * pages * 128, -1)
            for b, x in enumerate(singles)
        ]
    )
    combined["cu_seqlens_q"] = torch.arange(
        0, (case.batch + 1) * case.seq, case.seq, dtype=torch.int32, device="npu"
    )
    for name in ("seqused_q", "seqused_k"):
        combined[name] = torch.cat([x[name] for x in singles])
    if case.padded:
        for name in ("k_cache", "k_scale_cache") if case.mode == 0 else ("k_cache",):
            combined[name], _ = _padded_cache(combined[name])
    return dict(
        combined,
        softmax_scale=1.0 / 64.0,
        norm_eps=1e-20,
        storage_mode=case.mode,
        return_value=case.values,
    )


def build_case(kind, name, case):
    return build_main(case) if kind == "main" else build_batch(case)
