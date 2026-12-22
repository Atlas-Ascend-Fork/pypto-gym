#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Functional and precision tests for FP8 and HiF8 paged attention."""

import argparse
import csv
import logging
import math
import os
from pathlib import Path
from statistics import median

import pytest
import torch
import torch_npu  # noqa: F401  (registers the NPU device)

from ops.pro.experimental.flash_mla_fullquant.op_kernel import flash_mla_fullquant as impl
from ops.pro.experimental.flash_mla_fullquant.op_kernel.flash_mla_fullquant import (
    flash_mla_fullquant_fp8,
    flash_mla_fullquant_hif8,
    validate_scales,
)
from ops.pro.experimental.flash_mla_fullquant.tests.assets.gen_golden import (
    _assert_loose,
    _assert_lse,
    _assert_tight,
    golden_flash_mla_fullquant,
    make_case,
)


pytestmark = [pytest.mark.soc("950"), pytest.mark.jit_only]
DEV = "npu"
Q8 = torch.float8_e4m3fn
LOGGER = logging.getLogger(__name__)


@pytest.fixture(scope="module", autouse=True)
def select_device():
    """Use the logical test device selected by the repository."""
    torch.set_num_threads(4)
    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))


def _query_layout(c, layout_q):
    q = c["q"]
    qd = c["q_descale"]
    if layout_q == "BSND":
        q_tok, n_q_heads, _ = q.shape
        q = q.unsqueeze(0)
        qd = qd.reshape(1, q_tok, n_q_heads)
    elif layout_q == "BNSD":
        q_tok, n_q_heads, _ = q.shape
        q = q.unsqueeze(0).permute(0, 2, 1, 3)
        qd = qd.reshape(1, q_tok, n_q_heads).permute(0, 2, 1)
    return q, qd


def _run_attention(c, entry, quant_mode, **options):
    q, qd = _query_layout(c, options["layout_q"])
    device_only = ("attn_mask", "max_seqlen_q", "max_seqlen_kv")
    reference_options = {key: value for key, value in options.items() if key not in device_only}
    attn, lse = entry(
        q, c["k_cache"], qd, c["k_descale"], c["block_table"], c["cache_seqlens"], quant_mode, **options,
    )
    ref, lse_ref = golden_flash_mla_fullquant(
        q.cpu(), c["k_cache"].cpu(), qd.cpu(), c["k_descale"].cpu(),
        c["block_table"].cpu(), c["cache_seqlens"].cpu(), quant_mode, **reference_options,
    )
    return attn, ref, lse, lse_ref


def _run_case(c, *, lse=False, **options):
    attn, ref, lse_out, lse_ref = _run_attention(c, flash_mla_fullquant_fp8, c["quant_mode"],
                                               **_attention_options(lse, **options))
    _assert_tight(attn, ref, lse_out, lse_ref, bool(lse))
    return attn


def _attention_options(lse, *, mask_mode=0, layout_q="TND", layout_kv="PA_BBND", layout_out="TND",
                       softmax_scale=None, cu=None, seqused=None, attn_mask=None, **length_hints):
    return dict(layout_q=layout_q, layout_kv=layout_kv, layout_out=layout_out, mask_mode=mask_mode,
                attn_mask=attn_mask, softmax_scale=softmax_scale, cu_seqlens_q=cu, seqused_q=seqused,
                return_softmax_lse=bool(lse), **length_hints)


def test_p0_fp8_decode_256():
    c = make_case(tokens=1, cache_len=256, heads=96, seed=7)
    _run_case(c)


def test_p0_fp8_decode_1024():
    c = make_case(tokens=1, cache_len=1024, heads=96, seed=7)
    _run_case(c)


@pytest.mark.parametrize("kv", [4096, 16384])
def test_large_kv_fd_split(kv):
    """KV >= 4096 drives the full flash-decode split (n_slices=16).

    Everything else in this file stops at 1024 (n_slices=4), so this is the
    only coverage of the 16-way partial split + merge, including the
    1-block-per-slice edge (4096) and the multi-block case (16384).
    """
    c = make_case(tokens=1, cache_len=kv, heads=96, seed=7)
    _run_case(c, lse=True)


def test_p0_block_reorder():
    c = make_case(tokens=1, cache_len=512, heads=96, seed=11, reorder=True)
    _run_case(c)


def test_p0_sequential_pages():
    c = make_case(tokens=1, cache_len=512, heads=96, seed=5, reorder=False)
    _run_case(c)


@pytest.mark.parametrize("kv", [127, 128, 129, 384])
def test_page_tails(kv):
    c = make_case(tokens=1, cache_len=kv, heads=8, seed=3)
    _run_case(c)


@pytest.mark.parametrize("heads", [1, 8, 96, 128])
def test_q_heads(heads):
    c = make_case(tokens=1, cache_len=256, heads=heads, seed=7)
    _run_case(c)


@pytest.mark.parametrize("tokens", [1, 2, 16])
def test_q_s(tokens):
    c = make_case(tokens=tokens, cache_len=512, heads=8, seed=7)
    _run_case(c)


def test_p0_lse():
    c = make_case(tokens=2, cache_len=512, heads=8, seed=7)
    _run_case(c, lse=True)


def test_p0_lse_off_empty():
    c = make_case(tokens=1, cache_len=256, heads=8, seed=7)
    _run_case(c, lse=False)


def test_p0_causal():
    c = make_case(tokens=4, cache_len=512, heads=8, seed=7)
    mask = torch.ones(2048, 2048, dtype=torch.int8)
    _run_case(c, mask_mode=3, softmax_scale=1.0 / math.sqrt(512), attn_mask=mask)


def test_layouts_bsnd():
    c = make_case(tokens=2, cache_len=384, heads=8, seed=7)
    _run_case(c, layout_q="BSND", layout_out="BSND")


def test_layouts_bnsd_to_ntd():
    c = make_case(tokens=2, cache_len=384, heads=8, seed=7)
    _run_case(c, layout_q="BNSD", layout_out="NTD")


def test_layouts_tnd_ntd_out():
    c = make_case(tokens=2, cache_len=384, heads=8, seed=7)
    _run_case(c, layout_q="TND", layout_out="NTD")


def test_layouts_pa_bnbd():
    c = make_case(tokens=1, cache_len=384, heads=8, seed=7)
    # PA_BNBD view: (Bn, 1, Bs, 576) - same storage, different axes
    kc = c["k_cache"].permute(0, 2, 1, 3).contiguous()
    c2 = dict(c, k_cache=kc)
    _run_case(c2, layout_kv="PA_BNBD")


def test_multi_batch():
    c = make_case(tokens=1, cache_len=512, heads=8, seed=7, batch=2)
    cu = c["cu_seqlens_q"]
    _run_case(c, cu=cu)


def test_multi_batch_varlen():
    c = make_case(q_len_list=[1, 3], cache_len=384, heads=8, seed=7)
    _run_case(c, cu=c["cu_seqlens_q"], layout_q="TND")


@pytest.mark.parametrize(
    "arg",
    [
        ("bad_quant_mode", {"quant_mode": 2}),
        ("bad_mask", {"mask_mode": 1}),
        ("bad_layout_q", {"layout_q": "XYZ"}),
        ("bad_layout_out", {"layout_out": "XYZ"}),
    ],
)
def test_validation_errors(arg):
    _name, kw = arg
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7)
    with pytest.raises((ValueError, TypeError)):
        flash_mla_fullquant_fp8(
            c["q"],
            c["k_cache"],
            c["q_descale"],
            c["k_descale"],
            c["block_table"],
            c["cache_seqlens"],
            c["quant_mode"],
            **kw,
        )


def test_causal_requires_mask():
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7)
    with pytest.raises(ValueError):
        flash_mla_fullquant_fp8(
            c["q"],
            c["k_cache"],
            c["q_descale"],
            c["k_descale"],
            c["block_table"],
            c["cache_seqlens"],
            c["quant_mode"],
            mask_mode=3,
        )


def test_scale_contract_rejects_invalid():
    qd = torch.ones(2, 8)
    kd = torch.ones(1)
    for softmax_scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            validate_scales(qd, kd, softmax_scale)
    with pytest.raises(ValueError):
        validate_scales(torch.zeros(2, 8), kd, 1.0)
    with pytest.raises(ValueError):
        validate_scales(torch.full((2, 8), -1.0), kd, 1.0)
    with pytest.raises(ValueError):
        validate_scales(torch.full((2, 8), float("nan")), kd, 1.0)
    with pytest.raises(ValueError):
        validate_scales(qd, torch.zeros(1), 1.0)
    with pytest.raises(ValueError):
        validate_scales(qd, torch.tensor([float("inf")]), 1.0)
    # FP32 semantics: qk_scale itself overflows, and the per-row product
    # overflows or underflows even though the double-precision values pass.
    with pytest.raises(ValueError):
        validate_scales(torch.ones(2, 8), torch.full((1,), 1e20), 1e20)
    with pytest.raises(ValueError):
        validate_scales(torch.full((2, 8), 1e20), torch.ones(1), 1e20)
    with pytest.raises(ValueError):
        validate_scales(torch.full((2, 8), 1e-30), torch.full((1,), 1e-30), 1.0)


def test_scale_contract_accepts_positive():
    ss, kd, qk_scale = validate_scales(
        torch.ones(1, 8), torch.tensor([2.0]), 2.0
    )
    assert ss == 2.0
    assert kd == 2.0
    assert qk_scale == 4.0


def test_qk_scale_gt_one():
    # k_descale * softmax_scale = 2 exercises the scaled sentinel and
    # must not overflow the FP32 constant at build time.
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7)
    c["k_descale"] = torch.tensor([2.0], dtype=torch.float32, device=DEV)
    _run_case(c, softmax_scale=1.0)


def test_multi_batch_varlen_kv():
    # Per-batch KV lengths differ; the padded page pool must address each
    # batch from its own base.
    c = make_case(q_len_list=[1, 2], kv_len_list=[256, 512], heads=8, seed=7)
    _run_case(c, cu=c["cu_seqlens_q"], layout_q="TND")


def test_tight_assertion_rejects_nan_output():
    ref = torch.zeros(2, 4)
    attn = torch.zeros(2, 4)
    attn[0, 0] = float("nan")
    with pytest.raises(AssertionError):
        _assert_tight(attn, ref)


def test_tight_assertion_rejects_nan_lse():
    attn = torch.zeros(1, 2)
    ref = torch.zeros(1, 2)
    with pytest.raises(AssertionError):
        _assert_tight(attn, ref, torch.tensor([float("nan")]), torch.ones(1), True)


def test_tight_assertion_allows_matching_inf_lse():
    attn = torch.zeros(1, 2)
    ref = torch.zeros(1, 2)
    inf = torch.tensor([float("inf")])
    _assert_tight(attn, ref, inf, inf.clone(), True)


def test_fp8_offline_check_rejects_fp32_row_factor_overflow():
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7)
    c["q_descale"] = torch.full_like(c["q_descale"], 1e20)
    c["k_descale"] = torch.ones(1, dtype=torch.float32, device=DEV)
    with pytest.raises(ValueError):
        validate_scales(c["q_descale"].cpu(), c["k_descale"].cpu(), 1e20)


def test_fp8_offline_check_rejects_fp32_row_factor_underflow():
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7)
    c["q_descale"] = torch.full_like(c["q_descale"], 1e-30)
    c["k_descale"] = torch.full((1,), 1e-30, dtype=torch.float32, device=DEV)
    with pytest.raises(ValueError):
        validate_scales(c["q_descale"].cpu(), c["k_descale"].cpu(), 1.0)


def _run_hif8(c, *, lse=False, **options):
    return _run_attention(c, flash_mla_fullquant_hif8, 0, **_attention_options(lse, **options))


@pytest.mark.parametrize("kv", [256, 1024])
def test_hif8_loose_decode(kv):
    c = make_case(tokens=1, cache_len=kv, heads=96, seed=7, quant_mode=0)
    attn, ref, _, _ = _run_hif8(c)
    _assert_loose(attn, ref)


def test_hif8_loose_block_reorder():
    c = make_case(tokens=1, cache_len=512, heads=8, seed=11, reorder=True, quant_mode=0)
    attn, ref, _, _ = _run_hif8(c)
    _assert_loose(attn, ref)


def test_hif8_loose_page_tail():
    c = make_case(tokens=1, cache_len=384, heads=8, seed=3, quant_mode=0)
    attn, ref, _, _ = _run_hif8(c)
    _assert_loose(attn, ref)


def test_hif8_loose_causal():
    c = make_case(tokens=4, cache_len=512, heads=8, seed=7, quant_mode=0)
    mask = torch.ones(2048, 2048, dtype=torch.int8)
    attn, ref, _, _ = _run_hif8(
        c, mask_mode=3, softmax_scale=1 / math.sqrt(512), attn_mask=mask
    )
    _assert_loose(attn, ref)


def test_hif8_lse():
    c = make_case(tokens=2, cache_len=512, heads=8, seed=7, quant_mode=0)
    attn, ref, lse, lse_ref = _run_hif8(c, lse=True)
    _assert_loose(attn, ref)
    _assert_lse(lse, lse_ref)


def test_hif8_wrong_quant_mode():
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7, quant_mode=0)
    with pytest.raises(ValueError):
        flash_mla_fullquant_hif8(
            c["q"],
            c["k_cache"],
            c["q_descale"],
            c["k_descale"],
            c["block_table"],
            c["cache_seqlens"],
            1,
            layout_q="TND",
        )


def test_hif8_tight_tolerance():
    c = make_case(tokens=1, cache_len=512, heads=8, seed=7, quant_mode=0)
    attn, ref, _, _ = _run_hif8(c)
    _assert_tight(attn, ref)


def test_hif8_rejects_nonpositive_scale():
    q = torch.zeros(1, 8, 576, dtype=torch.int8)
    k = torch.zeros(1, 128, 1, 576, dtype=torch.int8)
    qd = torch.ones(1, 8, dtype=torch.float32)
    kd = torch.ones(1, dtype=torch.float32)
    bt = torch.zeros(1, 1, dtype=torch.int32)
    cs = torch.ones(1, dtype=torch.int32)
    for softmax_scale in (0.0, -1.0):
        with pytest.raises(ValueError):
            flash_mla_fullquant_hif8(
                q, k, qd, kd, bt, cs, 0, softmax_scale=softmax_scale, layout_q="TND"
            )


def test_hif8_qk_scale_gt_one():
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7, quant_mode=0)
    c["k_descale"] = torch.tensor([2.0], dtype=torch.float32, device=DEV)
    attn, ref, _, _ = _run_hif8(c, softmax_scale=1.0)
    _assert_loose(attn, ref)


def test_hif8_tight_assertion_rejects_nan():
    ref = torch.zeros(2, 4)
    attn = torch.zeros(2, 4)
    attn[1, 2] = float("nan")
    with pytest.raises(AssertionError):
        _assert_tight(attn, ref)


def test_hif8_lse_assertion_rejects_nan():
    with pytest.raises(AssertionError):
        _assert_lse(torch.tensor([float("nan")]), torch.ones(1))


def test_hif8_offline_check_rejects_fp32_row_factor_overflow():
    c = make_case(tokens=1, cache_len=128, heads=8, seed=7, quant_mode=0)
    c["q_descale"] = torch.full_like(c["q_descale"], 1e20)
    c["k_descale"] = torch.ones(1, dtype=torch.float32, device=DEV)
    with pytest.raises(ValueError):
        validate_scales(c["q_descale"].cpu(), c["k_descale"].cpu(), 1e20)


@pytest.mark.parametrize("kv", [1024, 16384, 16640, 32768, 65536])
def test_paged_fp8_decode_sizes(kv):
    case = make_case(tokens=1, cache_len=kv, heads=96, seed=7)
    _run_case(case, lse=True)


def test_causal_fully_masked_and_seqused():
    c = make_case(tokens=4, cache_len=2, heads=8, seed=7)
    mask = torch.zeros((2048, 2048), dtype=torch.int8, device="npu")
    used = torch.tensor([3], dtype=torch.int32)
    out = _run_case(c, mask_mode=3, attn_mask=mask, lse=True, seqused=used, max_seqlen_q=1, max_seqlen_kv=1)
    assert (out[:2] == 0).all().item()
    assert (out[3:] == 0).all().item()


def test_hif8_causal_and_page_tail():
    c = make_case(tokens=4, cache_len=1025, heads=8, seed=7, reorder=True, quant_mode=0)
    mask = torch.zeros((2048, 2048), dtype=torch.int8, device="npu")
    out, ref, lse, lse_ref = _run_hif8(c, mask_mode=3, attn_mask=mask, lse=True)
    _assert_tight(out, ref)
    _assert_lse(lse, lse_ref)


@pytest.mark.parametrize("heads", [64, 96, 128])
def test_decode_overallocated_odd_pages(heads):
    """A short last page and an unused table entry must not affect direct reads."""
    case = make_case(tokens=1, cache_len=1024, heads=heads, seed=11, reorder=False)
    case["cache_seqlens"].fill_(513)
    case["block_table"][:, 5:].fill_(-1)
    case["k_cache"].view(torch.uint8)[4, 1:].fill_(0x7f)
    _run_case(case, lse=True)


def test_decode_aligned_short_cache():
    case = make_case(tokens=1, cache_len=1024, heads=96, seed=19, reorder=False)
    case["cache_seqlens"].fill_(512)
    case["block_table"][:, 4:].fill_(-1)
    _run_case(case)


def test_device_metadata_and_poisoned_tail():
    """Ignore inactive pages and prevent invalid FP8 tail bytes from reaching PV."""
    case = make_case(q_len_list=[1, 3], kv_len_list=[127, 513], heads=8, seed=17, reorder=False)
    cache = case["k_cache"].view(torch.uint8)
    cache[0, 127:].fill_(0x7f)
    cache[-1, 1:].fill_(0x7f)
    case["block_table"][0, 1:].fill_(-1)
    before = cache.clone()
    used = torch.tensor([1, 2], device=DEV, dtype=torch.int32)
    out = _run_case(case, cu=case["cu_seqlens_q"], seqused=used, lse=True, layout_out="NTD")
    assert torch.equal(cache, before)
    assert torch.count_nonzero(out[:, -1]).item() == 0


def test_empty_kv_skips_page_table():
    case = make_case(tokens=1, cache_len=128, heads=8, seed=7)
    case["cache_seqlens"].zero_()
    case["block_table"].fill_(-1)
    case["k_cache"].view(torch.uint8).fill_(0x7f)
    keys = ("q", "k_cache", "q_descale", "k_descale", "block_table", "cache_seqlens", "quant_mode")
    out, lse = flash_mla_fullquant_fp8(*(case[key] for key in keys), **_attention_options(True))
    assert torch.count_nonzero(out).item() == 0
    assert torch.isposinf(lse).all().item()


def test_contiguous_bnsd_multi_batch():
    case = make_case(tokens=3, batch=2, cache_len=257, heads=8, seed=11)
    q = case["q"].view(2, 3, 8, 576).transpose(1, 2).contiguous()
    qd = case["q_descale"].view(2, 3, 8).transpose(1, 2).contiguous()
    inputs = (q, case["k_cache"], qd, case["k_descale"], case["block_table"], case["cache_seqlens"])
    options = dict(layout_q="BNSD", layout_out="BNSD", layout_kv="PA_BBND", return_softmax_lse=True)
    out, lse = flash_mla_fullquant_fp8(*inputs, 1, **options)
    ref, logs = golden_flash_mla_fullquant(*(x.cpu() for x in inputs), 1, **options)
    _assert_tight(out, ref, lse, logs, True)


class _LaunchCounter:
    def __init__(self, factory):
        self.factory = factory
        self.kernel = None
        self.launches = 0
        self.pointers = ()

    def __call__(self, *attributes):
        self.kernel = self.factory(*attributes)
        return self

    def __getitem__(self, config):

        def launch(*args):
            self.launches += 1
            self.pointers = tuple(arg.data_ptr() for arg in args[:7])
            return self.kernel[config](*args)

        return launch


def test_one_launch_for_ragged_batch(monkeypatch):
    counter = _LaunchCounter(impl.get_flash_mla_fullquant_kernel)
    monkeypatch.setattr(impl, "get_flash_mla_fullquant_kernel", counter)
    c = make_case(q_len_list=[1, 3], cache_len=513, heads=8, seed=7)
    _run_case(c, cu=c["cu_seqlens_q"], lse=True)
    assert counter.launches == 1
    # Query, cache and metadata must reach the kernel without intermediate copies.
    keys = ("q", "k_cache", "q_descale", "k_descale", "block_table", "cache_seqlens", "cu_seqlens_q")
    assert counter.pointers == tuple(c[key].data_ptr() for key in keys)


BENCH_KV = (1024, 16384, 32768, 65536)
WARMUP = 3
SAMPLES = 20


def benchmark(kv):
    """Launch one decode shape for collection by msprof."""
    torch.set_num_threads(4)
    torch.npu.set_device(int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))
    case = make_case(tokens=1, cache_len=kv, heads=96, seed=7)
    keys = ("q", "k_cache", "q_descale", "k_descale", "block_table", "cache_seqlens", "quant_mode")
    inputs = tuple(case[key] for key in keys)
    for repeat in range(WARMUP + SAMPLES):
        out, _ = flash_mla_fullquant_fp8(
            *inputs, layout_q="TND", layout_kv="PA_BBND", layout_out="TND",
        )
        torch.npu.synchronize()
        if repeat == WARMUP - 1:
            assert torch.isfinite(out.float()).all().item()
    LOGGER.info("KV=%s: %s warmups, %s samples", kv, WARMUP, SAMPLES)


def summarize(profile_root):
    LOGGER.info("KV length | min (us) | median (us)")
    for kv in BENCH_KV:
        folder = profile_root / f"kv-{kv}"
        paths = sorted(folder.glob("PROF_*/mindstudio_profiler_output/op_summary*.csv"))
        if len(paths) != 1:
            raise ValueError(f"expected one op_summary CSV in {folder}, got {len(paths)}")
        with paths[0].open(newline="", encoding="utf-8-sig") as stream:
            rows = [
                row for row in csv.DictReader(stream)
                if row["Op Name"] == "flash_mla_fullquant_fused"
            ]
        if len(rows) != WARMUP + SAMPLES:
            raise ValueError(f"{paths[0]}: expected {WARMUP + SAMPLES} fused tasks, got {len(rows)}")
        rows.sort(key=lambda row: float(row["Task Start Time(us)"]))
        sample = [float(row["Task Duration(us)"]) for row in rows[WARMUP:]]
        LOGGER.info("%9d | %8.3f | %11.3f", kv, min(sample), median(sample))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--benchmark", type=int, choices=BENCH_KV, metavar="KV")
    group.add_argument("--summarize", type=Path, metavar="PROFILE_DIR")
    args = parser.parse_args()
    if args.benchmark is not None:
        benchmark(args.benchmark)
    else:
        summarize(args.summarize)
