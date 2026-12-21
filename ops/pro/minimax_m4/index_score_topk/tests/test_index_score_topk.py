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
"""Boundary, output and input validation checks."""

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401  (registers the NPU backend)

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from ops.pro.minimax_m4.index_score_topk import index_score_topk
from ops.pro.minimax_m4.index_score_topk.op_kernel.index_score_topk import (
    TOPK, _launch_width)
from ops.pro.minimax_m4.index_score_topk.tests.assets import gen_golden
from ops.pro.minimax_m4.index_score_topk.tests.assets.index_score_topk_precision import (
    assert_output_contract,
    compare_int32_outputs,
)

logger = logging.getLogger(__name__)
pytestmark = [pytest.mark.soc("950"), pytest.mark.jit_only]
DEVICE = torch.device(f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', '0'))}")


def bf16_tensor(x_f32, device=None):
    return torch.from_numpy(np.ascontiguousarray(gen_golden.bf16_round(x_f32))).to(torch.bfloat16).to(device or DEVICE)


def int_tensor(arr, device=None):
    return torch.tensor(np.asarray(arr, dtype=np.int64)).to(device or DEVICE)


def _run_subcases(subcases):
    """Run (name, callable) sub-cases in order; raise one AssertionError at the end.

    Each sub-case failure keeps its report printed by the comparator and does
    not stop the remaining sub-cases of the parent test.
    """
    failed = []
    for name, fn in subcases:
        try:
            fn()
        except AssertionError as exc:
            failed.append(name)
            logger.error(f"  [{name}] FAILED: {exc}")
    if failed:
        raise AssertionError(f"{failed} sub-cases failed")


def _run_case(name, q, k, metadata, init=1, local=9, fp16=False,
              expect_ids=None, expect_counts=None):
    """Check an NPU result against NumPy and any supplied hand-computed values."""
    positions, qdocs, dl, cc = metadata
    q_np = gen_golden.bf16_round(q)
    k_np = gen_golden.bf16_round(k)
    q_dev = bf16_tensor(q)
    k_dev = bf16_tensor(k)
    pos_t = int_tensor(positions, DEVICE)
    qd_t = int_tensor(qdocs, DEVICE)
    dl_t = torch.tensor(np.asarray(dl, dtype=np.int64)).to(DEVICE)
    cc_t = int_tensor(cc, DEVICE)

    t0 = time.time()
    ids, cnts = index_score_topk(
        q_dev, k_dev, pos_t, qd_t, dl_t, cc_t,
        init_blocks=init, local_blocks=local, use_fp16_score=fp16,
    )
    torch.npu.synchronize(DEVICE)
    wall_ms = (time.time() - t0) * 1000.0
    tq = len(positions)
    assert_output_contract(ids, cnts, tq)
    ids_np = ids.cpu().numpy()
    cnts_np = cnts.cpu().numpy()

    ref_ids, ref_cnts = gen_golden.index_score_topk(
        q_np.astype(np.float32), k_np.astype(np.float32),
        np.asarray(positions, dtype=np.int64), np.asarray(qdocs, dtype=np.int64),
        np.asarray(dl, dtype=np.int64), np.asarray(cc, dtype=np.int64),
        init_blocks=init, local_blocks=local, use_fp16_score=fp16,
    )

    ok = compare_int32_outputs(name, ids_np, cnts_np, ref_ids, ref_cnts,
                               expect_ids=expect_ids, expect_counts=expect_counts,
                               wall_ms=wall_ms)
    if not ok:
        raise AssertionError(f"{name}: device output mismatched the golden reference")


def test_r():
    """Check a multi-document batch with invalid, short, long and boundary rows."""
    dl = [2100, 17]
    cc = [0, 525, 530]
    tw = 530
    k = gen_golden.long_doc_k(tw, max_block=128)  # doc 0 blocks 1..128 carry score b
    q = np.zeros((5, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    positions = [-1, 1000, 2048, 2032, 15]
    qdocs = [0, 0, 0, 0, 1]
    _run_case("R", q, k, (positions, qdocs, dl, cc))


def test_g1():
    """Golden check_packed_boundaries through the full kernel."""
    q = np.zeros((5, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    expected = np.full((5, TOPK), -1, dtype=np.int32)
    expected[:, :2] = [[0, -1], [0, 1], [0, -1], [0, 1], [-1, -1]]
    _run_case("G1", q, k, ([15, 16, 0, 31, -1], [0, 0, 1, 1, -1], [17, 32], [0, 5, 13]),
              expect_ids=expected, expect_counts=[1, 2, 1, 2, 0])


def test_g2():
    """Check forced blocks and max reduction with two budgets and ranking modes."""
    q = np.zeros((2, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    q[:, 15, 1] = 1.0
    k = np.zeros((522, 1, 128), dtype=np.float32)
    for block in range(1, 120):
        k[5 + 4 * block, 0, 0] = float(block)
    k[5 + 4 * 1 + 3, 0, 1] = 128.0
    k[5 + 4 * 120:5 + 4 * 129, 0, :2] = -1024.0
    k[5 + 4 * 129, 0, 0] = 4096.0
    exp0 = np.arange(TOPK, dtype=np.int32)
    exp1 = np.array([0, 1, *range(3, 129)], dtype=np.int32)
    expected = np.stack([exp0, exp1])
    exp1b = np.array([*range(127), 128], dtype=np.int32)
    expected_b = np.stack([exp0, exp1b])
    _run_subcases([
        ("G2", lambda: _run_case("G2", q, k, ([2047, 2048], [1, 1], [17, 2065], [0, 5, 522]),
                                 expect_ids=expected, expect_counts=[128, 128])),
        ("G2b", lambda: _run_case("G2b", q, k, ([2047, 2048], [1, 1], [17, 2065], [0, 5, 522]),
                                  init=0, local=1, fp16=True,
                                  expect_ids=expected_b, expect_counts=[128, 128])),
    ])


def test_g3():
    """Check FP16 ties and the ordering of negative scores."""
    _tie_tail = np.arange(3, 129, dtype=np.int32)
    exp_f32 = np.array([0, 2, *_tie_tail], dtype=np.int32).reshape(1, -1)
    exp_f16 = np.array([0, 1, *_tie_tail], dtype=np.int32).reshape(1, -1)

    def tie(fp16, expect):
        q, k = gen_golden.tie_case_inputs()
        _run_case("G3a-fp16" if fp16 else "G3a-fp32", q, k, ([2048], [0], [2120], [0, 530]),
                  init=1, local=126, fp16=fp16, expect_ids=expect, expect_counts=[128])

    q2 = np.zeros((1, 16, 128), dtype=np.float32)
    q2[:, :, 0] = 1.0  # every head nonzero so the Max-Max sees negative dots
    k2 = np.zeros((530, 1, 128), dtype=np.float32)
    for b, v in ((1, -3.0), (2, -1.0), (3, -2.0)):
        for c in range(4):
            k2[4 * b + c, 0, 0] = v
    exp_neg = np.array([0, 2, 3, *range(4, 129)], dtype=np.int32).reshape(1, -1)
    _run_subcases([
        ("G3a-fp32", lambda: tie(False, exp_f32)),
        ("G3a-fp16", lambda: tie(True, exp_f16)),
        ("G3b-neg-fp32", lambda: _run_case("G3b-neg-fp32", q2, k2, ([2048], [0], [2120],
                                           [0, 530]), init=1, local=126,
                                           fp16=False, expect_ids=exp_neg, expect_counts=[128])),
        ("G3b-neg-fp16", lambda: _run_case("G3b-neg-fp16", q2, k2, ([2048], [0], [2120],
                                           [0, 530]), init=1, local=126,
                                           fp16=True, expect_ids=exp_neg, expect_counts=[128])),
    ])


def test_e1():
    """Multi-document with a zero-length document and a long row in the last doc."""
    dl = [0, 17, 2100]
    cc = [0, 0, 5, 530]
    tw = 530
    k = gen_golden.long_doc_k(tw, max_block=121, base=5)  # doc 2 blocks start at row 5
    q = np.zeros((3, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("E1", q, k, ([15, 2087, -1], [1, 2, 0], dl, cc))


def test_e2():
    """Tail-window long document: long rows near the end plus a short row."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((3, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("E2", q, k, ([2087, 2063, 1000], [0, 0, 0], dl, cc))


def test_e3():
    """Invalid rows mixed with short and long rows."""
    dl = [2100, 32]
    cc = [0, 525, 533]
    k = gen_golden.long_doc_k(533, max_block=131)
    q = np.zeros((5, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("E3", q, k, ([-1, 2048, -1, 31, -1], [0, 0, 0, 1, 0], dl, cc))


def test_e4():
    """visible = 127/128/129/130 boundary."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((4, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("E4", q, k, ([2016, 2032, 2048, 2064], [0, 0, 0, 0], dl, cc))


def test_e5():
    """Future blocks (>= visible) with high scores must be excluded."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    k[4 * 129, 0, 0] = 4096.0
    k[4 * 130, 0, 0] = 8192.0
    q = np.zeros((1, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    t0 = time.time()
    ids, cnts = index_score_topk(
        bf16_tensor(q), bf16_tensor(k), int_tensor([2048], DEVICE),
        int_tensor([0], DEVICE),
        torch.tensor(np.asarray(dl, dtype=np.int64)).to(DEVICE),
        int_tensor(cc, DEVICE),
    )
    torch.npu.synchronize(DEVICE)
    wall_ms = (time.time() - t0) * 1000.0
    assert_output_contract(ids, cnts, 1)
    ids_np = ids.cpu().numpy()
    cnts_np = cnts.cpu().numpy()
    assert 129 not in ids_np[0] and 130 not in ids_np[0], "future blocks leaked"
    q_np = gen_golden.bf16_round(q)
    k_np = gen_golden.bf16_round(k)
    ref_ids, ref_cnts = gen_golden.index_score_topk(
        q_np.astype(np.float32), k_np.astype(np.float32),
        np.array([2048], dtype=np.int64), np.array([0], dtype=np.int64),
        np.asarray(dl, dtype=np.int64), np.asarray(cc, dtype=np.int64))
    ok = compare_int32_outputs("E5", ids_np, cnts_np, ref_ids, ref_cnts,
                               wall_ms=wall_ms, note=" (future-block exclusion)")
    if not ok:
        raise AssertionError("E5: future-block exclusion / golden mismatch")


def test_e6():
    """All-negative candidate scores; ranking must pick the least negative."""
    dl = [2100]
    cc = [0, 525]
    tw = 525
    k = np.zeros((tw, 1, 128), dtype=np.float32)
    for b in range(1, 120):
        for c in range(4):
            k[4 * b + c, 0, 0] = -float(b + 1)
    q = np.zeros((1, 16, 128), dtype=np.float32)
    q[:, :, 0] = 1.0  # every head nonzero so the Max-Max sees negative dots
    _run_case("E6", q, k, ([2048], [0], dl, cc))


def test_norm_underflow():
    """The norm of one operand rounds to zero before the error-bound guard.

    Two candidate blocks compete for one slot. In FP32, the small middle
    term is lost when accumulating the first block in dimension order.
    In FP16 both scores round to zero, so the smaller block wins.
    """
    def check(tiny_q, fp16):
        q = np.zeros((1, 16, 128), dtype=np.float32)
        k = np.zeros((513, 1, 128), dtype=np.float32)
        tiny = 2.0 ** -80
        large = [2.0 ** 50, 2.0 ** 25, -(2.0 ** 50)]
        if tiny_q:
            q[:, :, :3] = tiny
            k[4:8, 0, :3] = large
            k[8:12, 0, 0] = 2.0 ** 24
        else:
            q[:, :, :3] = large
            q[:, :, 3] = 2.0 ** 24
            k[4:8, 0, :3] = tiny
            k[8:12, 0, 3] = tiny
        operand = q if tiny_q else k
        assert np.any(operand) and not np.any(operand * operand)
        winner = 1 if fp16 else 2
        _run_case(name(tiny_q, fp16), q, k, ([2048], [0], [2049], [0, 513]),
                  init=1, local=126, fp16=fp16,
                  expect_ids=[[0, winner, *range(3, 129)]], expect_counts=[128])

    def name(tiny_q, fp16):
        return "tiny-{}-{}".format("q" if tiny_q else "k", "fp16" if fp16 else "fp32")

    _run_subcases([
        (name(side, mode), lambda side=side, mode=mode: check(side, mode))
        for side in (True, False) for mode in (False, True)
    ])


def test_e8():
    """Retain five initial and twenty recent blocks, leaving 103 scored slots."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((1, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("E8", q, k, ([2048], [0], dl, cc), init=5, local=20)


def test_e8b():
    """Select only the prefix and tail when no scored slots remain."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((1, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    exp_a = np.array([*range(127), 128], dtype=np.int32).reshape(1, -1)  # init=127, local=1
    exp_b = np.arange(1, 129, dtype=np.int32).reshape(1, -1)  # init=0, local=128
    _run_subcases([
        ("E8b-a", lambda: _run_case("E8b-a", q, k, ([2048], [0], dl, cc), init=127, local=1,
                                    expect_ids=exp_a, expect_counts=[128])),
        ("E8b-b", lambda: _run_case("E8b-b", q, k, ([2048], [0], dl, cc), init=0, local=128,
                                    expect_ids=exp_b, expect_counts=[128])),
    ])


def test_e9():
    """Check tie-breaking at the maximum document length of 1,048,576 tokens."""
    dl = [1048576]
    cc = [0, 262144]
    tw = 262144
    q = np.zeros((1, 16, 128), dtype=np.float32)
    k = np.zeros((tw, 1, 128), dtype=np.float32)
    expected = np.array([0, *range(1, 119), *range(65527, 65536)], dtype=np.int32).reshape(1, -1)
    _run_case("E9", q, k, ([1048575], [0], dl, cc),
              expect_ids=expected, expect_counts=[128])


def test_z1_empty_q_empty_k():
    """Validate empty Q and K with an empty document and with no documents."""
    def variant(tag, dl, cc):
        q = np.zeros((0, 16, 128), dtype=np.float32)
        k = np.zeros((0, 1, 128), dtype=np.float32)
        _run_case(f"Z1-{tag}", q, k, ([], [], dl, cc),
                  expect_ids=np.zeros((0, 128), dtype=np.int32),
                  expect_counts=np.zeros((0,), dtype=np.int32))
    _run_subcases([
        ("Z1-D1S0", lambda: variant("D1S0", [0], [0, 0])),
        ("Z1-D0", lambda: variant("D0", [], [0])),
    ])


def test_z2_empty_q_nonempty_k():
    """Return empty outputs when Q is empty and K spans two documents."""
    q = np.zeros((0, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    _run_case("Z2", q, k, ([], [], [17, 32], [0, 5, 13]),
              expect_ids=np.zeros((0, 128), dtype=np.int32),
              expect_counts=np.zeros((0,), dtype=np.int32))


def test_z3_all_invalid_empty_k():
    """Handle entirely invalid queries with empty K and zero or one document."""
    q = np.zeros((3, 16, 128), dtype=np.float32)
    k = np.zeros((0, 1, 128), dtype=np.float32)
    expected = np.full((3, TOPK), -1, dtype=np.int32)
    _run_subcases([
        ("Z3-D1S0", lambda: _run_case("Z3-D1S0", q, k, ([-1, -1, -1], [0, 0, 0],
                                      [0], [0, 0]), expect_ids=expected,
                                      expect_counts=[0, 0, 0])),
        ("Z3-D0", lambda: _run_case("Z3-D0", q, k, ([-1, -1, -1], [-1, -1, -1],
                                    [], [0]), expect_ids=expected,
                                    expect_counts=[0, 0, 0])),
    ])


def test_z4_all_invalid_nonempty_k():
    """Preserve one padded output per invalid query when K is nonempty."""
    q = np.zeros((3, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    expected = np.full((3, TOPK), -1, dtype=np.int32)
    _run_case("Z4", q, k, ([-1, -1, -1], [0, 1, 0], [17, 32], [0, 5, 13]),
              expect_ids=expected, expect_counts=[0, 0, 0])


def test_invalid_input_types_and_strides():
    """Reject invalid NPU tensors before the metadata kernel is launched."""
    from unittest.mock import patch

    q = torch.zeros((2, 16, 128), dtype=torch.bfloat16, device=DEVICE)
    k = torch.zeros((13, 1, 128), dtype=torch.bfloat16, device=DEVICE)
    args = (q, k, int_tensor([15, -1]), int_tensor([0, 0]), int_tensor([17, 32]), int_tensor([0, 5, 13]))

    def strided(x):
        data = torch.zeros((*x.shape[:-1], 2 * x.shape[-1]), dtype=x.dtype, device=x.device)
        view = data[..., ::2]
        assert view.shape == x.shape and not view.is_contiguous()
        return view

    contiguous = "index_q and index_k must be contiguous"
    cases = (
        ("k-dtype", 1, k.to(torch.float16), TypeError, "index_k must be bfloat16"),
        ("pos-float", 2, args[2].float(), TypeError, "positions must have an integer dtype"),
        ("qd-float", 3, args[3].float(), TypeError, "query_docs must have an integer dtype"),
        ("q-stride", 0, strided(q), ValueError, contiguous),
        ("k-stride", 1, strided(k), ValueError, contiguous),
    )
    kernel = "ops.pro.minimax_m4.index_score_topk.op_kernel.index_score_topk"
    with patch(kernel + ".metadata_validate_kernel") as validate:
        for name, index, invalid, error, message in cases:
            inputs = list(args)
            inputs[index] = invalid
            with pytest.raises(error, match=message):
                index_score_topk(*inputs)
            validate.__getitem__.assert_not_called()
            logger.info(f"  [neg-{name}] PASS ({error.__name__}: {message})")


def _invalid_input_cases():
    """Build invalid NPU calls with the expected exception type and message."""
    q = bf16_tensor(np.zeros((2, 16, 128), dtype=np.float32))
    k = bf16_tensor(np.zeros((13, 1, 128), dtype=np.float32))
    pos = int_tensor([15, -1], DEVICE)
    qd = int_tensor([0, 0], DEVICE)
    dl = torch.tensor([17, 32], dtype=torch.int64).to(DEVICE)
    cc = int_tensor([0, 5, 13], DEVICE)

    def check_offsets(offsets):
        return index_score_topk(q, k, pos, qd, dl, int_tensor(offsets, DEVICE))

    offset_error = "provide compact center offsets"
    return [
        ("shape-q", lambda: index_score_topk(
            bf16_tensor(np.zeros((2, 16, 64), dtype=np.float32)), k, pos, qd, dl, cc),
         ValueError, "index_q must have shape"),
        ("shape-k", lambda: index_score_topk(
            q, bf16_tensor(np.zeros((13, 1, 64), dtype=np.float32)), pos, qd, dl, cc),
         ValueError, "index_k must have shape"),
        ("meta-len", lambda: index_score_topk(
            q, k, int_tensor([15], DEVICE), qd, dl, cc), ValueError,
         "provide one position and document per query"),
        ("doc-len-range", lambda: index_score_topk(
            q, k, pos, qd, torch.tensor([-1, 32], dtype=torch.int64).to(DEVICE),
            cc), ValueError, "document lengths must be in"),
        ("cu-compact", lambda: check_offsets([0, 4, 13]), ValueError, offset_error),
        ("cu-too-short", lambda: check_offsets([0]), ValueError, offset_error),
        ("cu-too-long", lambda: check_offsets([0, 5, 13, 20]), ValueError, offset_error),
        ("cu-2d", lambda: check_offsets([[0, 5], [13, 0]]), ValueError, offset_error),
        ("type-init", lambda: index_score_topk(
            q, k, pos, qd, dl, cc, init_blocks=True), TypeError,
         "forced-block counts must be integers"),
        ("budget", lambda: index_score_topk(
            q, k, pos, qd, dl, cc, init_blocks=100, local_blocks=40), ValueError,
         "invalid forced-block budget"),
        ("row-valid", lambda: index_score_topk(
            q, k, int_tensor([15, 40], DEVICE), qd, dl, cc), ValueError,
         "active query position must be inside its document"),
        ("q-dtype", lambda: index_score_topk(
            q.to(torch.float16), k, pos, qd, dl, cc), TypeError,
         "index_q must be bfloat16"),
        ("dl-float", lambda: index_score_topk(
            q, k, pos, qd, torch.tensor([17.9, 32.0]).to(DEVICE), cc), TypeError,
         "doc_lengths must have an integer dtype"),
        ("dl-bool", lambda: index_score_topk(
            q, k, pos, qd, torch.tensor([True, False]).to(DEVICE), cc), TypeError,
         "doc_lengths must have an integer dtype"),
        ("cc-float", lambda: index_score_topk(
            q, k, pos, qd, dl, torch.tensor([0.0, 5.0, 13.0]).to(DEVICE)),
         TypeError, "cu_centers must have an integer dtype"),
    ]


def test_negative_wrapper_checks():
    """Verify error types and messages using inputs on the same NPU."""
    failed = []
    for name, fn, exc, msg in _invalid_input_cases():
        try:
            fn()
            logger.error(f"  [neg-{name}] FAIL: no {exc.__name__} raised")
            failed.append(f"neg-{name}")
        except exc as e:
            if msg not in str(e):
                logger.error(f"  [neg-{name}] FAIL: message mismatch: {e}")
                failed.append(f"neg-{name}")
            else:
                logger.info(f"  [neg-{name}] PASS ({exc.__name__}: {msg})")
        except (RuntimeError, SystemError, TimeoutError, MemoryError):
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(f"  [neg-{name}] FAIL: unexpected {type(e).__name__}: {e}")
            failed.append(f"neg-{name}")
    if failed:
        raise AssertionError(f"negative wrapper checks failed: {failed}")


def test_s1_invalid_doc_mixed_long():
    """Ignore out-of-range document ids on invalid rows next to a long query."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((4, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("S1-invalid-doc-mixed-long", q, k, ([-1, 2048, -1, 2048],
              [-1, 0, 999999, 0], dl, cc))


def test_s2_doc_start_end():
    """First/last row of each document (short and long boundaries)."""
    dl = [2100, 17]
    cc = [0, 525, 530]
    k = gen_golden.long_doc_k(530, max_block=128)
    q = np.zeros((4, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("S2-doc-start-end", q, k, ([0, 2099, 0, 16], [0, 0, 1, 1], dl, cc))


def test_s3_empty_doc_mixed():
    """A zero-length document mixed with a long row in the next document."""
    dl = [0, 2100]
    cc = [0, 0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((3, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("S3-empty-doc-mixed", q, k, ([-1, 2048, 2048], [0, 1, 1], dl, cc))


def test_s4_interleaved_docs():
    """Keep the input row order for interleaved documents with distinct scores."""
    dl = [2100, 2100]
    cc = [0, 525, 1050]
    k = gen_golden.long_doc_k(1050, max_block=131)
    q = np.zeros((4, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("S4-interleaved-docs", q, k, ([2048, 16, 0, 2099],
              [0, 1, 0, 1], dl, cc))


def test_s5_boundary_blocks():
    """Visible 128 (short) and 129 (long) boundary blocks."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((3, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("S5-boundary-blocks", q, k, ([2032, 2048, 2048], [0, 0, 0], dl, cc))


def test_s6_slots_zero():
    """init + local == TOPK (slots == 0) with a long row: prefix ++ tail."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((2, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("S6-slots-zero", q, k, ([2048, 2048], [0, 0], dl, cc),
              init=1, local=127)


def test_s7_metadata_dtype_equivalence():
    """Compare integer metadata types and strided positions against contiguous INT64."""
    dl = [2100, 17]
    cc = [0, 525, 530]
    tw = 530
    k = gen_golden.long_doc_k(tw, max_block=128)
    q = np.zeros((3, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    positions = [2048, 1000, 15]
    qdocs = [0, 0, 1]
    q_dev = bf16_tensor(q)
    k_dev = bf16_tensor(k)

    def _make_meta(pos_arr, qd_arr, dl_arr, cc_arr, dtype):
        """Create 4 same-NPU metadata tensors with the given torch dtype."""
        return (
            torch.tensor(pos_arr, dtype=dtype).to(DEVICE),
            torch.tensor(qd_arr, dtype=dtype).to(DEVICE),
            torch.tensor(dl_arr, dtype=dtype).to(DEVICE),
            torch.tensor(cc_arr, dtype=dtype).to(DEVICE),
        )

    def _run_with_meta(q_d, k_d, meta):
        ids, cnts = index_score_topk(q_d, k_d, *meta)
        torch.npu.synchronize(DEVICE)
        return ids, cnts

    # Large-input equivalence: INT64 vs INT32 vs INT16
    meta_ref = _make_meta(positions, qdocs, dl, cc, torch.int64)
    ids_ref, cnts_ref = _run_with_meta(q_dev, k_dev, meta_ref)
    for dtype in (torch.int32, torch.int16):
        meta_dt = _make_meta(positions, qdocs, dl, cc, dtype)
        ids_dt, cnts_dt = _run_with_meta(q_dev, k_dev, meta_dt)
        assert torch.equal(ids_ref, ids_dt), \
            f"{dtype} NPU: block_ids mismatch"
        assert torch.equal(cnts_ref, cnts_dt), \
            f"{dtype} NPU: counts mismatch"

    # Small-value case for INT8/UINT8: all values fit in [-128,127] / [0,255]
    # Reuse q_dev (3 rows) and k_dev[:38] (38 centers for 2 small docs).
    small_dl = [100, 50]
    small_cc = [0, 25, 38]
    small_pos = [99, 49, 0]
    small_qdocs = [0, 1, 0]
    k_small_dev = k_dev[:38]
    q_small_dev = q_dev[:3]

    meta_sref = _make_meta(small_pos, small_qdocs, small_dl, small_cc,
                           torch.int64)
    ids_sref, cnts_sref = _run_with_meta(q_small_dev, k_small_dev, meta_sref)
    for dtype in (torch.int8, torch.uint8):
        meta_sdt = _make_meta(small_pos, small_qdocs, small_dl, small_cc,
                              dtype)
        ids_sdt, cnts_sdt = _run_with_meta(q_small_dev, k_small_dev, meta_sdt)
        assert torch.equal(ids_sref, ids_sdt), \
            f"{dtype} NPU: block_ids mismatch"
        assert torch.equal(cnts_sref, cnts_sdt), \
            f"{dtype} NPU: counts mismatch"

    # Non-contiguous NPU INT64: stride-2 view preserves content
    pos_nc = torch.tensor(
        np.repeat(positions, 2).astype(np.int64)).to(DEVICE)[::2]
    assert not pos_nc.is_contiguous(), "test setup: expected non-contiguous"
    meta_nc = (pos_nc, meta_ref[1], meta_ref[2], meta_ref[3])
    ids_nc, cnts_nc = _run_with_meta(q_dev, k_dev, meta_nc)
    assert torch.equal(ids_ref, ids_nc), "non-contiguous: block_ids mismatch"
    assert torch.equal(cnts_ref, cnts_nc), "non-contiguous: counts mismatch"


def _run_case_npu_error(name, q, k, positions, qdocs, dl, cc, *, expect_msg):
    """All-NPU INT64 negative: expect a ValueError with expect_msg."""
    q_dev = bf16_tensor(q)
    k_dev = bf16_tensor(k)
    pos_t = int_tensor(positions, DEVICE)
    qd_t = int_tensor(qdocs, DEVICE)
    dl_t = torch.tensor(np.asarray(dl, dtype=np.int64)).to(DEVICE)
    cc_t = int_tensor(cc, DEVICE)
    try:
        index_score_topk(q_dev, k_dev, pos_t, qd_t, dl_t, cc_t)
        raise AssertionError(f"{name}: expected ValueError not raised")
    except ValueError as e:
        if expect_msg not in str(e):
            raise AssertionError(f"{name}: message mismatch: {e}") from e


def test_p3_npu_short():
    """Pack all short rows when the K tensor contains more than 512 centers."""
    dl = [2100, 17]
    cc = [0, 525, 530]
    tw = 530
    k = gen_golden.long_doc_k(tw, max_block=128)
    q = np.zeros((3, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("P3-npu-short", q, k, ([508, 100, 15], [0, 0, 1], dl, cc))


def test_p3_npu_short_long_pair():
    """Check how a single additional token changes the route at the 128-block boundary."""
    dl = [2100, 17]
    cc = [0, 525, 530]
    tw = 530
    k = gen_golden.long_doc_k(tw, max_block=128)
    q = np.zeros((3, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("P3-pair-short", q, k, ([2047, 100, 15], [0, 0, 1], dl, cc))
    _run_case("P3-pair-long", q, k, ([2048, 100, 15], [0, 0, 1], dl, cc))


def test_p3_npu_long():
    """Detect long rows from INT64 positions on the NPU."""
    dl = [2100]
    cc = [0, 525]
    tw = 525
    k = gen_golden.long_doc_k(tw, max_block=131)
    q = np.zeros((4, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("P3-npu-long", q, k, ([2048, 2032, 16, -1], [0, 0, 0, 0], dl, cc))


def _check_interleaved_rows(name, pattern):
    """Repeat the position pattern across 257 queries from two interleaved documents."""
    tq = 257
    q = np.zeros((tq, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    k = gen_golden.long_doc_k(1050, max_block=131)
    positions = [pattern[j % len(pattern)] for j in range(tq)]
    qdocs = [int(j % 5 >= 2) for j in range(tq)]
    _run_case(name, q, k, (positions, qdocs, [2100, 2100], [0, 525, 1050]))


def test_p3_npu_257():
    """Exercise mixed row lengths with interleaved documents."""
    _check_interleaved_rows("P3-npu-257-AABBB", (2048, 16, -1))


def test_p3_npu_257_short():
    """Exercise the short path with the same interleaving."""
    _check_interleaved_rows("P3-npu-257-short", (508, 100, -1))


def test_p3_npu_tq0_error_cc():
    """Reject invalid center offsets even when there are no queries."""
    q = np.zeros((0, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    dl = [17, 32]
    cc = [0, 4, 13]  # illegal: 4 != 5
    q_dev = bf16_tensor(q)
    k_dev = bf16_tensor(k)
    pos_t = int_tensor([], DEVICE)
    qd_t = int_tensor([], DEVICE)
    dl_t = torch.tensor(np.asarray(dl, dtype=np.int64)).to(DEVICE)
    cc_t = int_tensor(cc, DEVICE)
    try:
        index_score_topk(q_dev, k_dev, pos_t, qd_t, dl_t, cc_t)
        raise AssertionError("P3-npu-tq0-err-cc: expected ValueError not raised")
    except ValueError as e:
        if "provide compact center offsets" not in str(e):
            raise AssertionError(f"P3-npu-tq0-err-cc: message mismatch: {e}") from e


def test_p3_npu_invalid_dl():
    """Reject a negative document length."""
    dl = [-1, 32]
    cc = [0, 5, 13]
    q = np.zeros((2, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    _run_case_npu_error("P3-npu-invalid-dl", q, k, [15, -1], [0, 0], dl, cc,
                        expect_msg="document lengths must be in")


def test_p3_npu_invalid_cc():
    """Reject noncompact center offsets."""
    dl = [17, 32]
    cc = [0, 4, 13]
    q = np.zeros((2, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    _run_case_npu_error("P3-npu-invalid-cc", q, k, [15, -1], [0, 0], dl, cc,
                        expect_msg="provide compact center offsets")


def test_p3_npu_invalid_doc():
    """Reject an out-of-range document id on an active row."""
    dl = [17, 32]
    cc = [0, 5, 13]
    q = np.zeros((2, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    _run_case_npu_error("P3-npu-invalid-doc", q, k, [15, -1], [5, 0], dl, cc,
                        expect_msg="active query position must be inside")


def test_p3_npu_invalid_pos():
    """Reject a position beyond the document length."""
    dl = [17, 32]
    cc = [0, 5, 13]
    q = np.zeros((2, 16, 128), dtype=np.float32)
    k = np.zeros((13, 1, 128), dtype=np.float32)
    _run_case_npu_error("P3-npu-invalid-pos", q, k, [40, -1], [0, 0], dl, cc,
                        expect_msg="active query position must be inside")


def test_p3_npu_slots_zero():
    """All-NPU INT64: init + local == TOPK (slots == 0) with a long row."""
    dl = [2100]
    cc = [0, 525]
    tw = 525
    k = gen_golden.long_doc_k(tw, max_block=131)
    q = np.zeros((2, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    _run_case("P3-npu-slots-zero", q, k, ([2048, 2032], [0, 0], dl, cc),
                  init=1, local=127)


def test_allneg_fp16_error_bound():
    """Use the norm bound when all FP16 ranking scores are negative."""
    dl = [2100]
    cc = [0, 525]
    k = np.zeros((525, 1, 128), dtype=np.float32)
    k[:, 0, :] = -1.0
    q = np.ones((1, 16, 128), dtype=np.float32)
    _run_case("allneg-fp16", q, k, ([2048], [0], dl, cc), fp16=True)


def test_extreme_fp32_padding():
    """Check that extreme finite FP32 scores sort above -inf padding.

    Q = 2^52 and K = -2^52 give a scaled score of about -2.3e32.
    """
    dl = [2100]
    cc = [0, 525]
    big = float(2 ** 52)
    k = np.full((525, 1, 128), -big, dtype=np.float32)
    q = np.full((1, 16, 128), big, dtype=np.float32)
    _run_case("extreme-fp32", q, k, ([2048], [0], dl, cc), fp16=False)


def test_fp16_overflow_tie_break():
    """Keep the 118 smallest candidate ids when all 119 scores overflow to negative infinity."""
    dl = [2100]
    cc = [0, 525]
    big = 4096.0  # The dot product is -2^31. The scaled score overflows FP16.
    k = np.full((525, 1, 128), -big, dtype=np.float32)
    q = np.full((1, 16, 128), big, dtype=np.float32)
    # expected: prefix [0] + winners [1..118] + tail [120..128]
    exp = np.concatenate([np.arange(0, 1, dtype=np.int32),
                          np.arange(1, 119, dtype=np.int32),
                          np.arange(120, 129, dtype=np.int32)]).reshape(1, -1)
    _run_case("fp16-overflow", q, k, ([2048], [0], dl, cc), fp16=True,
              expect_ids=exp, expect_counts=[128])


def test_mixed_overflow_finite_vs_inf():
    """Keep the finite score of block 119 ahead of 118 scores that overflow to negative infinity."""
    dl = [2100]
    cc = [0, 525]
    assert cc[1] == (dl[0] + 3) // 4, "cc must match dl"
    big = 4096.0
    k = np.full((525, 1, 128), -big, dtype=np.float32)
    for c in range(4):
        k[4 * 119 + c, 0, :] = -0.01
    q = np.full((1, 16, 128), big, dtype=np.float32)
    # Verify golden preconditions: blocks 1..118 overflow, block 119 finite
    q_np = gen_golden.bf16_round(q)
    k_np = gen_golden.bf16_round(k)
    lo = 0 + 1 * 4  # center_base + init_blocks * 4
    hi = 0 + 120 * 4  # last_scored = 129 - 9 = 120
    dots = q_np[0] @ k_np[lo:hi, 0, :].T
    scores = dots.reshape(16, -1, 4).max(axis=(0, 2))
    scores *= np.float32(128 ** -0.5)
    scores_fp16 = scores.astype(np.float16)
    assert np.all(np.isneginf(scores_fp16[:118])), \
        "blocks 1..118 must overflow to -inf"
    assert not np.isneginf(scores_fp16[118]), \
        "block 119 must be finite"
    # expected: prefix [0] + winners [1..117, 119] + tail [120..128]
    winners = np.concatenate([np.arange(1, 118, dtype=np.int32),
                              np.array([119], dtype=np.int32)])
    exp = np.concatenate([np.array([0], dtype=np.int32),
                          winners,
                          np.arange(120, 129, dtype=np.int32)]).reshape(1, -1)
    _run_case("mixed-overflow", q, k, ([2048], [0], dl, cc), fp16=True,
              expect_ids=exp, expect_counts=[128])


def test_fp16_positive_overflow():
    """Rank positive FP16 overflow above the largest finite FP16 score."""
    dl = [2100]
    cc = [0, 525]
    k = np.zeros((525, 1, 128), dtype=np.float32)
    for b in range(1, 129):
        for c in range(4):
            k[4 * b + c, 0, 0] = 737280.0
            if b == 1:
                k[4 * b + c, 0, 1] = 3824.0
            else:
                k[4 * b + c, 0, 1] = 4096.0
    q = np.zeros((1, 16, 128), dtype=np.float32)
    q[0, :, 0] = 1.0
    q[0, :, 1] = 1.0
    # Verify golden preconditions
    q_np = gen_golden.bf16_round(q)
    k_np = gen_golden.bf16_round(k)
    dots = q_np[0] @ k_np[4:480, 0, :].T
    scores = dots.reshape(16, -1, 4).max(axis=(0, 2))
    scores *= np.float32(128 ** -0.5)
    scores_fp16 = scores.astype(np.float16)
    assert scores_fp16[0] == 65504, f"block 1 must be 65504, got {scores_fp16[0]}"
    assert np.isposinf(scores_fp16[1]), f"block 2 must overflow, got {scores_fp16[1]}"
    exp = np.concatenate([np.array([0], dtype=np.int32),
                          np.arange(2, 129, dtype=np.int32)]).reshape(1, -1)
    _run_case("fp16-positive-overflow", q, k, ([2048], [0], dl, cc), fp16=True,
              expect_ids=exp, expect_counts=[128])


def test_near_boundary_neg_fp16_vs_fp32():
    """Check negative scores that are distinct in FP32 but tied in FP16."""
    dl = [2100]
    cc = [0, 525]
    assert cc[1] == (dl[0] + 3) // 4, "cc must match dl"
    a = float(gen_golden.bf16_round(np.array([-0.01], dtype=np.float32))[0])
    delta = 2.0 ** -11
    scale = np.float32(128 ** -0.5)
    s_a = np.float32(np.float32(a) * scale)
    s_b = np.float32(np.float32(np.float32(a) + np.float32(delta * delta)) * scale)
    assert s_a != s_b, "FP32 scores must differ"
    assert np.float16(s_a) == np.float16(s_b), "FP16 scores must tie"
    q = np.zeros((1, 16, 128), dtype=np.float32)
    q[0, :, 0] = 1.0
    q[0, :, 1] = delta
    tw = 525
    k = np.zeros((tw, 1, 128), dtype=np.float32)
    for c in range(4):
        k[4 * 1 + c, 0, 0] = a
    for c in range(4):
        k[4 * 2 + c, 0, 0] = a
        k[4 * 2 + c, 0, 1] = delta
    for b in range(3, 129):
        for c in range(4):
            k[4 * b + c, 0, 0] = -1.0
    tail = np.arange(3, 129, dtype=np.int32)
    exp_f16 = np.array([0, 1, *tail], dtype=np.int32).reshape(1, -1)
    exp_f32 = np.array([0, 2, *tail], dtype=np.int32).reshape(1, -1)
    _run_subcases([
        ("near-boundary-fp16", lambda: _run_case(
            "near-boundary-fp16", q, k, ([2048], [0], dl, cc),
            init=1, local=126, fp16=True, expect_ids=exp_f16, expect_counts=[128])),
        ("near-boundary-fp32", lambda: _run_case(
            "near-boundary-fp32", q, k, ([2048], [0], dl, cc),
            init=1, local=126, fp16=False, expect_ids=exp_f32, expect_counts=[128])),
    ])


def test_slots0_mixed_rows():
    """Pack short, long and invalid rows when forced blocks fill all available slots."""
    dl = [2100]
    cc = [0, 525]
    k = gen_golden.long_doc_k(525, max_block=131)
    q = np.zeros((4, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    positions = [2048, 2048, -1, 2032]
    qdocs = [0, 0, 0, 0]

    def check(init, fp16):
        # The two long rows have 129 visible blocks and omit block init.
        long_ids = [*range(init), *range(init + 1, 129)]
        expected = [long_ids, long_ids, [-1] * TOPK, list(range(TOPK))]
        _run_case(f"slots0-init{init}", q, k, (positions, qdocs, dl, cc),
                  init=init, local=TOPK - init, fp16=fp16,
                  expect_ids=expected, expect_counts=[128, 128, 0, 128])

    _run_subcases([
        ("slots0-init0", lambda: check(0, False)),
        ("slots0-init1", lambda: check(1, True)),
        ("slots0-init127", lambda: check(127, False)),
    ])


def test_output_independence():
    """Retain outputs across calls and check writable storage on all three routes."""
    q = bf16_tensor(np.zeros((2, 16, 128), dtype=np.float32))
    k = bf16_tensor(gen_golden.long_doc_k(525))
    common = (int_tensor([0, 0]), int_tensor([2100]), int_tensor([0, 525]))
    for pos, local in ((100, 9), (2048, 127), (2048, 9)):
        inputs = (q, k, int_tensor([pos, -1]), *common)
        saved = tuple(x.clone() for x in inputs)
        first = index_score_topk(*inputs, local_blocks=local)
        before = tuple(x.clone() for x in first)
        second = index_score_topk(*inputs, local_blocks=local)
        for pair in (first, second):
            assert_output_contract(*pair, 2)
            assert all(x.device == q.device for x in pair)
            assert all(torch.equal(x, y) for x, y in zip(pair, before))
        pointers = [x.untyped_storage().data_ptr() for x in (*first, *second)]
        assert len(set(pointers)) == 4
        assert set(pointers).isdisjoint(x.untyped_storage().data_ptr() for x in inputs)
        second[0].fill_(-2)
        second[1].fill_(-3)
        assert torch.equal(second[0], torch.full_like(second[0], -2))
        assert torch.equal(second[1], torch.full_like(second[1], -3))
        assert all(torch.equal(x, y) for x, y in zip(first, before))
        assert all(torch.equal(x, y) for x, y in zip(inputs, saved))
    logger.info("  [output-independence] PASS")


class _MockKernel:
    """Record launch order, stream, width and the active device."""

    def __init__(self, name, launches, status):
        self.name = name
        self.launches = launches
        self.status = status

    def __getitem__(self, key):
        def launch(*args):
            self.launches.append((self.name, key[1], key[0], torch.npu.current_device()))
            if self.name == "validate":
                args[4].fill_(self.status)

        return launch


def _check_dispatch(inputs, limits, status, expected, *, stream, guard=False, error=None, **budget):
    """Run one route with isolated mocks and check restoration on every exit."""
    import importlib
    from contextlib import ExitStack, nullcontext
    from unittest.mock import patch

    module = importlib.import_module("ops.pro.minimax_m4.index_score_topk.op_kernel.index_score_topk")
    device = inputs[0].device
    original = device.index + int(guard)
    launches = []
    kernels = {
        "metadata_validate_kernel": "validate",
        "index_score_topk_short_kernel": "short",
        "index_score_topk_slots0_kernel": "slots0",
        "k_norm_preprocess_kernel": "knorm",
        "index_score_topk_kernel": "main",
    }
    with ExitStack() as stack:
        for attr, name in kernels.items():
            stack.enter_context(patch.object(module, attr, _MockKernel(name, launches, status)))
        current = stack.enter_context(patch.object(torch.npu, "current_device", return_value=original))
        switch = stack.enter_context(patch.object(torch.npu, "device"))

        def enter_device():
            current.return_value = device.index

        def exit_device(*_exc_info):
            current.return_value = original

        switch.return_value.__enter__.side_effect = enter_device
        switch.return_value.__exit__.side_effect = exit_device

        def get_stream(requested):
            assert requested == device and current() == device.index
            return stream

        query = stack.enter_context(patch.object(torch.npu, "current_stream", side_effect=get_stream))
        limit = stack.enter_context(patch.object(torch.npu, "get_stream_limit", return_value=limits))
        if isinstance(limits, RuntimeError):
            limit.side_effect = limits
        expected_exit = pytest.raises(error[0], match=error[1]) if error else nullcontext()
        with expected_exit:
            index_score_topk(*inputs, **budget)
        query.assert_called_once_with(device)
        limit.assert_called_once_with(stream)
        if guard:
            switch.assert_called_once_with(device)
            switch.return_value.__enter__.assert_called_once()
            switch.return_value.__exit__.assert_called_once()
        else:
            switch.assert_not_called()
        assert current() == original
        assert [(name, width) for name, width, _, _ in launches] == expected
        for _, _, actual_stream, active_device in launches:
            assert actual_stream is stream and active_device == device.index


def _check_missing_limits(short, long_row, stream):
    """Vector-only routes tolerate missing Cube limits. Mixed routes need both."""
    for missing in ({}, {"cube_core_num": None}):
        limits = {"vector_core_num": 2, **missing}
        _check_dispatch(short, limits, 0, [("validate", 2), ("short", 2)], stream=stream)
        _check_dispatch(long_row, limits, 1, [("validate", 2)], stream=stream,
                        error=(ValueError, "cube_core_num"))
    for invalid in (None, {}, {"vector_core_num": None}):
        message = "missing stream core limits" if invalid is None else "vector_core_num"
        _check_dispatch(short, invalid, 0, [], stream=stream, error=(ValueError, message))


def test_kernel_launch_dispatch():
    """Check short, forced, scored and empty routes with distinct streams and limits."""
    q = bf16_tensor(np.zeros((2, 16, 128), dtype=np.float32))
    q[:, 0, 0] = 1.0
    k = bf16_tensor(gen_golden.long_doc_k(525, max_block=131))
    metadata = (int_tensor([0, 0]), int_tensor([2100]), int_tensor([0, 525]))
    short = (q, k, int_tensor([100, 200]), *metadata)
    long_row = (q, k, int_tensor([2048, 2048]), *metadata)
    empty = (q[:0], k[:13], int_tensor([]), int_tensor([]), int_tensor([17, 32]), int_tensor([0, 5, 13]))
    stream_a, stream_b, stream_c = object(), object(), object()
    single = {"cube_core_num": 0, "vector_core_num": 1}
    vector = {"cube_core_num": 0, "vector_core_num": 4}

    _check_dispatch(short, single, 0, [("validate", 1), ("short", 1)], stream=stream_a)
    _check_missing_limits(short, long_row, stream_a)
    _check_dispatch(long_row, single, 1, [("validate", 1), ("slots0", 1)], stream=stream_a,
                    init_blocks=1, local_blocks=127)
    for cube, vec, workers, groups in ((5, 6, 6, 3), (2, 8, 4, 2)):
        limits = {"cube_core_num": cube, "vector_core_num": vec}
        expected = [("validate", 2), ("knorm", workers), ("main", groups)]
        _check_dispatch(long_row, limits, 1, expected, stream=stream_a)
    _check_dispatch(empty, single, 0, [("validate", 1)], stream=stream_a)

    expected = [("validate", 2), ("short", 2)]
    _check_dispatch(short, vector, 0, expected, stream=stream_a)
    _check_dispatch(short, single, 0, [("validate", 1), ("short", 1)], stream=stream_b)
    _check_dispatch(short, vector, 0, expected, stream=stream_c, guard=True)
    _check_dispatch(short, RuntimeError("stream query failed"), 0, [], stream=stream_c,
                    guard=True, error=(RuntimeError, "stream query failed"))
    logger.info("  [kernel-launch-dispatch] PASS")


def test_cross_core_error_priority():
    """Check that length errors outrank offset errors, then row errors.

    Spread 64 queries across four documents to exercise parallel validation.
    """
    dl = [2100, 2100, 2100, 2100]
    cc = [0, 525, 1050, 1575, 2100]
    tw = 2100
    k = gen_golden.long_doc_k(tw, max_block=131)
    tq = 64
    q = np.zeros((tq, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    # Distribute rows across docs so different cores see different errors
    positions = [2048] * tq
    qdocs = [i % 4 for i in range(tq)]

    dl_bad = [-1, 2100, 2100, 2100]
    cc_bad = [0, 500, 1050, 1575, 2100]  # non-compact
    _run_case_npu_error("cross-dl-priority", q, k, positions,
                        qdocs, dl_bad, cc_bad,
                        expect_msg="document lengths must be in")

    cc_bad2 = [0, 500, 1050, 1575, 2100]  # non-compact
    qdocs_bad = [999 if i < tq // 2 else (i % 4) for i in range(tq)]
    _run_case_npu_error("cross-cc-priority", q, k, positions,
                        qdocs_bad, dl, cc_bad2,
                        expect_msg="provide compact center offsets")

    _run_case_npu_error("cross-doc-priority", q, k, positions,
                        qdocs_bad, dl, cc,
                        expect_msg="active query position must be inside")
    logger.info("  [cross-core-error-priority] PASS")


def test_tail_segment_single_row():
    """Check the single-row tail of a 257-query batch with document switches and invalid rows."""
    dl = [2100, 2100]
    cc = [0, 525, 1050]
    tw = 1050
    k = gen_golden.long_doc_k(tw, max_block=131)
    tq = 257
    q = np.zeros((tq, 16, 128), dtype=np.float32)
    q[:, 0, 0] = 1.0
    positions = []
    qdocs = []
    for i in range(tq):
        if i < 128:
            qdocs.append(0)
        elif i == 128:
            qdocs.append(0)  # doc switch boundary
            positions.append(-1)  # invalid at boundary
            continue
        else:
            qdocs.append(1)
        if i % 3 == 0:
            positions.append(2048)
        elif i % 3 == 1:
            positions.append(100)
        else:
            positions.append(-1)
    # Insert abnormal doc at row 200
    qdocs[200] = 999
    positions[200] = -1  # -1 with abnormal doc is safe
    _run_case("tail-segment-257", q, k, (positions, qdocs, dl, cc))


def test_launch_width():
    """Pure launch-width calculation from the stream snapshot."""
    limits = {"cube_core_num": 0, "vector_core_num": 48}
    assert _launch_width(limits, short_rows=100) == 48
    assert _launch_width(limits, short_rows=10) == 10
    assert _launch_width({"vector_core_num": 100}, short_rows=1000) == 64
    for cube, vector, exp in [(32, 64, 32), (8, 100, 8), (64, 20, 10)]:
        assert _launch_width({"cube_core_num": cube, "vector_core_num": vector}) == exp
    for cube, vector, msg in [(32, 0, "vector_core_num"),
                              (0, 64, "cube_core_num"),
                              (True, 64, "cube_core_num"),
                              (32, True, "vector_core_num"),
                              (32, 1, ">= 2 vector cores")]:
        with pytest.raises(ValueError, match=msg):
            _launch_width({"cube_core_num": cube, "vector_core_num": vector})


def _check_invalid_modes(args, local):
    """Check the same invalid modes against the operator and Torch reference."""
    from itertools import product
    from ops.pro.minimax_m4.index_score_topk.tests.assets import index_score_topk_torch_golden

    entries = (index_score_topk, index_score_topk_torch_golden.index_score_topk)
    for mode, entry in product(("False", 0, 1, None), entries):
        with pytest.raises(TypeError, match="use_fp16_score"):
            entry(*args, local_blocks=local, use_fp16_score=mode)


def test_score_mode_type():
    """An invalid mode must fail before metadata validation on every route."""
    from unittest.mock import patch

    q = torch.zeros((1, 16, 128), device=DEVICE, dtype=torch.bfloat16)
    k = torch.zeros((513, 1, 128), device=DEVICE, dtype=torch.bfloat16)
    dl = int_tensor([2049])
    cc = int_tensor([0, 513])
    kernel = "ops.pro.minimax_m4.index_score_topk.op_kernel.index_score_topk"
    with patch(kernel + ".metadata_validate_kernel") as validate:
        for pos, local in (([], 9), ([15], 9), ([2048], 127), ([2048], 9)):
            args = (q[:len(pos)], k, int_tensor(pos), int_tensor([0] * len(pos)), dl, cc)
            _check_invalid_modes(args, local)
        validate.__getitem__.assert_not_called()
    logger.info("  [score-mode-type] PASS")


def test_real_nz_layout():
    """Exercise the actual format query on a logically contiguous BF16 query."""
    from unittest.mock import patch

    q = torch.zeros((16, 16, 128), device=DEVICE, dtype=torch.bfloat16)
    nz = torch_npu.npu_format_cast(q, 29)
    # The physical NZ variant may depend on the device and dtype.
    fmt = torch_npu.get_npu_format(nz)
    assert nz.shape == q.shape and nz.is_contiguous()
    assert fmt not in (0, 2, 30), f"expected non-linear storage, got {fmt}"
    k = torch.zeros((4, 1, 128), device=DEVICE, dtype=torch.bfloat16)
    kernel = "ops.pro.minimax_m4.index_score_topk.op_kernel.index_score_topk"
    with patch(kernel + ".metadata_validate_kernel") as validate:
        with pytest.raises(ValueError, match="index_q requires .* storage"):
            index_score_topk(nz, k, int_tensor(range(16)), int_tensor([0] * 16),
                             int_tensor([16]), int_tensor([0, 4]))
        validate.__getitem__.assert_not_called()
    logger.info(f"  [real-nz-layout] PASS  format={fmt}")


def test_invalid_nz_layout():
    """Reject each unsupported input layout before launching the validation kernel."""
    from unittest.mock import patch
    import importlib
    km = importlib.import_module(
        'ops.pro.minimax_m4.index_score_topk.op_kernel.index_score_topk')

    q = bf16_tensor(np.zeros((2, 16, 128), dtype=np.float32))
    k = bf16_tensor(np.zeros((13, 1, 128), dtype=np.float32))
    pos = int_tensor([15, 20], DEVICE)
    qd = int_tensor([0, 1], DEVICE)
    dl = torch.tensor([17, 32], dtype=torch.int64).to(DEVICE)
    cc = int_tensor([0, 5, 13], DEVICE)

    inputs = [("index_q", q), ("index_k", k), ("positions", pos),
              ("query_docs", qd), ("doc_lengths", dl), ("cu_centers", cc)]

    def _fmt_side_effect(bad_tensor):
        def _fmt(tensor):
            if tensor is bad_tensor:
                return 29
            return 2
        return _fmt

    with patch.object(km, 'metadata_validate_kernel') as validate, \
         patch.object(km, "_get_npu_format") as mock_fmt:
        for name, bad_tensor in inputs:
            mock_fmt.side_effect = _fmt_side_effect(bad_tensor)
            with pytest.raises(ValueError, match=name):
                index_score_topk(q, k, pos, qd, dl, cc)
            validate.__getitem__.assert_not_called()
    logger.info("  [invalid-nz-layout] PASS")


CASES = {
    "R": test_r,
    "G1": test_g1,
    "G2": test_g2,
    "G3": test_g3,
    "E1": test_e1,
    "E2": test_e2,
    "E3": test_e3,
    "E4": test_e4,
    "E5": test_e5,
    "E6": test_e6,
    "norm-underflow": test_norm_underflow,
    "E8": test_e8,
    "E8b": test_e8b,
    "E9": test_e9,
    "Z1": test_z1_empty_q_empty_k,
    "Z2": test_z2_empty_q_nonempty_k,
    "Z3": test_z3_all_invalid_empty_k,
    "Z4": test_z4_all_invalid_nonempty_k,
    "neg": test_negative_wrapper_checks,
    "invalid-types-strides": test_invalid_input_types_and_strides,
    "S1": test_s1_invalid_doc_mixed_long,
    "S2": test_s2_doc_start_end,
    "S3": test_s3_empty_doc_mixed,
    "S4": test_s4_interleaved_docs,
    "S5": test_s5_boundary_blocks,
    "S6": test_s6_slots_zero,
    "S7": test_s7_metadata_dtype_equivalence,
    "P3-short": test_p3_npu_short,
    "P3-pair": test_p3_npu_short_long_pair,
    "P3-long": test_p3_npu_long,
    "P3-257": test_p3_npu_257,
    "P3-257-short": test_p3_npu_257_short,
    "P3-tq0-err-cc": test_p3_npu_tq0_error_cc,
    "P3-bad-dl": test_p3_npu_invalid_dl,
    "P3-bad-cc": test_p3_npu_invalid_cc,
    "P3-bad-doc": test_p3_npu_invalid_doc,
    "P3-bad-pos": test_p3_npu_invalid_pos,
    "P3-slots0": test_p3_npu_slots_zero,
    "slots0-mixed": test_slots0_mixed_rows,
    "output-independence": test_output_independence,
    "kernel-dispatch": test_kernel_launch_dispatch,
    "invalid-nz-layout": test_invalid_nz_layout,
    "real-nz-layout": test_real_nz_layout,
    "score-mode-type": test_score_mode_type,
    "cross-core-priority": test_cross_core_error_priority,
    "tail-segment": test_tail_segment_single_row,
    "budget": test_launch_width,
    "allneg-fp16": test_allneg_fp16_error_bound,
    "extreme-fp32": test_extreme_fp32_padding,
    "fp16-overflow": test_fp16_overflow_tie_break,
    "fp16-pos-overflow": test_fp16_positive_overflow,
    "mixed-overflow": test_mixed_overflow_finite_vs_inf,
    "near-boundary-neg": test_near_boundary_neg_fp16_vs_fp32,
}


def main():
    selected = sys.argv[1:] or list(CASES)
    failures = []
    for name in selected:
        try:
            CASES[name]()
        except AssertionError as exc:
            failures.append(name)
            logger.error(f"  [{name}] FAILED: {exc}")
        except (RuntimeError, SystemError, TimeoutError, MemoryError):
            raise
        except Exception as exc:  # noqa: BLE001
            failures.append(name)
            logger.error(f"  [{name}] ERROR: {type(exc).__name__}: {exc}")
    if failures:
        raise AssertionError(f"FAILED cases: {failures}")
    logger.info(f"All selected cases passed: {selected}")


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s", level=logging.INFO, stream=sys.stdout, force=True)
    main()
