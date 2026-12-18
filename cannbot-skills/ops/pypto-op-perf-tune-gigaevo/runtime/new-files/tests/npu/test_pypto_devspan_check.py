# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Correctness-gate structure and non-finite handling (pypto-gym#489, 2026-10-26 review).

The gate compared `actual - golden` with a paired tolerance. Three holes followed, all
reproduced on-device by the reviewer and all reproducible here on CPU:

* torch broadcasting let an output with the WRONG SHAPE score a zero error;
* `|o-g| <= atol + rtol*|g|` evaluates to `inf <= inf` when the golden holds an infinity
  and `rtol > 0`, so a finite wrong answer passed;
* `zip(out, gold)` truncated silently, so a candidate returning FEWER outputs passed.
"""

from __future__ import annotations

import math

import pytest
import torch

from gigaevo.npu.pypto_devspan import _check

ATOL, RTOL = 1e-4, 5e-3


def test_broadcastable_shape_mismatch_is_rejected():
    """Reviewer's case: out [1,32] vs golden [32] subtracts to all-zeros under broadcast.
    """
    gold = torch.ones(32) + 1
    out = (torch.ones(32) + 1).unsqueeze(0)
    assert out.shape != gold.shape
    assert float((out - gold).abs().max()) == 0.0  # the trap: numerically "perfect"
    within, _ = _check(out, gold, RTOL, ATOL)
    assert within is False


def test_finite_candidate_against_infinite_golden_is_rejected():
    """Reviewer's case: o=2 (finite, wrong), g=+inf, rtol>0 -> inf <= inf -> True.
    """
    out = torch.full((32,), 2.0)
    gold = torch.full((32,), float("inf"))
    assert ATOL + RTOL * float("inf") == float("inf")  # the trap
    within, _ = _check(out, gold, RTOL, ATOL)
    assert within is False


def test_matching_same_sign_infinities_still_pass():
    t = torch.tensor([float("inf"), 1.0, float("-inf")])
    within, err = _check(t.clone(), t.clone(), RTOL, ATOL)
    assert within is True
    assert err == 0.0


def test_opposite_sign_infinities_are_rejected():
    out = torch.tensor([float("inf")])
    gold = torch.tensor([float("-inf")])
    within, _ = _check(out, gold, RTOL, ATOL)
    assert within is False


def test_nan_mismatch_is_rejected_and_matching_nan_passes():
    gold = torch.tensor([float("nan"), 1.0])
    assert _check(torch.tensor([0.0, 1.0]), gold, RTOL, ATOL)[0] is False
    assert _check(torch.tensor([float("nan"), 1.0]), gold, RTOL, ATOL)[0] is True


def test_missing_output_is_rejected_not_truncated():
    """zip() silently ignored a dropped output.
    """
    gold = [torch.ones(4), torch.ones(4) * 2]
    out = [torch.ones(4)]
    within, _ = _check(out, gold, RTOL, ATOL)
    assert within is False


def test_extra_output_is_rejected():
    gold = [torch.ones(4)]
    out = [torch.ones(4), torch.ones(4)]
    assert _check(out, gold, RTOL, ATOL)[0] is False


def test_scalar_vs_sequence_structure_mismatch_is_rejected():
    assert _check(torch.ones(4), [torch.ones(4)], RTOL, ATOL)[0] is False
    assert _check([torch.ones(4)], torch.ones(4), RTOL, ATOL)[0] is False


def test_a_genuinely_correct_candidate_still_passes():
    gold = [torch.ones(8) * 3, torch.ones(4)]
    out = [torch.ones(8) * 3 + 1e-6, torch.ones(4)]
    within, err = _check(out, gold, RTOL, ATOL)
    assert within is True
    assert err == pytest.approx(1e-6, abs=1e-7)


def test_error_metric_stays_finite_for_a_matching_infinite_golden():
    """A matching inf must not poison max_abs_error with nan/inf.
    """
    gold = torch.tensor([float("inf"), 2.0])
    out = torch.tensor([float("inf"), 2.0 + 1e-6])
    within, err = _check(out, gold, RTOL, ATOL)
    assert within is True
    assert err == pytest.approx(1e-6, abs=1e-7)


def test_both_measurers_share_one_correctness_check():
    """A duplicated `_check` in the dynamic measurer carried the same three holes.
    Pin that there is exactly ONE implementation so they cannot diverge again.
    """
    from gigaevo.npu import pypto_devspan, pypto_devspan_dynamic

    # read by name: the check is the measurers' own, not a part of their interface
    assert getattr(pypto_devspan_dynamic, "_check") is getattr(pypto_devspan, "_check")


# --- precision, dtype and type-identity holes (adversarial review, 2026-11-02) -------------
# `_check` cast every operand with `.float()`. float32 has a 24-bit mantissa, so large
# integers collapsed onto each other, float64 magnitudes overflowed to inf and then matched
# an infinite golden, and a finite subtraction could overflow and recreate `inf <= inf`.


def test_large_integer_discrepancy_is_not_lost_to_float32():
    """2**24 + 1 and 2**24 are the same float32 value.
    """
    out = torch.tensor([2**24 + 1])
    gold = torch.tensor([2**24])
    assert out.float().item() == gold.float().item()  # the trap
    assert _check(out, gold, 0, 0)[0] is False


def test_int64_discrepancy_above_float64_mantissa_is_not_lost():
    out = torch.tensor([2**60 + 2**31], dtype=torch.int64)
    gold = torch.tensor([2**60], dtype=torch.int64)
    assert _check(out, gold, 0, 0)[0] is False


def test_float64_magnitude_is_not_overflowed_into_a_matching_infinity():
    out = torch.tensor([1e100], dtype=torch.float64)
    gold = torch.tensor([float("inf")], dtype=torch.float64)
    assert out.float().isinf().item()  # the trap: float32 cast makes it +inf
    assert _check(out, gold, 0, 0)[0] is False


def test_finite_subtraction_overflow_cannot_recreate_inf_le_inf():
    """rtol=1.5 bounds a 150% error; these differ by 200% yet both sides overflowed.
    """
    assert _check(torch.tensor([-3e38]), torch.tensor([3e38]), 1.5, 0)[0] is False


def test_mixed_dtype_kinds_are_rejected():
    assert _check(torch.tensor([True]), torch.tensor([1.0]), 0, 0)[0] is False
    assert _check(torch.tensor([1]), torch.tensor([1.0]), 0, 0)[0] is False


def test_complex_tensors_are_rejected_rather_than_silently_compared():
    assert _check(torch.tensor([1 + 100j]), torch.tensor([1 + 0j]), 0, 0)[0] is False


def test_tensor_subclass_cannot_mask_its_shape():
    class ShapeMask(torch.Tensor):
        @property
        def shape(self):
            return torch.Size([32])

    out = torch.ones(1, 32).as_subclass(ShapeMask)
    assert _check(out, torch.ones(32), 0, 0)[0] is False


def test_list_subclass_cannot_fake_its_length():
    class ShortList(list):
        def __len__(self):
            return 2

    out = ShortList([torch.ones(2)])
    assert _check(out, [torch.ones(2), torch.zeros(2)], 0, 0)[0] is False


def test_tensor_subclass_cannot_inject_a_nan_error_metric():
    class NanMetric(torch.Tensor):
        def max(self, *args, **kwargs):
            return torch.tensor(float("nan"))

    out = torch.ones(2).as_subclass(NanMetric)
    within, err = _check(out, torch.ones(2), 0, 0)
    assert within is False or math.isfinite(err)
