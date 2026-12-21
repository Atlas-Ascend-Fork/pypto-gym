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
# ruff: noqa: N816
"""Validate INT32 output shapes, dtypes and contiguity.

Compare block ids and counts exactly against the reference and report
the first differing index for each output.
"""

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)
TOPK = 128


def assert_output_contract(ids, cnts, tq):
    """Check both output contracts even under optimized Python execution."""
    for label, value, shape in (("block_ids", ids, (tq, TOPK)), ("counts", cnts, (tq,))):
        if not isinstance(value, torch.Tensor):
            raise AssertionError(f"{label} must be a torch tensor, got {type(value)}")
        if tuple(value.shape) != shape:
            raise AssertionError(f"{label} shape {tuple(value.shape)}, expected {shape}")
        if value.dtype != torch.int32:
            raise AssertionError(f"{label} dtype {value.dtype}, expected torch.int32")
        if not value.is_contiguous():
            raise AssertionError(f"{label} must be contiguous")


def _compare_field(label, actual, expected):
    """Report the first difference using the output's own dimensions."""
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        logger.info(f"    {label} shape: expected {expected.shape}, actual {actual.shape}")
        return False
    if np.array_equal(actual, expected):
        return True
    index = tuple(int(i) for i in np.argwhere(actual != expected)[0])
    location = ", ".join(map(str, index))
    logger.info(f"    {label}[{location}]: expected {expected[index]}, actual {actual[index]}")
    return False


def compare_int32_outputs(name, ids, cnts, ref_ids, ref_cnts,
                          expect_ids=None, expect_counts=None,
                          wall_ms=None, note=None):
    """Check both golden outputs and each supplied hardcoded expectation."""
    ok = True
    for field, actual, reference, extra in (
            ("block_ids", ids, ref_ids, expect_ids),
            ("valid_block_counts", cnts, ref_cnts, expect_counts)):
        if not _compare_field(f"[{name}] golden {field}", actual, reference):
            ok = False
        if extra is not None and not _compare_field(f"[{name}] hardcoded {field}", actual, extra):
            ok = False
    if ok:
        suffix = f"  ({wall_ms:.1f} ms wall incl. launch)" if wall_ms is not None else ""
        logger.info(f"  [{name}] PASS{suffix}{note or ''}")
    else:
        logger.error(f"  [{name}] FAIL")
    return ok
