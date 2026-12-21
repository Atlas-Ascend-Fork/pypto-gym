# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Drivers that run a GuidedSearch against a fake objective."""

from __future__ import annotations

import math


def drive(gs, f, *, start, max_steps=500):
    """Run the guided search against an objective f(cfg) -> span (inf = failure)."""
    gs.observe(start, f(start))
    n_valid = 1
    calls = []
    for _ in range(max_steps):
        cfg = gs.next_config(n_valid)
        if cfg is None:
            break
        calls.append(cfg)
        span = f(cfg)
        if math.isfinite(span):
            n_valid += 1
        gs.observe(cfg, span)
    return calls


def drive_status(gs, f, start, max_steps=500):
    """Run the guided search against f(cfg) -> (span, ledger status)."""
    span, st = f(start)
    gs.observe(start, span, status=st)
    n_valid = 1
    for _ in range(max_steps):
        cfg = gs.next_config(n_valid)
        if cfg is None:
            break
        span, st = f(cfg)
        n_valid += math.isfinite(span)
        gs.observe(cfg, span, status=st)
