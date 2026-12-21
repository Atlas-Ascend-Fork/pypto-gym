# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Broadcast and matmul shape helpers and slice sentinels."""

from __future__ import annotations

import logging
import ast


class _SliceUnknown(object):
    """A slice whose bounds are partly unknown."""
    def __init__(self, lo, hi, lo_bad, hi_bad):
        """Keep the bounds and which of them are unknown."""
        self.lo, self.hi, self.lo_bad, self.hi_bad = lo, hi, lo_bad, hi_bad


_BADSL = object()


_MISSING = object()


def bshape(a, b):
    """Broadcast shape of two shapes (None when unknown or incompatible)."""
    if a is None or b is None:
        return None
    r = max(len(a), len(b))
    a = [1] * (r - len(a)) + list(a)
    b = [1] * (r - len(b)) + list(b)
    o = []
    for x, y in zip(a, b):
        if x is None or y is None:
            o.append(x if y == 1 else (y if x == 1 else None))
        elif x == y:
            o.append(x)
        elif y == 1:
            o.append(x)
        elif x == 1:
            o.append(y)
        else:
            return None
    return o


def matmul_shape(a, b):
    """Output shape of a matmul of two shapes (None when unknown)."""
    if a is None or b is None:
        return None
    if len(a) < 2 or len(b) < 2:
        return None
    batch = bshape(list(a[:-2]), list(b[:-2])) if (len(a) > 2 or len(b) > 2) else []
    if batch is None:
        return None
    return batch + [a[-2], b[-1]]


def _is_jit(node):
    """True when a decorator of the function mentions ``jit``."""
    for d in node.decorator_list:
        try:
            s = ast.dump(d)
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )
            continue
        if 'jit' in s:
            return True
    return False
