# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Python builtins (``range``, ``len``, ``min``, ...) evaluated on abstract values."""

from __future__ import annotations

from .values import Sym, Ten, UNK, isnum


def _bi_range(it, a, kw, n):
    """``range`` of known ints."""
    if all(isinstance(x, int) and not isinstance(x, bool) for x in a) and a:
        return range(*a)
    return UNK


def _bi_len(it, a, kw, n):
    """``len`` of a known container."""
    if a and isinstance(a[0], (list, tuple, dict, str, range)):
        return len(a[0])
    return UNK


def _bi_min(it, a, kw, n):
    """``min`` of known numbers."""
    xs = a[0] if len(a) == 1 and isinstance(a[0], (list, tuple)) else a
    if xs and all(isnum(x) for x in xs):
        return min(xs)
    return UNK


def _bi_max(it, a, kw, n):
    """``max`` of known numbers."""
    xs = a[0] if len(a) == 1 and isinstance(a[0], (list, tuple)) else a
    if xs and all(isnum(x) for x in xs):
        return max(xs)
    return UNK


def _bi_int(it, a, kw, n):
    """``int`` of a known number."""
    if a and isnum(a[0]):
        return int(a[0])
    return UNK


def _bi_float(it, a, kw, n):
    """``float`` of a known number."""
    if a and isnum(a[0]):
        return float(a[0])
    return UNK


def _bi_list(it, a, kw, n):
    """``list`` of a known sequence."""
    if not a:
        return []
    if isinstance(a[0], (list, tuple, range)):
        return list(a[0])
    return UNK


def _bi_tuple(it, a, kw, n):
    """``tuple`` of a known sequence."""
    if not a:
        return ()
    if isinstance(a[0], (list, tuple, range)):
        return tuple(a[0])
    return UNK


def _bi_abs(it, a, kw, n):
    """``abs`` of a known number."""
    return abs(a[0]) if a and isnum(a[0]) else UNK


def _bi_sum(it, a, kw, n):
    """``sum`` of a list of known numbers."""
    if a and isinstance(a[0], (list, tuple)) and all(isnum(x) for x in a[0]):
        return sum(a[0])
    return UNK


def _bi_enumerate(it, a, kw, n):
    """``enumerate`` of a known list, as a list of pairs."""
    if a and isinstance(a[0], (list, tuple)):
        return list(enumerate(a[0]))
    return UNK


def _bi_zip(it, a, kw, n):
    """``zip`` of known sequences, as a list."""
    if a and all(isinstance(x, (list, tuple)) for x in a):
        return list(zip(*a))
    return UNK


def _bi_isinstance(it, a, kw, n):
    """``isinstance`` is unknown."""
    return UNK


def _bi_bool(it, a, kw, n):
    """``bool`` of a concrete value."""
    if a and not isinstance(a[0], (Sym, Ten)):
        return bool(a[0])
    return UNK


def _bi_round(it, a, kw, n):
    """``round`` of a known number."""
    return round(a[0]) if a and isnum(a[0]) else UNK


def _bi_ceil_div(it, a, kw, n):
    """``ceil_div`` is unknown."""
    return UNK


def _bi_reversed(it, a, kw, n):
    """``reversed`` of a known sequence, as a list."""
    if a and isinstance(a[0], (list, tuple)):
        return list(reversed(a[0]))
    return UNK


def _bi_sorted(it, a, kw, n):
    """``sorted`` of a list of known numbers."""
    if a and isinstance(a[0], (list, tuple)) and all(isnum(x) for x in a[0]):
        return sorted(a[0])
    return UNK


def _bi_print(it, a, kw, n):
    """``print`` has no effect."""
    return None


def _bi_getattr(it, a, kw, n):
    """``getattr`` is unknown."""
    return UNK


def _add_pair(d, x):
    """Store the (key, value) pair ``x`` in ``d`` (unhashable keys and non-pairs are skipped)."""
    if isinstance(x, (list, tuple)) and len(x) == 2:
        try:
            d[x[0]] = x[1]
        except TypeError:
            pass


def _bi_dict(it, a, kw, n):
    """``dict`` from a mapping, pairs and keywords."""
    d = {}
    if a and isinstance(a[0], dict):
        d.update(a[0])
    elif a and isinstance(a[0], (list, tuple)):
        for x in a[0]:
            _add_pair(d, x)
    d.update(kw)
    return d


BUILTIN_NAMES = {
    'range': _bi_range,
    'len': _bi_len,
    'min': _bi_min,
    'max': _bi_max,
    'int': _bi_int,
    'float': _bi_float,
    'list': _bi_list,
    'tuple': _bi_tuple,
    'abs': _bi_abs,
    'sum': _bi_sum,
    'enumerate': _bi_enumerate,
    'zip': _bi_zip,
    'isinstance': _bi_isinstance,
    'bool': _bi_bool,
    'round': _bi_round,
    'reversed': _bi_reversed,
    'sorted': _bi_sorted,
    'print': _bi_print,
    'getattr': _bi_getattr,
    'dict': _bi_dict,
    'True': True,
    'False': False,
    'None': None,
}
