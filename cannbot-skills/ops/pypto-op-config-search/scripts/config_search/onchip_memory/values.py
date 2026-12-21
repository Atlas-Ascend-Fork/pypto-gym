# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Abstract values of the interpreter: symbols, tensors, events, dtype sizes and the loop context."""

from __future__ import annotations

import itertools


# PyPTO Cube matmuls accumulate FP32/INT32 in L0C before the output cast.
L0C_ELEMENT_BYTES = 4

BYTES = {
    'FP32': 4,
    'FP16': 2,
    'BF16': 2,
    'INT8': 1,
    'UINT8': 1,
    'INT16': 2,
    'UINT16': 2,
    'INT32': 4,
    'UINT32': 4,
    'INT64': 8,
    'UINT64': 8,
    'BOOL': 1,
    'FP8': 1,
    'HF8': 1,
    'FP8E4M3': 1,
    'FP8E5M2': 1,
    'INT4': 1,
}


TORCH_DT = {
    'float32': 'FP32',
    'float': 'FP32',
    'bfloat16': 'BF16',
    'float16': 'FP16',
    'half': 'FP16',
    'int32': 'INT32',
    'int': 'INT32',
    'int8': 'INT8',
    'uint8': 'UINT8',
    'int16': 'INT16',
    'int64': 'INT64',
    'long': 'INT64',
    'bool': 'BOOL',
    'float64': 'FP64',
}


class Sym(object):
    """Unknown scalar."""

    def __repr__(self):
        """Printed as UNK."""
        return 'UNK'


UNK = Sym()


class Dtype(str):
    """A dtype name such as ``FP32``."""
    pass


class Marker(object):
    """A named marker value (DYNAMIC / STATIC)."""
    def __init__(self, n):
        """Name the marker."""
        self.n = n

    def __repr__(self):
        """The marker name."""
        return self.n


DYN = Marker('DYNAMIC')


STAT = Marker('STATIC')


_ids = itertools.count(1)


CTX = [()]  # dynamic stack of enclosing pypto.loop bodies (graph-level scope of a tensor/event)


class Ten(object):
    """An abstract tensor: shape, dtype, memory space, parent view and producing/consuming events."""
    def __init__(self, shape, dtype, mem='ub', parent=None, host=False, line=0):
        """Create a tensor with a fresh id in the current loop context."""
        self.shape = shape  # list[int|None] or None
        self.dtype = dtype  # 'FP32' ... or None
        self.mem = mem  # 'gm' | 'ub'
        self.parent = parent
        self.host = host
        self.id = next(_ids)
        self.cons = []  # events that consume this tensor directly
        self.prod = None  # producing event
        self.line = line
        self.ctx = CTX[0]

    def __repr__(self):
        """Short description with id, shape and dtype."""
        return 'Ten#%d%s:%s' % (self.id, self.shape, self.dtype)


class Mod(object):
    """A module-like value identified by its dotted path."""
    def __init__(self, path):
        """Keep the dotted path."""
        self.path = path


class Fn(object):
    """A user function with its defining environment."""
    def __init__(self, node, glob):
        """Keep the function node and the environment it closes over."""
        self.node = node
        self.glob = glob


class Event(object):
    """One recorded kernel operation with its tensors, tiles and attributes."""
    __slots__ = ('kind', 'op', 'line', 'ins', 'outs', 'vt', 'cube', 'certain', 'attrs', 'idx', 'wrapped', 'ctx')

    def __init__(self, kind, op, line, ins, outs, vt, cube, certain, attrs):
        """Keep the fields of the event."""
        self.kind = kind
        self.op = op
        self.line = line
        self.ins = ins
        self.outs = outs
        self.vt = vt
        self.cube = cube
        self.certain = certain
        self.attrs = attrs
        self.idx = 0


class _Return(Exception):
    """Control flow: a ``return`` carrying a value."""
    def __init__(self, v):
        """Keep the returned value."""
        self.v = v


class Stop(Exception):
    """Control flow: the step limit was reached."""
    pass


def dim(v):
    """``v`` as an int dim, or None when it is not a whole number."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == int(v):
        return int(v)
    return None


def isnum(v):
    """True for an int or float that is not a bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def prod(xs):
    """Product of ``xs``; None when any factor is unknown."""
    p = 1
    for x in xs:
        if x is None:
            return None
        p *= x
    return p
