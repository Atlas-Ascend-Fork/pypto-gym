# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Operator name tables: unary, binary and reduce ops and their compiler names."""

from __future__ import annotations

import ast


UNARY = {
    'exp',
    'sqrt',
    'rsqrt',
    'neg',
    'abs',
    'sigmoid',
    'relu',
    'silu',
    'log',
    'ln',
    'reciprocal',
    'floor',
    'ceil',
    'round',
    'trunc',
    'gelu',
    'tanh',
    'square',
    'sign',
    'exp2',
    'log2',
    'erf',
    'sin',
    'cos',
    'tan',
    'sinh',
    'cosh',
    'asin',
    'acos',
    'atan',
    'expm1',
    'log1p',
    'rec',
    'logical_not',
    'bitwise_not',
    'isfinite',
    'sort',
    'cumsum',
    'clip',
    'softplus',
    'leaky_relu',
    'mish',
    'hardswish',
    'logsigmoid',
    'frac',
}


BINARY = {
    'add',
    'sub',
    'mul',
    'div',
    'maximum',
    'minimum',
    'pow',
    'fmod',
    'remainder',
    'floor_divide',
    'atan2',
    'bitwise_and',
    'bitwise_or',
    'bitwise_xor',
    'copysign',
    'hypot',
    'true_divide',
    'rsub',
    'eq',
    'ne',
    'gt',
    'ge',
    'lt',
    'le',
    'logical_and',
    'logical_or',
    'mod',
}


REDUCE = {
    'amax': 'MAX',
    'amin': 'MIN',
    'sum': 'SUM',
    'mean': 'SUM',
    'prod': 'PROD',
    'max': 'MAX',
    'min': 'MIN',
    'argmax': 'ARGMAX',
    'argmin': 'ARGMIN',
}


OPNAME = {
    ast.Add: 'add',
    ast.Sub: 'sub',
    ast.Mult: 'mul',
    ast.Div: 'div',
    ast.FloorDiv: 'floor_divide',
    ast.Mod: 'mod',
    ast.Pow: 'pow',
}
