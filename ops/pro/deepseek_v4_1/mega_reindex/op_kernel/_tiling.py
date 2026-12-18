# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Specialization fields for the request, pair and short-context kernels."""

from typing import TYPE_CHECKING, Literal

from pypto_pro.runtime.tilingkey import TilingKeyField

# The JIT binds each field by name when it specializes the kernel and its inline helpers.
if TYPE_CHECKING:
    CachePA: Literal[0, 1]
    GroupScore: Literal[0, 1]
    PairUnion: Literal[0, 1]
    ProjectionRows: Literal[16, 96]
    RequestCores: Literal[28, 32]
    SharedCache: Literal[0, 1]
    ShortKV: Literal[0, 1]
    UnionCacheMode: Literal[0, 1, 2]


class _ReindexTiling:
    UnionCacheMode = TilingKeyField(bits=2, values=[0, 1, 2])
    PairUnion = TilingKeyField(bits=1, values=[0, 1])
    ProjectionRows = TilingKeyField(bits=1, values=[16, 96])
    GroupScore = TilingKeyField(bits=1, values=[0, 1])
    SharedCache = TilingKeyField(bits=1, values=[0, 1])
    CachePA = TilingKeyField(bits=1, values=[0, 1])
    ShortKV = TilingKeyField(bits=1, values=[0, 1])
    RequestCores = TilingKeyField(bits=1, values=[28, 32])
