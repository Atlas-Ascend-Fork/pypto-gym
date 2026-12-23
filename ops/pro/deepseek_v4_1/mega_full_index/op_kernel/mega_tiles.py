# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared tile declarations preserving memory, layout and synchronization ownership."""

import pypto_pro.language as pl


def make_plain_group(shape, dtype, memory, addrs, mutex_ids):
    """Declare a tracked group using the default element layout."""
    return pl.make_tile_group(
        type=pl.TileType(shape=shape, dtype=dtype, target_memory=memory),
        addrs=addrs,
        mutex_ids=mutex_ids,
    )


def make_vector_group(shape, dtype, addrs, mutex_ids):
    """Declare a tracked vector group."""
    return make_plain_group(shape, dtype, pl.MemorySpace.Vec, addrs, mutex_ids)


def make_layout_group(shape, dtype, memory, layout, addrs, mutex_ids):
    """Declare a compact group with an explicit physical layout."""
    return pl.make_tile_group(
        type=pl.TileType(shape=shape, dtype=dtype, target_memory=memory, layout=layout),
        addrs=addrs,
        mutex_ids=mutex_ids,
    )


def make_valid_group(shape, dtype, memory, layout, valid_shape, addrs, mutex_ids):
    """Declare a group with explicit dynamic validity bounds."""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=shape,
            dtype=dtype,
            target_memory=memory,
            layout=layout,
            valid_shape=valid_shape,
        ),
        addrs=addrs,
        mutex_ids=mutex_ids,
    )


def make_untracked_group(shape, dtype, memory, layout, addrs, depth):
    """Declare an untracked group whose synchronization is owned by the caller."""
    return pl.make_tile_group(
        type=pl.TileType(shape=shape, dtype=dtype, target_memory=memory, layout=layout),
        addrs=addrs,
        mutex_ids=None,
        depth=depth,
    )
