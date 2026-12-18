# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared on-chip tile layouts for projection, scoring and selection."""

import pypto_pro.language as pl


def _ub_bf16_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(shape=[rows, columns], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec),
        addrs=addresses, depth=depth, mutex_ids="auto",
    )


def _ub_uint8_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(shape=[rows, columns], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec),
        addrs=addresses, depth=depth, mutex_ids="auto",
    )


def _ub_int32_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(shape=[rows, columns], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec),
        addrs=addresses, depth=depth, mutex_ids="auto",
    )


def _ub_uint32_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(shape=[rows, columns], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec),
        addrs=addresses, depth=depth, mutex_ids="auto",
    )


def _ub_uint16_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(shape=[rows, columns], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec),
        addrs=addresses, depth=depth, mutex_ids="auto",
    )


def _l1_fp8_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l1_scale_zz_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.ZZ, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l1_scale_nn_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.Mat, layout=pl.NN, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l0a_fp8_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Left, layout=pl.NZ, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l0b_fp8_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP8E4M3FN, target_memory=pl.MemorySpace.Right, layout=pl.ZN, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l0a_scale_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleLeft, layout=pl.ZZ, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l0b_scale_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP8E8M0, target_memory=pl.MemorySpace.ScaleRight, layout=pl.NN, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _acc_fp32_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc, layout=pl.NZ, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l1_fp4_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Mat, layout=pl.NZ, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l0a_fp4_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Left, layout=pl.NZ, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )


def _l0b_fp4_tiles(rows, columns, addresses, depth):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, columns], dtype=pl.DT_FP4E2M1, target_memory=pl.MemorySpace.Right, layout=pl.ZN, compact=1
        ),
        addrs=addresses,
        depth=depth,
        mutex_ids="auto",
    )
