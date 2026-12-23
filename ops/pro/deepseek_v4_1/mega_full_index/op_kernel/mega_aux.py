# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unpack combined MXFP4 key pages for the fused Full Index kernel."""

import pypto_pro.language as pl

try:
    from . import mega_tiles as tiles
except ImportError:
    import mega_tiles as tiles
make_vector_group = tiles.make_vector_group
U8 = pl.DT_UINT8


def run_unpack_phase(cache_ptr, key_ptr, scale_ptr, pages, cache_page_stride):
    cache3d = pl.make_tensor(
        cache_ptr, [pages, 16, 544], [cache_page_stride, 544, 1], dtype=U8
    )
    key2d = pl.make_tensor(key_ptr, [pages * 16, 512], [512, 1], dtype=U8)
    scale2d = pl.make_tensor(scale_ptr, [pages * 16, 32], [32, 1], dtype=U8)
    with pl.section_vector():
        aiv = pl.get_block_idx()
        aivs = pl.get_block_num() * pl.get_subblock_num()
        dg = make_vector_group([16, 512], U8, [0], [0])
        sg = make_vector_group([16, 32], U8, [8192], [1])
        for page in pl.range(aiv, pages, aivs):
            dt = dg.next()
            st = sg.next()
            pl.load(dt, cache3d, [page, 0, 0])
            pl.load(st, cache3d, [page, 0, 512])
            pl.store(key2d, dt, [page * 16, 0])
            pl.store(scale2d, st, [page * 16, 0])
