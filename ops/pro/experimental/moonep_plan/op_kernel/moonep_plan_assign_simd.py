# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify
# it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file
# except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF
# ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
# FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text
# of the License.
"""Project routes for E=16 and relocate slow tokens in stable order."""

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

from moonep_plan_stages import _locate_slot

I32 = pl.DT_INT32
F32 = pl.DT_FP32
U32 = pl.DT_UINT32


@pl.vector_function
def _assign_projection(top, fixed, out, slow, count, valid_count):
    full_i = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=I32)
    full_f = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    ones = vf.full(pl.const(1.0, F32), dtype=F32)
    zeros = vf.full(pl.const(0.0, F32), dtype=F32)
    zero_values = vf.full(pl.const(0, I32), dtype=I32)
    accum = vf.full(pl.const(0.0, F32), dtype=F32)
    areg = vf.unalign_reg_for_store()
    vf.clear_spr()
    for base in pl.range(0, 256, 64):
        remaining = pl.min(pl.max(valid_count - base, 0), 64)
        active = vf.update_mask(remaining, dtype=I32)
        indices = vf.load_align(top, [0, base])
        gather_indices = vf.bit_cast(indices, dtype=U32)
        values = vf.gather(fixed, gather_indices, active)
        vf.store_align(out, values, active, [0, base])
        safe_values = vf.select(values, zero_values, active)
        is_slow = vf.lt(safe_values, pl.const(0, I32), full_i)
        positions = vf.arange(base, dtype=I32)
        packed = vf.squeeze(
            positions, is_slow, gather_mode=pl.SqueezeMode.STORE_REG
        )
        vf.squeeze_store_unalign(slow, packed, areg)
        selected = vf.select(ones, zeros, is_slow)
        accum = vf.add(accum, selected, full_f)
    vf.squeeze_store_unalign_post(slow, areg)
    total = vf.reduce_sum(accum, full_f)
    total_i = vf.astype(total, full_f, dtype=I32)
    count_mask = vf.update_mask(8, dtype=I32)
    vf.store_align(count, total_i, count_mask, [0, 0])


def _init_compact_row(pcnt, dpre, scratch, e, chunk):
    a = pl.simt.cast(dpre[e], pl.DT_INT64)
    b = pl.simt.cast(pcnt[e, chunk], pl.DT_INT64)
    scratch[e, 0] = pl.simt.cast(a + b, pl.DT_INT32)
    scratch[e, 1] = 0
    scratch[e, 2] = -1


@pl.vector_function(mode="simt", max_threads=1)
def _compact_init(fixed, pcnt, dpre, scratch, chunk, valid_count):
    if valid_count <= 0:
        return
    e_count = pcnt.shape[0]
    for e in pl.range(e_count):
        if fixed[0, e] < 0:
            _init_compact_row(pcnt, dpre, scratch, e, chunk)


def _relocate_one(top, values, scratch, ord_rank, ord_end, jrep, i):
    e = pl.simt.cast(top[0, i], pl.DT_INT64)
    ranks = jrep.shape[0]
    epn = ord_rank.shape[0] // ranks
    pos = pl.simt.cast(scratch[e, 0], pl.DT_INT64)
    if pos >= scratch[e, 1]:
        end, vid = _locate_slot(ord_rank, ord_end, jrep, e, pos, epn, ranks)
        scratch[e, 1] = end
        scratch[e, 2] = pl.simt.cast(vid, pl.DT_INT32)
    values[0, i] = scratch[e, 2]
    scratch[e, 0] = pl.simt.cast(pos + 1, pl.DT_INT32)


@pl.vector_function(mode="simt", max_threads=1)
def _compact_apply(
    top, values, slow, count, ord_rank, ord_end, jrep, scratch, valid_count
):
    if valid_count > 0:
        for j in pl.range(pl.simt.cast(count[0, 0], pl.DT_INT64)):
            i = pl.simt.cast(slow[0, j], pl.DT_INT64)
            _relocate_one(top, values, scratch, ord_rank, ord_end, jrep, i)
    pl.simt.threadfence()
