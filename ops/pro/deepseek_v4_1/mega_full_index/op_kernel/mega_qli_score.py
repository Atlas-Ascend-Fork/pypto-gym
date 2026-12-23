# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""MXFP4 scoring, visibility masks and ordered head reduction."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

try:
    from . import mega_qli_config as qli_config_ops
    from . import mega_qli_selection as selection_ops
    from . import mega_qli_vector as selection_vf
    from . import mega_tiles as tile_helpers
except ImportError:
    import mega_qli_config as qli_config_ops
    import mega_qli_selection as selection_ops
    import mega_qli_vector as selection_vf
    import mega_tiles as tile_helpers
candidates_write_count = selection_vf.candidates_write_count
decode_visible = selection_ops.decode_visible
emit_candidate_range = selection_ops.emit_candidate_range
make_layout_group = tile_helpers.make_layout_group
make_vector_group = tile_helpers.make_vector_group
selection_collect_indices_gt_eq_vf = selection_vf.selection_collect_indices_gt_eq_vf
selection_emit_ordered = selection_vf.selection_emit_ordered
selection_find_high_bin_and_histograms_low = (
    selection_vf.selection_find_high_bin_and_histograms_low
)
selection_find_kth_vf = selection_vf.selection_find_kth_vf
selection_histograms_high_vf = selection_vf.selection_histograms_high_vf
selection_keys_from_scores = selection_vf.selection_keys_from_scores
selection_sorted_emit_vf = selection_vf.selection_sorted_emit_vf
streaming_selection_fill_padding = selection_vf.streaming_selection_fill_padding
vector_row_bounds = selection_vf.vector_row_bounds
BF = qli_config_ops.BF
E8 = qli_config_ops.E8
F32 = qli_config_ops.F32
F4 = qli_config_ops.F4
GENERIC_BACKWARD_IDS = qli_config_ops.GENERIC_BACKWARD_IDS
GENERIC_FORWARD_IDS = qli_config_ops.GENERIC_FORWARD_IDS
GENERIC_HALF = qli_config_ops.GENERIC_HALF
GENERIC_MM = qli_config_ops.GENERIC_MM
GENERIC_SELECTION_BASE = qli_config_ops.GENERIC_SELECTION_BASE
GENERIC_VEC_N = qli_config_ops.GENERIC_VEC_N
GEN_ROWS_PER_AIV = qli_config_ops.GEN_ROWS_PER_AIV
I32 = qli_config_ops.I32
TILE_N = qli_config_ops.TILE_N
if TYPE_CHECKING:
    RETURN_VALUES = 0
    SELECT_WIDTH = 0


@pl.vector_function
def _generic_reduce_heads4(src, weight, dst, valid0, valid1, valid2, valid3):
    p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=BF)
    zero_bits = vf.full(0, p16, dtype=pl.DT_UINT16)
    zero = vf.bit_cast(zero_bits, dtype=BF)
    inf_bits = vf.full(65408, p16, dtype=pl.DT_UINT16)
    neginf = vf.bit_cast(inf_bits, dtype=BF)
    for c in pl.range(GENERIC_VEC_N // 128):
        acc0 = vf.full(zero, p16)
        acc1 = vf.full(zero, p16)
        acc2 = vf.full(zero, p16)
        acc3 = vf.full(zero, p16)
        for h in pl.range(32):
            v0 = vf.max(vf.load_align(src, [0 * 32 + h, c * 128]), zero, p16)
            v1 = vf.max(vf.load_align(src, [1 * 32 + h, c * 128]), zero, p16)
            v2 = vf.max(vf.load_align(src, [2 * 32 + h, c * 128]), zero, p16)
            v3 = vf.max(vf.load_align(src, [3 * 32 + h, c * 128]), zero, p16)
            w0 = vf.load_align(weight, [0, h], dist=pl.LoadDist.BRC_B16)
            w1 = vf.load_align(weight, [1, h], dist=pl.LoadDist.BRC_B16)
            w2 = vf.load_align(weight, [2, h], dist=pl.LoadDist.BRC_B16)
            w3 = vf.load_align(weight, [3, h], dist=pl.LoadDist.BRC_B16)
            acc0 = vf.add(acc0, vf.mul(v0, w0, p16), p16)
            acc1 = vf.add(acc1, vf.mul(v1, w1, p16), p16)
            acc2 = vf.add(acc2, vf.mul(v2, w2, p16), p16)
            acc3 = vf.add(acc3, vf.mul(v3, w3, p16), p16)
        m0 = vf.update_mask(pl.max(0, pl.min(128, valid0 - c * 128)), dtype=BF)
        m1 = vf.update_mask(pl.max(0, pl.min(128, valid1 - c * 128)), dtype=BF)
        m2 = vf.update_mask(pl.max(0, pl.min(128, valid2 - c * 128)), dtype=BF)
        m3 = vf.update_mask(pl.max(0, pl.min(128, valid3 - c * 128)), dtype=BF)
        vf.store_align(dst, vf.select(acc0, neginf, m0), p16, [0, c * 128])
        vf.store_align(dst, vf.select(acc1, neginf, m1), p16, [1, c * 128])
        vf.store_align(dst, vf.select(acc2, neginf, m2), p16, [2, c * 128])
        vf.store_align(dst, vf.select(acc3, neginf, m3), p16, [3, c * 128])


def _stage_query_panel(t, groups, pos, q, qs):
    """Stage the 32-head query panel and its scales once per query group."""
    qg, qsg = groups
    qbase, qvalid = pos
    qt = qg.current()
    qst = qsg.current()
    if t == 0:
        pl.set_validshape(qt, [qvalid * 32, 128])
        pl.set_validshape(qst, [qvalid * 32, 4])
        pl.load(qt, q, [qbase * 32, 0])
        pl.load(qst, qs, [qbase * 32, 0, 0])
    return pl.make_tuple(qt=qt, qst=qst)


def _generic_cube_step(data, config):
    stage_record_20 = _stage_query_panel(
        data.t, (data.qg, config.qsg), (data.qbase, data.qvalid), data.q, data.qs
    )
    kt = config.kg.next()
    kst = config.ksg.next()
    active = pl.min(TILE_N, pl.max(0, data.kl - data.kbase))
    pl.set_validshape(kt, [128, active])
    pl.set_validshape(kst, [4, active])
    physical = data.kstart + data.kbase
    physical_s = data.kstart + data.kbase
    if config.flags & 1:
        page = 0
        within_page = 0
        if config.flags & 64:
            page = data.kbase // TILE_N
            within_page = data.kbase % TILE_N
        else:
            page = data.kbase // config.page_size
            within_page = data.kbase % config.page_size
        if config.flags & 2:
            page = pl.getval(data.table, data.b * data.table.shape[1] + page)
        physical = page * config.k_page_stride + within_page
        physical_s = page * config.ks_page_stride + within_page
    vt = config.vg.next()
    if active > 0:
        pl.load(kt, data.k, [physical, 0], order=[1, 0])
        pl.load(kst, data.ks, [physical_s, 0, 0], order=[1, 0])
        ct = config.cg.next()
        a = config.la.next()
        a_scale = config.sa.next()
        b_tile = config.lb.next()
        b_scale = config.sb.next()
        pl.move(a, stage_record_20.qt)
        pl.move(a_scale, stage_record_20.qst)
        pl.move(b_tile, kt)
        pl.move(b_scale, kst)
        pl.matmul_mx(ct, a, b_tile, a_scale, b_scale)
        pl.set_validshape(vt, [GENERIC_HALF, TILE_N])
        pl.move(vt, ct, [0, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec0)
        pl.move(
            vt, ct, [GENERIC_HALF, 0], acc_to_vec_mode=pl.AccToVecMode.SingleModeVec1
        )


@pl.vector_function
def _generic_fill_invalid(tile):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    bits = vf.full(65408, mask, dtype=pl.DT_UINT16)
    values = vf.bit_cast(bits, dtype=BF)
    vf.store_align(tile, values, mask, [0, 0])
    vf.store_align(tile, values, mask, [1, 0])
    vf.store_align(tile, values, mask, [2, 0])
    vf.store_align(tile, values, mask, [3, 0])


def _generic_vector_step(weights, scores, groups, span):
    wg, wbg, og, vg = groups
    t, qbase, qvalid, kbase, kl, vis0, vis1, vis2, vis3 = span
    vt = vg.next()
    wt = wg.current()
    wbt = wbg.current()
    sub = pl.get_subblock_idx()
    nr = pl.max(0, pl.min(GEN_ROWS_PER_AIV, qvalid - sub * GEN_ROWS_PER_AIV))
    if t == 0:
        pl.set_validshape(wt, [nr, 32])
        if qvalid > sub * GEN_ROWS_PER_AIV:
            pl.load(wt, weights, [qbase + sub * GEN_ROWS_PER_AIV, 0])
        _paged_convert_weights(wt, wbt, nr * 32)
    ot = og.next()
    if kbase < kl:
        _generic_reduce_heads4(
            vt,
            wbt,
            ot,
            pl.max(0, pl.min(TILE_N, vis0 - kbase)),
            pl.max(0, pl.min(TILE_N, vis1 - kbase)),
            pl.max(0, pl.min(TILE_N, vis2 - kbase)),
            pl.max(0, pl.min(TILE_N, vis3 - kbase)),
        )
    else:
        _generic_fill_invalid(ot)
    if nr > 0:
        pl.set_validshape(ot, [nr, pl.min(TILE_N, scores.shape[1] - kbase)])
        pl.store(scores, ot, [qbase + sub * GEN_ROWS_PER_AIV, kbase])


def _qli_score_step_16(state):
    """Execute the step phase in its original operation order."""
    kb = state.key_begin + state.t * TILE_N
    with pl.section_cube():
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=GENERIC_BACKWARD_IDS[state.sync_id % 2]
        )
        _generic_cube_step(
            pl.make_tuple(
                t=state.t,
                qbase=state.qbase,
                qvalid=state.qvalid,
                b=state.b,
                kbase=kb,
                kl=state.kl,
                kstart=state.kstart,
                q=state.data.q,
                k=state.key_view,
                qs=state.data.qs,
                ks=state.scale_view,
                table=state.data.table,
                qg=state.qg,
            ),
            pl.make_tuple(
                kg=state.kg,
                qsg=state.qsg,
                ksg=state.ksg,
                la=state.la,
                lb=state.lb,
                sa=state.sa,
                sb=state.sb,
                cg=state.cg,
                vg=state.vg,
                k_page_stride=state.config.k_page_stride,
                ks_page_stride=state.config.ks_page_stride,
                flags=state.config.flags,
                page_size=state.config.page_size,
            ),
        )
        pl.system.set_cross_core(
            pipe=pl.PipeType.FIX, event_id=GENERIC_FORWARD_IDS[state.sync_id % 2]
        )
    return kb


def _qli_score_step_17(qbase, qvalid):
    """Execute the step phase in its original operation order."""
    sub_v = pl.get_subblock_idx()
    qrow0 = qbase + sub_v * GEN_ROWS_PER_AIV
    qrow1 = qrow0 + 1
    qrow2 = qrow0 + 2
    qrow3 = qrow0 + 3
    nrv = pl.max(0, pl.min(GEN_ROWS_PER_AIV, qvalid - sub_v * GEN_ROWS_PER_AIV))
    return pl.make_tuple(nrv=nrv, qrow0=qrow0, qrow1=qrow1, qrow2=qrow2, qrow3=qrow3)


def _qli_score_step_18(active_q, b, kl, qbase, qvalid, seq_rows):
    """Execute the step phase in its original operation order."""
    stage_record_21 = _qli_score_step_17(qbase, qvalid)
    vis0 = 0
    vis1 = 0
    vis2 = 0
    vis3 = 0
    if stage_record_21.nrv > 0:
        vis0 = decode_visible(stage_record_21.qrow0 - b * seq_rows, active_q, kl)
    if stage_record_21.nrv > 1:
        vis1 = decode_visible(stage_record_21.qrow1 - b * seq_rows, active_q, kl)
    if stage_record_21.nrv > 2:
        vis2 = decode_visible(stage_record_21.qrow2 - b * seq_rows, active_q, kl)
    if stage_record_21.nrv > 3:
        vis3 = decode_visible(stage_record_21.qrow3 - b * seq_rows, active_q, kl)
    return pl.make_tuple(vis0=vis0, vis1=vis1, vis2=vis2, vis3=vis3)


def _phase_phase_qli_score_step_19_step_5_19_19(
    data, key_begin, max_k, og, qbase, qvalid, tiles
):
    """Execute a bounded phase without changing operation order."""
    with pl.section_vector():
        sub = pl.get_subblock_idx()
        nr = pl.max(0, pl.min(GEN_ROWS_PER_AIV, qvalid - sub * GEN_ROWS_PER_AIV))
        for t in pl.range(tiles):
            kb = key_begin + t * TILE_N
            ot = og.next()
            _generic_fill_invalid(ot)
            if nr > 0:
                pl.set_validshape(ot, [nr, pl.min(TILE_N, max_k - kb)])
                pl.store(data.scores, ot, [qbase + sub * GEN_ROWS_PER_AIV, kb])


def _phase_qli_score_step_19_step_5_19(
    data, key_begin, max_k, og, qbase, qvalid, tiles
):
    """Execute a bounded phase without changing operation order."""
    _phase_phase_qli_score_step_19_step_5_19_19(
        data, key_begin, max_k, og, qbase, qvalid, tiles
    )


def _qli_score_step_19_step_5(data, key_begin, max_k, og, qbase, qvalid, tiles):
    """Execute the step phase in its original operation order."""
    _phase_qli_score_step_19_step_5_19(data, key_begin, max_k, og, qbase, qvalid, tiles)


def _qli_score_step_19(data, key_begin, max_k, og, qbase, qvalid, tiles):
    """Execute the step phase in its original operation order."""
    _qli_score_step_19_step_5(data, key_begin, max_k, og, qbase, qvalid, tiles)


def _qli_score_step_20(config, data, item, max_k, rows):
    """Execute the step phase in its original operation order."""
    record = (
        1 + 3 * rows + 2 * config.vector_workers + 2 * pl.get_block_num() + 8 * item
    )
    b = pl.getval(data.plan, record + 5)
    qbase = pl.getval(data.plan, record)
    qvalid = pl.getval(data.plan, record + 1)
    kl = pl.max(0, pl.min(max_k, pl.getval(data.used_k, b)))
    return pl.make_tuple(b=b, kl=kl, qbase=qbase, qvalid=qvalid, record=record)


def _qli_score_step_21(b, data, record, seq_rows):
    """Execute the step phase in its original operation order."""
    active_q = pl.max(0, pl.min(seq_rows, pl.getval(data.used_q, b)))
    kstart = pl.getval(data.plan, record + 3)
    key_begin = pl.getval(data.plan, record + 6)
    tiles = pl.getval(data.plan, record + 7)
    return pl.make_tuple(
        active_q=active_q, key_begin=key_begin, kstart=kstart, tiles=tiles
    )


def _qli_score_step_22(sbuf, sh, sk, sl, ss):
    """Execute the step phase in its original operation order."""
    src = ss.current()
    keys = sk.current()
    high = sh.current()
    low = sl.current()
    buf = sbuf.current()
    return pl.make_tuple(buf=buf, high=high, keys=keys, low=low, src=src)


def _qli_score_step_23(si, sn, so, st, sx):
    """Execute the step phase in its original operation order."""
    index = si.current()
    nth = sn.current()
    threshold = st.current()
    selected = sx.current()
    oi = so.current()
    return pl.make_tuple(
        index=index, nth=nth, oi=oi, selected=selected, threshold=threshold
    )


def _qli_score_step_24(config, data, max_k, row, seq_rows, src, sv):
    """Execute the step phase in its original operation order."""
    ov = sv.current()
    pl.set_validshape(src, [1, max_k])
    pl.load(src, data.scores, [row, 0])
    offset = 0
    if config.flags & 4:
        offset = pl.getval(data.offsets, row)
    batch = row // seq_rows
    actual = pl.max(0, pl.min(max_k, pl.getval(data.used_k, batch)))
    active = pl.max(0, pl.min(seq_rows, pl.getval(data.used_q, batch)))
    visible_row = decode_visible(row % seq_rows, active, actual)
    return pl.make_tuple(offset=offset, ov=ov, visible_row=visible_row)


def _qli_score_step_25_step_6(state):
    """Execute the step phase in its original operation order."""
    if state.visible_row == 0:
        streaming_selection_fill_padding(state.oi, state.ov, state.topk)
    elif state.visible_row <= state.topk:
        selection_emit_ordered(
            state.src,
            state.oi,
            state.ov,
            state.topk,
            state.visible_row,
            state.offset,
            RETURN_VALUES,
        )
    else:
        selection_keys_from_scores(state.src, state.keys, SELECT_WIDTH, state.max_k)
        selection_histograms_high_vf(state.high, state.keys, SELECT_WIDTH // 256, 0)
        selection_find_high_bin_and_histograms_low(
            state.low,
            state.index,
            state.high,
            state.keys,
            state.nth,
            SELECT_WIDTH - pl.min(state.topk, state.max_k) + 1,
            SELECT_WIDTH // 256,
            0,
        )
        selection_find_kth_vf(state.threshold, state.low, state.index, state.nth)
        selection_collect_indices_gt_eq_vf(
            state.selected, state.keys, state.threshold, SELECT_WIDTH // 128, 0
        )
        selection_sorted_emit_vf(
            state.selected,
            state.src,
            state.keys,
            state.oi,
            state.ov,
            state.topk,
            pl.min(state.topk, state.max_k),
            state.offset,
            RETURN_VALUES,
            state.visible_row,
        )


def _qli_score_step_25(state):
    """Execute the step phase in its original operation order."""
    _qli_score_step_25_step_6(state)


def _qli_score_step_26(config, data):
    """Execute the step phase in its original operation order."""
    topk = config.final_idx.shape[2]
    output_width = 8192
    selection_capacity = max(256, SELECT_WIDTH)
    rows = data.scores.shape[0]
    max_k = data.scores.shape[1]
    seq_rows = rows // data.batches
    key_view = pl.make_tensor(data.k, [data.k.shape[0], 128], [config.k_stride * 2, 1])
    scale_view = pl.make_tensor(
        data.ks, [data.ks.shape[0], 2, 2], [config.ks_stride, 2, 1]
    )
    qg = make_layout_group([GENERIC_MM, 128], F4, pl.MemorySpace.Mat, pl.NZ, [0], [0])
    qg_bytes = GENERIC_MM * 64
    return pl.make_tuple(
        qg_bytes=qg_bytes,
        key_view=key_view,
        max_k=max_k,
        output_width=output_width,
        qg=qg,
        rows=rows,
        scale_view=scale_view,
        selection_capacity=selection_capacity,
        seq_rows=seq_rows,
        topk=topk,
    )


def _qli_score_step_29(config, data):
    """Execute the step phase in its original operation order."""
    projected_record_3 = _qli_score_step_26(config, data)
    phase_26 = projected_record_3
    _kg_bytes = 64 * TILE_N
    _qsg_addr = projected_record_3.qg_bytes + 2 * _kg_bytes
    ksg_addr = _qsg_addr + GENERIC_MM * 4
    kg = make_layout_group(
        [128, TILE_N],
        F4,
        pl.MemorySpace.Mat,
        pl.ZN,
        [projected_record_3.qg_bytes, projected_record_3.qg_bytes + _kg_bytes],
        [1, 2],
    )
    qsg = make_layout_group(
        [GENERIC_MM, 4], E8, pl.MemorySpace.Mat, pl.ZZ, [_qsg_addr], [3]
    )
    return pl.make_tuple(
        ksg_addr=ksg_addr,
        qg_bytes=projected_record_3.qg_bytes,
        key_view=projected_record_3.key_view,
        kg=kg,
        max_k=projected_record_3.max_k,
        output_width=phase_26.output_width,
        qg=phase_26.qg,
        qsg=qsg,
        rows=phase_26.rows,
        scale_view=phase_26.scale_view,
        selection_capacity=phase_26.selection_capacity,
        seq_rows=phase_26.seq_rows,
        topk=phase_26.topk,
    )


def _phase_qli_score_step_33_20(config, data):
    """Execute a bounded phase without changing operation order."""
    projected_record_5 = _qli_score_step_29(config, data)
    phase_29 = projected_record_5
    projected_record_1 = make_layout_group(
        [4, TILE_N],
        E8,
        pl.MemorySpace.Mat,
        pl.NN,
        [projected_record_5.ksg_addr, projected_record_5.ksg_addr + 4 * TILE_N],
        [4, 5],
    )
    projected_record_6 = pl.make_tuple(
        ksg=projected_record_1,
        max_k=phase_29.max_k,
        output_width=phase_29.output_width,
        qg=phase_29.qg,
        qsg=phase_29.qsg,
        rows=phase_29.rows,
        scale_view=phase_29.scale_view,
        selection_capacity=phase_29.selection_capacity,
        seq_rows=phase_29.seq_rows,
        topk=phase_29.topk,
    )
    phase_31 = projected_record_6
    la = make_layout_group(
        [GENERIC_MM, 128],
        F4,
        pl.MemorySpace.Left,
        pl.NZ,
        [0, projected_record_5.qg_bytes],
        [6, 7],
    )
    return pl.make_tuple(
        la=la,
        phase_29=phase_29,
        phase_31=phase_31,
        projected_record_1=projected_record_1,
        projected_record_5=projected_record_5,
    )


def _qli_score_step_33(config, data):
    """Execute the step phase in its original operation order."""
    native_result_20 = _phase_qli_score_step_33_20(config, data)
    return pl.make_tuple(
        key_view=native_result_20.projected_record_5.key_view,
        kg=native_result_20.projected_record_5.kg,
        ksg=native_result_20.projected_record_1,
        la=native_result_20.la,
        max_k=native_result_20.phase_29.max_k,
        output_width=native_result_20.phase_29.output_width,
        qg=native_result_20.phase_29.qg,
        qsg=native_result_20.phase_31.qsg,
        rows=native_result_20.phase_31.rows,
        scale_view=native_result_20.phase_31.scale_view,
        selection_capacity=native_result_20.phase_31.selection_capacity,
        seq_rows=native_result_20.phase_31.seq_rows,
        topk=native_result_20.phase_31.topk,
    )


def _qli_score_step_37(config, data):
    """Execute the step phase in its original operation order."""
    projected_record_8 = _qli_score_step_33(config, data)
    phase_33 = projected_record_8
    projected_record_2 = make_layout_group(
        [128, TILE_N], F4, pl.MemorySpace.Right, pl.ZN, [0, 64 * TILE_N], [8, 9]
    )
    projected_record_9 = pl.make_tuple(
        lb=projected_record_2,
        max_k=phase_33.max_k,
        output_width=phase_33.output_width,
        qg=phase_33.qg,
        qsg=phase_33.qsg,
        rows=phase_33.rows,
        scale_view=phase_33.scale_view,
        selection_capacity=phase_33.selection_capacity,
        seq_rows=phase_33.seq_rows,
        topk=phase_33.topk,
    )
    phase_35 = projected_record_9
    sa = make_layout_group(
        [GENERIC_MM, 4],
        E8,
        pl.MemorySpace.ScaleLeft,
        pl.ZZ,
        [0, GENERIC_MM * 4],
        [10, 11],
    )
    return pl.make_tuple(
        key_view=projected_record_8.key_view,
        kg=projected_record_8.kg,
        ksg=projected_record_8.ksg,
        la=projected_record_8.la,
        lb=projected_record_2,
        max_k=phase_33.max_k,
        output_width=phase_33.output_width,
        qg=phase_33.qg,
        qsg=phase_35.qsg,
        rows=phase_35.rows,
        sa=sa,
        scale_view=phase_35.scale_view,
        selection_capacity=phase_35.selection_capacity,
        seq_rows=phase_35.seq_rows,
        topk=phase_35.topk,
    )


def _phase_qli_score_step_42_21(phase_37):
    """Execute a bounded phase without changing operation order."""
    projected_record_4 = make_layout_group(
        [4, TILE_N], E8, pl.MemorySpace.ScaleRight, pl.NN, [0, 4 * TILE_N], [12, 13]
    )
    projected_record_10 = pl.make_tuple(
        lb=phase_37.lb,
        max_k=phase_37.max_k,
        output_width=phase_37.output_width,
        qg=phase_37.qg,
        qsg=phase_37.qsg,
        rows=phase_37.rows,
        sa=phase_37.sa,
        sb=projected_record_4,
        scale_view=phase_37.scale_view,
        selection_capacity=phase_37.selection_capacity,
        seq_rows=phase_37.seq_rows,
        topk=phase_37.topk,
    )
    phase_40 = projected_record_10
    cg = pl.make_tile_group(
        type=pl.TileType(
            shape=[GENERIC_MM, TILE_N],
            dtype=F32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
            compact=1,
        ),
        addrs=[0, GENERIC_MM * TILE_N * 4],
        mutex_ids=[14, 15],
    )
    return pl.make_tuple(cg=cg, phase_40=phase_40)


def _qli_score_step_42(phase_37):
    """Execute the step phase in its original operation order."""
    native_result_21 = _phase_qli_score_step_42_21(phase_37)
    return pl.make_tuple(
        cg=native_result_21.cg,
        lb=phase_37.lb,
        max_k=phase_37.max_k,
        output_width=phase_37.output_width,
        qg=phase_37.qg,
        qsg=native_result_21.phase_40.qsg,
        rows=native_result_21.phase_40.rows,
        sa=native_result_21.phase_40.sa,
        sb=native_result_21.phase_40.sb,
        scale_view=native_result_21.phase_40.scale_view,
        selection_capacity=native_result_21.phase_40.selection_capacity,
        seq_rows=native_result_21.phase_40.seq_rows,
        topk=native_result_21.phase_40.topk,
    )


def _qli_score_step_46(phase_44):
    """Execute the step phase in its original operation order."""
    _vec_wg_addr = 4 * GENERIC_HALF * GENERIC_VEC_N
    vec_og_addr = _vec_wg_addr + GEN_ROWS_PER_AIV * 32 * 4
    vec_og_stride = GEN_ROWS_PER_AIV * GENERIC_VEC_N * 2
    wg = make_vector_group([GEN_ROWS_PER_AIV, 32], F32, [_vec_wg_addr], [2])
    return pl.make_tuple(
        vec_og_addr=vec_og_addr,
        vec_og_stride=vec_og_stride,
        sb=phase_44.sb,
        scale_view=phase_44.scale_view,
        selection_capacity=phase_44.selection_capacity,
        seq_rows=phase_44.seq_rows,
        topk=phase_44.topk,
        vg=phase_44.vg,
        wg=wg,
    )


def _phase_qli_score_step_48_22(phase_42):
    """Execute a bounded phase without changing operation order."""
    projected_record_5 = make_vector_group(
        [GENERIC_HALF, GENERIC_VEC_N], BF, [0, GENERIC_HALF * GENERIC_VEC_N * 2], [0, 1]
    )
    projected_record_12 = pl.make_tuple(
        qg=phase_42.qg,
        qsg=phase_42.qsg,
        rows=phase_42.rows,
        sa=phase_42.sa,
        sb=phase_42.sb,
        scale_view=phase_42.scale_view,
        selection_capacity=phase_42.selection_capacity,
        seq_rows=phase_42.seq_rows,
        topk=phase_42.topk,
        vg=projected_record_5,
    )
    phase_44 = projected_record_12
    projected_record_13 = _qli_score_step_46(phase_44)
    phase_46 = projected_record_13
    wbg = make_vector_group(
        [GEN_ROWS_PER_AIV, 32],
        BF,
        [projected_record_13.vec_og_addr + 2 * projected_record_13.vec_og_stride],
        [16],
    )
    og = make_vector_group(
        [GEN_ROWS_PER_AIV, GENERIC_VEC_N],
        BF,
        [
            projected_record_13.vec_og_addr,
            projected_record_13.vec_og_addr + projected_record_13.vec_og_stride,
        ],
        [3, 4],
    )
    return pl.make_tuple(
        og=og, phase_46=phase_46, projected_record_13=projected_record_13, wbg=wbg
    )


def _qli_score_step_48(phase_42):
    """Execute the step phase in its original operation order."""
    native_result_22 = _phase_qli_score_step_48_22(phase_42)
    return pl.make_tuple(
        og=native_result_22.og,
        qg=phase_42.qg,
        qsg=phase_42.qsg,
        rows=phase_42.rows,
        sa=phase_42.sa,
        sb=native_result_22.projected_record_13.sb,
        scale_view=native_result_22.phase_46.scale_view,
        selection_capacity=native_result_22.phase_46.selection_capacity,
        seq_rows=native_result_22.phase_46.seq_rows,
        topk=native_result_22.phase_46.topk,
        vg=native_result_22.phase_46.vg,
        wbg=native_result_22.wbg,
        wg=native_result_22.phase_46.wg,
    )


def _phase_qli_score_step_52_23(phase_42):
    """Execute a bounded phase without changing operation order."""
    projected_record_15 = _qli_score_step_48(phase_42)
    phase_48 = projected_record_15
    projected_record_6 = make_vector_group(
        [1, phase_48.selection_capacity], BF, [GENERIC_SELECTION_BASE], [5]
    )
    projected_record_16 = pl.make_tuple(
        sa=phase_48.sa,
        sb=phase_48.sb,
        scale_view=phase_48.scale_view,
        selection_capacity=phase_48.selection_capacity,
        seq_rows=phase_48.seq_rows,
        ss=projected_record_6,
        topk=phase_48.topk,
        vg=phase_48.vg,
        wbg=phase_48.wbg,
        wg=phase_48.wg,
    )
    phase_50 = projected_record_16
    sk = make_vector_group(
        [1, phase_48.selection_capacity],
        pl.DT_UINT16,
        [GENERIC_SELECTION_BASE + 2 * phase_48.selection_capacity],
        [6],
    )
    sh = make_vector_group(
        [1, 256],
        pl.DT_UINT32,
        [GENERIC_SELECTION_BASE + 4 * phase_48.selection_capacity],
        [7],
    )
    return pl.make_tuple(
        phase_48=phase_48,
        phase_50=phase_50,
        projected_record_15=projected_record_15,
        sh=sh,
        sk=sk,
    )


def _qli_score_step_52(phase_42):
    """Execute the step phase in its original operation order."""
    native_result_23 = _phase_qli_score_step_52_23(phase_42)
    return pl.make_tuple(
        og=native_result_23.projected_record_15.og,
        qg=native_result_23.projected_record_15.qg,
        qsg=native_result_23.projected_record_15.qsg,
        rows=native_result_23.projected_record_15.rows,
        sa=native_result_23.phase_48.sa,
        sb=native_result_23.phase_48.sb,
        scale_view=native_result_23.phase_48.scale_view,
        selection_capacity=native_result_23.phase_48.selection_capacity,
        seq_rows=native_result_23.phase_50.seq_rows,
        sh=native_result_23.sh,
        sk=native_result_23.sk,
        ss=native_result_23.phase_50.ss,
        topk=native_result_23.phase_50.topk,
        vg=native_result_23.phase_50.vg,
        wbg=native_result_23.phase_50.wbg,
        wg=native_result_23.phase_50.wg,
    )


def _qli_score_step_55(phase_52):
    """Execute the step phase in its original operation order."""
    sl = make_vector_group(
        [1, 256],
        pl.DT_UINT32,
        [GENERIC_SELECTION_BASE + 4 * phase_52.selection_capacity + 1024],
        [8],
    )
    sbuf = make_vector_group(
        [1, 256],
        pl.DT_UINT32,
        [GENERIC_SELECTION_BASE + 4 * phase_52.selection_capacity + 2048],
        [9],
    )
    return pl.make_tuple(
        sa=phase_52.sa,
        sb=phase_52.sb,
        sbuf=sbuf,
        scale_view=phase_52.scale_view,
        selection_capacity=phase_52.selection_capacity,
        seq_rows=phase_52.seq_rows,
        sh=phase_52.sh,
        sk=phase_52.sk,
        sl=sl,
        ss=phase_52.ss,
        topk=phase_52.topk,
        vg=phase_52.vg,
        wbg=phase_52.wbg,
        wg=phase_52.wg,
    )


def _qli_score_step_58(phase_52):
    """Execute the step phase in its original operation order."""
    projected_record_17 = _qli_score_step_55(phase_52)
    phase_55 = projected_record_17
    si = make_vector_group(
        [1, 128],
        pl.DT_UINT32,
        [GENERIC_SELECTION_BASE + 4 * phase_55.selection_capacity + 3072],
        [10],
    )
    sn = make_vector_group(
        [1, 128],
        pl.DT_UINT32,
        [GENERIC_SELECTION_BASE + 4 * phase_55.selection_capacity + 3584],
        [11],
    )
    return pl.make_tuple(
        sa=projected_record_17.sa,
        sb=projected_record_17.sb,
        sbuf=projected_record_17.sbuf,
        scale_view=projected_record_17.scale_view,
        selection_capacity=phase_55.selection_capacity,
        seq_rows=phase_55.seq_rows,
        sh=phase_55.sh,
        si=si,
        sk=phase_55.sk,
        sl=phase_55.sl,
        sn=sn,
        ss=phase_55.ss,
        topk=phase_55.topk,
        vg=phase_55.vg,
        wbg=phase_55.wbg,
        wg=phase_55.wg,
    )


def _qli_score_step_61(phase_58):
    """Execute the step phase in its original operation order."""
    st = make_vector_group(
        [1, 128],
        pl.DT_UINT16,
        [GENERIC_SELECTION_BASE + 4 * phase_58.selection_capacity + 4096],
        [12],
    )
    sx = make_vector_group(
        [1, phase_58.selection_capacity + 128],
        pl.DT_UINT16,
        [GENERIC_SELECTION_BASE + 4 * phase_58.selection_capacity + 4352],
        [13],
    )
    return pl.make_tuple(
        selection_capacity=phase_58.selection_capacity,
        seq_rows=phase_58.seq_rows,
        sh=phase_58.sh,
        si=phase_58.si,
        sk=phase_58.sk,
        sl=phase_58.sl,
        sn=phase_58.sn,
        ss=phase_58.ss,
        st=st,
        sx=sx,
        topk=phase_58.topk,
        vg=phase_58.vg,
        wbg=phase_58.wbg,
        wg=phase_58.wg,
    )


def _qli_score_step_64(output_width, phase_58):
    """Execute the step phase in its original operation order."""
    projected_record_18 = _qli_score_step_61(phase_58)
    phase_61 = projected_record_18
    so = make_vector_group(
        [1, output_width],
        I32,
        [GENERIC_SELECTION_BASE + 6 * projected_record_18.selection_capacity + 4608],
        [14],
    )
    sv = make_vector_group(
        [1, output_width],
        BF,
        [
            GENERIC_SELECTION_BASE
            + 6 * projected_record_18.selection_capacity
            + 4608
            + 4 * output_width
        ],
        [15],
    )
    core = pl.get_block_idx() // pl.get_subblock_num()
    return pl.make_tuple(
        core=core,
        seq_rows=projected_record_18.seq_rows,
        sh=projected_record_18.sh,
        si=projected_record_18.si,
        sk=phase_61.sk,
        sl=phase_61.sl,
        sn=phase_61.sn,
        so=so,
        ss=phase_61.ss,
        st=phase_61.st,
        sv=sv,
        sx=phase_61.sx,
        topk=phase_61.topk,
        vg=phase_61.vg,
        wbg=phase_61.wbg,
        wg=phase_61.wg,
    )


def _qli_score_step_68(config, core, data, phase_64, rows):
    """Execute the step phase in its original operation order."""
    sync_id = 0
    with pl.section_vector():
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=GENERIC_BACKWARD_IDS[0])
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=GENERIC_BACKWARD_IDS[1])
    core_record = 1 + 3 * rows + 2 * config.vector_workers + 2 * core
    task_begin = pl.getval(data.plan, core_record)
    task_end = pl.getval(data.plan, core_record + 1)
    return pl.make_tuple(
        sync_id=sync_id,
        task_begin=task_begin,
        task_end=task_end,
        wbg=phase_64.wbg,
        wg=phase_64.wg,
    )


def _qli_score_step_69():
    """Execute the step phase in its original operation order."""
    with pl.section_cube():
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=GENERIC_BACKWARD_IDS[0]
        )
        pl.system.wait_cross_core(
            pipe=pl.PipeType.FIX, event_id=GENERIC_BACKWARD_IDS[1]
        )


def _phase_generic_score_generic_24(state):
    """Execute a bounded phase without changing operation order."""
    kb = _qli_score_step_16(
        pl.make_tuple(
            b=state.b,
            cg=state.projected_record_20.cg,
            config=state.config,
            data=state.data,
            key_begin=state.key_begin,
            key_view=state.projected_record_19.key_view,
            kg=state.projected_record_19.kg,
            kl=state.kl,
            ksg=state.projected_record_19.ksg,
            kstart=state.kstart,
            la=state.projected_record_19.la,
            lb=state.projected_record_20.lb,
            qbase=state.qbase,
            qg=state.projected_record_21.qg,
            qsg=state.projected_record_21.qsg,
            qvalid=state.qvalid,
            sa=state.projected_record_22.sa,
            sb=state.projected_record_22.sb,
            scale_view=state.projected_record_22.scale_view,
            sync_id=state.sync_id,
            t=state.t,
            vg=state.phase_64.vg,
        )
    )
    return pl.make_tuple(kb=kb)


def _phase_phase_generic_score_generic_25_20(state, sync_id, t):
    """Execute a bounded phase without changing operation order."""
    native_result_24 = _phase_generic_score_generic_24(
        pl.make_tuple(
            b=state.b,
            config=state.config,
            data=state.data,
            key_begin=state.key_begin,
            kl=state.kl,
            kstart=state.kstart,
            phase_64=state.phase_64,
            projected_record_19=state.projected_record_19,
            projected_record_20=state.projected_record_20,
            projected_record_21=state.projected_record_21,
            projected_record_22=state.projected_record_22,
            qbase=state.qbase,
            qvalid=state.qvalid,
            sync_id=sync_id,
            t=t,
        )
    )
    return pl.make_tuple(native_result_24=native_result_24)


def _phase_generic_score_generic_25(state):
    """Execute a bounded phase without changing operation order."""
    sync_id = state.sync_id
    for t in pl.range(state.tiles):
        native_result_20 = _phase_phase_generic_score_generic_25_20(state, sync_id, t)
        native_result_24 = native_result_20.native_result_24
        with pl.section_vector():
            pl.system.wait_cross_core(
                pipe=pl.PipeType.V, event_id=GENERIC_FORWARD_IDS[sync_id % 2]
            )
            _generic_vector_step(
                state.data.weights,
                state.data.scores,
                (
                    state.stage_record_47.wg,
                    state.stage_record_47.wbg,
                    state.projected_record_21.og,
                    state.phase_64.vg,
                ),
                (
                    t,
                    state.qbase,
                    state.qvalid,
                    native_result_24.kb,
                    state.kl,
                    state.stage_record_50.vis0,
                    state.stage_record_50.vis1,
                    state.stage_record_50.vis2,
                    state.stage_record_50.vis3,
                ),
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.V, event_id=GENERIC_BACKWARD_IDS[sync_id % 2]
            )
        sync_id = sync_id + 1
    return pl.make_tuple(sync_id=sync_id)


def _phase_generic_score_generic_26(state):
    """Execute a bounded phase without changing operation order."""
    sync_id = state.sync_id
    if state.kl > 0 and state.active_q > 0:
        stage_record_50 = _qli_score_step_18(
            state.active_q,
            state.b,
            state.kl,
            state.qbase,
            state.qvalid,
            state.projected_record_23.seq_rows,
        )
        native_result_25 = _phase_generic_score_generic_25(
            pl.make_tuple(
                b=state.b,
                config=state.config,
                data=state.data,
                key_begin=state.stage_record_49.key_begin,
                kl=state.kl,
                kstart=state.stage_record_49.kstart,
                phase_64=state.phase_64,
                projected_record_19=state.projected_record_19,
                projected_record_20=state.projected_record_20,
                projected_record_21=state.projected_record_21,
                projected_record_22=state.projected_record_22,
                qbase=state.qbase,
                qvalid=state.qvalid,
                stage_record_47=state.stage_record_47,
                stage_record_50=stage_record_50,
                sync_id=sync_id,
                tiles=state.stage_record_49.tiles,
            )
        )
        sync_id = native_result_25.sync_id
    else:
        _qli_score_step_19(
            state.data,
            state.stage_record_49.key_begin,
            state.projected_record_20.max_k,
            state.projected_record_21.og,
            state.qbase,
            state.qvalid,
            state.stage_record_49.tiles,
        )
    return pl.make_tuple(sync_id=sync_id)


def _phase_generic_score_generic_27(phase_64, projected_record_22, projected_record_23):
    """Execute a bounded phase without changing operation order."""
    stage_record_52 = _qli_score_step_22(
        projected_record_22.sbuf,
        projected_record_23.sh,
        phase_64.sk,
        phase_64.sl,
        phase_64.ss,
    )
    stage_record_53 = _qli_score_step_23(
        projected_record_23.si, phase_64.sn, phase_64.so, phase_64.st, phase_64.sx
    )
    return pl.make_tuple(
        buf=stage_record_52.buf,
        high=stage_record_52.high,
        index=stage_record_53.index,
        keys=stage_record_52.keys,
        low=stage_record_52.low,
        nth=stage_record_53.nth,
        oi=stage_record_53.oi,
        selected=stage_record_53.selected,
        src=stage_record_52.src,
        threshold=stage_record_53.threshold,
    )


def _phase_generic_score_generic_28(
    config,
    data,
    phase_64,
    projected_record_20,
    projected_record_22,
    projected_record_23,
    row,
):
    """Execute a bounded phase without changing operation order."""
    native_result_27 = _phase_generic_score_generic_27(
        phase_64, projected_record_22, projected_record_23
    )
    stage_record_54 = _qli_score_step_24(
        config,
        data,
        projected_record_20.max_k,
        row,
        projected_record_23.seq_rows,
        native_result_27.src,
        phase_64.sv,
    )
    return pl.make_tuple(
        buf=native_result_27.buf,
        high=native_result_27.high,
        index=native_result_27.index,
        keys=native_result_27.keys,
        low=native_result_27.low,
        nth=native_result_27.nth,
        oi=native_result_27.oi,
        selected=native_result_27.selected,
        src=native_result_27.src,
        stage_record_54=stage_record_54,
        threshold=native_result_27.threshold,
    )


def _phase_generic_score_generic_29(
    buf, high, index, native_result_28, phase_64, projected_record_20
):
    """Execute a bounded phase without changing operation order."""
    _qli_score_step_25(
        pl.make_tuple(
            buf=buf,
            high=high,
            index=index,
            keys=native_result_28.keys,
            low=native_result_28.low,
            max_k=projected_record_20.max_k,
            nth=native_result_28.nth,
            offset=native_result_28.stage_record_54.offset,
            oi=native_result_28.oi,
            ov=native_result_28.stage_record_54.ov,
            selected=native_result_28.selected,
            src=native_result_28.src,
            threshold=native_result_28.threshold,
            topk=phase_64.topk,
            visible_row=native_result_28.stage_record_54.visible_row,
        )
    )
    return pl.make_tuple(
        oi=native_result_28.oi,
        ov=native_result_28.stage_record_54.ov,
        visible_row=native_result_28.stage_record_54.visible_row,
    )


def _phase_phase_generic_score_generic_30_21(
    config,
    data,
    phase_64,
    projected_record_20,
    projected_record_21,
    projected_record_22,
    projected_record_23,
):
    """Execute a bounded phase without changing operation order."""
    with pl.section_cube():
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        stage_record_51 = vector_row_bounds(data.plan, projected_record_21.rows)
        for row in pl.range(stage_record_51.value_0, stage_record_51.value_1):
            native_result_28 = _phase_generic_score_generic_28(
                config,
                data,
                phase_64,
                projected_record_20,
                projected_record_22,
                projected_record_23,
                row,
            )
            native_result_29 = _phase_generic_score_generic_29(
                native_result_28.buf,
                native_result_28.high,
                native_result_28.index,
                native_result_28,
                phase_64,
                projected_record_20,
            )
            pl.set_validshape(native_result_29.oi, [1, phase_64.topk])
            pl.set_validshape(native_result_29.ov, [1, phase_64.topk])
            pl.store(config.final_idx, native_result_29.oi, [row, 0, 0])
            if RETURN_VALUES:
                pl.store(config.final_val, native_result_29.ov, [row, 0, 0])
            if config.flags & 8:
                row_count = pl.min(
                    config.capacity, (native_result_29.visible_row + 7) // 8
                )
                count = pl.reinterpret(native_result_28.buf, dtype=I32, shape=[1, 8])
                candidates_write_count(count, row_count)
                pl.set_validshape(count, [1, 1])
                pl.store(config.lengths, count, [row, 0])
                emit_candidate_range(native_result_29.oi, config.capacity, row_count)
                pl.set_validshape(native_result_29.oi, [1, config.capacity])
                pl.store(config.candidates, native_result_29.oi, [row, 0, 0])


def _phase_generic_score_generic_31(config, data):
    """Execute a bounded phase without changing operation order."""
    projected_record_19 = _qli_score_step_37(config, data)
    phase_37 = projected_record_19
    projected_record_20 = _qli_score_step_42(phase_37)
    phase_42 = projected_record_20
    projected_record_21 = _qli_score_step_52(phase_42)
    phase_52 = projected_record_21
    projected_record_22 = _qli_score_step_58(phase_52)
    phase_58 = projected_record_22
    projected_record_23 = _qli_score_step_64(projected_record_20.output_width, phase_58)
    phase_64 = projected_record_23
    stage_record_47 = _qli_score_step_68(
        config, projected_record_23.core, data, phase_64, projected_record_21.rows
    )
    return pl.make_tuple(
        phase_64=phase_64,
        projected_record_19=projected_record_19,
        projected_record_20=projected_record_20,
        projected_record_21=projected_record_21,
        projected_record_22=projected_record_22,
        projected_record_23=projected_record_23,
        stage_record_47=stage_record_47,
        sync_id=stage_record_47.sync_id,
    )


def _phase_phase_generic_score_generic_32_22(
    config, data, native_result_31, phase_64, projected_record_19
):
    """Execute a bounded phase without changing operation order."""
    sync_id = native_result_31.sync_id
    for item in pl.range(
        native_result_31.stage_record_47.task_begin,
        native_result_31.stage_record_47.task_end,
    ):
        stage_record_48 = _qli_score_step_20(
            config,
            data,
            item,
            native_result_31.projected_record_20.max_k,
            native_result_31.projected_record_21.rows,
        )
        stage_record_49 = _qli_score_step_21(
            stage_record_48.b,
            data,
            stage_record_48.record,
            native_result_31.projected_record_23.seq_rows,
        )
        native_result_26 = _phase_generic_score_generic_26(
            pl.make_tuple(
                active_q=stage_record_49.active_q,
                b=stage_record_48.b,
                config=config,
                data=data,
                kl=stage_record_48.kl,
                phase_64=phase_64,
                projected_record_19=projected_record_19,
                projected_record_20=native_result_31.projected_record_20,
                projected_record_21=native_result_31.projected_record_21,
                projected_record_22=native_result_31.projected_record_22,
                projected_record_23=native_result_31.projected_record_23,
                qbase=stage_record_48.qbase,
                qvalid=stage_record_48.qvalid,
                stage_record_47=native_result_31.stage_record_47,
                stage_record_49=stage_record_49,
                sync_id=sync_id,
            )
        )
        sync_id = native_result_26.sync_id


def _phase_generic_score_generic_32(
    config, data, native_result_31, phase_64, projected_record_19
):
    """Execute a bounded phase without changing operation order."""
    _phase_phase_generic_score_generic_32_22(
        config, data, native_result_31, phase_64, projected_record_19
    )
    return pl.make_tuple(
        projected_record_20=native_result_31.projected_record_20,
        projected_record_21=native_result_31.projected_record_21,
        projected_record_22=native_result_31.projected_record_22,
        projected_record_23=native_result_31.projected_record_23,
    )


def generic_score_generic(data, config):
    native_result_31 = _phase_generic_score_generic_31(config, data)
    native_result_32 = _phase_generic_score_generic_32(
        config,
        data,
        native_result_31,
        native_result_31.phase_64,
        native_result_31.projected_record_19,
    )
    _qli_score_step_69()
    if SELECT_WIDTH:
        _phase_phase_generic_score_generic_30_21(
            config,
            data,
            native_result_31.phase_64,
            native_result_32.projected_record_20,
            native_result_32.projected_record_21,
            native_result_32.projected_record_22,
            native_result_32.projected_record_23,
        )


@pl.vector_function
def _paged_convert_weights(src, dst, count):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=F32)
    for c in pl.range(0, 128, 64):
        active = vf.update_mask(pl.max(0, pl.min(64, count - c)), dtype=F32)
        value = vf.load_align(src, c)
        narrow = vf.astype(value, active, dtype=BF, layout=pl.CastLayout.ZERO)
        bits = vf.bit_cast(narrow, dtype=pl.DT_UINT32)
        vf.store_align(dst, bits, p, c, dist=pl.StoreDist.PACK_B32)
