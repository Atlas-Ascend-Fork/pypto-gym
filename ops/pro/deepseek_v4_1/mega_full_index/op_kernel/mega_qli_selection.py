# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Stable token selection and parallel histogram merging."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf

try:
    from . import mega_qli_config as qli_config_ops
    from . import mega_qli_vector as selection_vf
    from . import mega_tiles as tiles
except ImportError:
    import mega_qli_config as qli_config_ops
    import mega_qli_vector as selection_vf
    import mega_tiles as tiles
candidates_block_max = selection_vf.candidates_block_max
candidates_write_count = selection_vf.candidates_write_count
hist_clear_vf = selection_vf.hist_clear_vf
make_vector_group = tiles.make_vector_group
selection_emit_ordered = selection_vf.selection_emit_ordered
selection_emit_selection = selection_vf.selection_emit_selection
selection_find_kth_vf = selection_vf.selection_find_kth_vf
selection_keys_from_scores = selection_vf.selection_keys_from_scores
streaming_hist_high_acc_vf = selection_vf.streaming_hist_high_acc_vf
streaming_hist_low_acc_vf = selection_vf.streaming_hist_low_acc_vf
streaming_pick_high_vf = selection_vf.streaming_pick_high_vf
streaming_selection_collect_keys = selection_vf.streaming_selection_collect_keys
streaming_selection_fill_padding = selection_vf.streaming_selection_fill_padding
vector_row_bounds = selection_vf.vector_row_bounds
BF = qli_config_ops.BF
I32 = qli_config_ops.I32
STREAMING_SELECTION_CHUNK = qli_config_ops.STREAMING_SELECTION_CHUNK
U16 = qli_config_ops.U16
U32 = qli_config_ops.U32
if TYPE_CHECKING:
    RETURN_VALUES = 0
    SELECT_WIDTH = 0


def _streaming_selection_groups_step_3():
    """Execute the step phase in its original operation order."""
    sg = make_vector_group([1, STREAMING_SELECTION_CHUNK], BF, [0], [19])
    xg = make_vector_group(
        [1, STREAMING_SELECTION_CHUNK + 128], U16, [2 * STREAMING_SELECTION_CHUNK], [20]
    )
    cg = make_vector_group([1, 128], U16, [4 * STREAMING_SELECTION_CHUNK + 256], [21])
    ig = make_vector_group(
        [1, STREAMING_SELECTION_CHUNK], I32, [4 * STREAMING_SELECTION_CHUNK + 512], [22]
    )
    vg = make_vector_group(
        [1, STREAMING_SELECTION_CHUNK], BF, [8 * STREAMING_SELECTION_CHUNK + 512], [23]
    )
    return pl.make_tuple(cg=cg, ig=ig, sg=sg, vg=vg, xg=xg)


def _streaming_selection_groups_step_4():
    """Execute the step phase in its original operation order."""
    stage_record_1 = _streaming_selection_groups_step_3()
    keys_g = make_vector_group([1, STREAMING_SELECTION_CHUNK], U16, [82432], [24])
    hh_g = make_vector_group([1, 256], pl.DT_UINT32, [98816], [25])
    hl_g = make_vector_group([1, 256], pl.DT_UINT32, [99840], [26])
    tmp_g = make_vector_group([1, 256], pl.DT_UINT32, [100864], [27])
    return pl.make_tuple(
        cg=stage_record_1.cg,
        hh_g=hh_g,
        hl_g=hl_g,
        ig=stage_record_1.ig,
        keys_g=keys_g,
        sg=stage_record_1.sg,
        tmp_g=tmp_g,
        vg=stage_record_1.vg,
        xg=stage_record_1.xg,
    )


def _streaming_selection_groups_step_1():
    """Execute the step phase in its original operation order."""
    phase_4 = _streaming_selection_groups_step_4()
    hi_g = make_vector_group([1, 128], pl.DT_UINT32, [101888], [28])
    nk_g = make_vector_group([1, 128], pl.DT_UINT32, [102400], [29])
    kth_g = make_vector_group([1, 128], U16, [102912], [30])
    sqz_g = make_vector_group([1, 256], pl.DT_UINT32, [103168], [31])
    groups = (
        phase_4.sg,
        phase_4.xg,
        phase_4.cg,
        phase_4.ig,
        phase_4.vg,
        phase_4.keys_g,
        phase_4.hh_g,
        phase_4.hl_g,
        phase_4.tmp_g,
        hi_g,
        nk_g,
        kth_g,
        sqz_g,
    )
    return groups


def _streaming_selection_groups():
    """Reuse drained score-stage UB with distinct postprocessing mutex IDs."""
    groups = _streaming_selection_groups_step_1()
    return groups


def _streaming_selection_split(scores, groups, span):
    """Two-pass streaming radix histogram threshold for long rows."""
    sg, xg, cg, ig, vg, keys_g, hh_g, hl_g, tmp_g, hi_g, nk_g, kth_g, sqz_g = groups
    row, topk, width = span
    src = sg.current()
    keys = keys_g.current()
    hh = hh_g.current()
    hl = hl_g.current()
    temp = tmp_g.current()
    hi = hi_g.current()
    nk = nk_g.current()
    kth = kth_g.current()
    _sqz = sqz_g.current()
    lo = 127
    ties = 0
    if topk < width:
        hist_clear_vf(hh)
        for start in pl.range(0, width, STREAMING_SELECTION_CHUNK):
            active = pl.min(STREAMING_SELECTION_CHUNK, width - start)
            pl.set_validshape(src, [1, active])
            pl.load(src, scores, [row, start])
            selection_keys_from_scores(src, keys, STREAMING_SELECTION_CHUNK, active)
            streaming_hist_high_acc_vf(hh, temp, keys, STREAMING_SELECTION_CHUNK // 256)
        chunks = (width + STREAMING_SELECTION_CHUNK - 1) // STREAMING_SELECTION_CHUNK
        padded_width = chunks * STREAMING_SELECTION_CHUNK
        bottom_k = padded_width - topk + 1
        streaming_pick_high_vf(hh, hi, nk, bottom_k)
        hist_clear_vf(hl)
        for start in pl.range(0, width, STREAMING_SELECTION_CHUNK):
            active = pl.min(STREAMING_SELECTION_CHUNK, width - start)
            pl.set_validshape(src, [1, active])
            pl.load(src, scores, [row, start])
            selection_keys_from_scores(src, keys, STREAMING_SELECTION_CHUNK, active)
            streaming_hist_low_acc_vf(
                hl, temp, hi, keys, STREAMING_SELECTION_CHUNK // 256
            )
        selection_find_kth_vf(kth, hl, hi, nk)
        lo = pl.getval(kth, 0)
        ties = pl.getval(hl, lo % 256) - pl.getval(nk, 0) + 1
    return pl.make_tuple(lo=lo, ties=ties)


def _streaming_selection_write_step_5(cg, ig, sg, vg, xg):
    """Execute the step phase in its original operation order."""
    src = sg.current()
    local = xg.current()
    ct = cg.current()
    oi = ig.current()
    ov = vg.current()
    return pl.make_tuple(ct=ct, local=local, oi=oi, ov=ov, src=src)


def _streaming_selection_write_step_6(
    indices, oi, ov, row, topk, values, write_values, written
):
    """Execute the step phase in its original operation order."""
    for start in pl.range(written, topk, STREAMING_SELECTION_CHUNK):
        count = pl.min(STREAMING_SELECTION_CHUNK, topk - start)
        streaming_selection_fill_padding(oi, ov, count)
        pl.set_validshape(oi, [1, count])
        pl.set_validshape(ov, [1, count])
        pl.store(indices, oi, [row, start])
        if write_values:
            pl.store(values, ov, [row, start])


def _phase_phase_streaming_selection_write_1_1(state):
    """Execute a bounded phase without changing operation order."""
    written = state.written
    if written < state.topk:
        active = pl.min(STREAMING_SELECTION_CHUNK, state.width - state.start)
        pl.set_validshape(state.stage_record_2.src, [1, active])
        pl.load(state.stage_record_2.src, state.scores, [state.row, state.start])
        if state.phase == 0:
            streaming_selection_collect_keys(
                state.stage_record_2.src,
                state.stage_record_2.local,
                state.stage_record_2.ct,
                active,
                state.lo,
                False,
            )
        else:
            streaming_selection_collect_keys(
                state.stage_record_2.src,
                state.stage_record_2.local,
                state.stage_record_2.ct,
                active,
                state.lo,
                True,
            )
        available = pl.getval(state.stage_record_2.ct, 0)
        count = pl.min(available, state.topk - written)
        if count > 0:
            selection_emit_selection(
                state.stage_record_2.local,
                state.stage_record_2.src,
                state.stage_record_2.oi,
                state.stage_record_2.ov,
                count,
                count,
                state.start,
                state.offset,
                state.write_values,
            )
            pl.set_validshape(state.stage_record_2.oi, [1, count])
            pl.set_validshape(state.stage_record_2.ov, [1, count])
            pl.store(state.indices, state.stage_record_2.oi, [state.row, written])
            if state.write_values:
                pl.store(state.values, state.stage_record_2.ov, [state.row, written])
            written = written + count
    return pl.make_tuple(written=written)


def _phase_streaming_selection_write_1(state):
    """Execute a bounded phase without changing operation order."""
    native_result_1 = _phase_phase_streaming_selection_write_1_1(state)
    written = native_result_1.written
    return pl.make_tuple(written=written)


def _streaming_selection_write(scores, indices, values, groups, span, write_values):
    """Emit the keys above the split value, then pad the row up to topk."""
    sg, xg, cg, ig, vg = groups
    row, offset, topk, width, lo = span
    stage_record_2 = _streaming_selection_write_step_5(cg, ig, sg, vg, xg)
    written = 0
    for phase in pl.range(2):
        for start in pl.range(0, width, STREAMING_SELECTION_CHUNK):
            native_result_1 = _phase_streaming_selection_write_1(
                pl.make_tuple(
                    indices=indices,
                    lo=lo,
                    offset=offset,
                    phase=phase,
                    row=row,
                    scores=scores,
                    stage_record_2=stage_record_2,
                    start=start,
                    topk=topk,
                    values=values,
                    width=width,
                    write_values=write_values,
                    written=written,
                )
            )
            written = native_result_1.written
    _streaming_selection_write_step_6(
        indices,
        stage_record_2.oi,
        stage_record_2.ov,
        row,
        topk,
        values,
        write_values,
        written,
    )


@pl.vector_function
def _collect_ordered_scores(src, mask_tile, positions, counts, width, threshold, ties):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    zero = vf.full(0, p, dtype=U16)
    one = vf.full(1, p, dtype=U16)
    sign = vf.full(32768, p, dtype=U16)
    neg = vf.full(65535, p, dtype=U16)
    target = vf.full(threshold, p, dtype=U16)
    equal_counts = vf.full(0, p, dtype=U16)
    vf.clear_spr()
    alignment = vf.unalign_reg_for_store()
    for c in pl.range(0, width, 128):
        valid = vf.update_mask(pl.min(128, width - c), dtype=U16)
        bits = vf.bit_cast(vf.load_align(src, c), dtype=U16)
        flip = vf.select(neg, sign, vf.ge(bits, sign, p))
        key = vf.xor(bits, flip, p)
        greater = vf.gt(key, target, valid)
        flags = vf.select(one, zero, greater)
        vf.store_align(mask_tile, flags, p, c)
        if ties > 0:
            equal = vf.eq(key, target, valid)
            equal_counts = vf.add(equal_counts, vf.select(one, zero, equal), p)
            pos = vf.arange(c, dtype=U16)
            packed = vf.squeeze(pos, equal, gather_mode=pl.SqueezeMode.STORE_REG)
            vf.squeeze_store_unalign(positions, packed, alignment)
    vf.squeeze_store_unalign_post(positions, alignment)
    vf.mem_bar()
    found = vf.reduce_sum(equal_counts, p)
    vf.store_align(counts, found, p, 0)
    vf.mem_bar()


@pl.vector_function
def _compact_ordered_scores(mask_tile, positions, counts, width, ties):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U16)
    zero = vf.full(0, p, dtype=U16)
    one = vf.full(1, p, dtype=U16)
    for c in pl.range(0, ties, 128):
        active = vf.update_mask(pl.min(128, ties - c), dtype=U16)
        idx = vf.load_align(positions, c)
        vf.scatter(mask_tile, one, idx, active)
    vf.mem_bar()
    selected_counts = vf.full(0, p, dtype=U16)
    vf.clear_spr()
    alignment = vf.unalign_reg_for_store()
    for c in pl.range(0, width, 128):
        flags = vf.load_align(mask_tile, c)
        present = vf.ne(flags, zero, p)
        selected_counts = vf.add(selected_counts, flags, p)
        pos = vf.arange(c, dtype=U16)
        packed = vf.squeeze(pos, present, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(positions, packed, alignment)
    vf.squeeze_store_unalign_post(positions, alignment)
    count = vf.reduce_sum(selected_counts, p)
    vf.store_align(counts, count, p, 0)
    vf.mem_bar()


def _publish_selected_chunk(
    positions, source, oi, ov, count, start, offset, destination
):
    selection_emit_selection(
        positions, source, oi, ov, count, count, start, offset, RETURN_VALUES
    )
    pl.set_validshape(oi, [1, count])
    pl.set_validshape(ov, [1, count])
    pl.store(destination.indices, oi, [destination.row, destination.written])
    if RETURN_VALUES:
        pl.store(destination.values, ov, [destination.row, destination.written])


def _collect_selection_chunk(state, source, scores, keys, end, topk, indices, values):
    """Execute a bounded phase without changing operation order."""
    ties = state.ties
    written = state.written
    if written < topk:
        active = pl.min(STREAMING_SELECTION_CHUNK, end - state.start)
        pl.set_validshape(source, [1, active])
        pl.load(source, scores, [state.row, state.start])
        _collect_ordered_scores(
            source, keys, state.positions, state.counts, active, state.threshold, ties
        )
        take = pl.min(ties, pl.getval(state.counts, 0))
        ties = ties - take
        _compact_ordered_scores(keys, state.positions, state.counts, active, take)
        count = pl.min(topk - written, pl.getval(state.counts, 0))
        if count > 0:
            destination = pl.make_tuple(
                indices=indices, values=values, row=state.row, written=written
            )
            _publish_selected_chunk(
                state.positions,
                source,
                state.oi,
                state.ov,
                count,
                state.start,
                state.offset,
                destination,
            )
            written = written + count
    return pl.make_tuple(ties=ties, written=written)


def _phase_phase_finish_long_tokens_step_7_step_2_2_2(state):
    """Execute a bounded phase without changing operation order."""
    return _collect_selection_chunk(
        state,
        state.src,
        state.scores,
        state.mask_tile,
        state.visible,
        state.topk,
        state.indices,
        state.values,
    )


def _phase_finish_long_tokens_step_7_step_2_2(state):
    """Execute a bounded phase without changing operation order."""
    native_result_2 = _phase_phase_finish_long_tokens_step_7_step_2_2_2(state)
    ties = native_result_2.ties
    written = native_result_2.written
    return pl.make_tuple(ties=ties, written=written)


def _finish_long_tokens_step_7_step_2(state):
    """Execute the step phase in its original operation order."""
    native_result_2 = _phase_finish_long_tokens_step_7_step_2_2(state)
    return pl.make_tuple(ties=native_result_2.ties, written=native_result_2.written)


def _finish_long_tokens_step_7(state):
    """Execute the step phase in its original operation order."""
    stage_record_3 = _finish_long_tokens_step_7_step_2(state)
    return pl.make_tuple(ties=stage_record_3.ties, written=stage_record_3.written)


def _phase_phase_finish_long_tokens_3_3(
    groups, indices, offset, row, scores, topk, values, visible
):
    """Execute a bounded phase without changing operation order."""
    sg, xg, cg, ig, vg, keys_g, hh_g, hl_g, tmp_g, hi_g, nk_g, kth_g, sqz_g = groups
    src, oi, ov = (sg.current(), ig.current(), vg.current())
    if visible <= topk:
        if visible > 0:
            pl.set_validshape(src, [1, visible])
            pl.load(src, scores, [row, 0])
            selection_emit_ordered(src, oi, ov, topk, visible, offset, RETURN_VALUES)
        else:
            streaming_selection_fill_padding(oi, ov, topk)
        pl.set_validshape(oi, [1, topk])
        pl.set_validshape(ov, [1, topk])
        pl.store(indices, oi, [row, 0])
        if RETURN_VALUES:
            pl.store(values, ov, [row, 0])
    else:
        stage_record_4 = _streaming_selection_split(
            scores, groups, (row, topk, visible)
        )
        ties = stage_record_4.ties
        mask_tile, positions, counts = (keys_g.current(), xg.current(), cg.current())
        written = 0
        for start in pl.range(0, visible, STREAMING_SELECTION_CHUNK):
            stage_record_5 = _finish_long_tokens_step_7(
                pl.make_tuple(
                    counts=counts,
                    indices=indices,
                    mask_tile=mask_tile,
                    offset=offset,
                    oi=oi,
                    ov=ov,
                    positions=positions,
                    row=row,
                    scores=scores,
                    src=src,
                    start=start,
                    threshold=stage_record_4.lo,
                    ties=ties,
                    topk=topk,
                    values=values,
                    visible=visible,
                    written=written,
                )
            )
            ties = stage_record_5.ties
            written = stage_record_5.written


def _phase_finish_long_tokens_3(
    groups, indices, offset, row, scores, topk, values, visible
):
    """Execute a bounded phase without changing operation order."""
    _phase_phase_finish_long_tokens_3_3(
        groups, indices, offset, row, scores, topk, values, visible
    )


def _finish_long_tokens(scores, indices, values, groups, row, visible, topk, offset):
    _phase_finish_long_tokens_3(
        groups, indices, offset, row, scores, topk, values, visible
    )


@pl.vector_function
def emit_candidate_range(indices, capacity, count):
    p = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=I32)
    invalid = vf.full(-1, p, dtype=I32)
    limit = vf.full(count, p, dtype=I32)
    for c in pl.range(0, capacity, 64):
        pos = vf.arange(c, dtype=I32)
        active = vf.update_mask(pl.min(64, capacity - c), dtype=I32)
        vf.store_align(
            indices, vf.select(pos, invalid, vf.lt(pos, limit, p)), active, c
        )


@pl.vector_function
def _add_histogram(accumulator, source):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    for c in pl.range(0, 256, 64):
        left = vf.load_align(accumulator, c)
        right = vf.load_align(source, c)
        vf.store_align(accumulator, vf.add(left, right, mask), mask, c)
    vf.mem_bar()


def _merge_histograms(histograms, accumulator, scratch, first, parts):
    hist_clear_vf(accumulator)
    for part in pl.range(parts):
        pl.set_validshape(scratch, [1, 256])
        pl.load(scratch, histograms, [first + part, 0])
        _add_histogram(accumulator, scratch)


def _long_selection_barrier():
    with pl.section_cube():
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        pl.system.bar_all()
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)


def _finish_candidates(maxima, candidates, values, groups, row, blocks, capacity):
    sg, xg, cg, ig, vg, keys_g, hh_g, hl_g, tmp_g, hi_g, nk_g, kth_g, sqz_g = groups
    if blocks <= capacity:
        out_idx = ig.current()
        emit_candidate_range(out_idx, capacity, blocks)
        pl.set_validshape(out_idx, [1, capacity])
        pl.store(candidates, out_idx, [row, 0])
    else:
        stage_record_6 = _streaming_selection_split(
            maxima, groups, (row, capacity, blocks)
        )
        _streaming_selection_write(
            maxima,
            candidates,
            values,
            (sg, xg, cg, ig, vg),
            (row, 0, capacity, blocks, stage_record_6.lo),
            False,
        )


def _long_shard(worker, parts, seq_rows, width, used_q, used_k):
    row = worker // parts
    part = worker % parts
    batch = row // seq_rows
    actual = pl.max(0, pl.min(width, pl.getval(used_k, batch)))
    active_q = pl.max(0, pl.min(seq_rows, pl.getval(used_q, batch)))
    visible = decode_visible(row % seq_rows, active_q, actual)
    block_count = (visible + 7) // 8
    groups = (visible + 255) // 256
    shard_width = (groups + parts - 1) // parts * 256
    begin = part * shard_width
    end = pl.min(visible, begin + shard_width)
    return pl.make_tuple(
        row=row,
        part=part,
        visible=visible,
        block_count=block_count,
        group_4=groups * 256,
        begin=begin,
        end=end,
    )


def _parallel_long_finish_step_8(hi_g, high, kth_g, nk_g, sqz_g):
    """Execute the step phase in its original operation order."""
    hi, nk, kth, scratch = (
        hi_g.current(),
        nk_g.current(),
        kth_g.current(),
        sqz_g.current(),
    )
    hist_clear_vf(high)
    return pl.make_tuple(hi=hi, kth=kth, nk=nk, scratch=scratch)


def _phase_phase_parallel_long_finish_step_9_step_3_4_4(state):
    """Execute a bounded phase without changing operation order."""
    streaming_pick_high_vf(
        state.high, state.hi, state.nk, state.padded_width - state.topk + 1
    )
    _merge_histograms(
        state.data.low_histograms,
        state.low,
        state.temp,
        state.row * state.config.parts,
        state.config.parts,
    )
    selection_find_kth_vf(state.kth, state.low, state.hi, state.nk)
    threshold = pl.getval(state.kth, 0)
    offset = 0
    if state.config.flags & 4:
        offset = pl.getval(state.data.offsets, state.row)
    high_byte = threshold // 256
    low_byte = threshold % 256
    gt_before, eq_before, total_gt = (0, 0, 0)
    for shard in pl.range(state.config.parts):
        record = (state.row * state.config.parts + shard) * 256
        high_gt = pl.getval(state.data.histograms, record + 255) - pl.getval(
            state.data.histograms, record + high_byte
        )
        at_low = pl.getval(state.data.low_histograms, record + low_byte)
        low_gt = pl.getval(state.data.low_histograms, record + 255) - at_low
        shard_gt = high_gt + low_gt
        total_gt = total_gt + shard_gt
        if shard < state.part:
            gt_before = gt_before + shard_gt
            preceding = 0
            if low_byte > 0:
                preceding = pl.getval(state.data.low_histograms, record + low_byte - 1)
            eq_before = eq_before + at_low - preceding
    return pl.make_tuple(
        eq_before=eq_before,
        gt_before=gt_before,
        offset=offset,
        threshold=threshold,
        total_gt=total_gt,
    )


def _phase_parallel_long_finish_step_9_step_3_4(state):
    """Execute a bounded phase without changing operation order."""
    native_result_4 = _phase_phase_parallel_long_finish_step_9_step_3_4_4(state)
    eq_before = native_result_4.eq_before
    gt_before = native_result_4.gt_before
    offset = native_result_4.offset
    threshold = native_result_4.threshold
    total_gt = native_result_4.total_gt
    return pl.make_tuple(
        eq_before=eq_before,
        gt_before=gt_before,
        offset=offset,
        threshold=threshold,
        total_gt=total_gt,
    )


def _parallel_long_finish_step_9_step_3(state):
    """Execute the step phase in its original operation order."""
    native_result_4 = _phase_parallel_long_finish_step_9_step_3_4(state)
    return pl.make_tuple(
        eq_before=native_result_4.eq_before,
        gt_before=native_result_4.gt_before,
        offset=native_result_4.offset,
        threshold=native_result_4.threshold,
        total_gt=native_result_4.total_gt,
    )


def _parallel_long_finish_step_9(state):
    """Execute the step phase in its original operation order."""
    stage_record_7 = _parallel_long_finish_step_9_step_3(state)
    return pl.make_tuple(
        eq_before=stage_record_7.eq_before,
        gt_before=stage_record_7.gt_before,
        offset=stage_record_7.offset,
        threshold=stage_record_7.threshold,
        total_gt=stage_record_7.total_gt,
    )


def _long_selection_state(state, topk):
    return pl.make_tuple(
        config=state.config,
        data=state.data,
        hi=state.hi,
        high=state.high,
        kth=state.kth,
        low=state.low,
        nk=state.nk,
        padded_width=state.padded_width,
        part=state.part,
        row=state.row,
        scratch=state.scratch,
        temp=state.temp,
        topk=topk,
    )


def _parallel_long_finish_step_10(state):
    """Execute the step phase in its original operation order."""
    _merge_histograms(
        state.data.histograms,
        state.high,
        state.temp,
        state.row * state.config.parts,
        state.config.parts,
    )
    stage_record_8 = _parallel_long_finish_step_9(
        _long_selection_state(state, state.topk)
    )
    total_ties = state.topk - stage_record_8.total_gt
    written = stage_record_8.gt_before + pl.min(total_ties, stage_record_8.eq_before)
    ties = pl.max(0, total_ties - stage_record_8.eq_before)
    return pl.make_tuple(
        offset=stage_record_8.offset,
        threshold=stage_record_8.threshold,
        ties=ties,
        written=written,
    )


def _parallel_long_finish_step_11(hi_g, kth_g, nk_g, sqz_g):
    """Execute the step phase in its original operation order."""
    hi, nk, kth, scratch = (
        hi_g.current(),
        nk_g.current(),
        kth_g.current(),
        sqz_g.current(),
    )
    return pl.make_tuple(hi=hi, kth=kth, nk=nk, scratch=scratch)


def _parallel_long_finish_step_12(
    block_count, cg, config, data, flat_candidates, flat_values, groups, part, row
):
    """Execute the step phase in its original operation order."""
    if part == 0:
        length = pl.reinterpret(cg.current(), dtype=I32, shape=[1, 8])
        candidates_write_count(length, pl.min(config.capacity, block_count))
        pl.set_validshape(length, [1, 1])
        pl.store(config.lengths, length, [row, 0])
        _finish_candidates(
            data.maxima,
            flat_candidates,
            flat_values,
            groups,
            row,
            block_count,
            config.capacity,
        )


def _selection_output_views(data):
    """Execute the step phase in its original operation order."""
    rows = data.scores.shape[0]
    width = data.scores.shape[1]
    topk = data.indices.shape[2]
    flat_indices = pl.make_tensor(data.indices, [rows, topk])
    flat_values = pl.make_tensor(data.values, [rows, topk])
    return pl.make_tuple(
        flat_indices=flat_indices,
        flat_values=flat_values,
        rows=rows,
        topk=topk,
        width=width,
    )


def _phase_parallel_long_finish_5(
    config, hh_g, hl_g, kg, sg, stage_record_9, tmp_g, worker
):
    """Execute a bounded phase without changing operation order."""
    stage_record_10 = _long_shard(
        worker,
        config.parts,
        config.seq_rows,
        stage_record_9.width,
        config.used_q,
        config.used_k,
    )
    source, keys = (sg.current(), kg.current())
    high, _low, temp = (hh_g.current(), hl_g.current(), tmp_g.current())
    return pl.make_tuple(
        begin=stage_record_10.begin,
        block_count=stage_record_10.block_count,
        end=stage_record_10.end,
        high=high,
        keys=keys,
        row=stage_record_10.row,
        source=source,
        temp=temp,
        visible=stage_record_10.visible,
    )


def _phase_parallel_long_finish_6(hi_g, kth_g, native_result_5, nk_g, sqz_g):
    """Execute a bounded phase without changing operation order."""
    _stage_record_11 = _parallel_long_finish_step_8(
        hi_g, native_result_5.high, kth_g, nk_g, sqz_g
    )
    return pl.make_tuple(
        end=native_result_5.end,
        high=native_result_5.high,
        keys=native_result_5.keys,
        row=native_result_5.row,
        source=native_result_5.source,
        temp=native_result_5.temp,
        visible=native_result_5.visible,
    )


def _phase_phase_parallel_long_finish_7_5(state):
    """Execute a bounded phase without changing operation order."""
    native_result_5 = _phase_parallel_long_finish_5(
        state.config,
        state.hh_g,
        state.hl_g,
        state.kg,
        state.sg,
        state.stage_record_9,
        state.tmp_g,
        state.worker,
    )
    native_result_6 = _phase_parallel_long_finish_6(
        state.hi_g, state.kth_g, native_result_5, state.nk_g, state.sqz_g
    )
    if native_result_6.visible > state.stage_record_9.topk:
        for start in pl.range(
            native_result_5.begin, native_result_6.end, STREAMING_SELECTION_CHUNK
        ):
            active = pl.min(STREAMING_SELECTION_CHUNK, native_result_6.end - start)
            pl.set_validshape(native_result_6.source, [1, active])
            pl.load(
                native_result_6.source, state.data.scores, [native_result_6.row, start]
            )
            hist_loop = (active + 255) // 256
            selection_keys_from_scores(
                native_result_6.source, native_result_6.keys, hist_loop * 256, active
            )
            streaming_hist_high_acc_vf(
                native_result_6.high,
                native_result_6.temp,
                native_result_6.keys,
                hist_loop,
            )
            if native_result_5.block_count > state.config.capacity:
                output = state.vg.current()
                candidates_block_max(
                    native_result_6.source,
                    output,
                    active,
                    start,
                    native_result_5.block_count - 1,
                )
                pl.set_validshape(output, [1, (active + 7) // 8])
                pl.store(state.data.maxima, output, [native_result_6.row, start // 8])
        pl.set_validshape(native_result_6.high, [1, 256])
        pl.store(state.data.histograms, native_result_6.high, [state.worker, 0])


def _phase_parallel_long_finish_7(state):
    """Execute a bounded phase without changing operation order."""
    _phase_phase_parallel_long_finish_7_5(state)


def _phase_phase_parallel_long_finish_8_6(state):
    """Execute a bounded phase without changing operation order."""
    return _collect_selection_chunk(
        state,
        state.source,
        state.data.scores,
        state.keys,
        state.end,
        state.stage_record_9.topk,
        state.stage_record_9.flat_indices,
        state.stage_record_9.flat_values,
    )


def _phase_parallel_long_finish_8(state):
    """Execute a bounded phase without changing operation order."""
    native_result_6 = _phase_phase_parallel_long_finish_8_6(state)
    ties = native_result_6.ties
    written = native_result_6.written
    return pl.make_tuple(ties=ties, written=written)


def _phase_parallel_long_finish_9(state):
    """Execute a bounded phase without changing operation order."""
    stage_record_15 = _parallel_long_finish_step_10(
        _long_selection_state(state, state.stage_record_9.topk)
    )
    ties = stage_record_15.ties
    written = stage_record_15.written
    positions, counts = (state.xg.current(), state.cg.current())
    oi, ov = (state.ig.current(), state.vg.current())
    for start in pl.range(state.begin, state.end, STREAMING_SELECTION_CHUNK):
        native_result_8 = _phase_parallel_long_finish_8(
            pl.make_tuple(
                counts=counts,
                data=state.data,
                end=state.end,
                keys=state.keys,
                offset=stage_record_15.offset,
                oi=oi,
                ov=ov,
                positions=positions,
                row=state.row,
                source=state.source,
                stage_record_9=state.stage_record_9,
                start=start,
                threshold=stage_record_15.threshold,
                ties=ties,
                written=written,
            )
        )
        ties = native_result_8.ties
        written = native_result_8.written


def _phase_parallel_long_finish_10(
    config, hh_g, hl_g, kg, sg, stage_record_9, tmp_g, worker
):
    """Execute a bounded phase without changing operation order."""
    stage_record_13 = _long_shard(
        worker,
        config.parts,
        config.seq_rows,
        stage_record_9.width,
        config.used_q,
        config.used_k,
    )
    source, keys = (sg.current(), kg.current())
    high, low, temp = (hh_g.current(), hl_g.current(), tmp_g.current())
    return pl.make_tuple(
        begin=stage_record_13.begin,
        block_count=stage_record_13.block_count,
        end=stage_record_13.end,
        high=high,
        keys=keys,
        low=low,
        padded_width=stage_record_13.group_4,
        part=stage_record_13.part,
        row=stage_record_13.row,
        source=source,
        temp=temp,
        visible=stage_record_13.visible,
    )


def _phase_phase_parallel_long_finish_11_7(state):
    """Execute a bounded phase without changing operation order."""
    if state.visible > state.stage_record_9.topk:
        _phase_parallel_long_finish_9(
            pl.make_tuple(
                begin=state.begin,
                cg=state.cg,
                config=state.config,
                data=state.data,
                end=state.end,
                hi=state.stage_record_14.hi,
                high=state.high,
                ig=state.ig,
                keys=state.keys,
                kth=state.stage_record_14.kth,
                low=state.low,
                nk=state.stage_record_14.nk,
                padded_width=state.padded_width,
                part=state.part,
                row=state.row,
                scratch=state.stage_record_14.scratch,
                source=state.source,
                stage_record_9=state.stage_record_9,
                temp=state.temp,
                vg=state.vg,
                xg=state.xg,
            )
        )
    elif state.part == 0:
        offset = 0
        if state.config.flags & 4:
            offset = pl.getval(state.data.offsets, state.row)
        _finish_long_tokens(
            state.data.scores,
            state.stage_record_9.flat_indices,
            state.stage_record_9.flat_values,
            state.groups,
            state.row,
            state.visible,
            state.stage_record_9.topk,
            offset,
        )


def _phase_parallel_long_finish_11(state):
    """Execute a bounded phase without changing operation order."""
    _phase_phase_parallel_long_finish_11_7(state)


def _phase_parallel_long_finish_12(state):
    """Execute a bounded phase without changing operation order."""
    stage_record_14 = _parallel_long_finish_step_11(
        state.hi_g, state.kth_g, state.nk_g, state.sqz_g
    )
    _phase_parallel_long_finish_11(
        pl.make_tuple(
            begin=state.begin,
            cg=state.cg,
            config=state.config,
            data=state.data,
            end=state.native_result_10.end,
            groups=state.groups,
            high=state.native_result_10.high,
            ig=state.ig,
            keys=state.native_result_10.keys,
            low=state.native_result_10.low,
            padded_width=state.native_result_10.padded_width,
            part=state.native_result_10.part,
            row=state.native_result_10.row,
            source=state.native_result_10.source,
            stage_record_14=stage_record_14,
            stage_record_9=state.stage_record_9,
            temp=state.native_result_10.temp,
            vg=state.vg,
            visible=state.native_result_10.visible,
            xg=state.xg,
        )
    )
    return pl.make_tuple(
        part=state.native_result_10.part, row=state.native_result_10.row
    )


def _phase_parallel_long_finish_13(config, data):
    """Execute a bounded phase without changing operation order."""
    stage_record_9 = _selection_output_views(data)
    flat_candidates = pl.make_tensor(
        data.candidates, [stage_record_9.rows, config.capacity]
    )
    projected_record_1 = _streaming_selection_groups_step_1()
    groups = projected_record_1
    return pl.make_tuple(
        flat_candidates=flat_candidates, groups=groups, stage_record_9=stage_record_9
    )


def _phase_parallel_long_finish_14(config, data):
    """Execute a bounded phase without changing operation order."""
    native_result_13 = _phase_parallel_long_finish_13(config, data)
    sg, xg, cg, ig, vg, kg, hh_g, hl_g, tmp_g, hi_g, nk_g, kth_g, sqz_g = (
        native_result_13.groups
    )
    _long_selection_barrier()
    with pl.section_vector():
        worker = pl.get_block_idx()
        if worker < native_result_13.stage_record_9.rows * config.parts:
            _phase_parallel_long_finish_7(
                pl.make_tuple(
                    config=config,
                    data=data,
                    hh_g=hh_g,
                    hi_g=hi_g,
                    hl_g=hl_g,
                    kg=kg,
                    kth_g=kth_g,
                    nk_g=nk_g,
                    sg=sg,
                    sqz_g=sqz_g,
                    stage_record_9=native_result_13.stage_record_9,
                    tmp_g=tmp_g,
                    vg=vg,
                    worker=worker,
                )
            )
        pl.system.bar_all()
    return pl.make_tuple(
        cg=cg,
        flat_candidates=native_result_13.flat_candidates,
        groups=native_result_13.groups,
        hh_g=hh_g,
        hi_g=hi_g,
        hl_g=hl_g,
        ig=ig,
        kg=kg,
        kth_g=kth_g,
        nk_g=nk_g,
        sg=sg,
        sqz_g=sqz_g,
        stage_record_9=native_result_13.stage_record_9,
        tmp_g=tmp_g,
        vg=vg,
        xg=xg,
    )


def _phase_parallel_long_finish_15(state):
    """Execute a bounded phase without changing operation order."""
    with pl.section_vector():
        worker = pl.get_block_idx()
        if worker < state.stage_record_9.rows * state.config.parts:
            native_result_10 = _phase_parallel_long_finish_10(
                state.config,
                state.hh_g,
                state.hl_g,
                state.kg,
                state.sg,
                state.stage_record_9,
                state.tmp_g,
                worker,
            )
            native_result_12 = _phase_parallel_long_finish_12(
                pl.make_tuple(
                    begin=native_result_10.begin,
                    cg=state.cg,
                    config=state.config,
                    data=state.data,
                    groups=state.groups,
                    hi_g=state.hi_g,
                    ig=state.ig,
                    kth_g=state.kth_g,
                    native_result_10=native_result_10,
                    nk_g=state.nk_g,
                    sqz_g=state.sqz_g,
                    stage_record_9=state.stage_record_9,
                    vg=state.vg,
                    xg=state.xg,
                )
            )
            _parallel_long_finish_step_12(
                native_result_10.block_count,
                state.cg,
                state.config,
                state.data,
                state.flat_candidates,
                state.stage_record_9.flat_values,
                state.groups,
                native_result_12.part,
                native_result_12.row,
            )


def _phase_parallel_long_finish_16(config, data, native_result_14, worker):
    """Execute a bounded phase without changing operation order."""
    stage_record_12 = _long_shard(
        worker,
        config.parts,
        config.seq_rows,
        native_result_14.stage_record_9.width,
        config.used_q,
        config.used_k,
    )
    source, keys = (native_result_14.sg.current(), native_result_14.kg.current())
    high, low, temp = (
        native_result_14.hh_g.current(),
        native_result_14.hl_g.current(),
        native_result_14.tmp_g.current(),
    )
    hi, nk, _kth, _scratch = (
        native_result_14.hi_g.current(),
        native_result_14.nk_g.current(),
        native_result_14.kth_g.current(),
        native_result_14.sqz_g.current(),
    )
    if stage_record_12.visible > native_result_14.stage_record_9.topk:
        _merge_histograms(
            data.histograms,
            high,
            temp,
            stage_record_12.row * config.parts,
            config.parts,
        )
        streaming_pick_high_vf(
            high,
            hi,
            nk,
            stage_record_12.group_4 - native_result_14.stage_record_9.topk + 1,
        )
        hist_clear_vf(low)
        for start in pl.range(
            stage_record_12.begin, stage_record_12.end, STREAMING_SELECTION_CHUNK
        ):
            active = pl.min(STREAMING_SELECTION_CHUNK, stage_record_12.end - start)
            pl.set_validshape(source, [1, active])
            pl.load(source, data.scores, [stage_record_12.row, start])
            hist_loop = (active + 255) // 256
            selection_keys_from_scores(source, keys, hist_loop * 256, active)
            streaming_hist_low_acc_vf(low, temp, hi, keys, hist_loop)
        pl.set_validshape(low, [1, 256])
        pl.store(data.low_histograms, low, [worker, 0])


def parallel_long_finish(data, config):
    native_result_14 = _phase_parallel_long_finish_14(config, data)
    _long_selection_barrier()
    with pl.section_vector():
        worker = pl.get_block_idx()
        if worker < native_result_14.stage_record_9.rows * config.parts:
            _phase_parallel_long_finish_16(config, data, native_result_14, worker)
        pl.system.bar_all()
    _long_selection_barrier()
    _phase_parallel_long_finish_15(
        pl.make_tuple(
            cg=native_result_14.cg,
            config=config,
            data=data,
            flat_candidates=native_result_14.flat_candidates,
            groups=native_result_14.groups,
            hh_g=native_result_14.hh_g,
            hi_g=native_result_14.hi_g,
            hl_g=native_result_14.hl_g,
            ig=native_result_14.ig,
            kg=native_result_14.kg,
            kth_g=native_result_14.kth_g,
            nk_g=native_result_14.nk_g,
            sg=native_result_14.sg,
            sqz_g=native_result_14.sqz_g,
            stage_record_9=native_result_14.stage_record_9,
            tmp_g=native_result_14.tmp_g,
            vg=native_result_14.vg,
            xg=native_result_14.xg,
        )
    )


def _phase_generic_finish_16(cg, config, data, groups, row, stage_record_16):
    """Execute a bounded phase without changing operation order."""
    batch = row // config.seq_rows
    actual = pl.max(0, pl.min(stage_record_16.width, pl.getval(config.used_k, batch)))
    active_q = pl.max(0, pl.min(config.seq_rows, pl.getval(config.used_q, batch)))
    visible = decode_visible(row % config.seq_rows, active_q, actual)
    offset = 0
    if config.flags & 4:
        offset = pl.getval(data.offsets, row)
    _finish_long_tokens(
        data.scores,
        stage_record_16.flat_indices,
        stage_record_16.flat_values,
        groups,
        row,
        visible,
        stage_record_16.topk,
        offset,
    )
    blocks = (visible + 7) // 8
    count = pl.min(config.capacity, blocks)
    length = pl.reinterpret(cg.current(), dtype=I32, shape=[1, 8])
    candidates_write_count(length, count)
    pl.set_validshape(length, [1, 1])
    return pl.make_tuple(blocks=blocks, count=count, length=length, visible=visible)


def _phase_phase_generic_finish_17_17(
    cg, config, data, flat_candidates, groups, ig, sg, stage_record_16, vg, xg
):
    """Execute a bounded phase without changing operation order."""
    pl.system.bar_all()
    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    stage_record_17 = vector_row_bounds(data.plan, stage_record_16.rows)
    for row in pl.range(stage_record_17.value_0, stage_record_17.value_1):
        native_result_16 = _phase_generic_finish_16(
            cg, config, data, groups, row, stage_record_16
        )
        pl.store(config.lengths, native_result_16.length, [row, 0])
        if native_result_16.blocks <= config.capacity:
            out_idx = ig.current()
            emit_candidate_range(out_idx, config.capacity, native_result_16.count)
            pl.set_validshape(out_idx, [1, config.capacity])
            pl.store(flat_candidates, out_idx, [row, 0])
        else:
            for start in pl.range(
                0, native_result_16.visible, STREAMING_SELECTION_CHUNK
            ):
                active = pl.min(
                    STREAMING_SELECTION_CHUNK, native_result_16.visible - start
                )
                src, out = (sg.current(), vg.current())
                pl.set_validshape(src, [1, active])
                pl.load(src, data.scores, [row, start])
                candidates_block_max(
                    src, out, active, start, native_result_16.blocks - 1
                )
                pl.set_validshape(out, [1, (active + 7) // 8])
                pl.store(data.maxima, out, [row, start // 8])
            pl.system.bar_all()
            stage_record_18 = _streaming_selection_split(
                data.maxima, groups, (row, config.capacity, native_result_16.blocks)
            )
            _streaming_selection_write(
                data.maxima,
                flat_candidates,
                stage_record_16.flat_values,
                (sg, xg, cg, ig, vg),
                (row, 0, config.capacity, native_result_16.blocks, stage_record_18.lo),
                False,
            )


def _phase_generic_finish_17(
    cg, config, data, flat_candidates, groups, ig, sg, stage_record_16, vg, xg
):
    """Execute a bounded phase without changing operation order."""
    _phase_phase_generic_finish_17_17(
        cg, config, data, flat_candidates, groups, ig, sg, stage_record_16, vg, xg
    )


def generic_finish(data, config):
    stage_record_16 = _selection_output_views(data)
    flat_candidates = pl.make_tensor(
        data.candidates, [stage_record_16.rows, config.capacity]
    )
    projected_record_2 = _streaming_selection_groups_step_1()
    groups = projected_record_2
    sg, xg, cg, ig, vg, keys_g, hh_g, hl_g, tmp_g, hi_g, nk_g, kth_g, sqz_g = groups
    with pl.section_cube():
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
    with pl.section_vector():
        _phase_generic_finish_17(
            cg, config, data, flat_candidates, groups, ig, sg, stage_record_16, vg, xg
        )


def _phase_phase_empty_empty_outputs_step_15_step_4_18_18(
    candidates, capacity, flags, indices, lengths, plan, values
):
    """Execute a bounded phase without changing operation order."""
    topk = indices.shape[2]
    # TopK needs 512 slots and candidates need at most 2048 slots.
    output_width = 2048
    base = 51072 + 6 * max(256, SELECT_WIDTH) + 4608 + 6 * 8192
    # 3510 MIX+SIMT keeps 8 KiB reserved and at least 32 KiB for Data Cache.
    # SELECT_WIDTH <= 16384: the last tile ends at 215456 B < 216 KiB user UB.
    ig = make_vector_group([1, output_width], pl.DT_INT32, [base], [16])
    vg = make_vector_group(
        [1, output_width], pl.DT_BF16, [base + 4 * output_width], [17]
    )
    lg = make_vector_group([1, 8], pl.DT_INT32, [base + 6 * output_width], [18])
    with pl.section_vector():
        stage_record_19 = vector_row_bounds(plan, indices.shape[0])
        for row in pl.range(stage_record_19.value_0, stage_record_19.value_1):
            oi = ig.current()
            ov = vg.current()
            streaming_selection_fill_padding(oi, ov, topk)
            pl.set_validshape(oi, [1, topk])
            pl.set_validshape(ov, [1, topk])
            pl.store(indices, oi, [row, 0, 0])
            if RETURN_VALUES:
                pl.store(values, ov, [row, 0, 0])
            if flags & 8:
                streaming_selection_fill_padding(oi, ov, capacity)
                pl.set_validshape(oi, [1, capacity])
                pl.store(candidates, oi, [row, 0, 0])
                count = lg.current()
                candidates_write_count(count, 0)
                pl.set_validshape(count, [1, 1])
                pl.store(lengths, count, [row, 0])


def _phase_empty_empty_outputs_step_15_step_4_18(
    candidates, capacity, flags, indices, lengths, plan, values
):
    """Execute a bounded phase without changing operation order."""
    _phase_phase_empty_empty_outputs_step_15_step_4_18_18(
        candidates, capacity, flags, indices, lengths, plan, values
    )


def _empty_empty_outputs_step_15_step_4(
    candidates, capacity, flags, indices, lengths, plan, values
):
    """Execute the step phase in its original operation order."""
    _phase_empty_empty_outputs_step_15_step_4_18(
        candidates, capacity, flags, indices, lengths, plan, values
    )


def _empty_empty_outputs_step_15(
    candidates, capacity, flags, indices, lengths, plan, values
):
    """Execute the step phase in its original operation order."""
    _empty_empty_outputs_step_15_step_4(
        candidates, capacity, flags, indices, lengths, plan, values
    )


def empty_empty_outputs(plan, indices, values, candidates, lengths, capacity, flags):
    _empty_empty_outputs_step_15(
        candidates, capacity, flags, indices, lengths, plan, values
    )


def decode_visible(row, active_q, length):
    visible = 0
    if row < active_q:
        visible = pl.max(0, length - active_q + row + 1)
    return visible
