# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full Index QLI view construction and phase dispatch."""

from typing import TYPE_CHECKING

import pypto_pro.language as pl

try:
    from . import mega_qli_config as qli_config_ops
    from . import mega_qli_score as scoring_ops
    from . import mega_qli_selection as selection_ops
except ImportError:
    import mega_qli_config as qli_config_ops
    import mega_qli_score as scoring_ops
    import mega_qli_selection as selection_ops
empty_empty_outputs = selection_ops.empty_empty_outputs
generic_finish = selection_ops.generic_finish
generic_score_generic = scoring_ops.generic_score_generic
parallel_long_finish = selection_ops.parallel_long_finish
BF = qli_config_ops.BF
E8 = qli_config_ops.E8
F32 = qli_config_ops.F32
F4 = qli_config_ops.F4
I32 = qli_config_ops.I32
U32 = qli_config_ops.U32
if TYPE_CHECKING:
    SELECT_WIDTH = 0


def _run_qli_phase_step_70(state):
    """Execute the step phase in its original operation order."""
    generic_score_generic(
        pl.make_tuple(
            q=state.q,
            k=state.k,
            weights=state.weights,
            qs=state.qs,
            ks=state.ks,
            plan=state.plan,
            used_q=state.used_q,
            used_k=state.used_k,
            table=state.table,
            scores=state.scores,
            max_q=state.data.max_q,
            batches=state.data.batches,
            offsets=state.offsets,
        ),
        pl.make_tuple(
            final_idx=state.indices,
            final_val=state.values,
            candidates=state.candidates,
            lengths=state.lengths,
            k_page_stride=state.config.k_page_stride,
            ks_page_stride=state.config.ks_page_stride,
            k_stride=state.config.k_stride,
            ks_stride=state.config.ks_stride,
            capacity=state.config.capacity,
            vector_workers=state.config.vector_workers,
            flags=state.config.flags,
            page_size=state.config.page_size,
            cmp_ratio=state.config.cmp_ratio,
        ),
    )


def _run_qli_phase_step_72(config, data, k, q):
    """Execute the step phase in its original operation order."""
    q = pl.make_tensor(pl.make_ptr(q, F4), [data.rows * 32, 128], [128, 1], dtype=F4)
    k = pl.make_tensor(
        pl.make_ptr(k, F4), [config.k_rows, 128], [config.k_stride * 2, 1], dtype=F4
    )
    weights = pl.make_tensor(
        pl.make_ptr(data.w, F32), [data.rows, 32], [32, 1], dtype=F32
    )
    return pl.make_tuple(
        candidates=data.candidates,
        indices=data.indices,
        k=k,
        lengths=data.lengths,
        plan=data.plan,
        q=q,
        table=data.table,
        used_k=data.used_k,
        values=data.values,
        weights=weights,
    )


def _run_qli_phase_step_74(config, data, ks, phase_72, qs):
    """Execute the step phase in its original operation order."""
    plan = phase_72.plan
    qs = pl.make_tensor(
        pl.make_ptr(qs, E8), [data.rows * 32, 2, 2], [4, 2, 1], dtype=E8
    )
    ks = pl.make_tensor(
        pl.make_ptr(ks, E8), [config.s_rows, 2, 2], [config.ks_stride, 2, 1], dtype=E8
    )
    plan = pl.make_tensor(pl.make_ptr(plan, I32), [config.plan_elems], [1], dtype=I32)
    return pl.make_tuple(
        ks=ks,
        lengths=phase_72.lengths,
        plan=plan,
        q=phase_72.q,
        qs=qs,
        table=phase_72.table,
        used_k=phase_72.used_k,
        values=phase_72.values,
        weights=phase_72.weights,
    )


def _run_qli_phase_step_76(config, data, ks, phase_72, qs, used_q):
    """Execute the step phase in its original operation order."""
    projected_record_24 = _run_qli_phase_step_74(config, data, ks, phase_72, qs)
    phase_74 = projected_record_24
    table = phase_74.table
    used_k = phase_74.used_k
    used_q = pl.make_tensor(pl.make_ptr(used_q, I32), [data.batches], [1], dtype=I32)
    used_k = pl.make_tensor(pl.make_ptr(used_k, I32), [data.batches], [1], dtype=I32)
    table = pl.make_tensor(
        pl.make_ptr(table, I32),
        [data.batches, config.table_cols],
        [config.table_cols, 1],
        dtype=I32,
    )
    return pl.make_tuple(
        ks=projected_record_24.ks,
        lengths=projected_record_24.lengths,
        plan=projected_record_24.plan,
        q=phase_74.q,
        qs=phase_74.qs,
        table=table,
        used_k=used_k,
        used_q=used_q,
        values=phase_74.values,
        weights=phase_74.weights,
    )


def _run_qli_phase_step_78(config, data, indices, ks, phase_72, qs, used_q):
    """Execute the step phase in its original operation order."""
    phase_76 = _run_qli_phase_step_76(config, data, ks, phase_72, qs, used_q)
    values = phase_76.values
    offsets = pl.make_tensor(
        pl.make_ptr(data.offset, I32), [data.rows, 1], [1, 1], dtype=I32
    )
    indices = pl.make_tensor(
        pl.make_ptr(indices, I32),
        [data.rows, 1, config.topk],
        [config.topk, config.topk, 1],
        dtype=I32,
    )
    values = pl.make_tensor(
        pl.make_ptr(values, BF),
        [data.rows, 1, config.topk],
        [config.topk, config.topk, 1],
        dtype=BF,
    )
    return pl.make_tuple(
        indices=indices,
        ks=phase_76.ks,
        lengths=phase_76.lengths,
        offsets=offsets,
        plan=phase_76.plan,
        q=phase_76.q,
        qs=phase_76.qs,
        table=phase_76.table,
        used_k=phase_76.used_k,
        used_q=phase_76.used_q,
        values=values,
        weights=phase_76.weights,
    )


def _run_qli_phase_step_80(candidates, config, data, phase_78):
    """Execute the step phase in its original operation order."""
    lengths = phase_78.lengths
    candidates = pl.make_tensor(
        pl.make_ptr(candidates, I32),
        [data.rows, 1, pl.max(1, config.capacity)],
        [pl.max(1, config.capacity), pl.max(1, config.capacity), 1],
        dtype=I32,
    )
    lengths = pl.make_tensor(
        pl.make_ptr(lengths, I32), [data.rows, 1], [1, 1], dtype=I32
    )
    return pl.make_tuple(
        candidates=candidates,
        indices=phase_78.indices,
        ks=phase_78.ks,
        lengths=lengths,
        offsets=phase_78.offsets,
        plan=phase_78.plan,
        q=phase_78.q,
        qs=phase_78.qs,
        table=phase_78.table,
        used_k=phase_78.used_k,
        used_q=phase_78.used_q,
        values=phase_78.values,
        weights=phase_78.weights,
    )


def _run_qli_phase_step_81(config, data, k, ks, q, qs, used_q):
    """Execute the step phase in its original operation order."""
    projected_record_25 = _run_qli_phase_step_72(config, data, k, q)
    phase_72 = projected_record_25
    phase_78 = _run_qli_phase_step_78(
        config, data, projected_record_25.indices, ks, phase_72, qs, used_q
    )
    phase_80 = _run_qli_phase_step_80(
        projected_record_25.candidates, config, data, phase_78
    )
    return pl.make_tuple(
        candidates=phase_80.candidates,
        indices=phase_80.indices,
        k=projected_record_25.k,
        ks=phase_80.ks,
        phase_80=phase_80,
    )


def _run_qli_phase_step_83(config, data):
    """Execute the step phase in its original operation order."""
    stage_record_60 = _run_qli_phase_step_81(
        config, data, data.k, data.ks, data.q, data.qs, data.used_q
    )
    scores = pl.make_tensor(
        pl.make_ptr(pl.addptr(data.workspace, config.ws_scores), BF),
        [data.rows, config.score_cols],
        [config.score_cols, 1],
        dtype=BF,
    )
    _index_map = pl.make_tensor(
        pl.make_ptr(pl.addptr(data.workspace, config.ws_index_map), I32),
        [data.rows, config.score_cols],
        [config.score_cols, 1],
        dtype=I32,
    )
    return pl.make_tuple(
        candidates=stage_record_60.candidates,
        indices=stage_record_60.indices,
        k=stage_record_60.k,
        ks=stage_record_60.ks,
        lengths=stage_record_60.phase_80.lengths,
        offsets=stage_record_60.phase_80.offsets,
        plan=stage_record_60.phase_80.plan,
        q=stage_record_60.phase_80.q,
        qs=stage_record_60.phase_80.qs,
        scores=scores,
        table=stage_record_60.phase_80.table,
        used_k=stage_record_60.phase_80.used_k,
        used_q=stage_record_60.phase_80.used_q,
        values=stage_record_60.phase_80.values,
        weights=stage_record_60.phase_80.weights,
    )


def _phase_phase_run_qli_phase_step_86_step_7_33_23(config, data, phase_83):
    """Execute a bounded phase without changing operation order."""
    partial_values = pl.make_tensor(
        pl.make_ptr(pl.addptr(data.workspace, config.ws_partial), BF),
        [data.rows, config.aux_cols],
        [config.aux_cols, 1],
        dtype=BF,
    )
    all_empty = pl.const(0, pl.DT_INT64)
    if config.flags & 32:
        all_empty = pl.const(1, pl.DT_INT64)
        for batch in pl.range(data.batches):
            if (
                pl.getval(phase_83.used_q, batch) > 0
                and pl.getval(phase_83.used_k, batch) > 0
            ):
                all_empty = 0
    return pl.make_tuple(all_empty=all_empty, partial_values=partial_values)


def _phase_run_qli_phase_step_86_step_7_33(config, data, phase_83):
    """Execute a bounded phase without changing operation order."""
    native_result_23 = _phase_phase_run_qli_phase_step_86_step_7_33_23(
        config, data, phase_83
    )
    all_empty = native_result_23.all_empty
    partial_values = native_result_23.partial_values
    return pl.make_tuple(all_empty=all_empty, partial_values=partial_values)


def _run_qli_phase_step_86_step_7(config, data, phase_83):
    """Execute the step phase in its original operation order."""
    native_result_33 = _phase_run_qli_phase_step_86_step_7_33(config, data, phase_83)
    return pl.make_tuple(
        all_empty=native_result_33.all_empty,
        lengths=phase_83.lengths,
        offsets=phase_83.offsets,
        partial_values=native_result_33.partial_values,
        plan=phase_83.plan,
        q=phase_83.q,
        qs=phase_83.qs,
    )


def _phase_run_qli_phase_34(
    config, data, phase_83, projected_record_26, projected_record_27
):
    """Execute a bounded phase without changing operation order."""
    _run_qli_phase_step_70(
        pl.make_tuple(
            candidates=projected_record_26.candidates,
            config=config,
            data=data,
            indices=projected_record_26.indices,
            k=projected_record_26.k,
            ks=projected_record_26.ks,
            lengths=projected_record_27.lengths,
            offsets=projected_record_27.offsets,
            plan=projected_record_27.plan,
            q=projected_record_27.q,
            qs=projected_record_27.qs,
            scores=phase_83.scores,
            table=phase_83.table,
            used_k=phase_83.used_k,
            used_q=phase_83.used_q,
            values=phase_83.values,
            weights=phase_83.weights,
        )
    )


def _selection_geometry(data, config, phase_83, projected_record_27):
    return pl.make_tuple(
        lengths=projected_record_27.lengths,
        capacity=config.capacity,
        used_q=phase_83.used_q,
        used_k=phase_83.used_k,
        seq_rows=data.rows // data.batches,
        parts=config.selection_parts,
        flags=config.flags,
    )


def _selection_operands(phase_83, projected_record_26, projected_record_27):
    return pl.make_tuple(
        scores=phase_83.scores,
        plan=projected_record_27.plan,
        maxima=projected_record_27.partial_values,
        offsets=projected_record_27.offsets,
        indices=projected_record_26.indices,
        values=phase_83.values,
        candidates=projected_record_26.candidates,
    )


def _parallel_selection(
    data, config, phase_83, projected_record_26, projected_record_27
):
    selection = _selection_operands(phase_83, projected_record_26, projected_record_27)
    participants = data.rows * config.selection_parts
    histograms = pl.make_tensor(
        pl.make_ptr(pl.addptr(data.workspace, config.histogram_offset), U32),
        [participants, 256],
        [256, 1],
        dtype=U32,
    )
    low_histograms = pl.make_tensor(
        pl.make_ptr(
            pl.addptr(data.workspace, config.histogram_offset + participants * 1024),
            U32,
        ),
        [participants, 256],
        [256, 1],
        dtype=U32,
    )
    parallel_long_finish(
        pl.make_tuple(
            scores=selection.scores,
            maxima=selection.maxima,
            histograms=histograms,
            low_histograms=low_histograms,
            offsets=selection.offsets,
            indices=selection.indices,
            values=selection.values,
            candidates=selection.candidates,
        ),
        _selection_geometry(data, config, phase_83, projected_record_27),
    )


def _single_worker_selection(
    data, config, phase_83, projected_record_26, projected_record_27
):
    generic_finish(
        _selection_operands(phase_83, projected_record_26, projected_record_27),
        _selection_geometry(data, config, phase_83, projected_record_27),
    )


def _finish_index_selection(
    data, config, phase_83, projected_record_26, projected_record_27
):
    if config.selection_parts > 1:
        _parallel_selection(
            data, config, phase_83, projected_record_26, projected_record_27
        )
    else:
        _single_worker_selection(
            data, config, phase_83, projected_record_26, projected_record_27
        )


def run_qli_phase(data, config):
    projected_record_26 = _run_qli_phase_step_83(config, data)
    phase_83 = projected_record_26
    projected_record_27 = _run_qli_phase_step_86_step_7(config, data, phase_83)
    if projected_record_27.all_empty:
        empty_empty_outputs(
            projected_record_27.plan,
            projected_record_26.indices,
            phase_83.values,
            projected_record_26.candidates,
            projected_record_27.lengths,
            config.capacity,
            config.flags,
        )
    else:
        _phase_run_qli_phase_34(
            config, data, phase_83, projected_record_26, projected_record_27
        )
        if not SELECT_WIDTH:
            _finish_index_selection(
                data, config, phase_83, projected_record_26, projected_record_27
            )
