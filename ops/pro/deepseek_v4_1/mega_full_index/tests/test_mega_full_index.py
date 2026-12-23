# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Precision, determinism and contract tests for PyPTO-Pro mega_full_index."""

from __future__ import annotations
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import torch_npu  # noqa: F401 - registers the torch.npu backend

_TESTS = Path(__file__).resolve().parent
_OP = _TESTS.parent
for _path in (_TESTS, _TESTS / "assets", _OP / "op_kernel"):
    _str = str(_path)
    if _str not in sys.path:
        sys.path.insert(0, _str)
import mega_full_index as op  # noqa: E402
import mega_full_index_golden as golden  # noqa: E402

pytestmark = pytest.mark.soc("950")


def _device():
    dev = torch.device(f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', '0'))}")
    torch.npu.set_device(dev)
    return dev


def _decode_mxfp4(data, scale):
    values = golden.e2m1_nibble_to_fp32(golden.unpack_e2m1_nibbles(data))
    exponents = scale.reshape(*values.shape[:-1], -1).float() - 127
    return values * torch.pow(2.0, exponents).repeat_interleave(32, dim=-1)


def _check_candidates(candidate, length, scores, visible):
    blocks, count = golden.candidate_reference(scores, visible)
    assert int(length) == count
    chosen = candidate[:count].long()
    assert bool((candidate[count:] == -1).all())
    assert chosen.numel() == chosen.unique().numel()
    assert bool(((chosen >= 0) & (chosen < blocks.numel())).all())
    if count == 0:
        return
    assert bool((chosen == blocks.numel() - 1).any())
    if blocks.numel() <= 2048:
        assert torch.equal(chosen.sort().values, torch.arange(blocks.numel()))
    else:
        threshold = blocks.topk(count).values[-1]
        selected = torch.zeros(blocks.numel(), dtype=torch.bool)
        selected[chosen] = True
        assert bool(selected[blocks > threshold].all())
        assert bool((blocks[chosen] >= threshold).all())


def _prepare_case_step_1(
    active_q, kv, offset, padded, permute, runtime_lengths, scenario, seq, storage_mode
):
    """Execute the step phase in its original operation order."""
    opts = {"active_q": active_q} if active_q is not None else {}
    inp = golden.make_inputs(
        seq, kv, scenario=scenario, permute=permute, padded_stride=padded, **opts
    )
    if offset:
        inp["output_idx_offset"] = (
            torch.arange(seq, dtype=torch.int32, device=inp["x"].device) + 17
        )[:, None]
    if runtime_lengths is not None:
        aq, uk = runtime_lengths
        inp["seqused_q"].fill_(aq)
        inp["seqused_k"].fill_(uk)
        inp["cache_index"].fill_(-1)
    if scenario == "negative":
        inp["cache_index"][0] = -1
        inp["cache_index"][-1] = inp["cache_index"][1]
    initial_data = inp["k_cache"].cpu().clone()
    initial_scale = None
    if storage_mode == 0:
        data, scale = golden.unpack_cache(inp["k_cache"])
        inp["k_cache"], inp["k_scale_cache"] = (data.npu(), scale.npu())
        initial_data = inp["k_cache"].cpu().clone()
        initial_scale = inp["k_scale_cache"].cpu().clone()
    q = torch.empty((seq, 32, 64), dtype=torch.uint8, device=inp["x"].device)
    dq = torch.empty((seq, 32, 2, 2), dtype=torch.uint8, device=q.device)
    return (dq, initial_data, initial_scale, inp, q)


def _prepare_case(
    seq,
    kv,
    storage_mode=1,
    return_value=False,
    scenario="random",
    active_q=None,
    permute=False,
    padded=False,
    offset=False,
    runtime_lengths=None,
):
    dq, initial_data, initial_scale, inp, q = _prepare_case_step_1(
        active_q,
        kv,
        offset,
        padded,
        permute,
        runtime_lengths,
        scenario,
        seq,
        storage_mode,
    )
    w = torch.empty((seq, 32), dtype=torch.float32, device=q.device)
    stage = op.prepare_mega_full_index(
        **inp,
        softmax_scale=1.0 / 64.0,
        norm_eps=1e-20,
        storage_mode=storage_mode,
        return_value=return_value,
        q=q,
        descale_q=dq,
        w=w,
    )
    return SimpleNamespace(
        seq=seq,
        kv=kv,
        inputs=inp,
        stage=stage,
        return_value=return_value,
        storage_mode=storage_mode,
        initial_data=initial_data,
        initial_scale=initial_scale,
    )


def _check_case_step_2(case):
    """Execute the step phase in its original operation order."""
    seq = case.seq
    inp = case.inputs
    out = case.stage.run()
    torch.npu.synchronize()
    assert len(out) == 8
    assert out[3] is inp["k_cache"]
    return (inp, out, seq)


def _check_case_step_3(case, inp, out, seq):
    """Execute the step phase in its original operation order."""
    q, dq, w, k_cache, indices, values, candidates, lengths = out
    assert q.shape == (seq, 32, 64) and q.dtype == torch.uint8
    assert dq.shape == (seq, 32, 2, 2) and dq.dtype == torch.uint8
    assert w.shape == (seq, 32) and w.dtype == torch.float32
    assert indices.shape == (seq, 1, 512) and indices.dtype == torch.int32
    assert candidates.shape == (seq, 1, 2048) and candidates.dtype == torch.int32
    assert lengths.shape == (seq, 1) and lengths.dtype == torch.int32
    if case.return_value:
        assert values.shape == (seq, 1, 512) and values.dtype == torch.bfloat16
    else:
        assert values.shape == (0,) and values.dtype == torch.bfloat16
    q_ref, dq_ref = golden.query_reference(inp)
    actual_q = _decode_mxfp4(q.cpu(), dq.cpu())
    return SimpleNamespace(
        actual_q=actual_q,
        candidates=candidates,
        dq_ref=dq_ref,
        indices=indices,
        lengths=lengths,
        q_ref=q_ref,
        values=values,
        w=w,
    )


def _check_case_step_4(case, inp, out, seq):
    """Execute the step phase in its original operation order."""
    phase_3 = _check_case_step_3(case, inp, out, seq)
    return (phase_3.actual_q, phase_3.candidates, phase_3.dq_ref, phase_3)


def _check_case_step_5(case, inp, out, seq):
    """Execute the step phase in its original operation order."""
    actual_q, candidates, dq_ref, phase_3 = _check_case_step_4(case, inp, out, seq)
    expect_q = _decode_mxfp4(phase_3.q_ref, dq_ref)
    torch.testing.assert_close(actual_q, expect_q, rtol=0.02, atol=0.02)
    w_ref = inp["x"].cpu().float() @ golden.as_nd_cpu(inp["ww"]).float().T / 64
    torch.testing.assert_close(phase_3.w.cpu(), w_ref, rtol=0.02, atol=0.02)
    return (candidates, phase_3.indices, phase_3.lengths, phase_3.values)


def _check_case_step_6_step_1(case):
    """Execute the step phase in its original operation order."""
    inp, out, seq = _check_case_step_2(case)
    candidates, indices, lengths, values = _check_case_step_5(case, inp, out, seq)
    expected_cache = golden.key_cache_reference(
        inp["latent"].cpu(),
        golden.as_nd_cpu(inp["wk"]),
        inp["norm_weight"].cpu(),
        1e-20,
        inp["k_rope_sin"].cpu(),
        inp["k_rope_cos"].cpu(),
        golden.pack_cache(case.initial_data, case.initial_scale)
        if case.initial_scale is not None
        else case.initial_data,
        inp["cache_index"].cpu(),
    )
    actual_cache = (
        golden.pack_cache(inp["k_cache"].cpu(), inp["k_scale_cache"].cpu())
        if inp["k_scale_cache"] is not None
        else inp["k_cache"].cpu()
    )
    assert torch.equal(expected_cache, actual_cache), "K cache/scale mismatch"
    max_k = inp["block_table"].shape[1] * 128
    score = golden.qli_score_reference(case)
    length = score.shape[1]
    active_q = int(inp["seqused_q"].cpu()[0])
    score_buf = (
        case.stage.qli_ws[: seq * max_k * 2]
        .cpu()
        .view(torch.bfloat16)
        .reshape(seq, max_k)
    )
    return SimpleNamespace(
        active_q=active_q,
        candidates=candidates,
        indices=indices,
        inp=inp,
        length=length,
        lengths=lengths,
        out=out,
        score=score,
        score_buf=score_buf,
        seq=seq,
        values=values,
    )


def _check_case_step_6(case):
    """Execute the step phase in its original operation order."""
    phase_1 = _check_case_step_6_step_1(case)
    return SimpleNamespace(
        active_q=phase_1.active_q,
        candidates=phase_1.candidates,
        indices=phase_1.indices,
        inp=phase_1.inp,
        length=phase_1.length,
        lengths=phase_1.lengths,
        out=phase_1.out,
        score=phase_1.score,
        score_buf=phase_1.score_buf,
        seq=phase_1.seq,
        values=phase_1.values,
    )


def _check_case_step_7(case):
    """Execute the step phase in its original operation order."""
    phase_6 = _check_case_step_6(case)
    return (phase_6.active_q, phase_6.candidates, phase_6.indices, phase_6.inp, phase_6)


def _check_case_step_8(phase_6):
    """Execute the step phase in its original operation order."""
    return (
        phase_6.length,
        phase_6.lengths,
        phase_6.out,
        phase_6.score,
        phase_6.score_buf,
    )


def _check_case_step_9_step_2(case, graph, out):
    """Execute the step phase in its original operation order."""
    first = [x.cpu().clone() for x in out]
    case.stage.run()
    torch.npu.synchronize()
    for a, b in zip(first, out):
        assert torch.equal(a, b.cpu())
    if graph:
        expected = [x.cpu().clone() for x in out]
        stream = torch.npu.Stream()
        graph_obj = torch.npu.NPUGraph()
        with torch.npu.graph(graph_obj, stream=stream):
            case.stage.run()
        for _ in range(2):
            graph_obj.replay()
            torch.npu.synchronize()
            for a, b in zip(expected, out):
                assert torch.equal(a, b.cpu())


def _check_case_step_9(case, graph, out):
    """Execute the step phase in its original operation order."""
    _check_case_step_9_step_2(case, graph, out)


def _check_case(case, *, check_values=True, graph=False):
    active_q, candidates, indices, inp, phase_6 = _check_case_step_7(case)
    length, lengths, out, score, score_buf = _check_case_step_8(phase_6)
    offset = inp["output_idx_offset"]
    idx_cpu, cand_cpu, lens_cpu = (indices.cpu(), candidates.cpu(), lengths.cpu())
    val_cpu = phase_6.values.cpu()
    for row in range(phase_6.seq):
        visible = (
            max(0, min(length, length - active_q + row + 1)) if row < active_q else 0
        )
        assert torch.equal(
            score_buf[row, :visible], score[row, :visible].to(torch.bfloat16)
        )
        if visible == 0:
            assert bool((idx_cpu[row, 0] == -1).all())
            assert int(lens_cpu[row, 0]) == 0
            assert bool((cand_cpu[row, 0] == -1).all())
            if case.return_value:
                assert bool((val_cpu[row, 0] == float("-inf")).all())
            continue
        selected = (
            score[row, :visible]
            .float()
            .argsort(descending=True, stable=True)[:512]
            .sort()
            .values
        )
        row_offset = 0 if offset is None else int(offset.cpu()[row, 0])
        expected = torch.full((512,), -1, dtype=torch.int32)
        expected[: selected.numel()] = selected.to(torch.int32) + row_offset
        assert torch.equal(idx_cpu[row, 0], expected), f"TopK mismatch row {row}"
        if case.return_value and check_values:
            expected_values = torch.full((512,), float("-inf"), dtype=torch.bfloat16)
            expected_values[: selected.numel()] = score[row, selected].to(
                torch.bfloat16
            )
            assert torch.equal(val_cpu[row, 0], expected_values), (
                f"values mismatch row {row}"
            )
        _check_candidates(cand_cpu[row, 0], lens_cpu[row, 0], score[row], visible)
    _check_case_step_9(case, graph, out)
    return case


def test_s8_kv8192_mode1_index_only():
    _check_case(_prepare_case(8, 8192, storage_mode=1, return_value=False))


def test_s8_kv8192_mode1_values():
    _check_case(_prepare_case(8, 8192, storage_mode=1, return_value=True))


def test_s8_kv8192_mode0_negative_duplicate():
    _check_case(
        _prepare_case(8, 8192, storage_mode=0, return_value=False, scenario="negative")
    )


def test_s6_kv16384_mode1_padded_permute():
    _check_case(
        _prepare_case(
            6, 16384, storage_mode=1, return_value=True, permute=True, padded=True
        )
    )


def test_s8_kv8191_mode1_active3():
    _check_case(_prepare_case(8, 8191, storage_mode=1, active_q=3))


def test_s8_kv8192_mode1_empty_kv():
    _check_case(_prepare_case(8, 8192, storage_mode=1, runtime_lengths=(0, 0)))


def test_s16_kv8192_mode1_offset_graph():
    _check_case(_prepare_case(16, 8192, storage_mode=1, offset=True), graph=True)


def test_s8_kv131073_mode1_long_candidates():
    _check_case(_prepare_case(8, 131073, storage_mode=1, return_value=False))


def test_long_kv_graph_replay_reads_current_lengths():
    case = _prepare_case(8, 131073, return_value=True, offset=True)
    inputs = case.inputs
    inputs["x"].zero_()
    outputs = case.stage.run()
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        case.stage.run()
    for active_q, used_k in ((3, 131073), (0, 0), (2, 200)):
        inputs["seqused_q"].fill_(active_q)
        inputs["seqused_k"].fill_(used_k)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        indices, values, candidates, lengths = (tensor.cpu() for tensor in outputs[4:])
        offsets = inputs["output_idx_offset"].cpu()
        for row in range(case.seq):
            visible = max(used_k - active_q + row + 1, 0) if row < active_q else 0
            token_count = min(visible, 512)
            expected = torch.arange(token_count, dtype=torch.int32) + offsets[row, 0]
            assert torch.equal(indices[row, 0, :token_count], expected)
            assert bool((indices[row, 0, token_count:] == -1).all())
            assert bool((values[row, 0, :token_count] == 0).all())
            assert bool((values[row, 0, token_count:] == float("-inf")).all())
            _check_candidates(
                candidates[row, 0], lengths[row, 0], torch.zeros(visible), visible
            )


@pytest.fixture(name="validation_inputs", scope="module")
def _validation_inputs():
    _device()
    return golden.make_inputs(8, 129)


def _prepare_from_inputs(inputs, **options):
    return op.prepare_mega_full_index(
        **inputs, softmax_scale=1.0 / 64.0, norm_eps=1e-20, **options
    )


@pytest.mark.parametrize(
    "name",
    (
        "x",
        "qr",
        "descale_qr",
        "descale_wqb",
        "q_rope_sin",
        "q_rope_cos",
        "latent",
        "norm_weight",
        "k_rope_sin",
        "k_rope_cos",
        "cache_index",
        "cu_seqlens_q",
        "block_table",
    ),
)
def test_reject_noncontiguous_input(validation_inputs, name):
    inputs = dict(validation_inputs)
    tensor = inputs[name]
    inputs[name] = torch.empty(
        (*tensor.shape, 2), dtype=tensor.dtype, device=tensor.device
    )[..., 0]
    with pytest.raises(ValueError, match=f"{name} must be contiguous"):
        _prepare_from_inputs(inputs)


@pytest.mark.parametrize("name,width", (("k_cache", 64), ("k_scale_cache", 4)))
def test_reject_unaligned_separate_page_stride(validation_inputs, name, width):
    inputs = dict(validation_inputs)
    data, scale = golden.unpack_cache(inputs["k_cache"])
    inputs["k_cache"] = data.to(inputs["x"].device)
    inputs["k_scale_cache"] = scale.to(inputs["x"].device)
    tensor = inputs[name]
    inputs[name] = torch.empty_strided(
        tensor.shape,
        (tensor.stride(0) + 1, *tensor.stride()[1:]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    with pytest.raises(
        ValueError, match=f"{name} page stride must be divisible by {width}"
    ):
        _prepare_from_inputs(inputs, storage_mode=0)


def test_aligned_separate_page_padding():
    case = _prepare_case(8, 129, storage_mode=0, return_value=True)
    for name, width in (("k_cache", 64), ("k_scale_cache", 4)):
        source = case.inputs[name]
        padded = torch.empty_strided(
            source.shape,
            (source.stride(0) + width, *source.stride()[1:]),
            dtype=source.dtype,
            device=source.device,
        )
        padded.copy_(source)
        case.inputs[name] = padded
    case.stage = _prepare_from_inputs(case.inputs, storage_mode=0, return_value=True)
    _check_case(case)


@pytest.mark.parametrize("cube,vector", ((16, 32), (8, 16), (16, 16)))
def test_current_stream_core_limit(cube, vector):
    _device()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=cube, vector_num=vector)
    with torch.npu.stream(stream):
        case = _prepare_case(8, 129, return_value=True)
        assert case.stage.blocks == min(cube, vector // 2)
        _check_case(case)


@pytest.mark.parametrize("kv", (129, 131073))
def test_prepared_run_tracks_stream_limit_changes(kv):
    _device()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=16, vector_num=32)
    with torch.npu.stream(stream):
        case = _prepare_case(8, kv, return_value=True)
        _check_case(case)
        for cube, vector in ((8, 16), (16, 16), (16, 32)):
            torch.npu.set_stream_limit(stream, cube_num=cube, vector_num=vector)
            _check_case(case)
            assert case.stage.blocks == min(cube, vector // 2)


def test_limited_stream_graph_replay():
    _device()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=8, vector_num=16)
    with torch.npu.stream(stream):
        case = _prepare_case(8, 129, return_value=True)
        _check_case(case)
        expected = [tensor.cpu().clone() for tensor in case.stage.outputs]
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            case.stage.run()
        graph.replay()
        torch.npu.synchronize()
        for reference, actual in zip(expected, case.stage.outputs):
            assert torch.equal(reference, actual.cpu())


def test_max_selection_width_empty_outputs():
    _check_case(_prepare_case(8, 16384, return_value=True, runtime_lengths=(0, 0)))
