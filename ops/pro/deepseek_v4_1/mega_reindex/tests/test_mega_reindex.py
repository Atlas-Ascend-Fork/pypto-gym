# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run directly or with pytest on an Ascend 950."""

import csv
from functools import lru_cache
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple

import pytest
import torch
import torch_npu

from assets.gen_golden import front_inputs, golden_front, golden_tail, make_keys
from assets.mega_reindex_precision import assert_indices

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from op_kernel import mega_reindex as api

pytestmark = [pytest.mark.soc("950"), pytest.mark.jit_only]


class DeviceWeights(NamedTuple):
    wqa: torch.Tensor
    descale_wqa: torch.Tensor
    ww: torch.Tensor
    gamma: torch.Tensor
    wqb: torch.Tensor
    descale_wqb: torch.Tensor


def _expected(inputs):
    return golden_tail(*inputs[:10], page_size=inputs[10], table=inputs[11])


@lru_cache(maxsize=1)
def _device_weights():
    _, wa, sa, ww, gamma, wb, sb, _ = front_inputs()
    wqa, descale_wqa = api.prepare_wqa_nz(wa.npu(), sa.npu())
    wqb, descale_wqb = api.prepare_wqb_nz(wb.npu(), sb.npu())
    return DeviceWeights(
        wqa, descale_wqa.view(torch.uint8), api.prepare_weight_nz(ww.npu()), gamma.npu(), wqb,
        descale_wqb.view(torch.uint8),
    )


def _case(
    batch=1,
    seq=8,
    capacity=8192,
    topk=512,
    *,
    page_size=0,
    table=None,
    candidate_rows=None,
    valid_q=None,
    valid_k=None,
    spaced_pages=False,
):
    rows = batch * seq
    x, *_, rope = front_inputs()
    row_ids = torch.arange(rows) % x.shape[0]
    args = (x[row_ids].npu(), *_device_weights(), rope[row_ids].npu())
    usedq = torch.tensor(valid_q if valid_q is not None else [seq] * batch, dtype=torch.int32)
    usedk = torch.tensor(valid_k if valid_k is not None else [capacity] * batch, dtype=torch.int32)
    if candidate_rows is None:
        candidate_rows = [torch.arange(capacity // 8, dtype=torch.int32)] * rows
    counts = torch.tensor([row.numel() for row in candidate_rows], dtype=torch.int32)
    blocks = torch.full((rows, 1, 2048), -1, dtype=torch.int32)
    for row, entries in enumerate(candidate_rows):
        blocks[row, 0, : counts[row]] = entries
    options = dict(
        topk=topk, candidate_block_indices=blocks.npu(), candidate_block_length=counts[:, None].npu(),
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32).mul(seq).npu(), seqused_q=usedq.npu(),
        seqused_k=usedk.npu(),
    )
    if page_size:
        physical_pages = int(table.max()) + 1
        payload, scales = make_keys(physical_pages * page_size)
        records = page_size // 8
        packed = torch.cat(
            (payload.reshape(physical_pages, records, 512), scales.reshape(physical_pages, records, 32)), dim=-1
        )
        if spaced_pages:
            backing = packed.new_zeros((physical_pages, records + 1, 544)).npu()
            backing[:, :records] = packed.npu()
            packed = backing[:, :records]
        else:
            packed = packed.npu()
        options.update(layout_k="PA_BBND", k=packed, block_table=table.npu())
    else:
        payload, scales = make_keys(batch * capacity)
        options.update(
            key=payload.npu(), descale_key=scales.npu(),
            cu_seqlens_k=torch.arange(batch + 1, dtype=torch.int32).mul(capacity).npu(),
        )
    golden_args = (batch, seq, capacity, topk, payload, scales, blocks, counts, usedq, usedk, page_size, table)
    return args, options, golden_args


def _assert_results(output, tail, expected):
    assert output is tail.indices
    assert_indices(output, expected["indices"], tail)
    for name in ("q", "q_scale", "score", "block_mask", "visible_lengths"):
        torch.testing.assert_close(getattr(tail, name).cpu(), expected[name], atol=0, rtol=0, msg=name)


def _run(args, options, golden_args, *, workspace_capacity=None):
    batch, seq, capacity, topk = golden_args[:4]
    expected = _expected(golden_args)
    front = api.FrontWorkspace(batch * seq, args[0].device)
    tail = api.MegaReindexTailWorkspace(batch * seq, workspace_capacity or capacity, args[0].device, topk=topk)
    options = dict(options, front_workspace=front, tail_workspace=tail)
    tail.score.fill_(37)
    output = api.mega_reindex(*args, **options)
    _assert_results(output, tail, expected)
    return options, tail, expected


def _replay_graph(args, options, stream, tail, expected):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output = api.mega_reindex(*args, **options)
    tail.indices.fill_(97)
    tail.score.fill_(53)
    graph.replay()
    torch.npu.synchronize()
    _assert_results(output, tail, expected)


def _quota_replays(args, options, tail, expected):
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for cube in (2, 8, 28, 32):
            torch.npu.set_stream_limit(stream, cube_num=cube, vector_num=2 * cube)
            output = api.mega_reindex(*args, **options)
            _assert_results(output, tail, expected)
            if cube == 28:
                _replay_graph(args, options, stream, tail, expected)
    stream.synchronize()


def test_public_indices():
    args, options, golden_args = _case()
    front = api.FrontWorkspace(8, args[0].device)
    tail = api.MegaReindexTailWorkspace(8, 8192, args[0].device)
    backing = front.w_raw.new_full((front.w_raw.numel() + 512,), 113)
    front.w_raw = backing[:-512].view_as(front.w_raw)
    expected_front, _, _ = golden_front()
    for count in (1024, 0, 1024):
        options["candidate_block_length"].fill_(count)
        golden_args[7].fill_(count)
        output = api.mega_reindex(*args, **options, front_workspace=front, tail_workspace=tail)
        _assert_results(output, tail, _expected(golden_args))
        for name, expected in expected_front.items():
            torch.testing.assert_close(getattr(front, name).cpu(), expected, atol=0, rtol=0, msg=name)
        assert (backing[-512:].cpu() == 113).all()


def test_tnd_smoke():
    args, options, golden_args = _case()
    options, tail, expected = _run(args, options, golden_args)
    _quota_replays(args, options, tail, expected)
    native = torch.float8_e8m0fnu
    args = (*args[:2], args[2].view(native), *args[3:6], args[6].view(native), args[7])
    options["descale_key"] = options["descale_key"].view(native)
    _assert_results(api.mega_reindex(*args, **options), tail, expected)
    _run(*_case(256, 2, 512))


def test_paged_layouts():
    for page in (16, 64, 128, 1024):
        generator = torch.Generator().manual_seed(900 + page)
        table = torch.randperm(8192 // page, generator=generator).int()[None]
        blocks = torch.arange(1024, dtype=torch.int32)
        candidates = [blocks, blocks.flip(0), blocks[::2], blocks[:0], blocks[::3], blocks, blocks, blocks]
        _run(
            *_case(
                page_size=page, table=table, candidate_rows=candidates, valid_q=[6], valid_k=[8189], spaced_pages=True
            )
        )


def test_paged_batch():
    generator = torch.Generator().manual_seed(2026)
    table = torch.randperm(128, generator=generator).int().reshape(2, 64)
    args, options, golden_args = _case(2, 6, page_size=128, table=table, valid_q=[6, 4], valid_k=[8192, 8001])
    options, tail, expected = _run(args, options, golden_args)
    _quota_replays(args, options, tail, expected)


def test_long_pa():
    device = _device_weights()[0].device
    for capacity in (8192, 11999, 16384, 1048576, 1048704):
        tail = api.MegaReindexTailWorkspace(8, capacity, device)
        storage = min(capacity, 16384)
        assert tail.kv_s == capacity
        assert tail.storage_kv_s == storage
        assert tail.score.shape == (8, (storage + 255) // 256 * 256)
    for capacity in (1048576, 1048704):
        last = capacity // 8 - 1
        candidates = []
        for row, count in enumerate((128, 128, 64, 64, 0, 1, 80, 80)):
            entries = (torch.arange(count, dtype=torch.int32) * 337 + 9) % last
            if count:
                entries[0] = last
            candidates.append(entries.flip(0) if row % 4 == 2 else entries)
        table = (torch.arange(capacity // 128, dtype=torch.int32) % 64)[None]
        args, options, golden_args = _case(
            capacity=capacity, page_size=128, table=table, candidate_rows=candidates, valid_k=[capacity - 2]
        )
        for workspace_capacity in (16384, capacity):
            _, tail, _ = _run(args, options, golden_args, workspace_capacity=workspace_capacity)
            mapping = tail.pa_map.cpu()[:, :2048]
            for row, entries in enumerate(candidates):
                torch.testing.assert_close(mapping[row, :entries.numel()], entries.sort().values, atol=0, rtol=0)
                assert (mapping[row, entries.numel():] == torch.iinfo(torch.int32).max).all()


def test_paged_score_tail():
    for page, capacity in ((128, 8320), (64, 8256)):
        pages = torch.arange(capacity // page, dtype=torch.int32)
        physical_pages = 8192 // page
        table = torch.stack((pages % physical_pages, (pages * 5 + 7) % physical_pages))
        blocks = torch.arange(capacity // 8, dtype=torch.int32)
        candidates = [(blocks + row * 17) % blocks.numel() for row in range(4)]
        _run(
            *_case(
                2, 2, capacity, 64, page_size=page, table=table, candidate_rows=candidates,
                valid_k=[capacity - 3, capacity],
            )
        )


def test_cross_layer_pa_cache():
    batch, seq, capacity, topk = 16, 6, 32768, 64
    rows = batch * seq
    logical_pages = torch.arange(capacity // 128, dtype=torch.int32)
    table = (logical_pages[None] * 3 + torch.arange(batch, dtype=torch.int32)[:, None]) % 8
    candidates = torch.arange(80, dtype=torch.int32) * 7 + 16
    args, options, golden_args = _case(
        batch, seq, capacity, topk, page_size=128, table=table, candidate_rows=[candidates] * rows,
    )
    device = args[0].device
    options["front_workspace"] = api.FrontWorkspace(rows, device)
    previous = api.MegaReindexTailWorkspace(rows, capacity, device, topk=topk)
    current = api.MegaReindexTailWorkspace(rows, capacity, device, topk=topk)
    expected = _expected(golden_args)

    output = api.mega_reindex(*args, **options, tail_workspace=previous, pa_cache_revision=0)
    _assert_results(output, previous, expected)
    output = api.mega_reindex(*args, **options, tail_workspace=previous, pa_cache_revision=0)
    _assert_results(output, previous, expected)

    blocks = golden_args[6].clone()
    blocks[:, 0, 64:80] = torch.arange(16, dtype=torch.int32) * 11 + 640
    updated_options = dict(options, candidate_block_indices=blocks.npu())
    updated_golden = (*golden_args[:6], blocks, *golden_args[7:])
    expected = _expected(updated_golden)
    output = api.mega_reindex(
        *args, **updated_options, tail_workspace=current, pa_cache_revision=0, prior_pa_workspace=previous,
    )
    _assert_results(output, current, expected)
    assert (current.pa_reused[::2, :80].cpu().sum(dim=1) == 64).all()

    output = api.mega_reindex(*args, **updated_options, tail_workspace=current, pa_cache_revision=1)
    _assert_results(output, current, expected)


def test_independent_cache_invalidation():
    batch, seq, capacity = 16, 6, 32768
    table = torch.arange(256, dtype=torch.int32).repeat(batch, 1) % 19
    gen = torch.Generator().manual_seed(781)
    candidates = [
        torch.randperm(4095, generator=gen, dtype=torch.int32)[:2048].sort().values for _ in range(batch * seq)
    ]
    args, options, golden = _case(batch, seq, capacity, 512, page_size=128, table=table, candidate_rows=candidates)
    device = args[0].device
    tail = api.MegaReindexTailWorkspace(batch * seq, capacity, device, topk=512)
    options.update(front_workspace=api.FrontWorkspace(batch * seq, device), tail_workspace=tail, pa_cache_revision=1)
    expected = _expected(golden)
    for _ in range(2):
        _assert_results(api.mega_reindex(*args, **options), tail, expected)
    # A normal tensor's version changes even when its storage address is stable.
    changed = (table + 5) % 19
    options["block_table"].copy_(changed)
    expected = _expected((*golden[:-1], changed))
    _assert_results(api.mega_reindex(*args, **options), tail, expected)


def test_single_launch():
    args, options, golden_args = _case()
    options, tail, expected = _run(args, options, golden_args)
    profiler = torch_npu.profiler
    with TemporaryDirectory() as traces:
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(traces),
        ):
            output = api.mega_reindex(*args, **options)
            torch.npu.synchronize()
        (details,) = Path(traces).rglob("kernel_details.csv")
        with details.open() as stream:
            tasks = list(csv.DictReader(stream))
        assert len(tasks) == 1 and "mega_reindex" in tasks[0]["Name"].lower()
    _assert_results(output, tail, expected)


def main():
    test_public_indices()
    test_tnd_smoke()
    test_paged_layouts()
    test_paged_batch()
    test_long_pa()
    test_paged_score_tail()
    test_cross_layer_pa_cache()
    test_independent_cache_invalidation()
    test_single_launch()


if __name__ == "__main__":
    main()
