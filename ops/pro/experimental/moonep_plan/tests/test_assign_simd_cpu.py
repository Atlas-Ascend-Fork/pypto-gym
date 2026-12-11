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
"""Actual integer slow-helper equivalence; not a SIMD/cache/thread simulator.

The projection and stable compaction are constructed with Python integers here.
Their real VF API semantics have a separate 112-case board validation receipt.
"""

import ast
import random
import unittest
from pathlib import Path
from unittest.mock import MagicMock
from test_moonep_plan_cpu import H, Array, run, golden


def _load_simd(extra):
    source = (
        Path(__file__).resolve().parents[1]
        / "op_kernel"
        / "moonep_plan_assign_simd.py"
    )
    nodes = [
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef)
    ]
    for node in nodes:
        node.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(source), "exec"), extra)
    return extra


def _chunk_positions(top, fixed, tiles, start, valid):
    top_tile, values, slow, count = tiles
    positions = []
    for index in range(valid):
        top_tile[0, index] = top[start + index]
        values[0, index] = fixed[top_tile[0, index]]
        if values[0, index] < 0:
            positions.append(index)
    for slot, index in enumerate(positions):
        slow[0, slot] = index
    count[0, 0] = len(positions)
    return positions


def _make_compacted(compact_init, compact_apply, seen):
    def compacted(
        top, pcnt, dpre, fixed, orr, ore, jrep, scratch, out, ticket
    ):
        worker = H.get("_sched_worker")(ticket)
        workers = H.get("_sched_workers")(ticket)
        experts = fixed.shape[0]
        for chunk in range(worker, pcnt.shape[1], workers):
            start = chunk * 256
            valid = min(256, top.shape[0] - start)
            tiles = (
                Array((1, 256)),
                Array((1, 256)),
                Array((1, 256)),
                Array((1, 8)),
            )
            fixed_tile = Array((1, experts))
            fixed_tile.data[:] = fixed.data[:]
            positions = _chunk_positions(top, fixed, tiles, start, valid)
            if not positions:
                seen.add("none")
            elif len(positions) == valid:
                seen.add("all")
            else:
                seen.add("mixed")
            scratch_rows = Array((experts, 8))
            compact_init(fixed_tile, pcnt, dpre, scratch_rows, chunk, valid)
            compact_apply(*tiles, orr, ore, jrep, scratch_rows, valid)
            values = tiles[1]
            for index in range(valid):
                out[start + index] = values[0, index]

    return compacted


def _simd_cases(rng):
    cases = []
    for ranks in (2, 4, 8, 16):
        for tokens, choices in ((257, 1), (129, 3), (1024, 4)):
            rows = [
                [rng.sample(range(16), choices) for _ in range(tokens)]
                for _ in range(ranks)
            ]
            cases.append(rows)
        cases.append([[[0] for _ in range(257)] for _ in range(ranks)])
        cases.append(
            [[[rank % 16] for _ in range(257)] for rank in range(ranks)]
        )
    return cases


def _check_simd_rank(test, case, expected, fast):
    checked = 0
    for rank in range(len(case)):
        with test.subTest(
            ranks=len(case),
            tokens=len(case[0]),
            k=len(case[0][0]),
            rank=rank,
            fast=fast,
        ):
            value = run(case, 16, rank, 32, fast=fast)
            test.assertEqual(value.get("status"), 0)
            test.assertEqual(
                value.get("cu").tolist(), expected.get("cu")[rank]
            )
            test.assertEqual(value.get("etc").tolist(), expected.get("etc"))
            test.assertEqual(
                value.get("out").tolist(), expected.get("vtopk")[rank]
            )
            checked += 1
    return checked


def _check_simd_cases(test, cases):
    checked = 0
    for case in cases:
        expected = golden(case, 16)
        for fast in (False, True):
            checked += _check_simd_rank(test, case, expected, fast)
    return checked


class TestAssignCompactedIntegerSemantics(unittest.TestCase):
    def test_projection_lane_counts_for_every_chunk_tail(self):
        vf, pl = MagicMock(), MagicMock()
        pl.min, pl.max, pl.range = min, max, range
        env = {
            "vf": vf,
            "pl": pl,
            "I32": "int32",
            "U32": "uint32",
            "F32": "float32",
        }
        _load_simd(env)
        project = env.get("_assign_projection")
        for valid in range(257):
            with self.subTest(valid=valid):
                vf.update_mask.reset_mock()
                project(None, None, None, None, None, valid)
                lengths = [
                    call.args[0] for call in vf.update_mask.call_args_list
                ]
                # Each 64-lane projection must address exactly its own
                # valid slice.
                self.assertEqual(
                    lengths[:4],
                    [len(range(valid)[i:i + 64]) for i in range(0, 256, 64)],
                )
                self.assertEqual(lengths[4:], [8])

    def test_actual_slow_helper_against_independent_golden(self):
        env = _load_simd(
            {"pl": H.get("pl"), "_locate_slot": H.get("_locate_slot")}
        )
        seen = set()
        compacted = _make_compacted(
            env.get("_compact_init"), env.get("_compact_apply"), seen
        )
        original = H.get("_assign_partition")
        H["_assign_partition"] = compacted
        try:
            checked = _check_simd_cases(self, _simd_cases(random.Random(42)))
        finally:
            H["_assign_partition"] = original
        self.assertEqual(checked, 300)
        self.assertEqual(seen, {"none", "mixed", "all"})


if __name__ == "__main__":
    unittest.main()
