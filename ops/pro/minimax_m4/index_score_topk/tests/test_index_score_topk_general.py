#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed-seed replay, distribution, tie and FP16 regression checks."""

import logging
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401  (registers the NPU backend)

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from ops.pro.minimax_m4.index_score_topk import index_score_topk
from ops.pro.minimax_m4.index_score_topk.tests.assets import gen_golden

logger = logging.getLogger(__name__)
pytestmark = [pytest.mark.soc("950"), pytest.mark.jit_only]
DEVICE = torch.device(f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', '0'))}")
TOPK = 128
DISTS = ("gaussian", "sparse_discrete", "mixed_scale_gaussian")
TIE_DIST = "tie_heavy_small_int"
REPLAY_SEEDS = (0, 1, 7, 19, 42, 137, 2026, 20261210)
REPLAY_TQ = (1, 7, 8, 9, 17, 33, 65, 97)
EXT_SEEDS = tuple(range(2, 18))
TQ_CYCLE = (1, 7, 8, 9, 17, 33, 65, 97)
TIE_SEEDS = tuple(range(2, 10))          # 8 tie-heavy variants
BOUNDARY_SEEDS = (100, 101, 102, 103, 104, 105, 106, 107)  # boundary cases
BOUNDARY_TQ = (1, 7, 8, 9, 17, 33, 65, 97)

# FP16 cases sensitive to score scaling. Each entry holds the group, seed,
# query count, distribution, budget index, ranking mode and expected budget.
# Budget order matches make_inputs: (1, 9), (0, 1), (init, local), (init, 128-init).
DEFECT_REGRESSIONS = (
    ("replay", 19, 9, "gaussian", 0, True, (1, 9)),
    ("replay", 2026, 65, "gaussian", 0, True, (1, 9)),
    ("extension", 8, 65, "mixed_scale_gaussian", 2, True, (21, 13)),
    ("extension", 9, 97, "gaussian", 1, True, (0, 1)),
    ("extension", 12, 8, "gaussian", 1, True, (0, 1)),
    ("extension", 15, 33, "gaussian", 1, True, (0, 1)),
    ("extension", 17, 97, "mixed_scale_gaussian", 0, True, (1, 9)),
    ("extension", 17, 97, "mixed_scale_gaussian", 1, True, (0, 1)),
)

GROUPS = ("replay", "extension", "tie_heavy", "defect", "boundary")


def make_inputs(seed, tq, distribution):
    """Replay the same random draws for reproducible BF16 inputs."""
    rng = np.random.default_rng(seed)
    if tq == 1:
        lengths = np.array([0, 24191, 19], dtype=np.int64)
        pairs = [(1, 24190)]
    else:
        a, b = rng.integers(2200, 9700, size=2).tolist()
        lengths = np.array([17, a, 0, 2065, b, 3 + seed % 29], dtype=np.int64)
        candidates = [(0, 0), (0, 16), (1, a - 1), (3, 2047), (3, 2048),
                      (4, b - 1), (-42, -1), (1, 2016), (4, 2049),
                      (3, 2063), (5, int(lengths[5]) - 1)]
        pairs = candidates[:tq]
        live_docs = np.flatnonzero(lengths > 0)
        while len(pairs) < tq:
            if rng.random() < 0.12:
                pairs.append((int(rng.integers(-100, 100)), -1))
            else:
                doc = int(rng.choice(live_docs))
                pos = int(rng.integers(0, lengths[doc]))
                pairs.append((doc, pos))
        rng.shuffle(pairs)
    docs, positions = np.array(pairs, dtype=np.int64).T
    offsets = np.concatenate(([0], np.cumsum((lengths + 3) // 4)))
    tw = int(offsets[-1])
    if distribution == "sparse_discrete":
        q = np.zeros((tq, 16, 128), dtype=np.float32)
        k = np.zeros((tw, 1, 128), dtype=np.float32)
        q[..., :8] = rng.integers(-3, 4, size=(tq, 16, 8))
        k[..., :8] = rng.integers(-3, 4, size=(tw, 1, 8))
    elif distribution == TIE_DIST:
        q = rng.integers(-2, 3, size=(tq, 16, 128)).astype(np.float32)
        k = rng.integers(-2, 3, size=(tw, 1, 128)).astype(np.float32)
    else:
        q = rng.standard_normal((tq, 16, 128), dtype=np.float32)
        k = rng.standard_normal((tw, 1, 128), dtype=np.float32)
        if distribution == "mixed_scale_gaussian":
            q *= rng.choice(np.array([0.03125, 0.25, 1, 4], dtype=np.float32),
                            size=(tq, 16, 1))
            k *= rng.choice(np.array([0.125, 0.5, 1, 2], dtype=np.float32),
                            size=(tw, 1, 1))
    init = int(rng.integers(2, 45))
    local = int(rng.integers(2, 128 - init))
    budgets = ((1, 9), (0, 1), (init, local), (init, 128 - init))
    return q, k, [positions, docs, lengths, offsets], budgets


def bf16_sha(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint16).numpy().tobytes()).hexdigest()


def row_set_diff(observed_ids, exp_ids, row):
    """Winner-set symmetric difference of the disputed row (non-negative ids)."""
    dev = [int(v) for v in observed_ids[row] if v >= 0]
    gold = [int(v) for v in exp_ids[row] if v >= 0]
    ds, gs = set(dev), set(gold)
    return {"device_only": sorted(ds - gs), "golden_only": sorted(gs - ds)}


def _output_violations(output, expected, pair_device):
    """Collect per-output device, dtype, shape and layout errors."""
    out_ids, out_counts = output
    exp_ids, exp_counts = expected
    violations = []
    if out_ids.device != pair_device:
        violations.append(f"block_ids device {out_ids.device} != {pair_device}")
    if out_counts.device != pair_device:
        violations.append(f"counts device {out_counts.device} != {pair_device}")
    if out_ids.dtype != torch.int32:
        violations.append(f"block_ids dtype {out_ids.dtype} != torch.int32")
    if out_counts.dtype != torch.int32:
        violations.append(f"counts dtype {out_counts.dtype} != torch.int32")
    if tuple(out_ids.shape) != exp_ids.shape:
        violations.append(
            f"block_ids shape {tuple(out_ids.shape)} != {exp_ids.shape}")
    if tuple(out_counts.shape) != exp_counts.shape:
        violations.append(
            f"counts shape {tuple(out_counts.shape)} != {exp_counts.shape}")
    if not out_ids.is_contiguous():
        violations.append("block_ids not contiguous")
    if not out_counts.is_contiguous():
        violations.append("counts not contiguous")
    return violations


def compare_subcombo(name, expected, output, pair_device):
    """Return the first difference and affected rows, or None for an exact match."""
    exp_ids, exp_counts = expected
    if not isinstance(output, tuple) or len(output) != 2:
        return {"name": name, "status": "fail",
                "contract_violations": [
                    f"output not a 2-tuple: {type(output).__name__}"]}
    out_ids, out_counts = output
    violations = _output_violations(output, expected, pair_device)
    observed_ids = out_ids.cpu().numpy()
    observed_counts = out_counts.cpu().numpy()
    ids_equal = np.array_equal(observed_ids, exp_ids)
    counts_equal = np.array_equal(observed_counts, exp_counts)
    if violations:
        rec = {"name": name, "status": "fail", "contract_violations": violations}
        if not ids_equal or not counts_equal:
            rec["note"] = "contract violation co-occurred with value mismatch"
        return rec
    if ids_equal and counts_equal:
        return None
    rec = {"name": name, "status": "fail"}
    if not ids_equal:
        diff = np.argwhere(observed_ids != exp_ids)
        r0, c0 = int(diff[0][0]), int(diff[0][1])
        rec["first_mismatch"] = {"tensor": "block_ids", "row": r0, "col": c0,
                                 "expected": int(exp_ids[r0, c0]),
                                 "actual": int(observed_ids[r0, c0])}
        rec["ids_mismatch_cells"] = int(len(diff))
        rows = sorted(set(int(r) for r, _ in diff))
        rec["ids_mismatch_rows_total"] = len(rows)
        rec["winner_set_diff"] = row_set_diff(observed_ids, exp_ids, r0)
    if not counts_equal:
        cdiff = np.flatnonzero(observed_counts != exp_counts)
        rec["counts_mismatches"] = [
            {"row": int(r), "expected": int(exp_counts[r]),
             "actual": int(observed_counts[r])} for r in cdiff]
        if "first_mismatch" not in rec:
            r0 = int(cdiff[0])
            rec["first_mismatch"] = {"tensor": "valid_block_counts", "row": r0,
                                     "expected": int(exp_counts[r0]),
                                     "actual": int(observed_counts[r0])}
    return rec


def _spec_index(group, seed):
    """Recover the input index used to select the metadata dtype."""
    if group == "replay":
        return REPLAY_SEEDS.index(seed)
    return seed - 2


def _prepare_combo(group, seed, tq, distribution, idx):
    """Recreate the inputs twice and stage the verified values on the NPU."""
    q, k, meta, budgets = make_inputs(seed, tq, distribution)
    q2, k2, meta2, budgets2 = make_inputs(seed, tq, distribution)
    deterministic = (np.array_equal(q, q2) and np.array_equal(k, k2)
                     and all(np.array_equal(a, b) for a, b in zip(meta, meta2))
                     and [tuple(b) for b in budgets]
                     == [tuple(b) for b in budgets2])
    if not deterministic:
        raise RuntimeError(f"rng regeneration drift: seed={seed} tq={tq}")
    positions, docs, lengths, offsets = meta
    cpu_pair = tuple(torch.from_numpy(x).to(dtype=torch.bfloat16)
                     for x in (q, k))
    batch = [x.float().numpy() for x in cpu_pair] + meta
    dtype = torch.int32 if idx % 2 else torch.int64
    tensor_meta = tuple(torch.from_numpy(x).to(dtype=dtype, device=DEVICE)
                        for x in meta)
    pair = tuple(x.to(device=DEVICE) for x in cpu_pair)
    invalid = int(np.count_nonzero(positions == -1))
    long_count = int(np.count_nonzero(positions >= 2048))
    logger.info(f"[{group}] seed={seed} tq={tq} dist={distribution} idx={idx} "
                f"meta={str(dtype).replace('torch.', '')}/npu "
                f"documents={[int(v) for v in lengths]} "
                f"budgets={[[int(i), int(l)] for i, l in budgets]} "
                f"long={long_count} invalid={invalid} "
                f"bf16_sha_q={bf16_sha(cpu_pair[0])[:12]} "
                f"bf16_sha_k={bf16_sha(cpu_pair[1])[:12]} "
                f"deterministic={deterministic}")
    return budgets, batch, pair, tensor_meta


def run_combo(group, seed, tq, distribution, idx, only=None):
    """Compare selected budgets and modes, stopping immediately on device faults."""
    budgets, batch, pair, tensor_meta = _prepare_combo(group, seed, tq, distribution, idx)
    failures = []
    for b_pos, budget in enumerate(budgets):
        for fp16 in (False, True):
            init, local = budget
            if only is not None and (b_pos, fp16) != only:
                continue
            name = (f"{group}-seed{seed}-tq{tq}-{distribution}"
                    f"-({init},{local})-{'fp16' if fp16 else 'fp32'}")
            kw = {"init_blocks": init, "local_blocks": local,
                  "use_fp16_score": fp16}
            try:
                expected = gen_golden.index_score_topk(*batch, **kw)
            except Exception as exc:  # noqa: BLE001 - collect, do not abort
                failures.append({"name": name, "status": "error",
                                 "stage": "golden",
                                 "error": f"{type(exc).__name__}: {exc}"})
                logger.info(f"  init={init} local={local} fp16={fp16} "
                            f"-> GOLDEN-ERROR {type(exc).__name__}: {exc}")
                continue
            try:
                output = index_score_topk(*pair, *tensor_meta, **kw)
                torch.npu.synchronize(DEVICE)
            except (RuntimeError, SystemError, TimeoutError, MemoryError):
                raise
            except Exception as exc:  # noqa: BLE001 - collect, do not abort
                failures.append({"name": name, "status": "error",
                                 "stage": "device",
                                 "error": f"{type(exc).__name__}: {exc}"})
                logger.info(f"  init={init} local={local} fp16={fp16} "
                            f"-> DEVICE-ERROR {type(exc).__name__}: {exc}")
                continue
            rec = compare_subcombo(name, expected, output, pair[0].device)
            if rec is None:
                logger.info(f"  init={init} local={local} fp16={fp16} -> PASS")
            else:
                failures.append(rec)
                logger.info(f"  init={init} local={local} fp16={fp16} -> FAIL "
                            f"first={rec.get('first_mismatch')} "
                            f"set_diff={rec.get('winner_set_diff')} "
                            f"counts={rec.get('counts_mismatches')} "
                            f"contract={rec.get('contract_violations')} "
                            f"error={rec.get('error')}")
    return failures


def _group_specs(group):
    if group == "replay":
        return [{"seed": seed, "tq": tq, "distribution": DISTS[i % 3],
                 "idx": i}
                for i, (seed, tq) in enumerate(zip(REPLAY_SEEDS, REPLAY_TQ))]
    if group == "extension":
        return [{"seed": seed, "tq": TQ_CYCLE[(seed - 2) % 8],
                 "distribution": DISTS[seed % 3], "idx": seed - 2}
                for seed in EXT_SEEDS]
    if group == "tie_heavy":
        return [{"seed": seed, "tq": TQ_CYCLE[(seed - 2) % 8],
                 "distribution": TIE_DIST, "idx": seed - 2}
                for seed in TIE_SEEDS]
    if group == "boundary":
        # Compare Gaussian inputs with small integers that favor ties.
        specs = []
        for i, seed in enumerate(BOUNDARY_SEEDS):
            dist = "gaussian" if i < 4 else TIE_DIST
            specs.append({"seed": seed, "tq": BOUNDARY_TQ[i],
                          "distribution": dist, "idx": 100 + i})
        return specs
    raise ValueError(f"unknown group {group}")


def run_defect_group():
    """Replay each scale-sensitive FP16 case with its expected block budget."""
    failures = []
    for group, seed, tq, dist, b_idx, fp16, expect_budget in DEFECT_REGRESSIONS:
        idx = _spec_index(group, seed)
        _, _, _, budgets = make_inputs(seed, tq, dist)
        if tuple(budgets[b_idx]) != tuple(expect_budget):
            raise RuntimeError(
                f"defect setup drift: {group} seed={seed} tq={tq} dist={dist} "
                f"budget[{b_idx}]={budgets[b_idx]} != recorded {expect_budget}")
        failures.extend(run_combo(group, seed, tq, dist, idx,
                                  only=(b_idx, fp16)))
    return failures


def _run_group(group):
    """Run one group to completion (never aborting at the first failing
    sub-combo); returns (failures, sub_combos)."""
    if group == "defect":
        return run_defect_group(), len(DEFECT_REGRESSIONS)
    specs = _group_specs(group)
    failures = []
    for spec in specs:
        failures.extend(run_combo(group, spec["seed"], spec["tq"],
                                  spec["distribution"], spec["idx"]))
    return failures, len(specs) * 8


def _summarize(group, failures, sub_combos):
    """Print the group summary; raise AssertionError when failures exist."""
    if failures:
        logger.info(f"\n=== {group}: {len(failures)}/{sub_combos} sub-combos "
                    f"FAILED ===")
        for rec in failures:
            logger.info(f"  FAILURE {rec['name']}")
            logger.info(f"    first_mismatch : {rec.get('first_mismatch')}")
            logger.info(f"    winner_set_diff: {rec.get('winner_set_diff')}")
            if rec.get("counts_mismatches"):
                logger.info(f"    counts         : {rec['counts_mismatches']}")
            if rec.get("contract_violations"):
                logger.info(f"    contract       : {rec['contract_violations']}")
            if rec.get("error"):
                logger.info(f"    error          : {rec['error']}")
        raise AssertionError(f"{group}: {len(failures)}/{sub_combos} "
                             f"sub-combos failed")
    logger.info(f"\n=== {group}: all {sub_combos} sub-combos passed ===")


def test_comparison_diagnostics():
    """Inject errors into synthetic outputs without running the operator."""
    from unittest import TestCase
    from ops.pro.minimax_m4.index_score_topk.tests.assets.index_score_topk_precision import (
        compare_int32_outputs,
    )

    ids = np.tile(np.arange(TOPK, dtype=np.int32), (2, 1))
    counts = np.array([TOPK, TOPK], dtype=np.int32)
    bad_counts = counts.copy()
    bad_counts[1] -= 1
    bad_ids = ids.copy()
    bad_ids[1, 3] = -1

    def check(blocks, valid):
        output = (torch.tensor(blocks, device=DEVICE), torch.tensor(valid, device=DEVICE))
        return compare_subcombo("probe", (ids, counts), output, DEVICE)

    single = check(ids, bad_counts)
    assert single["first_mismatch"] == {
        "tensor": "valid_block_counts", "row": 1, "expected": TOPK, "actual": TOPK - 1}
    multi = check(ids, counts - 1)
    assert [item["row"] for item in multi["counts_mismatches"]] == [0, 1]
    both = check(bad_ids, bad_counts)
    assert both["first_mismatch"]["tensor"] == "block_ids"
    assert both["counts_mismatches"] == single["counts_mismatches"]
    assert check(ids, counts) is None

    def diagnostic(blocks, valid, **extra):
        with TestCase().assertLogs(compare_int32_outputs.__module__, level="INFO") as captured:
            matched = compare_int32_outputs("probe", blocks, valid, ids, counts, **extra)
        assert not matched
        return "\n".join(captured.output)

    report = diagnostic(ids, bad_counts)
    assert f"golden valid_block_counts[1]: expected {TOPK}, actual {TOPK - 1}" in report
    assert "block_ids" not in report
    assert "hardcoded valid_block_counts[1]" in diagnostic(ids, counts, expect_counts=bad_counts)
    report = diagnostic(ids, counts, expect_ids=bad_ids, expect_counts=bad_counts)
    assert "hardcoded block_ids[1, 3]" in report and "hardcoded valid_block_counts[1]" in report


def test_replay_matrix():
    """Replay eight fixed seed and query-count pairs across budgets and modes."""
    failures, n = _run_group("replay")
    _summarize("replay", failures, n)


def test_extension_matrix():
    """Cycle through eight query counts across seeds 2 through 17."""
    failures, n = _run_group("extension")
    _summarize("extension", failures, n)


def test_tie_heavy_matrix():
    """Use small integers in all dimensions to increase the frequency of ties."""
    failures, n = _run_group("tie_heavy")
    _summarize("tie_heavy", failures, n)


def test_defect_regressions():
    """Check FP16 ranking near rounding boundaries after scaling by 1/sqrt(128)."""
    failures, n = _run_group("defect")
    _summarize("defect", failures, n)


def test_boundary_matrix():
    """Compare four Gaussian and four tie-heavy inputs across budgets and modes."""
    failures, n = _run_group("boundary")
    _summarize("boundary", failures, n)


def main():
    selected = sys.argv[1:] or ["all"]
    if "all" in selected:
        test_comparison_diagnostics()
        logger.info("  [comparison-diagnostics] PASS")
        selected = list(GROUPS)
    unknown = [g for g in selected if g not in GROUPS]
    if unknown:
        raise ValueError(f"unknown group(s): {unknown}, choose from {GROUPS} or 'all'")
    failed_groups = []
    for group in selected:
        try:
            failures, n = _run_group(group)
            _summarize(group, failures, n)
        except AssertionError as exc:
            failed_groups.append(group)
            logger.info(f"  [{group}] FAILED: {exc}")
    if failed_groups:
        raise AssertionError(f"FAILED groups: {failed_groups}")
    logger.info(f"All selected groups passed: {selected}")


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s", level=logging.INFO, stream=sys.stdout, force=True)
    main()
