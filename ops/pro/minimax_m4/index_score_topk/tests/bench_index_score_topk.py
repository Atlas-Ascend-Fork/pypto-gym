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
"""Compare the public index_score_topk entry and eager Torch on the same inputs.

Run from the operator directory:

    python tests/bench_index_score_topk.py
    python tests/bench_index_score_topk.py --dry-run
    python tests/bench_index_score_topk.py --shapes 1,5 --modes fp16 --rounds 3

All six inputs (Q, K, positions, query_docs, doc_lengths, cu_centers)
are prepared on the same NPU device before timing.  The --device option
overrides TILE_FWK_DEVICE_ID (default 0).

Both implementations are pre-run once and synchronized, then their INT32
outputs are compared item by item -- any mismatch aborts the run immediately.
Each round gives each side 10 warmup calls followed by shape.samples timed
calls (100/50/30); the side measured first alternates between rounds.  Every
timed call is bounded by the public entry and a device synchronize of the
explicitly specified device, and the per-group value is the arithmetic mean
of all its timed samples in microseconds (torch mean / cur mean).  The
closing line is an equal-weight aggregate over the executed groups
(ratio_of_means: equal-weight ref mean / equal-weight cur mean).

--dry-run lists the shapes, modes and timing plan without importing
torch_npu or pypto_pro and without creating any large inputs.
"""
import logging
import argparse
import os
import sys
import time
from pathlib import Path

# Keep the offline plan independent of the package's NPU-only imports.
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR / "assets"))
if __name__ == "__main__":
    sys.path.insert(0, str(TEST_DIR.parents[4]))

logger = logging.getLogger(__name__)
DEFAULT_DEVICE = f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', '0'))}"
DEFAULT_ROUNDS = 5
DEFAULT_WARMUP = 10
INIT_BLOCKS = 1
LOCAL_BLOCKS = 9


def _shapes():
    from index_score_topk_inputs import SHAPES
    return SHAPES


def _generate(shape):
    from index_score_topk_inputs import generate_inputs
    return generate_inputs(shape)


def _load_runtime(device_type):
    """torch, plus torch_npu for NPU runs; never imported before it is needed."""
    import torch
    if device_type == "npu":
        try:
            import torch_npu  # noqa: F401  (registers the NPU backend)
        except ImportError as exc:
            raise RuntimeError(
                "torch_npu is required for NPU runs; offline use --dry-run"
            ) from exc
    return torch


def _entries():
    """(current PyPTO-Pro entry, eager Torch golden), same public signature."""
    from ops.pro.minimax_m4.index_score_topk import index_score_topk as cur_entry
    from index_score_topk_torch_golden import index_score_topk as ref_entry
    return cur_entry, ref_entry


def _device_spec(value):
    """Controlled device: NPU specs only (npu or npu:<index>); the default
    comes from TILE_FWK_DEVICE_ID.  All inputs are NPU tensors; the kernel
    entry rejects non-NPU tensors."""
    v = (value or "").strip().lower()
    if v == "npu" or (v.startswith("npu:") and v[4:].isdecimal()):
        return v
    raise ValueError(f"invalid --device {value!r}: expected npu or npu:<index>")


def _sync(torch_mod, device):
    if device.type == "npu":
        # Synchronize the explicitly specified device, never an uncontrolled
        # global one.
        torch_mod.npu.synchronize(device if device.index is not None else None)


def _select_shapes(shapes, raw):
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not tokens:
        return list(shapes)
    picked = []
    matched = set()
    for shape in shapes:
        keys = {str(shape["id"]), "shape%d" % shape["id"],
                str(shape["name"]).lower()}
        hit = keys & set(tokens)
        if hit:
            picked.append(shape)
            matched |= hit
    invalid = [t for t in tokens if t not in matched]
    if invalid:
        valid = ", ".join("shape%d=%s" % (s["id"], s["name"]) for s in shapes)
        raise ValueError(f"invalid --shapes token(s) {invalid}, available: {valid}")
    return picked


def _select_modes(raw):
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    valid = ("fp32", "fp16")
    bad = [t for t in tokens if t not in valid]
    if bad:
        raise ValueError(f"invalid mode(s) {bad}, choose from {list(valid)}")
    return [m for m in valid if not tokens or m in tokens]


def _tq_tw(shape):
    tq = int(shape["B"]) * int(shape["q"])
    tw = sum((int(s) + 3) // 4 for s in shape["S"])
    return tq, tw


def _print_plan(shapes, modes, args):
    logger.info("dry-run plan: device=%s rounds=%d warmup=%d repeats=%s"
                % (args.device, args.rounds, args.warmup,
                "per shape" if not args.repeats else args.repeats))
    logger.info("no torch_npu / pypto_pro import; no inputs generated")
    logger.info("")
    logger.info("%-9s %-6s %6s %8s %8s %13s" % ("shape", "mode", "Tq", "Tw",
                "n/round", "samples/side"))
    for shape in shapes:
        tq, tw = _tq_tw(shape)
        n = args.repeats if args.repeats else int(shape["samples"])
        for mode in modes:
            logger.info("%-9s %-6s %6d %8d %8d %13d"
                        % ("shape%d" % shape["id"], mode, tq, tw, n,
                        args.rounds * n))
    logger.info("")
    total = len(shapes) * len(modes)
    logger.info("groups: %d (shape x mode); per group: all 6 inputs uploaded to "
                "the same device before timing," % total)
    logger.info("pre-run alignment gate, then per round per side: warmup + timed "
                "calls, first side alternates by round,")
    logger.info("each timed call = public entry -> synchronize; value = arithmetic "
                "mean of all timed samples (us).")


def _align(torch_mod, cur_out, ref_out):
    """Item-by-item bitwise alignment of the two INT32 output pairs."""
    problems = []
    for name, cur_t, ref_t in (("block_ids", cur_out[0], ref_out[0]),
                               ("valid_block_counts", cur_out[1], ref_out[1])):
        cur_c = cur_t.detach().cpu()
        ref_c = ref_t.detach().cpu()
        if cur_c.shape != ref_c.shape:
            problems.append("%s: shape %s vs %s"
                            % (name, tuple(cur_c.shape), tuple(ref_c.shape)))
            continue
        if cur_c.dtype != torch_mod.int32 or ref_c.dtype != torch_mod.int32:
            problems.append("%s: both outputs must be INT32, got cur=%s ref=%s"
                            % (name, cur_c.dtype, ref_c.dtype))
            continue
        if not torch_mod.equal(cur_c, ref_c):
            flat_c = cur_c.flatten()
            flat_r = ref_c.flatten()
            pos = int((flat_c != flat_r).nonzero()[0])
            problems.append("%s: first mismatch at flat[%d]: cur=%d ref=%d "
                            "(%d of %d elements differ)"
                            % (name, pos, int(flat_c[pos]), int(flat_r[pos]),
                               int((flat_c != flat_r).sum()), flat_c.numel()))
    return problems


def _call(entry, call_args, call_kwargs, torch_mod, device):
    out = entry(*call_args, **call_kwargs)
    _sync(torch_mod, device)
    return out


def _time_side(entry, call_args, call_kwargs, torch_mod, device, warmup,
               samples):
    for _ in range(warmup):
        entry(*call_args, **call_kwargs)
        _sync(torch_mod, device)
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        entry(*call_args, **call_kwargs)
        _sync(torch_mod, device)
        times.append((time.perf_counter() - start) * 1e6)
    return times


def _pooled_mean(round_lists):
    xs = [x for row in round_lists for x in row]
    if not xs:
        raise RuntimeError("no timed samples collected")
    return sum(xs) / len(xs)


def _run_group(shape, mode, args, torch_mod, device, cur_entry, ref_entry):
    data = _generate(shape)
    q_d = data["q"].to(device)
    k_d = data["k"].to(device)
    pos_d = data["positions"].to(device)
    qd_d = data["query_docs"].to(device)
    dl_d = data["doc_lengths"].to(device)
    cc_d = data["cu_centers"].to(device)
    _sync(torch_mod, device)
    call_args = (q_d, k_d, pos_d, qd_d, dl_d, cc_d)
    call_kwargs = {"init_blocks": INIT_BLOCKS, "local_blocks": LOCAL_BLOCKS,
                   "use_fp16_score": mode == "fp16"}
    cur_out = _call(cur_entry, call_args, call_kwargs, torch_mod, device)
    ref_out = _call(ref_entry, call_args, call_kwargs, torch_mod, device)
    problems = _align(torch_mod, cur_out, ref_out)
    if problems:
        details = "\n".join(problems)
        raise AssertionError(f"shape{shape['id']} {mode}: Torch output mismatch\n{details}")
    samples = args.repeats if args.repeats else int(shape["samples"])
    cur_rounds, ref_rounds = [], []
    for rnd in range(args.rounds):
        order = ("ref", "cur") if rnd % 2 == 0 else ("cur", "ref")
        for side in order:
            entry = cur_entry if side == "cur" else ref_entry
            times = _time_side(entry, call_args, call_kwargs, torch_mod,
                               device, args.warmup, samples)
            (cur_rounds if side == "cur" else ref_rounds).append(times)
    cur_mean = _pooled_mean(cur_rounds)
    ref_mean = _pooled_mean(ref_rounds)
    tq, tw = _tq_tw(shape)
    logger.info("[shape%d %5s] Tq=%-6d Tw=%-7d n=%-4d r=%d | torch %10.2f us | "
                "cur %10.2f us | torch/cur %7.3fx"
                % (shape["id"], mode, tq, tw, samples, args.rounds, ref_mean,
                cur_mean, ref_mean / cur_mean))
    return {"shape": shape["id"], "mode": mode, "ref_mean": ref_mean,
            "cur_mean": cur_mean, "ratio": ref_mean / cur_mean,
            "samples": samples, "rounds": args.rounds}


def _print_summary(results):
    n = len(results)
    ref = sum(r["ref_mean"] for r in results) / n
    cur = sum(r["cur_mean"] for r in results) / n
    ratio = ref / cur  # ratio_of_means: equal-weight ref mean / cur mean
    samples = sum(r["samples"] * r["rounds"] for r in results)
    logger.info("== equal-weight summary over %d groups (%d timed samples per side) =="
                % (n, samples))
    logger.info("torch mean (equal weight) : %12.2f us" % ref)
    logger.info("cur mean   (equal weight) : %12.2f us" % cur)
    logger.info("torch/cur ratio_of_means (equal-weight ref mean / equal-weight "
                "cur mean): %7.3fx" % ratio)


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="bench_index_score_topk.py",
        description="End-to-end PyPTO-Pro kernel vs eager Torch golden "
                    "benchmark for index_score_topk.",
        epilog="Examples: python tests/bench_index_score_topk.py --shapes 1,5 "
               "--modes fp16 --rounds 3",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--shapes", default="",
                        help="comma-separated shape ids or names to run "
                             "(e.g. '1,5' or 'extend-S32768'); "
                             "default: all 7 shapes (14 groups)")
    parser.add_argument("--modes", default="",
                        help="comma-separated score modes: fp32,fp16; "
                             "default: both")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                        help="alternating rounds per group")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                        help="warmup calls per side per round")
    parser.add_argument("--repeats", type=int, default=0,
                        help="timed calls per side per round; 0 = shape "
                             "samples (100/50/30)")
    parser.add_argument("--device", default=DEFAULT_DEVICE,
                        help="NPU device spec (npu or npu:<index>); all "
                             "inputs uploaded here once")
    parser.add_argument("--dry-run", action="store_true",
                        help="list shapes, modes and the timing plan only; "
                             "no torch_npu/pypto_pro import, no large inputs")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.repeats < 0:
        parser.error("--repeats must be >= 1 when set (0 = shape samples)")
    return args


def main(argv=None):
    args = _parse_args(argv)
    args.device = _device_spec(args.device)
    if args.dry_run:
        # Offline plan only: set the autoload guard BEFORE _shapes() imports
        # torch, so the plan can never pull in torch_npu. Real NPU runs keep
        # the environment untouched.
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    shapes = _select_shapes(_shapes(), args.shapes)
    modes = _select_modes(args.modes)
    if args.dry_run:
        _print_plan(shapes, modes, args)
        return 0
    device_type = args.device.split(":", 1)[0]
    torch_mod = _load_runtime(device_type)
    device = torch_mod.device(args.device)
    cur_entry, ref_entry = _entries()
    logger.info("index_score_topk end-to-end benchmark | device=%s | "
                "rounds=%d | warmup=%d | repeats=%s"
                % (args.device, args.rounds, args.warmup,
                "per shape" if not args.repeats else args.repeats))
    logger.info("boundary: public entry -> synchronize | all 6 inputs on device | "
                "outputs aligned before timing")
    results = []
    for shape in shapes:
        for mode in modes:
            results.append(_run_group(shape, mode, args, torch_mod, device,
                                      cur_entry, ref_entry))
    _print_summary(results)
    return 0


if __name__ == "__main__":
    logging.basicConfig(format="%(message)s", level=logging.INFO, stream=sys.stdout, force=True)
    main()
