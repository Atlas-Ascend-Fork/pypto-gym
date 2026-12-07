#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""msprof Task Wait 深度分析脚本

用法:
  python3 analyze_msprof_taskwait.py /path/to/PROF_xxx/[/mindstudio_profiler_output/op_summary_*.csv]

支持:
  - 单目录分析: 直接传 PROF_ 目录或 op_summary CSV 路径
  - 对比模式: 传多个目录，自动标注 [0]/[1] 对比
"""

import csv
import glob
import logging
import os
import statistics
import sys
from collections import defaultdict

LOGGER = logging.getLogger(__name__)


def _output(message=""):
    LOGGER.info("%s", message)


def find_op_summary(prof_dir: str) -> str:
    """在 PROF_* 目录中查找 op_summary CSV"""
    # 直接路径
    if os.path.isfile(prof_dir) and prof_dir.endswith(".csv"):
        return prof_dir
    # PROF_xxx/mindstudio_profiler_output/op_summary_*.csv
    pattern = os.path.join(prof_dir, "mindstudio_profiler_output", "op_summary_*.csv")
    candidates = sorted(glob.glob(pattern))
    if candidates:
        return candidates[-1]  # 取最新的
    # 递归搜索
    for root, _, files in os.walk(prof_dir):
        for f in files:
            if f.startswith("op_summary_") and f.endswith(".csv"):
                return os.path.join(root, f)
    raise FileNotFoundError(f"找不到 op_summary CSV: {prof_dir}")


def load_csv(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _task_time(row, column):
    value = (row.get(column) or "").strip()
    if value in ("", "N/A", "NA", "-"):
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {column}: {value!r}") from exc


def _format_time(value, precision=1, unit="us"):
    return "N/A" if value is None else f"{value:.{precision}f}{unit}"


def _mean_available(values):
    available = [value for value in values if value is not None]
    return statistics.mean(available) if available else None


def _compute_op_stats(rows):
    """Aggregate observed timings and calculate the wait ratio from paired measurements."""
    op_stats = defaultdict(lambda: {"wait": 0.0, "dur": 0.0, "cnt": 0, "wait_count": 0, "dur_count": 0})
    paired_wait = paired_duration = 0.0
    paired_count = 0
    for row in rows:
        wait = _task_time(row, "Task Wait Time(us)")
        duration = _task_time(row, "Task Duration(us)")
        stats = op_stats[row.get("OP Type", "Unknown")]
        stats["cnt"] += 1
        if wait is not None:
            stats["wait"] += wait
            stats["wait_count"] += 1
        if duration is not None:
            stats["dur"] += duration
            stats["dur_count"] += 1
        if wait is not None and duration is not None:
            paired_wait += wait
            paired_duration += duration
            paired_count += 1

    paired_total = paired_wait + paired_duration
    wait_ratio = paired_wait / paired_total * 100 if paired_total > 0 else 0.0
    return op_stats, wait_ratio if paired_count else None, paired_count


def _print_global_stats(prefix, op_stats, wait_ratio, paired_count, n_rows):
    """Print global statistics and top-15 op-type ranking."""
    wait_count = sum(stats["wait_count"] for stats in op_stats.values())
    dur_count = sum(stats["dur_count"] for stats in op_stats.values())
    total_wait = sum(stats["wait"] for stats in op_stats.values()) / 1e6 if wait_count else None
    total_dur = sum(stats["dur"] for stats in op_stats.values()) / 1e6 if dur_count else None
    ratio = "N/A" if wait_ratio is None else f"{wait_ratio:.1f}%"
    _output(f"\n{'=' * 70}")
    _output(f"{prefix}Overall Statistics")
    _output(
        f"  Total Tasks: {n_rows:,}  Total Wait: {_format_time(total_wait, 2, 's')}  "
        f"Total Duration: {_format_time(total_dur, 3, 's')}  Wait Ratio: {ratio}"
    )
    if paired_count != n_rows:
        _output(
            f"  Missing Task Wait: {n_rows - wait_count:,}  "
            f"Missing Task Duration: {n_rows - dur_count:,}  Paired Tasks: {paired_count:,}"
        )
    sorted_ops = sorted(op_stats.items(), key=lambda x: (x[1]["wait_count"] == 0, -x[1]["wait"]))
    _output(f"\n{'=' * 70}")
    _output(f"{prefix}Task Wait Ranking by OP Type")
    _output(f"{'OP Type':28s} {'Count':>7s} {'Wait(s)':>8s} {'Dur(s)':>8s} {'AvgWait':>8s}")
    _output("-" * 62)
    for op_type, stats in sorted_ops[:15]:
        wait = stats["wait"] / 1e6 if stats["wait_count"] else None
        duration = stats["dur"] / 1e6 if stats["dur_count"] else None
        avg = stats["wait"] / stats["wait_count"] if stats["wait_count"] else None
        _output(
            f"{op_type:28s} {stats['cnt']:>7d} {_format_time(wait, 2, ''):>8s} "
            f"{_format_time(duration, 3, ''):>8s} {_format_time(avg):>8s}"
        )


def _analyse_single_layer_delay(rows, prefix):
    """Segment analysis around FlashAttentionScore ops, return seg_stats."""
    fa_indices = [i for i, r in enumerate(rows) if "FlashAttentionScore" in r.get("OP Type", "")]
    if len(fa_indices) >= 5:
        quarter = len(fa_indices) // 4
        start = min(quarter * 2, len(fa_indices) - 5)
        anchor = fa_indices[start:start + 5]  # 中间区域取 5 个
        _output(f"\n{'=' * 70}")
        _output(f"{prefix}Per-Layer Latency Analysis (FlashAttentionScore segments, Total FA Count={len(fa_indices)})")
        _output(f"{'Seg':>4s} {'Tasks':>6s} {'TotalDur':>8s} {'wait avg':>8s} {'median':>8s} {'max':>8s} {'min':>8s}")
        seg_stats = []
        for seg_id in range(len(anchor) - 1):
            seg = rows[anchor[seg_id] + 1:anchor[seg_id + 1]]
            if not seg:
                continue
            waits = [value for row in seg if (value := _task_time(row, "Task Wait Time(us)")) is not None]
            durs = [value for row in seg if (value := _task_time(row, "Task Duration(us)")) is not None]
            total_dur_seg = sum(durs) if durs else None
            avg = statistics.mean(waits) if waits else None
            med = statistics.median(waits) if waits else None
            mx = max(waits) if waits else None
            mn = min(waits) if waits else None
            seg_stats.append({
                "tasks": len(seg),
                "dur": total_dur_seg,
                "dur_count": len(durs),
                "wait_avg": avg, "wait_med": med,
                "wait_max": mx, "wait_min": mn,
            })
            _output(
                f"  {seg_id + 1:>2d}  {len(seg):>6d} {_format_time(total_dur_seg):>10s} "
                f"{_format_time(avg):>9s} {_format_time(med):>9s} {_format_time(mx):>9s} {_format_time(mn):>9s}"
            )
            if len(waits) != len(seg) or len(durs) != len(seg):
                _output(f"      Timing samples: wait {len(waits)}/{len(seg)}, duration {len(durs)}/{len(seg)}")
        if seg_stats:
            first_seg = rows[anchor[0] + 1:anchor[1]]
            type_dist = defaultdict(int)
            for r in first_seg:
                type_dist[r.get("OP Type", "?")] += 1
            _output(f"\n  Per-Layer OP Distribution (first segment): {dict(type_dist)}")
        return seg_stats
    elif fa_indices:
        _output(f"\n  FlashAttentionScore count < 5 ({len(fa_indices)}), skipping per-layer analysis")
        return []
    else:
        _output("\n  FlashAttentionScore not found, skipping per-layer analysis")
        return []


def analyse_single(rows, label=""):
    """Analyze a single op_summary"""
    prefix = f"[{label}] " if label else ""
    op_stats, wait_ratio, paired_count = _compute_op_stats(rows)
    _print_global_stats(prefix, op_stats, wait_ratio, paired_count, len(rows))
    return _analyse_single_layer_delay(rows, prefix)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    if len(sys.argv) < 2:
        _output(__doc__)
        sys.exit(1)

    csv_paths = []
    for arg in sys.argv[1:]:
        try:
            csv_paths.append(find_op_summary(arg))
        except FileNotFoundError as e:
            _output(f"WARNING: {e}")
            continue

    if not csv_paths:
        _output("No usable op_summary CSV")
        sys.exit(1)

    all_seg_stats = []
    for csv_path in csv_paths:
        label = os.path.basename(os.path.dirname(os.path.dirname(csv_path))) if len(csv_paths) > 1 else ""
        label = label[-20:] if label else ""
        _output(f"Source: {csv_path}")
        rows = load_csv(csv_path)
        segs = analyse_single(rows, label)
        if segs:
            all_seg_stats.append((label, segs))

    # 对比模式
    if len(all_seg_stats) >= 2:
        _output(f"\n{'=' * 70}")
        _output("Comparison Summary")
        _output(
            f"{'Label':>20s} {'PerLayer':>8s} {'Compute(us)':>11s} {'Dur samples':>11s} "
            f"{'avgWait':>10s} {'medWait':>10s}"
        )
        _output("-" * 62)
        for label, segs in all_seg_stats:
            avg_tasks = statistics.mean([s["tasks"] for s in segs])
            avg_dur = _mean_available(s["dur"] for s in segs)
            avg_w = _mean_available(s["wait_avg"] for s in segs)
            med_w = _mean_available(s["wait_med"] for s in segs)
            timed_tasks = sum(s["dur_count"] for s in segs)
            total_tasks = sum(s["tasks"] for s in segs)
            coverage = f"{timed_tasks}/{total_tasks}"
            _output(
                f"{label:>20s} {avg_tasks:>8.0f} {_format_time(avg_dur, unit=''):>11s} {coverage:>11s} "
                f"{_format_time(avg_w):>10s} {_format_time(med_w):>10s}"
            )


if __name__ == "__main__":
    main()
