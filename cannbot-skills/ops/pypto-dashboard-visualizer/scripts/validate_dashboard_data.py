#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate a generated dashboard_data.json against the stable schema.

Checks the top-level keys, meta/operator/performance fields, and the single
whole-conversation `task` object (agents / turns / bridges / nodes / exec_records /
fracture_points). Exits nonzero on failure.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

_log = logging.getLogger(__name__)

REQUIRED_TOP = ["schema_version", "generated_at", "meta", "operator", "performance", "task"]
REQUIRED_META = ["op_name", "case_id", "level", "overall_status", "pypto_status", "verifier_status"]
REQUIRED_OP = ["name", "description", "formula", "dynamic_axes", "model_params", "inputs", "env"]
TOKEN_KEYS = ["total", "input", "output", "reasoning", "cache_read"]
NODE_KEYS = ["order", "id", "title", "stage", "agent", "msg_count", "wall_sec",
             "active_sec", "tokens", "start_ms", "end_ms"]
RECORD_KEYS = ["agent", "tool", "kind", "category", "status", "start_ms", "end_ms",
               "duration_sec", "desc", "session_id"]
ALLOWED_RECORD_KIND = ("tool", "reasoning", "text")
# 注意：exec_record.status 已由 generate_dashboard_data.py 归一化——
#   原始工具记录中的瞬态状态（pending / in_progress / awaiting_verify 等）
#   统一归一化为 "completed"（error 保留原义）。因此这里仅允许 completed/error/""。
ALLOWED_RECORD_STATUS = ("completed", "error", "")
FP_KEYS = ["id", "type", "priority", "stage", "time", "time_ms", "issue_type", "title", "entity", "workaround",
           "agg_class", "summary", "agent", "agent_id", "agent_kind", "agent_role",
           "agent_source", "category", "domain", "evidence_chain", "minimal_repro",
           "issue_advice", "issue_ready", "issue_link", "issue_kind"]
ALLOWED_AGENT_SOURCE = ("report", "time_window", "none")
ALLOWED_EVAL_STATUS = ("passed", "failed", "untested", "")
ALLOWED_ISSUE_STATE = ("待观察", "可提单", "已提单", "不提单", "未提供", "")
ALLOWED_TOTAL_SOURCE = ("provided", "derived", "none", "")
ALLOWED_DOMAIN = ("框架", "工作流", "其他", "")
ALLOWED_AGENT_KIND = ("main", "subagent", "unknown")


def check(cond, msg, errors):
    if not cond:
        errors.append(msg)


def validate(data: dict) -> list:
    """Check one `dashboard_data.json` against the dashboard contract.

    Returns a list of human-readable error strings — **empty means valid**. The CLI
    (`main`) prints them and exits 1 on the first non-empty result, so callers can treat
    a non-zero exit as "do not ship this file".

    What is checked:
      * required top-level / meta / operator / task keys and the token key set;
      * type and null-ability of optional fields (times, trend anchors, tri-state
        accuracy `passed` / `accuracy_passed`, `measured`);
      * cross-field consistency of the review-driven 口径: relative target must equal
        `baseline_us / ratio`, `case_summary.paired + unpaired == total`, no aggregate
        speedup without a paired case, `accuracy.summary` must add up,
        `issue_link` only when `issue_state == "已提单"`, `agent_confidence == "待确认"`
        must carry `agent_candidates`, and a `derived` token total must equal the sum of
        its parts;
      * the "no embedded content" rule: `report_contents` must not exist and artifacts
        must not carry `content` (markdown is fetched at runtime).

    Unknown extra keys are allowed, so newer generators stay backward compatible.
    """
    errors: list = []
    for k in REQUIRED_TOP:
        check(k in data, f"missing top-level key: {k}", errors)
    if "schema_version" in data and not isinstance(data["schema_version"], str):
        errors.append("schema_version must be string")

    meta = data.get("meta", {})
    for k in REQUIRED_META:
        check(k in meta, f"meta missing key: {k}", errors)

    op = data.get("operator", {})
    for k in REQUIRED_OP:
        check(k in op, f"operator missing key: {k}", errors)

    # report_links is optional (fracture list + dfx filename); validate shape when present
    rl = data.get("report_links")
    if rl is not None:
        check(isinstance(rl, dict), "report_links must be a dict", errors)
        if isinstance(rl, dict):
            check("fracture" in rl and isinstance(rl.get("fracture"), list),
                  "report_links.fracture must be list", errors)
            check("dfx" in rl and isinstance(rl.get("dfx"), str), "report_links.dfx must be str", errors)

    # report_contents is intentionally NOT produced anymore (md files are fetched
    # at runtime, never embedded into JSON). Flag a stale file if one appears.
    if "report_contents" in data:
        errors.append("report_contents must not exist (md content is fetched at runtime, not embedded)")

    # artifacts is optional (最终产物 custom 顶层 py/md 文件)
    art = data.get("artifacts")
    if art is not None:
        check(isinstance(art, list), "artifacts must be a list", errors)
        if isinstance(art, list):
            for a in art:
                for k in ["name", "rel_path", "type"]:
                    check(k in a, f"artifact missing key: {k}", errors)
                check(a.get("type") in ("py", "md"), f"artifact type must be py/md: {a.get('name')}", errors)
                check("content" not in a,
                      f"artifact must not embed content (fetched at runtime): {a.get('name')}", errors)

    # meta: 会话状态与评测结论分离 + 数据告警（review #17 / #7 / #12）
    if "eval_status" in meta:
        check(meta["eval_status"] in ALLOWED_EVAL_STATUS,
              f"meta.eval_status must be one of {ALLOWED_EVAL_STATUS}: {meta['eval_status']!r}", errors)
    if "conversation_available" in meta:
        check(isinstance(meta["conversation_available"], bool),
              "meta.conversation_available must be bool", errors)
    if "warnings" in meta:
        check(isinstance(meta["warnings"], list)
              and all(isinstance(w, str) for w in meta["warnings"]),
              "meta.warnings must be a list of strings", errors)

    perf = data.get("performance", {})
    for k in ["target_us", "baseline_us", "final_us_min", "final_us_max", "target_met",
              "trend", "adopted_optims", "failed_optims", "bottlenecks"]:
        check(k in perf, f"performance missing key: {k}", errors)

    # 交付平均值 + 任务启动基准（性能章节的相对时间/趋势横轴用）；可选但类型须正确
    for k in ("final_us_avg", "task_start_ms"):
        if k in perf:
            check(perf[k] is None or isinstance(perf[k], (int, float)),
                  f"performance.{k} must be a number or null", errors)

    # 相对目标必须是 baseline / ratio（review #8），聚合加速比必须同组配对（review #9）
    tgt = perf.get("target")
    if isinstance(tgt, dict) and tgt.get("specified") and tgt.get("kind") == "relative":
        base, ratio, val = perf.get("baseline_us"), tgt.get("ratio"), tgt.get("value_us")
        if base is not None and ratio:
            expect = round(base / float(ratio), 3)
            check(val is not None and abs(val - expect) < 0.01,
                  f"performance.target.value_us should be baseline/ratio={expect}, got {val}", errors)
    cs = perf.get("case_summary")
    if isinstance(cs, dict) and cs.get("total"):
        for k in ("paired", "unpaired"):
            if k in cs:
                check(isinstance(cs[k], int), f"case_summary.{k} must be int", errors)
        if "paired" in cs and "unpaired" in cs:
            check(cs["paired"] + cs["unpaired"] == cs["total"],
                  f"case_summary.paired+unpaired must equal total: {cs}", errors)
        if cs.get("aggregate_speedup") is not None and cs.get("paired") == 0:
            errors.append("case_summary.aggregate_speedup set without any paired case")
        for k in ("accuracy_passed", "accuracy_failed", "accuracy_untested"):
            if k in cs:
                check(isinstance(cs[k], int), f"case_summary.{k} must be int", errors)
    for c in perf.get("cases", []) or []:
        if "accuracy_passed" in c:
            check(c["accuracy_passed"] is None or isinstance(c["accuracy_passed"], bool),
                  f"performance.cases[{c.get('case_id')}].accuracy_passed must be bool or null", errors)
        if "measured" in c:
            check(isinstance(c["measured"], bool),
                  f"performance.cases[{c.get('case_id')}].measured must be bool", errors)

    # 优化项的时间字段（4.4/4.5 增加开始/结束时间列）：缺失允许，存在则须成套且类型正确
    time_keys = ["start_time", "end_time", "start_ms", "end_ms", "start_rel_min", "end_rel_min"]
    for group in ("adopted_optims", "failed_optims"):
        for row in perf.get(group, []) or []:
            for k in time_keys:
                if k not in row:
                    continue
                v = row[k]
                if k.endswith("_min") or k.endswith("_ms"):
                    check(v is None or isinstance(v, int), f"{group}[{row.get('idx')}].{k} must be int or null", errors)
                else:
                    check(v is None or isinstance(v, str) or isinstance(v, int),
                          f"{group}[{row.get('idx')}].{k} bad type", errors)

    # 趋势点：按结束时间对齐横轴；idx 用于与 4.4 行对应（均可选）
    def check_points(points, prefix):
        for t in points or []:
            for k in ("anchor_ms", "anchor_rel_min"):
                if k in t:
                    check(t[k] is None or isinstance(t[k], int), f"{prefix}.{k} must be int or null", errors)
            if "idx" in t:
                check(t["idx"] is None or isinstance(t["idx"], int), f"{prefix}.idx must be int or null", errors)
            if "value" in t:
                check(isinstance(t["value"], (int, float)), f"{prefix}.value must be a number", errors)

    check_points(perf.get("trend", []), "performance.trend")
    for ser in perf.get("trends", []) or []:
        check(isinstance(ser, dict), "performance.trends[] must be an object", errors)
        if not isinstance(ser, dict):
            continue
        for k in ("key", "label", "unit", "points"):
            check(k in ser, f"performance.trends[] missing key: {k}", errors)
        check(isinstance(ser.get("points"), list), "performance.trends[].points must be a list", errors)
        for k in ("primary", "synthetic"):
            if k in ser:
                check(isinstance(ser[k], bool), f"performance.trends[].{k} must be bool", errors)
        check_points(ser.get("points"), f"performance.trends[{ser.get('key')}].points")

    acc = data.get("accuracy")
    if isinstance(acc, dict):
        asum = acc.get("summary") or {}
        if "untested" in asum:
            check(isinstance(asum["untested"], int), "accuracy.summary.untested must be int", errors)
            if all(k in asum for k in ("total", "passed", "failed")):
                check(asum["passed"] + asum["failed"] + asum["untested"] == asum["total"],
                      f"accuracy.summary must add up: {asum}", errors)
        for c in acc.get("cases", []) or []:
            if "passed" in c:
                check(c["passed"] is None or isinstance(c["passed"], bool),
                      f"accuracy.cases[{c.get('case_id')}].passed must be bool or null", errors)

    task = data.get("task")
    check(isinstance(task, dict), "task must be an object (one conversation)", errors)
    if isinstance(task, dict):
        for k in ["id", "sessions", "wall_sec", "tokens", "stages", "nodes",
                  "exec_records", "fracture_points", "tool_calls",
                  "turns", "agent_turns", "agents", "bridges"]:
            check(k in task, f"task missing key: {k}", errors)
        for t in TOKEN_KEYS:
            check(t in (task.get("tokens") or {}), f"task tokens missing: {t}", errors)
        tk = task.get("tokens") or {}
        if tk.get("total_source") == "derived":
            parts = 0
            for k in ("input", "output", "reasoning", "cache_read", "cache_write"):
                parts += int(tk.get(k) or 0)
            check(int(tk.get("total") or 0) == parts,
                  f"task.tokens.total ({tk.get('total')}) != derived sum ({parts})", errors)
        for fp in task.get("fracture_points", []) or []:
            if "issue_state" in fp:
                check(fp["issue_state"] in ALLOWED_ISSUE_STATE,
                      f"fracture_point[{fp.get('id')}].issue_state invalid: {fp['issue_state']!r}", errors)
            if fp.get("issue_link"):
                check(fp.get("issue_state") == "已提单",
                      f"fracture_point[{fp.get('id')}] has issue_link but state={fp.get('issue_state')}", errors)
            if fp.get("agent_confidence") in ("待确认", "未匹配"):
                check(isinstance(fp.get("agent_candidates"), list),
                      f"fracture_point[{fp.get('id')}] {fp.get('agent_confidence')} 需要 agent_candidates 列表", errors)
                if fp.get("agent_confidence") == "待确认":
                    check(len(fp.get("agent_candidates") or []) > 1,
                          f"fracture_point[{fp.get('id')}] 待确认 应有多个候选会话", errors)
        for n in task.get("nodes", []):
            for k in NODE_KEYS:
                check(k in n, f"task node missing key: {k}", errors)
            for t in TOKEN_KEYS:
                check(t in (n.get("tokens") or {}), f"task node tokens missing: {t}", errors)
            if n.get("start_ms") and n.get("end_ms"):
                check(n["start_ms"] <= n["end_ms"], f"task node {n['id']} start>end", errors)
        for r in task.get("exec_records", []):
            for k in RECORD_KEYS:
                check(k in r, f"task exec_record missing key: {k}", errors)
            if r.get("start_ms") and r.get("end_ms"):
                check(r["start_ms"] <= r["end_ms"], f"task record start>end ({r.get('desc')})", errors)
            check(r.get("status") in ALLOWED_RECORD_STATUS, f"task bad status: {r.get('status')}", errors)
            check(r.get("kind") in ALLOWED_RECORD_KIND, f"task bad kind: {r.get('kind')}", errors)
        for fp in task.get("fracture_points", []):
            for k in FP_KEYS:
                check(k in fp, f"task fracture_point missing key: {k}", errors)
            check(fp.get("agent_kind") in ALLOWED_AGENT_KIND,
                  f"fracture_point {fp.get('id')} bad agent_kind: {fp.get('agent_kind')}", errors)
            check(fp.get("domain") in ALLOWED_DOMAIN,
                  f"fracture_point {fp.get('id')} bad domain: {fp.get('domain')}", errors)
            check(fp.get("agent_source") in ALLOWED_AGENT_SOURCE,
                  f"fracture_point {fp.get('id')} bad agent_source: {fp.get('agent_source')}", errors)
        for ag in task.get("agents", []):
            for k in ["id", "is_subagent", "type", "start_ms", "end_ms", "tokens", "tool_calls"]:
                check(k in ag, f"agent {ag.get('id')} missing key: {k}", errors)
            for t in TOKEN_KEYS:
                check(t in (ag.get("tokens") or {}), f"agent {ag.get('id')} tokens missing: {t}", errors)
        for b in task.get("bridges", []):
            for k in ["bridge_id", "dispatch_turn_id", "subagent_session_id", "status",
                      "subagent_tokens", "subagent_latency_ms"]:
                check(k in b, f"bridge {b.get('bridge_id')} missing key: {k}", errors)
        for t in task.get("turns", []):
            for k in ["turn_id", "session_id", "idx", "tokens", "tool_calls"]:
                check(k in t, f"turn {t.get('turn_id')} missing key: {k}", errors)
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate dashboard_data.json schema.")
    ap.add_argument("json_path")
    args = ap.parse_args()
    with open(args.json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    errors = validate(data)
    if errors:
        _log.info(f"[validate] FAILED {len(errors)} issues:")
        for e in errors:
            _log.info("  - %s", e)
        return 1
    _log.info(f"[validate] OK: {data.get('meta', {}).get('op_name')} schema {data.get('schema_version')} "
              f"sessions={len((data.get('task') or {}).get('agents', []))}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
