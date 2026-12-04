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
"""Generate dashboard_data.json for the PyPTO operator dashboard.

Reads the DFX artifacts of a single operator run and emits a single, stable,
schema-versioned JSON file that a shared dashboard page consumes at runtime.

Data stays small by design: reports (markdown) and artifacts (py/md files) are
NOT embedded into the JSON — the page fetches them dynamically. Only structured
statistics (meta / operator / performance / attempts / report_links) live here.

Inputs (op_dir layout):
  <op_dir>/
  ├── result.json                        # status / perf numbers / verifier results
  ├── .skill_validate/*_task_desc.py     # FORMULA / DYNAMIC_AXIS / perf baseline / inputs
  ├── dfx/dfx_data.json                  # per-attempt nodes + exec_records (from pypto-session-dfx-report)
  ├── dfx/report_body.md                 # operator brief info (section 1) + performance (section 4)
  └── fracture-points/*.md               # fracture point reports per attempt

Output:
  <op_dir>/dfx/dashboard_data.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os
import re
import sys
import datetime

_log = logging.getLogger(__name__)

ALL_MODULES = ["overview", "metrics", "conversation", "fracture", "dfx", "optimization"]
MODULE_PRESETS = {
    # 基础 fast = overview + metrics（性能/精度，秒级、不跑 extract、不派 subagent）；
    # conversation/fracture/dfx/optimization 是在此基础上按需追加的四项。
    "fast": ["overview", "metrics"],
    "conversation": ["overview", "metrics", "conversation"],
    "full": list(ALL_MODULES),
}
MODULE_DEPS = {
    "fracture": ["conversation"],
    "dfx": ["conversation"],
    "optimization": ["metrics"],
}


def resolve_modules(spec) -> list:
    """Resolve a comma list / preset into enabled modules (overview always on)."""
    raw = (spec or "full").strip()
    if raw in MODULE_PRESETS:
        enabled = set(MODULE_PRESETS[raw])
    else:
        enabled = {"overview", "metrics"}   # 基础 fast 始终包含
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            if token in MODULE_PRESETS:
                enabled.update(MODULE_PRESETS[token])
            elif token in ALL_MODULES:
                enabled.add(token)
            else:
                raise ValueError(f"unknown module: {token} (allowed: {', '.join(ALL_MODULES)}; "
                                 f"presets: {', '.join(MODULE_PRESETS)})")
    changed = True
    while changed:
        changed = False
        for mod, deps in MODULE_DEPS.items():
            if mod in enabled:
                for dep in deps:
                    if dep not in enabled:
                        enabled.add(dep)
                        changed = True
    return [m for m in ALL_MODULES if m in enabled]


SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def parse_cst_time(s: str) -> int | None:
    """Parse fracture 发生时间 like '2026-08-09 18:35 CST（估算...）' or
    '2026-08-09 18:47-18:48 CST' to epoch ms (UTC+8).

    Tolerates: missing seconds (HH:MM), time ranges (take first), and trailing
    parenthetical notes / free text after the time token.
    """
    if not s:
        return None
    m = re.search(r"(\d{4}-\d{2}-\d{2})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if not m:
        return None
    try:
        y, mo, d = int(m.group(1)[:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10])
        hh, mm = int(m.group(2)), int(m.group(3))
        ss = int(m.group(4)) if m.group(4) else 0
        dt = datetime.datetime(y, mo, d, hh, mm, ss)
        dt = dt.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=8)))
        return int(dt.timestamp() * 1000)
    except ValueError:
        return None


def sec_to_hm(s: float | None) -> str:
    if s is None:
        return ""
    s = float(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}h{int(m)}m{int(sec)}s"


TZ_CST = datetime.timezone(datetime.timedelta(hours=8))


def fmt_min(ms: int | None) -> str:
    """'YYYY-MM-DD HH:MM' (UTC+8, minute precision) for an epoch-ms instant."""
    if ms is None:
        return ""
    return datetime.datetime.fromtimestamp(ms / 1000, TZ_CST).strftime("%Y-%m-%d %H:%M")


def rel_minutes(ms: int | None, base_ms: int | None) -> int | None:
    """Whole minutes of `ms` relative to the end-to-end task start (rounded)."""
    if ms is None or base_ms is None:
        return None
    return int(round((ms - base_ms) / 60000.0))


def parse_time_token(value, base_ms: int | None = None) -> int | None:
    """Parse an optimization start/end time cell into epoch ms (UTC+8).

    Accepts (tolerantly, whitespace/CST-suffix agnostic):
      * full datetime   '2026-10-20 14:53' / '2026-10-20T14:53:20.000+08:00'
      * clock only      '14:53' / '14:53:20'            -> date taken from base_ms
      * offset          '+40 min' / '40分' / '40 分钟' / 'T+40m' -> base_ms + offset
    Returns None when the cell is empty or unparseable (times stay optional).
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    full = parse_cst_time(s.replace("T", " "))
    if full is not None:
        return full
    off = re.match(r"^\s*[Tt]?\+?\s*(\d+)\s*(?:分钟|分|min|mins|m)\s*$", s)
    if off and base_ms is not None:
        return base_ms + int(off.group(1)) * 60000
    clk = re.match(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$", s)
    if clk and base_ms is not None:
        base = datetime.datetime.fromtimestamp(base_ms / 1000, TZ_CST)
        dt = base.replace(hour=int(clk.group(1)), minute=int(clk.group(2)),
                          second=int(clk.group(3) or 0), microsecond=0)
        return int(dt.timestamp() * 1000)
    return None


def optim_time_fields(cells: list, first_time_idx: int, base_ms: int | None) -> dict:
    """Start/end time fields for one 4.4/4.5 optimization row.

    `first_time_idx` is the column index of 开始时间 (5 for the 5+2 column
    adopted table, 4 for the 4+2 column failed table). Missing cells -> None
    (older report bodies without time columns keep working).
    """
    start_raw = cells[first_time_idx] if len(cells) > first_time_idx else ""
    end_raw = cells[first_time_idx + 1] if len(cells) > first_time_idx + 1 else ""
    s_ms = parse_time_token(start_raw, base_ms)
    e_ms = parse_time_token(end_raw, base_ms)
    return {
        "start_time": fmt_min(s_ms),
        "end_time": fmt_min(e_ms),
        "start_ms": s_ms,
        "end_ms": e_ms,
        "start_rel_min": rel_minutes(s_ms, base_ms),
        "end_rel_min": rel_minutes(e_ms, base_ms),
    }


def read_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def fmt_ms(ms: int | None) -> str:
    if ms is None:
        return ""
    dt = datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone(datetime.timedelta(hours=8)))
    return dt.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# task_desc parsing (FORMULA / DYNAMIC_AXIS / perf baseline)
# ---------------------------------------------------------------------------


def parse_task_desc(op_dir: str) -> dict:
    info: dict = {}
    files = glob.glob(os.path.join(op_dir, ".skill_validate", "*_task_desc.py"))
    files += glob.glob(os.path.join(op_dir, "*_task_desc.py"))
    for path in files:
        text = None
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            _log.debug("skip unreadable file %s", path)
        if text is None:
            continue
        m = re.search(r"^FORMULA\s*=\s*['\"](.+?)['\"]", text, re.M | re.S)
        if m:
            info["formula"] = m.group(1).strip()
        m = re.search(r"^DYNAMIC_AXIS\s*=\s*(\[.*?\])", text, re.M | re.S)
        if m:
            try:
                info["dynamic_axes"] = json.loads(m.group(1))
            except Exception:
                _log.debug("dynamic_axes not parseable, skipped")
        m = re.search(r"^(\w*PERF\w*)\s*=\s*([\d.]+)", text, re.M)
        if m:
            info["perf_target_us"] = float(m.group(2))
            info["perf_target_name"] = m.group(1)
        m = re.search(r"def __init__\(self,([^)]*)\)", text, re.M | re.S)
        if m:
            params = re.findall(r"(\w+)\s*:\s*\w+\s*=\s*(\d+)", m.group(1))
            if params:
                info["model_params"] = {k: int(v) for k, v in params}
        break
    return info


def parse_inputs_from_task_desc(op_dir: str, perf_model_params: dict) -> list:
    """Best-effort parse of get_inputs() from task_desc.py.

    Parses every ``name = torch.<op>(...)`` assignment instead of a name
    whitelist, so operator-specific inputs (e.g. q_nope / k_rope) are kept.
    """
    inputs: list = []
    files = glob.glob(os.path.join(op_dir, ".skill_validate", "*_task_desc.py"))
    files += glob.glob(os.path.join(op_dir, "*_task_desc.py"))
    pat = re.compile(
        r"^\s*([A-Za-z_]\w*)\s*=\s*(?:torch\.)?"
        r"(randn|randint|full|zeros|empty|tensor)\((.*)\)\s*$", re.M)
    for path in files:
        text = None
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            _log.debug("skip unreadable file %s", path)
        if text is None:
            continue
        m = re.search(r"def get_inputs\(\):(.*?)(?=\ndef |\Z)", text, re.S)
        if not m:
            continue
        body = m.group(1)
        seen = set()
        for rm in pat.finditer(body):
            name, args = rm.group(1), rm.group(3)
            if name in seen:
                continue
            # torch.full((2,3), 1.0) -> shape is the first parenthesized tuple
            nested = re.match(r"\s*\((.*?)\)", args)
            shape_src = nested.group(1) if nested else re.split(
                r"\b(?:dtype|device|requires_grad|layout|pin_memory)\s*=", args)[0]
            shape_toks = [t for t in re.findall(r"[A-Za-z_]\w*|\d+", shape_src)
                          if t not in ("torch", "randn", "randint", "full", "zeros", "empty", "tensor")]
            dtype = re.search(r"dtype\s*=\s*torch\.(\w+)", args)
            inputs.append({
                "name": name,
                "shape": shape_toks,
                "dtype": dtype.group(1) if dtype else "",
            })
            seen.add(name)
        break
    return inputs


# ---------------------------------------------------------------------------
# dfx_data.json -> attempts
# ---------------------------------------------------------------------------


def _tok_num(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def tk0() -> dict:
    """Zero token counter (same keys as token_key, minus the provenance tag)."""
    return {"total": 0, "input": 0, "output": 0, "reasoning": 0,
            "cache_read": 0, "cache_write": 0}


def token_key(tokens: dict) -> dict:
    """Normalize one token counter.

    OpenCode messages may carry only the per-part counts, with no `total`. The
    repo convention (pypto-op-monitor/references/log-schema.md §3.2) is
    total = input + output + reasoning + cache.read + cache.write, so a missing
    total is derived from the parts instead of defaulting to 0 (review #18).
    An explicitly provided non-zero total always wins; `total_source` records
    which one was used (`provided` / `derived` / `none`).
    """
    t = tokens or {}
    cache = t.get("cache") if isinstance(t.get("cache"), dict) else {}
    parts = {
        "input": _tok_num(t.get("input")),
        "output": _tok_num(t.get("output")),
        "reasoning": _tok_num(t.get("reasoning")),
        "cache_read": _tok_num(t.get("cache_read", cache.get("read"))),
        "cache_write": _tok_num(t.get("cache_write", cache.get("write"))),
    }
    raw_total = t.get("total")
    total = _tok_num(raw_total)
    if isinstance(raw_total, (int, float)) and total > 0:
        source = "provided"
    else:
        total = sum(parts.values())
        source = "derived" if total else "none"
    return {"total": total, **parts, "total_source": source}


def node_time_bounds(node: dict) -> tuple[int | None, int | None]:
    """Compute [start_ms, end_ms] for a node from messages + exec_records.

    Robust to missing/partial time fields: start_ms may be 0 (valid epoch edge),
    so explicit None checks are used (not truthiness).
    """
    lo = None
    hi = None
    for m in node.get("messages", []):
        t = m.get("time") or {}
        if t.get("created") is not None:
            lo = t["created"] if lo is None else min(lo, t["created"])
        if t.get("completed") is not None:
            hi = t["completed"] if hi is None else max(hi, t["completed"])
    for r in node.get("exec_records", []):
        if r.get("start_ms") is not None:
            lo = r["start_ms"] if lo is None else min(lo, r["start_ms"])
        if r.get("end_ms") is not None:
            hi = r["end_ms"] if hi is None else max(hi, r["end_ms"])
    return lo, hi


def build_attempt(att_key: str, att_data: dict) -> dict:
    nodes = att_data.get("nodes", [])
    root_info = att_data.get("root_info", {})

    node_out = []
    for n in nodes:
        start_ms, end_ms = node_time_bounds(n)
        # agent: derive from exec_records / messages
        agent = ""
        recs = n.get("exec_records", [])
        if recs:
            agent = recs[0].get("agent", "")
        elif n.get("messages"):
            for m in n["messages"]:
                if m.get("agent"):
                    agent = m["agent"]
                    break
        model = ""
        llm_calls = 0
        for m in n.get("messages") or []:
            if m.get("role") == "assistant":
                llm_calls += 1
            if not model and m.get("model"):
                model = m["model"]
        node_out.append({
            "order": n.get("order", 0),
            "id": n.get("id", ""),
            "parent_id": n.get("parent_id"),
            "title": n.get("title", ""),
            "stage": n.get("stage", ""),
            "agent": agent,
            "model": model,
            "llm_calls": llm_calls,
            "skill_loads": sum(1 for r in recs if r.get("kind") == "tool" and r.get("tool") == "skill"),
            "msg_count": n.get("msg_count", 0),
            "wall_sec": round(n["duration_sec"], 1) if n.get("duration_sec") is not None else 0.0,
            "active_sec": round(n["active_sec"], 1) if n.get("active_sec") is not None else 0.0,
            "tokens": token_key(n.get("tokens", {})),
            "start_ms": start_ms,
            "end_ms": end_ms,
            "start_time": fmt_ms(start_ms),
            "end_time": fmt_ms(end_ms),
        })

    # flatten exec records with session info
    exec_records = []
    for n in nodes:
        sid = n.get("id", "")
        order = n.get("order", 0)
        for r in n.get("exec_records", []):
            dur = r.get("duration_sec")
            raw_status = r.get("status", "")
            # dashboard schema only distinguishes error vs non-error; normalize
            # transient statuses (pending/in_progress/...) to completed
            status = raw_status if raw_status == "error" else ("completed" if raw_status else "")
            exec_records.append({
                "agent": r.get("agent", ""),
                "tool": r.get("tool", ""),
                "kind": r.get("kind", "tool"),
                "category": r.get("category", ""),
                "status": status,
                "start_ms": r.get("start_ms"),
                "end_ms": r.get("end_ms"),
                "duration_sec": round(dur, 3) if dur is not None else None,
                "desc": r.get("desc", ""),
                "session_id": sid,
                "session_order": order,
            })
    exec_records.sort(key=lambda x: x["start_ms"] or 0)

    # aggregate per stage
    stage_map: dict = {}
    for n in node_out:
        st = stage_map.setdefault(n["stage"], {
            "stage": n["stage"],
            "session_count": 0,
            "wall_sec": 0.0,
            "active_sec": 0.0,
            "tokens": tk0(),
            "agents": [],
        })
        st["session_count"] += 1
        st["wall_sec"] = round(st["wall_sec"] + n["wall_sec"], 1)
        st["active_sec"] = round(st["active_sec"] + n["active_sec"], 1)
        for k in st["tokens"]:
            st["tokens"][k] += n["tokens"][k]
        if n["agent"] and n["agent"] not in st["agents"]:
            st["agents"].append(n["agent"])
    stages = list(stage_map.values())

    total_tokens = tk0()
    for st in stages:
        for k in total_tokens:
            total_tokens[k] += st["tokens"][k]

    # 事件/工具调用统计：tool_calls 仅统计工具调用（reasoning/text 等事件单独计数）
    tool_recs = [r for r in exec_records if r.get("kind") == "tool"]
    err = sum(1 for r in tool_recs if r["status"] == "error")
    root = node_out[0] if node_out else {}
    rinfo_t = root_info.get("time", {})
    return {
        "id": att_key,
        "label": att_key.replace("_", " ").title(),
        "status": "completed" if att_key != "attempt_01" else "interrupted",
        "root_session_id": root_info.get("id", ""),
        "created": fmt_ms(rinfo_t.get("created")),
        "updated": fmt_ms(rinfo_t.get("updated")),
        "created_ms": rinfo_t.get("created"),
        "updated_ms": rinfo_t.get("updated"),
        "wall_sec": round(root.get("wall_sec", 0), 1),
        "active_sec": round(root.get("active_sec", 0), 1),
        "tokens": token_key(root.get("tokens", total_tokens)),
        "stages_total": total_tokens,
        "stages": stages,
        "nodes": node_out,
        "exec_records": exec_records,
        "tool_calls": {"total": len(tool_recs), "error": err},
        "events_total": len(exec_records),
        "record_reasoning": sum(1 for r in exec_records if r.get("kind") == "reasoning"),
        "record_text": sum(1 for r in exec_records if r.get("kind") == "text"),
    }


# ---------------------------------------------------------------------------
# fracture points
# ---------------------------------------------------------------------------

# Fracture-point report headings come in several template variants:
#   A) `### 4.1 [FP-01-1] C5-意外中断`   (standard, dash-prefixed id)
#   B) `### 4.1 [FP1] ...` / `### 5.1 [FP01] ...`   (bracketed, no dash)
#   C) `### FP-01-S1 | C5-意外中断 | 致命 | 置信度: 高`   (pipe-separated)
#   D) `### 1. C5-001: Session ...`   (numbered + type-code id)
#   E) `### [FP-T2-01] Type-2: ...`   (excluded items, no numeric prefix)
FP_BRACKET_RE = re.compile(r"^###\s+(?:[\d.]+\s+)?\[(FP?[\w-]*)\]\s*(.*)$")
FP_PIPE_RE = re.compile(r"^###\s+(FP[\w-]+)\s*\|\s*(.+)$")
FP_NUMTYPE_RE = re.compile(r"^###\s+\d+\.\s*([A-Z]\d+-\d+):\s*(.*)$")
FIELD_RE = re.compile(r"^\s*[-*]\s*\*\*([^*]+)\*\*:\s*(.*)$")
TABLE_ROW_RE = re.compile(r"^\s*\|\s*(.*?)\s*\|\s*$")

# 归属 agent：分析单元是整个对话（root + 所有子 agent），但每个断裂点必须归属到
# 责任 agent —— 调度类（task 派发/返回、中断恢复、用户介入）归主 agent，
# 其余归首个信号所在的子 agent。字段名兼容若干写法。
AGENT_FIELD_KEYS = ("归属 agent", "归属Agent", "归属 Agent", "归属", "Agent", "agent")
SUBAGENT_ID_RE = re.compile(r"sub[_\s-]?agent[_\s-]?(\d+)", re.I)
AGENT_ROLE_RE = re.compile(r"[（(]\s*([^）)]+?)\s*[）)]")
MAIN_AGENT_ALIASES = ("主 agent", "主agent", "主 session", "主会话", "main", "main_agent", "root")

# 证据链 / 三类分档 / Issue 门禁（见 pypto-fracture-point-detector/references/evidence-chain.md）
EVID_ITEM_RE = re.compile(r"^\s*\d+\.\s*\*\*([^*]+?)\*\*[:：]\s*(.*)$")
# 允许把 标题/类别/最小复现/Issue 建议 写成 `#### 标题` + 下一行内容（报告模板的形式）
HEADING_VALUE_FIELDS = ("标题", "类别", "断裂点域", "最小复现", "Issue 建议", "归属 agent", "归属依据")


def heading_field_key(hname: str) -> str:
    """Normalize a `#### <field>` heading to a known field key (review #15).

    The detector's official template writes `#### 类别（分档）`, `#### 归属 agent（可选）`
    etc.; matching only the bare name used to drop the value entirely.
    """
    base = re.split(r"[（(]", (hname or "").strip())[0].strip()
    base = base.rstrip(":：").strip()
    if base in HEADING_VALUE_FIELDS:
        return base
    low = base.lower()
    for k in HEADING_VALUE_FIELDS:
        if low == k.lower():
            return k
    return ""
DOMAIN_ALIASES = {"框架": "框架", "framework": "框架", "工作流": "工作流", "workflow": "工作流",
                  "其他": "其他", "other": "其他"}
ISSUE_PREFIX_RE = re.compile(r"^\s*\[[^\]]+\]\s*[:：]\s*")
CATEGORY_ALIASES = {"缺陷": "缺陷", "defect": "缺陷", "缺失": "缺失", "gap": "缺失",
                    "偶发": "偶发", "anomaly": "偶发"}


def parse_category(raw) -> str:
    t = str(raw or "").strip()
    if not t:
        return ""
    for k, v in CATEGORY_ALIASES.items():
        if k in t.lower() or k in t:
            return v
    return ""


def parse_domain(raw) -> str:
    t = str(raw or "").strip()
    if not t:
        return ""
    for k, v in DOMAIN_ALIASES.items():
        if k in t.lower() or k in t:
            return v
    return ""


ISSUE_URL_RE = re.compile(r"https?://[^\s)）\]>\"']+")
# a formal tracker URL: .../issues/123, .../merge_requests/123, .../pulls/123
FORMAL_ISSUE_RE = re.compile(r"/(?:issues?|pulls?|merge_requests?|bugs?|tickets?)/\w+", re.I)
WATCH_RE = re.compile(r"暂不可提单|暂不提单|暂缓提单|待观察|暂无法提单|观察后再提", re.I)
NO_ISSUE_RE = re.compile(r"不提单|不提\s*issue|不建议提单|无需提单", re.I)
CONFIRMED_RE = re.compile(r"可提单|已确认|建议提单|已提单|bug\s*report", re.I)


def _is_confirmed_defect(confirmed, category, kind):
    return bool(confirmed) or category == "缺陷" or kind == "Bug Report"


def parse_issue(advice: str, declared_type: str = "", category: str = "",
                has_repro: bool = False) -> dict:
    """Issue 门禁（review #22）：区分「待观察 / 可提单 / 已提单 / 不提单 / 未提供」。

    A plain reference URL used to be promoted to a formal Issue link, and 偶发
    points were marked ready even without reproducible evidence. Now:
      * 偶发 / "暂不可提单" / "待观察"    -> 待观察（链接只作为资料）
      * 明确"不提单"                      -> 不提单
      * 正式 tracker URL + 已确认/缺陷     -> 已提单，才显示为 Issue 链接
      * 明确"可提单/已确认" + 缺陷 + 最小复现 -> 可提单（缺失类只保留需求文案，不给提单资格）
      * 其他                              -> 待观察
    """
    text = (advice or "").strip()
    urls = ISSUE_URL_RE.findall(text)
    url = urls[0] if urls else ""
    formal = bool(url) and bool(FORMAL_ISSUE_RE.search(url))
    low = text.lower()
    # 正文里明确写了类型时以正文为准（与旧行为一致），否则用报告表格声明的类型
    kind = ""
    if "bug" in low:
        kind = "Bug Report"
    elif "requirement" in low or "需求" in text:
        kind = "Requirement"
    elif "documentation" in low or "文档" in text:
        kind = "Documentation"
    if not kind:
        kind = declared_type or ""
    confirmed = bool(CONFIRMED_RE.search(text))
    if not text:
        state, ready = "未提供", False
    elif WATCH_RE.search(text):
        state, ready = "待观察", False
    elif NO_ISSUE_RE.search(text):
        state, ready = "不提单", False
    elif category == "偶发":
        state, ready = "待观察", False
    elif formal and _is_confirmed_defect(confirmed, category, kind):
        # 已经存在正式 tracker 链接是既成事实，仍按已提单展示
        state, ready = "已提单", True
    elif confirmed and category == "缺陷" and has_repro:
        # issue #328 的门禁：只有附最小复现的缺陷才算"可提单"。缺失类的通用需求
        # 文案保留在 issue_advice / issue_kind 里，但不给正式提单资格（review R2-14）
        state, ready = "可提单", True
    else:
        state, ready = "待观察", False
    issue_link = url if (state == "已提单" and formal) else ""
    return {"issue_state": state, "issue_ready": ready,
            "issue_link": issue_link,
            "reference_link": url if (url and not issue_link) else "",
            # 类型标签始终保留（缺失类的 Requirement 文案仍要展示），
            # 提单资格只由 issue_state / issue_ready 表达
            "issue_kind": kind}


def parse_agent(raw) -> dict:
    """Normalize the report's 归属 agent into {agent, agent_id, agent_kind, agent_role}."""
    label = re.sub(r"\s+", " ", str(raw or "")).strip(" -—·:：")
    if not label:
        return {"agent": "", "agent_id": "unassigned", "agent_kind": "unknown",
                "agent_role": "", "agent_source": "none"}
    m = SUBAGENT_ID_RE.search(label)
    if m:
        role = AGENT_ROLE_RE.search(label)
        role = role.group(1).strip() if role else ""
        if not role:
            role = SUBAGENT_ID_RE.sub("", label).strip(" -—·:：（）()")
        return {"agent": label, "agent_id": f"subagent_{int(m.group(1)):02d}",
                "agent_kind": "subagent", "agent_role": role, "agent_source": "report"}
    if label.lower() in MAIN_AGENT_ALIASES or label.startswith("主"):
        return {"agent": label, "agent_id": "main", "agent_kind": "main",
                "agent_role": label, "agent_source": "report"}
    ident = re.sub(r"[^\w]+", "_", label).strip("_").lower() or "unassigned"
    return {"agent": label, "agent_id": ident, "agent_kind": "unknown",
            "agent_role": label, "agent_source": "report"}


def parse_priority_table(lines: list) -> dict:
    """Parse the '## 3. 优先修复列表' table: {FP-id: {entity, stage, workaround, ...}}."""
    rows: dict = {}
    in_table = False
    header = None
    for line in lines:
        s = line.strip()
        if s.startswith("| 优先级 |"):
            in_table = True
            header = [c.strip() for c in s.strip("|").split("|")]
            continue
        if not in_table:
            continue
        m = TABLE_ROW_RE.match(s)
        if not m:
            continue
        cells = [c.strip() for c in m.group(1).split("|")]
        if all(re.match(r"^:?-+:?$", c or "-") for c in cells):
            continue  # separator row
        if not cells or not header:
            continue
        fp_id = ""
        for _, c in enumerate(cells):
            if c.startswith("FP-"):
                fp_id = c
                break
        if not fp_id:
            continue
        row = {header[i]: cells[i] for i in range(min(len(header), len(cells)))}
        rows[fp_id] = {
            "entity": row.get("实体", ""),
            "stage": row.get("对应阶段", ""),
            "workaround": row.get("解决/绕过耗时", ""),
            "issue_type": row.get("Issue 类型", ""),
            "confidence": row.get("置信度", ""),
            "priority": row.get("优先级", ""),
            "type": row.get("类型", ""),
            "agent": row.get("归属 agent", row.get("归属Agent", row.get("归属 Agent", ""))),
        }
    return rows


def parse_fracture_md(path: str) -> list:
    """Parse one fracture-points report markdown file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return []

    points = []
    cur = None
    cur_field = None
    in_desc = False
    in_evidence = False
    in_comment = False
    for line in lines:
        s = line.strip()
        # 模板里的写作指导注释（<!-- ... -->）不是字段值，整段跳过（review #15）
        if in_comment:
            if "-->" in s:
                in_comment = False
            continue
        if s.startswith("<!--"):
            if "-->" not in s:
                in_comment = True
            continue
        m = FP_BRACKET_RE.match(s)
        m_pipe = None
        if not m:
            m_pipe = FP_PIPE_RE.match(s)
            m = m_pipe
        if not m:
            m = FP_NUMTYPE_RE.match(s)
        if m:
            if cur:
                points.append(cur)
            fields = {}
            if m_pipe:
                # `### FP-01-S1 | C5-意外中断 | 致命 | 置信度: 高`
                parts = [p.strip() for p in m_pipe.group(2).split("|")]
                if len(parts) > 0 and parts[0]:
                    fields["类型"] = parts[0]
                if len(parts) > 1 and parts[1]:
                    fields["优先级"] = parts[1]
                if len(parts) > 2 and parts[2]:
                    fields["置信度"] = re.sub(r"^置信度:\s*", "", parts[2]).strip()
            cur = {"id": m.group(1), "title_raw": m.group(2).strip(), "_fields": fields,
                   "_body": "", "_evidence": []}
            cur_field = None
            in_desc = False
            in_evidence = False
            continue
        if cur is None:
            continue
        if line.strip().startswith("#### "):
            hname = line.strip()[5:].strip()
            cur_field = None
            in_desc = "问题描述" in hname
            in_evidence = "证据链" in hname
            key = heading_field_key(hname)
            if key:
                cur["_pending_field"] = key
            continue
        if cur.get("_pending_field") and line.strip():
            cur["_fields"][cur.pop("_pending_field")] = line.strip()
            continue
        fm = FIELD_RE.match(line)
        if fm:
            cur_field = fm.group(1).strip()
            cur["_fields"][cur_field] = fm.group(2).strip()
            in_desc = False
            in_evidence = cur_field in ("证据链", "证据")
            continue
        if in_evidence:
            em = EVID_ITEM_RE.match(line)
            if em:
                cur["_evidence"].append({"step": em.group(1).strip(), "text": em.group(2).strip()})
                continue
        if line.strip() == "":
            continue
        if in_desc:
            cur["_body"] += line.strip()

    if cur:
        points.append(cur)

    prio = parse_priority_table(lines)
    out = []
    for p in points:
        fields = p["_fields"]
        meta = prio.get(p["id"], {})
        time_ms = parse_cst_time(fields.get("发生时间", ""))
        raw_agent = ""
        for k in AGENT_FIELD_KEYS:
            if fields.get(k):
                raw_agent = fields[k]
                break
        if not raw_agent:
            raw_agent = meta.get("agent", "")
        raw_title = fields.get("标题", "") or fields.get("建议 Issue 标题", p["title_raw"])
        title = str(raw_title).strip().strip("`").strip()
        title = ISSUE_PREFIX_RE.sub("", title).strip().strip("`").strip()
        category = parse_category(fields.get("类别", fields.get("分档", "")))
        domain = parse_domain(fields.get("断裂点域", fields.get("域", "")))
        repro_raw = str(fields.get("最小复现", "") or "").strip()
        has_repro = bool(repro_raw) and not repro_raw.startswith("未取得")
        issue = parse_issue(fields.get("Issue 建议", fields.get("Issue", "")),
                            fields.get("Issue 类型", meta.get("issue_type", "")),
                            category=category, has_repro=has_repro)
        out.append({
            "id": p["id"],
            "title": title,
            "category": category,
            "domain": domain,
            "evidence_chain": p.get("_evidence") or [],
            "minimal_repro": fields.get("最小复现", ""),
            "issue_advice": fields.get("Issue 建议", fields.get("Issue", "")),
            **issue,
            "type": fields.get("类型", meta.get("type", "")),
            "priority": fields.get("优先级", meta.get("priority", "")),
            "root_cause": fields.get("根因归属", ""),
            "stage": fields.get("对应阶段", meta.get("stage", "")),
            "time": fields.get("发生时间", ""),
            "time_ms": time_ms,
            "issue_type": fields.get("Issue 类型", meta.get("issue_type", "")),
            "entity": fields.get("实体", meta.get("entity", "")),
            "workaround": fields.get("解决/绕过耗时", meta.get("workaround", "")),
            "confidence": fields.get("置信度", meta.get("confidence", "")),
            "agg_class": fields.get("聚合分类", ""),
            "summary": (p["_body"] or fields.get("分类依据", "")).strip(),
            **parse_agent(raw_agent),
        })
    return out


FRACTURE_AGGREGATE_RE = re.compile(r"^(benchmark|readme|index|summary|聚合)", re.I)


def op_name_in_filename(fname: str, op_name: str) -> bool:
    """Does this report filename belong to `op_name`? Whole-token match only.

    A bare substring test let `RmsNorm` pick up `RmsNormFwd_fracture.md`
    (review R2-7), so the name must be delimited by non-alphanumeric characters.
    """
    if not op_name:
        return True
    return re.search(r"(?<![0-9a-z])" + re.escape(op_name) + r"(?![0-9a-z])",
                     fname, re.I) is not None


def find_fracture_reports(op_dir: str, op_name: str = "", extra_roots=None) -> list:
    """Every per-operator fracture report that belongs to THIS operator (review #14).

    The detector writes `<op>/fracture-points/*.md`, while the aggregator (and
    hand-prepared inputs) keep them in the report root `<root>/fracture-points/`.
    Planner inventory, dashboard generation and the report-copy step must see the
    same list, so discovery lives here and accepts both layouts. Cross-operator
    aggregate files (`benchmark_fracture_report.md`, `README.md`) are never
    parsed as operator data, and files found in a SHARED root must mention this
    operator's name.
    """
    op_dir = os.path.abspath(op_dir)
    own = os.path.join(op_dir, "fracture-points")
    cands = [own]
    up = op_dir
    for _ in range(3):
        up = os.path.dirname(up)
        if not up or up == os.path.dirname(up):
            break
        cands.append(os.path.join(up, "fracture-points"))
        cands.append(os.path.join(up, "pto_case", os.path.basename(op_dir), "fracture-points"))
    for r in (extra_roots or []):
        if r:
            cands.append(os.path.join(r, "fracture-points"))
            cands.append(r)
    out, seen, seen_names = [], set(), set()
    for d in cands:
        if not d or not os.path.isdir(d):
            continue
        shared = os.path.realpath(d) != os.path.realpath(own)
        for path in sorted(glob.glob(os.path.join(d, "*.md"))):
            rp = os.path.realpath(path)
            if rp in seen:
                continue
            fname = os.path.basename(path)
            if FRACTURE_AGGREGATE_RE.match(fname):
                continue
            if shared:
                if not op_name_in_filename(fname, op_name or os.path.basename(op_dir.rstrip("/"))):
                    continue
                # the operator's own copy wins over a same-named shared-root copy
                if fname in seen_names:
                    continue
            seen.add(rp)
            seen_names.add(fname)
            out.append(path)
    return out


def collect_fracture_points(op_dir: str, op_name: str = "") -> dict:
    """Return {group: [fracture points]}, each point tagged with its source report
    filename (report_file) so the dashboard can open the exact md section.

    The analysis unit is the WHOLE conversation, so a report is normally one per
    operator (`{level}_{op}_fracture.md`). Legacy per-attempt reports
    (`*_attempt_01.md`) are still accepted; attempt-less reports are grouped
    under the synthetic key `"whole"` and fall back to every attempt.
    """
    result: dict = {}
    for path in find_fracture_reports(op_dir, op_name):
        fname = os.path.basename(path)
        m = re.search(r"attempt[_]?(\d+)", fname)
        if m:
            key = f"attempt_{int(m.group(1)):02d}"
        elif re.search(r"fracture|断裂点", fname, re.I):
            key = "whole"
        else:
            continue
        points = parse_fracture_md(path)
        for p in points:
            p["report_file"] = fname
        result.setdefault(key, []).extend(points)
    return result


# ---------------------------------------------------------------------------
# performance section (report_body.md section 4)
# ---------------------------------------------------------------------------


def _lat_values(line: str) -> list:
    out = []
    for m in re.finditer(r"((?:\d+(?:\.\d+)?)(?:\s*/\s*\d+(?:\.\d+)?)*)\s*[uUµμ]s", line):
        out.extend(float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(1)))
    return out


def _end_raw(line: str) -> str:
    m = re.search(
        r"(?:结束|完成|end)\s*[：:=]?\s*"
        r"(\d{4}-\d{2}-\d{2}[ T]\d{1,2}:\d{2}(?::\d{2})?"
        r"|\d{1,2}:\d{2}(?::\d{2})?"
        r"|[Tt]?\+?\d+\s*(?:分钟|分|min|mins|m))", line)
    return m.group(1) if m else ""


TREND_METRICS = {
    "latency": {"label": "耗时", "unit": "us"},
    "score": {"label": "官方总分", "unit": "分"},
    "speedup": {"label": "加速比", "unit": "x"},
    "hap": {"label": "HAP", "unit": ""},
}


def _strip_parens(text: str) -> str:
    """Remove parenthetical notes so secondary metrics are not picked up from prose."""
    out = re.sub(r"（[^）]*）", " ", text)
    return re.sub(r"\([^)]*\)", " ", out)


def _score_values(text: str) -> list:
    out = []
    for pat in (r"(?:官方\s*)?总分\s*[:：]?\s*=?\s*([\d.]+)",
                r"\boverall_score\s*[:：=]?\s*([\d.]+)",
                r"\bscore\s*[:：=]?\s*([\d.]+)"):
        out.extend(float(x) for x in re.findall(pat, text, re.I))
    return out


def _speedup_values(text: str) -> list:
    out = []
    for pat in (r"(?:平均|avg|平均加速比|speedup)\s*[:：]?\s*=?\s*([\d.]+)\s*[x×]",
                r"(?:加速比|speedup)\s*[:：=]?\s*([\d.]+)\s*[x×]?"):
        out.extend(float(x) for x in re.findall(pat, text, re.I))
    return out


def _hap_values(text: str) -> list:
    return [float(x) for x in re.findall(r"\bHAP\s*[:：=]?\s*([\d.]+)", text, re.I)]


def _line_metrics(line: str, full: bool) -> dict:
    """Extract global metric values from one trend line.

    Entry/final lines are parsed in full (values often sit inside parentheses);
    round lines only use text outside parentheses so per-case deltas / notes do
    not become a fake global series.
    """
    text = line if full else _strip_parens(line)
    metrics = {}
    lat = _lat_values(text)
    if "→" in text and len(lat) > 1:
        lat = []  # per-case a → b delta, not a global latency point
    if lat:
        metrics["latency"] = lat
    for key, fn in (("score", _score_values), ("speedup", _speedup_values),
                    ("hap", _hap_values)):
        vals = fn(text)
        if vals:
            metrics[key] = vals
    return metrics


def parse_perf_trends(report_body: str) -> dict:
    """Parse the performance-trend section into one series per metric.

    The parser is deliberately format-tolerant: it accepts `4.2 性能趋势`, any
    fenced block containing an entry-baseline marker, `#N`/tree/plain nodes,
    entry/final markers, absolute or `+N min` end times, and metrics written as
    latency (us/µs/μs), 总分/score, 加速比/speedup or HAP. A multi-value cell
    (multiple cases on one node) is averaged. Missing metrics stay empty rather
    than being invented.
    """
    m = re.search(r"#{2,4}\s*4\.2\b(.*?)(?=\n#{2,4}\s*4\.3\b|\n#{2,4}\s*4\.\d|\n##\s|\Z)",
                  report_body, re.S)
    sec = m.group(1) if m else ""
    if not sec:
        for block in re.findall(r"```[^\n]*\n(.*?)```", report_body, re.S):
            if "入口基线" in block or re.search(r"^\s*基线", block, re.M):
                sec = block
                break
    if not sec:
        return {}

    nodes = []
    cur = None

    def flush():
        nonlocal cur
        if cur:
            if cur["metrics"]:
                nodes.append(cur)
            cur = None

    for raw_line in sec.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        if line.startswith(("注", "备注", "说明", ">")):
            flush()
            continue
        if line.startswith("|"):
            flush()
            continue
        low = line.lower()
        if "golden" in low or "理想参考" in line:
            flush()
            continue
        idxm = re.search(r"#\s*(\d+)", line)
        is_entry = ("入口基线" in line) or bool(re.match(r"^[-*]?\s*基线", line))
        is_final = ("最终交付" in line) or bool(re.match(r"^[└─├\-*\s]*最终", line))
        is_node = bool(idxm or is_entry or is_final or line.startswith(("└─", "├─")))
        if is_node:
            flush()
            is_fp_line = (not idxm and not is_entry and not is_final
                          and any(k in line for k in ("筛查", "未晋级", "劣化")))
            if is_fp_line:
                continue
            if idxm:
                label = f"#{idxm.group(1)}"
            elif is_entry:
                label = "入口基线"
            elif is_final:
                label = "最终交付"
            else:
                label = (re.sub(r"^[└─├\-*\s]+", "", line).split() or ["v"])[0]
            nm = re.search(r"（(.+)）", line)
            cur = {
                "label": label,
                "idx": int(idxm.group(1)) if idxm else None,
                "note": nm.group(1) if nm else "",
                "raw": line,
                "end_raw": _end_raw(line),
                "metrics": _line_metrics(line, full=bool(is_entry or is_final)),
            }
            if is_final and not is_entry:
                flush()
            continue
        metrics = _line_metrics(line, full=False)
        if not metrics:
            flush()
            continue
        if cur is None:
            label = re.sub(r"^[└─├\-*\s]+", "", line).split(" ")[0]
            cur = {"label": label, "idx": None, "note": "", "raw": line,
                   "end_raw": _end_raw(line), "metrics": {}}
        for key, vals in metrics.items():
            cur["metrics"].setdefault(key, []).extend(vals)
    flush()

    series = {}
    for node in nodes:
        for key, vals in node["metrics"].items():
            if not vals:
                continue
            val = round(sum(vals) / len(vals), 3)
            point = {
                "label": node["label"], "value": val, "note": node["note"],
                "raw": node["raw"], "idx": node["idx"], "end_raw": node["end_raw"],
            }
            if key == "latency":
                point["value_us"] = val
            series.setdefault(key, {
                "key": key,
                "label": TREND_METRICS[key]["label"],
                "unit": TREND_METRICS[key]["unit"],
                "points": [],
                "synthetic": False,
            })["points"].append(point)
    # Single-point series are filtered in build_performance (not a trend).
    return series


def parse_perf_trend(report_body: str) -> list:
    """Backward-compatible latency trend parser (see parse_perf_trends)."""
    return (parse_perf_trends(report_body).get("latency") or {}).get("points", [])


def report_ts_ms(raw) -> int | None:
    """Parse a report timestamp (naive read in report tz, explicit offset honored)."""
    if not raw:
        return None
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        # CANN Bench writes datetime.now().isoformat() — local time with no offset.
        # Treating it as UTC shifted every round by the UTC offset (a +08:00 run
        # showed the first round at +485 min), so naive stamps are read as CST and
        # explicit offsets in the report are kept as-is (review R2-15).
        dt = dt.replace(tzinfo=TZ_CST)
    return int(dt.timestamp() * 1000)


def _resolve_report_path(path, base_dirs) -> str | None:
    """Resolve a (possibly relative) official-report path against the operator dirs.

    `result.json` often stores a path relative to the operator package; joining
    it with the process CWD silently finds nothing when the tool is run from
    elsewhere (review #11).
    """
    if not path:
        return None
    p = str(path).strip()
    if os.path.isabs(p):
        return p if os.path.isfile(p) else None
    for b in base_dirs:
        if not b:
            continue
        cand = os.path.realpath(os.path.join(b, p))
        if os.path.isfile(cand):
            return cand
    return None


def _official_report_dirs(op_dir: str, res: dict, warn=None) -> list:
    """Directories that may hold archived per-round official eval JSONs."""
    src = _source_dir(op_dir, res)
    bases = [src, op_dir]
    explicit = res.get("official_report") or res.get("official_report_path")
    dirs = []
    resolved = _resolve_report_path(explicit, bases)
    if resolved:
        dirs.append(os.path.dirname(resolved))
    elif explicit:
        _warn(warn, f"result.json 指向的官方报告不存在（{explicit}），逐轮趋势改由归档目录发现")
    for b in bases:
        for sub in ("official_report", "reports", "cann_bench", ""):
            d = os.path.realpath(os.path.join(b, sub)) if sub else os.path.realpath(b)
            if os.path.isdir(d):
                dirs.append(d)
    seen, out = set(), []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def official_round_reports(op_dir: str, res: dict, warn=None) -> list:
    """Candidate official eval JSONs (one per round), de-duplicated by run.

    Multi-operator reports are resolved per operator (#7) and paths are resolved
    against the operator/source dirs instead of the CWD (#11).
    """
    op_name = res.get("op_name") or os.path.basename(op_dir.rstrip("/"))
    dirs = _official_report_dirs(op_dir, res, warn)
    finals, others = set(), set()
    for d in dirs:
        rec = os.path.basename(d) == "reports"
        pattern = "**/" if rec else ""
        finals.update(glob.glob(os.path.join(d, pattern + "*final_eval*.json"), recursive=rec))
        others.update(glob.glob(os.path.join(d, pattern + "*eval*.json"), recursive=rec))
    # 只在没有官方 final 报告时才回退到所有 eval json（避免把其余
    # correctness/performance/自建 lstm_eval_* 当成轮次）。
    paths = finals if len(finals) >= 2 else others
    picked: dict = {}
    ambiguous = 0
    for p in sorted(set(os.path.realpath(x) for x in paths)):
        d = read_json(p) or {}
        entry = select_operator_entry(d, op_name, res)
        if not entry:
            if len(d.get("operators") or []) > 1:
                ambiguous += 1
            continue
        cases = entry.get("cases") or []
        if not isinstance(cases, list) or not cases:
            continue
        ts = report_ts_ms(d.get("timestamp") or d.get("eval_code"))
        if ts is None:
            continue
        elapsed = [c.get("elapsed_us") for c in cases if valid_perf_measurement(c)]
        mean_elapsed = round(sum(elapsed) / len(elapsed), 3) \
            if elapsed and len(elapsed) == len(cases) else None
        score = entry.get("score")
        overall = d.get("overall_score")
        if score is None:
            score = overall
        key = (ts // 60000, round(float(score or 0), 4),
               None if mean_elapsed is None else round(mean_elapsed, 1))
        prefer = "final_eval" in os.path.basename(p)
        if key not in picked or prefer:
            picked[key] = {
                "ts": ts, "eval_code": d.get("eval_code") or os.path.basename(p),
                "score": score, "overall_score": overall,
                "avg_speedup": entry.get("avg_speedup"),
                "mean_elapsed": mean_elapsed, "n_cases": len(cases),
                "path": p,
            }
    if not picked and ambiguous:
        _warn(warn, f"归档的 {ambiguous} 份官方报告含多个算子且无法唯一匹配 {op_name}，逐轮趋势为空")
    return sorted(picked.values(), key=lambda r: r["ts"])


def build_official_round_trends(op_dir: str, res: dict, task_start_ms: int | None,
                                warn=None) -> dict:
    """Per-round latency / score / speedup series from archived official eval JSONs.

    A multi-case operator has no single latency in report_body 4.2; the archived
    official reports do carry per-case `elapsed_us` for every round, so derive
    the trend from them instead of synthesising a two-point baseline/final line.
    The score series uses the matched operator entry's own `score`; the batch-wide
    `overall_score` is kept as an annotation, never as the plotted value (#7).
    """
    rounds = official_round_reports(op_dir, res, warn)
    if len(rounds) < 3:
        if rounds:
            _warn(warn, f"官方归档报告只有 {len(rounds)} 轮（<3），逐轮趋势未采用")
        return {}
    series = {
        "latency": {"key": "latency", "label": "耗时（逐 case 平均）",
                    "unit": "us", "synthetic": False, "source": "official_reports", "points": []},
        "score": {"key": "score", "label": TREND_METRICS["score"]["label"],
                  "unit": "分", "synthetic": False, "source": "official_reports", "points": []},
        "speedup": {"key": "speedup", "label": "平均加速比",
                    "unit": "x", "synthetic": False, "source": "official_reports", "points": []},
    }
    for _, r in enumerate(rounds, 1):
        overall = r.get("overall_score")
        note = f"{r['eval_code']} · {r['n_cases']} case"
        if overall is not None and r.get("score") is not None \
                and round(float(overall), 4) != round(float(r["score"]), 4):
            note += f" · 算子分 {round(float(r['score']), 4)} / 整批总分 {round(float(overall), 4)}"
        base = {
            "label": datetime.datetime.fromtimestamp(
                r["ts"] / 1000, datetime.timezone(datetime.timedelta(hours=8))
            ).strftime("%m-%d %H:%M"), "idx": None,
            "note": note,
            "raw": f"{r['eval_code']} score={r['score']} avg_speedup={r['avg_speedup']}",
            "overall_score": overall, "report": os.path.basename(r.get("path") or ""),
            "end_raw": "", "anchor_ms": r["ts"],
            "anchor_rel_min": int(round((r["ts"] - task_start_ms) / 60000))
            if task_start_ms else None,
        }
        if r["mean_elapsed"] is not None:
            p = dict(base, value=r["mean_elapsed"], value_us=r["mean_elapsed"])
            series["latency"]["points"].append(p)
        if r["score"] is not None:
            series["score"]["points"].append(dict(base, value=float(r["score"])))
        if r["avg_speedup"] is not None:
            series["speedup"]["points"].append(dict(base, value=float(r["avg_speedup"])))
    return {k: v for k, v in series.items() if len(v["points"]) >= 2}


def parse_optims_table(report_body: str, header: str) -> list:
    """Parse a markdown table (adopted/failed optimizations) into rows.

    Handles:
      - Optional blank line between heading and table.
      - Optional header row before separator.
      - First column with plain digits, '#N', or '—'/'—' placeholder.
      - Cells with markdown formatting (bold/italic).
    """
    # locate heading line; table may follow with or without blank line,
    # and with or without a header row before the separator.
    m = re.search(
        re.escape(header) + r"[^\n]*\n[ \t]*(?:\n[ \t]*)?"
        r"(?:\|[^\n]+\|\n)?"       # optional header row
        r"\|[-| :]+\|\n"
        r"((?:\|[^\n]+\|\n)+)",
        report_body,
    )
    if not m:
        return []
    rows = []
    for line in m.group(1).strip().splitlines():
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        first = cells[0].strip()
        if first in ("-", "—", "—", "", "—"):
            continue
        # normalize '#N' or 'N' to plain digit
        first = re.sub(r"^#\s*", "", first)
        if not first.isdigit():
            continue
        cells[0] = first
        rows.append(cells)
    return rows


def parse_bottlenecks(report_body: str) -> list:
    m = re.search(r"### 4\.6\s+关键约束与瓶颈.*?\n((?:\n|.)+?)(?=\n## |\n### |\Z)", report_body)
    if not m:
        return []
    out = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if re.match(r"^\d+\.", line):
            content = re.sub(r"^\d+\.\s*", "", line)
            content = re.sub(r"\*\*(.+?)\*\*", r"\1", content)  # strip bold
            out.append(content)
    return out


def build_perf_target(res: dict, task_info: dict, baseline_us) -> dict:
    """Resolve the performance target for this task.

    Must be called AFTER every baseline source has been tried (4.1 line, whole-report
    fallback, trend entry point): a relative target is `baseline / ratio`, so computing
    it before the baseline is known yields null and the validator then fails (review R2-5).
    """
    tgt_ratio = res.get("perf_target_speedup")
    tgt_us = res.get("perf_target_us")
    if tgt_ratio is not None:
        # "≥N× baseline" means the delivered time must be baseline/N (review #8)
        ratio = float(tgt_ratio)
        value_us = (round(baseline_us / ratio, 3)
                    if baseline_us is not None and ratio else None)
        return {
            "specified": True, "kind": "relative", "ratio": ratio, "value_us": value_us,
            "desc": res.get("perf_target_desc") or (
                f"≥{ratio}× baseline" + (f"（≤{value_us}us）" if value_us is not None else "")),
            "source": res.get("perf_target_source") or "prompt",
        }
    if tgt_us is not None:
        return {
            "specified": True, "kind": "absolute", "ratio": None, "value_us": float(tgt_us),
            "desc": res.get("perf_target_desc") or f"{tgt_us}us",
            "source": res.get("perf_target_source") or "result.json",
        }
    if task_info.get("perf_target_us") is not None:
        return {
            "specified": True, "kind": "absolute", "ratio": None,
            "value_us": float(task_info["perf_target_us"]),
            "desc": f"{task_info['perf_target_us']}us", "source": "task_desc",
        }
    return {"specified": False, "kind": None, "ratio": None, "value_us": None,
            "desc": "任务未指定目标", "source": None}


def build_performance(op_dir: str, report_body: str, task_info: dict,
                      task_start_ms: int | None = None, warn=None) -> dict:
    res = read_json(os.path.join(op_dir, "result.json")) or {}
    perf: dict = {
        "target_us": res.get("perf_target_us") or task_info.get("perf_target_us"),
        "target_platform": res.get("perf_target_platform", "A3"),
        "perf_target_name": task_info.get("perf_target_name", ""),
        "baseline_us": None,
        "final_us_min": None,
        "final_us_max": None,
        "final_us_avg": None,
        "final_desc": "",
        "improvement_pct": None,
        "speedup_x": None,
        "target_met": False,
        "precision": "",
        "task_start_ms": task_start_ms,
        "task_start": fmt_min(task_start_ms),
        "verifier": {
            "gen_us": res.get("perf_gen_time_us"),
            "base_us": res.get("perf_base_time_us"),
            "ratio": res.get("perf_target_ratio"),
            "result": res.get("perf_message", ""),
        },
        "trend": [],
        "adopted_optims": [],
        "failed_optims": [],
        "bottlenecks": [],
    }

    # extract section 4 body: from '## 4' up to next '## '
    m = re.search(r"## 4\.(.+?)(?=\n## |\n# |\Z)", report_body, re.S)
    sec4 = m.group(0) if m else ""

    for line in sec4.splitlines():
        line = line.strip()
        # 多 case 聚合参考（派生）：Σbaseline/N 与 Σelapsed/N
        am = re.search(r"Σ\s*baseline\s*/\s*\d+\s*=\s*\**([\d.]+)\s*(?:us|µs|μs)", line)
        if am and perf["baseline_us"] is None:
            perf["baseline_us"] = float(am.group(1))
        em = re.search(r"Σ\s*elapsed\s*/\s*\d+\s*=\s*\**([\d.]+)\s*(?:us|µs|μs)", line)
        if em and perf["final_us_min"] is None:
            perf["final_us_min"] = perf["final_us_max"] = float(em.group(1))
            perf["final_desc"] = f"~{perf['final_us_min']}us"
        bm = re.match(r"^- \*\*(实际达成|入口基线|官方 P0)[^*]*\*\*[^:：]*[:：]\s*(.+)$", line)
        if bm:
            pass
        mm = re.search(r"(?:官方 P0|官方基线|入口基线|基线)[^\d\n]{0,30}([\d.]+)\s*(?:us|µs|μs)", line)
        if mm and perf["baseline_us"] is None:
            perf["baseline_us"] = float(mm.group(1))
        fm = re.search(
            r"(?:最终交付|调优后|优化后|交付(?:\s*kernel)?)\s*[:：=]?\s*"
            r"(?:~)?([\d.]+)(?:\s*[-~/–—]\s*([\d.]+))?\s*(?:us|µs|μs)", line)
        if fm:
            a = float(fm.group(1))
            b = float(fm.group(2)) if fm.group(2) else a
            perf["final_us_min"] = min(a, b)
            perf["final_us_max"] = max(a, b)
            perf["final_desc"] = (f"~{perf['final_us_min']}-{perf['final_us_max']}us"
                                  if perf["final_us_max"] != perf["final_us_min"]
                                  else f"~{perf['final_us_min']}us")
        pm = re.search(r"提升幅度\*\*[:：].*?−?([\d.]+)\s*%", line)
        if pm:
            perf["improvement_pct"] = float(pm.group(1))
        sm = re.search(r"提升幅度\*\*[:：].*?−?[\d.]+\s*%[^0-9]*\(?~?([\d.]+)\s*×?", line)
        if sm:
            perf["speedup_x"] = float(sm.group(1))
        if perf["speedup_x"] is None:
            gm = re.search(r"geomean\s*([\d.]+)\s*[×x]", line, re.I)
            if gm:
                perf["speedup_x"] = float(gm.group(1))
        tm = re.search(r"target_met\s*=\s*(✅|❌|true|false)", line)
        if tm:
            perf["target_met"] = tm.group(1) in ("✅", "true")
        pr = re.search(r"max_abs\s*=\s*([\d.eE+-]+)", line)
        if pr and not perf["precision"]:
            perf["precision"] = f"max_abs = {pr.group(1)}"

    # 4.1 未写基线时，允许用全报告中的“入口基线/官方基线”行
    if perf["baseline_us"] is None:
        for line in report_body.splitlines():
            mm = re.search(r"(?:官方 P0|官方基线|入口基线|基线)[^\d\n]{0,30}([\d.]+)\s*(?:us|µs|μs)", line)
            if mm:
                perf["baseline_us"] = float(mm.group(1))
                break

    trends = parse_perf_trends(sec4 or report_body)
    for ser in trends.values():
        ser.setdefault("source", "report_body")
    # 官方逐轮报告优先：多 case 算子的真实逐轮耗时来自归档的 eval JSON，
    # 而不是 4.2 里手写的单值/两点基线-交付。
    # 逐轮报告不足时先记到临时列表：只有在最终确实没有任何趋势序列时才升级为告警，
    # 避免 4.2 已经给了完整趋势的算子（如 MLA）出现无意义的提示。
    round_notes: list = []
    official = build_official_round_trends(op_dir, res, task_start_ms, round_notes)
    for k, v in official.items():
        # 官方归档报告是逐轮事实源，直接覆盖文本节点/合成点，避免手写趋势与
        # 原始 JSON 不一致（例如精选轨迹漏掉某轮回落）。
        trends[k] = v
    latency = trends.get("latency")
    # 4.1 缺数值时，用趋势的入口/最终点补齐（只取耗时序列）
    if perf["baseline_us"] is None and latency and latency["points"]:
        e = next((t for t in latency["points"] if t.get("label") == "入口基线"), None)
        if e:
            perf["baseline_us"] = e["value"]
    if perf["final_us_min"] is None and latency and latency["points"]:
        f = next((t for t in reversed(latency["points"]) if t.get("label") == "最终交付"), None)
        if f:
            perf["final_us_min"] = perf["final_us_max"] = f["value"]
            perf["final_desc"] = f"~{f['value']}us"
    # 基线至此已从 4.1 / 全文回退 / 趋势入口点三处解析完毕，再换算相对目标（review R2-5）
    perf["target"] = build_perf_target(res, task_info, perf["baseline_us"])
    perf["target_us"] = perf["target"]["value_us"] if perf["target"]["specified"] else None

    # 没有任何逐轮耗时序列时，用 4.1 基线/交付合成两点（其他指标不合成）
    no_series = (not latency or not latency["points"]) and perf["baseline_us"] is not None
    if no_series and perf["final_us_min"] is not None:
        fv = perf["final_us_min"]
        if perf["final_us_max"] is not None and perf["final_us_max"] != perf["final_us_min"]:
            fv = round((perf["final_us_min"] + perf["final_us_max"]) / 2.0, 3)
        trends["latency"] = {
            "key": "latency", "label": TREND_METRICS["latency"]["label"],
            "unit": TREND_METRICS["latency"]["unit"], "synthetic": True,
            "source": "synthetic",
            "points": [
                {"label": "入口基线", "value": perf["baseline_us"], "value_us": perf["baseline_us"],
                 "idx": None, "note": "由 4.1 基线数值生成（4.2 无逐轮耗时趋势）",
                 "raw": "", "end_raw": ""},
                {"label": "最终交付", "value": fv, "value_us": fv,
                 "idx": None, "note": "由 4.1 交付数值生成（4.2 无逐轮耗时趋势）",
                 "raw": "", "end_raw": ""},
            ],
        }

    # 单点不是趋势；没有主指标时也不强行造点
    trends = {k: v for k, v in trends.items() if len(v.get("points") or []) >= 2}
    if not trends:
        for n in round_notes:
            _warn(warn, n)
    order = ["latency", "score", "speedup", "hap"]
    explicit_latency = ("latency" in trends and not trends["latency"].get("synthetic"))
    if explicit_latency:
        primary_key = "latency"
    elif "score" in trends:
        primary_key = "score"
    elif "latency" in trends:
        primary_key = "latency"
    else:
        primary_key = next((k for k in order if k in trends), "")
    ordered = ([primary_key] if primary_key else []) + \
              [k for k in order if k in trends and k != primary_key] + \
              [k for k in trends if k not in order and k != primary_key]
    perf["trends"] = []
    for k in ordered:
        ser = trends[k]
        ser["primary"] = (k == primary_key)
        perf["trends"].append(ser)
    perf["trend"] = list(trends[primary_key]["points"]) if primary_key else []
    perf["trend_metric"] = primary_key
    perf["trend_label"] = trends[primary_key]["label"] if primary_key else ""
    perf["trend_unit"] = trends[primary_key]["unit"] if primary_key else ""
    perf["trend_synthetic"] = bool(trends[primary_key].get("synthetic")) if primary_key else False
    for t in perf["trend"]:
        t.setdefault("value_us", t["value"])

    # adopted optimizations table (4.4): | # | 阶段 | 优化项 | 修改内容 | 收益 | 开始时间 | 结束时间 |
    adopted_rows = parse_optims_table(report_body, "已采纳优化")
    for cells in adopted_rows:
        row = {
            "idx": int(cells[0]),
            "phase": cells[1] if len(cells) > 1 else "",
            "item": cells[2] if len(cells) > 2 else "",
            "detail": cells[3] if len(cells) > 3 else "",
            "gain": cells[4] if len(cells) > 4 else "",
        }
        row.update(optim_time_fields(cells, 5, task_start_ms))
        perf["adopted_optims"].append(row)

    # failed optimizations table (4.5): | # | 阶段 | 尝试项 | 失败原因 | 开始时间 | 结束时间 |
    failed_rows = parse_optims_table(report_body, "已失败优化")
    for cells in failed_rows:
        row = {
            "idx": int(cells[0]),
            "phase": cells[1] if len(cells) > 1 else "",
            "item": cells[2] if len(cells) > 2 else "",
            "reason": cells[3] if len(cells) > 3 else "",
        }
        row.update(optim_time_fields(cells, 4, task_start_ms))
        perf["failed_optims"].append(row)

    # 交付（平均）：4.4/4.5 之外的"交付 (min)/(max)"合并为单值 = 二者平均
    if perf["final_us_min"] is not None:
        hi = perf["final_us_max"] if perf["final_us_max"] is not None else perf["final_us_min"]
        perf["final_us_avg"] = round((perf["final_us_min"] + hi) / 2.0, 3)
    else:
        perf["final_us_avg"] = None

    # trend points: anchor on 结束时间 (relative to task start) and link to the
    # matching 已采纳优化 row by 标号 (#N) so the two views line up
    adopted_by_idx = {r["idx"]: r for r in perf["adopted_optims"]}
    fin = parse_time_token(res.get("finished_at", ""))
    if fin is None and task_start_ms is not None and res.get("pypto_duration_sec"):
        fin = task_start_ms + int(float(res["pypto_duration_sec"]) * 1000)
    for ser in perf["trends"]:
        for t in ser["points"]:
            t["end_ms"] = parse_time_token(t.get("end_raw", ""), task_start_ms)
            t["end_rel_min"] = rel_minutes(t["end_ms"], task_start_ms)
            t["end_time"] = fmt_min(t["end_ms"])
            if t.get("anchor_ms") is None:
                t["anchor_ms"] = t["end_ms"]
                t["anchor_rel_min"] = t["end_rel_min"]
            row = adopted_by_idx.get(t["idx"]) if t.get("idx") is not None else None
            if row is not None:
                t["item"] = row.get("item", "")
                t["phase"] = row.get("phase", "")
                t["anchor_ms"] = t["end_ms"] if t["end_ms"] is not None else row.get("end_ms")
                t["anchor_rel_min"] = (t["end_rel_min"] if t["end_rel_min"] is not None
                                       else row.get("end_rel_min"))
        # 合成趋势：入口锚定任务启动，最终锚定任务结束（若有）
        if ser.get("synthetic") and len(ser["points"]) >= 2:
            if task_start_ms is not None:
                ser["points"][0]["anchor_ms"] = task_start_ms
                ser["points"][0]["anchor_rel_min"] = 0
            if fin is not None:
                ser["points"][-1]["anchor_ms"] = fin
                ser["points"][-1]["anchor_rel_min"] = rel_minutes(fin, task_start_ms)
                ser["points"][-1]["end_time"] = fmt_min(fin)
        # 入口基线等无标注时间的点：回落到任务启动时刻（横轴起点）
        for i, t in enumerate(ser["points"]):
            no_anchor = (t["anchor_ms"] is None and t["anchor_rel_min"] is None
                         and task_start_ms is not None)
            if no_anchor and i == 0:
                t["anchor_ms"] = task_start_ms
                t["anchor_rel_min"] = 0
                t["anchor_approx"] = True

    perf["bottlenecks"] = parse_bottlenecks(report_body)
    return perf


def count_operator_cases(op_dir: str, res: dict, perf_cases: list,
                         accuracy: dict, report_body: str = "") -> tuple:
    """How many cases this operator has, from the most trustworthy source (#10).

    `perf_cases` only exists when an official report was readable, so a multi-case
    operator without one used to look single-case and got a synthetic two-point
    latency "trend". Fall back to cases.csv / the accuracy table / an explicit
    "N case" mention in the report body. Returns (count, source).
    """
    if perf_cases:
        return len(perf_cases), "official_report"
    meta = _read_cases_meta(op_dir, res)
    if meta:
        return len(meta), "cases.csv"
    total = ((accuracy or {}).get("summary") or {}).get("total") or 0
    if total:
        return int(total), "accuracy"
    m = re.search(r"(\d+)\s*(?:个)?\s*case", report_body or "", re.I)
    if m:
        return int(m.group(1)), "report_body"
    return 0, ""


def prune_multi_case_synthetic_latency(perf: dict, n_cases: int) -> None:
    """Drop the 2-point synthetic latency for multi-case ops.

    A multi-case operator has no single baseline/final latency; plotting
    4.1's two aggregate numbers as a "trend" hides every intermediate round.
    When real per-case data exists, showing no latency series is more honest
    than a two-point line (the score series / per-case cards remain).
    """
    if n_cases <= 1:
        return
    trends = perf.get("trends") or []
    kept = [s for s in trends if not (s.get("key") == "latency" and s.get("synthetic"))]
    if len(kept) == len(trends):
        return
    perf["trends"] = kept
    if not kept:
        perf.update({"trend": [], "trend_metric": "", "trend_label": "",
                     "trend_unit": "", "trend_synthetic": False})
        return
    primary = next((s for s in kept if s.get("primary")), kept[0])
    for s in kept:
        s["primary"] = (s is primary)
    perf["trend"] = list(primary["points"])
    perf["trend_metric"] = primary["key"]
    perf["trend_label"] = primary["label"]
    perf["trend_unit"] = primary["unit"]
    perf["trend_synthetic"] = bool(primary.get("synthetic"))
    for t in perf["trend"]:
        t.setdefault("value_us", t["value"])


# ---------------------------------------------------------------------------
# operator brief info
# ---------------------------------------------------------------------------


def build_operator(op_dir: str, report_body: str, task_info: dict) -> dict:
    res = read_json(os.path.join(op_dir, "result.json")) or {}
    op = {
        "name": res.get("op_name", os.path.basename(op_dir.rstrip("/"))),
        "case_id": res.get("case_id", ""),
        "model": "",
        "description": "",
        "formula": task_info.get("formula", ""),
        "dynamic_axes": task_info.get("dynamic_axes", []),
        "model_params": task_info.get("model_params", {}),
        "inputs": parse_inputs_from_task_desc(op_dir, task_info.get("model_params", {})),
        "deliverables": list((res.get("pypto_artifacts") or {}).keys()),
        "verification": {
            "correctness": res.get("correctness"),
            "performance": res.get("perf_message"),
            "cheat_multi_kernel": False,
            "perf_gen_us": res.get("perf_gen_time_us"),
            "perf_base_us": res.get("perf_base_time_us"),
            "perf_target_ratio": res.get("perf_target_ratio"),
        },
        "env": {
            "cann": "",
            "server": "",
            "python": "",
            "os": "",
            "pypto_commit": "",
        },
    }

    # parse environment from fracture report (section 2 环境信息) if present
    env_src = ""
    for path in sorted(glob.glob(os.path.join(op_dir, "fracture-points", "*.md"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            env_src = text
            break
        except Exception:
            _log.debug("skip unreadable fracture report %s", path)
    if env_src:
        em = re.search(r"CANN 版本\*\*: ([^\n]+)", env_src)
        if em:
            op["env"]["cann"] = em.group(1).strip()
        sm = re.search(r"服务器类型\*\*: ([^\n]+)", env_src)
        if sm:
            op["env"]["server"] = sm.group(1).strip()
        pm = re.search(r"Python 版本\*\*: ([^\n]+)", env_src)
        if pm:
            op["env"]["python"] = pm.group(1).strip()
        om = re.search(r"操作系统\*\*: ([^\n]+)", env_src)
        if om:
            op["env"]["os"] = om.group(1).strip()
        cm = re.search(r"PyPTO Commit\*\*: ([^\n]+)", env_src)
        if cm:
            op["env"]["pypto_commit"] = cm.group(1).strip()
        # 大模型：从环境信息"模型: xxx"行提取（如 "模型: deepseek-v4-flash（391 条消息...）"）
        mm = re.search(r"模型\*\*: ([^\n]+)", env_src)
        if mm:
            model_txt = mm.group(1).strip()
            model_name = re.split(r"[（(]", model_txt)[0].strip()
            if model_name:
                op["model"] = model_name

    # description from report_body section 1
    m = re.search(r"- \*\*任务描述\*\*[:：] (.+)", report_body)
    if m:
        op["description"] = m.group(1).strip()
    return op


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def collect_artifacts(custom_dir: str, project_root: str, op_name: str) -> list:
    """Copy the operator's top-level source artifacts (py / md files, excluding
    subdirectories) from the benchmark custom dir into the project, and return
    the artifact list for the dashboard.

    custom_dir : <Task_xxx>/custom/pto_case/<op>   (source, may not exist)
    project_root : <project_root>                   (destination root)

    Destination: <project_root>/custom/pto_case/<op>/<file>

    Returns [{name, rel_path, type}].  Content is intentionally NOT embedded —
    the dashboard page fetches each artifact file at runtime from its rel_path,
    keeping the JSON small and the page fully dynamic.
    """
    artifacts: list = []
    if not custom_dir or not os.path.isdir(custom_dir):
        return artifacts
    dest_dir = os.path.join(project_root, "custom", "pto_case", op_name)
    os.makedirs(dest_dir, exist_ok=True)
    for fname in sorted(os.listdir(custom_dir)):
        src = os.path.join(custom_dir, fname)
        if not os.path.isfile(src):
            continue  # 跳过子目录，只保留算子目录顶层主要文件
        if not (fname.endswith(".py") or fname.endswith(".md")):
            continue
        ext = fname.rsplit(".", 1)[-1]
        try:
            with open(src, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception:
            _log.debug("skip unreadable artifact %s", fname)
            content = None
        if content is None:
            continue
        try:
            with open(os.path.join(dest_dir, fname), "w", encoding="utf-8") as f:
                f.write(content)
        except Exception:
            _log.debug("skip copying %s", fname)
        artifacts.append({
            "name": fname,
            "rel_path": os.path.join("custom", "pto_case", op_name, fname).replace(os.sep, "/"),
            "type": "py" if ext == "py" else "md",
        })
    return artifacts


def project_root_from_out(out_path: str) -> str:
    """Derive the project root from an output path.

    Pipeline layout: <project_root>/operators/{op}/dashboard_data.json  → 3 levels up.
    Test/fallback layout: <op_dir>/dfx/dashboard_data.json             → 2 levels up.
    """
    p = os.path.abspath(out_path)
    parts = []
    head = p
    while True:
        head, tail = os.path.split(head)
        if not tail:
            break
        parts.append(tail)
    # parts = [filename, op, 'operators', project_root, ...] when --out is under operators/
    if len(parts) >= 4 and parts[2] == "operators":
        return os.path.dirname(os.path.dirname(os.path.dirname(p)))
    return os.path.dirname(os.path.dirname(p))


def resolve_task_start_ms(res: dict, attempts: list) -> int | None:
    """End-to-end task start instant (epoch ms) used as the 0 point for the
    relative start/end times shown in the performance section.

    Priority: result.json `perf_task_start` -> result.json `started_at` ->
    earliest attempt created / node / exec-record start.
    """
    for key in ("perf_task_start", "started_at"):
        v = res.get(key)
        if v:
            ms = parse_time_token(v)
            if ms is not None:
                return ms
    cands = []
    for a in attempts:
        if a.get("created_ms"):
            cands.append(a["created_ms"])
        for n in a.get("nodes", []):
            if n.get("start_ms"):
                cands.append(n["start_ms"])
        for r in a.get("exec_records", []):
            if r.get("start_ms"):
                cands.append(r["start_ms"])
    return min(cands) if cands else None


# ---------------------------------------------------------------------------
# accuracy / session stats / phase split (dashboard extensions)
# ---------------------------------------------------------------------------


def _source_dir(op_dir: str, res: dict) -> str:
    """Best-effort raw operator package dir (holds official_report / cases)."""
    for cand in (res.get("source_operator_dir"), res.get("source_dir")):
        if cand and os.path.isdir(cand):
            return cand
    return op_dir


def find_official_report(op_dir: str, res: dict, warn=None) -> str | None:
    """The official evaluation report to read cases/accuracy from.

    An explicit `result.json.official_report` (the delivered round) always wins;
    directory discovery is only a fallback, because picking the newest mtime can
    return a later candidate round instead of the delivery (review R2-4).
    """
    src = _source_dir(op_dir, res)
    explicit = res.get("official_report") or res.get("official_report_path")
    if explicit:
        p = _resolve_report_path(explicit, [src, op_dir])
        if p:
            return p
        _warn(warn, f"result.json 指定的官方报告不存在（{explicit}），回退到目录内最新的评测报告")
    cands = sorted(glob.glob(os.path.join(src, "official_report", "*.json")))
    cands += sorted(glob.glob(os.path.join(op_dir, "official_report", "*.json")))
    cands += sorted(glob.glob(os.path.join(op_dir, "reports", "**", "*eval*.json"), recursive=True))
    files = [p for p in cands if os.path.isfile(p)]
    if not files:
        return None
    return max(files, key=lambda p: os.path.getmtime(p))


def _read_cases_meta(op_dir: str, res: dict) -> dict:
    """{numeric_case_id: {shape,dtype}} from cases.csv / CASE_RESULTS.csv."""
    src = _source_dir(op_dir, res)
    meta = {}
    for p in [os.path.join(src, "cases", "cases.csv"),
              os.path.join(src, "perf", "CASE_RESULTS.csv"),
              os.path.join(op_dir, "cases.csv")]:
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    cid = str(row.get("case_id") or row.get("case") or "").strip()
                    if not cid:
                        continue
                    num = re.sub(r"^.*_", "", cid)
                    meta[num] = {"shape": row.get("shape") or "", "dtype": row.get("dtype") or ""}
        except Exception:
            _log.debug("shape meta row skipped")
        if meta:
            break
    return meta


def eval_status_of(res: dict) -> str:
    """Separate "会话跑完了" from "官方评过了" (review #17).

    A conversation-only import writes `pypto_status=completed` with no verifier
    result; counting that as a benchmark FAIL made the index page report
    0 通过 / 1 失败. Returns one of `passed` / `failed` / `untested`.
    """
    v = str((res or {}).get("verifier_status") or "").strip().lower()
    if v in ("passed", "pass", "success"):
        return "passed"
    if v in ("failed", "fail", "error"):
        return "failed"
    o = str((res or {}).get("overall_status") or "").strip().lower()
    if o in ("success", "passed"):
        return "passed"
    if o in ("failed", "fail", "error"):
        return "failed"
    return "untested"


def valid_perf_measurement(case) -> bool:
    """True when a case carries a USABLE timing measurement (review R2-3).

    CANN Bench emits `elapsed_us = 0` together with `perf_collection_failed = true`
    when collection failed. Such a case used to satisfy `0 <= baseline` and was
    counted as 达标, inflating coverage and the aggregate speedup. Per-case rows,
    the aggregate summary and the per-round trends must all share this predicate
    and show the case as 未测得.
    """
    if not isinstance(case, dict):
        return False
    if case.get("perf_collection_failed"):
        return False
    base, cand = case.get("baseline_perf_us"), case.get("elapsed_us")
    if base is None or cand is None:
        return False
    try:
        return float(base) > 0 and float(cand) > 0
    except (TypeError, ValueError):
        return False


def case_accuracy_verdict(case) -> bool | None:
    """Tri-state accuracy verdict for ONE official-report case.

    Precedence: case-level `accuracy.passed` -> case-level `passed` /
    `accuracy_passed` -> per-output `output_results[].passed`. With per-output
    flags, ANY false fails the case; all-true passes; a mix of true and unknown
    (or no accuracy record at all) is `None` = 未评测, never False. Both the
    accuracy table and the per-case performance table must use this one verdict
    so the two views cannot disagree.
    """
    if not isinstance(case, dict):
        return None
    acc = case.get("accuracy")
    if isinstance(acc, dict):
        if isinstance(acc.get("passed"), bool):
            return acc["passed"]
        outs = [o for o in (acc.get("output_results") or []) if isinstance(o, dict)]
        flags = [o.get("passed") for o in outs]
        known = [f for f in flags if isinstance(f, bool)]
        if known:
            if any(f is False for f in known):
                return False
            if len(known) == len(flags):
                return True
            return None
    for key in ("accuracy_passed", "passed"):
        v = case.get(key)
        if isinstance(v, bool):
            return v
    return None


def _warn(warn, msg):
    """Collect a user-visible data warning (deduplicated)."""
    if isinstance(warn, list) and msg and msg not in warn:
        warn.append(msg)


def _norm_op_key(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s or "").strip().lower())


def _operator_entry_keys(entry: dict) -> set:
    """Match keys for one official-report operator entry (`operator` / `rel_path`)."""
    keys = set()
    for v in (entry.get("operator"), entry.get("rel_path"),
              entry.get("op_name"), entry.get("name")):
        t = str(v or "").strip()
        if not t:
            continue
        keys.add(_norm_op_key(t))
        keys.add(_norm_op_key(t.rstrip("/").split("/")[-1]))
    cases = entry.get("cases")
    if isinstance(cases, list) and cases and isinstance(cases[0], dict):
        for v in (cases[0].get("operator"), cases[0].get("rel_path")):
            t = str(v or "").strip()
            if t:
                keys.add(_norm_op_key(t.rstrip("/").split("/")[-1]))
    keys.discard("")
    return keys


def select_operator_entry(doc, op_name: str = "", res: dict | None = None,
                          warn=None) -> dict | None:
    """Pick the `operators[]` entry that belongs to THIS operator (review #7).

    CANN Bench reports may carry several named operators; blindly reading
    `operators[0]` shows another operator's cases/timings. Matching is
    case-insensitive over `operator` / `rel_path` (including the last path
    segment, so `level4/lstm` matches `lstm`). A single-entry report is used
    as-is; with several entries and no unique match nothing is adopted and a
    warning is recorded instead of guessing.
    """
    ops = (doc or {}).get("operators")
    if not isinstance(ops, list):
        _warn(warn, "官方报告缺少 operators 字段，未采用其 case 数据")
        return None
    entries = [o for o in ops if isinstance(o, dict)]
    if not entries:
        _warn(warn, "官方报告 operators 为空，未采用其 case 数据")
        return None
    if len(entries) == 1:
        return entries[0]
    want = set()
    for v in (op_name, (res or {}).get("op_name"), (res or {}).get("case_id"),
              (res or {}).get("rel_path")):
        t = str(v or "").strip()
        if t:
            want.add(_norm_op_key(t))
            want.add(_norm_op_key(t.rstrip("/").split("/")[-1]))
    want.discard("")
    hits = [o for o in entries if _operator_entry_keys(o) & want] if want else []
    names = "、".join(sorted({str(o.get("operator") or o.get("rel_path") or "?")
                             for o in entries}))
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        _warn(warn, f"官方报告含多个算子（{names}），匹配到 {len(hits)} 项，存在歧义，未采用其 case 数据")
    else:
        _warn(warn, f"官方报告含多个算子（{names}），无法确定当前算子，未采用其 case 数据")
    return None


def build_accuracy(op_dir: str, res: dict, warn=None) -> dict:
    out = {"available": False, "source": "", "checker": "", "standard": "",
           "summary": {"total": 0, "passed": 0, "failed": 0, "untested": 0},
           "cases": []}
    path = find_official_report(op_dir, res, warn)
    if not path:
        return out
    data = read_json(path) or {}
    op_name = res.get("op_name") or os.path.basename(op_dir.rstrip("/"))
    entry = select_operator_entry(data, op_name, res, warn)
    if not entry:
        return out
    cases = entry.get("cases") or []
    if not isinstance(cases, list) or not cases:
        _warn(warn, f"官方报告中算子 {op_name} 没有 cases，精度表为空")
        return out
    meta = _read_cases_meta(op_dir, res)
    thresholds, checker, rows = {}, "", []
    for c in cases:
        if not isinstance(c, dict):
            continue
        acc = c.get("accuracy") or {}
        md = acc.get("metadata") or {}
        if not checker:
            checker = md.get("checker_name") or ""
        outs = acc.get("output_results") or []
        o = outs[0] if outs and isinstance(outs[0], dict) else {}
        raw_id = str(c.get("case_id") or "")
        num = re.sub(r"^.*_", "", raw_id)
        m = meta.get(num) or {}
        dtype = o.get("dtype") or m.get("dtype") or ""
        threshold = o.get("threshold")
        if dtype and threshold is not None:
            thresholds[str(dtype)] = threshold
        verdict = case_accuracy_verdict(c)
        rows.append({
            "case_id": num or raw_id, "name": raw_id, "dtype": dtype,
            "shape": m.get("shape") or "", "status": c.get("status") or "",
            "passed": verdict,
            "threshold": threshold, "mere": o.get("mere"), "mare": o.get("mare"),
            "max_abs_diff": o.get("max_abs_diff"), "max_diff": o.get("max_diff"),
            "mean_diff": o.get("mean_diff"), "mismatch_count": o.get("mismatch_count"),
            "total_count": o.get("total_count"), "elapsed_us": c.get("elapsed_us"),
        })
    if not rows:
        return out

    def _case_order(r):
        cid = str(r.get("case_id") or "")
        m = re.search(r"(\d+)$", cid)
        return (0, int(m.group(1))) if m else (1, cid)

    rows.sort(key=_case_order)
    std = checker or "relative_error"
    if thresholds:
        std += "；阈值 " + " / ".join(f"{k}={v:g}" for k, v in sorted(thresholds.items()))
    n_pass = sum(1 for r in rows if r["passed"] is True)
    n_fail = sum(1 for r in rows if r["passed"] is False)
    out.update({
        "available": True,
        "source": os.path.relpath(path, op_dir) if path.startswith(op_dir) else path,
        "checker": checker, "standard": std,
        "summary": {"total": len(rows), "passed": n_pass, "failed": n_fail,
                    "untested": len(rows) - n_pass - n_fail},
        "cases": rows,
    })
    return out


def build_perf_cases(op_dir: str, res: dict, warn=None) -> list:
    """Per-case performance rows from the official evaluation report.

    A multi-case operator has no single target: each case has its own baseline
    (target = baseline for the prompt's >=1.0x requirement) and delivered time.
    """
    path = find_official_report(op_dir, res, warn)
    if not path:
        return []
    data = read_json(path) or {}
    op_name = res.get("op_name") or os.path.basename(op_dir.rstrip("/"))
    entry = select_operator_entry(data, op_name, res, warn)
    if not entry:
        return []
    cases = entry.get("cases") or []
    if not isinstance(cases, list) or not cases:
        _warn(warn, f"官方报告中算子 {op_name} 没有 cases，逐 case 性能为空")
        return []
    meta = _read_cases_meta(op_dir, res)
    rows = []
    for c in cases:
        if not isinstance(c, dict):
            continue
        raw_id = str(c.get("case_id") or "")
        num = re.sub(r"^.*_", "", raw_id) or raw_id
        m = meta.get(num) or {}
        acc = c.get("accuracy") or {}
        outs = acc.get("output_results") or []
        o = outs[0] if outs and isinstance(outs[0], dict) else {}
        verdict = case_accuracy_verdict(c)
        base = c.get("baseline_perf_us")
        cand = c.get("elapsed_us")
        t_hw = c.get("t_hw_us")
        measured = valid_perf_measurement(c)
        try:
            met = bool(measured) and float(cand) <= float(base)
        except (TypeError, ValueError):
            met = False
        rows.append({
            "case_id": num,
            "case_key": num.zfill(3) if num.isdigit() else num,
            "name": raw_id,
            "shape": m.get("shape") or "",
            "dtype": o.get("dtype") or m.get("dtype") or "",
            "base_us": base,
            "cand_us": cand,
            "t_hw_us": t_hw,
            "speedup": c.get("speedup"),
            "hap": c.get("perf_score"),
            "measured": measured,
            "target_met": met,
            "accuracy_passed": verdict,
            "status": c.get("status") or "",
            "perf_collection_failed": bool(c.get("perf_collection_failed")),
        })
    rows.sort(key=lambda r: (r["case_key"], r["name"]))
    return rows


def summarize_perf_cases(rows: list) -> dict:
    """Aggregate the per-case performance rows.

    Two review fixes live here:
      * #9 the aggregate speedup divides sums over the SAME case set — only rows
        with both a baseline and a delivered time are "paired"; `paired` /
        `unpaired` / `coverage` expose how many cases that was.
      * #6 accuracy is tri-state (passed / failed / untested); a missing accuracy
        record is never counted as a failure. The same applies to `target_met`:
        cases without a measured pair are `unmeasured`, not `not_met`.
    """
    if not rows:
        return {"total": 0, "met": 0, "not_met": 0, "unmeasured": 0,
                "avg_speedup": None, "median_speedup": None,
                "aggregate_speedup": None, "mean_hap": None,
                "baseline_sum": None, "cand_sum": None,
                "paired": 0, "unpaired": 0, "coverage": "0/0",
                "accuracy_passed": 0, "accuracy_failed": 0, "accuracy_untested": 0}
    # 只统计有效测量：采集失败（elapsed_us=0 / perf_collection_failed）既不算达标，
    # 也不进平均与聚合，否则 0 耗时会把加速比拉高（review R2-3）
    valid = []
    for r in rows:
        measured = r.get("measured", r.get("base_us") is not None
                         and r.get("cand_us") is not None)
        if measured:
            valid.append(r)
    speeds = [float(r["speedup"]) for r in valid if r.get("speedup") is not None]
    haps = [float(r["hap"]) for r in valid if r.get("hap") is not None]
    paired = [(float(r["base_us"]), float(r["cand_us"])) for r in valid]
    bases = [b for b, _ in paired]
    cands = [c for _, c in paired]
    speeds_sorted = sorted(speeds)
    mid = len(speeds_sorted) // 2
    median = (speeds_sorted[mid] if len(speeds_sorted) % 2
              else (speeds_sorted[mid - 1] + speeds_sorted[mid]) / 2) if speeds_sorted else None
    measured = [r for r in rows if r.get("measured")]
    acc = [r.get("accuracy_passed") for r in rows]
    return {
        "total": len(rows),
        "met": sum(1 for r in rows if r.get("target_met")),
        "not_met": sum(1 for r in measured if not r.get("target_met")),
        "unmeasured": len(rows) - len(measured),
        "avg_speedup": round(sum(speeds) / len(speeds), 4) if speeds else None,
        "median_speedup": round(median, 4) if median is not None else None,
        "aggregate_speedup": (round(sum(bases) / sum(cands), 4)
                              if paired and sum(cands) else None),
        "mean_hap": round(sum(haps) / len(haps), 4) if haps else None,
        "baseline_sum": round(sum(bases), 2) if paired else None,
        "cand_sum": round(sum(cands), 2) if paired else None,
        "paired": len(paired),
        "unpaired": len(rows) - len(paired),
        "coverage": f"{len(paired)}/{len(rows)}",
        "accuracy_passed": sum(1 for v in acc if v is True),
        "accuracy_failed": sum(1 for v in acc if v is False),
        "accuracy_untested": sum(1 for v in acc if v is None),
    }


def build_session_stats(op_dir: str) -> dict:
    """Session counters over the WHOLE conversation (root + every subagent)."""
    per = {}
    tot = {"user_turns": 0, "assistant_turns": 0, "compactions": 0, "parts": 0}

    def walk(node, st):
        for m in node.get("messages") or []:
            role = (m.get("info") or {}).get("role")
            if role == "user":
                st["user_turns"] += 1
            elif role == "assistant":
                st["assistant_turns"] += 1
            for p in m.get("parts") or []:
                st["parts"] += 1
                if p.get("type") == "compaction":
                    st["compactions"] += 1
        for c in node.get("children") or []:
            walk(c, st)

    for adir in sorted(glob.glob(os.path.join(op_dir, "pypto_sessions", "attempt_*"))):
        rf = os.path.join(adir, "root_full.json")
        if not os.path.isfile(rf):
            continue
        root = read_json(rf) or {}
        att = os.path.basename(adir)
        st = {"user_turns": 0, "assistant_turns": 0, "compactions": 0, "parts": 0}
        walk(root, st)
        per[att] = st
        for k in tot:
            tot[k] += st.get(k, 0)
    return {"total": tot, "per_attempt": per}


def _msg_cache(tk: dict) -> tuple[int, int]:
    cr = tk.get("cache_read")
    cw = tk.get("cache_write")
    if isinstance(tk.get("cache"), dict):
        cr = tk["cache"].get("read") if cr is None else cr
        cw = tk["cache"].get("write") if cw is None else cw
    return cr or 0, cw or 0


def _trunc(v, n=2000):
    if v is None:
        return None
    if not isinstance(v, str):
        try:
            v = json.dumps(v, ensure_ascii=False)
        except Exception:
            v = str(v)
    return v if len(v) <= n else v[:n] + "…"


def build_message_turns(messages: list) -> list:
    """One turn per message (cannbot-insight Turn split): user prompt and each
    assistant response/tool-call message are separate turns. This keeps the
    swimlane active intervals mechanical — every assistant message's real
    created→completed window is one raw interval.
    """
    turns = []
    for m in messages:
        info = m.get("info") or {}
        role = info.get("role") or "unknown"
        tt = info.get("time") or {}
        created, completed = tt.get("created"), tt.get("completed")
        # 与总览/首页同一口径：缺 total 时按分项汇总（review #18 / R2-11），
        # 否则 Turns 与泳道的"最大单次调用"会显示 0
        tkn = token_key(info.get("tokens") or {})
        cr, cw = tkn["cache_read"], tkn["cache_write"]
        turn = {
            "idx": len(turns) + 1,
            "start_ms": created,
            "end_ms": completed,
            "role": role,
            "user_text": "",
            "assistant_text": "",
            "reasoning_text": "",
            "tokens": tkn,
            "context_input": (tkn["input"] + cr + cw) if role == "assistant" else 0,
            "context_cum": 0,
            "context_window_limit": None,
            "context_window_pct": None,
            "input_messages_count": 1,
            "tool_calls": [],
            "tool_count": 0,
            "skill_events": [],
            "errors": [],
            "subagent": None,
            "dispatches": [],
            "agents": [],
            "model": "",
            "compaction": 0,
            "compaction_auto": False,
        }
        agent = info.get("agent")
        if agent:
            turn["agents"].append(agent)
        mid = info.get("modelID")
        if not mid and isinstance(info.get("model"), dict):
            mid = info["model"].get("modelID")
        if not mid and isinstance(info.get("model"), str):
            mid = info["model"]
        if mid:
            turn["model"] = mid

        for p in m.get("parts") or []:
            typ = p.get("type")
            if typ == "text" and p.get("text"):
                if role == "user":
                    turn["user_text"] += p["text"]
                else:
                    turn["assistant_text"] += p["text"]
            elif typ == "reasoning" and p.get("text"):
                turn["reasoning_text"] += p["text"]
            elif typ == "tool":
                st = p.get("state") or {}
                t = st.get("time") or {}
                s0, e0 = t.get("start"), t.get("end")
                dur = (e0 - s0) if (s0 is not None and e0 is not None) else None
                name = p.get("tool") or "?"
                args = st.get("input")
                # 会话导出会把超长 tool input 截断（如 2000 字符），task 的 JSON
                # 因此不完整；至少从截断文本里恢复 description/subagent_type，
                # 否则 Turns 页的 subagent 泳道与 bridges 全部丢失。
                if name == "task" and isinstance(args, str):
                    dm = re.search(r'"description"\s*:\s*"([^"]+)"', args)
                    tm = re.search(r'"subagent_type"\s*:\s*"([^"]+)"', args)
                    args = {"description": dm.group(1) if dm else "",
                            "subagent_type": tm.group(1) if tm else ""}
                out = st.get("output")
                is_err = st.get("status") == "error"
                err = None
                if is_err:
                    err = out if isinstance(out, str) else (st.get("metadata") or {}).get("error")
                turn["tool_calls"].append({
                    "id": p.get("callID"), "name": name, "state": st.get("status"),
                    "start_ms": s0, "duration_ms": dur,
                    "args": _trunc(args, 1200), "result": _trunc(out, 1200), "error": _trunc(err, 500),
                    "is_error": is_err,
                })
                turn["tool_count"] += 1
                if is_err:
                    turn["errors"].append({"tool": name, "message": _trunc(err or out, 500)})
                if name == "skill" and isinstance(args, dict):
                    turn["skill_events"].append({"name": args.get("name") or "?",
                                                 "event_type": "load",
                                                 "success": not is_err})
                if name == "task" and isinstance(args, dict):
                    meta = st.get("metadata") or {}
                    turn["subagent"] = {
                        "type": args.get("subagent_type"),
                        "name": _trunc(args.get("description") or args.get("prompt"), 120),
                        "session_id": meta.get("sessionId") or args.get("subagent_session_id"),
                    }
                    turn["dispatches"].append({
                        "tool_call_id": p.get("callID"),
                        "subagent_session_id": meta.get("sessionId") or args.get("subagent_session_id"),
                        "subagent_type": args.get("subagent_type"),
                        "description": _trunc(args.get("description") or args.get("prompt"), 160),
                        "status": st.get("status"),
                    })
            elif typ == "compaction":
                turn["compaction"] += 1
                if p.get("auto"):
                    turn["compaction_auto"] = True

        if turn["end_ms"] and turn["start_ms"]:
            turn["duration_sec"] = round((turn["end_ms"] - turn["start_ms"]) / 1000.0, 1)
        else:
            turn["duration_sec"] = None
        turn["user_text"] = turn["user_text"].strip()[:4000]
        turn["assistant_text"] = turn["assistant_text"].strip()[:4000]
        turn["reasoning_text"] = turn["reasoning_text"].strip()[:4000]
        counts = {}
        for tc in turn["tool_calls"]:
            counts[tc["name"]] = counts.get(tc["name"], 0) + 1
        turn["tools_top"] = [{"name": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:10]]
        turn["agent"] = turn["agents"][0] if turn["agents"] else ""
        turn["error_count"] = len(turn["errors"])
        turns.append(turn)
    return turns


def _build_bridges(all_turns: list, by_session: dict, titles: dict) -> list:
    """Dispatch -> response bridges between a 'task' tool call and the subagent
    session it spawned (opencode stores the child session id in tool metadata)."""
    bridges = []
    used = set()
    for t in all_turns:
        for d in t.get("dispatches") or []:
            sid = d.get("subagent_session_id") or ""
            if sid not in by_session:
                desc = (d.get("description") or "").strip()
                sid = ""
                for cand in by_session:
                    if cand in used or cand == t.get("session_id"):
                        continue
                    if desc and titles.get(cand, "").startswith(desc):
                        sid = cand
                        break
            if not sid or sid not in by_session:
                continue
            sturns = by_session.get(sid) or []
            if not sturns:
                continue
            used.add(sid)
            first, last = sturns[0], sturns[-1]
            bridges.append({
                "bridge_id": f"br-{len(bridges) + 1:03d}",
                "dispatch_turn_id": t.get("turn_id"),
                "dispatch_tool_call_id": d.get("tool_call_id"),
                "dispatch_content": d.get("description") or "",
                "subagent_session_id": sid,
                "subagent_type": d.get("subagent_type") or "",
                "subagent_name": titles.get(sid, ""),
                "response_turn_id": last.get("turn_id"),
                "status": "failed" if d.get("status") == "error" else "completed",
                "subagent_tokens": sum((x.get("tokens") or {}).get("total", 0) for x in sturns),
                "subagent_turn_count": len(sturns),
                "subagent_latency_ms": max(0, (last.get("end_ms") or 0) - (first.get("start_ms") or 0)),
            })
    return bridges


def attach_fp_agents(agents: list, fps: list) -> None:
    """Resolve each fracture point to the agent session that owns it.

    Report-declared attribution always wins — a dispatch/lifecycle fracture may
    have occurred inside a subagent's time window while the responsibility sits
    with the main agent (e.g. `task` returning empty), so time-window matching is
    never allowed to override it. Only points WITHOUT a declaration fall back to
    the session window containing the occurrence time (most specific subagent).

    Local subagent numbers restart at 1 in every attempt (the DFX extractor
    numbers per attempt), so `subagent_01` is resolved inside the report's own
    attempt scope; a real session id in the report is used directly. When a
    whole-conversation report leaves the number ambiguous across attempts the
    point is flagged `agent_confidence="待确认"` instead of silently binding to
    the last attempt's session (review #16).
    """
    agents = agents or []
    by_id = {a.get("id"): a for a in agents if a.get("id")}
    by_attempt_order: dict = {}
    by_order: dict = {}
    roots_by_attempt: dict = {}
    for a in agents:
        if a.get("is_subagent"):
            by_attempt_order.setdefault((a.get("attempt"), a.get("order")), []).append(a)
            by_order.setdefault(a.get("order"), []).append(a)
        else:
            roots_by_attempt.setdefault(a.get("attempt"), a)
    root = roots_by_attempt.get(None) or next((a for a in agents if not a.get("is_subagent")), None)

    def bind(fp, a, source):
        fp["agent_id"] = a.get("id")
        fp["agent_kind"] = "subagent" if a.get("is_subagent") else "main"
        fp["agent_role"] = a.get("type") or fp.get("agent_role") or ""
        # keep the report's own label (it carries the local number + role, so two
        # sessions of the same agent type stay distinguishable in the list)
        fp["agent"] = fp.get("agent") or a.get("agent") or a.get("title") or ""
        fp["agent_source"] = source

    for fp in fps or []:
        if fp.get("agent_source") == "report":
            aid = str(fp.get("agent_id") or "")
            att = fp.get("attempt")
            if aid in by_id:                       # report gave a real session id
                bind(fp, by_id[aid], "report")
                fp["agent_confidence"] = "会话 ID"
                continue
            m = re.search(r"subagent[_-]?(\d+)", aid, re.I)
            if m:
                n = int(m.group(1))
                cands = list(by_attempt_order.get((att, n)) or [])
                scope = "attempt"
                if not cands:
                    cands = list(by_order.get(n) or [])
                    scope = "global"
                if len(cands) == 1:
                    bind(fp, cands[0], "report")
                    fp["agent_confidence"] = "会话 ID" if scope == "attempt" else "编号唯一"
                elif len(cands) > 1:
                    # 编号在多个 attempt 里重名：不猜，交人工确认
                    fp["agent_confidence"] = "待确认"
                    fp["agent_candidates"] = [c.get("id") for c in cands]
                else:
                    # 报告声明的编号在会话里找不到对应 agent
                    fp["agent_confidence"] = "未匹配"
                    fp["agent_candidates"] = []
                continue
            if aid in ("main", "root") or fp.get("agent_kind") == "main":
                r = roots_by_attempt.get(att) or root
                if r:
                    bind(fp, r, "report")
                    fp["agent_role"] = r.get("type") or "主 agent"
                    fp["agent_confidence"] = "主 agent"
            continue
        t = fp.get("time_ms")
        if t is None:
            continue
        cands = []
        for a in (agents or []):
            if a.get("start_ms") is None or a.get("end_ms") is None:
                continue
            if a["start_ms"] <= t <= a["end_ms"]:
                cands.append(a)
        if not cands:
            continue
        subs = [a for a in cands if a.get("is_subagent")]
        pool = subs or cands
        a = min(pool, key=lambda x: ((x.get("end_ms") or 0) - (x.get("start_ms") or 0),
                                     -(x.get("start_ms") or 0)))
        kind = "subagent" if a.get("is_subagent") else "main"
        fp["agent"] = a.get("agent") or a.get("title") or a.get("type") or ""
        fp["agent_id"] = a.get("id")
        fp["agent_kind"] = kind
        fp["agent_role"] = a.get("type") or fp["agent"]
        fp["agent_source"] = "time_window"
        fp["agent_confidence"] = "时间窗推断"


def build_turns(op_dir: str) -> dict:
    """Whole-conversation turn grouping across the root session and every
    subagent session (`by_session`). Root turns stay in `turns`; bridges link a
    root dispatch turn to the subagent turns it produced.
    """
    per = {}

    def walk(node, titles, by_session, all_turns):
        info = node.get("info") or {}
        sid = info.get("id") or ""
        titles[sid] = info.get("title") or ""
        turns = build_message_turns(node.get("messages") or [])
        is_sub = bool(info.get("parent_id"))
        for t in turns:
            t["session_id"] = sid
            t["session_title"] = titles[sid]
            t["is_subagent"] = is_sub
            t["turn_id"] = f"{sid}:t{t['idx']}"
        by_session[sid] = turns
        all_turns.extend(turns)
        for c in node.get("children") or []:
            walk(c, titles, by_session, all_turns)

    for adir in sorted(glob.glob(os.path.join(op_dir, "pypto_sessions", "attempt_*"))):
        rf = os.path.join(adir, "root_full.json")
        if not os.path.isfile(rf):
            continue
        root = read_json(rf) or {}
        by_session = {}
        titles = {}
        all_turns = []
        walk(root, titles, by_session, all_turns)
        all_turns.sort(key=lambda t: t.get("start_ms") or 0)
        for i, t in enumerate(all_turns):
            t["gidx"] = i + 1

        root_sid = (root.get("info") or {}).get("id") or ""
        root_turns = by_session.get(root_sid, [])
        cum = 0
        last_ctx = 0
        series = []
        for t in root_turns:
            if not t["context_input"]:
                t["context_input"] = last_ctx
                t["context_estimated"] = True
            else:
                last_ctx = t["context_input"]
            cum += t["context_input"]
            t["context_cum"] = cum
            series.append({"idx": t["idx"], "start_ms": t["start_ms"],
                           "context_input": t["context_input"], "compaction": t["compaction"],
                           "estimated": t.get("context_estimated", False),
                           "input": t["tokens"]["input"], "cache_read": t["tokens"]["cache_read"],
                           "output": t["tokens"]["output"], "reasoning": t["tokens"]["reasoning"]})
        per[os.path.basename(adir)] = {
            "turns": root_turns,
            "root_session_id": root_sid,
            "all_turns": all_turns,
            "by_session": by_session,
            "context": series,
            "bridges": _build_bridges(all_turns, by_session, titles),
        }
    return per


def build_agents(attempts: list, turns_data: dict) -> list:
    """One row per agent session (root + subagents) for the agent swimlane.

    Adds the cannbot-insight swimlane payload: per-turn raw active intervals,
    the whole-session span and the max single-call token count. The page
    re-clusters the intervals by the user-selected idle threshold.
    """
    out = []
    for a in attempts:
        td = turns_data.get(a.get("id"), {})
        by_sid = td.get("by_session") or {}
        bridge_status = {b.get("subagent_session_id"): b.get("status") for b in (td.get("bridges") or [])}
        for n in a.get("nodes") or []:
            sid = n.get("id", "")
            recs = [r for r in (a.get("exec_records") or []) if r.get("session_id") == sid]
            tools = [r for r in recs if r.get("kind") == "tool"]
            tlist = by_sid.get(sid) or []
            first = tlist[0] if tlist else {}
            intervals = [{"start": t.get("start_ms"), "end": t.get("end_ms")}
                         for t in tlist
                         if t.get("start_ms") is not None and t.get("end_ms") is not None]
            span = None
            if intervals:
                span = {"start": min(i["start"] for i in intervals),
                        "end": max(i["end"] for i in intervals)}
            max_call = max(((t.get("tokens") or {}).get("total", 0) for t in tlist), default=0)
            latency = max(0, (span["end"] - span["start"])) if span else 0
            out.append({
                "id": sid,
                "attempt": a.get("id"),
                "order": n.get("order", 0),
                "title": n.get("title", ""),
                "agent": n.get("agent", ""),
                "type": n.get("agent", "") or "root",
                "is_subagent": bool(n.get("parent_id")),
                "parent_id": n.get("parent_id"),
                "stage": n.get("stage", ""),
                "start_ms": n.get("start_ms"),
                "end_ms": n.get("end_ms"),
                "created_at_ms": n.get("start_ms"),
                "latency_ms": latency,
                "agent_session_id": sid,
                "span": span,
                "active_intervals": intervals,
                "max_single_call_tokens": max_call,
                "status": bridge_status.get(sid) or "completed",
                "tokens": token_key(n.get("tokens") or {}),
                "tool_calls": len(tools),
                "tool_errors": sum(1 for r in tools if r.get("status") == "error"),
                "llm_calls": n.get("llm_calls", 0),
                "skill_loads": n.get("skill_loads", 0),
                "model": n.get("model", ""),
                "first_prompt": (first.get("user_text") or "").strip().replace("\n", " ")[:80],
            })
    return out


def _attempt_time_bounds(att: dict) -> tuple[int | None, int | None]:
    lo = hi = None
    for n in att.get("nodes") or []:
        for m in n.get("messages") or []:
            t = m.get("time") or {}
            c, e = t.get("created"), t.get("completed")
            if c is not None:
                lo = c if lo is None else min(lo, c)
            if e is not None:
                hi = e if hi is None else max(hi, e)
    return lo, hi


def looks_like_official_result(txt: str) -> bool:
    """True only for an actual official evaluation RESULT payload (review #24).

    A prompt saying "记录 overall_score" used to be mistaken for the first
    evaluation result. A real result payload carries the score AND the
    per-case / per-operator measurement fields next to it.
    """
    t = txt or ""
    if "overall_score" not in t:
        return False
    if re.search(r'"overall_score"\s*:', t):
        return bool(re.search(r'"(?:operators|cases|elapsed_us|avg_speedup|perf_score)"', t))
    if re.search(r"overall_score\s*[=:：]\s*\d", t):
        return bool(re.search(r"(elapsed_us|avg_speedup|perf_score|total_cases|pass_rate)", t))
    return False


def detect_impl_phase_end_ms(op_dir: str, res: dict) -> int | None:
    """When the first official evaluation RESULT came back (root or any subagent).

    An explicit `impl_phase_end` in result.json always wins. Otherwise scan every
    session of every attempt, accept only tool OUTPUT / assistant text that looks
    like a real result payload, and use the time the result actually returned
    (`state.time.end` -> message completed -> created). User prompts and tool
    inputs are never treated as results.
    """
    v = res.get("impl_phase_end")
    if v:
        ms = parse_time_token(v)
        if ms is not None:
            return ms
    best = None

    def consider(t):
        nonlocal best
        try:
            t = int(t)
        except (TypeError, ValueError):
            return
        if t > 0 and (best is None or t < best):
            best = t

    def walk(node):
        if not isinstance(node, dict):
            return
        for m in node.get("messages") or []:
            info = m.get("info") or {}
            mtime = info.get("time") or {}
            completed = mtime.get("completed") or mtime.get("created")
            for part in m.get("parts") or []:
                typ = part.get("type")
                stt = part.get("state") or {}
                if typ == "tool":
                    txt = str(stt.get("output") or "")
                    if isinstance(stt.get("metadata"), dict):
                        txt += " " + json.dumps(stt["metadata"], ensure_ascii=False)
                    stime = stt.get("time") or {}
                    when = stime.get("end") or stime.get("start") or completed
                elif typ in ("text", "reasoning"):
                    if info.get("role") != "assistant":
                        continue          # a user prompt is never a result
                    txt = part.get("text") or ""
                    when = completed
                else:
                    continue
                if looks_like_official_result(txt):
                    consider(when)
        for c in node.get("children") or []:
            walk(c)

    for adir in sorted(glob.glob(os.path.join(op_dir, "pypto_sessions", "attempt_*"))):
        rf = os.path.join(adir, "root_full.json")
        if not os.path.isfile(rf):
            continue
        root = read_json(rf) or {}
        walk(root)
    return best


def build_phase_split(op_dir: str, res: dict, dfx: dict) -> dict:
    tk = tk0
    boundary = detect_impl_phase_end_ms(op_dir, res)
    if boundary is None:
        return {"available": False, "impl_phase_end": "", "impl_phase_end_ms": None,
                "rule": "未能识别功能实现结束点（无 overall_score 结果且 result.json 无 impl_phase_end）",
                "impl": {"wall_sec": 0.0, "active_sec": 0.0, "tokens": tk()},
                "perf": {"wall_sec": 0.0, "active_sec": 0.0, "tokens": tk()},
                "per_attempt": {}}
    per_attempt = {}
    for att_key, att_data in sorted(dfx.items()):
        nodes = att_data.get("nodes") or []
        lo = hi = None
        for n in nodes:
            for m in n.get("messages") or []:
                t = m.get("time") or {}
                c, e = t.get("created"), t.get("completed")
                if c is not None:
                    lo = c if lo is None else min(lo, c)
                if e is not None:
                    hi = e if hi is None else max(hi, e)
        a = {"impl": {"wall_sec": 0.0, "active_sec": 0.0, "tokens": tk()},
             "perf": {"wall_sec": 0.0, "active_sec": 0.0, "tokens": tk()}}
        if lo is not None and hi is not None:
            impl_end = min(hi, boundary)
            if impl_end > lo:
                a["impl"]["wall_sec"] = round((impl_end - lo) / 1000.0, 1)
            perf_start = max(lo, boundary)
            if hi > perf_start:
                a["perf"]["wall_sec"] = round((hi - perf_start) / 1000.0, 1)
        for n in nodes:
            for m in n.get("messages") or []:
                t = m.get("time") or {}
                created = t.get("created")
                tgt = a["perf"] if (created is not None and created >= boundary) else a["impl"]
                c, e = created, t.get("completed")
                if c is not None and e is not None and e > c:
                    tgt["active_sec"] += (e - c) / 1000.0
                # 用与算子/首页相同的口径归一化（缺 total 时按分项汇总，review #18）
                mt = token_key(m.get("tokens") or {})
                for k in tgt["tokens"]:
                    tgt["tokens"][k] += mt.get(k, 0) or 0
        for side in ("impl", "perf"):
            side_data = a.setdefault(side, {})
            side_data["active_sec"] = round(side_data.get("active_sec") or 0, 1)
        per_attempt[att_key] = a

    def total(side):
        d = {"wall_sec": round(sum(v[side]["wall_sec"] for v in per_attempt.values()), 1),
             "active_sec": round(sum(v[side]["active_sec"] for v in per_attempt.values()), 1),
             "tokens": tk()}
        for v in per_attempt.values():
            for k in d["tokens"]:
                d["tokens"][k] += v[side]["tokens"][k]
        return d

    return {
        "available": True,
        "impl_phase_end": fmt_ms(boundary),
        "impl_phase_end_ms": boundary,
        "rule": "首个官方评测结果返回时刻为分界（只认结果载荷，提示词/工具输入不计）：此前=功能实现，此后=性能优化",
        "impl": total("impl"), "perf": total("perf"), "per_attempt": per_attempt,
    }


def summarize_fp_agents(fps: list) -> list:
    """Group fracture points by owning agent (main / subagent / unknown)."""
    order = {"main": 0, "subagent": 1, "unknown": 2}
    agg: dict = {}
    for fp in fps:
        aid = fp.get("agent_id") or "unassigned"
        a = agg.setdefault(aid, {
            "agent_id": aid, "agent": fp.get("agent") or "",
            "agent_kind": fp.get("agent_kind") or "unknown",
            "agent_role": fp.get("agent_role") or "",
            "total": 0, "fatal": 0, "high": 0, "mid": 0,
        })
        a["total"] += 1
        pri = fp.get("priority") or ""
        if "致命" in pri:
            a["fatal"] += 1
        elif "高" in pri:
            a["high"] += 1
        else:
            a["mid"] += 1
    return sorted(agg.values(), key=lambda x: (order.get(x["agent_kind"], 2), x["agent_id"]))


def summarize_fp_categories(fps: list) -> list:
    """Group fracture points by 类别（缺陷 / 缺失 / 偶发 / 未分档）."""
    order = ["缺陷", "缺失", "偶发", "未分档"]
    agg = {k: {"category": k, "total": 0, "issue_ready": 0} for k in order}
    for fp in fps:
        cat = fp.get("category") or "未分档"
        if cat not in agg:
            cat = "未分档"
        agg[cat]["total"] += 1
        if fp.get("issue_ready"):
            agg[cat]["issue_ready"] += 1
    return [agg[k] for k in order if agg[k]["total"] or k == "缺陷"]


def summarize_fp_domains(fps: list) -> list:
    """Group fracture points by 断裂点域（框架 / 工作流 / 其他）."""
    order = ["框架", "工作流", "其他"]
    agg = {k: {"domain": k, "total": 0, "defect": 0, "gap": 0, "anomaly": 0} for k in order}
    for fp in fps:
        dom = fp.get("domain") or ""
        if dom not in agg:
            continue
        a = agg[dom]
        a["total"] += 1
        cat = fp.get("category")
        if cat == "缺陷":
            a["defect"] += 1
        elif cat == "缺失":
            a["gap"] += 1
        elif cat == "偶发":
            a["anomaly"] += 1
    return [agg[k] for k in order]


def build_task(attempts: list, session_stats: dict, turns_data: dict | None = None,
               whole_fps: list | None = None) -> dict:
    """Merge all attempts into ONE task view (attempts are an internal record,
    not a UI concept). The dashboard consumes `task` only.

    `whole_fps` are the fracture points of a whole-conversation report (one file
    per operator, no attempt in its name). They are merged at TASK level and keep
    `attempt=None`: attaching them to every attempt made the de-duplication keep
    only the first copy, which then bound `subagent_NN` to that attempt's session
    (review R2-8). They are also kept when there is no dfx_data.json at all, so a
    report-only operator still shows its fracture points (review R2-7).
    """
    tk = tk0
    tokens = tk()
    nodes, exec_records, turns, ctx, fps = [], [], [], [], []
    seen_fp = set()
    bridges, agent_turns = [], {}
    root_sids = {a.get("root_session_id") for a in attempts}
    stages = {}
    wall = active = 0.0
    turn_offset = 0
    tool_total = tool_err = events = n_reason = n_text = 0
    for a in attempts:
        wall += a.get("wall_sec") or 0
        active += a.get("active_sec") or 0
        for k in tokens:
            tokens[k] += (a.get("tokens") or {}).get(k, 0)
        for n in a.get("nodes") or []:
            nn = dict(n)
            nn["attempt"] = a.get("id")
            nodes.append(nn)
        for r in a.get("exec_records") or []:
            rr = dict(r)
            rr["attempt"] = a.get("id")
            if rr.get("turn_idx") is not None:
                rr["turn_idx"] = rr["turn_idx"] + turn_offset
            exec_records.append(rr)
        for t in a.get("turns") or []:
            tt = dict(t)
            tt["attempt"] = a.get("id")
            tt["idx"] = t.get("idx", 0) + turn_offset
            turns.append(tt)
        for b in a.get("bridges") or []:
            bridges.append(dict(b))
        for sid, sts in (a.get("by_session") or {}).items():
            if sid not in root_sids:
                agent_turns[sid] = sts
        for c in a.get("context_series") or []:
            cc = dict(c)
            cc["attempt"] = a.get("id")
            cc["idx"] = c.get("idx", 0) + turn_offset
            ctx.append(cc)
        turn_offset += len(a.get("turns") or [])
        for fp in a.get("fracture_points") or []:
            key = (fp.get("report_file"), fp.get("id"))
            if key in seen_fp:
                continue
            seen_fp.add(key)
            ff = dict(fp)
            ff["attempt"] = a.get("id")
            fps.append(ff)
        for st in a.get("stages") or []:
            key = st.get("stage", "")
            agg = stages.setdefault(key, {"stage": key, "session_count": 0, "wall_sec": 0.0,
                                          "active_sec": 0.0, "tokens": tk(), "agents": []})
            agg["session_count"] += st.get("session_count", 0)
            agg["wall_sec"] = round(agg["wall_sec"] + (st.get("wall_sec") or 0), 1)
            agg["active_sec"] = round(agg["active_sec"] + (st.get("active_sec") or 0), 1)
            for k in agg["tokens"]:
                agg["tokens"][k] += (st.get("tokens") or {}).get(k, 0)
            for ag in st.get("agents") or []:
                if ag and ag not in agg["agents"]:
                    agg["agents"].append(ag)
        tc = a.get("tool_calls") or {}
        tool_total += tc.get("total", 0)
        tool_err += tc.get("error", 0)
        events += a.get("events_total", 0)
        n_reason += a.get("record_reasoning", 0)
        n_text += a.get("record_text", 0)
    # 整对话报告：任务级合并，保留 attempt=None 语义
    for fp in (whole_fps or []):
        key = (fp.get("report_file"), fp.get("id"))
        if key in seen_fp:
            continue
        seen_fp.add(key)
        ff = dict(fp)
        ff["attempt"] = None
        fps.append(ff)

    cum = 0
    for t in turns:
        cum += t.get("context_input") or 0
        t["context_cum"] = cum
    exec_records.sort(key=lambda x: x.get("start_ms") or 0)
    agents = build_agents(attempts, turns_data or {})
    if agents:
        tokens = {k: sum((ag.get("tokens") or {}).get(k, 0) for ag in agents) for k in tokens}
    return {
        "id": "全任务",
        "sessions": len(agents),
        "wall_sec": round(wall, 1),
        "active_sec": round(active, 1),
        "tokens": tokens,
        "stages_total": tokens,
        "stages": list(stages.values()),
        "nodes": nodes,
        "exec_records": exec_records,
        "turns": turns,
        "agent_turns": agent_turns,
        "agents": agents,
        "bridges": bridges,
        "context_series": ctx,
        "fracture_points": fps,
        "fracture_by_agent": summarize_fp_agents(fps),
        "fracture_by_category": summarize_fp_categories(fps),
        "fracture_by_domain": summarize_fp_domains(fps),
        "tool_calls": {"total": tool_total, "error": tool_err},
        "events_total": events,
        "record_reasoning": n_reason,
        "record_text": n_text,
        "session_stats": session_stats.get("total", {}),
    }


def generate(op_dir: str, out_path: str | None = None, custom_dir: str | None = None,
             modules: str | None = None) -> str:
    """Build one operator's `dashboard_data.json` — the pipeline's data entry point.

    Args:
        op_dir: operator report dir (`result.json`, `dfx/`, `fracture-points/`,
            `optimization/`, `pypto_sessions/attempt_*/root_full.json`, official reports).
        out_path: output JSON path; defaults to `<op_dir>/dfx/dashboard_data.json`. When it
            lives under `<project>/operators/<op>/`, the project root is inferred from it so
            report/artifact links stay project-relative.
        custom_dir: optional `custom/pto_case/<op>` dir whose top-level py/md become the
            "最终产物" entries (copied, never embedded).
        modules: comma list or preset (`fast` / `conversation` / `full`, default `full`);
            see `resolve_modules`. Disabled modules are not parsed and the page hides them.

    Degradation instead of failure (review #12): every input is optional. Missing
    `dfx/dfx_data.json` no longer aborts — `meta.conversation_available` becomes false, a
    warning is appended to `meta.warnings`, the conversation-dependent sections render as
    "未提供", and overview / metrics / accuracy / report links are still produced. Missing
    official reports leave performance empty rather than guessed; missing `report_body.md`
    falls back to section 4 of an assembled `*_dfx_report.md` (review R2-10). Only an
    unreadable op_dir yields an empty-but-valid document.

    Returns the output path. Data is never embedded: reports/artifacts are referenced by
    project-relative path and fetched by the page at runtime.
    """
    op_dir = os.path.abspath(op_dir)
    enabled = resolve_modules(modules)
    has_conv = "conversation" in enabled
    has_metrics = "metrics" in enabled
    has_frac = "fracture" in enabled
    has_dfx = "dfx" in enabled
    has_opt = "optimization" in enabled
    # 缺会话提取结果时降级而不是退出（review #12）：已有 result/cases/报告仍能出看板，
    # 依赖会话的章节由页面标为"未提供"。
    warnings: list = []
    dfx = {}
    conversation_available = False
    if has_conv:
        dfx = read_json(os.path.join(op_dir, "dfx", "dfx_data.json")) or {}
        conversation_available = bool(dfx)
        if not dfx:
            _warn(warnings,
                  f"缺少或无法解析 {op_dir}/dfx/dfx_data.json：耗时/Token、Agent 泳道、Turns、"
                  f"Context、执行轨迹标记为未提供（运行 extract_dfx.py 可补齐，或用 --modules fast 跳过会话模块）")

    report_body_path = os.path.join(op_dir, "dfx", "report_body.md")
    report_body = ""
    try:
        with open(report_body_path, "r", encoding="utf-8") as f:
            report_body = f.read()
    except Exception:
        _log.debug("report_body not readable, skipped")
    if "## 4." not in report_body:
        # 已经组装好的成品报告里同样含第 4 章：只有 <op>_dfx_report.md 而没有单独的
        # report_body.md 时（review R2-10），用它兜底，否则性能/优化两张表全空、
        # attach_opt_sources 出现 rounds>0 但 annotated=0。
        for cand in sorted(glob.glob(os.path.join(op_dir, "dfx", "*_dfx_report.md"))):
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    txt = f.read()
            except OSError:
                continue
            if "## 4." in txt:
                report_body = txt
                _warn(warnings,
                      f"未找到 dfx/report_body.md，第 4 章改从成品报告 {os.path.basename(cand)} 解析")
                break

    res = read_json(os.path.join(op_dir, "result.json")) or {}
    task_info = parse_task_desc(op_dir)
    fracture_points = (collect_fracture_points(op_dir, res.get("op_name") or "")
                       if has_frac else {})
    whole_fps = fracture_points.get("whole", [])

    attempts = []
    for att_key in sorted(dfx.keys()):
        att = build_attempt(att_key, dfx[att_key])
        # 只挂"按 attempt 命名"的报告。整对话单份报告在任务级合并（见下），保持
        # attempt=None 语义：复制给每个 attempt 会让去重只留下第一份，从而把
        # subagent_NN 误绑定到首个 attempt 的会话上（review R2-8）。
        att["fracture_points"] = fracture_points.get(att_key) or []
        attempts.append(att)

    # 逐 turn 数据（Turns / Context 视图）并给执行轨迹事件标注 turn_idx
    turns_data = build_turns(op_dir) if has_conv else {}
    for att in attempts:
        td = turns_data.get(att["id"], {"turns": [], "context": []})
        att["turns"] = td["turns"]
        att["context_series"] = td["context"]
        att["all_turns"] = td.get("all_turns", [])
        att["by_session"] = td.get("by_session", {})
        att["bridges"] = td.get("bridges", [])
        ranges = [(t["idx"], t["start_ms"], t["end_ms"]) for t in td["turns"]
                  if t.get("start_ms") is not None]
        for r in att.get("exec_records", []):
            st = r.get("start_ms")
            if st is None:
                continue
            for idx, s0, e0 in ranges:
                if e0 is not None and s0 <= st <= e0:
                    r["turn_idx"] = idx
                    break

    # 多次 attempt 合计：耗时与 token（算子简要信息展示）
    total_wall_sec = round(sum(a.get("wall_sec") or 0 for a in attempts), 1)
    total_active_sec = round(sum(a.get("active_sec") or 0 for a in attempts), 1)
    total_tokens = tk0()
    for a in attempts:
        tk = a.get("tokens") or {}
        for k in total_tokens:
            total_tokens[k] += tk.get(k, 0)
    operator = build_operator(op_dir, report_body, task_info)
    operator["totals"] = {
        "attempts": len(attempts),
        "wall_sec": total_wall_sec,
        "active_sec": total_active_sec,
        "wall_human": sec_to_hm(total_wall_sec),
        "tokens": total_tokens,
    }

    # 端到端任务启动时刻：性能章节"开始/结束时间"与趋势横轴的 0 点
    task_start_ms = resolve_task_start_ms(res, attempts)
    performance = build_performance(op_dir, report_body, task_info, task_start_ms,
                                    warn=warnings)
    perf_cases = build_perf_cases(op_dir, res, warn=warnings) if has_metrics else []
    performance["cases"] = perf_cases
    performance["case_summary"] = summarize_perf_cases(perf_cases)
    if not has_opt:
        performance["adopted_optims"] = []
        performance["failed_optims"] = []
        performance["bottlenecks"] = []

    # 扩展观测：精度 / 会话指标 / 阶段拆分
    accuracy = build_accuracy(op_dir, res, warn=warnings) if has_metrics else {
        "available": False, "source": "", "checker": "", "standard": "",
        "summary": {"total": 0, "passed": 0, "failed": 0, "untested": 0}, "cases": []}
    # 多 case 判定用可信的 case 清单，而不是"官方报告是否可读"（review #10）
    n_cases, case_src = count_operator_cases(op_dir, res, perf_cases, accuracy, report_body)
    performance["case_count"] = n_cases
    performance["case_count_source"] = case_src
    prune_multi_case_synthetic_latency(performance, n_cases)
    session_stats = build_session_stats(op_dir) if has_conv else {
        "total": {"user_turns": 0, "assistant_turns": 0, "compactions": 0, "parts": 0},
        "per_attempt": {}}
    phase_split = build_phase_split(op_dir, res, dfx) if has_conv else {
        "available": False, "impl_phase_end": "", "impl_phase_end_ms": None,
        "rule": "conversation 模块未启用", "impl": {"wall_sec": 0.0, "active_sec": 0.0,
        "tokens": tk0()},
        "perf": {"wall_sec": 0.0, "active_sec": 0.0,
        "tokens": tk0()},
        "per_attempt": {}}
    # 防止"重新生成但忘记重跑 attach_opt_sources"把已注入的优化来源清空：
    # 同一 idx + 相同 优化项/阶段 的旧 source 直接沿用（台账更新时 attach 会覆盖）。
    prev_path = out_path or os.path.join(op_dir, "dfx", "dashboard_data.json")
    prev = read_json(prev_path) if os.path.isfile(prev_path) else None
    if prev:
        prev_perf = prev.get("performance") or {}
        for key in ("adopted_optims", "failed_optims"):
            old = {o.get("idx"): o for o in (prev_perf.get(key) or []) if o.get("source")}
            for o in performance.get(key) or []:
                p = old.get(o.get("idx"))
                same_row = (p and not o.get("source")
                            and p.get("item") == o.get("item")
                            and p.get("phase") == o.get("phase"))
                if same_row:
                    o["source"] = p["source"]

    task = build_task(attempts, session_stats, turns_data, whole_fps=whole_fps)
    attach_fp_agents(task.get("agents"), task.get("fracture_points"))
    task["fracture_by_agent"] = summarize_fp_agents(task["fracture_points"])
    task["fracture_by_category"] = summarize_fp_categories(task["fracture_points"])
    task["fracture_by_domain"] = summarize_fp_domains(task["fracture_points"])
    operator["totals"]["tokens"] = dict(task["tokens"])
    operator["totals"]["wall_sec"] = task["wall_sec"]
    operator["totals"]["active_sec"] = task["active_sec"]
    operator["totals"]["wall_human"] = sec_to_hm(task["wall_sec"])
    operator["totals"].pop("attempts", None)
    operator["totals"]["sessions"] = len(task["agents"])
    # 目标性能来源（真实来源；无目标则不写，避免臆造）
    if res.get("perf_target_us") is not None:
        performance["target_source"] = "result.json:perf_target_us"
    elif task_info.get("perf_target_us") is not None:
        performance["target_source"] = "task_desc"
    else:
        performance["target_source"] = None

    # report links (project-relative paths, populated after assembly into the
    # project dir; page lives at operators/index.html, reports under reports/)
    op_name = res.get("op_name", os.path.basename(op_dir.rstrip("/")))
    # 与解析断裂点用的是同一份清单（review R2-7）：报告放在 <report_root>/fracture-points/
    # 时也能链接到，不再因为只 glob 算子目录而给出空列表
    fp_paths = find_fracture_reports(op_dir, op_name) if has_frac else []
    report_links = {
        "fracture": [os.path.basename(p) for p in fp_paths],
        # 相对 op_dir 的路径（机器无关，便于阶段 8 复制与交付校验复用同一份清单）
        "fracture_sources": [os.path.relpath(p, op_dir) for p in fp_paths],
        "dfx": f"{op_name}_dfx_report.md" if has_dfx else "",
    }

    # 最终产物（custom 顶层 py/md）：拷贝进工程；内容不内嵌，由页面运行时 fetch
    project_root = project_root_from_out(out_path) if out_path else os.path.dirname(os.path.abspath(op_dir))
    artifacts = collect_artifacts(custom_dir, project_root, op_name) if custom_dir else []

    data = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))
        ).strftime("%Y-%m-%d %H:%M:%S"),
        "meta": {
            "op_name": op_name,
            "case_id": res.get("case_id", ""),
            "level": res.get("level", ""),
            "overall_status": res.get("overall_status", ""),
            "pypto_status": res.get("pypto_status", ""),
            "verifier_status": res.get("verifier_status", ""),
            "session_status": res.get("pypto_status", ""),
            "eval_status": eval_status_of(res),
            "started_at": res.get("started_at", ""),
            "finished_at": res.get("finished_at", ""),
            "pypto_duration_sec": res.get("pypto_duration_sec"),
            "verifier_duration_sec": res.get("verifier_duration_sec"),
            "pypto_duration_human": sec_to_hm(res.get("pypto_duration_sec")),
            "verifier_duration_human": sec_to_hm(res.get("verifier_duration_sec")),
            "pypto_token_usage": (res.get("pypto_token_usage") or {}),
            "verifier_token_usage": (res.get("verifier_token_usage") or {}),
            "conversation_available": conversation_available,
            "warnings": warnings,
        },
        "operator": operator,
        "performance": performance,
        "task": task,
        "accuracy": accuracy,
        "phase_split": phase_split,
        "session_stats": session_stats,
        "report_links": report_links,
        "artifacts": artifacts,
        "modules": {"enabled": enabled, "preset": modules or "full"},
    }

    if out_path is None:
        out_path = os.path.join(op_dir, "dfx", "dashboard_data.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    _log.info(f"[generate_dashboard_data] wrote {out_path}")
    _log.info(f"[generate_dashboard_data] sessions={len(task.get('agents') or [])} "
              f"nodes={sum(len(a['nodes']) for a in attempts)} "
              f"exec_records={sum(len(a['exec_records']) for a in attempts)} "
              f"fracture_points={sum(len(a['fracture_points']) for a in attempts)} "
              f"artifacts={len(artifacts)}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate dashboard_data.json for the PyPTO dashboard.")
    ap.add_argument("op_dir", help="operator report dir (contains dfx/, result.json, fracture-points/)")
    ap.add_argument("--out", default=None, help="output json path (default <op_dir>/dfx/dashboard_data.json)")
    ap.add_argument("--custom", default=None,
                    help="benchmark custom dir (custom/pto_case/<op>); copies top-level py/md into project "
                         "and embeds them as 最终产物 artifacts")
    ap.add_argument("--modules", default="full",
                    help="comma list or preset: fast=overview+metrics, conversation=fast+conversation, "
                         "full=all; e.g. 'metrics,conversation,fracture'")
    args = ap.parse_args()
    generate(args.op_dir, args.out, args.custom, args.modules)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        main()
    except ValueError as e:
        _log.error(str(e))
        sys.exit(2)
