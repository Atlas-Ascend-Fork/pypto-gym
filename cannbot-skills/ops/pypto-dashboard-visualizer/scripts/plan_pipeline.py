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
"""Probe the input and print an adaptive plan for pypto-dashboard-visualizer.

Input can be:
  * an opencode.db (SQLite: session/message/part)
  * a benchmark report root (contains pto_case/<op>)
  * a single op_dir (contains result.json / pypto_sessions / dfx)

The plan lists what already exists, what can be produced by scripts, and which
reports/ledger must be produced by parallel subagents, ending in a complete
dashboard even when some benchmark data is missing.

Usage:
  python3 plan_pipeline.py --input <db|report_root|op_dir> [--op NAME]
      [--out <project_root>] [--session-id latest] [--json]
"""
import argparse
import glob
import importlib.util
import json
import logging
import os
import re
import shlex
import sqlite3
import sys

from _logutil import configure_logging

_log = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_dashboard_data import find_fracture_reports, resolve_modules  # noqa: E402


MODULE_KEYWORDS = {
    "conversation": ["对话", "会话", "泳道", "执行轨迹", "turns", "context", "agent",
                     "阶段拆分", "耗时", "token"],
    "metrics": ["性能", "精度", "指标", "加速比", "分析", "performance", "accuracy", "case"],
    "fracture": ["断裂点", "断裂", "fracture", "fp-"],
    "dfx": ["dfx", "可观测", "报告"],
    "optimization": ["优化", "优化项", "优化来源", "台账", "采纳", "失败优化", "optimization"],
}


def detect_modules_from_text(text):
    """Map fuzzy Chinese/English prompt words to modules.

    Examples: "分析 对话 断裂点 dfx 优化项" -> all modules;
    "快速看对话" -> fast+conversation; "只看性能" -> fast (overview+metrics).
    """
    t = (text or "").lower()
    if any(k in t for k in ("全量", "完整", "全部", "full")):
        return resolve_modules("full")
    mods = set()
    if any(k in t for k in ("快速", "基础", "fast")):
        mods.update(["overview", "metrics"])
    for mod, kws in MODULE_KEYWORDS.items():
        if any(k.lower() in t for k in kws):
            mods.add(mod)
    if not mods:
        return resolve_modules("full")
    return resolve_modules(",".join(mods))


def is_opencode_db(path):
    if not os.path.isfile(path):
        return False
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.execute("PRAGMA query_only=1")
        tables = set()
        for _row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"):
            tables.add(_row[0])
        con.close()
        return {"session", "message", "part"} <= tables
    except Exception:
        return False


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


LEVEL_DIR_RE = re.compile(r"^level\d+$", re.I)


def _looks_like_op_dir(p):
    return (os.path.isfile(os.path.join(p, "result.json"))
            or os.path.isdir(os.path.join(p, "pypto_sessions"))
            or os.path.isdir(os.path.join(p, "dfx")))


def _op_layout(op_dir):
    """`pto_case` / `levelN` / `op_dir` — where this operator was discovered."""
    parent = os.path.basename(os.path.dirname(os.path.abspath(op_dir)))
    if parent == "pto_case":
        return "pto_case"
    return parent if LEVEL_DIR_RE.match(parent) else "op_dir"


def find_op_dirs(root, op=None):
    """Discover operator dirs in BOTH documented layouts (review #20).

    * `<root>/[report/]pto_case/<op>` — benchmark report root
    * `<root>/[report/]level<N>/<Op>` — aggregator / per-level layout

    A level-only root used to yield nothing (the planner exited 2) and a root
    holding both layouts silently dropped the levelN operators. Results are
    de-duplicated by realpath; `--op` still filters by directory name.
    """
    cands, seen = [], set()

    def add(p):
        rp = os.path.realpath(p)
        if rp in seen or not os.path.isdir(p) or not _looks_like_op_dir(p):
            return
        seen.add(rp)
        cands.append(p)

    for base in (root, os.path.join(root, "report")):
        pc = os.path.join(base, "pto_case")
        if os.path.isdir(pc):
            for d in sorted(os.listdir(pc)):
                if not op or d.lower() == op.lower():
                    add(os.path.join(pc, d))
        if os.path.isdir(base):
            for lvl in sorted(x for x in os.listdir(base) if LEVEL_DIR_RE.match(x)):
                ld = os.path.join(base, lvl)
                if not os.path.isdir(ld):
                    continue
                for d in sorted(os.listdir(ld)):
                    if not op or d.lower() == op.lower():
                        add(os.path.join(ld, d))
    if not cands and _looks_like_op_dir(root):
        cands = [root]
    return cands


def find_ledger(op_dir):
    for p in (os.path.join(op_dir, "optimization", "optimization_ledger_final.json"),
              os.path.join(op_dir, "optimization", "全部轮次摘要.csv"),
              os.path.join(op_dir, "optimization_ledger_final.json"),
              os.path.join(op_dir, "全部轮次摘要.csv")):
        if os.path.isfile(p):
            return p
    return ""


REQUIRED_DFX_SECTIONS = ("2_time", "3_token", "5_exec", "6_data")


def readable_root_full(op_dir):
    """root_full.json files that actually parse and carry messages.

    An empty `pypto_sessions/` directory used to look like "session available",
    so the plan scheduled extract_dfx.py, which then exited 1 (review R2-6).
    """
    ok = []
    for p in sorted(glob.glob(os.path.join(op_dir, "pypto_sessions", "attempt_*", "root_full.json"))):
        try:
            if os.path.getsize(p) == 0:
                continue
            d = read_json(p)
        except OSError:
            continue
        if d and (d.get("messages") or d.get("children")):
            ok.append(p)
    return ok


def inventory(op_dir):
    res = read_json(os.path.join(op_dir, "result.json"))
    op_name = res.get("op_name") or os.path.basename(op_dir.rstrip("/"))
    task_desc = (glob.glob(os.path.join(op_dir, ".skill_validate", "*_task_desc.py"))
                 + glob.glob(os.path.join(op_dir, "*_task_desc.py")))
    official = glob.glob(os.path.join(op_dir, "official_report", "*.json"))
    if not official and res.get("official_report"):
        p = res["official_report"]
        official = [p if os.path.isabs(p) else os.path.join(op_dir, p)]
        official = [p for p in official if os.path.isfile(p)]
    source_root = res.get("source_operator_dir") or res.get("source_dir") or ""
    if source_root and not os.path.isdir(source_root):
        source_root = ""
    custom_dir = os.path.normpath(os.path.join(
        op_dir, "..", "..", "..", "custom", "pto_case", op_name))
    if not os.path.isdir(custom_dir):
        custom_dir = ""
    root_full = readable_root_full(op_dir)
    body_path = os.path.join(op_dir, "dfx", "report_body.md")
    body_ok = False
    if os.path.isfile(body_path):
        try:
            with open(body_path, encoding="utf-8", errors="replace") as f:
                body_ok = "## 4." in f.read()
        except OSError:
            body_ok = False
    sections = [os.path.join(op_dir, "dfx", "sections", f"{n}.md") for n in REQUIRED_DFX_SECTIONS]
    fp_reports = find_fracture_reports(op_dir, op_name)
    ledger = find_ledger(op_dir)
    return {
        "op_name": op_name,
        "layout": _op_layout(op_dir),
        "result": bool(res),
        "cases": os.path.isfile(os.path.join(op_dir, "cases.csv")),
        "official_report": bool(official),
        "task_desc": bool(task_desc),
        # 可读的 root_full.json（非空且能解析）才算"有会话"
        "root_full": bool(root_full),
        "root_full_files": root_full,
        "sessions": bool(root_full),
        "root_full_md": bool(glob.glob(os.path.join(
            op_dir, "pypto_sessions", "attempt_*", "root_full.md"))),
        "dfx_data": os.path.isfile(os.path.join(op_dir, "dfx", "dfx_data.json")),
        "dfx_report_body": body_ok,
        # assemble_report.py 需要正文（含 "## 4."）+ 四个渲染章节，缺任一都不能组装
        "dfx_sections": all(os.path.isfile(p) for p in sections),
        "dfx_report": bool(glob.glob(os.path.join(op_dir, "dfx", "*_dfx_report.md"))),
        # 与看板生成器共用同一份断裂点清单（review #14 / R2-7）
        "fracture": bool(fp_reports),
        "fracture_reports": fp_reports,
        "ledger": bool(ledger),
        "ledger_path": ledger or "",
        "source_root": source_root,
        "custom": bool(custom_dir),
        "custom_dir": custom_dir,
    }


SCRIPTS = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.dirname(SCRIPTS)
DFX_SCRIPTS = os.path.normpath(os.path.join(SKILL, "..", "pypto-session-dfx-report", "scripts"))


def _py(*parts):
    """A directly executable python command (absolute, shell-quoted paths)."""
    return "python3 " + " ".join(shlex.quote(str(x)) for x in parts)


def script_step(sid, *parts, why=""):
    """A `kind: script` step the caller can run verbatim (review #13)."""
    step = {"id": sid, "kind": "script", "cmd": _py(*parts)}
    if why:
        step["why"] = why
    return step


def page_steps(project, dash_json):
    """Validate the data, then build the operator pages and the directory page."""
    return [
        script_step("validate_data", os.path.join(SCRIPTS, "validate_dashboard_data.py"), dash_json),
        script_step("operator_pages", os.path.join(SCRIPTS, "generate_operator_page.py"), project),
        script_step("index_page", os.path.join(SCRIPTS, "generate_index_page.py"), project),
    ]


def _load_importer():
    spec = importlib.util.spec_from_file_location(
        "iod", os.path.join(SCRIPTS, "import_opencode_db.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def db_session(db_path, session_id="latest", explicit_op=None):
    """Resolve the DB session the plan will import — using the importer's own rule.

    Returns {session_id, title, messages, op_name}. The planner used to pick the
    newest root by timestamp while the importer skipped empty sessions, so an
    empty latest session made the plan and the import disagree (review R2-9).
    """
    out = {"session_id": "", "title": "", "messages": 0, "op_name": ""}
    try:
        iod = _load_importer()
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.execute("PRAGMA query_only=1")
        cur = con.cursor()
        cols = iod.table_cols(cur, "session")
        sid, title, n = iod.resolve_root_session(cur, cols, session_id)
        con.close()
        out.update({"session_id": sid or "", "title": title or "", "messages": n,
                    "op_name": iod.op_name_from_title(title, sid or "", explicit_op)})
    except Exception:
        out["op_name"] = explicit_op or ""
    return out


def default_project(inp, args):
    """Concrete project root: --out, else a sibling of the input (never a placeholder)."""
    if args.out:
        return os.path.abspath(args.out)
    base = inp if os.path.isdir(inp) else os.path.dirname(inp)
    return os.path.join(os.path.dirname(os.path.abspath(base)), "dashboard_project")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="opencode.db | report root | op_dir | levelN root")
    ap.add_argument("--op", default=None)
    ap.add_argument("--out", default=None, help="project root for the dashboard")
    ap.add_argument("--session-id", default="latest")
    ap.add_argument("--source-root", default=None, help="operator source root for KB/round docs")
    ap.add_argument("--modules", default=None,
                    help="comma list or preset: fast/conversation/full, e.g. metrics,conversation")
    ap.add_argument("--prompt", default=None,
                    help="fuzzy prompt to detect modules, e.g. '分析 对话 断裂点 dfx 优化项'")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    inp = os.path.abspath(args.input)
    if args.modules is not None:
        enabled, mod_source = resolve_modules(args.modules), "modules"
    elif args.prompt:
        enabled, mod_source = detect_modules_from_text(args.prompt), "prompt"
    else:
        enabled, mod_source = resolve_modules("full"), "default"
    enabled_set = set(enabled)
    mod_arg = ",".join(enabled)
    # fast = overview + metrics only: it must not spawn subagents (review #21).
    # Missing benchmark material is then shown as "未提供"; the note says which
    # add-on module would fill the gap.
    rich = bool(enabled_set - {"overview", "metrics"})
    project = default_project(inp, args)
    plan = {"input": inp, "mode": None, "project": project, "op_dirs": [], "steps": [],
            "missing": [], "notes": [], "modules": enabled, "modules_source": mod_source}

    if is_opencode_db(inp):
        plan["mode"] = "db"
        # 计划与导入器共用同一套会话选择规则，并把实际 session id 固定进计划（review R2-9）
        sess = db_session(inp, args.session_id, args.op)
        op_name = sess["op_name"]
        plan["op_name"] = op_name
        plan["session_id"] = sess["session_id"] or args.session_id
        plan["session_title"] = sess["title"]
        plan["session_messages"] = sess["messages"]
        plan["db"] = inp
        if not sess["session_id"]:
            plan["notes"].append(f"DB 中没有带消息的根会话（session-id={args.session_id}），"
                                 f"无法导入；请用 --session-id 指定一个会话")
        # 产物按会话隔离：目录名带 session id，重跑 latest 命中别的会话时不会串数据
        tag = f"{op_name}@{sess['session_id'][:12]}" if sess["session_id"] else (op_name or "operator")
        op_dir = os.path.join(project, "_input", tag)
        plan["op_dirs"] = [op_dir]
        dash = os.path.join(project, "operators", op_name or "operator", "dashboard_data.json")
        plan["dashboard_data"] = dash
        import_cmd = [os.path.join(SCRIPTS, "import_opencode_db.py"), "--db", inp,
                      "--session-id", plan["session_id"], "--out", op_dir]
        if op_name:
            import_cmd += ["--op-name", op_name]
        import_cmd.append("--minimal-result")
        plan["steps"].append(script_step("import_db", *import_cmd))
        # detector 的文件输入是 root_full.md（JSON 只用于时间锚点），DB 路径必须先渲染
        md_path = os.path.join(op_dir, "pypto_sessions", "attempt_01", "root_full.md")
        plan["steps"].append(script_step(
            "render_session_md", os.path.join(SCRIPTS, "render_session_md.py"), op_dir,
            why="把 root_full.json 渲染成 detector 约定的 root_full.md 转录"))
        plan["session_md"] = md_path
        if "conversation" in enabled_set:
            plan["steps"].append(script_step(
                "extract_dfx", os.path.join(DFX_SCRIPTS, "extract_dfx.py"), op_dir))
        if rich:
            if "fracture" in enabled_set:
                plan["steps"].append(
                    {"id": "fracture_report", "kind": "subagent",
                     "input": md_path,
                     "why": f"用 pypto-fracture-point-detector：文件输入 {md_path}"
                            f"（时间锚点用同目录 root_full.json）；整对话（主+子 agent），不按 attempt"})
            if "dfx" in enabled_set:
                plan["steps"].append(
                    {"id": "dfx_report", "kind": "subagent",
                     "why": "用 pypto-session-dfx-report：写 0/1/4 章 → assemble_report.py"})
            if "optimization" in enabled_set:
                plan["steps"].append(
                    {"id": "optimization_ledger", "kind": "subagent",
                     "why": "从会话轮次/工具输出提取优化轮次与来源，写 optimization/全部轮次摘要.csv"})
            if "metrics" in enabled_set:
                plan["steps"].append(
                    {"id": "benchmark_data", "kind": "subagent",
                     "why": "从会话里的官方评测/工作区产物提取 result.json、official_report、cases.csv、task_desc；"
                            "取不到则保留 --minimal-result 并标注未提供"})
        plan["steps"].append(script_step(
            "generate_dashboard", os.path.join(SCRIPTS, "generate_dashboard_data.py"),
            op_dir, "--out", dash, "--modules", mod_arg))
        if "optimization" in enabled_set:
            attach = [os.path.join(SCRIPTS, "attach_opt_sources.py"), op_dir, dash]
            ledger_guess = os.path.join(op_dir, "optimization", "全部轮次摘要.csv")
            # 只在台账确实存在时显式传路径；否则让 attach 自己按标准顺序回退查找，
            # 传一个不存在的路径会把回退截断（review R2-10）
            if os.path.isfile(ledger_guess):
                attach += ["--ledger", ledger_guess]
            if args.source_root:
                attach += ["--source-root", args.source_root]
            plan["steps"].append(script_step("attach_sources", *attach))
        plan["steps"] += page_steps(project, dash)
        plan["notes"].append("DB 不含 benchmark 性能/官方报告/断裂点/台账；由 subagent 尽力补齐，"
                             "取不到的部分在看板显示“未提供”。")
        if not rich:
            plan["notes"].append("fast 模式只用 DB 里已有的材料，不派 subagent；"
                                 "性能/精度/断裂点/优化来源缺失时显示“未提供”。"
                                 "需要补齐请加 --modules conversation,fracture,dfx,optimization 或 full。")
    else:
        if not os.path.isdir(inp):
            _log.error(f"ERROR: input not found: {inp}")
            return 2
        op_dirs = find_op_dirs(inp, args.op)
        if not op_dirs:
            _log.error(f"ERROR: no op_dir under {inp} (need pto_case/<op>, level<N>/<Op> "
                       f"or result.json/pypto_sessions)")
            return 2
        plan["mode"] = "report"
        plan["op_dirs"] = op_dirs
        if len(op_dirs) > 1:
            plan["notes"].append(f"发现 {len(op_dirs)} 个算子，使用 --op 选择一个；否则逐个处理。")
        plan["inventories"] = {}
        inventories = [(d, inventory(d)) for d in op_dirs]
        # 混合布局下同名算子（pto_case/Matmul 与 level2/Matmul）不能写进同一个
        # operators/<name>/dashboard_data.json，否则后一份覆盖前一份（review R2-12）
        name_count = {}
        for _d, inv in inventories:
            name_count[inv["op_name"]] = name_count.get(inv["op_name"], 0) + 1
        for op_dir, inv in inventories:
            plan["inventories"][op_dir] = inv
            missing = []
            for k, v in inv.items():
                if k in ("op_name", "layout", "sessions", "source_root",
                         "custom", "custom_dir", "root_full_files",
                         "fracture_reports", "ledger_path"):
                    continue
                if not v:
                    missing.append(k)
            plan["missing"] = missing
            op_name = inv["op_name"]
            out_name = op_name
            if name_count.get(op_name, 0) > 1:
                layout = inv.get("layout") or "op"
                out_name = f"{layout}_{op_name}" if layout != "pto_case" else f"pto_case_{op_name}"
                plan["notes"].append(
                    f"发现同名算子 {op_name}（{name_count.get(op_name, 0)} 份，布局不同）："
                    f"输出目录改用 {out_name} 以免互相覆盖，或用 --op 只处理其中一个")
            inv["out_name"] = out_name
            dash = os.path.join(project, "operators", out_name, "dashboard_data.json")
            plan["dashboard_data"] = dash
            if "conversation" in enabled_set:
                # 没有可读的 root_full.json 时不要排提取器（review #12 / R2-6）：
                # 空的 pypto_sessions/ 目录会让 extract_dfx.py 退出 1。
                if not inv["root_full"]:
                    plan["notes"].append(
                        f"{op_name}: 无可读的 pypto_sessions/attempt_*/root_full.json，"
                        f"跳过 extract_dfx；耗时/Token、泳道、Turns、Context、执行轨迹标记为未提供")
                else:
                    if not inv["dfx_data"]:
                        plan["steps"].append(script_step(
                            "extract_dfx", os.path.join(DFX_SCRIPTS, "extract_dfx.py"), op_dir))
            # detector 的文件输入是 root_full.md；有 JSON 没有 md 时先渲染（review R2-13）
            need_root_md = (rich and "fracture" in enabled_set
                            and inv["root_full"] and not inv["root_full_md"])
            if need_root_md:
                plan["steps"].append(script_step(
                    "render_session_md", os.path.join(SCRIPTS, "render_session_md.py"), op_dir,
                    why="把 root_full.json 渲染成 detector 约定的 root_full.md 转录"))
            need_fracture = rich and "fracture" in enabled_set and not inv["fracture"]
            if need_fracture:
                md_hint = "" if inv["root_full_md"] else "（先执行 render_session_md 生成 root_full.md）"
                plan["steps"].append({"id": "fracture_report", "kind": "subagent",
                                      "why": "无断裂点报告：用 pypto-fracture-point-detector 生成"
                                             f"（整对话、不按 attempt）{md_hint}"})
            if rich and "dfx" in enabled_set and not inv["dfx_report_body"]:
                plan["steps"].append({"id": "dfx_report_body", "kind": "subagent",
                                      "why": "缺 dfx/report_body.md（或其中没有 '## 4.' 章）："
                                             "用 pypto-session-dfx-report 写 0/1/4 章"})
            if "dfx" in enabled_set and not inv["dfx_report"]:
                # assemble_report.py 需要正文（含 "## 4."）+ 四个渲染章节，缺任一时
                # 直接调用会退出 1，因此这里不排它（review R2-6）
                if inv["dfx_report_body"] and inv["dfx_sections"]:
                    plan["steps"].append(script_step(
                        "assemble_dfx", os.path.join(DFX_SCRIPTS, "assemble_report.py"), op_dir))
                else:
                    need = []
                    if not inv["dfx_report_body"]:
                        need.append("dfx/report_body.md（含 '## 4.'）")
                    if not inv["dfx_sections"]:
                        need.append("dfx/sections/{2_time,3_token,5_exec,6_data}.md（由 extract_dfx 产出）")
                    plan["notes"].append(
                        f"{op_name}: 缺 {'、'.join(need)}，跳过 assemble_dfx；"
                        f"DFX 报告链接显示为未提供，其余章节照常生成")
            need_opt = rich and "optimization" in enabled_set and not inv["ledger"]
            if need_opt:
                plan["steps"].append({"id": "optimization_ledger", "kind": "subagent",
                                      "why": "无优化台账：从会话轮次/工具输出提取轮次、来源、证据，写 全部轮次摘要.csv"})
            missing_metrics = (not inv["result"] or not inv["official_report"]
                               or not inv["cases"] or not inv["task_desc"])
            need_bench = rich and "metrics" in enabled_set and missing_metrics
            if need_bench:
                plan["steps"].append({"id": "benchmark_data", "kind": "subagent",
                                      "why": "缺 result.json/official_report/cases.csv/task_desc：从会话/工作区提取；"
                                             "取不到则用 --minimal-result 并标注未提供"})
            gen = [os.path.join(SCRIPTS, "generate_dashboard_data.py"), op_dir,
                   "--out", dash, "--modules", mod_arg]
            if inv.get("custom_dir"):
                gen += ["--custom", inv["custom_dir"]]
            plan["steps"].append(script_step("generate_dashboard", *gen))
            if "optimization" in enabled_set:
                attach = [os.path.join(SCRIPTS, "attach_opt_sources.py"), op_dir, dash]
                # 台账确实存在才显式传路径；传一个不存在的路径会把 attach 自己的
                # 多级回退查找截断（review R2-10）
                if inv.get("ledger_path"):
                    attach += ["--ledger", inv["ledger_path"]]
                if inv.get("custom_dir"):
                    attach += ["--custom", inv["custom_dir"]]
                src = args.source_root or inv["source_root"]
                if src:
                    attach += ["--source-root", src]
                plan["steps"].append(script_step("attach_sources", *attach))
            plan["steps"] += page_steps(project, dash)
            if not rich and plan["missing"]:
                plan["notes"].append(
                    f"{op_name}: fast 模式只用已有材料，不派 subagent；缺失项 "
                    f"({', '.join(plan['missing'])}) 在看板显示“未提供”。")

    if args.json:
        _log.info(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        _log.info(f"mode={plan['mode']} modules={enabled} source={mod_source} input={inp}")
        _log.info(f"project={project}")
        for op_dir, inv in (plan.get("inventories") or {}).items():
            _log.info(f"\nop_dir={op_dir} op_name={inv['op_name']} layout={inv.get('layout')}")
            _log.info("  existing=" + (", ".join(k for k, v in inv.items() if v is True) or "-"))
            _log.info("  missing=" + (", ".join(k for k, v in inv.items() if v is False) or "-"))
        _log.info("\nsteps:")
        for s in plan["steps"]:
            _log.info(f"  [{s['kind']:8s}] {s['id']}: {s.get('why') or s.get('cmd') or ''}")
        for n in plan["notes"]:
            _log.info("note: %s", n)
    return 0


if __name__ == "__main__":
    configure_logging(_log)
    sys.exit(main())
