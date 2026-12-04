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
"""Generate the multi-operator index page (index.html + data/index_data.json) for a
PyPTO benchmark dashboard project.

Scans <project_root>/operators/*/dashboard_data.json and aggregates a summary plus
per-operator cards. Data is served as <project_root>/data/index_data.json and the
index.html template is written as-is — it fetches the JSON (and the global report
markdown) at runtime. Nothing is embedded into the HTML.

Also writes the shared operator detail page <project_root>/operators/index.html
(see generate_operator_page.py): one shared HTML that loads a different operator's
dashboard_data.json via the ?op= query parameter.

Usage:
    python3 generate_index_page.py <project_root> [--template <index.html template>]
    python3 generate_index_page.py <project_root> --no-operator-page   # skip operators/index.html

Outputs:
    <project_root>/data/index_data.json
    <project_root>/index.html          (from template, no embedded data)
    <project_root>/operators/index.html (shared operator page, from dashboard template)
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_operator_page import inline_shared_renderer  # noqa: E402
from _logutil import configure_logging  # noqa: E402

_log = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0.0"


def read_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def sec_to_hm(s: float | None) -> str:
    if s is None:
        return ""
    s = float(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}h{int(m)}m{int(sec)}s"


def _report_link(label: str, url: str) -> dict:
    """Global report link (label + project-relative url). The markdown is fetched
    at runtime by the page — never embedded into the index data."""
    return {"label": label, "url": url}


def type1_from_fracture_md(op_dir_data: dict) -> int:
    """Best-effort count of Type-1 fracture points from per-op dashboard_data
    fracture_points (agg_class == 'Type-1') — fallback to total when unavailable.
    """
    t1 = 0
    for fp in (op_dir_data.get("task") or {}).get("fracture_points", []):
        ac = (fp.get("agg_class") or "").strip()
        if "Type-1" in ac:
            t1 += 1
    return t1


def build_operator(op_name: str, data: dict) -> dict:
    meta = data.get("meta", {})
    op = data.get("operator", {})
    perf = data.get("performance", {})
    task = data.get("task") or {}
    fps = task.get("fracture_points", [])
    fracture_total = len(fps)
    fracture_t1 = type1_from_fracture_md(data)
    by_agent = task.get("fracture_by_agent") or []
    fracture_main = sum(a.get("total", 0) for a in by_agent if a.get("agent_kind") == "main")
    if not by_agent:  # 旧数据没有归属字段：全部计入"未标注"
        fracture_main = sum(1 for fp in fps if fp.get("agent_kind") == "main")
    fracture_sub = sum(1 for fp in fps if fp.get("agent_kind") == "subagent")

    tok_py = meta.get("pypto_token_usage", {})
    tok_ve = meta.get("verifier_token_usage", {})
    # prefer per-meta token fields if the generator stored them; fallback to dfx totals
    pypto_tok = tok_py.get("total") if isinstance(tok_py, dict) else None
    verifier_tok = tok_ve.get("total") if isinstance(tok_ve, dict) else None

    if pypto_tok is None:
        pypto_tok = (task.get("tokens") or {}).get("total", 0)
    if verifier_tok is None:
        verifier_tok = 0

    enabled = (data.get("modules") or {}).get("enabled") or []

    def has(m):
        return (not enabled) or (m in enabled)
    return {
        "op_name": op_name,
        "modules": enabled,
        "metrics_enabled": has("metrics"),
        "conversation_enabled": has("conversation"),
        "fracture_enabled": has("fracture"),
        "optimization_enabled": has("optimization"),
        "dfx_enabled": has("dfx"),
        "case_id": meta.get("case_id", ""),
        "formula": op.get("formula", ""),
        "description": op.get("description", ""),
        "overall_status": meta.get("overall_status", ""),
        "pypto_status": meta.get("pypto_status", ""),
        "verifier_status": meta.get("verifier_status", ""),
        "session_status": meta.get("session_status", meta.get("pypto_status", "")),
        # 会话完成 != 评测通过：老数据没有 eval_status 时按同样口径回推（review #17）
        "eval_status": meta.get("eval_status") or (
            "passed" if meta.get("overall_status") == "success"
            else "failed" if str(meta.get("overall_status") or "").lower() in ("failed", "fail", "error")
            else "untested"),
        "pypto_duration_sec": meta.get("pypto_duration_sec"),
        "pypto_duration_human": meta.get("pypto_duration_human") or sec_to_hm(meta.get("pypto_duration_sec")),
        "verifier_duration_sec": meta.get("verifier_duration_sec"),
        "verifier_duration_human": meta.get("verifier_duration_human") or sec_to_hm(meta.get("verifier_duration_sec")),
        "started_at": meta.get("started_at", ""),
        "finished_at": meta.get("finished_at", ""),
        "tokens": {"pypto": pypto_tok, "verifier": verifier_tok, "total": (pypto_tok or 0) + (verifier_tok or 0)},
        "sessions": len(task.get("agents") or []),
        "nodes": len(task.get("nodes", [])),
        "exec_records": len(task.get("exec_records", [])),
        "fracture_points": {"total": fracture_total, "type1": fracture_t1,
                           "main": fracture_main, "subagent": fracture_sub,
                           "by_agent": by_agent,
                           "by_category": {c.get("category"): c.get("total", 0)
                                           for c in (task.get("fracture_by_category") or [])},
                           "by_domain": {d.get("domain"): d.get("total", 0)
                                         for d in (task.get("fracture_by_domain") or [])}},
        "perf": {
            "target_us": perf.get("target_us"),
            "target_platform": perf.get("target_platform"),
            "baseline_us": perf.get("baseline_us"),
            "final_us_min": perf.get("final_us_min"),
            "final_us_max": perf.get("final_us_max"),
            "final_us_avg": perf.get("final_us_avg", perf.get("final_us_min")),
            "final_desc": perf.get("final_desc", ""),
            "target_met": perf.get("target_met"),
            "gen_us": (perf.get("verifier") or {}).get("gen_us"),
            "base_us": (perf.get("verifier") or {}).get("base_us"),
            "ratio": (perf.get("verifier") or {}).get("ratio"),
            "speedup_x": perf.get("speedup_x"),
            "improvement_pct": perf.get("improvement_pct"),
            "adopted": len(perf.get("adopted_optims", [])),
            "failed": len(perf.get("failed_optims", [])),
            "bottlenecks": len(perf.get("bottlenecks", [])),
            "trend_points": len(perf.get("trend", [])),
             "tuned": bool(perf.get("trend")) or perf.get("baseline_us") is not None
             or perf.get("final_us_min") is not None,
        },
        "links": {
            "page": f"operators/index.html?op={op_name}",
            "data": f"operators/{op_name}/dashboard_data.json",
        },
    }


def build_index(project_root: str) -> dict:
    op_dirs = sorted(glob.glob(os.path.join(project_root, "operators", "*")))
    operators = []
    for d in op_dirs:
        if not os.path.isdir(d):
            continue
        data_path = os.path.join(d, "dashboard_data.json")
        data = read_json(data_path)
        if not data:
            continue
        op_name = data.get("meta", {}).get("op_name") or os.path.basename(d.rstrip("/"))
        operators.append(build_operator(op_name, data))

    # global report links (工程 reports/ 目录). The markdown is NOT embedded here —
    # the index page fetches each md at runtime when the link is clicked.
    global_links = []
    bench = os.path.join(project_root, "reports", "fracture-points", "benchmark_fracture_report.md")
    if os.path.isfile(bench):
        global_links.append(_report_link("断裂点综合报告（benchmark_fracture_report.md）",
                                        "reports/fracture-points/benchmark_fracture_report.md"))
    readme = os.path.join(project_root, "reports", "fracture-points", "README.md")
    if os.path.isfile(readme):
        global_links.append(_report_link("断裂点报告索引（README.md）",
                                         "reports/fracture-points/README.md"))

    total_pypto = sum((o["pypto_duration_sec"] or 0) for o in operators)
    total_py_tok = sum((o["tokens"]["pypto"] or 0) for o in operators)
    total_ve_tok = sum((o["tokens"]["verifier"] or 0) for o in operators)
    passed = sum(1 for o in operators if o["eval_status"] == "passed")
    failed = sum(1 for o in operators if o["eval_status"] == "failed")
    untested = len(operators) - passed - failed
    fp_total = sum(o["fracture_points"]["total"] for o in operators)
    fp_t1 = sum(o["fracture_points"]["type1"] for o in operators)
    fp_main = sum(o["fracture_points"].get("main", 0) for o in operators)
    fp_sub = sum(o["fracture_points"].get("subagent", 0) for o in operators)
    fp_fw = sum((o["fracture_points"].get("by_domain") or {}).get("框架", 0) for o in operators)
    fp_wf = sum((o["fracture_points"].get("by_domain") or {}).get("工作流", 0) for o in operators)
    fp_other = sum((o["fracture_points"].get("by_domain") or {}).get("其他", 0) for o in operators)
    fp_defect = sum((o["fracture_points"].get("by_category") or {}).get("缺陷", 0) for o in operators)
    fp_gap = sum((o["fracture_points"].get("by_category") or {}).get("缺失", 0) for o in operators)
    fp_anomaly = sum((o["fracture_points"].get("by_category") or {}).get("偶发", 0) for o in operators)

    summary = {
        "total": len(operators),
        "passed": passed,
        "failed": failed,
        "untested": untested,
        "total_pypto_sec": total_pypto,
        "total_pypto_human": sec_to_hm(total_pypto),
        "total_tokens": total_py_tok + total_ve_tok,
        "total_pypto_tokens": total_py_tok,
        "total_verifier_tokens": total_ve_tok,
        "total_sessions": sum(o["sessions"] for o in operators),
        "total_fracture_points": fp_total,
        "total_fracture_type1": fp_t1,
        "total_fracture_main": fp_main,
        "total_fracture_subagent": fp_sub,
        "total_fracture_framework": fp_fw,
        "total_fracture_workflow": fp_wf,
        "total_fracture_other": fp_other,
        "total_fracture_defect": fp_defect,
        "total_fracture_gap": fp_gap,
        "total_fracture_anomaly": fp_anomaly,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))
        ).strftime("%Y-%m-%d %H:%M:%S"),
        "summary": summary,
        "operators": operators,
        "global_links": global_links,
    }


def check_delivery_links(root: str) -> list:
    """交付校验：页面运行时会 fetch 的每个报告/知识卡/产物都必须真实存在（review R2-7）。

    断裂点清单由 find_fracture_reports() 统一发现（算子目录或报告根目录两种布局），
    但页面只认工程内的 `reports/...` 路径；漏了阶段 8 的复制就会出现"解析到了断裂点、
    点开报告却 404"。这里把 report_links、artifacts 与优化来源里的 kb_links /
    kb_shared / record_docs 全部核对一遍，返回缺失清单 [(op, rel_path)]。
    """
    missing = []
    for d in sorted(glob.glob(os.path.join(root, "operators", "*"))):
        data = read_json(os.path.join(d, "dashboard_data.json"))
        if not data:
            continue
        op = (data.get("meta") or {}).get("op_name") or os.path.basename(d)
        rels = []
        rl = data.get("report_links") or {}
        rels += [f"reports/fracture-points/{f}" for f in (rl.get("fracture") or [])]
        if rl.get("dfx"):
            rels.append(f"reports/dfx/{rl['dfx']}")
        rels += [a.get("rel_path") for a in (data.get("artifacts") or []) if a.get("rel_path")]
        perf = data.get("performance") or {}
        for key in ("adopted_optims", "failed_optims"):
            for row in (perf.get(key) or []):
                src = row.get("source") or {}
                for k in ("kb_links", "kb_shared", "record_docs"):
                    rels += [it.get("path") for it in (src.get(k) or []) if it.get("path")]
        for rel in rels:
            rel = str(rel).lstrip("./")
            if rel and not os.path.isfile(os.path.join(root, rel)):
                missing.append((op, rel))
    return missing


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate PyPTO dashboard index page (index.html + data/index_data.json).")
    ap.add_argument("project_root", help="dashboard project root (contains operators/*/dashboard_data.json)")
    ap.add_argument("--template", default=None, help="index.html template path (default <SKILL>/templates/index.html)")
    ap.add_argument("--strict-links", action="store_true",
                    help="页面引用的报告/知识卡/产物缺失时以非零码退出（交付校验）")
    ap.add_argument("--no-operator-page", action="store_true",
                    help="skip generating the shared operator detail pages "
                         "(operators/index.html, turns.html, context.html)")
    args = ap.parse_args()

    root = os.path.abspath(args.project_root)
    if not os.path.isdir(os.path.join(root, "operators")):
        _log.error(f"ERROR: no operators/ under {root}")
        return 1

    index = build_index(root)
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    data_out = os.path.join(root, "data", "index_data.json")
    with open(data_out, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    _log.info(f"[generate_index_page] wrote {data_out}")

    tpl = args.template or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "templates", "index.html")
    if not os.path.isfile(tpl):
        _log.error(f"ERROR: template not found: {tpl}")
        return 1
    out_html = os.path.join(root, "index.html")
    with open(tpl, "r", encoding="utf-8") as _tf:
        _tpl_text = _tf.read()
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(inline_shared_renderer(_tpl_text))
    _log.info(f"[generate_index_page] wrote {out_html} "
              f"({os.path.getsize(out_html)} bytes, no embedded data)")

    # The directory page links to operators/index.html?op=<op>; generating the
    # index alone used to leave those links dead (review #25). Build the detail
    # pages by default, and only skip them on an explicit --no-operator-page.
    if not args.no_operator_page:
        from generate_operator_page import build_operator_pages
        tpl_op = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "templates", "dashboard.html")
        pages = build_operator_pages(root, tpl_op if os.path.isfile(tpl_op) else None)
        _log.info(f"[generate_index_page] wrote {len(pages)} operator page(s)")
    missing = [o["links"]["page"].split("?")[0] for o in index["operators"]
               if not os.path.isfile(os.path.join(root, o["links"]["page"].split("?")[0]))]
    if missing:
        _log.warning(f"WARNING: 首页链接指向缺失的详情页: {sorted(set(missing))} "
                     f"（去掉 --no-operator-page 或先运行 generate_operator_page.py）")

    missing = check_delivery_links(root)
    if missing:
        shown = ", ".join(f"{op}:{rel}" for op, rel in missing[:8])
        _log.warning(f"WARNING: {len(missing)} 个页面引用的文件在工程内缺失（阶段 8 报告收敛未复制？）: "
                     f"{shown}{' …' if len(missing) > 8 else ''}")
        if args.strict_links:
            return 1

    _log.info(f"[generate_index_page] operators={len(index['operators'])} "
              f"passed={index['summary']['passed']} failed={index['summary']['failed']} "
              f"untested={index['summary'].get('untested', 0)} "
              f"fracture={index['summary']['total_fracture_points']}")
    return 0


if __name__ == "__main__":
    configure_logging(_log)
    sys.exit(main())
