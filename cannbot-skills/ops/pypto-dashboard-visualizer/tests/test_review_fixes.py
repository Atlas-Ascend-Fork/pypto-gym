#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression tests for the PR #928 review fixes (data layer).

Each test reproduces the exact scenario from the review comment:
  #6  multi-output accuracy -> case-level verdict, tri-state
  #7  multi-operator official report -> match the right operator entry
  #8  "≥N× baseline" target -> baseline / N (not baseline * N)
  #9  aggregate speedup over paired cases only + coverage
  #10 multi-case detection without an official report -> no synthetic trend
  #11 per-round reports found via operator-relative paths (any CWD)
  #16 subagent_NN resolved inside its own attempt
  #17 conversation-only import is "未评测", not a benchmark failure
  #18 missing token total is derived from the parts
"""
import importlib.util
import logging
import json
import os
import shutil
import re
import subprocess
import sys
import tempfile

from _testutil import read_json as _read_json, read_text as _read_text

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.abspath(os.path.join(HERE, ".."))
SPEC = importlib.util.spec_from_file_location(
    "gdd", os.path.join(SKILL, "scripts", "generate_dashboard_data.py"))
gdd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gdd)

GEN = os.path.join(SKILL, "scripts", "generate_dashboard_data.py")
INDEX = os.path.join(SKILL, "scripts", "generate_index_page.py")


_log = logging.getLogger(__name__)



def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f, ensure_ascii=False)


def official_report(path, operators, overall=None, ts="2026-01-02T03:04:05"):
    doc = {"eval_code": os.path.basename(path).replace(".json", ""),
           "timestamp": ts, "operators": operators}
    if overall is not None:
        doc["overall_score"] = overall
    write(path, doc)


def case(cid, elapsed, base, acc=None, speedup=None):
    c = {"case_id": cid, "elapsed_us": elapsed, "baseline_perf_us": base,
         "status": "success", "speedup": speedup, "perf_score": None}
    if acc is not None:
        c["accuracy"] = acc
    return c


# --------------------------------------------------------------------------- #
# #6 + #7 accuracy verdict and operator matching
# --------------------------------------------------------------------------- #
def test_accuracy_and_operator_match():
    d = tempfile.mkdtemp(prefix="rv67_")
    try:
        ops = [
            {"operator": "OpA", "rel_path": "level4/opa", "score": 10.0,
             "cases": [case("level4_opa_1", 17.0, 20.0, {"passed": True})]},
            {"operator": "OpB", "rel_path": "level4/opb", "score": 42.0,
             "cases": [
                 # case-level FAIL, first output passed -> must be FAIL (#6)
                 case("level4_opb_1", 88.0, 90.0,
                      {"passed": False,
                       "output_results": [{"passed": True}, {"passed": False}]}),
                 # all outputs pass, no case-level flag -> PASS
                 case("level4_opb_2", 40.0, 50.0,
                      {"output_results": [{"passed": True}, {"passed": True}]}),
                 # no accuracy record at all -> 未评测 (never counted as failed)
                 case("level4_opb_3", 30.0, 30.0, None),
             ]},
        ]
        official_report(os.path.join(d, "official_report", "cann_final_eval_x.json"),
                        ops, overall=52.0)
        write(os.path.join(d, "result.json"), {"op_name": "OpB"})
        out = os.path.join(d, "dash.json")
        gdd.generate(d, out, modules="metrics")
        p = _read_json(out)
        acc = p["accuracy"]
        assert acc["available"], acc
        by_id = {c["case_id"]: c["passed"] for c in acc["cases"]}
        assert by_id == {"1": False, "2": True, "3": None}, by_id
        assert acc["summary"] == {"total": 3, "passed": 1, "failed": 1, "untested": 1}, acc["summary"]
        # #7: OpB's own numbers, not OpA's 17us
        cases = {c["case_id"]: c for c in p["performance"]["cases"]}
        assert cases["1"]["cand_us"] == 88.0, cases["1"]
        assert cases["1"]["accuracy_passed"] is False
        assert cases["3"]["accuracy_passed"] is None
        assert p["performance"]["case_summary"]["accuracy_untested"] == 1
        _log.info("ALL PASS: #6 case-level accuracy + #7 operator match")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_ambiguous_operator_report_warns():
    d = tempfile.mkdtemp(prefix="rv7b_")
    try:
        ops = [{"operator": "OpA", "cases": [case("a_1", 1.0, 2.0)]},
               {"operator": "OpB", "cases": [case("b_1", 3.0, 4.0)]}]
        official_report(os.path.join(d, "official_report", "cann_final_eval_x.json"), ops)
        write(os.path.join(d, "result.json"), {"op_name": "OpUnknown"})
        out = os.path.join(d, "dash.json")
        gdd.generate(d, out, modules="metrics")
        p = _read_json(out)
        assert p["performance"]["cases"] == [], p["performance"]["cases"]
        assert any("多个算子" in w for w in p["meta"]["warnings"]), p["meta"]["warnings"]
        _log.info("ALL PASS: #7 ambiguous multi-operator report warns instead of guessing")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #8 target speedup direction
# --------------------------------------------------------------------------- #
def test_target_speedup_direction():
    d = tempfile.mkdtemp(prefix="rv8_")
    try:
        write(os.path.join(d, "result.json"),
              {"op_name": "T", "perf_target_speedup": 2, "perf_target_source": "prompt"})
        write(os.path.join(d, "dfx", "report_body.md"),
              "## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
              "- **实际达成**: 官方基线 100.0us → 最终交付 60.0us\n")
        out = os.path.join(d, "dash.json")
        gdd.generate(d, out, modules="metrics")
        tgt = _read_json(out)["performance"]["target"]
        assert tgt["kind"] == "relative" and tgt["ratio"] == 2, tgt
        assert tgt["value_us"] == 50.0, tgt
        _log.info("ALL PASS: #8 target = baseline / ratio (100us @2x -> 50us)")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #9 aggregate speedup pairing
# --------------------------------------------------------------------------- #
def test_aggregate_speedup_pairs():
    rows = [
        {"base_us": 100.0, "cand_us": 50.0, "speedup": 2.0, "hap": None,
         "target_met": True, "measured": True, "accuracy_passed": True},
        {"base_us": 900.0, "cand_us": None, "speedup": None, "hap": None,
         "target_met": False, "measured": False, "accuracy_passed": None},
    ]
    s = gdd.summarize_perf_cases(rows)
    assert s["aggregate_speedup"] == 2.0, s
    assert s["paired"] == 1 and s["unpaired"] == 1 and s["coverage"] == "1/2", s
    assert s["baseline_sum"] == 100.0 and s["cand_sum"] == 50.0, s
    assert s["met"] == 1 and s["not_met"] == 0 and s["unmeasured"] == 1, s
    assert s["accuracy_untested"] == 1, s
    empty = gdd.summarize_perf_cases([])
    assert empty["aggregate_speedup"] is None and empty["coverage"] == "0/0", empty
    _log.info("ALL PASS: #9 aggregate speedup uses the same paired cases + coverage")


# --------------------------------------------------------------------------- #
# #10 multi-case without an official report -> no synthetic latency trend
# --------------------------------------------------------------------------- #
def test_no_synthetic_trend_for_multi_case():
    d = tempfile.mkdtemp(prefix="rv10_")
    try:
        write(os.path.join(d, "result.json"), {"op_name": "M"})
        write(os.path.join(d, "cases.csv"),
              "case_id,shape,dtype\n1,\"(8,8)\",float16\n2,\"(16,16)\",float16\n")
        write(os.path.join(d, "dfx", "report_body.md"),
              "## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
              "- **实际达成**: 官方基线 100.0us → 最终交付 80.0us\n")
        out = os.path.join(d, "dash.json")
        gdd.generate(d, out, modules="metrics")
        p = _read_json(out)["performance"]
        assert p["case_count"] == 2 and p["case_count_source"] == "cases.csv", p
        assert p["trend"] == [], p["trend"]
        assert p["trends"] == [], p["trends"]
        assert p["trend_metric"] == "" and p["trend_synthetic"] is False, p

        # single case keeps the two-point fallback
        write(os.path.join(d, "cases.csv"), "case_id,shape,dtype\n1,\"(8,8)\",float16\n")
        gdd.generate(d, out, modules="metrics")
        p1 = _read_json(out)["performance"]
        assert p1["case_count"] == 1, p1
        assert [t["value"] for t in p1["trend"]] == [100.0, 80.0], p1["trend"]
        assert p1["trend_synthetic"] is True
        _log.info("ALL PASS: #10 multi-case never fakes a latency trend, single case still may")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #11 per-round reports via operator-relative paths, from any CWD
# --------------------------------------------------------------------------- #
def test_round_reports_relative_paths():
    d = tempfile.mkdtemp(prefix="rv11_")
    try:
        rep = os.path.join(d, "official_report")
        for i, (ts, score, el) in enumerate([
                ("2026-01-01T00:00:00", 30.0, [10.0, 20.0]),
                ("2026-01-01T01:00:00", 40.0, [8.0, 12.0]),
                ("2026-01-01T02:00:00", 50.0, [5.0, 5.0])], 1):
            official_report(os.path.join(rep, f"cann_final_eval_2026010{i}_000000.json"),
                            [{"operator": "R", "rel_path": "level4/r", "score": score,
                              "avg_speedup": 0.5 * i,
                              "cases": [case(f"r_{j+1}", e, 20.0) for j, e in enumerate(el)]}],
                            overall=score, ts=ts)
        write(os.path.join(d, "result.json"),
              {"op_name": "R",
               "official_report": "official_report/cann_final_eval_20260103_000000.json"})
        # run from an unrelated CWD: the relative path must still resolve
        prev = os.getcwd()
        os.chdir(tempfile.gettempdir())
        try:
            rounds = gdd.official_round_reports(d, _read_json(os.path.join(d, "result.json")))
        finally:
            os.chdir(prev)
        assert len(rounds) == 3, [r["eval_code"] for r in rounds]
        out = os.path.join(d, "dash.json")
        gdd.generate(d, out, modules="metrics")
        p = _read_json(out)["performance"]
        lat = [s for s in p["trends"] if s["key"] == "latency"]
        assert lat and len(lat[0]["points"]) == 3, p["trends"]
        assert [x["value"] for x in lat[0]["points"]] == [15.0, 10.0, 5.0], lat[0]["points"]
        assert lat[0]["source"] == "official_reports" and lat[0]["synthetic"] is False
        _log.info("ALL PASS: #11 round reports resolved relative to the operator dir")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #12 full mode degrades instead of exiting when the session export is missing
# --------------------------------------------------------------------------- #
def test_full_mode_degrades_without_sessions():
    d = tempfile.mkdtemp(prefix="rv12_")
    try:
        write(os.path.join(d, "result.json"), {"op_name": "D", "overall_status": "success"})
        write(os.path.join(d, "cases.csv"), "case_id,shape,dtype\n1,\"(8,8)\",float16\n")
        write(os.path.join(d, "dfx", "report_body.md"),
              "## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
              "- **实际达成**: 官方基线 100.0us → 最终交付 80.0us\n")
        write(os.path.join(d, "dfx", "D_dfx_report.md"), "# DFX\n")
        out = os.path.join(d, "dash.json")
        # default (full) must NOT exit 1 any more
        r = subprocess.run([sys.executable, GEN, d, "--out", out], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        p = _read_json(out)
        assert p["meta"]["conversation_available"] is False, p["meta"]
        assert any("dfx_data.json" in w for w in p["meta"]["warnings"]), p["meta"]["warnings"]
        # metrics/reports survive
        assert p["performance"]["baseline_us"] == 100.0, p["performance"]
        assert p["operator"]["name"] == "D"
        assert p["task"]["agents"] == [] and p["task"]["turns"] == []
        _log.info("ALL PASS: #12 full mode degrades to 未提供 instead of exiting")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #14 fracture reports are found in BOTH layouts, per operator only
# --------------------------------------------------------------------------- #
def test_fracture_report_locations():
    d = tempfile.mkdtemp(prefix="rv14_")
    try:
        root = os.path.join(d, "report")
        op = os.path.join(root, "pto_case", "OpF")
        os.makedirs(op)
        shared = os.path.join(root, "fracture-points")
        os.makedirs(shared)
        fp_md = ("## 6. 实体级断裂点详情\n\n### 6.1 [FP-01] C1-环境\n\n"
                 "- **类型**: C1-环境\n- **优先级**: 高\n- **发生时间**: 2026-01-01 10:00 CST\n"
                 "- **归属 agent**: 主 agent\n\n#### 类别（分档）\n\n缺陷\n")
        write(os.path.join(shared, "level4_OpF_fracture.md"), fp_md)
        write(os.path.join(shared, "level4_OpOther_fracture.md"), fp_md)
        write(os.path.join(shared, "benchmark_fracture_report.md"), fp_md)
        write(os.path.join(shared, "README.md"), fp_md)
        found = [os.path.basename(x) for x in gdd.find_fracture_reports(op, "OpF")]
        assert found == ["level4_OpF_fracture.md"], found
        pts = gdd.collect_fracture_points(op, "OpF")["whole"]
        assert len(pts) == 1 and pts[0]["category"] == "缺陷", pts
        # the operator's own directory still works (detector default layout)
        os.makedirs(os.path.join(op, "fracture-points"))
        write(os.path.join(op, "fracture-points", "level4_OpF_fracture.md"), fp_md)
        found2 = [os.path.basename(x) for x in gdd.find_fracture_reports(op, "OpF")]
        assert found2 == ["level4_OpF_fracture.md"], found2   # de-duplicated by realpath
        _log.info("ALL PASS: #14 fracture reports discovered in both layouts, per operator")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #15 the official detector template must round-trip through the parser
# --------------------------------------------------------------------------- #
def test_official_fracture_template_roundtrip():
    tpl_path = os.path.join(SKILL, "..", "pypto-fracture-point-detector",
                            "templates", "report-template.md")
    tpl_path = os.path.normpath(tpl_path)
    if not os.path.isfile(tpl_path):
        _log.info("SKIP: detector template not available")
        return
    tpl = _read_text(tpl_path, encoding="utf-8")
    values = {
        "fp_id": "FP-01", "type_code": "C1", "type_name": "环境缺陷",
        "priority": "高", "title": "编译阶段缺少头文件", "domain": "框架",
        "category": "框架 / 缺陷", "occurrence_time": "2026-01-01 10:00 CST",
        "stage": "S2", "resolution_duration": "30min", "confidence": "高",
        "owning_agent": "主 agent", "owning_agent_reason": "首个信号在主会话",
        "aggregate_type": "Type-1", "aggregate_reason": "直接阻断",
        "description": "编译失败，缺少 header。",
        "minimal_repro": "bash custom/OpF/_debug/repro.sh",
        "issue_advice": "Bug Report: https://gitcode.com/cann/pypto-gym/issues/1",
        "suggestion": "补齐头文件依赖", "entity": "编译", "issue_badge": "Bug Report",
        "trigger_locator": "main#010", "trigger_quote": "报错", "keyword": "No such file",
        "root_cause_behavior": "缺少 include 路径", "behavior_locator": "main#011",
        "behavior_quote": "编译中断", "verify_locator": "main#012",
        "verify_method": "重跑编译", "verify_result": "复现", "artifact_path": "build/log.txt",
        "artifact_evidence": "含错误行",
    }
    filled = re.sub(r"\{(\w+)\}", lambda m: values.get(m.group(1), "x"), tpl)
    d = tempfile.mkdtemp(prefix="rv15_")
    try:
        path = os.path.join(d, "level4_OpT_fracture.md")
        write(path, filled)
        pts = gdd.parse_fracture_md(path)
        assert pts, "template produced no fracture points"
        p0 = pts[0]
        assert p0["id"] == "FP-01", p0["id"]
        assert p0["category"] == "缺陷", p0
        assert p0["domain"] == "框架", p0
        assert p0["minimal_repro"] == "bash custom/OpF/_debug/repro.sh", p0["minimal_repro"]
        assert p0["issue_advice"].startswith("Bug Report:"), p0["issue_advice"]
        assert not p0["minimal_repro"].startswith("<!--")
        assert "<!--" not in p0["issue_advice"]
        # a multi-line writing-instruction comment must not become a field value
        assert gdd.heading_field_key("类别（分档）") == "类别"
        assert gdd.heading_field_key("归属 agent（可选）") == "归属 agent"
        _log.info("ALL PASS: #15 official template round-trips (类别/最小复现/Issue 建议)")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #25 the index generator must not leave dead links to the detail pages
# --------------------------------------------------------------------------- #
def test_index_page_builds_operator_pages():
    d = tempfile.mkdtemp(prefix="rv25_")
    try:
        op = os.path.join(d, "op")
        write(os.path.join(op, "result.json"), {"op_name": "OpQ", "overall_status": "success"})
        write(os.path.join(op, "dfx", "report_body.md"),
              "## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
              "- **实际达成**: 官方基线 100.0us → 最终交付 80.0us\n")
        proj = os.path.join(d, "proj")
        dash = os.path.join(proj, "operators", "OpQ", "dashboard_data.json")
        subprocess.check_call([sys.executable, GEN, op, "--out", dash, "--modules", "fast"])
        # index generator alone must produce a clickable detail page
        r = subprocess.run([sys.executable, INDEX, proj], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "WARNING" not in r.stderr, r.stderr
        assert os.path.isfile(os.path.join(proj, "index.html"))
        assert os.path.isfile(os.path.join(proj, "operators", "index.html"))
        idx = _read_json(os.path.join(proj, "data", "index_data.json"))
        assert idx["summary"]["total"] == 1 and idx["summary"]["passed"] == 1, idx["summary"]
        page = idx["operators"][0]["links"]["page"]
        assert page == "operators/index.html?op=OpQ", page
        assert os.path.isfile(os.path.join(proj, page.split("?")[0]))
        # --no-operator-page really skips it (and warns about the dead link)
        os.remove(os.path.join(proj, "operators", "index.html"))
        r2 = subprocess.run([sys.executable, INDEX, proj, "--no-operator-page"],
                            capture_output=True, text=True)
        assert r2.returncode == 0, r2.stderr
        assert not os.path.isfile(os.path.join(proj, "operators", "index.html"))
        assert "WARNING" in r2.stderr, r2.stderr
        _log.info("ALL PASS: #25 index generator builds the detail pages by default")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #16 subagent numbering is attempt-scoped
# --------------------------------------------------------------------------- #
def test_subagent_ids_are_attempt_scoped():
    agents = [
        {"id": "ses_root1", "attempt": "attempt_01", "order": 0, "is_subagent": False,
         "type": "root", "start_ms": 0, "end_ms": 100},
        {"id": "ses_A", "attempt": "attempt_01", "order": 1, "is_subagent": True,
         "type": "explore", "start_ms": 10, "end_ms": 50},
        {"id": "ses_root2", "attempt": "attempt_02", "order": 0, "is_subagent": False,
         "type": "root", "start_ms": 200, "end_ms": 300},
        {"id": "ses_B", "attempt": "attempt_02", "order": 1, "is_subagent": True,
         "type": "coder", "start_ms": 210, "end_ms": 250},
    ]
    fps = [
        {"id": "FP-01", "attempt": "attempt_01", "agent_source": "report",
         "agent_id": "subagent_01", "agent": "subagent_01", "agent_kind": "subagent"},
        {"id": "FP-02", "attempt": "attempt_02", "agent_source": "report",
         "agent_id": "subagent_01", "agent": "subagent_01", "agent_kind": "subagent"},
        # whole-conversation report: no attempt -> ambiguous, must be flagged
        {"id": "FP-03", "attempt": None, "agent_source": "report",
         "agent_id": "subagent_01", "agent": "subagent_01", "agent_kind": "subagent"},
        # a real session id in the report is used directly
        {"id": "FP-04", "attempt": None, "agent_source": "report",
         "agent_id": "ses_B", "agent": "ses_B", "agent_kind": "subagent"},
        # a declared number that matches no session at all -> 未匹配 (not a guess)
        {"id": "FP-06", "attempt": "attempt_01", "agent_source": "report",
         "agent_id": "subagent_09", "agent": "subagent_09", "agent_kind": "subagent"},
        {"id": "FP-05", "attempt": "attempt_01", "agent_source": "report",
         "agent_id": "main", "agent": "主 agent", "agent_kind": "main"},
    ]
    gdd.attach_fp_agents(agents, fps)
    assert fps[0]["agent_id"] == "ses_A", fps[0]
    assert fps[1]["agent_id"] == "ses_B", fps[1]
    assert fps[2]["agent_confidence"] == "待确认", fps[2]
    assert sorted(fps[2]["agent_candidates"]) == ["ses_A", "ses_B"], fps[2]
    assert fps[3]["agent_id"] == "ses_B", fps[3]
    f5 = [f for f in fps if f["id"] == "FP-05"][0]
    assert f5["agent_id"] == "ses_root1" and f5["agent_kind"] == "main", f5
    f6 = [f for f in fps if f["id"] == "FP-06"][0]
    assert f6["agent_confidence"] == "未匹配" and f6["agent_candidates"] == [], f6
    assert f6["agent_id"] == "subagent_09", f6
    _log.info("ALL PASS: #16 subagent_NN resolved per attempt, ambiguity flagged")


# --------------------------------------------------------------------------- #
# #17 conversation-only op is 未评测, not a failure
# --------------------------------------------------------------------------- #
def test_untested_not_failed():
    d = tempfile.mkdtemp(prefix="rv17_")
    try:
        proj = os.path.join(d, "proj")
        op = os.path.join(proj, "operators", "Conv")
        write(os.path.join(op, "dashboard_data.json"), {
            "schema_version": "1.0.0", "generated_at": "2026-01-01 00:00:00",
            "meta": {"op_name": "Conv", "overall_status": "completed",
                     "pypto_status": "completed", "verifier_status": "",
                     "eval_status": gdd.eval_status_of(
                         {"overall_status": "completed", "verifier_status": ""}),
                     "conversation_available": True, "warnings": []},
            "operator": {"name": "Conv", "totals": {"wall_sec": 1, "tokens": {"total": 1}}},
            "performance": {"target_us": None, "baseline_us": None, "final_us_min": None,
                            "final_us_max": None, "target_met": False, "trend": [],
                            "adopted_optims": [], "failed_optims": [], "bottlenecks": []},
            "task": {"id": "t", "sessions": 0, "wall_sec": 0, "tokens": gdd.tk0(),
                     "stages": [], "nodes": [], "exec_records": [], "fracture_points": [],
                     "tool_calls": {"total": 0, "error": 0}, "turns": [], "agent_turns": {},
                     "agents": [], "bridges": []},
            "accuracy": {"available": False, "cases": [], "summary": {}},
            "phase_split": {"available": False},
            "session_stats": {"total": {}, "per_attempt": {}},
            "report_links": {"fracture": [], "dfx": ""},
            "modules": {"enabled": ["overview", "metrics"], "preset": "fast"},
        })
        assert gdd.eval_status_of({"overall_status": "completed"}) == "untested"
        assert gdd.eval_status_of({"overall_status": "success"}) == "passed"
        assert gdd.eval_status_of({"verifier_status": "failed"}) == "failed"
        r = subprocess.run([sys.executable, INDEX, proj], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        idx = _read_json(os.path.join(proj, "data", "index_data.json"))
        s = idx["summary"]
        assert (s["passed"], s["failed"], s["untested"]) == (0, 0, 1), s
        assert idx["operators"][0]["eval_status"] == "untested"
        _log.info("ALL PASS: #17 conversation-only op counts as 未评测")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #18 token total derived from parts
# --------------------------------------------------------------------------- #
def test_token_total_derived():
    t = gdd.token_key({"input": 10, "output": 3, "reasoning": 1,
                       "cache": {"read": 2, "write": 1}})
    assert t["total"] == 17 and t["total_source"] == "derived", t
    assert t["cache_read"] == 2 and t["cache_write"] == 1, t
    provided = gdd.token_key({"total": 99, "input": 1})
    assert provided["total"] == 99 and provided["total_source"] == "provided", provided
    none = gdd.token_key({})
    assert none["total"] == 0 and none["total_source"] == "none", none
    assert set(gdd.tk0()) <= set(t), (gdd.tk0(), t)
    _log.info("ALL PASS: #18 missing token total derived from parts (17)")


# --------------------------------------------------------------------------- #
# #22 Issue gate: 待观察 / 可提单 / 已提单, reference links stay references
# --------------------------------------------------------------------------- #
def test_issue_tri_state():
    ref = "暂不可提单，参考项目文档 https://gitcode.com/cann/pypto-gym/blob/master/README.md"
    r = gdd.parse_issue(ref, category="偶发")
    assert r["issue_state"] == "待观察" and r["issue_ready"] is False, r
    assert r["issue_link"] == "" and r["reference_link"].startswith("https://"), r

    r2 = gdd.parse_issue("不提单（模型能力限制）", category="偶发")
    assert r2["issue_state"] == "不提单" and r2["issue_ready"] is False, r2

    # review R2-14 / issue #328：缺失类不给正式提单资格，但保留需求文案与类型标签
    r3 = gdd.parse_issue("可提单（Requirement）：补充 x 的取值说明", category="缺失")
    assert r3["issue_state"] == "待观察" and r3["issue_ready"] is False, r3
    assert r3["issue_kind"] == "Requirement", r3
    assert r3["issue_link"] == "" and r3["reference_link"] == "", r3

    # a defect needs a minimal repro before it is 可提单
    r4 = gdd.parse_issue("已确认，可提单", category="缺陷", has_repro=False)
    assert r4["issue_state"] == "待观察" and r4["issue_ready"] is False, r4
    r5 = gdd.parse_issue("已确认，可提单", category="缺陷", has_repro=True)
    assert r5["issue_state"] == "可提单" and r5["issue_ready"] is True, r5

    # only a formal tracker URL becomes an Issue link
    r6 = gdd.parse_issue("已提单 https://gitcode.com/cann/pypto-gym/issues/123",
                         category="缺陷", has_repro=True)
    assert r6["issue_state"] == "已提单" and r6["issue_link"].endswith("/issues/123"), r6
    assert r6["reference_link"] == "", r6
    r7 = gdd.parse_issue("Bug Report: https://example.com/blog/post-7", category="缺陷",
                         has_repro=True)
    assert r7["issue_state"] == "可提单" and r7["issue_link"] == "", r7
    assert r7["reference_link"].startswith("https://example.com"), r7
    assert gdd.parse_issue("", category="缺陷")["issue_state"] == "未提供"

    # end-to-end through the report parser: 偶发 + 普通文档链接 must not be an Issue
    d = tempfile.mkdtemp(prefix="rv22_")
    try:
        path = os.path.join(d, "level4_OpI_fracture.md")
        write(path, "## 6. 实体级断裂点详情\n\n### 6.1 [FP-01] C3-偶发\n\n"
                    "- **类型**: C3-偶发\n- **优先级**: 中\n- **归属 agent**: 主 agent\n\n"
                    "#### 类别（分档）\n\n偶发\n\n"
                    "#### 最小复现\n\n未取得，卡在偶发\n\n"
                    "#### Issue 建议\n\n暂不可提单，参考项目文档 https://gitcode.com/cann/x/blob/m/README.md\n")
        fp = gdd.parse_fracture_md(path)[0]
        assert fp["category"] == "偶发", fp["category"]
        assert fp["issue_state"] == "待观察" and fp["issue_ready"] is False, fp
        assert fp["issue_link"] == "" and fp["reference_link"], fp
        _log.info("ALL PASS: #22 issue gate is tri-state, reference links stay references")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# #24 phase boundary = when the official RESULT came back, not when it was asked
# --------------------------------------------------------------------------- #
def test_phase_boundary_uses_result_time():
    d = tempfile.mkdtemp(prefix="rv24_")
    try:
        sess = os.path.join(d, "pypto_sessions", "attempt_01")
        result_text = json.dumps({"overall_score": 42.0,
                                  "operators": [{"cases": [{"elapsed_us": 10.0}]}]})
        root = {
            "info": {"id": "ses_root"},
            "messages": [
                # a user prompt that merely mentions the field must NOT count
                {"info": {"id": "m1", "role": "user",
                          "time": {"created": 1000, "completed": 1100}},
                 "parts": [{"type": "text", "text": "请记录 overall_score 指标"}]},
                # an assistant message quoting the field without a payload must NOT count
                {"info": {"id": "m2", "role": "assistant",
                          "time": {"created": 2000, "completed": 2100}},
                 "parts": [{"type": "text", "text": "我会读取 overall_score"}]},
            ],
            "children": [
                {"info": {"id": "ses_sub", "parent_id": "ses_root"},
                 "messages": [
                     {"info": {"id": "m3", "role": "assistant",
                               "time": {"created": 5000, "completed": 9000}},
                      "parts": [{"type": "tool", "tool": "bash",
                                 "state": {"status": "completed",
                                           "time": {"start": 5000, "end": 8000},
                                           "output": result_text}}]},
                 ]},
            ],
        }
        write(os.path.join(sess, "root_full.json"), root)
        assert gdd.looks_like_official_result(result_text) is True
        assert gdd.looks_like_official_result("请记录 overall_score 指标") is False
        got = gdd.detect_impl_phase_end_ms(d, {})
        assert got == 8000, got          # tool end, not the prompt at 1000
        # explicit override still wins
        assert gdd.detect_impl_phase_end_ms(d, {"impl_phase_end": "2026-01-01 00:00"}) is not None
        # no result anywhere -> unknown
        os.remove(os.path.join(sess, "root_full.json"))
        write(os.path.join(sess, "root_full.json"),
              {"info": {"id": "r"}, "messages": [
                  {"info": {"id": "m", "role": "user", "time": {"created": 10, "completed": 11}},
                   "parts": [{"type": "text", "text": "记录 overall_score"}]}]})
        assert gdd.detect_impl_phase_end_ms(d, {}) is None
        _log.info("ALL PASS: #24 phase boundary uses the official result time")
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    test_accuracy_and_operator_match()
    test_ambiguous_operator_report_warns()
    test_target_speedup_direction()
    test_aggregate_speedup_pairs()
    test_no_synthetic_trend_for_multi_case()
    test_round_reports_relative_paths()
    test_full_mode_degrades_without_sessions()
    test_fracture_report_locations()
    test_official_fracture_template_roundtrip()
    test_index_page_builds_operator_pages()
    test_subagent_ids_are_attempt_scoped()
    test_untested_not_failed()
    test_token_total_derived()
    test_issue_tri_state()
    test_phase_boundary_uses_result_time()
    _log.info("ALL PASS: review fixes (data layer) OK")
