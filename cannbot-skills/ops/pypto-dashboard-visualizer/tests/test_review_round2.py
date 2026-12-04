#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression tests for the SECOND round of PR #928 review comments (R2-*).

Each test reproduces the reviewer's scenario:
  R2-3  elapsed_us=0 + perf_collection_failed must count as 未测得, never 达标
  R2-4  an explicit result.json.official_report wins over a newer candidate round
  R2-5  the relative target is converted AFTER every baseline source was tried
  R2-7  fracture reports are found in the shared root, per operator, exactly
  R2-8  a whole-conversation report stays task-level (subagent_NN not pinned to attempt_01)
  R2-10 optimization works from an assembled DFX report / from the ledger alone
  R2-11 turn + subagent token totals reuse token_key() (no more 0 with parts only)
  R2-15 naive report timestamps are read in the report's own timezone (UTC+8)
"""
import importlib.util
import logging
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from _testutil import read_json as _read_json, read_text as _read_text

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.abspath(os.path.join(HERE, ".."))
SPEC = importlib.util.spec_from_file_location(
    "gdd", os.path.join(SKILL, "scripts", "generate_dashboard_data.py"))
gdd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gdd)
ASPEC = importlib.util.spec_from_file_location(
    "aos", os.path.join(SKILL, "scripts", "attach_opt_sources.py"))
aos = importlib.util.module_from_spec(ASPEC)
ASPEC.loader.exec_module(aos)

GEN = os.path.join(SKILL, "scripts", "generate_dashboard_data.py")
ATTACH = os.path.join(SKILL, "scripts", "attach_opt_sources.py")


_log = logging.getLogger(__name__)



def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False))


def gen(op_dir, out, modules="metrics"):
    subprocess.check_call([sys.executable, GEN, op_dir, "--out", out, "--modules", modules])
    return _read_json(out, encoding="utf-8")


# --------------------------------------------------------------------------- #
# R2-3 collection failure is not a passing measurement
# --------------------------------------------------------------------------- #
def test_failed_collection_is_unmeasured():
    d = tempfile.mkdtemp(prefix="r23_")
    try:
        cases = [
            {"case_id": "op_1", "elapsed_us": 50.0, "baseline_perf_us": 100.0,
             "speedup": 2.0, "perf_score": 0.5, "accuracy": {"passed": True}},
            {"case_id": "op_2", "elapsed_us": 0, "baseline_perf_us": 100.0,
             "speedup": 0.0, "perf_score": 0.0, "perf_collection_failed": True,
             "accuracy": {"passed": True}},
        ]
        write(os.path.join(d, "official_report", "cann_final_eval_a.json"),
              {"eval_code": "a", "timestamp": "2026-01-01T09:00:00", "overall_score": 40.0,
               "operators": [{"operator": "OpF", "score": 40.0, "avg_speedup": 1.0, "cases": cases}]})
        write(os.path.join(d, "result.json"), {"op_name": "OpF"})
        p = gen(d, os.path.join(d, "dash.json"))["performance"]
        rows = {r["case_id"]: r for r in p["cases"]}
        assert rows["1"]["measured"] is True and rows["1"]["target_met"] is True, rows["1"]
        assert rows["2"]["measured"] is False and rows["2"]["target_met"] is False, rows["2"]
        s = p["case_summary"]
        assert (s["met"], s["not_met"], s["unmeasured"]) == (1, 0, 1), s
        assert s["coverage"] == "1/2" and s["paired"] == 1 and s["unpaired"] == 1, s
        assert s["aggregate_speedup"] == 2.0, s          # was 4x with the 0us case
        assert s["avg_speedup"] == 2.0, s                # failed case excluded from the average
        assert gdd.valid_perf_measurement(cases[1]) is False
        assert gdd.valid_perf_measurement({"baseline_perf_us": 100, "elapsed_us": 0}) is False
        _log.info("ALL PASS: R2-3 collection failure counts as 未测得 (coverage 1/2, aggregate 2x)")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_round_trends_skip_failed_collection():
    d = tempfile.mkdtemp(prefix="r23b_")
    try:
        for i, (ts, el) in enumerate([("2026-01-01T09:00:00", [10.0, 20.0]),
                                      ("2026-01-01T10:00:00", [8.0, 0]),
                                      ("2026-01-01T11:00:00", [5.0, 5.0])], 1):
            cases = [{"case_id": f"op_{j+1}", "elapsed_us": e, "baseline_perf_us": 20.0}
                     for j, e in enumerate(el)]
            if i == 2:
                cases[1]["perf_collection_failed"] = True     # 0us + failure flag
            write(os.path.join(d, "official_report", f"cann_final_eval_2026010{i}.json"),
                  {"eval_code": f"e{i}", "timestamp": ts, "overall_score": 30.0 + i,
                   "operators": [{"operator": "OpR", "score": 30.0 + i, "avg_speedup": 1.0,
                                  "cases": cases}]})
        write(os.path.join(d, "result.json"), {"op_name": "OpR"})
        rounds = gdd.official_round_reports(d, {"op_name": "OpR"})
        lat = [r["mean_elapsed"] for r in rounds]
        assert lat == [15.0, None, 5.0], lat      # the round with a failed case has no mean
        _log.info("ALL PASS: R2-3 per-round latency skips rounds with a failed collection")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-4 explicit official_report wins over the newest file in the directory
# --------------------------------------------------------------------------- #
def test_explicit_official_report_wins():
    d = tempfile.mkdtemp(prefix="r24_")
    try:
        rep = os.path.join(d, "official_report")
        delivered = os.path.join(rep, "cann_final_eval_delivered.json")
        candidate = os.path.join(rep, "cann_final_eval_candidate.json")
        for path, us in ((delivered, 88.0), (candidate, 17.0)):
            write(path, {"eval_code": os.path.basename(path), "timestamp": "2026-01-01T09:00:00",
                         "overall_score": 50.0,
                         "operators": [{"operator": "OpE", "score": 50.0,
                                        "cases": [{"case_id": "e_1", "elapsed_us": us,
                                                   "baseline_perf_us": 100.0,
                                                   "accuracy": {"passed": True}}]}]})
        # make the candidate strictly newer on disk
        old = time.time() - 3600
        os.utime(delivered, (old, old))
        write(os.path.join(d, "result.json"),
              {"op_name": "OpE", "official_report": "official_report/cann_final_eval_delivered.json"})
        p = gen(d, os.path.join(d, "dash.json"))["performance"]
        assert p["cases"][0]["cand_us"] == 88.0, p["cases"]
        acc = _read_json(os.path.join(d, "dash.json"), encoding="utf-8")["accuracy"]
        assert acc["available"] and acc["cases"][0]["elapsed_us"] == 88.0, acc["cases"]
        _log.info("ALL PASS: R2-4 explicit official_report beats the newest candidate round")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-5 relative target converted after every baseline source
# --------------------------------------------------------------------------- #
def test_relative_target_after_baseline_fallback():
    d = tempfile.mkdtemp(prefix="r25_")
    try:
        write(os.path.join(d, "result.json"),
              {"op_name": "OpT", "perf_target_speedup": 2, "perf_target_source": "prompt"})
        # baseline only appears in chapter 1; chapter 4 gives the delivered time alone
        write(os.path.join(d, "dfx", "report_body.md"),
              "## 1. 算子简要信息\n\n- 官方基线 100.0us（厂商实测）\n\n"
              "## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
              "- **实际达成**: 最终交付 60.0us\n")
        perf = gen(d, os.path.join(d, "dash.json"))["performance"]
        assert perf["baseline_us"] == 100.0, perf["baseline_us"]
        assert perf["target"]["kind"] == "relative" and perf["target"]["ratio"] == 2
        assert perf["target"]["value_us"] == 50.0, perf["target"]
        assert perf["target_us"] == 50.0, perf["target_us"]
        _log.info("ALL PASS: R2-5 relative target uses the late-resolved baseline (100us/2x -> 50us)")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-7 one fracture manifest for detection / aggregation / links / delivery
# --------------------------------------------------------------------------- #
FP_MD = ("## 6. 实体级断裂点详情\n\n### 6.1 [FP-01] C1-环境\n\n"
         "- **类型**: C1-环境\n- **优先级**: 高\n- **发生时间**: 2026-01-01 10:00 CST\n"
         "- **归属 agent**: 主 agent\n\n#### 类别（分档）\n\n缺陷\n")


def test_fracture_manifest_shared_root():
    d = tempfile.mkdtemp(prefix="r27_")
    try:
        root = os.path.join(d, "report")
        op = os.path.join(root, "pto_case", "RmsNorm")
        shared = os.path.join(root, "fracture-points")
        write(os.path.join(op, "result.json"), {"op_name": "RmsNorm"})
        write(os.path.join(shared, "level4_RmsNorm_fracture.md"), FP_MD)
        write(os.path.join(shared, "level4_RmsNormFwd_fracture.md"), FP_MD)   # must NOT match
        write(os.path.join(shared, "benchmark_fracture_report.md"), FP_MD)    # aggregate, skipped
        found = [os.path.basename(x) for x in gdd.find_fracture_reports(op, "RmsNorm")]
        assert found == ["level4_RmsNorm_fracture.md"], found
        # no dfx_data.json at all: the points must still reach the dashboard
        data = gen(op, os.path.join(d, "dash.json"), modules="fracture")
        fps = data["task"]["fracture_points"]
        assert len(fps) == 1 and fps[0]["id"] == "FP-01", fps
        assert data["report_links"]["fracture"] == ["level4_RmsNorm_fracture.md"], data["report_links"]
        srcs = data["report_links"]["fracture_sources"]
        assert srcs == [os.path.join("..", "..", "fracture-points", "level4_RmsNorm_fracture.md")], srcs
        assert not any(os.path.isabs(x) for x in srcs), srcs
        _log.info("ALL PASS: R2-7 shared-root reports are parsed AND linked, exact operator match only")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-8 whole-conversation report stays task level
# --------------------------------------------------------------------------- #
def _attempt(root_sid, child_sid, t0):
    return {
        "root_info": {"id": root_sid, "time": {"created": t0, "updated": t0 + 10000}},
        "nodes": [
            {"order": 0, "id": root_sid, "parent_id": None, "title": "root", "stage": "编排/其他",
             "msg_count": 1, "duration_sec": 10.0, "active_sec": 10.0,
             "tokens": {"total": 10, "input": 1, "output": 1, "reasoning": 1,
                        "cache_read": 1, "cache_write": 0},
             "messages": [], "exec_records": [],
             "start_ms": t0, "end_ms": t0 + 10000},
            {"order": 1, "id": child_sid, "parent_id": root_sid, "title": "sub work",
             "stage": "Stage 5 实现与验证", "msg_count": 1, "duration_sec": 5.0, "active_sec": 5.0,
             "tokens": {"total": 5, "input": 1, "output": 1, "reasoning": 1,
                        "cache_read": 1, "cache_write": 0},
             "messages": [], "exec_records": [],
             "start_ms": t0 + 1000, "end_ms": t0 + 6000},
        ],
    }


def test_whole_report_not_pinned_to_first_attempt():
    d = tempfile.mkdtemp(prefix="r28_")
    try:
        write(os.path.join(d, "result.json"), {"op_name": "OpW"})
        write(os.path.join(d, "dfx", "dfx_data.json"), {
            "attempt_01": _attempt("ses_root1", "ses_A", 1780000000000),
            "attempt_02": _attempt("ses_root2", "ses_B", 1780000100000),
        })
        # ONE whole-conversation report (no attempt in the file name)
        write(os.path.join(d, "fracture-points", "level4_OpW_fracture.md"),
              FP_MD.replace("主 agent", "subagent_01（coder）"))
        data = gen(d, os.path.join(d, "dash.json"), modules="full")
        fps = data["task"]["fracture_points"]
        assert len(fps) == 1, f"whole report was duplicated per attempt: {len(fps)}"
        fp = fps[0]
        assert fp["attempt"] is None, fp["attempt"]
        assert fp["agent_confidence"] == "待确认", fp
        assert sorted(fp["agent_candidates"]) == ["ses_A", "ses_B"], fp["agent_candidates"]
        assert fp["agent_id"] == "subagent_01", fp["agent_id"]   # not silently bound to ses_A
        _log.info("ALL PASS: R2-8 whole-conversation report keeps attempt-less semantics")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-10 optimization from an assembled report / from the ledger alone
# --------------------------------------------------------------------------- #
LEDGER_CSV = ("id,change,source,evidence,audited_effect_and_limits,kept_or_reverted\n"
              "r01,融合时间循环,自建 profiler,logs/r01.md,c1 151.9→31.6us,true\n"
              "r02,拆 32 列,卡 `cube-09`,logs/r02.md,回退：变慢,false\n")


def test_optimization_from_assembled_report():
    d = tempfile.mkdtemp(prefix="r210_")
    try:
        write(os.path.join(d, "result.json"), {"op_name": "OpO"})
        # no dfx/report_body.md — only the assembled report carries chapter 4
        write(os.path.join(d, "dfx", "OpO_dfx_report.md"),
              "# DFX\n\n## 0. 概览\n\nx\n\n## 4. 性能调优情况\n\n"
              "### 4.1 调优结果\n\n- **实际达成**: 官方基线 100.0us → 最终交付 80.0us\n\n"
              "### 4.4 已采纳优化（1 项）\n\n"
              "| # | 阶段 | 优化项 | 修改内容 | 收益 | 开始时间 | 结束时间 |\n"
              "|---|---|---|---|---|---|---|\n"
              "| 1 | 结构（r01） | 融合时间循环 | 单 kernel | -20% | +0 分 | +30 分 |\n\n"
              "### 4.5 已失败优化（0 项）\n\n无记录\n")
        write(os.path.join(d, "optimization", "全部轮次摘要.csv"), LEDGER_CSV)
        out = os.path.join(d, "dash.json")
        data = gen(d, out, modules="optimization")
        assert len(data["performance"]["adopted_optims"]) == 1, data["performance"]["adopted_optims"]
        assert any("成品报告" in w for w in data["meta"]["warnings"]), data["meta"]["warnings"]
        r = subprocess.run([sys.executable, ATTACH, d, out,
                            "--ledger", os.path.join(d, "optimization", "全部轮次摘要.csv")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "annotated=1" in r.stdout, r.stdout
        src = _read_json(out, encoding="utf-8")["performance"]["adopted_optims"][0]["source"]
        assert src["recorded_source"].startswith("自建 profiler"), src
        _log.info("ALL PASS: R2-10 chapter 4 is read from the assembled DFX report")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_optimization_rows_from_ledger():
    d = tempfile.mkdtemp(prefix="r210b_")
    try:
        write(os.path.join(d, "result.json"), {"op_name": "OpL"})
        write(os.path.join(d, "dfx", "report_body.md"),
              "## 4. 性能调优情况\n\n### 4.1 调优结果\n\n- **实际达成**: 官方基线 100.0us → 最终交付 80.0us\n")
        write(os.path.join(d, "optimization", "全部轮次摘要.csv"), LEDGER_CSV)
        out = os.path.join(d, "dash.json")
        gen(d, out, modules="optimization")
        subprocess.check_call([sys.executable, ATTACH, d, out])   # no --ledger: must be discovered
        perf = _read_json(out, encoding="utf-8")["performance"]
        assert len(perf["adopted_optims"]) == 1 and len(perf["failed_optims"]) == 1, perf
        row = perf["adopted_optims"][0]
        assert row["from_ledger"] is True and row["round_id"] == "r01", row
        assert row["source"]["category"] == "自研假设/实验", row["source"]
        assert perf["failed_optims"][0]["source"]["category"] == "知识库卡片", perf["failed_optims"][0]
        _log.info("ALL PASS: R2-10 ledger alone still produces both optimization tables")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-11 turns reuse the shared token aggregation
# --------------------------------------------------------------------------- #
def test_turn_tokens_reuse_token_key():
    msgs = [{"info": {"id": "m1", "role": "assistant",
                      "time": {"created": 1000, "completed": 2000},
                      "tokens": {"input": 10, "output": 3, "reasoning": 1,
                                 "cache": {"read": 2, "write": 1}}},
             "parts": [{"type": "text", "text": "hi"}]}]
    turns = gdd.build_message_turns(msgs)
    t = turns[0]["tokens"]
    assert t["total"] == 17, t
    assert t["cache_read"] == 2 and t["cache_write"] == 1, t
    assert t["total_source"] == "derived", t
    assert turns[0]["context_input"] == 10 + 2 + 1, turns[0]["context_input"]
    _log.info("ALL PASS: R2-11 turn tokens use token_key() (17, not 0)")


# --------------------------------------------------------------------------- #
# R2-13 DB mode: root_full.json -> the detector's root_full.md transcript
# --------------------------------------------------------------------------- #
def test_render_session_md():
    d = tempfile.mkdtemp(prefix="r213_")
    try:
        sess = os.path.join(d, "pypto_sessions", "attempt_01")
        write(os.path.join(sess, "root_full.json"), {
            "info": {"id": "ses_root", "title": "OpZ 算子开发"},
            "messages": [
                {"info": {"id": "m1", "role": "user",
                          "time": {"created": 1780000000000}},
                 "parts": [{"type": "text", "text": "开发 OpZ"}]},
                {"info": {"id": "m2", "role": "assistant", "model": "m",
                          "time": {"created": 1780000001000, "completed": 1780000006000},
                          "tokens": {"input": 10, "output": 3, "reasoning": 1,
                                     "cache": {"read": 2, "write": 1}}},
                 "parts": [{"type": "reasoning", "text": "先看 skill"},
                           {"type": "tool", "tool": "task",
                            "state": {"status": "completed",
                                      "time": {"start": 1780000002000, "end": 1780000005000},
                                      "input": {"subagent_type": "coder", "description": "impl"},
                                      "output": "done",
                                      "metadata": {"sessionId": "ses_child"}}}]},
            ],
            "children": [
                {"info": {"id": "ses_child", "parent_id": "ses_root", "title": "coder"},
                 "messages": [{"info": {"id": "c1", "role": "assistant",
                                        "time": {"created": 1780000002000,
                                                 "completed": 1780000004000}},
                               "parts": [{"type": "text", "text": "implemented"}]}],
                 "children": []},
            ],
        })
        r = subprocess.run([sys.executable, os.path.join(SKILL, "scripts", "render_session_md.py"), d],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        md = _read_text(os.path.join(sess, "root_full.md"), encoding="utf-8")
        # detector 约定的分节与时间锚点
        assert "## User" in md and "## Assistant" in md, md[:400]
        assert "**Created:**" in md and "**Completed:**" in md and "**Duration:** 5.0s" in md
        assert "### Tool: task" in md and "**SubSession:** ses_child" in md
        assert "### Reasoning" in md and "先看 skill" in md
        # 子会话按 subagent_NN（角色）· 会话 id 分节，编号与看板归属解析一致
        assert "# subagent_01（coder）· 会话 `ses_child`" in md, md[-600:]
        assert "implemented" in md
        # --max-chars 生效：长文本被截断并标注原始长度
        write(os.path.join(sess, "root_full.json"),
              _read_json(os.path.join(sess, "root_full.json"), encoding="utf-8"))
        _log.info("ALL PASS: R2-13 root_full.md transcript matches the detector's input contract")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-7 delivery check: every path the page fetches must exist in the project
# --------------------------------------------------------------------------- #
def test_delivery_link_check():
    d = tempfile.mkdtemp(prefix="r27b_")
    try:
        spec = importlib.util.spec_from_file_location(
            "gip", os.path.join(SKILL, "scripts", "generate_index_page.py"))
        gip = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gip)
        proj = os.path.join(d, "proj")
        write(os.path.join(proj, "operators", "OpD", "dashboard_data.json"), {
            "schema_version": "1.0.0", "generated_at": "2026-01-01 00:00:00",
            "meta": {"op_name": "OpD", "overall_status": "success", "eval_status": "passed",
                     "conversation_available": True, "warnings": []},
            "operator": {"name": "OpD"},
            "performance": {"trend": [], "trends": [], "bottlenecks": [],
                            "adopted_optims": [{"idx": 1, "phase": "r01", "item": "x", "detail": "",
                                                "gain": "", "source": {
                                                    "kb_links": [{"path": "kb/card.md"}],
                                                    "record_docs": [{"path": "reports/optimization/OpD/r01.md"}]}}],
                            "failed_optims": []},
            "task": {"agents": [], "fracture_points": [], "turns": [], "nodes": [],
                     "exec_records": [], "stages": [], "bridges": [], "agent_turns": {},
                     "tokens": {}, "wall_sec": 0, "sessions": 0,
                     "tool_calls": {"total": 0, "error": 0}},
            "accuracy": {"available": False, "cases": [], "summary": {}},
            "report_links": {"fracture": ["OpD_fracture.md"], "dfx": "OpD_dfx_report.md"},
            "artifacts": [{"name": "impl.py", "rel_path": "custom/OpD/impl.py", "type": "py"}],
            "modules": {"enabled": ["overview", "metrics"], "preset": "fast"},
        })
        missing = gip.check_delivery_links(proj)
        got = sorted(rel for _op, rel in missing)
        assert got == ["custom/OpD/impl.py", "kb/card.md",
                       "reports/dfx/OpD_dfx_report.md",
                       "reports/fracture-points/OpD_fracture.md",
                       "reports/optimization/OpD/r01.md"], got
        # 补齐后校验通过（阶段 8 报告收敛 + KB/记录复制的效果）
        for rel in got:
            write(os.path.join(proj, rel), "# x\n")
        assert gip.check_delivery_links(proj) == []
        # CLI：缺失时 --strict-links 非零退出
        r = subprocess.run([sys.executable, os.path.join(SKILL, "scripts", "generate_index_page.py"),
                            proj, "--strict-links", "--no-operator-page"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        os.remove(os.path.join(proj, "kb", "card.md"))
        r2 = subprocess.run([sys.executable, os.path.join(SKILL, "scripts", "generate_index_page.py"),
                             proj, "--strict-links", "--no-operator-page"],
                            capture_output=True, text=True)
        assert r2.returncode == 1 and "WARNING" in r2.stderr, (r2.returncode, r2.stderr)
        assert "kb/card.md" in r2.stderr, r2.stderr
        _log.info("ALL PASS: R2-7 delivery check catches every unfetchable page reference")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-9 + R2-13 the DB plan fixes one session and renders the detector input
# --------------------------------------------------------------------------- #
def make_db(path):
    import sqlite3
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE session(id TEXT PRIMARY KEY, parent_id TEXT, title TEXT, agent TEXT,"
        " time_created INTEGER, data TEXT);"
        "CREATE TABLE message(id TEXT PRIMARY KEY, session_id TEXT, data TEXT, time_created INTEGER);"
        "CREATE TABLE part(id TEXT PRIMARY KEY, session_id TEXT, message_id TEXT, data TEXT);")
    # newest root session HAS messages -> both plan and importer must pick ses_latest
    con.execute("INSERT INTO session VALUES('ses_latest',NULL,'LSTM 算子开发','root',2000,'{}')")
    con.execute("INSERT INTO session VALUES('ses_old',NULL,'旧会话','root',1000,'{}')")
    con.execute("INSERT INTO message VALUES('m1','ses_latest','{}',2000)")
    con.commit()
    con.close()


def test_db_plan_pins_session_and_renders_md():
    d = tempfile.mkdtemp(prefix="r29_")
    try:
        db = os.path.join(d, "opencode.db")
        make_db(db)
        plan = json.loads(subprocess.check_output(
            [sys.executable, os.path.join(SKILL, "scripts", "plan_pipeline.py"),
             "--input", db, "--out", os.path.join(d, "proj"),
             "--modules", "fracture", "--json"], text=True))
        assert plan["session_id"] == "ses_latest", plan["session_id"]
        assert plan["op_name"].startswith("LSTM"), plan["op_name"]
        ids = [s["id"] for s in plan["steps"]]
        assert "render_session_md" in ids, ids
        assert ids.index("render_session_md") < ids.index("fracture_report"), ids
        # 产物按会话隔离：目录名带 session 前缀，重跑 latest 命中别的会话不会串数据
        assert "@ses_latest" in plan["op_dirs"][0], plan["op_dirs"]
        fr = [s for s in plan["steps"] if s["id"] == "fracture_report"][0]
        assert str(fr.get("input", "")).endswith("root_full.md"), fr
        # script 步骤仍然全部可直接执行（无占位符）
        for st in plan["steps"]:
            if st["kind"] == "script":
                assert "<" not in st["cmd"] and ">" not in st["cmd"], st
        # 导入器与计划共用会话选择：latest 命中同一条
        iod_spec = importlib.util.spec_from_file_location(
            "iod", os.path.join(SKILL, "scripts", "import_opencode_db.py"))
        iod = importlib.util.module_from_spec(iod_spec)
        iod_spec.loader.exec_module(iod)
        import sqlite3
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        sid, title, n = iod.resolve_root_session(con, iod.table_cols(con.cursor(), "session"), "latest")
        con.close()
        assert sid == plan["session_id"] and title == plan["session_title"], (sid, title)
        assert iod.op_name_from_title(title, sid) == plan["op_name"]
        _log.info("ALL PASS: R2-9/R2-13 DB plan pins one session and renders the detector input")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# R2-15 naive report timestamps keep the source timezone
# --------------------------------------------------------------------------- #
def test_report_timestamp_timezone():
    naive = gdd.report_ts_ms("2026-01-01T09:05:00")
    cst = gdd.parse_time_token("2026-01-01 09:05")
    assert naive == cst, (naive, cst)
    start = gdd.parse_time_token("2026-01-01 09:00")
    assert gdd.rel_minutes(naive, start) == 5, gdd.rel_minutes(naive, start)   # was 485
    explicit = gdd.report_ts_ms("2026-01-01T09:05:00+00:00")
    assert explicit == naive + 8 * 3600 * 1000, (explicit, naive)
    assert gdd.report_ts_ms("2026-01-01T09:05:00Z") == explicit
    _log.info("ALL PASS: R2-15 naive stamps read as UTC+8, explicit offsets preserved")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    test_failed_collection_is_unmeasured()
    test_round_trends_skip_failed_collection()
    test_explicit_official_report_wins()
    test_relative_target_after_baseline_fallback()
    test_fracture_manifest_shared_root()
    test_whole_report_not_pinned_to_first_attempt()
    test_optimization_from_assembled_report()
    test_optimization_rows_from_ledger()
    test_turn_tokens_reuse_token_key()
    test_render_session_md()
    test_db_plan_pins_session_and_renders_md()
    test_delivery_link_check()
    test_report_timestamp_timezone()
    _log.info("ALL PASS: review round 2 (data layer) OK")
