#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Smoke test: plan_pipeline detects a report dir and lists missing subagent tasks."""
import logging
import json
import os
import shutil
import shlex
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "scripts", "plan_pipeline.py")


_log = logging.getLogger(__name__)


def _read_json(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return json.load(f)


def _read_text(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return f.read()



def main():
    tmp = tempfile.mkdtemp(prefix="plan_")
    op = os.path.join(tmp, "report", "pto_case", "OpX")
    os.makedirs(os.path.join(op, ".skill_validate"))
    with open(os.path.join(op, "result.json"), "w") as f:
        json.dump({"op_name": "OpX"}, f)
    out = subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpX", "--out", os.path.join(tmp, "proj"), "--json"],
        text=True)
    plan = json.loads(out)
    assert plan["mode"] == "report", plan
    assert plan["op_dirs"] == [op], plan["op_dirs"]
    inv = plan["inventories"][op]
    assert inv["result"] is True and inv["fracture"] is False, inv
    ids = {s["id"] for s in plan["steps"]}
    for k in ("fracture_report", "optimization_ledger", "generate_dashboard",
              "attach_sources", "validate_data", "operator_pages", "index_page"):
        assert k in ids, (k, ids)
    # review #13: every script step must be directly executable — no placeholders
    for st in plan["steps"]:
        if st["kind"] == "script":
            assert "<" not in st["cmd"] and ">" not in st["cmd"], st
            assert st["cmd"].startswith("python3 /"), st

    out_fast = subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpX", "--out", os.path.join(tmp, "proj"), "--modules", "fast", "--json"],
        text=True)
    fast = json.loads(out_fast)
    fids = {s["id"] for s in fast["steps"]}
    assert fast["modules"] == ["overview", "metrics"], fast["modules"]
    for k in ("extract_dfx", "fracture_report", "dfx_report_body", "assemble_dfx",
              "optimization_ledger", "attach_sources"):
        assert k not in fids, (k, fids)
    gen = [s for s in fast["steps"] if s["id"] == "generate_dashboard"][0]
    assert "--modules overview,metrics" in gen["cmd"], gen

    out_conv = subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpX", "--out", os.path.join(tmp, "proj"), "--modules", "conversation", "--json"],
        text=True)
    conv = json.loads(out_conv)
    cids = {s["id"] for s in conv["steps"]}
    assert conv["modules"] == ["overview", "metrics", "conversation"], conv["modules"]
    # review #12: no raw session at all -> do NOT schedule the extractor; the
    # conversation sections degrade to "未提供" instead of failing the run.
    assert "extract_dfx" not in cids, cids
    assert any("root_full.json" in n and "跳过 extract_dfx" in n for n in conv["notes"]), conv["notes"]
    for k in ("fracture_report", "dfx_report_body", "assemble_dfx",
              "optimization_ledger", "attach_sources"):
        assert k not in cids, (k, cids)
    gen = [s for s in conv["steps"] if s["id"] == "generate_dashboard"][0]
    assert "--modules overview,metrics,conversation" in gen["cmd"], gen

    # with a real session export the extractor IS scheduled again
    sess = os.path.join(op, "pypto_sessions", "attempt_01")
    os.makedirs(sess)
    with open(os.path.join(sess, "root_full.json"), "w") as f:
        json.dump({"info": {"id": "ses_root"},
                   "messages": [{"info": {"id": "m1", "role": "user",
                                          "time": {"created": 1000, "completed": 1100}},
                                 "parts": [{"type": "text", "text": "hi"}]}]}, f)
    conv2 = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpX", "--out", os.path.join(tmp, "proj"),
         "--modules", "conversation", "--json"], text=True))
    assert "extract_dfx" in {s["id"] for s in conv2["steps"]}, conv2["steps"]

    # review R2-6: an empty pypto_sessions/ tree must not schedule extract_dfx
    empty_op = os.path.join(tmp, "report", "pto_case", "OpEmpty")
    os.makedirs(os.path.join(empty_op, "pypto_sessions", "attempt_01"))
    with open(os.path.join(empty_op, "result.json"), "w") as f:
        json.dump({"op_name": "OpEmpty"}, f)
    conv3 = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpEmpty", "--out", os.path.join(tmp, "proj3"),
         "--modules", "dfx", "--json"], text=True))
    cids3 = {s["id"] for s in conv3["steps"]}
    assert "extract_dfx" not in cids3, conv3["steps"]
    assert "assemble_dfx" not in cids3, conv3["steps"]   # no body/sections -> would exit 1
    assert any("assemble_dfx" in n for n in conv3["notes"]), conv3["notes"]

    # review R2-6b: with body + rendered sections, assemble_dfx IS scheduled
    os.makedirs(os.path.join(empty_op, "dfx", "sections"))
    with open(os.path.join(empty_op, "dfx", "report_body.md"), "w", encoding="utf-8") as f:
        f.write("## 0. 概览\n\n## 4. 性能调优情况\n")
    for sec in ("2_time", "3_token", "5_exec", "6_data"):
        with open(os.path.join(empty_op, "dfx", "sections", sec + ".md"), "w") as f:
            f.write("# " + sec + "\n")
    conv4 = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpEmpty", "--out", os.path.join(tmp, "proj3"),
         "--modules", "dfx", "--json"], text=True))
    assert "assemble_dfx" in {s["id"] for s in conv4["steps"]}, conv4["steps"]

    # review R2-12: same op name in two layouts must not share one output file
    mix = os.path.join(tmp, "mix")
    for rel in ("report/pto_case/Matmul", "report/level2/Matmul"):
        d = os.path.join(mix, rel)
        os.makedirs(d)
        with open(os.path.join(d, "result.json"), "w") as f:
            json.dump({"op_name": "Matmul", "case_id": rel}, f)
    plan_mix = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(mix, "report"),
         "--out", os.path.join(tmp, "proj4"), "--modules", "fast", "--json"], text=True))
    outs = [s["cmd"] for s in plan_mix["steps"] if s["id"] == "generate_dashboard"]
    assert len(outs) == 2, outs
    targets = [o.split("--out ")[1].split(" ")[0] for o in outs]
    assert len(set(targets)) == 2, targets
    assert any("level2_Matmul" in t for t in targets), targets
    assert any("pto_case_Matmul" in t for t in targets), targets
    assert any("同名算子" in n for n in plan_mix["notes"]), plan_mix["notes"]

    # review #20: levelN layout is discovered too (level-only root and mixed root)
    lvl_root = os.path.join(tmp, "levels")
    lvl_op = os.path.join(lvl_root, "level2", "Matmul")
    os.makedirs(lvl_op)
    with open(os.path.join(lvl_op, "result.json"), "w") as f:
        json.dump({"op_name": "Matmul"}, f)
    plan_lvl = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--input", lvl_root, "--out", os.path.join(tmp, "proj2"),
         "--modules", "fast", "--json"], text=True))
    assert plan_lvl["op_dirs"] == [lvl_op], plan_lvl["op_dirs"]
    assert plan_lvl["inventories"][lvl_op]["layout"] == "level2"
    os.makedirs(os.path.join(lvl_root, "pto_case", "OpY"))
    with open(os.path.join(lvl_root, "pto_case", "OpY", "result.json"), "w") as f:
        json.dump({"op_name": "OpY"}, f)
    plan_mix = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--input", lvl_root, "--out", os.path.join(tmp, "proj2"),
         "--modules", "fast", "--json"], text=True))
    assert set(plan_mix["op_dirs"]) == {lvl_op, os.path.join(lvl_root, "pto_case", "OpY")}, plan_mix["op_dirs"]

    out_fr = subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpX", "--out", os.path.join(tmp, "proj"), "--modules", "fracture", "--json"],
        text=True)
    fr = json.loads(out_fr)
    assert fr["modules"] == ["overview", "metrics", "conversation", "fracture"], fr["modules"]

    out_prompt = subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
         "--op", "OpX", "--out", os.path.join(tmp, "proj"),
         "--prompt", "分析 对话 断裂点 dfx 优化项", "--json"],
        text=True)
    det = json.loads(out_prompt)
    assert det["modules"] == ["overview", "metrics", "conversation", "fracture", "dfx", "optimization"], det
    assert det["modules_source"] == "prompt", det

    def _prompt(p):
        o = subprocess.check_output(
            [sys.executable, SCRIPT, "--input", os.path.join(tmp, "report"),
             "--op", "OpX", "--out", os.path.join(tmp, "proj"), "--prompt", p, "--json"],
            text=True)
        return json.loads(o)["modules"]
    assert _prompt("快速看对话") == ["overview", "metrics", "conversation"], _prompt("快速看对话")
    assert _prompt("只看性能") == ["overview", "metrics"], _prompt("只看性能")
    assert _prompt("断裂点") == ["overview", "metrics", "conversation", "fracture"], _prompt("断裂点")
    # review #13 acceptance: execute every script step of a real plan, then the
    # directory page and the operator page must both exist.
    exe_root = os.path.join(tmp, "exe")
    exe_op = os.path.join(exe_root, "report", "pto_case", "OpZ")
    os.makedirs(os.path.join(exe_op, "official_report"))
    with open(os.path.join(exe_op, "result.json"), "w") as f:
        json.dump({"op_name": "OpZ", "overall_status": "success"}, f)
    with open(os.path.join(exe_op, "cases.csv"), "w") as f:
        f.write('case_id,shape,dtype\n1,"(8,8)",float16\n')
    os.makedirs(os.path.join(exe_op, "dfx"))
    with open(os.path.join(exe_op, "dfx", "report_body.md"), "w") as f:
        f.write("## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
                "- **实际达成**: 官方基线 100.0us → 最终交付 80.0us\n")
    with open(os.path.join(exe_op, "official_report", "cann_final_eval_1.json"), "w") as f:
        json.dump({"eval_code": "e1", "timestamp": "2026-01-01T00:00:00", "overall_score": 40.0,
                   "operators": [{"operator": "OpZ", "score": 40.0, "avg_speedup": 1.2,
                                  "cases": [{"case_id": "z_1", "elapsed_us": 80.0,
                                             "baseline_perf_us": 100.0,
                                             "accuracy": {"passed": True}}]}]}, f)
    exe_proj = os.path.join(tmp, "exe_proj")
    exe_plan = json.loads(subprocess.check_output(
        [sys.executable, SCRIPT, "--input", os.path.join(exe_root, "report"),
         "--op", "OpZ", "--out", exe_proj, "--modules", "fast", "--json"], text=True))
    script_steps = [s for s in exe_plan["steps"] if s["kind"] == "script"]
    assert script_steps, exe_plan
    for st in script_steps:
        # 不走 shell：命令由计划生成，用 shlex 拆分后直接 exec，避免 shell 注入面
        r = subprocess.run(shlex.split(st["cmd"]), shell=False,
                           capture_output=True, text=True)
        assert r.returncode == 0, (st["id"], r.stdout[-500:], r.stderr[-800:])
    assert os.path.isfile(os.path.join(exe_proj, "index.html"))
    assert os.path.isfile(os.path.join(exe_proj, "operators", "index.html"))
    assert os.path.isfile(os.path.join(exe_proj, "operators", "OpZ", "dashboard_data.json"))
    idx = _read_json(os.path.join(exe_proj, "data", "index_data.json"))
    assert idx["operators"][0]["links"]["page"] == "operators/index.html?op=OpZ", idx["operators"][0]

    # review #21: fast mode never schedules a subagent, even with material missing
    fast_ids = {s["id"] for s in fast["steps"]}
    assert not any(s["kind"] == "subagent" for s in fast["steps"]), fast["steps"]
    assert "benchmark_data" not in fast_ids, fast_ids
    assert any("fast 模式" in n for n in fast["notes"]), fast["notes"]
    # ... while full mode still schedules the补齐 subagents
    assert any(s["kind"] == "subagent" for s in plan["steps"]), plan["steps"]

    shutil.rmtree(tmp, ignore_errors=True)
    _log.info("ALL PASS: plan_pipeline adaptive plan OK")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
