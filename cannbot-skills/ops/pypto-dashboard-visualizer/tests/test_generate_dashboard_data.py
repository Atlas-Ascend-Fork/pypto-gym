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
"""Unit tests for generate_dashboard_data.py edge cases (regression guard).

Covers bugs fixed in the dashboard pipeline:
  1. exec_records with duration_sec=None (missing start/end) must not crash round().
  2. transient exec statuses (pending/in_progress/awaiting_verify) must be
     normalized to "completed" (error preserved) so the schema validator passes.
  3. node duration_sec=None must yield wall_sec=0.0 (not crash).
  4. performance baseline parses both "官方 P0" and "官方基线" wording.
  5. target_us prefers result.json's perf_target_us over task_desc *PERF* constants.
  6. inputs whitelist includes common tensor names (weight/grad/m/v/x).

Run:  python3 tests/test_generate_dashboard_data.py
"""
import logging
import atexit
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import generate_dashboard_data as gdd


_log = logging.getLogger(__name__)

_KEEPALIVE = []


def _read_json(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return json.load(f)


def _read_text(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return f.read()



def make_op_dir():
    _td = tempfile.TemporaryDirectory(prefix="dash_test_")
    _KEEPALIVE.append(_td)
    d = _td.name
    os.makedirs(os.path.join(d, "pypto_sessions", "attempt_01"), exist_ok=True)
    os.makedirs(os.path.join(d, ".skill_validate"), exist_ok=True)
    os.makedirs(os.path.join(d, "dfx"), exist_ok=True)
    os.makedirs(os.path.join(d, "fracture-points"), exist_ok=True)

    # result.json: authoritative perf_target_us + verification
    result = {
        "op_name": "edge_case_op",
        "case_id": "99_edge",
        "level": "pto_case",
        "overall_status": "success",
        "pypto_status": "success",
        "verifier_status": "passed",
        "correctness": True,
        "perf_message": "passed",
        "perf_gen_time_us": 200.0,
        "perf_base_time_us": 100.0,
        "perf_target_ratio": 0.5,
        "perf_target_us": 186.81,
        "perf_target_platform": "A3",
        "started_at": "2026-08-06T00:00:00",
        "finished_at": "2026-08-06T00:10:00",
        "pypto_duration_sec": 600.0,
        "verifier_duration_sec": 100.0,
        "pypto_artifacts": {"SPEC.md": "/x", "apply_edge_op_impl.py": "/y"},
    }
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump(result, f)

    # task_desc: A2_PERF_BASELINE present but target must come from result.json
    with open(os.path.join(d, ".skill_validate", "edge_case_op_task_desc.py"), "w") as f:
        f.write(
            "FORMULA = \"y = f(x)\"\n"
            "DYNAMIC_AXIS = [\"M\"]\n"
            "A2_PERF_BASELINE = 82.10\n"
            "A3_PERF_BASELINE = 186.81\n"
            "def get_inputs():\n"
            "    weight = torch.randn(7168, 2048, dtype=torch.bfloat16)\n"
            "    grad = torch.randn(7168, 2048, dtype=torch.bfloat16)\n"
            "    m = torch.randn(7168, 2048, dtype=torch.float32)\n"
            "    v = torch.randn(7168, 2048, dtype=torch.float32)\n"
            "    return [weight, grad, m, v]\n"
            "\n"
            "\n"
            "def get_init_inputs():\n"
            "    return [0.9, 0.999]\n"
        )

    # dfx_data.json with the edge cases:
    #  - a node with duration_sec=None
    #  - exec_records 的 duration_sec 缺失
    #  - exec_records with transient statuses
    msgs = [
        {"info": {"id": "m1", "role": "assistant", "agent": "root", "modelID": "m",
                  "time": {"created": 1780000000000, "completed": 1780000010000},
                  "tokens": {"total": 100, "input": 10, "output": 20, "reasoning": 5,
                             "cache": {"read": 60, "write": 0}}},
         "parts": []},
    ]
    nodes = [
        {"order": 0, "id": "root_ses", "parent_id": None, "title": "root", "stage": "编排/其他",
         "msg_count": 1, "duration_sec": 10.0, "active_sec": 10.0,
         "tokens": {"total": 100, "input": 10, "output": 20, "reasoning": 5, "cache_read": 60, "cache_write": 0},
         "messages": msgs,
         "exec_records": [
             {"agent": "root", "tool": "bash", "status": "completed",
              "start_ms": 1780000000000, "end_ms": 1780000001000,
              "duration_sec": 1.0, "category": "执行命令", "desc": "ok"},
             # edge: 无 end_ms 时 duration_sec 为空
             {"agent": "root", "tool": "task", "status": "pending",
              "start_ms": 1780000002000, "end_ms": None,
              "duration_sec": None, "category": "派发子任务", "desc": "sub"},
         ]},
        {"order": 1, "id": "child_ses", "parent_id": "root_ses", "title": "Stage 5 work",
         "stage": "Stage 5 实现与验证",
         "msg_count": 0, "duration_sec": None, "active_sec": None,
         "tokens": {"total": 0, "input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0},
         "messages": [], "exec_records": []},
    ]
    dfx_data = {"attempt_01": {"root_info": {
        "id": "root_ses",
        "time": {"created": 1780000000000, "updated": 1780000010000}},
        "nodes": nodes}}
    with open(os.path.join(d, "dfx", "dfx_data.json"), "w") as f:
        json.dump(dfx_data, f)

    # root_full.json 含一个 root 会话和一个 subagent 会话（turn grouping、
    # agent 泳道与 dispatch 桥由此树构建）。
    root_full = {
        "info": {"id": "root_ses", "parent_id": None, "title": "root",
                 "time": {"created": 1780000000000, "updated": 1780000010000}},
        "messages": [
            {"info": {"role": "user", "time": {"created": 1780000000000}},
             "parts": [{"type": "text", "text": "run the task"}]},
            {"info": {"role": "assistant", "agent": "root", "modelID": "m",
                      "time": {"created": 1780000000000, "completed": 1780000010000},
                      "tokens": {"total": 100, "input": 10, "output": 20, "reasoning": 5,
                                 "cache": {"read": 60, "write": 0}}},
             "parts": [
                 {"type": "text", "text": "dispatching"},
                 {"type": "tool", "tool": "task", "callID": "c1",
                  "state": {"status": "completed",
                            "input": {"subagent_type": "coder", "description": "Stage 5 work",
                                      "subagent_session_id": "child_ses"},
                            "output": "done",
                            "metadata": {"sessionId": "child_ses"},
                            "time": {"start": 1780000001000, "end": 1780000010000}}},
             ]},
        ],
        "children": [
            {
                "info": {"id": "child_ses", "parent_id": "root_ses", "title": "Stage 5 work",
                         "time": {"created": 1780000002000, "updated": 1780000009000}},
                "messages": [
                    {"info": {"role": "user", "time": {"created": 1780000002000}},
                     "parts": [{"type": "text", "text": "implement it"}]},
                    {"info": {"role": "assistant", "agent": "coder", "modelID": "m",
                              "time": {"created": 1780000002000, "completed": 1780000009000},
                              "tokens": {"total": 50, "input": 5, "output": 10, "reasoning": 2,
                                         "cache": {"read": 30, "write": 0}}},
                     "parts": [{"type": "text", "text": "implemented"}]},
                ],
                "children": [],
            },
        ],
    }
    with open(os.path.join(d, "pypto_sessions", "attempt_01", "root_full.json"), "w") as f:
        json.dump(root_full, f)

    # report_body.md uses "官方基线" wording (not "官方 P0")
    with open(os.path.join(d, "dfx", "report_body.md"), "w") as f:
        f.write(
            "- **任务描述**: edge op\n"
            "## 4. 性能调优情况\n"
            "### 4.1 调优结果\n"
            "- **实际达成**: 官方基线 118.46us → 最终交付 68.78us\n"
            "- **提升幅度**: -41.9%（vs 官方基线）\n"
            "- **target_met = ✅（68.78 ≤ 186.81）**\n"
            "- **精度**: `[PRECISION_PASS]`，P0 `max_abs = 6.10e-05`\n"
            "### 4.2 性能趋势\n"
            "```\n"
            "入口基线（118.46us）\n"
            "  └─ #1 S4_FRONTEND exit   68.78us  结束 00:15  （-41.9%）\n"
            "  └─ 最终交付             68.78us  结束 00:30\n"
            "```\n"
            "### 4.4 已采纳优化（1 项）\n"
            "\n"
            "| # | 阶段 | 优化项 | 修改内容 | 收益 | 开始时间 | 结束时间 |\n"
            "|:---:|------|--------|---------|---------|---------|---------|\n"
            "| 1 | S4 | F-10 | tile | 118.46 → 68.78us | 2026-08-06 00:02 | 00:15 |\n"
            "### 4.5 已失败优化（1 项）\n"
            "\n"
            "| # | 阶段 | 尝试项 | 失败原因 | 开始时间 | 结束时间 |\n"
            "|:---:|------|--------|---------|---------|---------|\n"
            "| 1 | S4 | F-3 | 回退 | 00:16 | +20 min |\n"
            "### 4.6 关键约束与瓶颈\n"
            "1. 纯 vec 单 stage\n"
        )

    # fracture-points file (so dashboard links them to attempt_01)
    fp_text = (
        "## 2. 环境信息\n"
        "- **模型**: deepseek-v4-flash（391 条消息，15 个 session，总计 ~41.3M tokens）\n"
        "## 3. 优先修复列表\n"
        "| 优先级 | 编号 | 类型 | 实体 | 对应阶段 | 解决/绕过耗时 | Issue 类型 | 置信度 |\n"
        "|--------|------|------|------|---------|--------------|------------|--------|\n"
        "| 高 | FP-01 | D2-文档不完整 | pypto.x | Stage 5 | 01:00 | Documentation | 中 |\n"
        "### 5.1 [FP-01] D2-文档不完整: pypto.x\n"
        "- **类型**: D2-文档不完整\n"
        "- **优先级**: 高\n"
        "- **根因归属**: 文档\n"
        "- **发生时间**: 2026-08-06 00:05:00 CST\n"
        "- **对应阶段**: Stage 5\n"
        "- **解决/绕过耗时**: ~1 min\n"
        "- **Issue 类型**: Documentation\n"
        "- **建议 Issue 标题**: `[Doc] pypto.x 文档不完整`\n"
        "- **置信度**: 中\n"
        "- **归属 agent**: subagent_07（coder）\n"
        "#### 标题\n"
        "pypto.x 支持范围未归档\n"
        "#### 类别\n"
        "缺失\n"
        "#### 证据链\n"
        "1. **触发**: `subagent_07_coder.md#35` 「KeyError: x」 —— 关键词 `KeyError`\n"
        "2. **根因行为**: 文档未声明 x 的合法取值，agent 只能逐个试\n"
        "3. **行为片段**: `subagent_07_coder.md#36` 「试了 3 种写法」\n"
        "4. **验证**: `subagent_07_coder.md#38` 对照文档检索 → 无结果\n"
        "5. **产物**: `logs/run.log`（KeyError 原文）\n"
        "#### 最小复现\n"
        "未取得，卡在缺少官方文档入口\n"
        "#### Issue 建议\n"
        "可提单（Requirement）：补充 x 的取值说明\n"
        "#### 问题描述\n"
        "edge fracture\n"
    )
    with open(os.path.join(d, "fracture-points", "edge_case_op_attempt_01.md"), "w") as f:
        f.write(fp_text)

    # custom dir with top-level py/md (最终产物) + a subdir to exclude
    custom_dir = os.path.join(d, "custom")
    os.makedirs(os.path.join(custom_dir, "subdir"), exist_ok=True)
    with open(os.path.join(custom_dir, "edge_case_op_impl.py"), "w") as f:
        f.write("def edge():\n    return 1\n")
    with open(os.path.join(custom_dir, "SPEC.md"), "w") as f:
        f.write("# SPEC\n\nhello\n")
    with open(os.path.join(custom_dir, "subdir", "ignored.py"), "w") as f:
        f.write("# ignored\n")
    return d


def test_parse_cst_time():
    """parse_cst_time must handle HH:MM:SS, HH:MM (no seconds), ranges, and
    trailing parenthetical notes — used for timeline FP marker positioning.
    """
    import datetime
    cases = [
        # (input, expected 'HH:MM:SS' UTC+8)
        ("2026-08-09 18:49 CST（S4_FRONTEND 18:49:20 开始后首条命令附近，估算）", "18:49:00"),
        ("2026-08-09 18:47-18:48 CST（S3_ANALYZE）", "18:47:00"),
        ("2026-08-09 19:08:44 CST", "19:08:44"),
        ("2026-08-09 18:35 CST", "18:35:00"),
        ("", None),
        (None, None),
        ("no time here", None),
    ]
    for s, expect in cases:
        ms = gdd.parse_cst_time(s)
        if expect is None:
            assert ms is None, f"expected None for {s!r}, got {ms}"
        else:
            assert ms is not None, f"expected a time for {s!r}"
            dt = datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone(datetime.timedelta(hours=8)))
            assert dt.strftime("%H:%M:%S") == expect, f"{s!r} -> {dt} expected {expect}"
    _log.info("ALL PASS: parse_cst_time variants OK")


def test_parse_optims_table_robustness():
    """parse_optims_table must handle:
    - '—' placeholder rows (skip)
    - '#N' prefix in first column (normalize to N)
    - missing blank line between heading and table
    - markdown bold in cells
    """
    # Case 1: standard format (as reference)
    body1 = (
        "### 4.4 已采纳优化（2 项）\n"
        "\n"
        "| # | 阶段 | 优化项 | 修改内容 | 收益 |\n"
        "|:---:|------|--------|---------|------|\n"
        "| 1 | FRONTEND | F-10 | tile | -47% |\n"
        "| 2 | SWIMLANE | S-5 | nbuffer | -5.3% |\n"
    )
    rows = gdd.parse_optims_table(body1, "已采纳优化")
    assert len(rows) == 2, f"expected 2, got {len(rows)}"
    assert rows[0][0] == "1" and rows[1][0] == "2"

    # Case 2: '—' placeholder row (should be skipped)
    body2 = (
        "### 4.5 已失败优化（代表性 0 项）\n"
        "\n"
        "| # | 阶段 | 尝试项 | 失败原因 |\n"
        "|---|------|--------|---------|\n"
        "| — | — | — | 无失败优化 |\n"
    )
    rows = gdd.parse_optims_table(body2, "已失败优化")
    assert len(rows) == 0, f"expected 0 (placeholder skipped), got {len(rows)}"

    # Case 3: '#N' prefix in first column
    body3 = (
        "### 4.4 已采纳优化\n"
        "\n"
        "| # | 阶段 | 优化项 | 修改内容 | 收益 |\n"
        "|---|------|--------|---------|------|\n"
        "| #1 | FRONTEND | F-10 | tile | -47% |\n"
        "| 2 | SWIMLANE | S-5 | nbuffer | -5.3% |\n"
    )
    rows = gdd.parse_optims_table(body3, "已采纳优化")
    assert len(rows) == 2, f"expected 2, got {len(rows)}"
    assert rows[0][0] == "1", f"first col should be '1', got '{rows[0][0]}'"

    # Case 4: missing blank line between heading and table
    body4 = (
        "### 4.4 已采纳优化（1 项）\n"
        "| # | 阶段 | 优化项 | 修改内容 | 收益 |\n"
        "|---|------|--------|---------|------|\n"
        "| 1 | FRONTEND | F-10 | tile | -47% |\n"
    )
    rows = gdd.parse_optims_table(body4, "已采纳优化")
    assert len(rows) == 1, f"expected 1 even without blank line, got {len(rows)}"

    # Case 5: markdown bold in cells
    body5 = (
        "### 4.4 已采纳优化（1 项）\n"
        "\n"
        "| # | 阶段 | 优化项 | 修改内容 | 收益 |\n"
        "|---|------|--------|---------|------|\n"
        "| 1 | **FRONTEND** | F-10 | tile | **-47%** |\n"
    )
    rows = gdd.parse_optims_table(body5, "已采纳优化")
    assert len(rows) == 1
    assert rows[0][1] == "FRONTEND", f"bold stripped, got '{rows[0][1]}'"

    # Case 6: new 7-column adopted table (4.4 + 开始/结束时间) — cells kept in order
    body6 = (
        "### 4.4 已采纳优化（1 项）\n"
        "\n"
        "| # | 阶段 | 优化项 | 修改内容 | 收益 | 开始时间 | 结束时间 |\n"
        "|:---:|------|--------|---------|---------|---------|---------|\n"
        "| 1 | S4 | F-10 | tile | -47% | 2026-08-06 00:02 | 00:15 |\n"
    )
    rows = gdd.parse_optims_table(body6, "已采纳优化")
    assert len(rows) == 1 and len(rows[0]) == 7, f"expected 7 cells, got {rows[0]}"
    assert rows[0][5] == "2026-08-06 00:02" and rows[0][6] == "00:15", f"time cells={rows[0]}"

    # Case 7: time token forms (absolute / clock-only / offset) + base fallback
    base = gdd.parse_cst_time("2026-08-06 00:00")
    assert gdd.parse_time_token("2026-08-06 00:02", base) is not None
    assert gdd.parse_time_token("00:15", base) == base + 15 * 60000
    assert gdd.parse_time_token("+20 min", base) == base + 20 * 60000
    assert gdd.parse_time_token("20分", base) == base + 20 * 60000
    assert gdd.parse_time_token("", base) is None
    assert gdd.parse_time_token("n/a", base) is None
    # clock-only without a base cannot be resolved
    assert gdd.parse_time_token("00:15", None) is None
    assert gdd.rel_minutes(base + 15 * 60000, base) == 15
    assert gdd.rel_minutes(None, base) is None

    _log.info("ALL PASS: parse_optims_table robustness OK")


def test_whole_conversation_report():
    """A report without the legacy `attempt_01` suffix (one report per operator,
    whole-conversation analysis) must still be collected, and each point carries
    its owning agent.
    """
    d = tempfile.mkdtemp(prefix="dash_fp_whole_")
    try:
        os.makedirs(os.path.join(d, "fracture-points"))
        text = (
            "## 3. 优先修复列表\n"
            "| 优先级 | 编号 | 类型 | 实体 | 对应阶段 | 解决/绕过耗时 | Issue 类型 | 置信度 | 归属 agent |\n"
            "|--------|------|------|------|---------|--------------|------------|--------|------------|\n"
            "| 致命 | FP-01 | C5-意外中断 | task 子 agent 工具 | Stage 7 | 未解决 | Bug Report | 高 | 主 agent |\n"
            "### 5.1 [FP-01] C5-意外中断\n"
            "- **类型**: C5-意外中断\n"
            "- **优先级**: 致命\n"
            "- **归属 agent**: 主 agent\n"
            "### 5.2 [FP-02] A4-类型不匹配\n"
            "- **类型**: A4-类型不匹配\n"
            "- **优先级**: 中\n"
            "- **归属 agent**: subagent_07（coder）\n"
        )
        text += (
            "### 5.3 [FP-03] C5-意外中断\n"
            "- **类型**: C5-意外中断\n"
            "- **优先级**: 高\n"
            "- **建议 Issue 标题**: `[Bug-Report|缺陷反馈]: 会话偶发中断`\n"
            "- **类别**: 偶发\n"
            "- **归属 agent**: 主 agent\n"
            "- **Issue 建议**: 不提单（偶发）\n"
        )
        with open(os.path.join(d, "fracture-points", "MLA_fracture.md"), "w") as f:
            f.write(text)
        res = gdd.collect_fracture_points(d)
        assert "whole" in res, f"whole-conversation report not collected: {list(res)}"
        pts = res["whole"]
        assert len(pts) == 3, f"expected 3 points, got {len(pts)}"
        assert pts[0]["agent_id"] == "main" and pts[0]["agent_kind"] == "main", pts[0]
        # agent may come from the priority table when the detail block omits it
        assert pts[1]["agent_id"] == "subagent_07", pts[1]
        assert pts[1]["agent_role"] == "coder", pts[1]
        assert gdd.summarize_fp_agents(pts)[0]["agent_id"] == "main", "main agent must sort first"
        # Issue-style titles are normalized to the phenomenon itself
        assert pts[2]["title"] == "会话偶发中断", f"title prefix not stripped: {pts[2]['title']}"
        assert pts[2]["category"] == "偶发" and pts[2]["issue_ready"] is False, f"anomaly must not file: {pts[2]}"
        _log.info("ALL PASS: whole-conversation fracture report + agent attribution OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_parse_inputs_generic():
    d = tempfile.mkdtemp(prefix="dash_inputs_")
    os.makedirs(os.path.join(d, ".skill_validate"))
    with open(os.path.join(d, ".skill_validate", "x_task_desc.py"), "w") as f:
        f.write(
            "def get_inputs():\n"
            "    q_nope = torch.randn(2, 128, 128, 512, dtype=torch.float16)\n"
            "    q_rope = torch.randn(2, 128, 128, 64, dtype=torch.float16)\n"
            "    k_nope = torch.randn(2, 128, 1, 512, dtype=torch.float16)\n"
            "    k_rope = torch.randn(2, 128, 1, 64, dtype=torch.float16)\n"
            "    v = torch.randn(2, 128, 1, 512, dtype=torch.float16)\n"
            "    return [q_nope, q_rope, k_nope, k_rope, v]\n"
            "\n"
            "def get_init_inputs():\n"
            "    return [1]\n"
        )
    info = gdd.parse_inputs_from_task_desc(d, {})
    names = [i["name"] for i in info]
    assert names == ["q_nope", "q_rope", "k_nope", "k_rope", "v"], names
    assert info[0]["shape"] == ["2", "128", "128", "512"], info[0]
    assert info[0]["dtype"] == "float16", info[0]
    shutil.rmtree(d, ignore_errors=True)


def test_parse_trend_formats():
    # µs + multi-case values + final line (leaky_relu style)
    body = ("### 4.2 性能趋势\n\n```\n"
            "入口基线 = formal compare round_001（未改码，即最终 formal）\n"
            "  square_1024     34.603µs\n"
            "  rect_512_2048   33.479µs\n"
            "  └─ e1 tile       27.4µs（劣化，未晋级）\n"
            "  └─ 最终交付      34.603/33.479µs（= 基线）\n"
            "```\n")
    pts = gdd.parse_perf_trend(body)
    assert [p["label"] for p in pts] == ["入口基线", "最终交付"], pts
    assert abs(pts[0]["value_us"] - 34.041) < 0.01, pts
    assert abs(pts[1]["value_us"] - 34.041) < 0.01, pts

    # standard us block with #N + end time
    body2 = ("### 4.2 性能趋势\n\n```\n入口基线（100.0us）\n"
             "  └─ #1 R1 exit 90.0us 结束 2026-10-20 10:00（ok）\n"
             "  └─ 最终交付 80.0us 结束 2026-10-20 11:00\n```\n")
    pts2 = gdd.parse_perf_trend(body2)
    assert [p["value_us"] for p in pts2] == [100.0, 90.0, 80.0], pts2
    assert pts2[1]["idx"] == 1 and pts2[1]["end_raw"] == "2026-10-20 10:00", pts2[1]


def test_synthetic_trend_fallback():
    d = tempfile.mkdtemp(prefix="dash_trend_")
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump({"op_name": "trend_op", "started_at": "2026-08-06T00:00:00",
                   "finished_at": "2026-08-06T01:00:00"}, f)
    os.makedirs(os.path.join(d, "dfx"), exist_ok=True)
    with open(os.path.join(d, "dfx", "report_body.md"), "w") as f:
        f.write("## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
                "- **实际达成**: 官方基线 100.0us → 最终交付 80.0us\n")
    out = os.path.join(d, "dash.json")
    gdd.generate(d, out, modules="metrics")
    p = _read_json(out)["performance"]
    assert p["trend_synthetic"] is True, p
    assert [t["value_us"] for t in p["trend"]] == [100.0, 80.0], p["trend"]
    assert p["trend"][0]["anchor_ms"] is not None and p["trend"][-1]["anchor_ms"] is not None, p["trend"]
    shutil.rmtree(d, ignore_errors=True)


def test_multi_metric_trends():
    body = ("### 4.2 性能趋势\n\n```\n"
            "入口基线（官方总分 62.60 / 平均 1.06x / ≥1.0x 7-20）\n"
            "  └─ #1 矢量微优化 exit   总分 62.99  结束 +349 min\n"
            "  └─ #2 tiling 扫描 exit   总分 未单独跑分  结束 -\n"
            "  └─ #3 融合混合核 exit    总分 64.53  结束 +499 min\n"
            "  └─ 最终交付（线上口径）  总分 65.71  结束 +2983 min\n"
            "```\n")
    tr = gdd.parse_perf_trends(body)
    assert "latency" not in tr, tr
    assert [p["value"] for p in tr["score"]["points"]] == [62.6, 62.99, 64.53, 65.71], tr

    d = tempfile.mkdtemp(prefix="dash_score_")
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump({"op_name": "score_op", "started_at": "2026-08-06T00:00:00",
                   "finished_at": "2026-08-06T02:00:00"}, f)
    os.makedirs(os.path.join(d, "dfx"), exist_ok=True)
    with open(os.path.join(d, "dfx", "report_body.md"), "w") as f:
        f.write("## 4. 性能调优情况\n\n### 4.1 调优结果\n\n"
                "- **入口基线**: 官方基线 123.47us\n"
                "- **实际交付**: 最终交付 127.22us\n\n" + body)
    out = os.path.join(d, "dash.json")
    gdd.generate(d, out, modules="metrics")
    p = _read_json(out)["performance"]
    assert p["trend_metric"] == "score", p
    assert p["trend_unit"] == "分" and p["trend_synthetic"] is False, p
    assert [t["value"] for t in p["trend"]] == [62.6, 62.99, 64.53, 65.71], p["trend"]
    lat = [s for s in p["trends"] if s["key"] == "latency"][0]
    assert lat["synthetic"] is True and [t["value_us"] for t in lat["points"]] == [123.47, 127.22], lat
    assert p["trend"][-1]["anchor_rel_min"] == 2983, p["trend"][-1]
    shutil.rmtree(d, ignore_errors=True)


def main():
    d = make_op_dir()
    try:
        test_parse_cst_time()
        test_parse_optims_table_robustness()
        test_parse_inputs_generic()
        test_parse_trend_formats()
        test_synthetic_trend_fallback()
        test_multi_metric_trends()
        test_whole_conversation_report()
        out = os.path.join(d, "dfx", "dashboard_data.json")
        gdd.generate(d, out, custom_dir=os.path.join(d, "custom"))
        data = _read_json(out)

        # 1) no crash + exec record status normalization
        att = data["task"]
        statuses = {r["status"] for r in att["exec_records"]}
        assert statuses == {"completed"}, f"statuses not normalized: {statuses}"
        dur_none = [r for r in att["exec_records"] if r["duration_sec"] is None]
        assert len(dur_none) == 1 and dur_none[0]["duration_sec"] is None, "None duration not preserved as None"

        # 2) node 的 duration_sec 缺失时 wall_sec 取 0.0
        child = [n for n in att["nodes"] if n["id"] == "child_ses"][0]
        assert child["wall_sec"] == 0.0, f"wall_sec={child['wall_sec']}"

        # 3) performance: baseline from 官方基线 wording; target from result.json
        p = data["performance"]
        assert p["baseline_us"] == 118.46, f"baseline={p['baseline_us']}"
        assert p["final_us_min"] == 68.78, f"final={p['final_us_min']}"
        assert p["target_us"] == 186.81, f"target_us={p['target_us']} (should prefer result.json)"
        assert p["target_met"] is True, "target_met should be True"
        assert p["precision"] == "max_abs = 6.10e-05", f"precision={p['precision']}"
        assert len(p["trend"]) == 3, f"trend={p['trend']}"
        assert len(p["adopted_optims"]) == 1 and len(p["failed_optims"]) == 1

        # 3a) 交付平均值（4.4 之外的"交付 (min)/(max)"合并为一个平均值视图）
        assert p["final_us_avg"] == 68.78, f"final_us_avg={p['final_us_avg']}"

        # 3b) 任务启动基准 + 4.4/4.5 新列（相对任务启动的分钟数，精确到分钟）
        assert p["task_start"] == "2026-08-06 00:00", f"task_start={p['task_start']}"
        assert isinstance(p["task_start_ms"], int) and p["task_start_ms"] > 0
        ad = p["adopted_optims"][0]
        assert ad["start_rel_min"] == 2 and ad["end_rel_min"] == 15, f"adopted rel={ad}"
        assert ad["start_time"] == "2026-08-06 00:02" and ad["end_time"] == "2026-08-06 00:15", f"adopted abs={ad}"
        fa = p["failed_optims"][0]
        assert fa["start_rel_min"] == 16 and fa["end_rel_min"] == 20, f"failed rel={fa} (+20 min offset form)"
        assert fa["end_time"] == "2026-08-06 00:20", f"failed abs={fa}"

        # 3c) 趋势结点：按结束时间锚定 + 与 4.4 行按 #N 对应
        assert p["trend"][0]["anchor_rel_min"] == 0, f"entry baseline should anchor at task start: {p['trend'][0]}"
        t1 = [x for x in p["trend"] if x.get("idx") == 1][0]
        assert t1["end_rel_min"] == 15 and t1["end_time"] == "2026-08-06 00:15", f"trend anchor={t1}"
        assert t1["item"] == "F-10" and t1["phase"] == "S4", f"trend not linked to 4.4 row: {t1}"
        assert p["trend"][-1]["end_rel_min"] == 30, f"last trend={p['trend'][-1]}"

        # 4) inputs whitelist covers weight/grad/m/v
        names = [i["name"] for i in data["operator"]["inputs"]]
        assert set(names) == {"weight", "grad", "m", "v"}, f"inputs={names}"

        # 5) fracture point parsed
        assert len(att["fracture_points"]) == 1, "fracture point missing"
        fp = att["fracture_points"][0]
        assert fp["time_ms"] is not None and fp["time_ms"] > 0, "fracture time_ms missing"
        assert fp["report_file"] == "edge_case_op_attempt_01.md", f"report_file={fp['report_file']}"
        # 5a) 归属 agent：整个对话为分析单元，但每条断裂点标注责任 agent
        assert fp["agent_id"] == "subagent_07", f"agent_id={fp['agent_id']}"
        assert fp["agent_kind"] == "subagent", f"agent_kind={fp['agent_kind']}"
        assert fp["agent_role"] == "coder", f"agent_role={fp['agent_role']}"
        # 5b) 标题为现象式（去掉 Issue 前缀）、三类分档、五段证据链、Issue 门禁
        assert fp["title"] == "pypto.x 支持范围未归档", f"title={fp['title']}"
        assert fp["category"] == "缺失", f"category={fp['category']}"
        assert len(fp["evidence_chain"]) == 5, f"evidence={fp['evidence_chain']}"
        assert fp["evidence_chain"][0]["step"] == "触发", fp["evidence_chain"][0]
        # issue #328 门禁：缺失类即使写了"可提单（Requirement）"也不给正式提单资格，
        # 但需求文案与类型标签保留（review R2-14）
        assert fp["issue_ready"] is False and fp["issue_state"] == "待观察", f"issue={fp}"
        assert fp["issue_kind"] == "Requirement", f"issue={fp}"
        assert "补充 x 的取值说明" in fp["issue_advice"], f"issue={fp}"
        assert fp["issue_link"] == "", f"issue={fp}"
        assert fp["minimal_repro"].startswith("未取得"), fp["minimal_repro"]
        cats = {c["category"]: c["total"] for c in data["task"]["fracture_by_category"]}
        assert cats.get("缺失") == 1, f"fracture_by_category={cats}"
        by_agent = data["task"]["fracture_by_agent"]
        assert len(by_agent) == 1 and by_agent[0]["total"] == 1, f"fracture_by_agent={by_agent}"
        # 5a) whole-conversation view: one task, agents + per-session turns
        assert "attempts" not in data, "attempts must not be emitted any more"
        assert data["task"]["sessions"] == 2, f"sessions={data['task']['sessions']}"
        assert len(data["task"]["agents"]) == 2, "agents missing"
        root_agent = [a for a in data["task"]["agents"] if not a["is_subagent"]]
        child_agent = [a for a in data["task"]["agents"] if a["is_subagent"]]
        assert len(root_agent) == 1 and len(child_agent) == 1, f"agents={data['task']['agents']}"
        assert child_agent[0]["parent_id"] == "root_ses", "subagent parent_id missing"
        assert data["task"]["agent_turns"].get("child_ses"), "subagent turns missing"
        # swimlane payload: per-turn raw intervals + whole-session span
        assert child_agent[0]["active_intervals"], "active_intervals missing"
        assert child_agent[0]["span"]["start"] <= child_agent[0]["span"]["end"], "span invalid"
        assert root_agent[0]["max_single_call_tokens"] > 0, "max_single_call_tokens missing"

        # 5b) md content is NOT embedded into the JSON anymore (fetched at runtime)
        assert "report_contents" not in data, "report_contents must not be embedded"

        # 6) schema validation passes on the edge-case dataset
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
        import validate_dashboard_data as vdd
        errs = vdd.validate(data)
        assert not errs, f"validator errors: {errs}"

        # 7) operator.model extracted from fracture env
        assert data["operator"]["model"] == "deepseek-v4-flash", f"model={data['operator']['model']}"
        # 8) totals across the whole conversation
        tot = data["operator"]["totals"]
        assert tot["sessions"] == 2 and tot["wall_sec"] > 0, f"totals={tot}"
        assert tot["tokens"]["total"] > 0, f"totals tokens={tot['tokens']}"
        # 9) artifacts: top-level py/md copied to project, subdir ignored, content NOT embedded
        arts = data.get("artifacts") or []
        names = {a["name"]: a for a in arts}
        assert "edge_case_op_impl.py" in names and "SPEC.md" in names, f"artifacts={names.keys()}"
        assert "ignored.py" not in names, "subdir artifact must be excluded"
        assert names["SPEC.md"]["type"] == "md" and "content" not in names["SPEC.md"]
        assert names["edge_case_op_impl.py"]["type"] == "py"
        assert "content" not in names["edge_case_op_impl.py"], "artifact content must not be embedded"
        # copied into <project>/custom/pto_case/<op>/
        dest = os.path.join(d, "custom", "pto_case", "edge_case_op", "edge_case_op_impl.py")
        assert os.path.isfile(dest), f"artifact not copied to {dest}"

        # 10) fast 预设即 overview+metrics（基础，无需 dfx）
        out_fast = os.path.join(d, "dash_fast.json")
        gdd.generate(d, out_fast, modules="fast")
        fastd = _read_json(out_fast)
        assert fastd["modules"]["enabled"] == ["overview", "metrics"], fastd["modules"]
        assert fastd["task"]["nodes"] == [] and fastd["task"]["agents"] == [], fastd["task"].keys()
        assert fastd["report_links"]["dfx"] == "" and fastd["report_links"]["fracture"] == [], fastd["report_links"]

        # 10b) conversation 预设即 fast 加 conversation
        out_conv = os.path.join(d, "dash_conv.json")
        gdd.generate(d, out_conv, modules="conversation")
        conv = _read_json(out_conv)
        assert conv["modules"]["enabled"] == ["overview", "metrics", "conversation"], conv["modules"]
        assert len(conv["task"]["nodes"]) == 2, conv["task"]["nodes"]

        _log.info("ALL PASS: edge-case generate/validate OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_official_round_trends():
    """Official final-eval JSONs must yield real per-round latency/score/speedup."""
    d = tempfile.mkdtemp(prefix="dash_rounds_")
    try:
        rep = os.path.join(d, "reports")
        os.makedirs(rep)

        def write(name, ts, score, sp, elapsed):
            cases = [{"case_id": f"level4/op_{i + 1}", "elapsed_us": e,
                      "baseline_perf_us": 10.0} for i, e in enumerate(elapsed)]
            doc = {"eval_code": name, "timestamp": ts, "overall_score": score,
                   "operators": [{"cases": cases, "avg_speedup": sp, "score": score}]}
            with open(os.path.join(rep, name + ".json"), "w", encoding="utf-8") as f:
                json.dump(doc, f)

        write("cann_final_eval_20260101_000000", "2026-01-01T00:00:00", 30.0, 0.5, [10.0, 20.0])
        write("cann_final_eval_20260101_010000", "2026-01-01T01:00:00", 40.0, 0.7, [5.0, 15.0])
        write("cann_final_eval_20260101_020000", "2026-01-01T02:00:00", 50.0, 0.9, [5.0, 10.0])
        res = {"source_operator_dir": d,
               "official_report": os.path.join(rep, "cann_final_eval_20260101_020000.json")}
        out = gdd.build_official_round_trends(d, res, None)
        assert set(out) == {"latency", "score", "speedup"}, out.keys()
        assert [p["value"] for p in out["latency"]["points"]] == [15.0, 10.0, 7.5], out["latency"]
        assert [p["value"] for p in out["score"]["points"]] == [30.0, 40.0, 50.0], out["score"]
        assert [p["value"] for p in out["speedup"]["points"]] == [0.5, 0.7, 0.9], out["speedup"]
        _log.info("ALL PASS: official round trends OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_prune_multi_case_synthetic_latency():
    """A 2-point synthetic latency must not be shown as a multi-case trend."""
    perf = {
        "trends": [
            {"key": "latency", "label": "耗时", "unit": "us", "synthetic": True,
             "primary": True, "points": [{"label": "a", "value": 1}, {"label": "b", "value": 2}]},
            {"key": "score", "label": "官方总分", "unit": "分", "synthetic": False,
             "primary": False, "points": [{"label": "a", "value": 10}, {"label": "b", "value": 11}]},
        ],
        "trend": [], "trend_metric": "latency",
    }
    gdd.prune_multi_case_synthetic_latency(perf, 20)
    keys = [s["key"] for s in perf["trends"]]
    assert keys == ["score"], keys
    assert perf["trend_metric"] == "score", perf["trend_metric"]
    assert len(perf["trend"]) == 2, perf["trend"]
    _log.info("ALL PASS: multi-case synthetic latency pruned OK")



def test_task_tool_truncated_input_keeps_dispatch():
    """The export truncates long tool input; task dispatch must still be recovered."""
    msgs = [{"info": {"id": "m1", "role": "assistant", "time": {"created": 1000, "completed": 2000},
                      "tokens": {}},
             "parts": [{"type": "tool", "tool": "task", "callID": "c1",
                        "state": {"status": "completed",
                                  "input": '{"description": "Map x", "subagent_type": "explore", '
                                           '"prompt": "aaaa'}}]}]
    turns = gdd.build_message_turns(msgs)
    disp = turns[0].get("dispatches") or []
    assert disp and disp[0]["description"] == "Map x", disp
    assert disp[0]["subagent_type"] == "explore", disp
    assert turns[0]["subagent"]["name"] == "Map x", turns[0].get("subagent")
    _log.info("ALL PASS: truncated task input dispatch OK")



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    test_official_round_trends()
    test_prune_multi_case_synthetic_latency()
    test_task_tool_truncated_input_keeps_dispatch()
    main()
