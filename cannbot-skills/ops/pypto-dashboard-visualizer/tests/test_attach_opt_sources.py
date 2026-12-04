#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Edge-case test: KB reference resolution + local copy for optimization sources."""
import sys
import logging
import importlib.util
import os
import shutil
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "attach_opt_sources", os.path.join(HERE, "..", "scripts", "attach_opt_sources.py"))
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)


_log = logging.getLogger(__name__)


def _read_json(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return json.load(f)


def _read_text(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return f.read()



def main():
    tmp = tempfile.mkdtemp(prefix="opt_src_")
    kb = os.path.join(tmp, "kb")
    os.makedirs(os.path.join(kb, "patterns"))
    with open(os.path.join(kb, "patterns", "cube-only.md"), "w") as f:
        f.write("# Cube Only\n\nQK and PV are pure Cube contractions accumulated in FP32 Acc.\n")
    with open(os.path.join(kb, "patterns", "online-softmax-tail.md"), "w") as f:
        f.write("# Online Softmax Tail\n\nStreaming running-max softmax across 128-key blocks.\n")
    os.makedirs(os.path.join(kb, "knowledge-cards", "cube"))
    with open(os.path.join(kb, "knowledge-cards", "cube", "cube-09-bf16-operand-downcast.md"), "w") as f:
        f.write("# Cube 09 BF16\n\nDowncast L1/L0 operands while accumulating in FP32.\n")
    project = os.path.join(tmp, "project")
    os.makedirs(project)

    files, dirs = A.walk_kb([kb])
    opt = {"item": "decode V 复用", "phase": "r001", "detail": "", "reason": "", "gain": ""}
    src = {
        "recorded_source": "KB patterns/cube-only.md；另见 online-softmax-tail；missing-card.md",
        "rounds": [{"change": "复用 K 块", "evidence": "x"}],
        "brief": "",
    }
    links = A.attach_kb_links(opt, src, files, dirs, project, ("https://example.com/repo", "master"))

    names = [l["label"] for l in links]
    assert "patterns/cube-only.md" in names, names
    assert "patterns/online-softmax-tail.md" in names, names          # bare card name resolves
    assert not any("missing" in n for n in names), names               # unresolved refs are dropped
    # short knowledge-card id (cube-09 -> cube-09-bf16-...md)
    links_card = A.attach_kb_links({"item": "FP16 操作数", "phase": "r03"},
                                   {"recorded_source": "perf-tune 卡 `cube-09`", "rounds": []},
                                   files, dirs, project, ("", ""))
    assert any(l["label"].endswith("cube-09-bf16-operand-downcast.md") for l in links_card), links_card
    # 2-digit round ids (r01) and 3-digit (r001) both match
    assert A.rounds_in("融合单 kernel（r01）") == ["r01"]
    assert A.ledger_get({"r01": {"id": "r01"}}, "r001")["id"] == "r01"
    # bilingual source classification
    assert "知识库卡片" in A.classify("perf-tune 卡 `cube-09`", ""), A.classify("perf-tune 卡 `cube-09`", "")
    assert "自研假设/实验" in A.classify("自建 profiler 分解", ""), A.classify("自建 profiler 分解", "")
    assert "官方规则/约束" in A.classify("官方反作弊 device_residency_guard", ""), A.classify("官方反作弊 device_residency_guard", "")
    c4 = A.classify("pypto-pro-kernel `references/api/crosscore-sync.md` + 自建探针", "")
    assert "API 参考" in c4 and "自研假设/实验" in c4, c4
    for l in links:
        dest = os.path.join(project, l["path"])
        assert os.path.isfile(dest), f"not copied: {dest}"
        assert l["title"] and l["excerpt"], l
        assert l["kind"] == "模式", l
    # operator-level shared cards (KB_SELECTION / KB_USAGE)
    src_root = os.path.join(tmp, "src")
    os.makedirs(os.path.join(src_root, "design"))
    os.makedirs(os.path.join(src_root, "optimization"))
    with open(os.path.join(src_root, "design", "KB_SELECTION.json"), "w") as f:
        f.write('{"optional_patterns":[{"path":"patterns/cube-only.md","reason":"pure cube"}]}')
    with open(os.path.join(src_root, "optimization", "PERF_ROUND_X.md"), "w") as f:
        f.write("# Round X\n\nrecord\n")
    shared = A.load_operator_kb(os.path.dirname(src_root), src_root, files, dirs, project, ("", ""))
    assert shared and shared[0]["label"] == "patterns/cube-only.md", shared
    assert shared[0]["reason"] == "pure cube", shared[0]
    src2 = {"rounds": [{"id": "r001", "evidence": "source/optimization/PERF_ROUND_X.md"}]}
    A.attach_record_docs(src2, src_root, project)
    assert src2.get("record_docs")[0].get("label") == "PERF_ROUND_X.md", src2
    assert os.path.isfile(os.path.join(project, src2.get("record_docs")[0].get("path"))), src2
    # review #3: credentials must never reach online_url
    assert A.normalize_repo_url("https://user:tok@gitcode.com/x/y.git") == "https://gitcode.com/x/y"
    assert A.normalize_repo_url("https://Qok:abcd1234@gitcode.com/Qok/repo.git?x=1#f") \
        == "https://gitcode.com/Qok/repo"
    assert A.normalize_repo_url("git@gitcode.com:cann/pypto-gym.git") == "https://gitcode.com/cann/pypto-gym"
    assert A.normalize_repo_url("ssh://git@gitcode.com:2222/cann/pypto-gym.git") \
        == "https://gitcode.com/cann/pypto-gym"
    assert A.normalize_repo_url("/local/path") == ""

    # review #23: same-named round records of two operators stay separate
    proj2 = os.path.join(tmp, "project2")
    os.makedirs(proj2)
    for op, body in (("OpA", "A evidence"), ("OpB", "B evidence, longer")):
        src = os.path.join(tmp, "src_" + op, "optimization")
        os.makedirs(src)
        with open(os.path.join(src, "r01.md"), "w") as f:
            f.write(body)
        s_a = {"rounds": [{"id": "r01", "evidence": "optimization/r01.md"}]}
        A.attach_record_docs(s_a, os.path.dirname(src), proj2, op)
        assert s_a.get("record_docs")[0].get("path").startswith(f"reports/optimization/{op}/"), s_a
        assert _read_text(os.path.join(proj2, s_a.get("record_docs")[0].get("path"))) == body
    pa = os.path.join(proj2, "reports", "optimization", "OpA", "optimization", "r01.md")
    pb = os.path.join(proj2, "reports", "optimization", "OpB", "optimization", "r01.md")
    assert _read_text(pa) == "A evidence" and _read_text(pb) == "B evidence, longer"

    shutil.rmtree(tmp, ignore_errors=True)
    _log.info("ALL PASS: attach_opt_sources KB resolution OK")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
