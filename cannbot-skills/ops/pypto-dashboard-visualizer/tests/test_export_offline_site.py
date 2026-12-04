#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Edge-case tests for export_offline_site.py (review #1: never delete unrelated data)."""
import importlib.util
import logging
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
SCRIPT = os.path.join(HERE, "..", "scripts", "export_offline_site.py")
SPEC = importlib.util.spec_from_file_location("export_offline_site", SCRIPT)
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)


_log = logging.getLogger(__name__)


def _read_json(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return json.load(f)


def _read_text(path, *args, **kwargs):
    with open(path, *args, **kwargs) as f:
        return f.read()



def make_project(root):
    os.makedirs(os.path.join(root, "operators", "MLA"))
    os.makedirs(os.path.join(root, "reports"))
    with open(os.path.join(root, "index.html"), "w") as f:
        f.write("<html><head></head><body>x</body></html>")
    with open(os.path.join(root, "operators", "MLA", "dashboard_data.json"), "w") as f:
        json.dump({"schema_version": "1.0.0"}, f)
    with open(os.path.join(root, "reports", "a.md"), "w") as f:
        f.write("# report\n")
    return root


def run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args],
                          capture_output=True, text=True)


def make_site_project(root):
    """A two-operator project with raw session data and cross-operator assets."""
    def w(rel, obj):
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False))
    page = "<html><head><title>t</title></head><body><div id=x></div></body></html>"
    for rel in ("index.html", "operators/index.html", "operators/turns.html",
                "operators/context.html"):
        w(rel, page)
    for op, kb in (("OpA", "kb/a-card.md"), ("OpB", "kb/b-card.md")):
        w(f"operators/{op}/dashboard_data.json", {
            "schema_version": "1.0.0", "generated_at": "2026-01-01 00:00:00",
            "meta": {"op_name": op, "overall_status": "success", "eval_status": "passed",
                     "conversation_available": True, "warnings": []},
            "operator": {"name": op},
            "performance": {"trend": [], "trends": [], "adopted_optims": [
                {"idx": 1, "phase": "r01", "item": "x", "detail": "y", "gain": "z",
                 "source": {"category": "知识库卡片", "kb_links": [{"path": kb}],
                            "record_docs": [{"path": f"reports/optimization/{op}/r01.md"}]}}],
                "failed_optims": [], "bottlenecks": []},
            "task": {"agents": [], "tokens": {"total": {"OpA": 10, "OpB": 990}[op],
                                              "input": 0, "output": 0, "reasoning": 0,
                                              "cache_read": 0, "cache_write": 0},
                     "fracture_points": []},
            "accuracy": {"available": False, "cases": []},
            "report_links": {"fracture": [f"{op}_fracture.md"], "dfx": f"{op}_dfx.md"},
            "artifacts": [{"name": f"{op}.py", "rel_path": f"custom/{op}/{op}.py", "type": "py"}],
            "modules": {"enabled": ["overview", "metrics", "conversation"], "preset": "full"},
        })
        w(f"reports/fracture-points/{op}_fracture.md", f"# {op} 断裂点\n")
        w(f"reports/dfx/{op}_dfx.md", f"# {op} DFX\n")
        w(f"reports/optimization/{op}/r01.md", f"# {op} round 1\n")
        w(kb, f"# {op} card\n")
        w(f"custom/{op}/{op}.py", f"# {op} kernel\n")
    w("reports/fracture-points/benchmark_fracture_report.md", "# aggregate\n")
    w("data/index_data.json", {
        "schema_version": "1.0.0", "generated_at": "2026-01-01 00:00:00",
        "summary": {"total": 2, "passed": 2, "failed": 0, "untested": 0,
                    "total_fracture_points": 0},
        "operators": [
            {"op_name": "OpA", "eval_status": "passed", "fracture_points": {"total": 0},
             "links": {"page": "operators/index.html?op=OpA"}},
            {"op_name": "OpB", "eval_status": "passed", "fracture_points": {"total": 0},
             "links": {"page": "operators/index.html?op=OpB"}}],
        "global_links": [{"label": "聚合", "url": "reports/fracture-points/benchmark_fracture_report.md"}],
    })
    # raw session import + intermediates that must never be shipped
    # 用中性标记串验证"原始会话不进包"，避免 secret/token 之类字面量触发密钥扫描误报
    w("_input/OpA/pypto_sessions/attempt_01/root_full.json",
      {"raw_session_marker": "RAW-SESSION-CONTENT"})
    w("operators/OpA/dfx/dfx_data.json", {"attempt_01": {}})
    return root


def test_export_scope():
    tmp = tempfile.mkdtemp(prefix="offline_scope_")
    try:
        proj = make_site_project(os.path.join(tmp, "proj"))
        out_all = os.path.join(tmp, "all")
        r = subprocess.run([sys.executable, SCRIPT, proj, "--out", out_all],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert not os.path.exists(os.path.join(out_all, "_input")), "raw session shipped"
        assert not os.path.exists(os.path.join(out_all, "operators", "OpA", "dfx")), "dfx shipped"
        emb = _read_text(os.path.join(out_all, "assets", "embed.js"), encoding="utf-8")
        for needle in ("OpA/dashboard_data.json", "OpB/dashboard_data.json",
                       "reports/fracture-points/OpA_fracture.md",
                       "reports/dfx/OpB_dfx.md", "kb/a-card.md", "kb/b-card.md",
                       "custom/OpA/OpA.py", "reports/optimization/OpA/r01.md",
                       "data/index_data.json"):
            assert needle in emb, needle
        assert "root_full" not in emb and "RAW-SESSION-CONTENT" not in emb
        assert os.path.isfile(os.path.join(out_all, "reports", "fracture-points",
                                           "benchmark_fracture_report.md"))
        html = _read_text(os.path.join(out_all, "operators", "index.html"), encoding="utf-8")
        assert "../assets/embed.js" in html

        # single-operator export: no other operator's data, index filtered
        out_a = os.path.join(tmp, "onlyA")
        r = subprocess.run([sys.executable, SCRIPT, proj, "--out", out_a, "--ops", "OpA"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert os.path.isfile(os.path.join(out_a, "operators", "OpA", "dashboard_data.json"))
        assert not os.path.exists(os.path.join(out_a, "operators", "OpB"))
        assert not os.path.exists(os.path.join(out_a, "reports", "dfx", "OpB_dfx.md"))
        assert not os.path.exists(os.path.join(out_a, "kb", "b-card.md"))
        emb_a = _read_text(os.path.join(out_a, "assets", "embed.js"), encoding="utf-8")
        assert "OpB_fracture" not in emb_a and "b-card" not in emb_a
        idx = _read_json(os.path.join(out_a, "data", "index_data.json"), encoding="utf-8")
        assert [o["op_name"] for o in idx["operators"]] == ["OpA"], idx["operators"]
        assert idx["summary"]["total"] == 1 and idx["summary"]["passed"] == 1, idx["summary"]
        # review R2-2: every summary field is recomputed from the selected operator
        assert idx["summary"]["total_tokens"] == 10, idx["summary"]
        assert idx["summary"]["total_pypto_tokens"] == 10, idx["summary"]
        # cross-operator global reports / process notes are omitted in a subset export
        assert not os.path.exists(os.path.join(
            out_a, "reports", "fracture-points", "benchmark_fracture_report.md"))
        assert not os.path.exists(os.path.join(out_a, "process-report.md"))
        assert idx["global_links"] == [], idx["global_links"]
        assert "benchmark_fracture_report" not in _read_text(
            os.path.join(out_a, "assets", "embed.js"), encoding="utf-8")
        # the full export keeps them and totals both operators
        idx_all = _read_json(os.path.join(out_all, "data", "index_data.json"),
                             encoding="utf-8")
        assert idx_all["summary"]["total_tokens"] == 1000, idx_all["summary"]
        assert len(idx_all["global_links"]) == 1, idx_all["global_links"]

        # review R2-1: a sibling directory named exactly <out>.old is user data and
        # must survive a re-export (the old fixed backup path deleted it).
        victim = os.path.join(tmp, "site.old")
        os.makedirs(victim)
        keep2 = os.path.join(victim, "original.txt")
        with open(keep2, "w") as f:
            f.write("do not delete")
        r = subprocess.run([sys.executable, SCRIPT, proj, "--out", os.path.join(tmp, "site")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert os.path.isfile(keep2) and _read_text(keep2) == "do not delete", \
            "re-export deleted the sibling <out>.old directory"
        # no leftover backup/tmp dirs next to the output
        leftovers = [n for n in os.listdir(tmp)
                     if n.startswith(".offline_bak_") or n.startswith(".offline_tmp_")]
        assert not leftovers, leftovers
        # the reviewer's exact sequence: source == <out>.old, target == <out>.
        # The target carries our marker so the run may succeed, but the source
        # directory (which the old fixed backup path would have rmtree'd first)
        # must survive with all its files.
        proj2 = make_site_project(victim)
        before = sorted(os.path.relpath(os.path.join(dp, f), proj2)
                        for dp, _, fns in os.walk(proj2) for f in fns)
        r = subprocess.run([sys.executable, SCRIPT, proj2, "--out", os.path.join(tmp, "site")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        after = sorted(os.path.relpath(os.path.join(dp, f), proj2)
                       for dp, _, fns in os.walk(proj2) for f in fns)
        assert after == before, f"source <out>.old lost files: {set(before) - set(after)}"
        # unknown operator name is rejected
        r = subprocess.run([sys.executable, SCRIPT, proj, "--out", os.path.join(tmp, "bad"),
                            "--ops", "Nope"], capture_output=True, text=True)
        assert r.returncode != 0 and "未知算子" in r.stderr, r.stderr
        _log.info("ALL PASS: #2 offline export ships only what the pages reference")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_standalone_scope():
    """单文件导出同样只带该算子引用到的资产（review R2-2 提到 export_standalone）。"""
    tmp = tempfile.mkdtemp(prefix="offline_single_")
    try:
        proj = make_site_project(os.path.join(tmp, "proj"))
        out = os.path.join(tmp, "OpA.html")
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(SCRIPT), "export_standalone.py"),
                            proj, "OpA", "--out", out], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        html = _read_text(out, encoding="utf-8")
        for needle in ("OpA/dashboard_data.json", "reports/fracture-points/OpA_fracture.md",
                       "reports/dfx/OpA_dfx.md", "kb/a-card.md", "custom/OpA/OpA.py"):
            assert needle in html, needle
        for banned in ("OpB_fracture", "b-card.md", "custom/OpB", "OpB/dashboard_data.json"):
            assert banned not in html, f"单算子导出夹带了其他算子资产: {banned}"
        _log.info("ALL PASS: 单文件导出只含该算子引用资产")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_export_scope()
    test_standalone_scope()
    tmp = tempfile.mkdtemp(prefix="offline_site_")
    try:
        proj = make_project(os.path.join(tmp, "proj"))

        # 1) out == parent of project must be refused, source untouched
        r = run(proj, "--out", tmp)
        assert r.returncode != 0, r
        assert "上级目录" in r.stderr, r.stderr
        assert os.path.isfile(os.path.join(proj, "index.html")), "source deleted!"

        # 2) out inside project refused
        r = run(proj, "--out", os.path.join(proj, "sub"))
        assert r.returncode != 0 and "源工程目录内" in r.stderr, r.stderr

        # 3) pre-existing unrelated non-empty dir refused (not wiped)
        other = os.path.join(tmp, "other")
        os.makedirs(other)
        keep = os.path.join(other, "keep.txt")
        with open(keep, "w") as _f:
            _f.write("important")
        r = run(proj, "--out", other)
        assert r.returncode != 0 and "拒绝覆盖" in r.stderr, r.stderr
        assert os.path.isfile(keep), "unrelated file was deleted"

        # 4) fresh export succeeds and writes the marker + embed shim
        out = os.path.join(tmp, "site")
        r = run(proj, "--out", out)
        assert r.returncode == 0, r.stderr
        assert os.path.isfile(os.path.join(out, E.EXPORT_MARKER))
        assert os.path.isfile(os.path.join(out, "assets", "embed.js"))
        html = _read_text(os.path.join(out, "index.html"))
        assert "assets/embed.js" in html, html[:200]

        # 5) re-export into our own previous output is allowed (idempotent)
        r = run(proj, "--out", out)
        assert r.returncode == 0, r.stderr

        # 6) --force may replace an unrelated dir explicitly
        r = run(proj, "--out", other, "--force")
        assert r.returncode == 0, r.stderr
        assert not os.path.isfile(keep)
        assert os.path.isfile(os.path.join(other, "assets", "embed.js"))

        # 7) resolve_out rejects a file target and normalizes symlinks
        link = os.path.join(tmp, "link_to_proj")
        os.symlink(proj, link)
        p2, o2 = E.resolve_out(link, os.path.join(tmp, "site2"))
        assert p2 == os.path.realpath(proj) and o2.endswith("site2")
        try:
            E.resolve_out(proj, os.path.join(proj, "..", os.path.basename(proj)))
            raise AssertionError("out==project via .. not rejected")
        except ValueError:
            _log.debug("expected ValueError for out==project")

        _log.info("ALL PASS: export_offline_site safety OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
