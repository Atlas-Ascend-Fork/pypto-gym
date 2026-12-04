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
"""Export a dashboard project as a portable folder that works over file://.

The folder keeps the normal multi-page structure (directory index -> operator
overview / turns / context), but every asset the pages fetch at runtime is
embedded in one shared `assets/embed.js` and served by a fetch shim. No local
HTTP server is needed: double-click index.html and navigate normally.

Only what the selected pages actually reference is exported (review #2): the raw
session import (`_input/`), `dfx/` intermediates and operators you did not select
stay out of the bundle.

Usage:
  python3 export_offline_site.py <project_dir> [--out <dir>] [--zip]
                                 [--ops A,B] [--force] [--no-raw]

Output defaults to <project_dir>_offline (a sibling, never inside the source).
"""
import argparse
import datetime
import json
import logging
import os
import shutil
import sys
import tempfile
import zipfile

from _logutil import configure_logging
from _embed_shim import FETCH_SHIM

_log = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TEXT_EXT = (".md", ".py", ".json", ".txt", ".csv", ".yaml", ".yml", ".toml")
EXPORT_MARKER = ".offline_export.json"
MAX_EMBED_BYTES = 20_000_000
# page templates that get the shim injected -> script src (relative to that page)
PAGES = {
    "index.html": "assets/embed.js",
    "operators/index.html": "../assets/embed.js",
    "operators/turns.html": "../assets/embed.js",
    "operators/context.html": "../assets/embed.js",
}


def read_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


# --------------------------------------------------------------------------- #
# what the pages actually reference
# --------------------------------------------------------------------------- #
def _add(refs, rel):
    rel = str(rel or "").strip().lstrip("./")
    if rel and not rel.startswith(("http://", "https://", "/", "#")):
        refs.add(rel.replace(os.sep, "/"))


def operator_references(data: dict) -> set:
    """Every project-relative path one operator page can fetch (review #2)."""
    refs = set()
    rl = data.get("report_links") or {}
    for f in (rl.get("fracture") or []):
        _add(refs, f"reports/fracture-points/{f}")
    _add(refs, f"reports/dfx/{rl.get('dfx')}") if rl.get("dfx") else None
    for a in (data.get("artifacts") or []):
        _add(refs, a.get("rel_path"))
    perf = data.get("performance") or {}
    for key in ("adopted_optims", "failed_optims"):
        for row in (perf.get(key) or []):
            src = row.get("source") or {}
            for k in ("kb_links", "kb_shared", "record_docs"):
                for it in (src.get(k) or []):
                    _add(refs, it.get("path"))
    return refs


def list_operators(project):
    ops_dir = os.path.join(project, "operators")
    if not os.path.isdir(ops_dir):
        return []
    return sorted(d for d in os.listdir(ops_dir)
                  if os.path.isfile(os.path.join(ops_dir, d, "dashboard_data.json")))


def operator_files(project, op):
    """The operator's own data file plus every asset its page can fetch."""
    rel = f"operators/{op}/dashboard_data.json"
    p = os.path.join(project, rel)
    if not os.path.isfile(p):
        return {}
    try:
        data = json.loads(read_text(p))
    except Exception:
        data = {}
    out = {rel: p}
    for r in sorted(operator_references(data)):
        fp = os.path.join(project, r)
        if os.path.isfile(fp):
            out[r] = fp
    return out


GLOBAL_REPORTS = ("reports/fracture-points/benchmark_fracture_report.md",
                  "reports/fracture-points/README.md")


def collect_bundle_files(project, ops, all_ops, keep_raw=True):
    """Files to put in the bundle: selected operators + only what they reference.

    A subset export (--ops) must not carry other operators' data, nor global
    reports / process notes that summarise every operator (review R2-2): those
    cannot be scoped per operator, so they are omitted and the directory page is
    rebuilt from the bundle contents instead of being filtered afterwards.
    """
    subset = set(ops) != set(all_ops)
    files = {}
    for rel in PAGES:
        p = os.path.join(project, rel)
        if os.path.isfile(p):
            files[rel] = p
    for op in ops:
        files.update(operator_files(project, op))
    if not subset:
        for rel in GLOBAL_REPORTS:
            p = os.path.join(project, rel)
            if os.path.isfile(p):
                files[rel] = p
        if keep_raw:
            p = os.path.join(project, "process-report.md")
            if os.path.isfile(p):
                files["process-report.md"] = p
    return files, subset


def embed_from_bundle(root, ops):
    """Embed map built from the bundle itself, so page and file never disagree."""
    emb = {}
    for cur, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("assets", ".git", "__pycache__")]
        for fn in names:
            if not fn.lower().endswith(TEXT_EXT) or fn == EXPORT_MARKER:
                continue
            p = os.path.join(cur, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            try:
                if os.path.getsize(p) > MAX_EMBED_BYTES:
                    continue
                emb[rel] = read_text(p)
            except OSError:
                continue
    for op in ops:      # the operator page fetches its data relative to operators/
        rel = f"operators/{op}/dashboard_data.json"
        if rel in emb:
            emb[f"{op}/dashboard_data.json"] = emb[rel]
    return emb


# --------------------------------------------------------------------------- #
# safe output handling (review #1)
# --------------------------------------------------------------------------- #
def resolve_out(project, out, force=False):
    """Validate --out so the exporter can never delete the source or unrelated data."""
    project = os.path.realpath(project)
    out = os.path.realpath(out)
    if not os.path.isdir(project):
        raise ValueError(f"ERROR: project not found: {project}")
    if out == project:
        raise ValueError("ERROR: --out 不能等于源工程目录")
    if out.startswith(project + os.sep):
        raise ValueError("ERROR: --out 不能位于源工程目录内（会自我包含）")
    if project.startswith(out + os.sep):
        raise ValueError(f"ERROR: --out 不能是源工程的上级目录（会删除源工程）: {out}")
    if os.path.exists(out):
        if not os.path.isdir(out):
            raise ValueError(f"ERROR: --out 已存在且不是目录: {out}")
        if not os.path.isfile(os.path.join(out, EXPORT_MARKER)) and not force:
            raise ValueError(
                f"ERROR: 目标目录已存在且不是本工具生成的导出目录，拒绝覆盖: {out}\n"
                f"       换一个 --out，或确认内容可丢弃后加 --force")
    return project, out


def unique_sibling_path(parent, prefix):
    """A path under `parent` that does not exist yet (never a fixed `.old` name).

    A fixed `<out>.old` backup let a source directory that happened to be named
    that way be deleted before the copy (review R2-1). Every temporary/backup
    path we create is unique, and cleanup only ever touches paths we created.
    """
    fd, path = tempfile.mkstemp(prefix=prefix, dir=parent)
    os.close(fd)
    os.remove(path)
    return path


def swap_in(tmp_dir, out):
    """Atomically replace `out` with the freshly built `tmp_dir` (same filesystem).

    Both the temporary build dir and the backup dir are unique paths created by
    this call, so rollback/cleanup can never touch user data.
    """
    backup = None
    if os.path.exists(out):
        backup = unique_sibling_path(os.path.dirname(out) or ".", ".offline_bak_")
        os.replace(out, backup)
    try:
        os.replace(tmp_dir, out)
    except OSError:
        if backup and os.path.exists(backup) and not os.path.exists(out):
            os.replace(backup, out)   # restore the previous export
            backup = None
        raise
    finally:
        if backup and os.path.exists(backup):
            shutil.rmtree(backup, ignore_errors=True)


# --------------------------------------------------------------------------- #
# bundle assembly
# --------------------------------------------------------------------------- #
def write_embed(root, emb):
    assets = os.path.join(root, "assets")
    os.makedirs(assets, exist_ok=True)
    payload = (json.dumps(emb, ensure_ascii=False)
                    .replace("</", "<\\/")
                    .replace("\u2028", "\\u2028")
                    .replace("\u2029", "\\u2029"))
    js = ("/* offline dashboard shim: the assets this site fetches are embedded here. */\n"
          "(function(){\n"
          "  window.__EMBED__ = " + payload + ";\n"
          + FETCH_SHIM + "\n"
          "})();\n")
    with open(os.path.join(assets, "embed.js"), "w", encoding="utf-8") as f:
        f.write(js)


def inject(root):
    for rel, src in PAGES.items():
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            continue
        html = read_text(p)
        tag = f'<script src="{src}"></script>'
        if tag in html:
            continue
        html = html.replace("</head>", tag + "\n</head>", 1) if "</head>" in html else tag + "\n" + html
        with open(p, "w", encoding="utf-8") as f:
            f.write(html)


def rebuild_index(root):
    """Recompute data/index_data.json from the operators actually in the bundle.

    Filtering the source index left every summary field (tokens, durations,
    fracture breakdown) counting operators that were not exported; rebuilding it
    with the generator's own aggregation keeps the directory page consistent.
    """
    try:
        from generate_index_page import build_index
    except ImportError:
        sys.path.insert(0, HERE)
        from generate_index_page import build_index
    index = build_index(root)
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    with open(os.path.join(root, "data", "index_data.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return index


def assemble(project, root, ops, all_ops, keep_raw=True):
    """Copy the bundle into `root`, rebuild its index, then embed everything."""
    files, subset = collect_bundle_files(project, ops, all_ops, keep_raw)
    for rel, src in files.items():
        dst = os.path.join(root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    index = rebuild_index(root)
    emb = embed_from_bundle(root, ops)
    write_embed(root, emb)
    inject(root)
    return emb, subset, index


def write_marker(root, project, ops, n_assets):
    with open(os.path.join(root, EXPORT_MARKER), "w", encoding="utf-8") as f:
        json.dump({"tool": "pypto-dashboard-visualizer/export_offline_site.py",
                   "source_project": project, "operators": list(ops), "assets": n_assets,
                   "generated_at": datetime.datetime.now(
                       datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")},
                  f, ensure_ascii=False, indent=2)


def make_zip(out):
    zpath = out.rstrip("/") + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for root, dirs, files in os.walk(out):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for fn in files:
                p = os.path.join(root, fn)
                z.write(p, os.path.relpath(p, os.path.dirname(out)))
    _log.info(f"[export_offline_site] zip={os.path.getsize(zpath)/1024/1024:.1f}MB -> {zpath}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--out")
    ap.add_argument("--ops", default=None, help="comma-separated operator names (default: all)")
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--no-raw", action="store_true", help="不额外复制 process-report.md")
    ap.add_argument("--force", action="store_true",
                    help="允许覆盖一个没有本工具标记的已存在目录（内容会被替换）")
    a = ap.parse_args()
    project = os.path.realpath(a.project.rstrip("/"))
    out = os.path.realpath(a.out or (project + "_offline"))
    try:
        project, out = resolve_out(project, out, a.force)
    except ValueError as e:
        _log.error(str(e))
        return 1

    available = list_operators(project)
    if not available:
        _log.error(f"ERROR: {project}/operators/*/dashboard_data.json 不存在，请先生成看板")
        return 1
    if a.ops:
        want = [x.strip() for x in a.ops.split(",") if x.strip()]
        unknown = [x for x in want if x not in available]
        if unknown:
            _log.error(f"ERROR: 未知算子 {unknown}；可选：{available}")
            return 1
        ops = want
    else:
        ops = available

    parent = os.path.dirname(out) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".offline_tmp_", dir=parent)
    try:
        emb, subset, index = assemble(project, tmp, ops, available, keep_raw=not a.no_raw)
        write_marker(tmp, project, ops, len(emb))
        swap_in(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    sm = index.get("summary") or {}
    _log.info(f"[export_offline_site] ops={','.join(ops)}{'（子集，已省略跨算子全局报告）' if subset else ''} "
              f"assets={len(emb)} tokens={sm.get('total_tokens')} -> {out}")
    if a.zip:
        make_zip(out)
    return 0


if __name__ == "__main__":
    configure_logging(_log)
    sys.exit(main())
