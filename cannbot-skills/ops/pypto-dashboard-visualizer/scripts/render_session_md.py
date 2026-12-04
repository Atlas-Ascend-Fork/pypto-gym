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
"""Render `root_full.json` into the `root_full.md` transcript the fracture-point
detector documents as its file input (review R2-13).

A DB import only produces `root_full.json`, while `pypto-fracture-point-detector`
reads a Markdown transcript (`## User` / `## Assistant` markers, tool blocks) and
uses the JSON only for time anchors. This renderer bridges the two so the DB path
can run the detector without hand-writing a transcript.

Output format (per detector SKILL.md):
  * one `## User` / `## Assistant` section per message, in order
  * `**Created:**` / `**Completed:**` / `**Duration:**` on the header line so the
    detector can build its timeline without opening the JSON
  * reasoning and every tool call as fenced blocks (input + output, truncated)
  * subagent sessions rendered after the root, numbered `subagent_NN` in the same
    order they appear, with their real session id so attribution stays resolvable

Usage:
  python3 render_session_md.py <op_dir> [--attempt attempt_01] [--max-chars 4000]
  python3 render_session_md.py --in <root_full.json> --out <root_full.md>
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import logging
import os
import sys

from _logutil import configure_logging

_log = logging.getLogger(__name__)

TZ_CST = datetime.timezone(datetime.timedelta(hours=8))
DEFAULT_MAX_CHARS = 4000


def fmt_ms(ms) -> str:
    if ms is None:
        return "-"
    try:
        return datetime.datetime.fromtimestamp(int(ms) / 1000, TZ_CST).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return str(ms)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def clip(text, limit) -> str:
    s = "" if text is None else str(text)
    if limit and len(s) > limit:
        return s[:limit] + f"\n… [截断，原文 {len(s)} 字符]"
    return s


def fence(text, lang="") -> str:
    body = "" if text is None else str(text)
    ticks = "```"
    while ticks in body:
        ticks += "`"
    return f"{ticks}{lang}\n{body}\n{ticks}"


def tokens_text(tk) -> str:
    if not isinstance(tk, dict):
        return ""
    parts = []
    for k in ("total", "input", "output", "reasoning", "cache_read", "cache_write"):
        if isinstance(tk.get(k), int) and tk[k]:
            parts.append(f"{k}={tk[k]}")
    return (" · **Tokens:** " + " ".join(parts)) if parts else ""


def render_message(m, limit) -> list:
    info = m.get("info") or {}
    role = str(info.get("role") or "unknown").lower()
    t = info.get("time") or {}
    created, completed = t.get("created"), t.get("completed")
    dur = ""
    if isinstance(created, (int, float)) and isinstance(completed, (int, float)) and completed >= created:
        dur = f" · **Duration:** {(completed - created) / 1000.0:.1f}s"
    head = f"## {'User' if role == 'user' else 'Assistant'}"
    meta = (f"**Created:** {fmt_ms(created)} · **Completed:** {fmt_ms(completed)}{dur}"
            f"{tokens_text(info.get('tokens'))}")
    if info.get("model"):
        meta += f" · **Model:** {info['model']}"
    out = [head, "", meta, ""]
    for p in m.get("parts") or []:
        typ = p.get("type")
        if typ in ("text", "reasoning"):
            txt = clip(p.get("text"), limit)
            if not txt.strip():
                continue
            if typ == "reasoning":
                out += ["### Reasoning", "", fence(txt), ""]
            else:
                out += [txt, ""]
        elif typ == "tool":
            st = p.get("state") or {}
            name = p.get("tool") or st.get("tool") or "?"
            stime = st.get("time") or {}
            status = st.get("status") or ""
            head2 = f"### Tool: {name}"
            meta2 = (f"**Status:** {status or '-'} · **Start:** {fmt_ms(stime.get('start'))}"
                     f" · **End:** {fmt_ms(stime.get('end'))}")
            sid = (st.get("metadata") or {}).get("sessionId") if isinstance(st.get("metadata"), dict) else None
            if sid:
                meta2 += f" · **SubSession:** {sid}"
            out += [head2, "", meta2, ""]
            if st.get("input") is not None:
                inp = st["input"]
                inp = json.dumps(inp, ensure_ascii=False, indent=1) if not isinstance(inp, str) else inp
                out += ["input:", "", fence(clip(inp, limit), "json"), ""]
            if st.get("output") is not None:
                out += ["output:", "", fence(clip(st.get("output"), limit)), ""]
            if st.get("error"):
                out += [f"**Error:** {clip(st.get('error'), 800)}", ""]
    return out


def render_node(node, limit, label="") -> list:
    info = node.get("info") or {}
    out = []
    if label:
        out += [f"# {label}", "",
                f"**Session:** `{info.get('id') or '-'}` · **Title:** {info.get('title') or '-'}"
                f" · **Parent:** `{info.get('parent_id') or '-'}`", "", "---", ""]
    for m in node.get("messages") or []:
        out += render_message(m, limit)
    return out


def render_root(root: dict, limit=DEFAULT_MAX_CHARS) -> str:
    info = root.get("info") or {}
    lines = [f"# Session {info.get('id') or '-'} — {info.get('title') or ''}".rstrip(), "",
             "> 由 render_session_md.py 从 root_full.json 渲染，供 pypto-fracture-point-detector "
             "作为文件输入使用；时间锚点以同目录 root_full.json 为准。", "", "---", ""]
    lines += render_node(root, limit)
    idx = 0
    for child in root.get("children") or []:
        idx += 1
        cinfo = child.get("info") or {}
        role = cinfo.get("title") or cinfo.get("agent") or "subagent"
        lines += ["", "---", ""]
        lines += render_node(child, limit,
                             label=f"subagent_{idx:02d}（{role}）· 会话 `{cinfo.get('id') or '-'}`")
    lines += ["", f"<!-- rendered {idx} subagent session(s) -->", ""]
    return "\n".join(lines)


def find_root_full(op_dir: str, attempt: str | None) -> str | None:
    if attempt:
        p = os.path.join(op_dir, "pypto_sessions", attempt, "root_full.json")
        return p if os.path.isfile(p) else None
    hits = sorted(glob.glob(os.path.join(op_dir, "pypto_sessions", "attempt_*", "root_full.json")))
    return hits[0] if hits else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Render root_full.json into root_full.md for the detector.")
    ap.add_argument("op_dir", nargs="?", help="operator dir containing pypto_sessions/attempt_*/root_full.json")
    ap.add_argument("--attempt", default=None)
    ap.add_argument("--in", dest="inp", default=None, help="explicit root_full.json path")
    ap.add_argument("--out", dest="out", default=None, help="explicit output md path")
    ap.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS,
                    help="truncate each text/tool block to N chars (default 4000)")
    a = ap.parse_args()

    src = a.inp
    if not src:
        if not a.op_dir:
            ap.error("need <op_dir> or --in")
        src = find_root_full(a.op_dir, a.attempt)
    if not src or not os.path.isfile(src):
        _log.error(f"ERROR: root_full.json not found (op_dir={a.op_dir}, attempt={a.attempt})")
        return 2
    root = read_json(src)
    if not root:
        _log.error(f"ERROR: unreadable/empty JSON: {src}")
        return 2
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(src)), "root_full.md")
    text = render_root(root, a.max_chars)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    n_msg = len(root.get("messages") or [])
    n_sub = len(root.get("children") or [])
    _log.info(f"[render_session_md] {src} -> {out} "
              f"({len(text)} chars, root messages={n_msg}, subagents={n_sub})")
    return 0


if __name__ == "__main__":
    configure_logging(_log)
    sys.exit(main())
