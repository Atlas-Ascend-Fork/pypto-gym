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
"""Import one opencode conversation (root session + all subagent children)
directly from opencode.db into the ``pypto_sessions/attempt_01/root_full.json``
tree consumed by pypto-session-dfx-report / pypto-dashboard-visualizer.

This removes the dependency on a pre-exported root_full.json: the DB already
stores per-message time/tokens and per-part tool state/times.

Usage:
    python3 import_opencode_db.py --db ~/.local/share/opencode/opencode.db \
        --session-id <id|latest> --out <op_dir> [--op-name NAME] [--minimal-result]
    python3 import_opencode_db.py --db ... --list

Then:
    python3 ../pypto-session-dfx-report/scripts/extract_dfx.py <op_dir>
    python3 generate_dashboard_data.py <op_dir> --out <project>/operators/<op>/dashboard_data.json

Note: benchmark-only data (result.json perf/official reports/fracture-points/
optimization ledger) is not in the DB; pass it separately or use
--minimal-result for a conversation-only dashboard.
"""
import argparse
import datetime
import json
import logging
import os
import re
import sqlite3
import sys

_log = logging.getLogger(__name__)

TZ = datetime.timezone(datetime.timedelta(hours=8))


def fmt(ms):
    if ms is None:
        return ""
    return datetime.datetime.fromtimestamp(ms / 1000, TZ).isoformat()


def load_json(s, default=None):
    try:
        return json.loads(s)
    except Exception:
        return default


# PRAGMA 不支持绑定参数，表名只能拼进语句；因此严格白名单校验，
# 只接受本工具用到的三张表，杜绝 SQL 拼接风险（静态检查注入类规则）。
ALLOWED_TABLES = ("session", "message", "part")


def table_cols(cur, table):
    """Column names of one whitelisted opencode.db table."""
    if table not in ALLOWED_TABLES:
        raise ValueError(f"unsupported table: {table!r} (allowed: {', '.join(ALLOWED_TABLES)})")
    return [r[1] for r in cur.execute(f'PRAGMA table_info("{table}")')]


def pick(row, cols, *names):
    for n in names:
        if n in cols and row.get(n) is not None:
            return row[n]
    return None


def list_roots(cur, cols, limit=20):
    rows = cur.execute(
        "SELECT * FROM session WHERE parent_id IS NULL OR parent_id = '' "
        "ORDER BY time_created DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        sid = d.get("id")
        n = cur.execute("SELECT COUNT(*) FROM message WHERE session_id = ?", (sid,)).fetchone()[0]
        out.append((sid, d.get("title") or "", d.get("agent") or "", n, d.get("time_created")))
    return out


def op_name_from_title(title, fallback_id="", explicit=None):
    """Operator name for a DB import: --op-name wins, else the session title
    slugified, else the session id. Shared with plan_pipeline so the plan and the
    import always agree (review R2-9).
    """
    if explicit:
        return explicit
    return re.sub(r"[^\w.-]+", "_", (title or "").strip()).strip("_")[:60] or (fallback_id or "")


def resolve_root_session(conn, s_cols, session_id="latest"):
    """Pick the root session to import — the ONE rule shared with the planner.

    `latest` means "the newest root session that actually has messages"; the
    planner used to take the newest root by timestamp while the importer skipped
    empty ones, so an empty latest session made the plan name the dashboard after
    one session and fill it with another (review R2-9). Returns
    (session_id, title, message_count) or (None, "", 0).
    """
    if session_id and session_id != "latest":
        row = conn.execute("SELECT * FROM session WHERE id = ?", (session_id,)).fetchone()
        if not row:
            return None, "", 0
        d = dict(zip(s_cols, row))
        n = conn.execute("SELECT COUNT(*) FROM message WHERE session_id = ?",
                         (session_id,)).fetchone()[0]
        return session_id, (d.get("title") or ""), n
    for sid, title, _agent, n, _tc in list_roots(conn, s_cols, limit=50):
        if n > 0:
            return sid, title, n
    return None, "", 0


def build_tree(conn, root_id):
    s_cols = table_cols(conn, "session")
    rows = conn.execute("SELECT * FROM session").fetchall()
    sessions = {}
    children = {}
    for r in rows:
        d = dict(zip(s_cols, r))
        sid = d.get("id")
        sessions[sid] = d
        pid = d.get("parent_id") or None
        if pid:
            children.setdefault(pid, []).append(sid)
    if root_id not in sessions:
        raise ValueError(f"session not found: {root_id}")

    def messages_of(sid):
        out = []
        m_rows = conn.execute(
            "SELECT id, data, time_created FROM message WHERE session_id = ? ORDER BY time_created",
            (sid,)).fetchall()
        for mid, mdata, mtc in m_rows:
            md = load_json(mdata, {}) or {}
            parts = []
            for (pdata,) in conn.execute(
                    "SELECT data FROM part WHERE message_id = ? ORDER BY time_created", (mid,)):
                pd = load_json(pdata, {}) or {}
                if pd:
                    parts.append(pd)
            info = {
                "id": mid,
                "role": md.get("role") or "unknown",
                "agent": md.get("agent"),
                "modelID": md.get("modelID") or ((md.get("model") or {}).get("modelID")
                                                 if isinstance(md.get("model"), dict) else None),
                "providerID": md.get("providerID"),
                "time": md.get("time") or {"created": mtc},
                "tokens": md.get("tokens") or {},
            }
            if md.get("finish"):
                info["finish"] = md["finish"]
            out.append({"info": info, "parts": parts})
        return out

    def build(sid):
        d = sessions[sid]
        child_ids = sorted(children.get(sid, []),
                           key=lambda x: sessions[x].get("time_created") or 0)
        child_nodes = []
        for c in child_ids:
            child_nodes.append(build(c))
        node = {
            "info": {
                "id": sid,
                "parent_id": d.get("parent_id") or None,
                "title": d.get("title") or "",
                "agent": d.get("agent") or "",
                "directory": d.get("directory") or "",
                "time": {"created": d.get("time_created"), "updated": d.get("time_updated")},
            },
            "messages": messages_of(sid),
            "children": child_nodes,
        }
        return node

    return build(root_id)


def all_message_times(node):
    lo = hi = None
    for m in node.get("messages") or []:
        t = (m.get("info") or {}).get("time") or {}
        c, e = t.get("created"), t.get("completed")
        if c is not None:
            lo = c if lo is None else min(lo, c)
        if e is not None:
            hi = e if hi is None else max(hi, e)
    for c in node.get("children") or []:
        l2, h2 = all_message_times(c)
        if l2 is not None:
            lo = l2 if lo is None else min(lo, l2)
        if h2 is not None:
            hi = h2 if hi is None else max(hi, h2)
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description="Import one opencode session tree as root_full.json")
    ap.add_argument("--db", default=os.path.expanduser("~/.local/share/opencode/opencode.db"))
    ap.add_argument("--session-id", default="latest", help="root session id or 'latest'")
    ap.add_argument("--out", help="op_dir to write (pypto_sessions/attempt_01/root_full.json)")
    ap.add_argument("--op-name", default=None)
    ap.add_argument("--minimal-result", action="store_true",
                    help="write a minimal result.json when absent (conversation-only dashboard)")
    ap.add_argument("--list", action="store_true", help="list recent root sessions and exit")
    args = ap.parse_args()

    if not os.path.isfile(args.db):
        raise SystemExit(f"db not found: {args.db}")
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=1")
    s_cols = table_cols(conn, "session")
    if args.list:
        for sid, title, agent, n, tc in list_roots(conn, s_cols):
            _log.info(f"{sid}\tmsgs={n}\t{fmt(tc)}\t{agent}\t{title[:60]}")
        return 0

    root_id, root_title, root_msgs = resolve_root_session(conn, s_cols, args.session_id)
    if not root_id:
        raise SystemExit(f"no root session with messages (session-id={args.session_id})")
    if args.session_id not in ("latest", root_id):
        raise SystemExit(f"session not found: {args.session_id}")
    if not args.out:
        raise SystemExit("--out is required")

    tree = build_tree(conn, root_id)
    conn.close()
    out_dir = os.path.join(args.out, "pypto_sessions", "attempt_01")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "root_full.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(tree, f, ensure_ascii=False)

    title = (tree["info"].get("title") or root_title or "").strip()
    op_name = op_name_from_title(title, root_id, args.op_name)
    res_path = os.path.join(args.out, "result.json")
    # A stale minimal result from a previous session must not survive a re-import:
    # it is refreshed whenever it does not belong to the session just imported.
    stale = False
    if args.minimal_result and os.path.isfile(res_path):
        try:
            with open(res_path, encoding="utf-8") as _f:
                prev = json.load(_f)
        except Exception:
            prev = {}
        prev_sid = prev.get("source_session_id") or prev.get("case_id")
        stale = bool(prev) and prev.get("level") == "session" and prev_sid != root_id
        if stale:
            _log.info(f"NOTE: 覆盖上一次会话遗留的 result.json（{prev_sid} -> {root_id}）")
    if args.minimal_result and (not os.path.isfile(res_path) or stale):
        lo, hi = all_message_times(tree)
        res = {
            "op_name": op_name,
            "case_id": root_id,
            "source_session_id": root_id,
            "source_session_title": title,
            "level": "session",
            "overall_status": "completed",
            "pypto_status": "completed",
            "verifier_status": "",
            "started_at": fmt(lo),
            "finished_at": fmt(hi),
            "perf_task_start": fmt(lo),
            "pypto_duration_sec": round((hi - lo) / 1000.0, 1) if lo and hi else None,
            "correctness": None,
            "perf_message": "",
            "pypto_artifacts": {},
        }
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)

    nodes = 1 + len(tree.get("children") or [])
    msgs = len(tree.get("messages") or []) + sum(len(c.get("messages") or []) for c in tree.get("children") or [])
    _log.info(f"OK: {out} (session={root_id}, nodes={nodes}, messages={msgs}, op_name={op_name})")
    if args.minimal_result:
        _log.info(f"result.json: {res_path if os.path.isfile(res_path) else 'kept existing'}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        sys.exit(main())
    except ValueError as e:
        _log.error(str(e))
        sys.exit(2)
