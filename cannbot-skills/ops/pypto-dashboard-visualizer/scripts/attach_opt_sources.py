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
"""Attach "source / knowledge location" to each adopted/failed optimization in
dashboard_data.json, using the operator's optimization ledger as the single
authoritative record.

Why: the dashboard tables only carry idx/phase/item/gain. The provenance of each
optimization (self-derived hypothesis vs coordinator review vs API reference vs
knowledge card) lives in optimization_ledger_final.json / 全部轮次摘要.csv, keyed
by round id (r002, r003, ...). Round ids already appear in the phase text
(e.g. "结构（r002）"), so we join on them.

Ledger lookup order:
  1. --ledger <file|dir> (explicit; dir may contain the ledger file)
  2. <op_dir>/optimization/
  3. <op_dir>/../optimization/   (operator package root often holds it)
  4. <op_dir>/../../optimization/
  5. --custom <dir> (+ its parents) /optimization/
  6. <op_dir>/optimization_ledger_final.json etc. (flat)

Usage:
  python3 attach_opt_sources.py <op_dir> <dashboard_data.json> \
      [--ledger <path>] [--custom <dir>] [--kb-root <dir>] \
      [--repo-url <url>] [--repo-branch <branch>] [--source-root <op source dir>]
"""
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys

_log = logging.getLogger(__name__)

LEDGER_NAMES = ("optimization_ledger_final.json", "全部轮次摘要.csv")


def _ledger_in_dir(d):
    for n in LEDGER_NAMES:
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    # also allow <d>/optimization/<name>
    for n in LEDGER_NAMES:
        p = os.path.join(d, "optimization", n)
        if os.path.isfile(p):
            return p
    return None


def find_ledger(op_dir, ledger_arg=None, custom_dir=None):
    if ledger_arg:
        if os.path.isdir(ledger_arg):
            p = _ledger_in_dir(ledger_arg)
            if p:
                return p
            cands = (sorted(glob.glob(
                os.path.join(ledger_arg, "**", "optimization_ledger_final.json"),
                recursive=True))
                + sorted(glob.glob(
                    os.path.join(ledger_arg, "**", "全部轮次摘要.csv"),
                    recursive=True)))
            return cands[0] if cands else None
        return ledger_arg if os.path.isfile(ledger_arg) else None
    bases = [op_dir, os.path.dirname(op_dir), os.path.dirname(os.path.dirname(op_dir))]
    if custom_dir:
        bases += [custom_dir, os.path.dirname(custom_dir), os.path.dirname(os.path.dirname(custom_dir))]
    for b in bases:
        p = _ledger_in_dir(b)
        if p:
            return p
    return None


def load_ledger(path):
    """Return {round_id: member_dict} from the ledger JSON (preferred) or CSV."""
    by_id = {}
    if not path or not os.path.isfile(path):
        return by_id
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as _f:
            d = json.load(_f)
        for m in d.get("members") or []:
            rid = m.get("id")
            if rid:
                by_id[rid] = m
        if by_id:
            return by_id
    import csv
    with open(path, encoding="utf-8-sig") as _f:
        _rows = list(csv.DictReader(_f))
    for row in _rows:
        rid = (row.get("id") or "").split("-")[0]
        if rid:
            by_id.setdefault(rid, {
                "id": rid,
                "change": row.get("change", ""),
                "source": row.get("source", ""),
                "evidence": row.get("evidence", ""),
                "audited_effect_and_limits": row.get("audited_effect_and_limits", ""),
                "kept": row.get("kept_or_reverted", ""),
                "source_attribution_limit": row.get("source_attribution_limit", ""),
            })
    return by_id


# ---------------------------------------------------------------------------
# 知识库（KB）来源定位
# ---------------------------------------------------------------------------
KB_TEXT_EXT = (".md", ".py", ".json", ".txt")
KB_KIND = {"patterns": "模式", "playbooks": "手册", "references": "参考",
           "constraints": "约束", "examples": "样例", "samples": "样例"}
KB_REF_RE = re.compile(r"(?<![\w./-])((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:md|py|json|txt))(?![\w])")
KB_TICK_RE = re.compile(r"`([^`]+)`")
KB_NAME_RE = re.compile(r"\b([a-z][a-z0-9]*(?:[-_][a-z0-9]+){1,5})\b")


def walk_kb(roots):
    """Index KB files/dirs by basename and by relpath. Returns (files, dirs)."""
    files, dirs = {}, {}
    for root in roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            continue
        root_name = os.path.basename(root.rstrip("/"))
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules", ".next")]
            rel = os.path.relpath(dp, root)
            if rel != ".":
                dirs.setdefault(os.path.basename(dp), []).append((root_name, rel, dp))
            for fn in fns:
                if not fn.lower().endswith(KB_TEXT_EXT):
                    continue
                abs_p = os.path.join(dp, fn)
                try:
                    if os.path.getsize(abs_p) > 2_000_000:
                        continue
                except OSError:
                    continue
                rel_f = fn if rel == "." else os.path.join(rel, fn)
                files.setdefault(fn, []).append((root_name, rel_f.replace(os.sep, "/"), abs_p))
    return files, dirs


def _kb_meta(path):
    """First heading as title, first readable paragraph as excerpt (<=160 chars)."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as _f:
            lines = _f.read().splitlines()
    except OSError:
        return "", ""
    i = 0
    if lines and lines[0].strip() == "---":
        for j in range(1, len(lines)):
            if lines[j].strip() == "---":
                i = j + 1
                break
    title, excerpt = "", ""
    in_fence = False
    for line in lines[i:]:
        t = line.strip()
        if t.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not t:
            continue
        if not title and t.startswith("#"):
            title = re.sub(r"^#+\s*", "", t).strip()
            continue
        if t.startswith(("#", "|", ">", "!", "[", "//", "/*", "*", "-")) and not excerpt:
            continue
        if not excerpt and len(t) >= 8:
            excerpt = re.sub(r"[`*_\[\]]", "", t)
            excerpt = re.sub(r"\s+", " ", excerpt)
            if len(excerpt) > 160:
                excerpt = excerpt[:160] + "…"
    return title, excerpt


def _resolve_ref(tok, files, dirs):
    tok = (tok or "").strip().strip("`").strip("()（）,，;；。 ")
    tok = tok.lstrip("./")
    if not tok:
        return None
    if tok.lower().endswith(KB_TEXT_EXT):
        cands = files.get(os.path.basename(tok)) or []
        for c in cands:
            if c[1].endswith(tok) or tok.endswith(c[1]):
                return c
        return cands[0] if cands else None
    # bare card name (e.g. `online-softmax-tail`) -> try known text extensions
    for ext in (".md", ".py", ".json"):
        cands = files.get(tok + ext) or []
        if cands:
            return cands[0]
    # knowledge-card short id (cube-09 -> cube-09-bf16-operand-downcast.md;
    # mem-04/05 -> mem-04-...md). Only prefix match, never arbitrary substring.
    for base in ([tok] if "/" not in tok else [tok.split("/")[0]]):
        if len(base) < 5:
            continue
        for fn in sorted(files):
            if re.match(rf"^{re.escape(base)}(?:[-_.]|$)", fn, re.I):
                return files[fn][0]
    # sample directory reference, only for distinctive names
    if ("_" in tok or "/" in tok) and len(tok) >= 6:
        cands = dirs.get(os.path.basename(tok)) or []
        for _root, rel, abs_dir in cands:
            for name in ("README.md", "readme.md", "index.md"):
                p = os.path.join(abs_dir, name)
                if os.path.isfile(p):
                    return (_root, (rel + "/" + name).replace(os.sep, "/"), p)
            for fn in sorted(os.listdir(abs_dir)):
                p = os.path.join(abs_dir, fn)
                if fn.lower().endswith(".md") and os.path.isfile(p):
                    return (_root, (rel + "/" + fn).replace(os.sep, "/"), p)
    return None


def _find_git_root(path):
    p = os.path.abspath(path)
    while p != "/":
        if os.path.isdir(os.path.join(p, ".git")):
            return p
        p = os.path.dirname(p)
    return None


def normalize_repo_url(url):
    """Public https base of a git remote, WITHOUT credentials (review #3).

    `git remote get-url origin` may return `https://user:token@host/path.git`;
    that string used to end up in `online_url` inside dashboard_data.json and was
    shipped with the site / offline bundle. Only scheme, host, optional port and
    path survive; userinfo, query and fragment are dropped, and non-https schemes
    are rewritten to https (ssh/scp form) or rejected.
    """
    from urllib.parse import urlsplit, urlunsplit

    url = (url or "").strip()
    if not url:
        return ""
    if url.startswith("git@"):                      # scp-like: git@host:path
        host, _, path = url[4:].partition(":")
        url = f"https://{host}/{path}"
    elif url.startswith("ssh://"):
        url = re.sub(r"^ssh://[^@/]*@?([^:/]+)(:\d+)?/", r"https://\1/", url)
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http"):
        return ""
    host = (parts.hostname or "").lower()
    if not host:
        return ""
    port = f":{parts.port}" if parts.port and parts.port != 443 else ""
    path = parts.path
    if path.endswith(".git"):
        path = path[:-4]
    path = "/" + path.strip("/") if path.strip("/") else ""
    return urlunsplit(("https", host + port, path, "", ""))


def _repo_web_base(repo_root, repo_url_arg=None, branch_arg=None):
    if not repo_root:
        return "", ""
    url = repo_url_arg
    if not url:
        try:
            url = subprocess.check_output(
                [shutil.which("git") or "git", "-C", repo_root, "remote", "get-url", "origin"],
                stderr=subprocess.DEVNULL, timeout=3).decode().strip()
        except Exception:
            url = ""
    url = normalize_repo_url(url)
    branch = branch_arg
    if not branch:
        try:
            ref = subprocess.check_output(
                [shutil.which("git") or "git", "-C", repo_root, "symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
                stderr=subprocess.DEVNULL, timeout=3).decode().strip()
            branch = ref.split("/", 1)[-1] if "/" in ref else ref
        except Exception:
            branch = "master"
    return url, branch or "master"


def _default_kb_roots(explicit):
    roots = []
    if explicit:
        for r in explicit.split(os.pathsep):
            if r and os.path.isdir(r):
                roots.append(r)
    env = os.environ.get("PYTO_KB_ROOTS", "")
    for r in env.split(os.pathsep):
        if r and os.path.isdir(r):
            roots.append(r)
    here = os.path.dirname(os.path.abspath(__file__))
    ops = os.path.dirname(os.path.dirname(here))
    for name in ("pypto-pro-op-kb", "pypto-pro-kernel", "pypto-op-knowledge",
                 "pypto-pro-op-perf-tune/references", "pypto-op-perf-tune/references",
                 "pypto-pro-op-perf-tune/references/knowledge-cards",
                 "pypto-op-perf-tune/references/knowledge-cards"):
        p = os.path.join(ops, name)
        if os.path.isdir(p):
            roots.append(p)
    seen, out = set(), []
    for r in roots:
        a = os.path.abspath(r)
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def project_root_from_dash(dash):
    p = os.path.abspath(dash)
    op_dir = os.path.dirname(p)
    if os.path.basename(os.path.dirname(op_dir)) == "operators":
        return os.path.dirname(os.path.dirname(op_dir))
    return os.path.dirname(op_dir)


def attach_kb_links(opt, source, files, dirs, project_root, repo_base):
    text = " ".join(str(opt.get(k, "")) for k in ("phase", "item", "detail", "reason", "gain"))
    text += " " + str(source.get("recorded_source", "")) + " " + str(source.get("brief", ""))
    for r in source.get("rounds") or []:
        text += " " + str(r.get("change", "")) + " " + str(r.get("evidence", ""))

    tokens = set(KB_REF_RE.findall(text))
    tokens.update(t for t in KB_TICK_RE.findall(text) if t and len(t) >= 6)
    # bare multi-part names (online-softmax-tail / decode_attention_gqa); the
    # resolver only keeps tokens that actually exist in the KB index
    tokens.update(t for t in KB_NAME_RE.findall(text) if len(t) >= 6)
    links, seen = [], set()
    ordered = sorted(tokens, key=lambda t: text.lower().find(t.lower()))
    for tok in ordered:
        hit = _resolve_ref(tok, files, dirs)
        if not hit:
            continue
        root_name, rel, abs_p = hit
        if abs_p in seen:
            continue
        seen.add(abs_p)
        dest_rel = os.path.join(root_name, rel).replace(os.sep, "/")
        dest = os.path.join(project_root, "kb", dest_rel)
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if (not os.path.isfile(dest)) or os.path.getsize(dest) != os.path.getsize(abs_p):
                shutil.copy2(abs_p, dest)
        except OSError:
            continue
        title, excerpt = _kb_meta(abs_p)
        kind = KB_KIND.get(rel.split("/")[0], "参考")
        online = ""
        rel_repo = ""
        repo_root = _find_git_root(abs_p)
        if repo_root and repo_base[0]:
            rel_repo = os.path.relpath(abs_p, repo_root).replace(os.sep, "/")
            if not rel_repo.startswith(".."):
                online = f"{repo_base[0]}/blob/{repo_base[1]}/{rel_repo}"
        links.append({
            "label": rel,
            "kind": kind,
            "title": title or os.path.basename(rel),
            "excerpt": excerpt,
            "path": "kb/" + dest_rel,
            "online_url": online,
            "repo_path": rel_repo,
        })
        if len(links) >= 6:
            break
    return links


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_operator_kb(op_dir, source_root, kb_files, kb_dirs, project_root, repo_base):
    """Operator-level knowledge cards from design/KB_SELECTION.json + KB_USAGE.json.
    These are shared by the whole implementation (not specific to one round), so
    every optimization source page still has a library entry to open.
    """
    bases = [op_dir, source_root, os.path.dirname(op_dir)]
    entries = {}
    for base in bases:
        if not base:
            continue
        for name in ("KB_SELECTION.json", "KB_USAGE.json"):
            d = _read_json(os.path.join(base, "design", name))
            if not d:
                continue
            for it in d.get("optional_patterns") or []:
                rel = (it.get("path") or "").strip()
                if rel:
                    entries.setdefault(rel, {})["reason"] = it.get("reason", "")
            for it in d.get("invariants") or []:
                rel = (it.get("reference") or "").strip()
                if not rel:
                    continue
                e = entries.setdefault(rel, {})
                st = ((it.get("implementation") or {}).get("status") or "").strip()
                if st:
                    e.setdefault("status", set()).add(st)
    cards, seen = [], set()
    for rel, meta in entries.items():
        hit = _resolve_ref(rel, kb_files, kb_dirs)
        if not hit:
            continue
        root_name, rel_f, abs_p = hit
        if abs_p in seen:
            continue
        seen.add(abs_p)
        dest_rel = os.path.join(root_name, rel_f).replace(os.sep, "/")
        dest = os.path.join(project_root, "kb", dest_rel)
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if (not os.path.isfile(dest)) or os.path.getsize(dest) != os.path.getsize(abs_p):
                shutil.copy2(abs_p, dest)
        except OSError:
            continue
        title, excerpt = _kb_meta(abs_p)
        status = meta.get("status") or set()
        st_txt = " / ".join(sorted(status)) if status else ""
        online, rel_repo = "", ""
        repo_root = _find_git_root(abs_p)
        if repo_root and repo_base[0]:
            rel_repo = os.path.relpath(abs_p, repo_root).replace(os.sep, "/")
            if not rel_repo.startswith(".."):
                online = f"{repo_base[0]}/blob/{repo_base[1]}/{rel_repo}"
        cards.append({
            "label": rel_f,
            "kind": KB_KIND.get(rel_f.split("/")[0], "参考"),
            "title": title or os.path.basename(rel_f),
            "excerpt": excerpt,
            "path": "kb/" + dest_rel,
            "online_url": online,
            "repo_path": rel_repo,
            "reason": meta.get("reason", ""),
            "status": st_txt,
        })
        if len(cards) >= 12:
            break
    return cards


def attach_record_docs(source, source_root, project_root, op_name=""):
    """Copy every round record (.md) referenced by the ledger into
    <project>/reports/optimization/<op>/ and attach clickable links.

    The flat `reports/optimization/<basename>` layout let two operators with a
    same-named `r01.md` overwrite (or silently reuse) each other's evidence
    (review #23), so the operator name and the original relative path are kept.
    Comparison is by content hash, not size.
    """
    if not source_root:
        return
    import hashlib
    op_seg = re.sub(r"[^\w.-]+", "_", str(op_name or "operator")).strip("_") or "operator"
    docs, seen = [], set()
    for r in source.get("rounds") or []:
        ev = str(r.get("evidence", ""))
        for tok in re.split(r"[；;，,]", ev):
            m = re.search(r"([^\s；;，,]+\.md)", tok)
            if not m:
                continue
            rel = m.group(1).strip()
            for prefix in ("source/", "./"):
                if rel.startswith(prefix):
                    rel = rel[len(prefix):]
            p = os.path.join(source_root, rel)
            if not os.path.isfile(p):
                continue
            base = os.path.basename(p)
            if base in seen:
                continue
            seen.add(base)
            rel_in = os.path.relpath(p, source_root).replace(os.sep, "/")
            dest_rel = os.path.join("reports", "optimization", op_seg, rel_in)
            dest = os.path.join(project_root, dest_rel)
            try:
                with open(p, "rb") as fsrc:
                    src_hash = hashlib.sha256(fsrc.read()).hexdigest()
                dst_hash = ""
                if os.path.isfile(dest):
                    with open(dest, "rb") as fdst:
                        dst_hash = hashlib.sha256(fdst.read()).hexdigest()
                if src_hash != dst_hash:
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.copy2(p, dest)
            except OSError:
                continue
            docs.append({"label": base, "path": dest_rel.replace(os.sep, "/"),
                         "op": op_seg, "source_path": rel_in,
                         "round": r.get("id", "")})
    if docs:
        source["record_docs"] = docs


def classify(source_text, item_text):
    """Bilingual source classification (CN ledgers use 卡/cube-09/自建/profiler)."""
    raw = source_text or ""
    s = raw.lower()
    i = (item_text or "").lower()
    cats = []
    if "coordinator review" in s or "协调者" in raw or "评审建议" in raw:
        cats.append("协调者评审建议")
    is_api_ref = ("api reference" in s or "references/" in s or "reference/" in s
                  or "pypto-pro-kernel" in s or "pypto-pro-op-kb" in s)
    if is_api_ref:
        cats.append("API 参考")
    is_skill_prose = ("skill prose" in s or "skill" in s
                      or "正文" in raw or "优化方法" in raw)
    if is_skill_prose:
        cats.append("Skill 正文/优化方法")
    is_diag = ("diagnos" in s or "ablation" in s or "诊断" in raw or "消融" in raw)
    if is_diag:
        cats.append("诊断/消融")
    is_kb_card = ("perf-tune" in s or "knowledge card" in s or "知识卡" in raw
                  or re.search(r"(?:^|[\s`（(])(?:cube|pipe|mem|sync|vec|vector|schedule|roofline)-\d", s)
                  or re.search(r"\b卡\s*`?[a-z]+-\d", raw))
    if is_kb_card:
        cats.append("知识库卡片")
    hyp_keywords = ("own ", "hypothesis", "sweep", "question", "follow-up",
                    "extension", "first implementation", "profiler", "benchmark",
                    "microbench", "probe", "自建", "自研", "假设", "实验",
                    "微基准", "探针", "代价模型")
    for kw in hyp_keywords:
        if kw in s:
            cats.append("自研假设/实验")
            break
    is_official = ("官方" in raw or "反作弊" in raw or "精度规则" in raw
                   or "constraint" in s or "device_residency_guard" in s)
    if is_official:
        cats.append("官方规则/约束")
    if not cats:
        cats.append("作者记录")
    # r003 packs two things: TW sweep (self) + fma form (API reference)
    if "fma" in i and "API 参考" in cats:
        return "API 参考"
    return " + ".join(dict.fromkeys(cats))


def rounds_in(text):
    return sorted(set(re.findall(r"\br\d{2,3}\b", text or "")))


def ledger_get(ledger, rid):
    if rid in ledger:
        return ledger[rid]
    m = re.fullmatch(r"r(\d+)", rid or "")
    if not m:
        return None
    n = int(m.group(1))
    for cand in (f"r{n:02d}", f"r{n:03d}"):
        if cand in ledger:
            return ledger[cand]
    return None


def build_source(opt, ledger):
    text = " ".join(str(opt.get(k, "")) for k in ("phase", "item", "detail", "reason"))
    rids = rounds_in(text)
    rounds, sources, briefs = [], [], []
    caveat = ("来源为作者在台账中的自述记录（ledger），未独立核实是否使用了某个具体知识卡片；"
              "证据目录为原始工作区路径，本机可能不可访问。")
    for rid in rids:
        m = ledger_get(ledger, rid)
        if not m:
            rounds.append({"id": rid, "missing": True})
            continue
        ev_paths = [{"path": e.get("path", ""), "exists": bool(e.get("exists"))}
                    for e in (m.get("resolved_evidence") or [])]
        rounds.append({
            "id": rid,
            "change": m.get("change", ""),
            "evidence": m.get("evidence", ""),
            "resolved_evidence": ev_paths,
            "kept": m.get("kept", ""),
        })
        if m.get("source"):
            sources.append(m["source"])
        if m.get("audited_effect_and_limits"):
            briefs.append(m["audited_effect_and_limits"])
    if not ledger:
        return {"category": "未找到优化台账", "recorded_source": "", "rounds": [],
                "brief": "", "caveat": "未找到 optimization_ledger_final.json / 全部轮次摘要.csv，无法注入来源。"}
    category = classify(" ; ".join(sources), opt.get("item", ""))
    if any(k in category for k in ("知识库", "API 参考", "Skill 正文")):
        caveat = ("来源为作者在台账中的记录；知识卡片/API 链接按文中引用定位，"
                  "未独立核实实际使用范围与采纳程度。")
    return {
        "category": category,
        "recorded_source": " ; ".join(dict.fromkeys(sources)),
        "rounds": rounds,
        "brief": " ".join(dict.fromkeys(briefs)),
        "caveat": caveat,
    }


KEPT_TRUE = ("true", "yes", "y", "kept", "adopted", "保留", "已采纳", "采纳")
KEPT_FALSE = ("false", "no", "n", "reverted", "rejected", "回退", "否决", "未采纳")


def rows_from_ledger(ledger):
    """Build 4.4/4.5 style rows from the ledger itself (review R2-10).

    When the operator has a valid ledger but no parsed 4.4/4.5 tables (e.g. only an
    assembled DFX report exists, or the report uses another table shape), the
    dashboard used to show two empty optimization tables even though the ledger had
    every round. Rows are derived from ledger members so the page still lists what
    was tried, kept or reverted; `from_ledger` marks the provenance.
    """
    adopted, failed = [], []
    for i, (rid, m) in enumerate(sorted(ledger.items()), 1):
        if not isinstance(m, dict):
            continue
        change = str(m.get("change") or "").strip()
        kept_raw = str(m.get("kept") or m.get("kept_or_reverted") or "").strip().lower()
        is_kept = (kept_raw in KEPT_TRUE) if kept_raw else True
        brief = str(m.get("audited_effect_and_limits") or m.get("evidence") or "").strip()
        row = {
            "idx": i,
            "phase": f"台账 {rid}",
            "item": (change.split("：")[0].split(":")[0][:60] or rid),
            "detail": change,
            "from_ledger": True,
            "round_id": rid,
        }
        if is_kept:
            row["gain"] = brief
            adopted.append(row)
        else:
            row["reason"] = brief
            failed.append(row)
    for rows in (adopted, failed):
        for i, r in enumerate(rows, 1):
            r["idx"] = i
    return adopted, failed


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        _log.info(__doc__)
        return 2
    op_dir, dash = args[0], args[1]
    ledger_arg = custom_dir = kb_root_arg = repo_url = repo_branch = source_root = None
    i = 2
    while i < len(args):
        if args[i] == "--ledger" and i + 1 < len(args):
            ledger_arg = args[i + 1]
            i += 2
        elif args[i] == "--custom" and i + 1 < len(args):
            custom_dir = args[i + 1]
            i += 2
        elif args[i] == "--kb-root" and i + 1 < len(args):
            kb_root_arg = args[i + 1]
            i += 2
        elif args[i] == "--repo-url" and i + 1 < len(args):
            repo_url = args[i + 1]
            i += 2
        elif args[i] == "--repo-branch" and i + 1 < len(args):
            repo_branch = args[i + 1]
            i += 2
        elif args[i] == "--source-root" and i + 1 < len(args):
            source_root = args[i + 1]
            i += 2
        else:
            i += 1
    lpath = find_ledger(op_dir, ledger_arg, custom_dir)
    ledger = load_ledger(lpath) if lpath else {}
    with open(dash, encoding="utf-8") as _f:
        data = json.load(_f)
    perf = data.setdefault("performance", {})
    op_name = ((data.get("meta") or {}).get("op_name")
               or (data.get("operator") or {}).get("name")
               or os.path.basename(os.path.abspath(op_dir).rstrip("/")))
    project_root = project_root_from_dash(dash)
    if not source_root:
        res = _read_json(os.path.join(op_dir, "result.json"))
        source_root = res.get("source_operator_dir") or res.get("source_dir") or ""
    kb_roots = _default_kb_roots(kb_root_arg)
    kb_files, kb_dirs = walk_kb(kb_roots) if kb_roots else ({}, {})
    repo_base = _repo_web_base(_find_git_root(os.path.abspath(__file__)), repo_url, repo_branch)
    shared = load_operator_kb(op_dir, source_root, kb_files, kb_dirs, project_root, repo_base) if kb_roots else []
    # 两张优化表都空但台账有内容时，用台账建行（review R2-10）
    if ledger and not (perf.get("adopted_optims") or []) and not (perf.get("failed_optims") or []):
        led_adopted, led_failed = rows_from_ledger(ledger)
        if led_adopted or led_failed:
            perf["adopted_optims"] = led_adopted
            perf["failed_optims"] = led_failed
            _log.info(f"[attach_opt_sources] 4.4/4.5 表格缺失，按台账建 "
                      f"{len(led_adopted)} 条采纳 / {len(led_failed)} 条失败")
    n = kb_n = 0
    for key in ("adopted_optims", "failed_optims"):
        for opt in perf.get(key) or []:
            src = build_source(opt, ledger)
            if kb_files or kb_dirs:
                src["kb_links"] = attach_kb_links(opt, src, kb_files, kb_dirs, project_root, repo_base)
                kb_n += len(src["kb_links"])
                if shared:
                    src["kb_shared"] = shared
            attach_record_docs(src, source_root, project_root, op_name)
            opt["source"] = src
            n += 1
    with open(dash, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    _log.info(f"[attach_opt_sources] ledger={lpath or 'NOT FOUND'} rounds={len(ledger)} "
              f"annotated={n} kb_links={kb_n} kb_shared={len(shared)} "
              f"kb_roots={len(kb_roots)} source_root={source_root or '-'} -> {dash}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
