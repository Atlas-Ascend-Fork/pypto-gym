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
"""Generate the operator detail pages (概览 / Turns / Context / Trace).

All pages share ONE template (templates/dashboard.html) and the same runtime data
(`operators/<op>/dashboard_data.json`). Each generated page only differs by an
injected `window.__PAGE__`, so the page renders just that view and the top nav
links to its siblings. Nothing is embedded — data/reports/artifacts are fetched
at runtime.

Usage:
    python3 generate_operator_page.py <project_root> [--template <dashboard.html template>]

`build_operator_pages()` is importable: generate_index_page.py calls it so the
directory page never links to detail pages that were not generated (review #25).
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys

from _logutil import configure_logging

_log = logging.getLogger(__name__)

# (page key, output filename)
PAGES = [
    ("overview", "index.html"),
    ("turns", "turns.html"),
    ("context", "context.html"),
]

DEFAULT_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "templates", "dashboard.html")
MD_SHARED = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "templates", "mdrender.js")
MDRENDER_TAG = '<script src="mdrender.js"></script>'


def inline_shared_renderer(html: str) -> str:
    """Replace the shared-renderer <script src> with an inline copy.

    Both page templates reference ONE implementation (templates/mdrender.js) so a
    security fix cannot be applied to only one page (review R2-20); shipped pages
    inline it and stay single static files with no extra request.
    """
    if MDRENDER_TAG not in html:
        return html
    with open(MD_SHARED, "r", encoding="utf-8") as f:
        js = f.read()
    return html.replace(MDRENDER_TAG, "<script>\n" + js + "\n</script>", 1)


def _conversation_enabled(root: str) -> bool:
    """Turns/Context pages are only useful when some operator has conversation data."""
    for p in glob.glob(os.path.join(root, "operators", "*", "dashboard_data.json")):
        d = None
        try:
            with open(p, encoding="utf-8") as _f:
                d = json.load(_f)
        except Exception:
            _log.debug("skip unreadable %s", p)
        if d is None:
            continue
        mods = (d.get("modules") or {}).get("enabled") or []
        if (not mods) or ("conversation" in mods):
            return True
    return False


def build_operator_pages(root: str, template: str | None = None, quiet: bool = False) -> list:
    """Write operators/{index,turns,context}.html; return the paths written."""
    root = os.path.abspath(root)
    tpl = template or DEFAULT_TEMPLATE
    if not os.path.isfile(tpl):
        raise FileNotFoundError(f"template not found: {tpl}")
    if not os.path.isdir(os.path.join(root, "operators")):
        raise FileNotFoundError(f"no operators/ under {root}")
    with open(tpl, "r", encoding="utf-8") as f:
        base = f.read()
    marker = "<head>"
    if marker not in base:
        raise ValueError("template missing <head>")

    out_dir = os.path.join(root, "operators")
    os.makedirs(out_dir, exist_ok=True)
    pages = list(PAGES) if _conversation_enabled(root) else [p for p in PAGES if p[0] == "overview"]
    written = []
    for page, fname in pages:
        html = inline_shared_renderer(base)
        html = html.replace(marker, f'{marker}\n<script>window.__PAGE__="{page}";</script>', 1)
        out_html = os.path.join(out_dir, fname)
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(html)
        written.append(out_html)
        if not quiet:
            _log.info(f"[generate_operator_page] wrote {out_html} (page={page}, "
                      f"{os.path.getsize(out_html)} bytes, no embedded data)")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate the operator detail pages (overview/turns/context/trace).")
    ap.add_argument("project_root", help="dashboard project root (contains operators/*/dashboard_data.json)")
    ap.add_argument("--template", default=None,
                    help="dashboard template path (default <SKILL>/templates/dashboard.html)")
    args = ap.parse_args()
    try:
        build_operator_pages(args.project_root, args.template)
    except (FileNotFoundError, ValueError) as e:
        _log.error(f"ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    configure_logging(_log)
    sys.exit(main())
