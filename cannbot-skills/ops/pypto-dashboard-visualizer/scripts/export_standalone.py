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
"""Export one operator dashboard as a single self-contained HTML.

The normal dashboard fetch()es dashboard_data.json / reports / kb / artifacts at
runtime, which fails when the folder is opened via file://. This exporter embeds
all text assets and installs a tiny fetch shim, so the produced .html can be
downloaded and opened directly (no local server, no sibling files).

Usage:
  python3 export_standalone.py <project_dir> <op_name> [--out <file>]

Example:
  python3 export_standalone.py /path/to/analysis MLA \
      --out /path/to/MLA_dashboard.html
"""
import argparse
import json
import logging
import os
import sys

from _logutil import configure_logging
from _embed_shim import FETCH_SHIM

_log = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "..", "templates", "dashboard.html")
TEXT_EXT = (".md", ".py", ".json", ".txt", ".csv", ".yaml", ".yml", ".toml", ".html", ".js", ".sh")


def read_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def collect(project, op):
    """Embed ONLY what this operator's page can fetch (review #2).

    The previous version walked the whole `reports/`, `kb/` and `custom/` trees, so
    a single-operator file also shipped every other operator's reports and source.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from export_offline_site import operator_references

    emb = {}
    data_rel = f"operators/{op}/dashboard_data.json"
    data_path = os.path.join(project, data_rel)
    if not os.path.isfile(data_path):
        raise ValueError(f"dashboard data not found: {data_path}")
    data_text = read_text(data_path)
    emb[f"{op}/dashboard_data.json"] = data_text
    emb[data_rel] = data_text
    try:
        data = json.loads(data_text)
    except Exception:
        data = {}
    refs = operator_references(data)
    for rel in sorted(refs):
        p = os.path.join(project, rel)
        if not os.path.isfile(p):
            continue
        try:
            if os.path.getsize(p) > 20_000_000:
                continue
            emb[rel] = read_text(p)
        except OSError:
            continue
    return emb


def js_literal(obj):
    text = json.dumps(obj, ensure_ascii=False)
    # Safe inside <script> and around JS line separators.
    return (text.replace("</", "<\\/")
                .replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029"))


def build(project, op, out_path):
    html = read_text(TEMPLATE)
    emb = collect(project, op)
    inject = ("\n<style>#viewnav,.back-home,#md-modal-raw{display:none!important}</style>\n"
              "<script>\n(function(){\n"
              "  window.__EMBED_OP__ = " + js_literal(op) + ";\n"
              "  window.__EMBED_ROOT__ = \"\";\n"
              "  window.__EMBED__ = " + js_literal(emb) + ";\n"
              + FETCH_SHIM + "\n"
              "})();\n</script>\n")
    # Standalone has no ?op= and no sibling operators/ dir.
    html = html.replace(
        'const OP_NAME = (new URLSearchParams(window.location.search)).get("op") || "";',
        'const OP_NAME = (new URLSearchParams(window.location.search)).get("op") || window.__EMBED_OP__ || "";')
    html = html.replace(
        'const ROOT = "../";                                  // operators/ -> project root',
        'const ROOT = (window.__EMBED_ROOT__ != null ? window.__EMBED_ROOT__ : "../");')
    if "</head>" in html:
        html = html.replace("</head>", inject + "</head>", 1)
    else:
        html = inject + html
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    size = os.path.getsize(out_path)
    _log.info(f"[export_standalone] op={op} assets={len(emb)} size={size/1024/1024:.1f}MB -> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("op")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.abspath(a.project), f"{a.op}_dashboard.html")
    try:
        build(os.path.abspath(a.project), a.op, out)
    except ValueError as e:
        _log.error(str(e))
        return 1
    return 0


if __name__ == "__main__":
    configure_logging(_log)
    sys.exit(main())
