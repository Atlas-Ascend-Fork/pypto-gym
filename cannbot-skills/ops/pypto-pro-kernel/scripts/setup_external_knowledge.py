#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Locate and verify the external knowledge source prepared by the installer.

The knowledge repository is a declared dependency of the
``pypto-pro-op-orchestrator`` plugin, not of this Skill. The plugin installer
clones it under ``<project>/.cannbot/dependencies/<plugin>/cannbot-knowledge``
and runs its own ``install.sh consumer``, which writes ``.cannbot/knowledge.env``
and builds the retrieval index. This script only resolves that installation and
reports whether it can be queried.

It never downloads, installs dependencies or rebuilds an index: a missing or
unusable installation is reported as ``skipped`` so the kernel skill continues
without the external source. Re-run the plugin installer, or set an existing
checkout with ``CANNBOT_KNOWLEDGE_ROOT`` / ``--root``, to repair it.

Resolution order:
  1. ``--root``
  2. ``CANNBOT_KNOWLEDGE_ROOT``
  3. the nearest ``.cannbot/knowledge.env`` from the project directory upward
  4. ``<project>/.cannbot/dependencies/*/cannbot-knowledge``
  5. legacy read-only checkouts: ``<project>/.opencode/cannbot-knowledge`` and
     ``<project>/cannbot-knowledge``

Examples:
  python3 scripts/setup_external_knowledge.py --list-sources
  python3 scripts/setup_external_knowledge.py --check
  python3 scripts/setup_external_knowledge.py --root /path/to/cannbot-knowledge --json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    cli: str
    index_path: str
    root_env: str
    plugin: str


SOURCES = {
    "cannbot-knowledge": Source(
        name="cannbot-knowledge",
        url="https://gitcode.com/cann/cannbot-knowledge.git",
        cli=".agents/skills/knowledge-query/scripts/knowledge_query.py",
        index_path="artifacts/indexes/knowledge.sqlite3",
        root_env="CANNBOT_KNOWLEDGE_ROOT",
        plugin="pypto-pro-op-orchestrator",
    ),
}

DEFAULT_SOURCE = "cannbot-knowledge"

LOGGER = logging.getLogger("setup_external_knowledge")


class _StdoutHandler(logging.StreamHandler):
    """Write to the current stdout so redirected output stays observable."""

    def emit(self, record):
        self.stream = sys.stdout
        super().emit(record)


def log(message=""):
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    if not LOGGER.handlers:
        handler = _StdoutHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        LOGGER.addHandler(handler)
    LOGGER.info(message)


def run(command, cwd=None, timeout=None):
    try:
        completed = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, "", str(error)
    return completed.returncode, completed.stdout.strip(), completed.stderr.strip()


def tail(text, limit=300):
    """Collapse a diagnostic to one line and keep its trailing characters."""
    collapsed = " ".join(str(text or "").split())
    return collapsed[-limit:]


def git_commit(root):
    code, out, _ = run(["git", "-C", str(root), "rev-parse", "HEAD"])
    return out if code == 0 else None


def is_knowledge_root(root, source):
    root = Path(root)
    if not root.is_dir():
        return False
    if not (root / "knowledge").is_dir():
        return False
    if not (root / "governance" / "schemas" / "registries.yaml").is_file():
        return False
    return (root / source.cli).is_file()


def project_env_value(path, key):
    """Return ``key`` from a shell-style environment file, or ``None``."""
    try:
        content = Path(path).read_text(encoding="utf-8")
        tokens = shlex.split(content, comments=True, posix=True)
    except (OSError, ValueError):
        return None
    prefix = f"{key}="
    for token in tokens:
        if token.startswith(prefix):
            return token.split("=", 1)[1]
    return None


def resolve_root(project, source, explicit=None):
    """Return (root, origin). ``root`` is None when nothing usable exists."""

    def found(candidate, origin):
        path = Path(candidate).expanduser()
        if is_knowledge_root(path, source):
            return path.resolve(), origin
        return None, origin

    if explicit:
        return found(explicit, "--root")
    configured = os.environ.get(source.root_env)
    if configured:
        return found(configured, source.root_env)
    for parent in (project, *project.parents):
        config = parent / ".cannbot" / "knowledge.env"
        if not config.is_file():
            continue
        value = project_env_value(config, source.root_env)
        if value:
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = config.parent / candidate
            return found(candidate, str(config))
        break
    for candidate in sorted(project.glob(f".cannbot/dependencies/*/{source.name}")):
        if is_knowledge_root(candidate, source):
            return candidate.resolve(), "installed dependency"
    for legacy in (project / ".opencode" / source.name, project / source.name):
        if is_knowledge_root(legacy, source):
            return legacy.resolve(), "legacy checkout"
    return None, None


def verify_index(root, source):
    """Return (status, detail). Query stays read-only."""
    root = Path(root)
    index = root / source.index_path
    if not index.is_file():
        return "skipped", f"missing retrieval index: {index}"
    cli = root / source.cli
    python = os.environ.get("CANNBOT_PYTHON") or sys.executable or "python3"
    code, out, err = run(
        [python, str(cli), "--knowledge-root", str(root), "discover", "--json"],
        cwd=str(root),
        timeout=300,
    )
    if code != 0:
        return "skipped", "discover failed: " + tail(err or out)
    try:
        payload = json.loads(out)
    except ValueError:
        return "skipped", "discover did not return JSON"
    if payload.get("schema_version") != "knowledge-discovery.v1":
        return "skipped", "discover did not report knowledge-discovery.v1"
    if not isinstance(payload.get("cards"), int) or payload["cards"] < 0:
        return "skipped", "discover did not report a card count"
    fingerprint = (payload.get("index") or {}).get("content_fingerprint")
    return "ok", {"cards": payload["cards"], "index": str(index), "fingerprint": fingerprint}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=sorted(SOURCES))
    parser.add_argument("--list-sources", action="store_true")
    parser.add_argument("--root", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument(
        "--check",
        action="store_true",
        help="accepted for compatibility; every run is read-only",
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def list_sources():
    for name, item in sorted(SOURCES.items()):
        log(f"{name}\t{item.url}")


def skipped_payload(source, project, root, origin, steps, reasons, repair):
    payload = {
        "source": source.name,
        "status": "skipped",
        "root": str(root) if root is not None else None,
        "project": str(project),
        "steps": steps,
        "reasons": reasons,
        "repair": repair,
    }
    if origin is not None:
        payload["origin"] = origin
    return payload


def ready_payload(source, project, root, origin, steps, detail):
    python = os.environ.get("CANNBOT_PYTHON") or sys.executable or "python3"
    return {
        "source": source.name,
        "status": "ok",
        "root": str(root),
        "origin": origin,
        "project": str(project),
        "opencode": (project / ".opencode").is_dir(),
        "commit": git_commit(root),
        "cli": {
            "python": python,
            "script": str(root / source.cli),
            "usage": f"{python} {root / source.cli} --knowledge-root {root}",
        },
        "index": detail,
        "steps": steps,
        "reasons": {},
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.list_sources:
        list_sources()
        return 0

    source = SOURCES[args.source]
    project = Path(args.project or ".").expanduser().resolve()
    root, origin = resolve_root(project, source, args.root)
    steps, reasons = {}, {}
    strict_exit = 2 if args.strict else 0

    if root is None:
        steps["resolve"] = "skipped"
        reasons["resolve"] = "no installed cannbot-knowledge checkout"
        payload = skipped_payload(
            source,
            project,
            None,
            None,
            steps,
            reasons,
            f"re-run the {source.plugin} installer, or set {source.root_env}",
        )
        emit(payload, args.json)
        return strict_exit

    steps["resolve"] = "ok"
    status, detail = verify_index(root, source)
    steps["index"] = "ok" if status == "ok" else "skipped"
    if status != "ok":
        reasons["index"] = detail
        payload = skipped_payload(
            source,
            project,
            root,
            origin,
            steps,
            reasons,
            f"re-run the {source.plugin} installer to prepare the index",
        )
        emit(payload, args.json)
        return strict_exit

    emit(ready_payload(source, project, root, origin, steps, detail), args.json)
    return 0


def emit(payload, as_json):
    if as_json or not sys.stdout.isatty():
        log(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    log(f"{payload['source']}: {payload['status']}")
    if payload.get("root"):
        log(f"  root: {payload['root']}")
    for key, value in payload.get("reasons", {}).items():
        log(f"  {key}: {value}")
    if payload.get("repair"):
        log(f"  repair: {payload['repair']}")


if __name__ == "__main__":
    raise SystemExit(main())
