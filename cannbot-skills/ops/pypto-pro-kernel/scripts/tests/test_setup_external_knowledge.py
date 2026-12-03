#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression tests for the read-only external knowledge resolver."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

MODULE_PATH = Path(__file__).resolve().parents[1] / "setup_external_knowledge.py"
spec = importlib.util.spec_from_file_location("kernel_external_knowledge", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

SOURCE = module.SOURCES["cannbot-knowledge"]

DISCOVER = """#!/usr/bin/env python3
import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("--knowledge-root")
parser.add_argument("command")
parser.add_argument("--json", action="store_true")
args = parser.parse_args()
print(json.dumps({
    "schema_version": "knowledge-discovery.v1",
    "root": args.knowledge_root,
    "cards": 5,
    "index": {"content_fingerprint": "abc"},
}))
"""


def make_root(base, *, with_index=True, with_cli=True):
    root = Path(base) / "cannbot-knowledge"
    (root / "knowledge").mkdir(parents=True)
    (root / "governance" / "schemas").mkdir(parents=True)
    registries = root / "governance" / "schemas" / "registries.yaml"
    registries.write_text("platforms: {}\n", encoding="utf-8")
    if with_cli:
        cli = root / ".agents" / "skills" / "knowledge-query" / "scripts"
        cli.mkdir(parents=True)
        (cli / "knowledge_query.py").write_text(DISCOVER, encoding="utf-8")
    if with_index:
        index = root / "artifacts" / "indexes"
        index.mkdir(parents=True)
        (index / "knowledge.sqlite3").write_text("indexed\n", encoding="utf-8")
    return root


class ResolveRootTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = Path(tempfile.mkdtemp(prefix="pypto-external-"))
        self.addCleanup(shutil.rmtree, self.sandbox, ignore_errors=True)
        self.project = self.sandbox / "project"
        self.project.mkdir()
        self.env = {key: value for key, value in os.environ.items() if key != SOURCE.root_env}

    def resolve(self, explicit=None):
        with mock.patch.dict(os.environ, self.env, clear=True):
            return module.resolve_root(self.project, SOURCE, explicit)

    def test_explicit_root_wins(self):
        root = make_root(self.sandbox / "explicit")
        resolved, origin = self.resolve(str(root))
        self.assertEqual(resolved, root.resolve())
        self.assertEqual(origin, "--root")

    def test_environment_beats_project_config(self):
        root = make_root(self.sandbox / "env")
        self.env[SOURCE.root_env] = str(root)
        resolved, origin = self.resolve()
        self.assertEqual(resolved, root.resolve())
        self.assertEqual(origin, SOURCE.root_env)

    def test_project_config_is_read_from_parents(self):
        root = make_root(self.sandbox / "configured")
        config = self.project / ".cannbot" / "knowledge.env"
        config.parent.mkdir(parents=True)
        config.write_text(f"export {SOURCE.root_env}='{root}'\n", encoding="utf-8")
        resolved, origin = self.resolve()
        self.assertEqual(resolved, root.resolve())
        self.assertEqual(origin, str(config))

    def test_installed_dependency_is_discovered(self):
        root = make_root(
            self.project / ".cannbot" / "dependencies" / SOURCE.plugin,
            with_index=False,
        )
        resolved, origin = self.resolve()
        self.assertEqual(resolved, root.resolve())
        self.assertEqual(origin, "installed dependency")

    def test_legacy_checkout_is_read_only(self):
        root = make_root(self.project / ".opencode")
        resolved, origin = self.resolve()
        self.assertEqual(resolved, root.resolve())
        self.assertEqual(origin, "legacy checkout")

    def test_missing_source_creates_nothing(self):
        resolved, origin = self.resolve()
        self.assertIsNone(resolved)
        self.assertIsNone(origin)
        self.assertEqual(list(self.project.iterdir()), [])

    def test_invalid_layout_is_rejected(self):
        root = make_root(self.sandbox / "broken", with_cli=False)
        resolved, _ = self.resolve(str(root))
        self.assertIsNone(resolved)


class VerifyIndexTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = Path(tempfile.mkdtemp(prefix="pypto-external-"))
        self.addCleanup(shutil.rmtree, self.sandbox, ignore_errors=True)
        self.env = dict(os.environ)
        self.env["CANNBOT_PYTHON"] = sys.executable

    def verify(self, root):
        with mock.patch.dict(os.environ, self.env, clear=True):
            return module.verify_index(root, SOURCE)

    def test_verified_index_reports_cards(self):
        root = make_root(self.sandbox)
        status, detail = self.verify(root)
        self.assertEqual(status, "ok")
        self.assertEqual(detail["cards"], 5)

    def test_missing_index_is_a_gap_not_a_rebuild(self):
        root = make_root(self.sandbox, with_index=False)
        status, detail = self.verify(root)
        self.assertEqual(status, "skipped")
        self.assertIn("missing retrieval index", detail)
        self.assertFalse((root / "artifacts").exists())


class MainTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = Path(tempfile.mkdtemp(prefix="pypto-external-"))
        self.addCleanup(shutil.rmtree, self.sandbox, ignore_errors=True)
        self.root = make_root(self.sandbox)
        self.project = self.sandbox / "project"
        self.project.mkdir()
        self.env = dict(os.environ)
        self.env["CANNBOT_PYTHON"] = sys.executable

    def run_main(self, argv):
        output = io.StringIO()
        with mock.patch.dict(os.environ, self.env, clear=True), mock.patch.object(
            sys, "argv", ["setup_external_knowledge.py", *argv]
        ), contextlib.redirect_stdout(output):
            code = module.main()
        return code, output.getvalue()

    def test_json_reports_the_installed_root(self):
        code, output = self.run_main(
            ["--root", str(self.root), "--project", str(self.project), "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["root"], str(self.root.resolve()))
        self.assertEqual(payload["index"]["cards"], 5)

    def test_strict_missing_source_fails_without_downloading(self):
        empty = self.sandbox / "empty"
        empty.mkdir()
        code, output = self.run_main(["--project", str(empty), "--json", "--strict"])
        self.assertEqual(code, 2)
        payload = json.loads(output)
        self.assertEqual(payload["status"], "skipped")
        self.assertIn("installer", payload["repair"])


if __name__ == "__main__":
    unittest.main()
