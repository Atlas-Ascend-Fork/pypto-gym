#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run with: python -m unittest discover -s tests -p 'test_*.py'."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "kernel_installer", PLUGIN_ROOT / "scripts/install_opencode.py"
)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def snapshot_user_files(project):
    files = {}
    for path in project.rglob("*"):
        if not path.is_file():
            continue
        relative_path = path.relative_to(project)
        if relative_path.parts[0] == ".opencode" or path == project / "AGENTS.md":
            continue
        files[relative_path.as_posix()] = path.read_bytes()
    return files


def expected_skill_files() -> dict:
    """All files the installer must place under skills/ for the bundled skills."""
    license_content = (PLUGIN_ROOT.parents[2] / "LICENSE").read_bytes()
    ignored = {"__pycache__", ".pytest_cache", "node_modules", ".DS_Store"}
    files = {}
    for skill in installer.SKILLS:
        source = PLUGIN_ROOT.parents[1] / "ops" / skill
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if path.is_file() and not ignored.intersection(relative.parts):
                files[f"skills/{skill}/{relative.as_posix()}"] = path.read_bytes()
        files[f"skills/{skill}/LICENSE"] = license_content
    core = PLUGIN_ROOT.parents[1] / "ops/pypto-op-perf-panko-manual/scripts"
    prefix = "skills/pypto-pro-op-perf-panko-manual/scripts/_core"
    fingerprint = hashlib.sha256()
    for path in sorted(core.rglob("*.py")):
        relative = path.relative_to(core)
        if {"tests", "__pycache__"}.isdisjoint(relative.parts):
            content = path.read_bytes()
            files[f"{prefix}/{relative.as_posix()}"] = content
            fingerprint.update(relative.as_posix().encode() + b"\0" + content)
    files[f"{prefix}/VERSION"] = f"core-sha256:{fingerprint.hexdigest()}\n".encode()
    return files


def make_junction(path, target):
    command = shutil.which("cmd.exe")
    if command is None:
        raise unittest.SkipTest("Windows command interpreter unavailable")
    return subprocess.run(
        [command, "/d", "/c", "mklink", "/J", str(path), str(target)],
        capture_output=True,
        text=True,
        shell=False,
    )


class ActualResourceTest(unittest.TestCase):
    def test_junction_command_uses_resolved_executable_and_no_implicit_shell(self):
        command = "C:/Windows/System32/cmd.exe"
        with mock.patch.object(shutil, "which", return_value=command):
            with mock.patch.object(subprocess, "run") as run:
                make_junction(Path("link with spaces"), Path("target with spaces"))
        run.assert_called_once_with(
            [
                command,
                "/d",
                "/c",
                "mklink",
                "/J",
                "link with spaces",
                "target with spaces",
            ],
            capture_output=True,
            text=True,
            shell=False,
        )

    def test_subagent_sources_permissions_and_metadata_match_distribution(self):
        manifest = installer.read_json(PLUGIN_ROOT / ".claude-plugin/plugin.json")
        declared = manifest["agents"]
        self.assertEqual(len(declared), len(installer.AGENTS))
        self.assertEqual({Path(name).stem for name in declared}, set(installer.AGENTS))
        self.assertEqual(
            {path.stem for path in (PLUGIN_ROOT / "agents").glob("*.md")},
            set(installer.AGENTS),
        )
        for relative in [*declared, "AGENTS.md"]:
            path = PLUGIN_ROOT / relative
            self.assertTrue(path.is_file(), relative)
            frontmatter = path.read_text(encoding="utf-8").split("---", 2)[1]
            primary = relative == "AGENTS.md"
            if not primary:
                self.assertRegex(frontmatter, rf"(?m)^name: {path.stem}$")
            self.assertRegex(
                frontmatter, rf"(?m)^mode: {'primary' if primary else 'subagent'}$"
            )
            self.assertRegex(frontmatter, r"(?m)^permission:$")
            for tool in ("read", "edit", "bash", "task"):
                denied = (tool == "task" and not primary) or (
                    path.stem in {"pypto-pro-op-planner", "pypto-pro-op-verifier"}
                    and tool == "edit"
                )
                self.assertRegex(
                    frontmatter, rf"(?m)^  {tool}: {'deny' if denied else 'allow'}$"
                )
            self.assertNotRegex(frontmatter, r"(?m)^tools:")

    def test_deep_workspace_paths_do_not_leak_windows_extended_prefix_into_prompts(
        self,
    ):
        with tempfile.TemporaryDirectory(
            dir=installer.filesystem_path(tempfile.gettempdir())
        ) as temporary:
            project = (
                Path(temporary) / ("workspace-" + "x" * 90) / ("nested-" + "y" * 90)
            )
            result = installer.install(project)
            config = installer.filesystem_path(project) / ".opencode"
            self.assertTrue(
                (
                    config
                    / "skills/pypto-pro-kernel/examples/algorithms/bilinear_sampling_backward"
                ).is_dir()
            )
            primary = (config / "agents" / f"{installer.PLUGIN}.md").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("//?/", primary)
            self.assertNotIn("//?/", result["config_root"])

    def assert_skill_bundle(self, config: Path, files: dict) -> None:
        installed = {
            path.relative_to(config).as_posix()
            for path in (config / "skills").rglob("*")
            if path.is_file()
        }
        self.assertEqual(installed, set(files))
        for relative, expected in files.items():
            self.assertEqual((config / relative).read_bytes(), expected, relative)
        self.assertEqual(
            {path.name for path in (config / "skills").iterdir()},
            set(installer.SKILLS),
        )
        self.assertEqual(
            {path.stem for path in (config / "agents").iterdir()},
            {installer.PLUGIN, *installer.AGENTS},
        )
        self.assertEqual(
            installer.read_json(config / "opencode.json")["default_agent"],
            installer.PLUGIN,
        )
        for agent in (config / "agents").glob("*.md"):
            self.assertNotIn(
                "$CANNBOT_CONFIG_ROOT", agent.read_text(encoding="utf-8")
            )
        for name in installer.AGENTS:
            expected = installer.render(
                (PLUGIN_ROOT / "agents" / f"{name}.md").read_text(encoding="utf-8"),
                config,
            )
            self.assertEqual(
                (config / "agents" / f"{name}.md").read_bytes(),
                expected.encode("utf-8"),
            )

    def test_complete_skill_primary_discovery_and_idempotence(self):
        with tempfile.TemporaryDirectory(
            dir=installer.filesystem_path(tempfile.gettempdir())
        ) as temporary:
            project = Path(temporary).resolve() / "workspace with spaces"
            result = installer.install(project)
            config = project / ".opencode"
            self.assert_skill_bundle(config, expected_skill_files())
            self.assertEqual(
                set(result["skills"]),
                {"pypto-pro-kernel", "pypto-pro-mc2-op", "pypto-pro-op-perf-panko-manual"},
            )
            for excluded in (
                "pypto-pro-cann-delivery",
                "pypto-pro-precision-debug",
                "pypto-benchmark-fracture-aggregator",
                "pypto-fracture-point-detector",
                "pypto-session-dfx-report",
            ):
                self.assertFalse((config / "skills" / excluded).exists(), excluded)
            kernel = config / "skills/pypto-pro-kernel"
            delivery_path = "references/workflows/delivery.md"
            delivery = kernel / delivery_path
            standard = kernel / "references/workflows/op-standard.md"
            for entry in (project / "AGENTS.md", config / "agents" / f"{installer.PLUGIN}.md"):
                self.assertIn(installer.display_path(kernel / "SKILL.md"), entry.read_text(encoding="utf-8"))
            workflow = config / "references/multi-agent-workflow.md"
            primary_link = f"../agents/{installer.PLUGIN}.md"
            self.assertIn(f"]({primary_link})", workflow.read_text(encoding="utf-8"))
            self.assertIn("## PANKO 委派", (workflow.parent / primary_link).read_text(encoding="utf-8"))
            reference = "../../scripts/precision_compare.py"
            self.assertIn(f"]({reference})", standard.read_text(encoding="utf-8"))
            self.assertTrue((standard.parent / reference).is_file())
            self.assertIn(f"]({delivery_path})", (kernel / "SKILL.md").read_text(encoding="utf-8"))
            target = "op-standard.md"
            self.assertIn(f"]({target})", delivery.read_text(encoding="utf-8"))
            self.assertEqual((delivery.parent / target).resolve(), standard.resolve())
            self.assertTrue(standard.is_file())
            for obsolete in (
                "hooks",
                "plugins",
                "scriptor",
                "pypto-pro-op-kb",
                "scriptor-install.json",
            ):
                self.assertFalse((config / obsolete).exists(), obsolete)
            before = (project / "AGENTS.md").read_bytes()
            self.assertIsNone(installer.install(project)["backup"])
            self.assertEqual((project / "AGENTS.md").read_bytes(), before)
            self.assertEqual(result["skills"], list(installer.SKILLS))
            receipt = installer.read_json(config / installer.RECEIPT)
            self.assertEqual(receipt["installed_skills"], list(installer.SKILLS))
            self.assertEqual(
                receipt["installed_agents"], [installer.PLUGIN, *installer.AGENTS]
            )
            self.assertEqual(result["subagents"], list(installer.AGENTS))

    def test_installation_preserves_delivery_choices_and_operator_artifacts(self):
        """Installing the default resource must not execute a delivery policy."""
        choices = {
            "default": "Python/JIT 源码交付整理采用默认策略。\n",
            "disabled": "关闭交付整理，保留现有目录、入口和文档。\n",
            "alternative": "交付整理仅采用 docs/delivery-policy.md 的格式。\n",
        }
        contract = "功能、精度和性能按 acceptance.json 验收，验证最终公开入口。\n"
        for name, choice in choices.items():
            with self.subTest(policy=name), tempfile.TemporaryDirectory() as temporary:
                project = Path(temporary).resolve() / name
                files = {
                    "business/op.py": "def public_entry(value):\n    return value\n",
                    "business/golden.py": "def reference(value):\n    return value\n",
                    "business/test_op.py": "# Existing project test entry.\n",
                    "docs/usage.rst": "Existing operator documentation\n",
                    "docs/delivery-policy.md": "Keep business/ entries; document only in docs/usage.rst.\n",
                    "acceptance.json": json.dumps({
                        "cases": ["regular", "boundary"],
                        "rtol": 0.001,
                        "atol": 0.001,
                        "performance": "supplied evaluator; original cache policy",
                    }),
                }
                write(project / "AGENTS.md", choice + contract)
                for relative, content in files.items():
                    write(project / relative, content)
                original = {relative: (project / relative).read_bytes() for relative in files}
                for _ in range(2):
                    installer.install(project)
                    self.assertIn(choice + contract, (project / "AGENTS.md").read_text(encoding="utf-8"))
                    self.assertEqual(snapshot_user_files(project), original)
                    kernel = project / ".opencode/skills/pypto-pro-kernel"
                    self.assertTrue((kernel / "references/workflows/op-standard.md").is_file())


class InstallationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.plugin = (
            self.root / "repo/cannbot-skills/plugins-official" / installer.PLUGIN
        )
        self.project = self.root / "workspace"
        self.config = self.project / ".opencode"
        self.sources = {
            skill: self.plugin.parents[1] / "ops" / skill
            for skill in installer.SKILLS
        }
        self.source = self.sources[installer.SKILLS[0]]
        self.core_backend = self.source.parent / "pypto-op-perf-panko-manual/scripts/panko/backend.py"
        write(self.core_backend, "# Shared core\n")
        write(
            self.plugin / "AGENTS.md",
            "---\nname: pypto-pro-op-orchestrator\nmode: primary\n---\n"
            "Read $CANNBOT_CONFIG_ROOT/skills/pypto-pro-kernel/SKILL.md\n",
        )
        for name in installer.AGENTS:
            write(
                self.plugin / "agents" / f"{name}.md",
                "---\nmode: subagent\npermission:\n  task: deny\n---\n"
                "Read $CANNBOT_CONFIG_ROOT/skills/pypto-pro-kernel/SKILL.md\n",
            )
        write(self.plugin.parents[2] / "LICENSE", "Repository CANN license\n")
        for source in self.sources.values():
            for relative in (
                "SKILL.md",
                "examples/add.py",
                "references/index.md",
                "scripts/check.py",
            ):
                write(source / relative, f"Bundled resource: {relative}\n")
        write(
            self.plugin / "references/multi-agent.md", "Explicit multi-agent opt-in.\n"
        )
        write(
            self.plugin / "references/performance-constraints.md",
            "Current shared performance reference\n",
        )
        self.independent_content = "Independent resource\n"
        self.patch = mock.patch.object(installer, "ORCHESTRATOR", self.plugin)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def install(self, **kwargs):
        return installer.install(self.project, **kwargs)

    def seed_obsolete_resource(self):
        self.install()
        relative = "references/obsolete.md"
        content = b"Previously managed reference\n"
        (self.config / relative).write_bytes(content)
        previous = installer.read_json(self.config / installer.RECEIPT)
        previous["owned_files"][relative] = installer.digest(content)
        (self.config / installer.RECEIPT).write_bytes(installer.json_bytes(previous))
        return relative, content

    def test_refresh_retires_previously_installed_diagnostic_skills(self):
        legacy = (
            "pypto-benchmark-fracture-aggregator",
            "pypto-fracture-point-detector",
            "pypto-session-dfx-report",
        )
        for name in legacy:
            write(self.plugin.parents[1] / "ops" / name / "SKILL.md", f"{name}\n")
        with mock.patch.object(installer, "SKILLS", (*installer.SKILLS, *legacy)):
            self.install()
        user_file = self.config / "skills" / legacy[0] / "user.md"
        write(user_file, "User content\n")

        result = self.install()
        for name in legacy:
            relative = f"skills/{name}/SKILL.md"
            self.assertFalse((self.config / relative).exists())
            self.assertEqual((Path(result["backup"]) / relative).read_text(), f"{name}\n")
        self.assertEqual(user_file.read_text(), "User content\n")
        receipt = installer.read_json(self.config / installer.RECEIPT)
        self.assertEqual(receipt["installed_skills"], list(installer.SKILLS))

    def test_obsolete_owned_resource_is_backed_up_and_user_neighbors_survive(self):
        relative, content = self.seed_obsolete_resource()
        user_file = self.config / "references/user.md"
        write(user_file, "User reference\n")
        result = self.install()
        self.assertFalse((self.config / relative).exists())
        self.assertEqual((Path(result["backup"]) / relative).read_bytes(), content)
        self.assertEqual(user_file.read_text(), "User reference\n")
        current = installer.read_json(self.config / installer.RECEIPT)
        self.assertNotIn(relative, current["owned_files"])
        self.assertIsNone(self.install()["backup"])

    def test_modified_obsolete_owned_resource_blocks_before_changes(self):
        relative, _ = self.seed_obsolete_resource()
        write(self.config / relative, "User changes to a managed reference\n")
        before = self.tree_snapshot()
        with self.assertRaisesRegex(
            installer.InstallError, "modified retired installation resource"
        ):
            self.install()
        self.assertEqual(self.tree_snapshot(), before)

    def test_failed_resource_retirement_restores_receipt_and_manifest(self):
        self.seed_obsolete_resource()
        before = self.tree_snapshot()
        atomic_write = installer._atomic_write
        failed = False

        def fail_receipt_once(path, content):
            nonlocal failed
            if path.name == installer.RECEIPT and not failed:
                failed = True
                raise OSError("simulated receipt write failure")
            return atomic_write(path, content)

        with mock.patch.object(
            installer, "_atomic_write", side_effect=fail_receipt_once
        ):
            with self.assertRaisesRegex(OSError, "simulated receipt"):
                self.install()
        self.assertEqual(self.tree_snapshot(), before)

    def test_owned_named_subagents_refresh_and_protect_later_user_edits(self):
        self.install()
        before_agents = {}
        for name in installer.AGENTS:
            relative = f"agents/{name}.md"
            before_agents[relative] = (self.config / relative).read_bytes()
            source = self.plugin / relative
            source.write_bytes(source.read_bytes() + b"Updated role instructions\n")
        result = self.install()
        receipt = installer.read_json(self.config / installer.RECEIPT)
        self.assertEqual(
            receipt["installed_agents"], [installer.PLUGIN, *installer.AGENTS]
        )
        for relative, original in before_agents.items():
            self.assertEqual((Path(result["backup"]) / relative).read_bytes(), original)
            actual = (self.config / relative).read_bytes()
            self.assertIn(b"Updated role instructions", actual)
            self.assertEqual(receipt["owned_files"][relative], installer.digest(actual))
        self.assertIsNone(self.install()["backup"])
        write(self.config / "agents" / f"{installer.AGENTS[0]}.md", "User changes\n")
        before = self.tree_snapshot()
        with self.assertRaisesRegex(installer.InstallError, "unmanaged or modified"):
            self.install()
        self.assertEqual(self.tree_snapshot(), before)

    def test_unowned_named_agents_are_not_overwritten(self):
        for name in installer.AGENTS:
            with self.subTest(agent=name):
                self.project = self.root / name
                self.config = self.project / ".opencode"
                write(self.config / "agents" / f"{name}.md", "User-owned agent\n")
                before = self.tree_snapshot()
                with self.assertRaisesRegex(
                    installer.InstallError, "unmanaged or modified"
                ):
                    self.install()
                self.assertEqual(self.tree_snapshot(), before)

    def test_old_receipts_and_autoload_entries_require_new_workspace_before_writes(
        self,
    ):
        cases = (
            (
                "scriptor-install.json",
                json.dumps(
                    {
                        "schema": "cannbot.scriptor-install/1",
                        "workflows": [installer.PLUGIN],
                    }
                ),
            ),
            (
                "cannbot-manifest.json",
                json.dumps({"team": installer.PLUGIN, "version": "2.0.0"}),
            ),
            ("plugins/pypto-pro-op-lint.ts", "Old automatic lint hook\n"),
            ("plugins/pypto-pro-state-transition.ts", "Old state transition hook\n"),
            ("plugins/pypto-pro-scriptor.ts", "Old Scriptor hook\n"),
        )
        for current_receipt in (False, True):
            for index, (relative, content) in enumerate(cases):
                with self.subTest(current_receipt=current_receipt, entry=relative):
                    self.project = self.root / f"old-config-{current_receipt}-{index}"
                    self.config = self.project / ".opencode"
                    if current_receipt:
                        self.install()
                    write(self.config / relative, content)
                    before = self.tree_snapshot()
                    with self.assertRaisesRegex(
                        installer.InstallError, "new working directory"
                    ):
                        self.install()
                    self.assertEqual(self.tree_snapshot(), before)

    def test_old_primary_and_router_instructions_require_new_workspace(self):
        prompt = (
            "---\nname: pypto-pro-op-orchestrator\nmode: primary\n---\n"
            "Load pypto-pro-docs-search and pypto-pro-scriptor\n"
        )
        for index, (tool, relative, content) in enumerate(
            (
                ("opencode", "AGENTS.md", installer.OLD_MARKER + "\n" + prompt),
                (
                    "opencode",
                    "AGENTS.md",
                    (installer.OLD_MARKER + "\n" + prompt).replace("\n", "\r\n"),
                ),
                ("claude", "CLAUDE.md", prompt),
                ("opencode", ".opencode/agents/pypto-pro-op-orchestrator.md", prompt),
            )
        ):
            with self.subTest(tool=tool, entry=relative, case=index):
                self.project = self.root / f"old-prompt-{index}"
                self.config = self.project / ".opencode"
                target = self.project / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content.encode("utf-8"))
                before = self.tree_snapshot()
                with self.assertRaisesRegex(
                    installer.InstallError, "new working directory"
                ):
                    installer.install(self.project, tool=tool)
                self.assertEqual(self.tree_snapshot(), before)

    def test_independent_generic_resources_are_not_claimed(self):
        retained = (
            "hooks/pypto-pro-op-lint/tool.py",
            "user-tools/helper.py",
            "skills/pypto-pro-op-develop/SKILL.md",
            "references/user.md",
            "plugins/pypto-state-transition.ts",
            "plugins/lib/state-transition-core.ts",
            "agents/user.md",
        )
        for relative in retained:
            write(self.config / relative, self.independent_content)
        write(self.config / "cannbot-manifest.json", '{"team":"another-plugin"}\n')
        write(
            self.config / "scriptor-install.json",
            json.dumps(
                {
                    "schema": "cannbot.scriptor-install/1",
                    "workflows": ["another-plugin"],
                }
            ),
        )
        flag = self.project / ".pypto-pro-op-lint-enabled"
        flag.write_bytes(b"true\r\n")
        preserved = {
            relative: (self.config / relative).read_bytes()
            for relative in (
                *retained,
                "cannbot-manifest.json",
                "scriptor-install.json",
            )
        }
        self.install()
        self.assertIsNone(self.install()["backup"])
        owned = installer.read_json(self.config / installer.RECEIPT)["owned_files"]
        for relative, original in preserved.items():
            self.assertEqual((self.config / relative).read_bytes(), original)
            self.assertNotIn(relative, owned)
        self.assertEqual(flag.read_bytes(), b"true\r\n")

    def test_receipt_owned_wrapper_is_retired_only_when_unchanged(self):
        for modified in (False, True):
            with self.subTest(modified=modified):
                self.project = self.root / f"owned-wrapper-{modified}"
                self.config = self.project / ".opencode"
                self.install()
                relative = "plugins/pypto-pro-op-lint.ts"
                target = self.config / relative
                original = b"Previously managed wrapper\n"
                target.parent.mkdir(parents=True)
                target.write_bytes(original)
                receipt = installer.read_json(self.config / installer.RECEIPT)
                receipt["owned_files"][relative] = installer.digest(original)
                write(self.config / installer.RECEIPT, json.dumps(receipt))
                if modified:
                    target.write_bytes(b"User modifications\n")
                    before = self.tree_snapshot()
                    with self.assertRaisesRegex(
                        installer.InstallError, "modified retired installation resource"
                    ):
                        self.install()
                    self.assertEqual(self.tree_snapshot(), before)
                else:
                    result = self.install()
                    self.assertFalse(target.exists())
                    self.assertEqual(
                        (Path(result["backup"]) / relative).read_bytes(), original
                    )
                    self.assertIsNone(self.install()["backup"])

    def test_current_receipt_does_not_claim_independent_shared_skills(self):
        target = self.config / "skills/pypto-pro-op-develop/SKILL.md"
        write(target, self.independent_content)
        self.install()
        self.install()
        self.assertEqual(target.read_text(), self.independent_content)

    def test_modified_shared_reference_is_protected(self):
        write(self.config / "references/performance-constraints.md", "User notes\n")
        before = self.tree_snapshot()
        with self.assertRaisesRegex(installer.InstallError, "unmanaged or modified"):
            self.install()
        self.assertEqual(self.tree_snapshot(), before)

    def test_unowned_reference_link_is_rejected_without_changing_source(self):
        source = self.plugin / "references/performance-constraints.md"
        target = self.config / "references/performance-constraints.md"
        target.parent.mkdir(parents=True)
        try:
            target.symlink_to(source)
        except OSError as exc:
            self.skipTest(f"file symlinks unavailable: {exc}")
        original = source.read_bytes()
        with self.assertRaisesRegex(installer.InstallError, "non-regular file"):
            self.install()
        self.assertTrue(installer.is_link(target))
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(source.read_bytes(), original)

    def test_independent_directory_link_is_preserved(self):
        outside = self.root / "outside"
        write(outside / "helper.py", self.independent_content)
        write(outside / "SKILL.md", self.independent_content)
        target = self.config / "user-tools"
        self.make_symlink(target, outside)
        self.install()
        self.assertTrue(installer.is_link(target))
        self.assertEqual((target / "helper.py").read_text(), self.independent_content)

    def test_unowned_pro_autoload_wrapper_requires_new_workspace_before_writes(self):
        target = self.config / "plugins/pypto-pro-op-lint.ts"
        write(target, "Unknown owner\n")
        with self.assertRaisesRegex(installer.InstallError, "new working directory"):
            self.install()
        self.assertEqual(target.read_text(), "Unknown owner\n")
        self.assertFalse((self.config / "skills").exists())
        self.assertFalse((self.project / "AGENTS.md").exists())

    def test_custom_root_instructions_survive_refresh(self):
        write(self.project / "AGENTS.md", "# Project policy\nKeep my rules.\n")
        self.install()
        with (self.project / "AGENTS.md").open("a", encoding="utf-8") as stream:
            stream.write("\nMore project policy.\n")
        self.install()
        text = (self.project / "AGENTS.md").read_text()
        self.assertTrue(text.startswith("# Project policy\nKeep my rules."))
        self.assertIn("More project policy.", text)
        self.assertEqual(text.count(installer.BEGIN), 1)

    def test_modified_managed_block_is_rejected_without_changing_user_policy(self):
        self.install()
        root = self.project / "AGENTS.md"
        text = root.read_text(encoding="utf-8").replace(
            "Read ", "User edit inside managed block.\nRead "
        )
        text = (
            "# User policy\r\nKeep exact bytes.\r\n\r\n" + text + "\r\nMore policy.\r\n"
        )
        root.write_bytes(text.encode("utf-8"))
        receipt_before = (self.config / installer.RECEIPT).read_bytes()
        with self.assertRaisesRegex(
            installer.InstallError, "managed root instructions were modified"
        ):
            self.install()
        self.assertEqual(root.read_bytes(), text.encode("utf-8"))
        self.assertEqual((self.config / installer.RECEIPT).read_bytes(), receipt_before)

    def test_modified_current_resources_block_before_changes(self):
        self.install()
        target = self.config / "agents" / f"{installer.PLUGIN}.md"
        write(target, "User custom agent\n")
        root_before = (self.project / "AGENTS.md").read_bytes()
        receipt_before = (self.config / installer.RECEIPT).read_bytes()
        with self.assertRaisesRegex(installer.InstallError, "unmanaged or modified"):
            self.install()
        self.assertEqual(target.read_text(), "User custom agent\n")
        self.assertEqual((self.project / "AGENTS.md").read_bytes(), root_before)
        self.assertEqual((self.config / installer.RECEIPT).read_bytes(), receipt_before)

    def test_source_directory_initialization_keeps_template_unmodified(self):
        before = (self.plugin / "AGENTS.md").read_bytes()
        installer.install(self.plugin)
        self.assertEqual((self.plugin / "AGENTS.md").read_bytes(), before)
        primary = (
            self.plugin / ".opencode/agents" / f"{installer.PLUGIN}.md"
        ).read_text()
        self.assertNotIn("$CANNBOT_CONFIG_ROOT", primary)
        self.assertIn((self.plugin / ".opencode").as_posix(), primary)

    def assert_tool_adapters(self, tool: str, directory: str) -> None:
        project = self.root / f"project-{tool}"
        result = installer.install(project, tool=tool)
        for skill in installer.SKILLS:
            self.assertTrue(
                (project / directory / f"skills/{skill}/SKILL.md").is_file()
            )
        self.assertEqual(result["subagents"], list(installer.AGENTS))
        prompt = "CLAUDE.md" if tool == "claude" else "AGENTS.md"
        self.assertTrue((project / prompt).is_file())
        global_config = self.root / f"global-{tool}"
        result = installer.install(global_config, tool=tool, global_level=True)
        for skill in installer.SKILLS:
            self.assertTrue((global_config / f"skills/{skill}/SKILL.md").is_file())
        self.assertEqual(result["subagents"], list(installer.AGENTS))
        self.assert_installed_agents(project / directory, global_config)
        self.assertTrue((global_config / prompt).is_file())

    def assert_installed_agents(self, project_config: Path, global_config: Path) -> None:
        for config in (project_config, global_config):
            receipt = installer.read_json(config / installer.RECEIPT)
            self.assertEqual(
                receipt["installed_agents"], [installer.PLUGIN, *installer.AGENTS]
            )
            for name in installer.AGENTS:
                relative = f"agents/{name}.md"
                expected_agent = installer.render(
                    (self.plugin / relative).read_text(), config
                ).encode("utf-8")
                self.assertEqual((config / relative).read_bytes(), expected_agent)
                self.assertEqual(
                    receipt["owned_files"][relative],
                    installer.digest(expected_agent),
                )

    def test_all_project_and_explicit_global_tool_adapters(self):
        expected = {
            "opencode": ".opencode",
            "claude": ".claude",
            "cursor": ".cursor",
            "trae": ".trae",
            "copilot": ".github",
            "codearts": ".codeartsdoer",
        }
        with mock.patch.object(Path, "home", return_value=self.root / "home"):
            for tool, directory in expected.items():
                with self.subTest(tool=tool):
                    self.assert_tool_adapters(tool, directory)

    def test_existing_opencode_options_and_explicit_primary_are_preserved(self):
        write(
            self.config / "opencode.json",
            '{"model":"opencode/example","permission":{"bash":"ask"}}',
        )
        self.install()
        value = installer.read_json(self.config / "opencode.json")
        self.assertEqual(value["model"], "opencode/example")
        self.assertEqual(value["permission"], {"bash": "ask"})
        self.assertEqual(value["default_agent"], installer.PLUGIN)
        value["default_agent"] = "another-primary"
        original = json.dumps(value)
        path = self.config / "opencode.json"
        path.write_bytes(original.encode("utf-8"))
        result = self.install()
        self.assertEqual(path.read_bytes(), original.encode("utf-8"))
        self.assertEqual(result["next"], f"opencode --agent {installer.PLUGIN}")

    def test_invalid_primary_type_fails_before_installation(self):
        for invalid in (False, 1, [], {}):
            with self.subTest(default_agent=invalid):
                write(
                    self.config / "opencode.json",
                    json.dumps({"default_agent": invalid}),
                )
                before = self.tree_snapshot()
                with self.assertRaisesRegex(installer.InstallError, "string or null"):
                    self.install()
                self.assertEqual(self.tree_snapshot(), before)

    def test_jsonc_options_comments_and_formatting_survive_in_active_config(self):
        original = (
            '{\n// User comment\n"$schema":"https://opencode.ai/config.json",\n'
            '"permission":{"bash":"ask",}, /* User note */\n}\n'
        )
        path = self.config / "opencode.jsonc"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(original.encode("utf-8"))
        result = self.install()
        value = installer.read_jsonc(path)
        self.assertEqual(value["$schema"], "https://opencode.ai/config.json")
        self.assertEqual(value["permission"], {"bash": "ask"})
        self.assertEqual(value["default_agent"], installer.PLUGIN)
        self.assertEqual(
            (Path(result["backup"]) / "opencode.jsonc").read_text(), original
        )
        installed = path.read_bytes()
        expected = original.replace(
            "\n}\n", f'\n"default_agent": "{installer.PLUGIN}",\n}}\n'
        )
        self.assertEqual(installed, expected.encode("utf-8"))
        atomic_write = installer._atomic_write
        with mock.patch.object(
            installer, "_atomic_write", wraps=atomic_write
        ) as writer:
            self.assertIsNone(self.install()["backup"])
        self.assertFalse(any(call.args[0] == path for call in writer.call_args_list))
        self.assertEqual(path.read_bytes(), installed)

    def test_jsonc_top_level_edit_handles_nested_values_comments_and_line_endings(self):
        cases = (
            "{}",
            "{  } // end of file",
            "{\n// Only a comment\n}\n",
            '{"url":"https://host/a//b","items":[1,{"default_agent":"nested"},],}',
            '{\r\n\t"model": "example", // chosen model\r\n}\r\n',
            '{\n  "nested": {"default_agent":"nested"},\n  "default_agent" /* key */ : /* value */ null // keep\n}\n',
            '\ufeff{\r\n\t"items": ["escaped \\" quote", {"a": [1,2,],},],\r\n}\r\n',
        )
        path = self.config / "opencode.jsonc"
        for original in cases:
            with self.subTest(original=original):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(original.encode("utf-8"))
                before = installer.read_jsonc(path)
                name, content = installer._opencode_configuration(self.config)
                self.assertEqual(name, path.name)
                path.write_bytes(content)
                after = installer.read_jsonc(path)
                self.assertEqual(after, {**before, "default_agent": installer.PLUGIN})
                if "null" in original:
                    self.assertEqual(
                        content.decode("utf-8"),
                        original.replace("null", json.dumps(installer.PLUGIN)),
                    )
                for note in (
                    "// end of file",
                    "// Only a comment",
                    "// chosen model",
                    "/* key */",
                    "/* value */",
                    "// keep",
                ):
                    if note in original:
                        self.assertIn(note, content.decode("utf-8"))
                if "\r\n" in original:
                    self.assertNotIn(b"\n", content.replace(b"\r\n", b""))
                self.assertEqual(
                    installer._opencode_configuration(self.config)[1], content
                )

    def test_foreign_javascript_plugin_keeps_shared_dependencies(self):
        dependency = self.config / "plugins/lib/state-transition-core.ts"
        write(dependency, self.independent_content)
        foreign = self.config / "plugins/foreign.js"
        write(
            foreign,
            "import './lib/state-transition-core.ts';\nexport const Foreign = async () => ({});\n",
        )
        self.install()
        self.assertEqual(dependency.read_text(), self.independent_content)
        self.assertTrue(foreign.is_file())

    def tree_snapshot(self):
        if not self.project.exists():
            return {}
        return {
            path.relative_to(self.project).as_posix(): path.read_bytes()
            if path.is_file()
            else None
            for path in self.project.rglob("*")
        }

    def test_metadata_directories_and_backup_parent_file_fail_before_writes(self):
        for name in (
            installer.RECEIPT,
            "cannbot-manifest.json",
            "scriptor-install.json",
            f".{installer.PLUGIN}-backups",
        ):
            with self.subTest(name=name):
                path = self.config / name
                if name.endswith("-backups"):
                    write(path, "Not a directory\n")
                else:
                    path.mkdir(parents=True)
                before = self.tree_snapshot()
                with self.assertRaises(installer.InstallError):
                    self.install()
                self.assertEqual(self.tree_snapshot(), before)
                if path.is_dir():
                    path.rmdir()
                else:
                    path.unlink()

    def test_write_failure_restores_user_policy_and_preserves_independent_resources(
        self,
    ):
        write(
            self.config / "hooks/pypto-pro-op-lint/independent.py",
            self.independent_content,
        )
        write(self.project / "AGENTS.md", "# User policy\n")
        before = self.tree_snapshot()
        atomic_write = installer._atomic_write

        def fail_receipt(path, content):
            if path.name == installer.RECEIPT:
                raise OSError("simulated receipt write failure")
            return atomic_write(path, content)

        with mock.patch.object(installer, "_atomic_write", side_effect=fail_receipt):
            with self.assertRaisesRegex(OSError, "simulated receipt"):
                self.install()
        self.assertEqual(self.tree_snapshot(), before)

    def test_fresh_write_failure_removes_created_workspace_directories(self):
        self.assertFalse(self.project.exists())
        atomic_write = installer._atomic_write

        def fail_receipt(path, content):
            if path.name == installer.RECEIPT:
                raise OSError("simulated receipt write failure")
            return atomic_write(path, content)

        with mock.patch.object(installer, "_atomic_write", side_effect=fail_receipt):
            with self.assertRaisesRegex(OSError, "simulated receipt"):
                self.install()
        self.assertFalse(self.project.exists())

    def test_refresh_updates_core_and_protects_local_edits(self):
        self.install()
        core = self.config / "skills/pypto-pro-op-perf-panko-manual/scripts/_core"
        version = (core / "VERSION").read_bytes()
        write(self.core_backend, "# Updated core\n")
        self.install()
        installed = core / "panko/backend.py"
        self.assertEqual(installed.read_bytes(), self.core_backend.read_bytes())
        self.assertNotEqual((core / "VERSION").read_bytes(), version)
        write(installed, "# Local changes\n")
        before = self.tree_snapshot()
        with self.assertRaisesRegex(installer.InstallError, "unmanaged or modified"):
            self.install()
        self.assertEqual(self.tree_snapshot(), before)

    def test_refresh_failure_restores_previous_receipt_manifest_and_skill(self):
        self.install()
        before = self.tree_snapshot()
        write(self.source / "examples/add.py", "Updated source resource\n")
        write(self.core_backend, "# Updated core\n")
        atomic_write = installer._atomic_write
        failed = False

        def fail_manifest_once(path, content):
            nonlocal failed
            if path.name == "cannbot-manifest.json" and not failed:
                failed = True
                raise OSError("simulated manifest write failure")
            return atomic_write(path, content)

        with mock.patch.object(
            installer, "_atomic_write", side_effect=fail_manifest_once
        ):
            with self.assertRaisesRegex(OSError, "simulated manifest"):
                self.install()
        self.assertEqual(self.tree_snapshot(), before)

    def make_symlink(self, path, target):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if os.name == "nt" and hasattr(path, "is_junction"):
                # Junctions need no symlink privilege and exercise the same
                # external-directory protection on ordinary Windows accounts.
                result = make_junction(path, target)
                if result.returncode == 0:
                    return
            self.skipTest(f"directory links unavailable: {exc}")

    def test_backup_symlink_cannot_redirect_writes(self):
        outside = self.root / "outside"
        outside.mkdir()
        self.make_symlink(self.config / f".{installer.PLUGIN}-backups", outside)
        write(self.project / "AGENTS.md", "User policy\n")
        with self.assertRaisesRegex(installer.InstallError, "symlink"):
            self.install()
        self.assertEqual(list(outside.iterdir()), [])
        self.assertEqual((self.project / "AGENTS.md").read_text(), "User policy\n")
        self.assertFalse((self.config / "skills").exists())

    @unittest.skipUnless(os.name == "nt", "Windows junction fallback")
    def test_junction_is_rejected_without_pathlib_junction_detection(self):
        outside = self.root / "outside"
        outside.mkdir()
        link = self.config / "skills"
        link.parent.mkdir(parents=True)
        process = make_junction(link, outside)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.addCleanup(link.rmdir)
        with mock.patch.object(Path, "is_junction", return_value=False, create=True):
            with self.assertRaisesRegex(installer.InstallError, "symlink"):
                self.install()
        self.assertEqual(list(outside.iterdir()), [])

    def test_independent_directory_link_survives_failed_installation(self):
        outside = self.root / "outside"
        write(outside / "SKILL.md", self.independent_content)
        link = self.config / "user-tools"
        self.make_symlink(link, outside)
        atomic_write = installer._atomic_write

        def fail_receipt(path, content):
            if path.name == installer.RECEIPT:
                raise OSError("simulated receipt write failure")
            return atomic_write(path, content)

        with mock.patch.object(installer, "_atomic_write", side_effect=fail_receipt):
            with self.assertRaisesRegex(OSError, "simulated receipt"):
                self.install()
        self.assertTrue(installer.is_link(link))
        self.assertEqual(link.resolve(), outside.resolve())
        self.assertEqual((outside / "SKILL.md").read_text(), self.independent_content)
        self.assertFalse((self.config / installer.RECEIPT).exists())

    def test_invalid_receipt_paths_are_rejected(self):
        for name in (
            "",
            ".",
            "./",
            "./.",
            "../elsewhere",
            "/absolute",
            "C:/absolute",
            "a\\b",
            None,
        ):
            with self.subTest(name=name), self.assertRaises(installer.InstallError):
                installer._safe_relative(name)


class InstalledDocumentationTest(unittest.TestCase):
    def test_installed_kernel_skill_document_links_resolve(self):
        """Links must resolve from the installed skill, not only the source tree."""
        with tempfile.TemporaryDirectory(
            dir=installer.filesystem_path(tempfile.gettempdir())
        ) as temporary:
            project = Path(temporary).resolve() / "workspace with spaces"
            installer.install(project)
            skill = project / ".opencode/skills/pypto-pro-kernel"
            result = subprocess.run(
                [sys.executable, str(skill / "scripts/check.py"), "links"],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            output = (result.stdout or "") + (result.stderr or "")
            self.assertEqual(result.returncode, 0, output)
            self.assertIn("0 findings", output)


def knowledge_env_values(keys):
    values = {}
    for key in keys:
        value = os.environ.get(key)
        if value is not None:
            values[key] = value
    return values


class OptionalKnowledgeTests(unittest.TestCase):
    """The external knowledge base is an opt-in add-on, never a default install."""

    def setUp(self):
        self.sandbox = Path(tempfile.mkdtemp(prefix="pypto-optional-knowledge-"))
        self.addCleanup(lambda: shutil.rmtree(self.sandbox, ignore_errors=True))
        self.project = self.sandbox / "project"
        self.project.mkdir()

    def test_default_does_not_provision_anything(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            installer, "provision_knowledge"
        ) as provision:
            result = installer.knowledge_state(self.project, "opencode")
        provision.assert_not_called()
        self.assertEqual(result["status"], "optional")
        self.assertFalse(result["installed"])
        self.assertFalse((self.project / ".cannbot").exists())
        self.assertIn("disk_mb", result["cost"])

    def test_opt_in_provisions(self):
        ready = {"status": "ready", "cards": 5130, "root": "/tmp/knowledge"}
        with mock.patch.dict(
            os.environ, {installer.KNOWLEDGE_ENV: "1"}, clear=True
        ), mock.patch.object(
            installer, "provision_knowledge", return_value=ready
        ) as provision:
            result = installer.knowledge_state(self.project, "opencode")
        provision.assert_called_once()
        self.assertEqual(result["status"], "ready")

    def test_existing_installation_is_reported_without_refresh(self):
        write(self.project / ".cannbot/knowledge.env", "export X=1\n")
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            installer, "provision_knowledge"
        ) as provision:
            result = installer.knowledge_state(self.project, "opencode")
        provision.assert_not_called()
        self.assertEqual(result["status"], "installed")
        self.assertTrue(result["installed"])

    def test_notice_states_cost_benefit_and_usage(self):
        notice = installer.KNOWLEDGE_NOTICE
        self.assertIn("440MB", notice)
        self.assertIn("60 秒", notice)
        self.assertIn("一定几率", notice)
        self.assertIn("调优效率", notice)
        self.assertIn("一定要调优遇到瓶颈", notice)
        self.assertIn("瓶颈", notice)
        self.assertIn("使用方法", notice)
        self.assertIn("使用外挂知识库调优", notice)

    def test_usage_is_a_single_instruction(self):
        usage = installer.KNOWLEDGE_USAGE.strip()
        self.assertEqual(usage, "使用方法：告诉 Agent「使用外挂知识库调优」即可。")

    def test_menu_offers_only_install_or_not(self):
        menu = installer.KNOWLEDGE_MENU
        self.assertIn("0) 不安装", menu)
        self.assertIn("1) 安装", menu)
        self.assertNotIn("2)", menu)
        self.assertNotIn("3)", menu)
        self.assertNotIn("最小", menu)
        self.assertNotIn("完整", menu)
        self.assertNotIn("CANNBOT_KNOWLEDGE=1", menu)
        self.assertEqual(installer.KNOWLEDGE_PROFILES, ("none", "install"))

    def test_menu_shows_cost_benefit_and_usage_before_the_choice(self):
        menu = installer.KNOWLEDGE_MENU
        for text in ("440MB", "一定几率", "调优效率", "建议：如果要安装", "一定要", "使用方法"):
            self.assertIn(text, menu)
        self.assertLess(menu.index("使用方法"), menu.index("0) 不安装"))
        self.assertLess(menu.index("收益"), menu.index("0) 不安装"))

    def test_prompt_is_skipped_without_a_terminal(self):
        with mock.patch.object(installer.sys, "stdin", mock.Mock(isatty=lambda: False)), \
             mock.patch.object(installer.sys, "stdout", mock.Mock(isatty=lambda: False)):
            self.assertIsNone(installer.prompt_knowledge_profile(False))

    def test_prompt_maps_numbers_to_profiles(self):
        def choose(answer):
            with mock.patch.object(installer.sys, "stdin", mock.Mock(isatty=lambda: True)), \
                 mock.patch.object(installer.sys, "stdout", mock.Mock(isatty=lambda: True)), \
                 mock.patch("builtins.input", return_value=answer):
                return installer.prompt_knowledge_profile(False)

        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            self.assertEqual(choose(""), "none")
            self.assertEqual(choose("0"), "none")
            self.assertEqual(choose("1"), "install")
            self.assertEqual(choose("2"), "none")

    def test_cli_choice_sets_the_provisioning_environment(self):
        for profile, expected in (
            ("none", {}),
            ("install", {installer.KNOWLEDGE_ENV: "1"}),
        ):
            with self.subTest(profile=profile), mock.patch.dict(
                os.environ, {}, clear=True
            ):
                installer.apply_knowledge_profile(profile)
                keys = knowledge_env_values(
                    (
                        installer.KNOWLEDGE_ENV,
                        "CANNBOT_KNOWLEDGE_FULL",
                        "CANNBOT_KNOWLEDGE_RESOURCES",
                    )
                )
                if profile == "none":
                    self.assertEqual(keys, {installer.KNOWLEDGE_ENV: "0"})
                else:
                    self.assertEqual(keys, expected)

    def test_environment_choice_wins_over_the_menu(self):
        with mock.patch.dict(
            os.environ,
            {installer.KNOWLEDGE_ENV: "1", "CANNBOT_KNOWLEDGE_FULL": "1"},
            clear=True,
        ), mock.patch.object(installer, "prompt_knowledge_profile") as prompt:
            profile = installer.resolve_knowledge_profile(None, self.project)
        prompt.assert_not_called()
        self.assertEqual(profile, "install")

    def test_choice_is_requested_before_installing(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            installer, "prompt_knowledge_profile", return_value="none"
        ) as prompt, mock.patch.object(
            installer, "install", return_value={"plugin": "x"}
        ) as install_call, mock.patch.object(
            installer, "knowledge_state", return_value={"status": "optional"}
        ), mock.patch.object(
            installer.sys, "argv", ["x", "project", "opencode"]
        ), open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            installer.main()
        prompt.assert_called_once()
        install_call.assert_called_once()

    def test_installed_state_still_prints_usage(self):
        import io

        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            installer, "prompt_knowledge_profile", return_value="none"
        ), mock.patch.object(
            installer, "install", return_value={"plugin": "x"}
        ), mock.patch.object(
            installer, "knowledge_state", return_value={"status": "installed"}
        ), mock.patch.object(
            installer.sys, "argv", ["x", "project", "opencode"]
        ):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                installer.main()
        self.assertIn("使用方法", err.getvalue())
        self.assertIn("使用外挂知识库调优", err.getvalue())

    def test_cli_reports_optional_knowledge_and_writes_no_state(self):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("CANNBOT_")}
        result = subprocess.run(
            [
                sys.executable,
                str(PLUGIN_ROOT / "scripts/install_opencode.py"),
                "project",
                "opencode",
            ],
            cwd=str(self.project),
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["knowledge"]["status"], "optional")
        self.assertIn("外挂知识库", result.stderr)
        self.assertFalse((self.project / ".cannbot").exists())


if __name__ == "__main__":
    unittest.main()
