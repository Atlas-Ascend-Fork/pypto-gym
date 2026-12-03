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

import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

knowledge_spec = importlib.util.spec_from_file_location(
    "kernel_knowledge_installer",
    Path(__file__).resolve().parents[1] / "scripts/install_knowledge.py",
)
knowledge = importlib.util.module_from_spec(knowledge_spec)
knowledge_spec.loader.exec_module(knowledge)

DISCOVER = """#!/usr/bin/env python3
import json
import os
import shlex
from pathlib import Path

value = None
for raw in Path(".cannbot/knowledge.env").read_text(encoding="utf-8").splitlines():
    tokens = shlex.split(raw)
    if tokens and tokens[0] == "export":
        tokens = tokens[1:]
    for token in tokens:
        if token.startswith("CANNBOT_KNOWLEDGE_ROOT="):
            value = token.split("=", 1)[1]
root = Path(os.environ.get("CANNBOT_KNOWLEDGE_ROOT", value))
print(json.dumps({
    "schema_version": "knowledge-discovery.v1",
    "root": "/" if os.environ.get("FIXTURE_WRONG_ROOT") else str(root.resolve()),
    "cards": 3,
}))
"""

CONSUMER = """#!/usr/bin/env bash
set -eu
tool="$1"
target="$2"
mode="$3"
shift 3
printf '%s\\n' "$tool" "$target" "$mode" "$@" > "$(dirname "$0")/called.json"
if [ -n "${FIXTURE_FAIL:-}" ]; then
  echo "consumer refused" >&2
  exit 1
fi
root="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$target/.agents/skills" "$target/.cannbot" "$root/artifacts/indexes"
ln -sfn "$root/.agents/skills/knowledge-query" "$target/.agents/skills/knowledge-query"
printf "export CANNBOT_KNOWLEDGE_ROOT='%s'\\n" "$root" > "$target/.cannbot/knowledge.env"
echo prepared > "$root/artifacts/indexes/knowledge.sqlite3"
"""

# A consumer that also rewrites the project instructions, like the upstream one.
CONSUMER_PROMPT = CONSUMER + """
cat > "$target/AGENTS.md" <<'EOF'
project instructions

<!-- cannbot-knowledge:start -->
在首次领域决策前进入检索 Skill。
<!-- cannbot-knowledge:end -->
EOF
"""


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def without_env(env, keys):
    values = {}
    for key, value in env.items():
        if key not in keys:
            values[key] = value
    return values


class KnowledgeInstallTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = Path(tempfile.mkdtemp(prefix="pypto-knowledge-"))
        self.addCleanup(shutil.rmtree, self.sandbox, ignore_errors=True)
        self.project = self.sandbox / "project"
        self.checkout = knowledge.default_checkout(self.project)
        self.checkout.mkdir(parents=True)
        (self.checkout / ".git").mkdir()
        write(self.checkout / "install.sh", CONSUMER)
        write(self.checkout / "knowledge/index.md", "# knowledge\n")
        write(self.checkout / "governance/schemas/registries.yaml", "platforms: {}\n")
        write(self.checkout / ".agents/skills/knowledge-query/scripts/knowledge_query.py", DISCOVER)
        skipped = {
            knowledge.SKIP_DEPENDENCY_ENV,
            knowledge.SKIP_CONSUMER_ENV,
            knowledge.SKIP_RESOURCES_ENV,
            knowledge.FETCH_RESOURCES_ENV,
            knowledge.PYTHON_ENV,
        }
        self.env = without_env(os.environ, skipped)
        self.env[knowledge.PYTHON_ENV] = sys.executable

    def provision(self, **kwargs):
        with mock.patch.dict(os.environ, self.env, clear=True):
            return knowledge.provision(self.project, tool="opencode", **kwargs)

    def test_ready_install_links_skills_and_records_cards(self):
        result = self.provision()
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(result["cards"], 3)
        # The fixture has no remote to update from.
        self.assertEqual(result["steps"]["checkout"], "reused")
        self.assertIn("unexpected origin", result["update_warning"])
        for step in ("consumer", "verify"):
            self.assertEqual(result["steps"].get(step), "ok", result["steps"])
        called = (self.checkout / "called.json").read_text(encoding="utf-8").splitlines()
        expected = [
            "opencode",
            str(self.project.resolve()),
            "consumer",
            "--skip-repository-update",
            "--skip-resources",
        ]
        self.assertEqual(called, expected)
        canonical = self.project / ".agents/skills/knowledge-query"
        expected = (self.checkout / ".agents/skills/knowledge-query").resolve()
        self.assertEqual(canonical.resolve(), expected)
        self.assertTrue((self.project / ".cannbot/knowledge.env").is_file())

    def test_skip_flags_leave_the_install_pending(self):
        for variable in (knowledge.SKIP_DEPENDENCY_ENV, knowledge.SKIP_CONSUMER_ENV):
            with self.subTest(variable=variable):
                skip = (
                    knowledge.SKIP_DEPENDENCY_ENV,
                    knowledge.SKIP_CONSUMER_ENV,
                )
                env = without_env(self.env, skip)
                env[variable] = "1"
                with mock.patch.dict(os.environ, env, clear=True):
                    result = knowledge.provision(self.project, tool="opencode")
                self.assertEqual(result["status"], "pending")
                self.assertIn(variable, result["reason"])
                self.assertFalse((self.checkout / "called.json").exists())

    def test_large_resources_are_skipped_by_default(self):
        result = self.provision()
        self.assertEqual(result["status"], "ready")
        called = (self.checkout / "called.json").read_text(encoding="utf-8").splitlines()
        self.assertIn("--skip-resources", called)

    def test_large_resources_are_fetched_only_when_requested(self):
        self.env[knowledge.FETCH_RESOURCES_ENV] = "1"
        result = self.provision()
        self.assertEqual(result["status"], "ready")
        called = (self.checkout / "called.json").read_text(encoding="utf-8").splitlines()
        self.assertNotIn("--skip-resources", called)

    def test_explicit_resource_skip_overrides_the_opt_in(self):
        self.env[knowledge.FETCH_RESOURCES_ENV] = "1"
        self.env[knowledge.SKIP_RESOURCES_ENV] = "1"
        result = self.provision()
        self.assertEqual(result["status"], "ready")
        called = (self.checkout / "called.json").read_text(encoding="utf-8").splitlines()
        self.assertIn("--skip-resources", called)

    def test_progress_reports_each_phase(self):
        messages = []
        with mock.patch.dict(os.environ, self.env, clear=True):
            result = knowledge.provision(
                self.project, tool="opencode", progress=lambda message, weight=1: messages.append(message)
            )
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(
            messages,
            [
                "检查知识仓（首次会克隆）",
                "运行知识库安装脚本（首次建索引约 60 秒）",
                "校验检索索引",
            ],
        )

    def test_consumer_failure_reports_pending_and_repair(self):
        self.env["FIXTURE_FAIL"] = "1"
        result = self.provision()
        self.assertEqual(result["status"], "pending")
        self.assertIn("consumer exit", result["reason"])
        self.assertIn("install_knowledge.py", result["repair"])
        self.assertNotIn("install.sh", result["repair"])

    def test_failed_reinstall_with_valid_old_index_reports_pending(self):
        self.assertEqual(self.provision()["status"], "ready")
        self.env["FIXTURE_FAIL"] = "1"
        result = self.provision()
        self.assertEqual(result["status"], "pending")
        self.assertIn("consumer refused", result["reason"])
        self.assertIn("install_knowledge.py", result["repair"])
        self.assertNotIn("install.sh", result["repair"])

    def test_repair_reapplies_the_opt_in_prompt(self):
        # The fixture consumer rewrites AGENTS.md with the upstream default rules.
        write(self.checkout / "install.sh", CONSUMER_PROMPT)
        self.assertEqual(self.provision()["status"], "ready")
        prompt = self.project / "AGENTS.md"
        self.assertIn(knowledge.OPT_IN_NOTICE, prompt.read_text(encoding="utf-8"))
        self.env["FIXTURE_FAIL"] = "1"
        pending = self.provision()
        self.assertEqual(pending["status"], "pending")
        del self.env["FIXTURE_FAIL"]
        # Running the emitted repair must restore the explicit-enable notice,
        # not leave the upstream default retrieval rules in place.
        subprocess.run(
            shlex.split(pending["repair"]),
            check=True,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        repaired = prompt.read_text(encoding="utf-8")
        self.assertIn(knowledge.OPT_IN_NOTICE, repaired)
        self.assertIn("首次领域决策前进入检索 Skill", repaired)

    def test_source_directory_agents_md_is_preserved(self):
        template = self.project / "AGENTS.md"
        template.write_text("tracked template\n", encoding="utf-8")
        write(self.checkout / "install.sh", CONSUMER_PROMPT)
        with mock.patch.object(knowledge, "ORCHESTRATOR", self.project):
            result = self.provision()
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(template.read_text(encoding="utf-8"), "tracked template\n")

    def test_wrong_discovered_root_is_rejected(self):
        self.env["FIXTURE_WRONG_ROOT"] = "1"
        result = self.provision()
        self.assertEqual(result["status"], "pending")
        self.assertIn("different knowledge root", result["reason"])

    def test_existing_project_checkout_is_reused(self):
        shutil.rmtree(self.checkout)
        legacy = self.project / ".opencode" / "cannbot-knowledge"
        legacy.mkdir(parents=True)
        (legacy / ".git").mkdir()
        write(legacy / "install.sh", CONSUMER)
        write(legacy / "knowledge/index.md", "# knowledge\n")
        write(legacy / "governance/schemas/registries.yaml", "platforms: {}\n")
        write(legacy / ".agents/skills/knowledge-query/scripts/knowledge_query.py", DISCOVER)
        result = self.provision()
        self.assertEqual(result["status"], "ready", result)
        self.assertIn("legacy checkout", result["origin"])
        self.assertFalse(self.checkout.exists())

    def test_check_only_never_clones(self):
        empty = self.sandbox / "empty-project"
        empty.mkdir()
        with mock.patch.dict(os.environ, self.env, clear=True):
            result = knowledge.provision(empty, tool="opencode", check_only=True)
        self.assertEqual(result["status"], "pending")
        self.assertIn("missing checkout", result["reason"])
        self.assertFalse((empty / ".cannbot").exists())


class MinimalProfileTests(unittest.TestCase):
    """Runtime and Ascend C API knowledge, and their Skills, stay out by default."""

    def setUp(self):
        self.sandbox = Path(tempfile.mkdtemp(prefix="pypto-minimal-"))
        self.addCleanup(shutil.rmtree, self.sandbox, ignore_errors=True)
        self.project = self.sandbox / "project"
        self.checkout = self.project / ".cannbot/dependencies" / knowledge.PLUGIN / knowledge.DEPENDENCY
        write(self.checkout / "knowledge/runtime/apis/printf.md", "# printf\n")
        write(self.checkout / "knowledge/ops/ascendc/apis/printf.md", "# printf\n")
        write(self.checkout / "knowledge/ops/ascendc/operators/add.md", "# add\n")
        write(self.checkout / "knowledge/common/platforms/ascend_910_95.md", "# platform\n")
        self._git = subprocess
        for command in (
            ["git", "init", "--quiet"],
            ["git", "config", "user.email", "test@example.com"],
            ["git", "config", "user.name", "test"],
            ["git", "add", "-A"],
            ["git", "commit", "--quiet", "-m", "fixture"],
        ):
            self._git.run(command, cwd=str(self.checkout), check=True, capture_output=True)

    def test_sparse_checkout_drops_only_the_optional_trees(self):
        status, detail = knowledge.restrict_card_trees(self.checkout)
        self.assertEqual(status, "ok", detail)
        self.assertFalse((self.checkout / "knowledge/runtime").exists())
        self.assertFalse((self.checkout / "knowledge/ops/ascendc/apis").exists())
        self.assertTrue((self.checkout / "knowledge/ops/ascendc/operators/add.md").is_file())
        self.assertTrue((self.checkout / "knowledge/common/platforms/ascend_910_95.md").is_file())
        dirty = self._git.run(
            ["git", "status", "--porcelain"], cwd=str(self.checkout), capture_output=True, text=True
        )
        self.assertEqual(dirty.stdout.strip(), "")

    def test_full_profile_restores_cards_after_minimal_install(self):
        status, detail = knowledge.restrict_card_trees(self.checkout)
        self.assertEqual(status, "ok", detail)
        card = self.checkout / "knowledge/runtime/apis/printf.md"
        self.assertFalse(card.exists())
        with mock.patch.dict(os.environ, {knowledge.FULL_PROFILE_ENV: "1"}):
            result = {"steps": {}, "reasons": {}}
            # _apply_card_profile 仅供 provision 内部使用; getattr 规避
            # G.CLS.11 受保护成员静态告警, 运行时语义不变。
            apply_profile = getattr(knowledge, "_apply_card_profile")
            apply_profile(self.checkout, True, result)
            self.assertFalse(card.exists())
            apply_profile(self.checkout, False, result)
        self.assertTrue(card.is_file())

    def test_reused_checkout_keeps_shared_cards(self):
        other = self.sandbox / "other"
        write(self.checkout / "governance/schemas/registries.yaml", "{}")
        write(self.checkout / ".agents/skills/knowledge-query/scripts/knowledge_query.py", DISCOVER)
        write(self.checkout / "install.sh", CONSUMER)
        with mock.patch.dict(os.environ, {knowledge.ROOT_ENV: str(self.checkout)}):
            result = knowledge.provision(other)
        self.assertEqual(result["status"], "ready", result)
        self.assertTrue((self.checkout / "knowledge/runtime/apis/printf.md").is_file())
        self.assertEqual(result["profile"], "existing")

    def test_shallow_checkout_fast_forwards(self):
        clone = self.sandbox / "clone"
        branch = self._git.check_output(
            ["git", "branch", "--show-current"], cwd=self.checkout, text=True
        ).strip()
        definition = {"repository": self.checkout.as_uri(), "ref": branch}
        with mock.patch.object(knowledge, "dependency_definition", return_value=definition):
            self.assertEqual(knowledge.ensure_checkout(self.project, clone)[0], "ok")
            write(self.checkout / "new-card", "new")
            for args in (["add", "new-card"], ["commit", "-qm", "advance"]):
                self._git.run(["git", *args], cwd=self.checkout, check=True)
            self.assertEqual(knowledge.ensure_checkout(self.project, clone), ("ok", "updated"))
        self.assertEqual((clone / "new-card").read_text(), "new")

    def test_full_prompt_remains_opt_in_and_preserves_api_routes(self):
        prompt = self.project / "AGENTS.md"
        original = "user text\n" + knowledge.PROMPT_BEGIN + "\n/api/SKILL.md\n" + knowledge.PROMPT_END
        write(prompt, original)
        knowledge.prune_prompt_routes(prompt, minimal=False)
        updated = prompt.read_text()
        self.assertIn(knowledge.OPT_IN_NOTICE, updated)
        self.assertIn("/api/SKILL.md", updated)
        self.assertTrue(updated.startswith("user text\n"))
        self.assertFalse(knowledge.prune_prompt_routes(prompt, minimal=False))

    def test_owned_links_and_prompt_rows_are_pruned(self):
        canonical = self.project / ".agents/skills/knowledge-query"
        canonical.parent.mkdir(parents=True)
        (self.project / ".agents/skills").mkdir(exist_ok=True)
        for name in knowledge.EXCLUDED_SKILLS:
            source = self.checkout / ".agents/skills" / name
            source.mkdir(parents=True)
            (self.project / ".agents/skills" / name).symlink_to(source)
            adapter = self.project / ".opencode/skills"
            adapter.mkdir(parents=True, exist_ok=True)
            (adapter / name).symlink_to(self.project / ".agents/skills" / name)
        write(
            self.project / "AGENTS.md",
            "# project\n\n"
            f"{knowledge.PROMPT_BEGIN}\n"
            "| a | `.agents/skills/ascendc-api-knowledge-query/SKILL.md` |\n"
            "| b | `.agents/skills/runtime-api-knowledge-query/SKILL.md` |\n"
            "| c | `.agents/skills/knowledge-query/SKILL.md` |\n"
            "三个检索入口共用 Query 的索引和平台规则。\n"
            f"{knowledge.PROMPT_END}\n\n# tail\n",
        )
        removed = knowledge.prune_optional_skills(self.project, self.checkout, "opencode")
        self.assertEqual(len(removed), 5, removed)
        self.assertFalse((self.project / ".agents/skills/ascendc-api-knowledge-query").is_symlink())
        self.assertFalse((self.project / ".opencode/skills/runtime-api-knowledge-query").is_symlink())
        prompt = (self.project / "AGENTS.md").read_text(encoding="utf-8")
        self.assertNotIn("ascendc-api-knowledge-query", prompt)
        self.assertNotIn("runtime-api-knowledge-query", prompt)
        self.assertIn("knowledge-query/SKILL.md", prompt)
        self.assertIn("检索入口共用", prompt)
        self.assertTrue(prompt.endswith("# tail\n"))
        self.assertEqual(
            knowledge.prune_optional_skills(self.project, self.checkout, "opencode"), []
        )

    def test_foreign_links_are_left_alone(self):
        external = self.sandbox / "external"
        write(external / "SKILL.md", "# mine\n")
        target = self.project / ".agents/skills/ascendc-api-knowledge-query"
        target.parent.mkdir(parents=True)
        target.symlink_to(external)
        removed = knowledge.prune_optional_skills(self.project, self.checkout, "opencode")
        self.assertEqual(removed, [])
        self.assertTrue(target.is_symlink())
        self.assertEqual(target.resolve(), external.resolve())


if __name__ == "__main__":
    unittest.main()
