#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Provision the optional cannbot-knowledge consumer for this project.

This plugin owns dependency provisioning, mirroring the unified CANNBot
installer: ``plugin-install.json`` names the knowledge repository, the checkout
is cloned under ``<project>/.cannbot/dependencies/<plugin>/cannbot-knowledge``
and the knowledge repository's own ``install.sh consumer`` prepares the runtime,
Skill links, ``.cannbot/knowledge.env`` and the retrieval index.

Keeping provisioning here means the installed ``pypto-pro-kernel`` Skill never
downloads or rebuilds the knowledge base during a task; it only reads the
project config prepared by this installer.

The large documentation archive and the pinned source worktrees stay opt-in: the
consumer is invoked with ``--skip-resources`` unless
``CANNBOT_KNOWLEDGE_RESOURCES=1`` is set, so routine installs stay offline
instead of pulling several gigabytes.

Failures stay non-blocking, like every other CANNBot plugin: a missing
repository, runtime or index records ``pending`` with a repair command and the
main installation continues.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

PLUGIN = "pypto-pro-op-orchestrator"
DEPENDENCY = "cannbot-knowledge"
DEFAULT_REPOSITORY = "https://gitcode.com/cann/cannbot-knowledge.git"
DEFAULT_REF = "master"
ORCHESTRATOR = Path(__file__).resolve().parents[1]
INSTALLER = Path(__file__).resolve()
DEFINITION = ORCHESTRATOR / "plugin-install.json"
QUERY_SKILL = "knowledge-query"
QUERY_CLI = Path(QUERY_SKILL) / "scripts" / "knowledge_query.py"
INDEX_RELATIVE = Path("artifacts/indexes/knowledge.sqlite3")
CONFIG_RELATIVE = Path(".cannbot/knowledge.env")
REQUIRED_LAYOUT = (Path("knowledge"), Path("governance/schemas/registries.yaml"))
SKIP_DEPENDENCY_ENV = "CANNBOT_SKIP_DEPENDENCY_REPOS"
SKIP_CONSUMER_ENV = "CANNBOT_SKIP_KNOWLEDGE_INDEX"
SKIP_RESOURCES_ENV = "CANNBOT_SKIP_KNOWLEDGE_RESOURCES"
FETCH_RESOURCES_ENV = "CANNBOT_KNOWLEDGE_RESOURCES"
FULL_PROFILE_ENV = "CANNBOT_KNOWLEDGE_FULL"
PYTHON_ENV = "CANNBOT_PYTHON"
ROOT_ENV = "CANNBOT_KNOWLEDGE_ROOT"

# Optional knowledge this orchestrator does not consume: the CANN Runtime domain,
# the model-adaptation domain and the Ascend C API card tree, together with the
# two API-specific query Skills the knowledge installer links for a consumer
# profile.
EXCLUDED_CARD_TREES = (
    "knowledge/runtime",
    "knowledge/model",
    "knowledge/ops/ascendc/apis",
)
EXCLUDED_SKILLS = ("ascendc-api-knowledge-query", "runtime-api-knowledge-query")
PROMPT_BEGIN = "<!-- cannbot-knowledge:start -->"
PROMPT_END = "<!-- cannbot-knowledge:end -->"
ADAPTER_DIRS = {
    "claude": ".claude/skills",
    "opencode": ".opencode/skills",
    "trae": ".trae/skills",
    "cursor": ".cursor/skills",
    "copilot": ".github/skills",
}
PROMPT_FILES = {
    "codex": "AGENTS.md",
    "claude": "CLAUDE.md",
    "opencode": "AGENTS.md",
    "trae": ".trae/rules/cannbot-knowledge.md",
    "cursor": "AGENTS.md",
    "copilot": ".github/copilot-instructions.md",
}

LOGGER = logging.getLogger("install_knowledge")


def log(message=""):
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    if not LOGGER.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        LOGGER.addHandler(handler)
    LOGGER.handlers[0].stream = sys.stdout
    LOGGER.info(message)


def dependency_definition():
    """Return the dependency entry, or the built-in default when unreadable."""
    try:
        definition = json.loads(DEFINITION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        definition = {}
    for entry in definition.get("dependencies") or []:
        if isinstance(entry, dict) and entry.get("name") == DEPENDENCY:
            return {
                "repository": str(entry.get("repository") or DEFAULT_REPOSITORY),
                "ref": str(entry.get("ref") or DEFAULT_REF),
            }
    return {"repository": DEFAULT_REPOSITORY, "ref": DEFAULT_REF}


def tail(text, limit=300):
    text = " ".join(str(text or "").split())
    return text[-limit:]


def run(command, cwd=None, timeout=None):
    try:
        proc = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, "", str(error)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def repository_identity(url):
    value = str(url or "").strip().rstrip("/")
    return value[:-4] if value.endswith(".git") else value


def default_checkout(project):
    return Path(project) / ".cannbot" / "dependencies" / PLUGIN / DEPENDENCY


def read_env_value(path, key):
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            tokens = shlex.split(stripped, comments=True, posix=True)
        except ValueError:
            continue
        if tokens and tokens[0] == "export":
            tokens = tokens[1:]
        for token in tokens:
            if token.startswith(f"{key}="):
                return token.split("=", 1)[1]
    return None


def find_existing_root(project):
    """Reuse an already installed checkout instead of cloning a second copy."""
    candidates = []
    configured = os.environ.get(ROOT_ENV)
    if configured:
        candidates.append((Path(configured).expanduser(), ROOT_ENV))
    for parent in (project, *project.parents):
        config = parent / CONFIG_RELATIVE
        if not config.is_file():
            continue
        value = read_env_value(config, ROOT_ENV)
        if value:
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = config.parent / candidate
            candidates.append((candidate, str(config)))
        break
    for candidate in sorted(project.glob(f".cannbot/dependencies/*/{DEPENDENCY}")):
        candidates.append((candidate, "installed dependency"))
    for legacy in (project / ".opencode" / DEPENDENCY, project / DEPENDENCY):
        candidates.append((legacy, "legacy checkout"))
    for candidate, origin in candidates:
        if is_knowledge_root(candidate):
            return candidate.resolve(), origin
    return None, None


def is_knowledge_root(path):
    root = Path(path)
    if not root.is_dir():
        return False
    if not all((root / relative).exists() for relative in REQUIRED_LAYOUT):
        return False
    return (root / ".agents" / "skills" / QUERY_CLI).is_file()


def update_checkout(checkout, ref):
    origin = run(["git", "-C", str(checkout), "remote", "get-url", "origin"])[1]
    expected = repository_identity(dependency_definition()["repository"])
    if not origin or repository_identity(origin) != expected:
        return "skipped", f"unexpected origin: {origin or 'none'}"
    tracking = f"refs/remotes/origin/{ref}"
    fetch_ref = f"refs/heads/{ref}:{tracking}"
    code, _, err = run(
        ["git", "-C", str(checkout), "fetch", "origin", fetch_ref],
        timeout=1200,
    )
    if code != 0:
        return "skipped", "fetch failed, keeping the existing checkout: " + tail(err)
    code, _, err = run(
        ["git", "-C", str(checkout), "merge", "--ff-only", "FETCH_HEAD"], timeout=600
    )
    if code != 0:
        return "skipped", "fast-forward failed, keeping the existing checkout: " + tail(err)
    return "ok", "updated"


def ensure_checkout(project, root, check_only=False):
    """Return (status, detail). Never destroys an existing checkout."""
    root = Path(root)
    if root.exists():
        if not root.is_dir() or not (root / ".git").exists():
            return "skipped", f"{root} exists but is not a Git checkout"
        if check_only:
            return "ok", "existing checkout"
        status, detail = update_checkout(root, dependency_definition()["ref"])
        return ("ok", detail) if status == "ok" else ("reused", detail)
    if check_only:
        return "skipped", f"missing checkout: {root}"
    root.parent.mkdir(parents=True, exist_ok=True)
    definition = dependency_definition()
    code, _, err = run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            definition["ref"],
            definition["repository"],
            str(root),
        ],
        timeout=1800,
    )
    if code != 0:
        return "skipped", "clone failed: " + tail(err)
    return "ok", "cloned"


def resources_enabled():
    """Downloading the documentation archive and source worktrees is opt-in."""
    if os.environ.get(SKIP_RESOURCES_ENV) == "1":
        return False
    return os.environ.get(FETCH_RESOURCES_ENV) == "1"


def optional_domains_enabled():
    """Runtime and Ascend C API knowledge is opt-out; minimal is the default."""
    return os.environ.get(FULL_PROFILE_ENV) == "1"


def restrict_card_trees(root):
    """Keep the optional card trees out of the checkout without dirtying Git.

    Sparse checkout survives ``git fetch``/``merge --ff-only`` and leaves
    ``git status`` clean, unlike deleting the card files.
    """
    patterns = ["/*"]
    patterns.extend(f"!{tree.rstrip('/')}/" for tree in EXCLUDED_CARD_TREES)
    code, out, err = run(
        ["git", "-C", str(root), "sparse-checkout", "set", "--no-cone", *patterns]
    )
    if code != 0:
        return "skipped", tail(err or out)
    for tree in EXCLUDED_CARD_TREES:
        if (Path(root) / tree).exists():
            return "skipped", f"optional card tree is still present: {tree}"
    return "ok", "restricted"


def _owned_link(link, root, project):
    """Only retire links that this knowledge checkout owns."""
    try:
        target = Path(os.path.realpath(link))
    except OSError:
        return False
    for base in (
        Path(root).resolve(),
        (Path(project) / ".agents" / "skills").resolve(),
    ):
        if target == base or base in target.parents:
            return True
    return False


def _atomic_write(path, content):
    descriptor, temporary = tempfile.mkstemp(prefix=".cannbot-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_write_bytes(path, content):
    descriptor, temporary = tempfile.mkstemp(prefix=".cannbot-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


SOURCE_PROMPT = "AGENTS.md"


def protected_source_prompt(project):
    """Return the tracked plugin ``AGENTS.md`` when installing into the source tree.

    The core installer skips rewriting this template so a checkout never dirties
    its own ``AGENTS.md``. Knowledge provisioning runs afterwards, so it must
    preserve the same file instead of letting the consumer rewrite it.
    """
    target = Path(project) / SOURCE_PROMPT
    try:
        if target.resolve() != (ORCHESTRATOR / SOURCE_PROMPT).resolve():
            return None
    except OSError:
        return None
    return target


def snapshot_prompt(path):
    if path is None:
        return None
    try:
        return path.read_bytes()
    except OSError:
        return None


def restore_prompt(path, snapshot):
    if path is None:
        return
    if snapshot is None:
        try:
            path.unlink()
        except OSError:
            pass
        return
    try:
        if path.read_bytes() == snapshot:
            return
    except OSError:
        pass
    _atomic_write_bytes(path, snapshot)


OPT_IN_NOTICE = "仅当用户明确要求使用外挂知识库时，才执行以下读卡和检索流程。默认关闭。"


def prune_prompt_routes(path, minimal=True):
    """Drop the managed prompt rows that route to the retired Skills."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    if text.count(PROMPT_BEGIN) != 1 or text.count(PROMPT_END) != 1:
        return False
    start = text.index(PROMPT_BEGIN) + len(PROMPT_BEGIN)
    finish = text.index(PROMPT_END)
    if start > finish or path.is_symlink():
        return False
    body = text[start:finish]
    kept = [
        line
        for line in body.splitlines(keepends=True)
        if not minimal or not any(f"/{name}/SKILL.md" in line for name in EXCLUDED_SKILLS)
    ]
    updated = "".join(kept)
    if minimal:
        updated = updated.replace("三个检索入口共用", "检索入口共用")
    updated = updated.replace(
        "没有明确单卡路径时，在 CANN、昇腾 NPU、算子 DSL、图、模型或 Runtime 的首次领域决策前进入",
        "用户已启用外挂知识库且没有明确单卡路径时，进入",
    )
    if OPT_IN_NOTICE not in updated:
        updated = "\n\n" + OPT_IN_NOTICE + "\n" + updated
    if updated == body:
        return False
    _atomic_write(path, text[:start] + updated + text[finish:])
    return True


def prune_optional_skills(project, root, tool):
    """Remove the API-only Skill links and prompt routes the consumer installs."""
    project = Path(project)
    bases = [project / ".agents" / "skills"]
    adapter = ADAPTER_DIRS.get(tool)
    if adapter:
        bases.append(project / adapter)
    removed = []
    for base in bases:
        for name in EXCLUDED_SKILLS:
            link = base / name
            if not link.is_symlink() or not _owned_link(link, root, project):
                continue
            link.unlink()
            removed.append(link.relative_to(project).as_posix())
    for prompt in sorted(set(PROMPT_FILES.values())):
        if prune_prompt_routes(project / prompt):
            removed.append(prompt)
    return removed


def install_consumer(root, tool, project):
    installer = Path(root) / "install.sh"
    if not installer.is_file():
        return "skipped", f"missing installer: {installer}"
    command = [installer, tool, str(project), "consumer", "--skip-repository-update"]
    if not resources_enabled():
        command.append("--skip-resources")
    code, out, err = run(["bash", *command], cwd=str(root), timeout=1800)
    if code != 0:
        return "skipped", f"consumer exit {code}: " + tail(err or out)
    return "ok", "installed"


def repair_command(root, tool, project):
    """Re-run this provisioner so a repair also reapplies the opt-in prompt rules.

    Calling the upstream ``install.sh consumer`` directly would let it rewrite
    project instructions with the default retrieval routes, so route the repair
    through the plugin entry that runs the consumer and the prompt pruning.
    """
    command = [
        query_python(),
        str(INSTALLER),
        "--project",
        str(Path(project)),
        "--tool",
        tool,
    ]
    if root is not None and Path(root).exists():
        # Reuse the existing checkout: a repair must not fetch or reclone it,
        # matching the consumer's own ``--skip-repository-update``.
        command += ["--root", str(Path(root))]
    return " ".join(shlex.quote(item) for item in command)


def query_python():
    return os.environ.get(PYTHON_ENV) or sys.executable or "python3"


def verify(project, root):
    """Check the installed project config without writing anything."""
    project = Path(project)
    root = Path(root).resolve()
    config = project / CONFIG_RELATIVE
    if not config.is_file():
        return "skipped", f"missing {CONFIG_RELATIVE}", None
    canonical = (project / ".agents" / "skills" / QUERY_SKILL)
    if not canonical.exists():
        return "skipped", f"missing canonical Skill link: {canonical}", None
    if canonical.resolve() != (root / ".agents" / "skills" / QUERY_SKILL).resolve():
        return "skipped", f"{QUERY_SKILL} does not link to the knowledge checkout", None
    index = root / INDEX_RELATIVE
    if not index.is_file():
        return "skipped", f"missing retrieval index: {index}", None
    cli = root / ".agents" / "skills" / QUERY_CLI
    code, out, err = run(
        [query_python(), str(cli), "discover", "--json"],
        cwd=str(project),
        timeout=300,
    )
    if code != 0:
        return "skipped", "discover failed: " + tail(err or out), None
    try:
        payload = json.loads(out)
    except ValueError:
        return "skipped", "discover did not return JSON", None
    if payload.get("schema_version") != "knowledge-discovery.v1":
        return "skipped", "discover did not report knowledge-discovery.v1", None
    if not isinstance(payload.get("cards"), int) or payload["cards"] < 0:
        return "skipped", "discover did not report a card count", None
    try:
        if Path(payload.get("root", "")).resolve() != root:
            return "skipped", "discover confirmed a different knowledge root", None
    except OSError:
        return "skipped", "discover reported an unusable knowledge root", None
    provenance = (payload.get("index") or {}).get("content_fingerprint")
    details = {"cards": payload["cards"], "index": str(index), "fingerprint": provenance}
    return "ok", "verified", details


def _initial_result(project, root):
    root_path = Path(root).expanduser().resolve() if root else default_checkout(project)
    return {"dependency": DEPENDENCY, "root": str(root_path), "steps": {}, "reasons": {}}


def _skip_reason():
    for variable in (SKIP_DEPENDENCY_ENV, SKIP_CONSUMER_ENV):
        if os.environ.get(variable) == "1":
            return f"{variable}=1"
    return None


def _resolve_checkout(project, root, result):
    checkout = Path(result["root"])
    origin = "managed dependency" if root is None else "--root"
    if root is None and checkout.resolve() != checkout:
        origin = "reused linked checkout"
    if root is None and not checkout.exists():
        existing, why = find_existing_root(project)
        if existing is not None:
            checkout, origin = existing, f"reused {why}"
    result["root"] = str(checkout)
    result["origin"] = origin
    return checkout


def _prepare_checkout(project, checkout, check_only, report, result):
    if result["origin"] != "managed dependency" and checkout.exists():
        result["steps"]["checkout"] = "ok"
        return True
    report("检查知识仓（首次会克隆）", 20)
    status, detail = ensure_checkout(project, checkout, check_only)
    if status == "reused":
        result["steps"]["checkout"] = status
        result["update_warning"] = detail
        return True
    if status != "ok":
        result["steps"]["checkout"] = status
        result["reasons"]["checkout"] = detail
        result.update(status="pending", reason=detail)
        return False
    result["steps"]["checkout"] = "ok"
    return True


def _apply_card_profile(checkout, check_only, result):
    minimal = not optional_domains_enabled()
    if check_only:
        return minimal
    if not minimal:
        if (checkout / ".git").exists():
            code, out, err = run(["git", "-C", str(checkout), "sparse-checkout", "disable"])
            if code:
                result["steps"]["card_profile"] = "skipped"
                result["reasons"]["card_profile"] = tail(err or out)
                result.update(status="pending", reason="cannot restore full checkout: " + tail(err or out))
                return False
        result["steps"]["card_profile"] = "ok"
        result["profile"] = "full"
        return False
    status, detail = restrict_card_trees(checkout)
    result["steps"]["card_profile"] = status
    if status == "ok":
        result["profile"] = "minimal"
        return True
    result["reasons"]["card_profile"] = detail
    return False


def _run_consumer(checkout, tool, project, check_only, report, result):
    if check_only:
        return None
    report("运行知识库安装脚本（首次建索引约 60 秒）", 75)
    status, detail = install_consumer(checkout, tool, project)
    result["steps"]["consumer"] = status
    if status == "ok":
        return None
    result["reasons"]["consumer"] = detail
    return detail


def _prune_optional_skills(project, checkout, tool, minimal, check_only, result):
    if check_only:
        return
    if not minimal:
        for prompt in set(PROMPT_FILES.values()):
            prune_prompt_routes(project / prompt, minimal=False)
        return
    removed = prune_optional_skills(project, checkout, tool)
    result["steps"]["optional_skills"] = "pruned" if removed else "absent"
    if removed:
        result["pruned"] = removed


def _verify_and_finalize(project, checkout, tool, report, result):
    report("校验检索索引", 5)
    status, detail, index = verify(project, checkout)
    result["steps"]["verify"] = status
    if status != "ok":
        result["reasons"]["verify"] = detail
        result.update(
            status="pending",
            reason=detail,
            repair=repair_command(checkout, tool, project),
        )
        return
    result.update(status="ready", cards=index["cards"], index=index, reasons={})


def provision(project, tool="opencode", root=None, check_only=False, progress=None):
    """Provision and verify the consumer. Never raises; reports pending instead."""
    project = Path(project).expanduser().resolve()
    result = _initial_result(project, root)
    if tool not in PROMPT_FILES:
        result.update(status="unsupported", reason=f"外挂知识库暂不支持 {tool}")
        return result
    skipped = _skip_reason()
    if skipped:
        result.update(status="pending", reason=skipped)
        return result

    def report(message, weight):
        if progress is not None:
            progress(message, weight)

    checkout = _resolve_checkout(project, root, result)
    if not _prepare_checkout(project, checkout, check_only, report, result):
        return result
    if result["origin"] == "managed dependency":
        minimal = _apply_card_profile(checkout, check_only, result)
    else:
        result["profile"] = "existing"
        minimal = not optional_domains_enabled()
    if result.get("status") == "pending":
        return result
    # Installing from the plugin source tree must not rewrite its tracked
    # AGENTS.md, which is also the template copied into every other project.
    protected = protected_source_prompt(project)
    snapshot = snapshot_prompt(protected)
    try:
        consumer_failure = _run_consumer(checkout, tool, project, check_only, report, result)
        if consumer_failure:
            result.update(
                status="pending",
                reason=consumer_failure,
                repair=repair_command(checkout, tool, project),
            )
            return result
        _prune_optional_skills(project, checkout, tool, minimal, check_only, result)
        _verify_and_finalize(project, checkout, tool, report, result)
        return result
    finally:
        restore_prompt(protected, snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--tool", default="opencode")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="verify only; never clone or install")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = provision(args.project, tool=args.tool, root=args.root, check_only=args.check)
    if args.json or not sys.stdout.isatty():
        log(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        log(f"{DEPENDENCY}: {result['status']}")
        if result.get("reason"):
            log(f"  reason: {result['reason']}")
        if result.get("repair"):
            log(f"  repair: {result['repair']}")
    if args.strict and result["status"] != "ready":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
