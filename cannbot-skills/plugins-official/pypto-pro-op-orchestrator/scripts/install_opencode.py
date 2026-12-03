#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
Install the PyPTO-Pro skills and their entry point for the selected tool.

Uses the existing Python environment; does not install PyPTO-Pro/CANN or run
network or device commands.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import sys
import tempfile
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path



def filesystem_path(path):
    """Use extended Windows paths for deep bundled skill resources."""
    path = Path(path).absolute()
    value = str(path)
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        value = (
            "\\\\?\\UNC\\" + value[2:]
            if value.startswith("\\\\")
            else "\\\\?\\" + value
        )
        return Path(value)
    return path


def display_path(path):
    value = str(path)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    return value.replace("\\", "/")


def is_link(path):
    # Windows directory junctions are reparse points too, and can redirect writes
    # even when the account cannot create ordinary symbolic links.
    if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
        return True
    # Path.is_junction was added in Python 3.12; init.sh also supports 3.10/3.11.
    if os.name == "nt":
        try:
            return path.lstat().st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
        except (FileNotFoundError, NotADirectoryError):
            pass
    return False


ORCHESTRATOR = filesystem_path(Path(__file__).resolve().parents[1])
PLUGIN = "pypto-pro-op-orchestrator"
SKILLS = (
    "pypto-pro-kernel",
    "pypto-pro-mc2-op",
    "pypto-pro-op-perf-panko-manual",
)


AGENT_ROLES = ("planner", "coder", "debugger", "verifier", "optimizer", "tool", "auto-tuner-panko")
AGENTS = tuple(f"pypto-pro-op-{role}" for role in AGENT_ROLES)
RECEIPT = f"{PLUGIN}-install.json"
BEGIN = f"<!-- cannbot:{PLUGIN}:begin -->"
END = f"<!-- cannbot:{PLUGIN}:end -->"
OLD_MARKER = "<!-- cannbot:pypto-pro-router:1 -->"
IGNORED = {"__pycache__", ".pytest_cache", "node_modules", ".DS_Store"}
TOOLS = ("opencode", "claude", "trae", "cursor", "copilot", "codearts")
# External knowledge is an optional add-on, installed only on explicit request.
KNOWLEDGE_ENV = "CANNBOT_KNOWLEDGE"
KNOWLEDGE_CONFIG = ".cannbot/knowledge.env"


class InstallError(Exception):
    """An installation conflict or validation failure."""


def digest(content):
    return hashlib.sha256(content).hexdigest()


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise InstallError(f"expected a JSON object: {path}")
    return value


def _regular_file_or_missing(path, description):
    if is_link(path) or (path.exists() and not path.is_file()):
        raise InstallError(f"{description} must be a regular file: {path}")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def read_jsonc(path):
    """Read OpenCode's JSONC without treating URL/comment text in strings as syntax."""
    source = path.read_bytes().decode("utf-8-sig")
    output = []
    index = 0
    quoted = False
    escaped = False
    while index < len(source):
        char = source[index]
        if quoted:
            output.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
            output.append(char)
        elif source.startswith("//", index):
            end = source.find("\n", index)
            index = len(source) if end < 0 else end
            output.append("\n")
            continue
        elif source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end < 0:
                raise InstallError(f"unterminated JSONC comment: {path}")
            index = end + 2
            output.append(" ")
            continue
        else:
            output.append(char)
        index += 1
    text = "".join(output)
    output = []
    quoted = escaped = False
    for index, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "," and text[index + 1:].lstrip().startswith(("}", "]")):
            continue
        output.append(char)
    value = json.loads("".join(output))
    if not isinstance(value, dict):
        raise InstallError(f"expected a JSONC object: {path}")
    return value


def render(content, config):
    return content.replace("$CANNBOT_CONFIG_ROOT", display_path(config))


def config_directory(project, tool, global_level=False):
    home = Path.home()
    if tool == "trae":
        variant = next(
            (
                name
                for name in (".trae-cn", ".marscode", ".traecli")
                if (home / name).is_dir()
            ),
            ".trae-cn",
        )
        name = ".trae" if not global_level and variant == ".trae-cn" else variant
    else:
        name = {
            "opencode": ".opencode",
            "claude": ".claude",
            "cursor": ".cursor",
            "copilot": ".github",
            "codearts": ".codeartsdoer",
        }[tool]
    if global_level:
        if tool == "opencode":
            return (
                Path(os.environ.get("XDG_CONFIG_HOME", str(home / ".config")))
                / "opencode"
            )
        if tool == "copilot":
            return home / ".copilot"
        return home / name
    return project / name


def _safe_relative(name):
    if not isinstance(name, str) or not name or name == ".":
        raise InstallError(f"unsafe installation receipt path: {name!r}")
    path = Path(name)
    if (
        not path.parts
        or path.anchor
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or ":" in name
    ):
        raise InstallError(f"unsafe installation receipt path: {name}")
    return path


def _no_link_parents(path, root):
    """Never write or retire a resource through an arbitrary directory symlink."""
    for parent in (path, *path.parents):
        if parent == root:
            return
        if is_link(parent):
            raise InstallError(f"installation path is a symlink: {parent}")
        if parent.exists() and not parent.is_dir():
            raise InstallError(f"installation parent must be a directory: {parent}")
    raise InstallError(f"installation path is outside config root: {path}")


def _resources(source, prefix, config=None):
    if not source.is_dir():
        raise InstallError(f"required installation resource is missing: {source}")
    result = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in IGNORED for part in relative.parts) or not path.is_file():
            continue
        content = path.read_bytes()
        if config is not None and path.suffix == ".md":
            document = render(content.decode("utf-8"), config)
            if relative == Path("multi-agent-workflow.md"):
                document = document.replace("](../AGENTS.md)", f"](../agents/{PLUGIN}.md)")
            content = document.encode("utf-8")
        result[(Path(prefix) / relative).as_posix()] = content
    return result


def _load_previous(config):
    path = config / RECEIPT
    _regular_file_or_missing(path, "installation receipt")
    if not path.is_file():
        return {}
    previous = read_json(path)
    if (
        previous.get("plugin") != PLUGIN
        or previous.get("schema") != "cannbot.kernel-install/1"
    ):
        raise InstallError(f"unrecognized installation receipt: {path}")
    owned = previous.get("owned_files", {})
    if not isinstance(owned, dict) or any(
        not isinstance(value, str) or len(value) != 64 for value in owned.values()
    ):
        raise InstallError(f"invalid owned-file fingerprints: {path}")
    for name in owned:
        _safe_relative(name)
    return previous


def _reject_legacy_installation(config, root_target, previous, tool):
    """Refuse old active entry points; do not migrate or claim shared resources."""

    def reject(path):
        raise InstallError(
            f"legacy PyPTO-Pro installation detected: {path}; "
            "initialize in a new working directory (or a separate global config directory)"
        )

    old_receipt = config / "scriptor-install.json"
    _regular_file_or_missing(old_receipt, "legacy installation receipt")
    if old_receipt.is_file():
        value = read_json(old_receipt)
        workflows = value.get("workflows")
        if (
            value.get("schema") == "cannbot.scriptor-install/1"
            and isinstance(workflows, list)
            and PLUGIN in workflows
        ):
            reject(old_receipt)
    brand = config / "cannbot-manifest.json"
    _regular_file_or_missing(brand, "brand manifest")
    if brand.is_file():
        value = read_json(brand)
        if (
            value.get("team") == PLUGIN
            and value.get("schema") != "cannbot.kernel-install/1"
        ):
            reject(brand)
    for path in (root_target, config / "agents" / f"{PLUGIN}.md"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        old_primary = (
            text.lstrip().startswith("---")
            and f"name: {PLUGIN}" in text.split("---", 2)[1].splitlines()
        )
        if OLD_MARKER in text or (
            old_primary
            and any(
                name in text for name in ("pypto-pro-docs-search", "pypto-pro-scriptor")
            )
        ):
            reject(path)
    if tool != "opencode":
        return
    for name in (
        "pypto-pro-op-lint.ts",
        "pypto-pro-state-transition.ts",
        "pypto-pro-scriptor.ts",
    ):
        relative = f"plugins/{name}"
        if name == "pypto-pro-op-lint.ts" and relative in previous.get(
            "owned_files", {}
        ):
            continue  # Receipt retirement below verifies its hash before backup.
        path = config / relative
        if path.exists() or is_link(path):
            reject(path)


def _managed_prompt(content):
    return f"{BEGIN}\n{content.rstrip()}\n{END}"


def _root_prompt(target, content, previous):
    if not target.exists() and not is_link(target):
        return f"{BEGIN}\n{content.rstrip()}\n{END}\n".encode("utf-8")
    if is_link(target) or not target.is_file():
        raise InstallError(f"root instructions must be a regular file: {target}")
    existing = target.read_bytes().decode("utf-8")
    block = _managed_prompt(content)
    if BEGIN in existing or END in existing:
        if (
            existing.count(BEGIN) != 1
            or existing.count(END) != 1
            or existing.index(BEGIN) > existing.index(END)
        ):
            raise InstallError(f"ambiguous managed instruction block: {target}")
        managed = existing[existing.index(BEGIN): existing.index(END) + len(END)]
        expected = previous.get("managed_prompt_sha256")
        if expected is None or digest(managed.encode("utf-8")) != expected:
            raise InstallError(
                "managed root instructions were modified; save edits outside the managed block, "
                f"restore or remove the block, then retry: {target}"
            )
        return (
            existing[: existing.index(BEGIN)]
            + block
            + existing[existing.index(END) + len(END):]
        ).encode("utf-8")
    return (existing.rstrip() + "\n\n" + block + "\n").encode("utf-8")


def _jsonc_tokens(source):
    """Return significant token spans, retaining all original text for editing."""
    tokens = []
    index = 0
    while index < len(source):
        char = source[index]
        if char.isspace() or (index == 0 and char == "\ufeff"):
            index += 1
            continue
        if source.startswith("//", index):
            end = source.find("\n", index)
            index = len(source) if end < 0 else end
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end < 0:
                raise InstallError("unterminated JSONC comment")
            index = end + 2
            continue
        start = index
        if char == '"':
            index += 1
            escaped = False
            while index < len(source):
                current = source[index]
                index += 1
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    break
        elif char in "{}[]:,":
            index += 1
        else:
            while (
                index < len(source)
                and not source[index].isspace()
                and source[index] not in "{}[]:,/"
            ):
                index += 1
            if index == start:
                raise InstallError(f"unexpected JSONC syntax at character {index}")
        tokens.append((source[start:index], start, index))
    return tokens


def _select_primary_in_jsonc(source):
    """Edit only the top-level default_agent; preserve comments and formatting."""
    tokens = _jsonc_tokens(source)
    members = []
    index = 1  # read_jsonc has already validated the root object.
    while tokens[index][0] != "}":
        key, key_start, _ = tokens[index]
        index += 2  # key and colon
        value_start = tokens[index][1]
        depth = 0
        while True:
            token, _, value_end = tokens[index]
            if token in {"{", "["}:
                depth += 1
            elif token in {"}", "]"}:
                depth -= 1
            index += 1
            if depth == 0:
                break
        members.append((json.loads(key), key_start, value_start, value_end))
        if tokens[index][0] == ",":
            index += 1
    defaults = [member for member in members if member[0] == "default_agent"]
    if len(defaults) > 1:
        raise InstallError(
            "OpenCode configuration contains duplicate default_agent keys"
        )
    encoded = json.dumps(PLUGIN)
    if defaults:
        _, _, start, end = defaults[0]
        return source[:start] + encoded + source[end:]
    close = tokens[index][1]
    closing_line = source.rfind("\n", 0, close) + 1
    closing_indent = source[closing_line:close]
    trailing_comma = tokens[index - 1][0] == ","
    if not closing_indent.strip():
        newline = "\r\n" if "\r\n" in source else "\n"
        indent = closing_indent + "  "
        if members:
            key_start = members[0][1]
            key_line = source.rfind("\n", 0, key_start) + 1
            candidate = source[key_line:key_start]
            if not candidate.strip():
                indent = candidate
        position = closing_line
        addition = (
            indent
            + '"default_agent": '
            + encoded
            + ("," if trailing_comma else "")
            + newline
        )
    else:
        position = close
        addition = (
            (" " if members else "")
            + '"default_agent": '
            + encoded
            + ("," if trailing_comma else "")
        )
    edits = [(position, addition)]
    if members and not trailing_comma:
        edits.append((members[-1][3], ","))
    # At equal offsets insert the member before its separating comma.
    for position, addition in sorted(edits, key=lambda item: item[0], reverse=True):
        source = source[:position] + addition + source[position:]
    return source


def _opencode_configuration(config):
    paths = [config / "opencode.json", config / "opencode.jsonc"]
    existing = [path for path in paths if path.exists() or is_link(path)]
    if len(existing) > 1:
        raise InstallError(
            f"both opencode.json and opencode.jsonc exist in {config}; select one configuration"
        )
    path = existing[0] if existing else paths[0]
    if is_link(path):
        raise InstallError(f"OpenCode configuration is a symlink: {path}")
    if path.exists():
        value = read_jsonc(path)
    else:
        value = {"$schema": "https://opencode.ai/config.json"}
    previous_default = value.get("default_agent")
    if previous_default is not None and not isinstance(previous_default, str):
        raise InstallError(f"OpenCode default_agent must be a string or null: {path}")
    if path.exists():
        source = path.read_bytes().decode("utf-8")
        if previous_default is not None:
            return path.name, source.encode("utf-8")
        return path.name, _select_primary_in_jsonc(source).encode("utf-8")
    value["default_agent"] = PLUGIN
    return path.name, json_bytes(value)


def _atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".cannbot-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class _InstallTransaction:
    """Undo completed writes and moves if an installation operation fails."""

    def __init__(self):
        self.undo = []
        self.directories = []

    def mkdir(self, path):
        missing = []
        while not path.exists():
            missing.append(path)
            path = path.parent
        for directory in reversed(missing):
            directory.mkdir()
            self.directories.append(directory)

    def write(self, path, content):
        self.mkdir(path.parent)
        original = path.read_bytes() if path.is_file() else None
        mode = stat.S_IMODE(path.stat().st_mode) if original is not None else None
        self.undo.append(("write", path, original, mode))
        _atomic_write(path, content)

    def move(self, path, destination):
        self.mkdir(destination.parent)
        # Move links themselves, including Windows junctions. Neither the
        # transaction nor its rollback traverses their external targets.
        if is_link(path):
            os.replace(path, destination)
        else:
            shutil.move(str(path), str(destination))
        self.undo.append(("move", path, destination))

    def copymode(self, source, target):
        previous = stat.S_IMODE(target.stat().st_mode)
        if previous != stat.S_IMODE(source.stat().st_mode):
            self.undo.append(("mode", target, previous))
            shutil.copymode(source, target)

    def rollback(self):
        errors = []
        for action in reversed(self.undo):
            try:
                kind, path, *values = action
                if kind == "write":
                    content, mode = values
                    if content is None:
                        if path.exists() or is_link(path):
                            path.unlink()
                    else:
                        _atomic_write(path, content)
                        path.chmod(mode)
                elif kind == "move":
                    destination = values[0]
                    if path.exists() or is_link(path):
                        path.unlink()
                    if is_link(destination):
                        os.replace(destination, path)
                    else:
                        shutil.move(str(destination), str(path))
                else:
                    path.chmod(values[0])
            except OSError as exc:
                errors.append(str(exc))
        for directory in reversed(self.directories):
            try:
                directory.rmdir()
            except OSError as exc:
                errors.append(str(exc))
        return errors


class ProgressBar:
    """Character progress bar; plain step lines when stderr is not a terminal."""

    def __init__(self, stream=None, width=24):
        self.stream = stream or sys.stderr
        self.width = width
        self.interactive = self.stream.isatty()
        self.total = 1.0
        self.done = 0.0
        self.counter = 0
        self.drawn = False

    @staticmethod
    def _display_width(text):
        return sum(
            2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
            for char in text
        )

    @classmethod
    def _fit(cls, text, limit):
        """Truncate and pad by terminal columns, not Python characters."""
        kept = []
        width = 0
        for char in text:
            step = 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
            if width + step > limit - 1:
                kept.append("…")
                width += 1
                break
            kept.append(char)
            width += step
        return "".join(kept) + " " * max(0, limit - width)

    def plan(self, total):
        self.total = float(max(total, 1))

    def step(self, message, weight=1):
        self.done = min(self.total, self.done + weight)
        self.counter += 1
        if not self.interactive:
            print(f"  [{self.counter:02d}] {message}", file=self.stream, flush=True)
            return
        fraction = self.done / self.total
        filled = int(round(fraction * self.width))
        bar = "█" * filled + "░" * (self.width - filled)
        line = f"\r{self._fit(message, 42)}[{bar}] {int(fraction * 100):3d}%"
        self.stream.write(line)
        self.stream.flush()
        self.drawn = True

    def finish(self):
        if not self.interactive:
            return
        self.done = self.total
        self.step("完成", 0)
        self.stream.write("\n")
        self.stream.flush()


def install(project, *, tool="opencode", global_level=False):
    project = filesystem_path(Path(project).absolute())
    if global_level and is_link(project):
        raise InstallError(f"config root must be a regular directory: {project}")
    project = filesystem_path(project.resolve())
    config = project if global_level else config_directory(project, tool)
    if is_link(config):
        raise InstallError(f"config root must be a regular directory: {config}")
    if config.exists() and not config.is_dir():
        raise InstallError(f"config root must be a regular directory: {config}")
    previous = _load_previous(config)
    root_name = "CLAUDE.md" if tool == "claude" else "AGENTS.md"
    root_target = (config if global_level else project) / root_name
    _reject_legacy_installation(config, root_target, previous, tool)
    retire = set()
    sources = {}
    dependency_sources = {}
    desired = {}
    for skill in SKILLS:
        source = ORCHESTRATOR.parents[1] / "ops" / skill
        if not (source / "SKILL.md").is_file():
            raise InstallError(f"missing required Skill: {source / 'SKILL.md'}")
        sources[skill] = source
        desired.update(_resources(source, f"skills/{skill}"))
    # Install a snapshot of the canonical runtime, without its test suite or
    # another DSL's agents. Both frontends are maintained in the same sources.
    panko = "pypto-pro-op-perf-panko-manual"
    if panko in sources:
        core_source = sources[panko].parent / "pypto-op-perf-panko-manual" / "scripts"
        prefix = f"skills/{panko}/scripts/_core"
        core_hash = hashlib.sha256()
        for source in sorted(core_source.rglob("*.py")):
            relative = source.relative_to(core_source)
            if "tests" in relative.parts or "__pycache__" in relative.parts:
                continue
            name = f"{prefix}/{relative.as_posix()}"
            content = source.read_bytes()
            desired[name] = content
            dependency_sources[name] = source
            core_hash.update(relative.as_posix().encode() + b"\0" + content)
        desired[f"{prefix}/VERSION"] = ("core-sha256:" + core_hash.hexdigest() + "\n").encode()
        dependency_sources[f"{prefix}/VERSION"] = core_source / "panko" / "backend.py"
    license_path = ORCHESTRATOR.parents[2] / "LICENSE"
    if not license_path.is_file():
        raise InstallError(f"missing repository license: {license_path}")
    for skill in SKILLS:
        desired[f"skills/{skill}/LICENSE"] = license_path.read_bytes()
    primary = render((ORCHESTRATOR / "AGENTS.md").read_text(encoding="utf-8"), config)
    desired[f"agents/{PLUGIN}.md"] = primary.encode("utf-8")
    for name in AGENTS:
        source_agent = ORCHESTRATOR / "agents" / f"{name}.md"
        if not source_agent.is_file():
            raise InstallError(f"missing required subagent: {source_agent}")
        relative = f"agents/{name}.md"
        desired[relative] = render(
            source_agent.read_text(encoding="utf-8"), config
        ).encode("utf-8")
    if (ORCHESTRATOR / "references").is_dir():
        desired.update(_resources(ORCHESTRATOR / "references", "references", config))
    if tool == "opencode":
        name, content = _opencode_configuration(config)
        desired[name] = content
    # Initializing from this source directory must not rewrite tracked AGENTS.md.
    source_is_target = filesystem_path(root_target.resolve()) == filesystem_path(
        (ORCHESTRATOR / "AGENTS.md").resolve()
    )
    root_content = (
        None if source_is_target else _root_prompt(root_target, primary, previous)
    )
    # Preflight every conflict before creating directories or backing up files.
    for name, content in desired.items():
        target = config / _safe_relative(name)
        _no_link_parents(target.parent, config)
        if not target.exists() and not is_link(target):
            continue
        if is_link(target) or not target.is_file():
            raise InstallError(
                f"installation resource conflicts with a non-regular file: {target}"
            )
        if (
            name in {"opencode.json", "opencode.jsonc"}
            or target.read_bytes() == content
        ):
            continue
        if digest(target.read_bytes()) == previous.get("owned_files", {}).get(name):
            continue
        raise InstallError(
            f"unmanaged or modified installation resource; preserve/move it before retrying: {target}"
        )
    for name, fingerprint in previous.get("owned_files", {}).items():
        # Older installers merged the relay SDK into a shared manifest. Stop
        # managing it without removing dependencies or subsequent user edits.
        if name == "package.json":
            continue
        if name not in desired:
            target = config / name
            _no_link_parents(target.parent, config)
            if not target.exists() and not is_link(target):
                continue
            if (
                is_link(target)
                or not target.is_file()
                or digest(target.read_bytes()) != fingerprint
            ):
                raise InstallError(
                    f"unmanaged or modified retired installation resource; preserve/move it before retrying: {target}"
                )
            retire.add(name)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = config / f".{PLUGIN}-backups" / f"{timestamp}-{uuid.uuid4().hex[:8]}"
    _no_link_parents(backup, config)
    backed_up = []
    transaction = _InstallTransaction()

    def preserve(path, relative):
        if not path.exists() and not is_link(path):
            return
        destination = backup / relative
        _no_link_parents(destination.parent, config)
        transaction.move(path, destination)
        backed_up.append(relative)

    try:
        for name in sorted(retire):
            preserve(config / name, name)
        for name, content in desired.items():
            target = config / name
            mode_source = dependency_sources.get(name)
            if mode_source is None and name.startswith("skills/"):
                skill, _, relative = name.removeprefix("skills/").partition("/")
                if skill in sources and relative:
                    mode_source = (
                        license_path
                        if relative == "LICENSE"
                        else sources[skill] / relative
                    )
            if (
                not is_link(target)
                and target.is_file()
                and target.read_bytes() == content
            ):
                if mode_source is not None:
                    transaction.copymode(mode_source, target)
                continue
            preserve(target, name)
            transaction.write(target, content)
            if mode_source is not None:
                transaction.copymode(mode_source, target)
        if root_content is not None and (
            not root_target.is_file() or root_target.read_bytes() != root_content
        ):
            preserve(root_target, f"root/{root_name}")
            transaction.write(root_target, root_content)
        receipt = {
            "schema": "cannbot.kernel-install/1",
            "plugin": PLUGIN,
            "version": "3.0.0",
            "level": "global" if global_level else "project",
            "tool": tool,
            "config_root": display_path(config),
            "installed_skills": list(SKILLS),
            "installed_agents": [PLUGIN, *AGENTS],
            "install_time": timestamp,
            "managed_prompt_sha256": digest(_managed_prompt(primary).encode("utf-8"))
            if root_content is not None
            else None,
            "owned_files": {
                name: digest(content) for name, content in sorted(desired.items())
            },
        }
        transaction.write(config / RECEIPT, json_bytes(receipt))
        # Leave another plugin's brand manifest alone; our named receipt exists.
        manifest = config / "cannbot-manifest.json"
        if not manifest.exists() or read_json(manifest).get("team") == PLUGIN:
            transaction.write(
                manifest, json_bytes({**receipt, "brand": "CANNBot", "team": PLUGIN})
            )
        for name, content in desired.items():
            if digest((config / name).read_bytes()) != digest(content):
                raise InstallError(
                    f"installed resource verification failed: {config / name}"
                )
    except (OSError, InstallError, ValueError) as exc:
        errors = transaction.rollback()
        if errors:
            raise InstallError(
                f"{exc}; rollback incomplete; recover originals from {display_path(backup)}: {'; '.join(errors)}"
            ) from exc
        raise
    # Only prune ancestors of retired files. Never enumerate a user-added child
    # tree, follow a junction, or remove an unrelated empty user directory.
    prune = set()
    for name in retire:
        for parent in (config / name).parents:
            if parent == config:
                break
            prune.add(parent)
    for path in sorted(prune, key=lambda item: len(item.parts), reverse=True):
        if path.is_dir() and not is_link(path):
            _no_link_parents(path.parent, config)
            try:
                path.rmdir()
            except OSError:
                pass
    return {
        "config_root": display_path(config),
        "skills": list(SKILLS),
        "primary_agent": PLUGIN,
        "subagents": list(AGENTS),
        "backup": display_path(backup) if backed_up else None,
        "runtime": "user-supplied PyPTO-Pro/CANN environment",
        "next": f"opencode --agent {PLUGIN}"
        if tool == "opencode"
        else f"Start {tool} in the initialized workspace",
    }


def provision_knowledge(project, tool, progress=None):
    """Prepare the optional cannbot-knowledge consumer for this project.

    Provisioning is owned by the installer, not by the installed Skills: the
    dependency checkout, its runtime, Skill links, project config and index are
    prepared once here. A failure stays non-blocking and the caller reports the
    pending state; the kernel Skill only reads the resulting project config.
    """
    script = Path(__file__).resolve().parent / "install_knowledge.py"
    if not script.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(
            "pypto_pro_install_knowledge", script
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.provision(project, tool=tool, progress=progress)
    except Exception as exc:  # provisioning must never fail the installation
        return {"status": "pending", "reason": f"knowledge provisioning failed: {exc}"}


def knowledge_enabled():
    """The external knowledge base is an opt-in add-on."""
    return os.environ.get(KNOWLEDGE_ENV) == "1"


def knowledge_installed(project):
    project = filesystem_path(Path(project))
    if (project / KNOWLEDGE_CONFIG).is_file():
        return True
    return any(project.glob(".cannbot/dependencies/*/cannbot-knowledge"))


def knowledge_state(project, tool, progress=None):
    """Provision the external knowledge base only when explicitly requested."""
    if tool == "codearts":
        return {"status": "unsupported", "reason": "外挂知识库暂不支持 CodeArts"}
    if knowledge_enabled():
        result = provision_knowledge(project, tool, progress=progress)
        return result if result is not None else {
            "status": "pending",
            "reason": "install_knowledge.py is missing",
        }
    installed = knowledge_installed(project)
    return {
        "status": "installed" if installed else "optional",
        "installed": installed,
        "enabled": False,
        "cost": {
            "disk_mb": 440,
            "first_install_seconds": 60,
            "warm_install_seconds": 5,
            "full_index_mb": 617,
            "full_with_resources_mb": 3300,
        },
        "enable": f"{KNOWLEDGE_ENV}=1 bash <plugin>/init.sh project {tool}",
    }


KNOWLEDGE_USAGE = "使用方法：告诉 Agent「使用外挂知识库调优」即可。"

KNOWLEDGE_BRIEF = f"""\
  体积：约 440MB；耗时：首次安装约 60 秒，之后每次安装约 5 秒
  收益：使用外挂知识库有一定几率帮助提升性能，但检索会占用时间、影响调优效率
  建议：如果要安装，一定要调优遇到瓶颈的时候再启用
{KNOWLEDGE_USAGE}
"""

KNOWLEDGE_NOTICE = (
    "外挂知识库 cannbot-knowledge 是可选项，本次未安装。\n" + KNOWLEDGE_BRIEF
)

KNOWLEDGE_PROFILES = ("none", "install")

# Everything the user needs to decide is printed before the two options.
KNOWLEDGE_MENU = f"""\
外挂知识库 cannbot-knowledge（可选，默认不安装）
{KNOWLEDGE_BRIEF}  0) 不安装
  1) 安装
输入编号 [0-1]，回车默认 0：\
"""


def apply_knowledge_profile(profile):
    """Translate the startup choice into the environment the provisioner reads."""
    os.environ.pop("CANNBOT_KNOWLEDGE_FULL", None)
    os.environ.pop("CANNBOT_KNOWLEDGE_RESOURCES", None)
    os.environ[KNOWLEDGE_ENV] = "1" if profile == "install" else "0"


def knowledge_profile_from_env():
    """An explicit environment choice wins over the startup menu."""
    if os.environ.get(KNOWLEDGE_ENV) != "1":
        return None
    return "install"


def prompt_knowledge_profile(installed):
    """Ask at startup; non-interactive runs keep the safe default."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    print(KNOWLEDGE_MENU, end="")
    if installed:
        print("（检测到已安装：选择 0 保持现状，1 重新安装）")
        print("输入编号 [0-1]，回车默认 0：", end="")
    choices = {"0": "none", "1": "install"}
    for _ in range(3):
        try:
            answer = input().strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return "none"
        if not answer:
            return "none"
        if answer in choices:
            return choices[answer]
        print("无效输入，请输入 0 或 1。")
    return "none"


def resolve_knowledge_profile(explicit, project):
    """CLI choice wins, then environment, then the startup menu."""
    if explicit is not None:
        apply_knowledge_profile(explicit)
        return explicit
    profile = knowledge_profile_from_env()
    if profile is not None:
        # The environment already expresses the exact card/resource combination.
        return profile
    profile = prompt_knowledge_profile(knowledge_installed(project))
    if profile is not None:
        apply_knowledge_profile(profile)
    return profile


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "level", nargs="?", choices=("project", "global"), default="project"
    )
    parser.add_argument("tool", nargs="?", choices=TOOLS, default="opencode")
    parser.add_argument(
        "install_path",
        nargs="?",
        type=Path,
        help="project directory; in global mode an explicit config directory",
    )
    parser.add_argument(
        "--knowledge",
        choices=KNOWLEDGE_PROFILES,
        default=None,
        help="external knowledge profile; ask at startup when omitted",
    )
    return parser


def install_target(args):
    if args.install_path:
        return args.install_path
    if args.level == "global":
        return config_directory(Path.cwd(), args.tool, True)
    return Path.cwd()


def announce_knowledge(knowledge):
    status = knowledge.get("status")
    if knowledge.get("update_warning"):
        print(f"knowledge: 继续使用已有版本：{knowledge['update_warning']}", file=sys.stderr)
    if status == "unsupported":
        print(knowledge["reason"], file=sys.stderr)
        return
    if status == "ready":
        print(
            f"knowledge: ready ({knowledge['cards']} cards) at {knowledge['root']}",
            file=sys.stderr,
        )
        return
    if status == "installed":
        print(
            "knowledge: installed (kept as is; choose an install option to update)",
            file=sys.stderr,
        )
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            print(KNOWLEDGE_USAGE, file=sys.stderr)
        return
    if status == "optional":
        if sys.stdin.isatty() and sys.stdout.isatty():
            print("knowledge: optional (未安装)", file=sys.stderr)
        else:
            print(KNOWLEDGE_NOTICE, file=sys.stderr)
        return
    print(f"knowledge: pending: {knowledge.get('reason')}", file=sys.stderr)
    if knowledge.get("repair"):
        print(f"  repair: {knowledge['repair']}", file=sys.stderr)


def report_knowledge(project, tool, provisioning, bar, report, result):
    if provisioning:
        print("安装外挂知识库 …", file=sys.stderr, flush=True)
    knowledge = knowledge_state(
        project, tool, progress=report if provisioning else None
    )
    if provisioning and knowledge.get("status") == "ready":
        bar.finish()
    result["knowledge"] = knowledge
    announce_knowledge(knowledge)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.exit(1, "Python 3.10+ is required\n")
    project = install_target(args)
    # Ask before installing so the choice (and its cost) comes first.
    supports_knowledge = args.level != "global" and args.tool != "codearts"
    if supports_knowledge:
        resolve_knowledge_profile(args.knowledge, project)

    bar = ProgressBar()
    provisioning = supports_knowledge and knowledge_enabled()
    if provisioning:
        bar.plan(100)

    def report(message, weight=1):
        bar.step(message, weight)

    print("开始安装 pypto-pro-op-orchestrator …", file=sys.stderr, flush=True)
    try:
        result = install(project, tool=args.tool, global_level=args.level == "global")
    except (InstallError, OSError, ValueError) as exc:
        parser.exit(1, f"installation failed: {exc}\n")
    # Dependencies belong to a project; a global config directory has no
    # project-local ``.cannbot`` contract to write.
    if args.level != "global":
        report_knowledge(project, args.tool, provisioning, bar, report, result)
    print("安装完成。", file=sys.stderr, flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
