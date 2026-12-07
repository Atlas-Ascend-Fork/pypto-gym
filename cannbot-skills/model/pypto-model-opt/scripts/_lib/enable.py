# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Candidate / repository wiring (the tiny candidate contract).

Candidate enable file: def enable(model) + a proof counter
(enable.__call_counter__ / proof() / get_call_count()) — the EXECUTION
PROOF, moving whenever the optimized path runs (per step, not only setup).

- candidate-local imports are RELATIVE (`from . import kernel_impl`):
  each load gets a FRESH package namespace (no cross-candidate module
  cache collision); an absolute local import is REFUSED
- the SNAPSHOT freezes every candidate-owned file BEFORE benchmarking;
  later checks refuse any changed/added/deleted/renamed file
- STAGING purges candidate-local bytecode caches: a same-size same-second
  edit would otherwise execute a stale .pyc against the newly frozen source
- deps resolved OUTSIDE the candidate dir are NOT frozen — vendor them
  or route through fingerprinted wiring (adapter / --sys-path / --setup
  / repo_enable / promoted enables — path@sha)

Repo enable spec (repo_enable.json): {"sys_path": [...], "enable":
[{"name", "module"}]}, applied to BOTH sides of every comparison.
Flag-only wiring is unsupported (a flag proves nothing).  A repo module
may expose the same counter — it proves wirings that patch helpers, cache
updates or custom operators, not only Module.forward.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import json
import os
import shutil
import sys
import types

from _lib import SkillError

SNAPSHOT_FILENAME = "implementation_snapshot.json"
# generated evidence in the candidate dir — never frozen: A/B and
# path-validity output, validation reports + saved logits, the snapshot
# itself (+ .tmp), bytecode caches
_EXCLUDED_DIRS = {"__pycache__", "ab", "path_validity"}
_EXCLUDED_NAMES = {SNAPSHOT_FILENAME, SNAPSHOT_FILENAME + ".tmp",
                   "validation.json", "path_validity.json"}
_EXCLUDED_PREFIXES = ("validate_base.", "validate_cand.",
                      "eager_reference.")


def load_enable(path):
    """Load the enable file in a FRESH package namespace; absolute local imports are refused."""
    with open(path) as f:
        source = f.read()
    _assert_no_absolute_local_imports(path, source)
    pkg = _candidate_package(path)
    modname = pkg + ".enable"
    try:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
    except BaseException:
        for key in [k for k in sys.modules
                    if k == pkg or k.startswith(pkg + ".")]:
            del sys.modules[key]
        raise
    if not hasattr(mod, "enable"):
        raise SkillError(f"{path} has no enable(model)")
    fn = mod.enable
    counter = getattr(fn, "__call_counter__", None) \
        or getattr(mod, "proof", None) \
        or getattr(mod, "get_call_count", None)
    if counter is not None and not callable(counter):
        raise SkillError(f"{path}: proof counter must be callable")
    return fn, counter


_pkg_seq = itertools.count(1)


def _candidate_package(path):
    """A fresh pypto_cand_N package whose __path__ is the candidate directory — candidate-local relative
    imports resolve inside it."""
    cand_dir = os.path.dirname(os.path.abspath(path))
    pkg = f"pypto_cand_{next(_pkg_seq)}"
    mod = types.ModuleType(pkg)
    mod.__path__ = [cand_dir]
    mod.__package__ = pkg
    sys.modules[pkg] = mod
    return pkg


def _assert_no_absolute_local_imports(path, source):
    """Refuse absolute imports of candidate-local modules — they can bind another candidate's cached
    module."""
    cand_dir = os.path.dirname(os.path.abspath(path))
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 \
                and node.module:
            names.add(node.module.split(".")[0])
    for name in sorted(names):
        if os.path.isfile(os.path.join(cand_dir, name + ".py")) \
                or os.path.isfile(os.path.join(cand_dir, name,
                                               "__init__.py")):
            raise SkillError(
                f"{path}: candidate-local module '{name}' imported by "
                f"absolute path — use `from . import {name}` (an absolute "
                "import resolves through sys.path and can bind to another "
                "candidate's cached module)")


# ------------------------------------------------------------ bytecode caches
def purge_bytecode_caches(cand_dir):
    """Remove every candidate-local __pycache__ (recursive); OSError fails closed."""
    removed = []
    if not os.path.isdir(cand_dir):
        return removed
    for dirpath, dirnames, _names in os.walk(cand_dir):
        for name in [d for d in dirnames if d == "__pycache__"]:
            p = os.path.join(dirpath, name)
            try:
                shutil.rmtree(p)
            except OSError as e:
                raise SkillError(
                    f"cannot remove bytecode cache {p}: {e} — execution "
                    "could run stale bytecode against the frozen source") \
                    from None
            dirnames.remove(name)
            removed.append(os.path.relpath(p, cand_dir))
    return removed


# ------------------------------------------------------- implementation snapshot
def _excluded(name):
    """Generated evidence never belongs to the frozen set."""
    return name in _EXCLUDED_NAMES or name.startswith(_EXCLUDED_PREFIXES)


def _walk_candidate_files(cand_dir):
    """Every file in the candidate directory tree, pruned of generated evidence directories (bytecode
    caches) at descent time."""
    for dirpath, dirnames, names in os.walk(cand_dir):
        dirnames[:] = [d for d in sorted(dirnames)
                       if d not in _EXCLUDED_DIRS]
        for n in sorted(names):
            if _excluded(n):
                continue
            yield os.path.relpath(os.path.join(dirpath, n), cand_dir)


def candidate_implementation_files(cand_dir, enable_path):
    """The deterministic candidate-owned file set (enable.py + every file); generated evidence excluded."""
    files = set()
    if enable_path and os.path.exists(enable_path):
        files.add(os.path.relpath(enable_path, cand_dir))
    if os.path.isdir(cand_dir):
        files.update(_walk_candidate_files(cand_dir))
    return sorted(files)


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_implementation_snapshot(cand_dir, enable_path):
    """Manifest + content hashes; manifest_sha covers the ordered (path, sha) pairs — any change moves it."""
    entries = []
    for rel in candidate_implementation_files(cand_dir, enable_path):
        p = os.path.join(cand_dir, rel)
        entries.append({"path": rel,
                        "sha256": _file_sha256(p),
                        "size": os.path.getsize(p)})
    blob = json.dumps([[e["path"], e["sha256"]] for e in entries])
    manifest_sha = hashlib.sha256(blob.encode()).hexdigest()[:16]
    return {"format": "pypto-model-opt/impl-snapshot/v1",
            "files": entries, "manifest_sha": manifest_sha}


def save_implementation_snapshot(cand_dir, enable_path):
    """Write the snapshot file (atomic); returns the snapshot dict."""
    snap = build_implementation_snapshot(cand_dir, enable_path)
    p = os.path.join(cand_dir, SNAPSHOT_FILENAME)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(snap, f, indent=1)
    os.replace(tmp, p)
    return snap


def _snapshot_issues(frozen, current):
    """Human-readable mismatch issues between two snapshots."""
    frozen_map = {e["path"]: e for e in frozen.get("files", [])}
    current_map = {e["path"]: e for e in current.get("files", [])}
    issues = []
    for path in sorted(set(frozen_map) - set(current_map)):
        issues.append(f"deleted: {path}")
    for path in sorted(set(current_map) - set(frozen_map)):
        issues.append(f"added: {path}")
    for path in sorted(set(frozen_map) & set(current_map)):
        if frozen_map[path]["sha256"] != current_map[path]["sha256"]:
            issues.append(f"modified: {path}")
        elif frozen_map[path]["size"] != current_map[path]["size"]:
            issues.append(f"size changed: {path}")
    return issues


def verify_implementation_snapshot(cand_dir):
    """(ok, issues): any changed/added/deleted/renamed file or a missing snapshot fails."""
    snap_path = os.path.join(cand_dir, SNAPSHOT_FILENAME)
    if not os.path.exists(snap_path):
        return False, ["implementation snapshot missing — re-measure the "
                       "candidate (a new measurement snapshots the full "
                       "implementation before benchmarking)"]
    with open(snap_path) as f:
        frozen = json.load(f)
    enable_rel = "enable.py"
    enable_path = os.path.join(cand_dir, enable_rel)
    current = build_implementation_snapshot(cand_dir, enable_path)
    issues = _snapshot_issues(frozen, current)
    if frozen.get("manifest_sha") != current.get("manifest_sha") \
            and not issues:
        issues.append("manifest_sha mismatch")
    return (not issues), issues


def frozen_manifest_sha(cand_dir):
    """manifest_sha of the frozen snapshot — what a completed measurement is bound to; promotion verifies
    the record against it.
    """
    with open(os.path.join(cand_dir, SNAPSHOT_FILENAME)) as f:
        return json.load(f).get("manifest_sha")


def matches_bound_manifest(cand_dir, bound_sha):
    """(ok, issues): the CURRENT files vs the measurement-bound manifest sha — the fail-closed check when
    the snapshot file itself is absent (original files pass, any edit refuses).
    """
    if not bound_sha:
        return False, ["implementation snapshot missing and the result "
                      "carries no bound manifest sha — re-measure the "
                      "candidate"]
    current = build_implementation_snapshot(
        cand_dir, os.path.join(cand_dir, "enable.py"))
    if current.get("manifest_sha") != bound_sha:
        return False, ["implementation changed since its measurement "
                      f"(current manifest {current.get('manifest_sha')} != "
                      f"bound {bound_sha})"]
    return True, []


def apply_repo_enable(model, spec):
    """Apply the declarative repo spec; returns [(name, counter)] for wirings with their own proof
    counters.
    """
    counters = []
    for p in spec.get("sys_path", []):
        if p not in sys.path:
            sys.path.insert(0, p)
    for e in spec.get("enable", []):
        mod = importlib.import_module(e["module"])
        fn = getattr(mod, "enable", None)
        if not callable(fn):
            raise RuntimeError(f"{e['module']} has no enable(model) — declared "
                               "repo wiring must not silently do nothing")
        fn(model)
        counter = getattr(fn, "__call_counter__", None) \
            or getattr(mod, "proof", None) \
            or getattr(mod, "get_call_count", None)
        if counter is not None and not callable(counter):
            raise RuntimeError(f"{e['module']}: proof counter must be callable")
        if counter is not None:
            counters.append((e["name"], counter))
    return counters


def forward_snapshot(model):
    """Identity of every module's forward (class-level and instance-level) BEFORE a wiring change — the
    baseline for change detection.
    """
    return {id(m): (type(m).__dict__.get("forward"), vars(m).get("forward"))
            for m in model.modules()}


def wire_changed_forwards(model, before):
    """Repo-wiring proof: wrap ONLY forwards whose identity CHANGED — exactly what this enable installed."""

    def wrap(fn, box):
        def counted(*a, **kw):
            box[0] += 1
            return fn(*a, **kw)
        return counted

    counters = []
    wrapped_classes = set()
    for name, m in model.named_modules():
        old = before.get(id(m))
        if old is None:
            # module appeared with the wiring: count its instance forward
            # only (its class may predate the wiring)
            inst = vars(m).get("forward")
            if inst is not None:
                box = [0]
                m.forward = wrap(inst, box)
                counters.append((name or type(m).__name__, box))
            continue
        old_cls, old_inst = old
        cls = type(m)
        if cls not in wrapped_classes:
            new_cls = cls.__dict__.get("forward")
            if new_cls is not None and new_cls is not old_cls:
                box = [0]
                cls.forward = wrap(new_cls, box)
                counters.append((cls.__name__, box))
                wrapped_classes.add(cls)
        new_inst = vars(m).get("forward")
        if new_inst is not None and new_inst is not old_inst:
            box = [0]
            m.forward = wrap(new_inst, box)
            counters.append((name or type(m).__name__, box))
    return counters
