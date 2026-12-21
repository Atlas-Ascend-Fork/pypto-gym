# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check that patching the baseline configuration reproduces the original kernel."""

from __future__ import annotations

import ast
import difflib
from typing import Any

from .kernel import KernelInputs
from .tune_task.patching.callsites import _MATERIALIZED_MARK
from .tune_task.patching.patch import patch_impl_source


class _DropMarkedPass(ast.NodeTransformer):
    """Remove ``pass`` statements on the given (materialized) source lines."""

    def __init__(self, lines: set[int]):
        """Remember the source lines whose ``pass`` statements are to be removed."""
        self.lines = lines

    def generic_visit(self, node: ast.AST) -> ast.AST:
        """Visit children, then drop the marked ``pass`` statements from every statement list of ``node``."""
        super().generic_visit(node)
        for name in ("body", "orelse", "finalbody"):
            stmts = getattr(node, name, None)
            if isinstance(stmts, list) and stmts:
                kept = [st for st in stmts if not (isinstance(st, ast.Pass) and st.lineno in self.lines)]
                setattr(node, name, kept or stmts[:1])
        return node


def baseline_patch_is_faithful(
    src: str,
    cfg: dict[str, Any],
    spec: KernelInputs,
) -> tuple[bool, str]:
    """``(True, "")`` when patching ``cfg`` into ``src`` yields the same program.

    The impl-anchored baseline must reproduce the impl: every option call the
    impl wrote keeps its arguments, and every call materialization inserted
    becomes ``pass`` (marked line). Comparison is on the AST, so formatting
    and comments do not matter; the marked ``pass`` lines are dropped first.
    On mismatch the second item is a short unified diff of the two programs.
    """
    try:
        patched = patch_impl_source(src, cfg, spec)
        tree_src = ast.parse(src)
        tree_patched = ast.parse(patched)
    except Exception as exc:
        return False, f"patch failed: {exc}"
    marked = {
        i
        for i, line in enumerate(patched.splitlines(), start=1)
        if _MATERIALIZED_MARK in line and line.strip().startswith("pass")
    }
    tree_patched = _DropMarkedPass(marked).visit(tree_patched)
    if ast.dump(tree_src) == ast.dump(tree_patched):
        return True, ""
    diff = difflib.unified_diff(
        ast.unparse(tree_src).splitlines(),
        ast.unparse(tree_patched).splitlines(),
        "impl",
        "patched_baseline",
        lineterm="",
        n=1,
    )
    return False, "\n".join(list(diff)[:40])
