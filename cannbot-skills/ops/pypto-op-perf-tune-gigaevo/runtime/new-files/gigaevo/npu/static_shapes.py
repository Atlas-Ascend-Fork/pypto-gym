# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Static shapes for the engine's mutants: every dynamic axis of a kernel's signature is declared static.

Why. A PyPTO kernel's signature may declare an axis ``pypto.DYNAMIC``. The tile framework then refuses a
compute op on any tensor that carries that axis ("Dynamic shape tensors are not allowed as operation
operands"): the kernel has to loop over the axis and compute on static slices. The rewrite that suggests
itself — batch the loop into one matmul over the whole tensor — cannot compile while the signature keeps
the axis dynamic, and a model at a low reasoning effort removes the loop far more often than it touches
the signature. Measured on one kernel with a dynamic T (mla_prolog_v3): in three engine runs at the low
effort 29 mutants removed the per-row loop and left T dynamic, and none compiled; at the max effort the
model declared T static itself in 15 of 15. With the axis static here and the tiles kept inside the Cube
buffers by the legalizer (``tile_helpers.py``), a later run at the low effort sent 23 mutants to the
device: 8 compiled and ran, 7 valid, the best at 5.93x the seed's span in that run. The workload of a
tuning run is frozen, so for the run the axis has one size, and declared static the same code compiles —
which is what the profile-guided search's
champion of that kernel did by hand.

What. The mutation operator hands each child to :func:`staticize_signature` before anything else sees it:
inside the parameter list of every ``@pypto.frontend.jit`` kernel, ``pypto.DYNAMIC`` becomes
``pypto.STATIC``. Nothing else in the program is touched (``x.shape[0]`` in the body is then a static
value), and the seed is never touched: the baseline a report measures against is the operator's own
kernel. What the run stores is what ran.

The switch is ``pypto_static_shapes`` (default on). A kernel it made static compiles for the shapes of
this workload only: a report says so.
"""

from __future__ import annotations

import re

from loguru import logger

from gigaevo.evolution.mutation.mutation_operator import LLMMutationOperator

# Mutation metadata: how many dynamic annotations the operator declared static in the child (0 = none).
META_STATIC_SHAPES = "static_shapes"

_JIT_DECORATOR = re.compile(r"@pypto\.frontend\.jit\b")
_DEF = re.compile(r"\bdef\s+\w+\s*\(")


def _end_of_params(code: str, start: int) -> int | None:
    """Index just past the ``)`` that closes the parameter list opening at ``start``.

    Comments and string literals are skipped, so a parenthesis in either cannot end the list early.
    ``None`` when the list is not closed.
    """
    depth, i, n = 1, start, len(code)
    while i < n:
        ch = code[i]
        if ch == "#":
            nl = code.find("\n", i)
            i = n if nl < 0 else nl
        elif ch in "\"'":
            quote, i = ch, i + 1
            while i < n and code[i] != quote:
                i += 2 if code[i] == "\\" else 1
            i += 1
        elif ch == "(":
            depth += 1
            i += 1
        elif ch == ")":
            depth -= 1
            i += 1
            if depth == 0:
                return i
        else:
            i += 1
    return None


def staticize_signature(code: str) -> tuple[str, int]:
    """Declare every dynamic axis of the jit kernels' signatures static.

    Returns the program and the number of annotations changed. The body of a kernel is not touched, nor
    any function that does not carry ``@pypto.frontend.jit``.
    """
    if not code or "pypto.DYNAMIC" not in code:
        return code, 0
    pieces: list[str] = []
    pos = changed = 0
    for decorator in _JIT_DECORATOR.finditer(code):
        head = _DEF.search(code, decorator.end())
        if head is None:
            break
        if code[decorator.end():head.start()].count("\n") > 6:  # a later function, not the kernel
            continue
        end = _end_of_params(code, head.end())
        if end is None:
            continue
        params = code[head.end():end - 1]
        if "pypto.DYNAMIC" not in params:
            continue
        pieces.append(code[pos:head.end()])
        pieces.append(params.replace("pypto.DYNAMIC", "pypto.STATIC"))
        pos = end - 1
        changed += params.count("pypto.DYNAMIC")
    if not changed:
        return code, 0
    pieces.append(code[pos:])
    return "".join(pieces), changed


class StaticShapesLLMMutationOperator(LLMMutationOperator):
    """``LLMMutationOperator`` whose children get their dynamic axes declared static (see the module).
    """

    def __init__(self, *, static_shapes: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.static_shapes = bool(static_shapes)
        if self.static_shapes:
            logger.info("[StaticShapes] on: every dynamic axis of a mutant's kernel signature is declared static")
        else:
            logger.info("[StaticShapes] off: mutants keep the signature the model wrote")

    async def mutate_single(self, selected_parents, memory_instructions=None):
        spec = await super().mutate_single(selected_parents, memory_instructions)
        if spec is None or not self.static_shapes or not spec.code:
            return spec
        code, changed = staticize_signature(spec.code)
        if changed:
            spec.code = code
            spec.metadata[META_STATIC_SHAPES] = changed
            logger.info(
                "[StaticShapes] mutant of {}: {} dynamic annotation(s) declared static",
                ", ".join(p.id[:8] for p in selected_parents) or "-",
                changed,
            )
        return spec
