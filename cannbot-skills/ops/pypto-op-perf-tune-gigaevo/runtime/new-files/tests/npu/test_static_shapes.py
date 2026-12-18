# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The engine's mutants get their dynamic axes declared static (`pypto_static_shapes`, on by default).

Nothing here touches a device or a real endpoint: the operator is exercised over the base class's
`mutate_single`, replaced by a stub that answers with a program.
"""

import asyncio
import os
from pathlib import Path

from hydra import compose, initialize_config_dir

from gigaevo.config.resolvers import register_resolvers
from gigaevo.evolution.mutation.base import MutationSpec
from gigaevo.evolution.mutation.mutation_operator import LLMMutationOperator
from gigaevo.npu.static_shapes import (
    META_STATIC_SHAPES,
    StaticShapesLLMMutationOperator,
    staticize_signature,
)

ROOT = Path(__file__).resolve().parents[2]
PROBLEM = "pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax"
OPERATOR = "gigaevo.npu.static_shapes.StaticShapesLLMMutationOperator"

PROGRAM = '''import pypto


def host_helper(x: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16)):  # not a kernel
    return x


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def op_kernel(
    x: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16),  # [T,H] — a paren in a comment: (
    w: pypto.Tensor([pypto.STATIC, pypto.STATIC], pypto.DT_BF16),
    out: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC], pypto.DT_BF16),  # [T,N]
):
    T = x.shape[0]                                   # dynamic
    return x


def later_function(x: pypto.Tensor([pypto.DYNAMIC], pypto.DT_BF16)):  # not the kernel either
    return x
'''


def kernel_signature(code):
    """The parameter list of `op_kernel`, as the text between its name and the closing parenthesis.
    """
    head = code.index("def op_kernel(") + len("def op_kernel(")
    return code[head:code.index("):\n", head)]


def test_every_dynamic_annotation_of_the_kernel_is_declared_static():
    code, changed = staticize_signature(PROGRAM)
    assert changed == 2
    signature = kernel_signature(code)
    assert "pypto.DYNAMIC" not in signature
    assert signature.count("pypto.STATIC") == 6  # the two converted, and the four that were static already


def test_nothing_else_in_the_program_is_touched():
    code, _ = staticize_signature(PROGRAM)
    before, after = PROGRAM.splitlines(), code.splitlines()
    # the same number of lines; only the two annotated parameters differ
    assert len(before) == len(after)
    differing = [(b, a) for b, a in zip(before, after) if b != a]
    assert len(differing) == 2
    for before_line, after_line in differing:
        assert after_line == before_line.replace("pypto.DYNAMIC", "pypto.STATIC")
    assert "def host_helper(x: pypto.Tensor([pypto.DYNAMIC, pypto.STATIC]" in code
    assert "def later_function(x: pypto.Tensor([pypto.DYNAMIC]" in code
    assert "T = x.shape[0]                                   # dynamic" in code


def test_a_program_without_a_dynamic_axis_is_returned_as_it_is():
    static = PROGRAM.replace("pypto.DYNAMIC", "pypto.STATIC")
    assert staticize_signature(static) == (static, 0)
    assert staticize_signature("") == ("", 0)


def test_applying_it_twice_changes_nothing_more():
    once, changed = staticize_signature(PROGRAM)
    twice, changed_again = staticize_signature(once)
    assert (twice, changed_again) == (once, 0)


def operator(static_shapes):
    """The operator without its agent: `mutate_single` of the base class is what the tests replace.
    """
    op = StaticShapesLLMMutationOperator.__new__(StaticShapesLLMMutationOperator)
    op.static_shapes = static_shapes
    return op


def stub_the_base(monkeypatch, code):
    async def fake_mutate_single(self, selected_parents, memory_instructions=None):
        return MutationSpec(code=code, parents=[], name="stub")

    monkeypatch.setattr(LLMMutationOperator, "mutate_single", fake_mutate_single)


def test_the_operator_declares_its_child_static_when_on(monkeypatch):
    stub_the_base(monkeypatch, PROGRAM)
    spec = asyncio.run(operator(True).mutate_single([]))
    assert "pypto.DYNAMIC" not in kernel_signature(spec.code)
    assert spec.metadata[META_STATIC_SHAPES] == 2


def test_the_operator_hands_the_model_s_code_over_unchanged_when_off(monkeypatch):
    stub_the_base(monkeypatch, PROGRAM)
    spec = asyncio.run(operator(False).mutate_single([]))
    assert spec.code == PROGRAM
    assert META_STATIC_SHAPES not in spec.metadata


def test_a_child_without_a_dynamic_axis_is_left_alone_and_annotated_as_such(monkeypatch):
    static = PROGRAM.replace("pypto.DYNAMIC", "pypto.STATIC")
    stub_the_base(monkeypatch, static)
    spec = asyncio.run(operator(True).mutate_single([]))
    assert spec.code == static
    assert META_STATIC_SHAPES not in spec.metadata


def test_no_child_is_no_child(monkeypatch):
    async def no_mutation(self, selected_parents, memory_instructions=None):
        return None

    monkeypatch.setattr(LLMMutationOperator, "mutate_single", no_mutation)
    assert asyncio.run(operator(True).mutate_single([])) is None


def config(*overrides):
    """What `run.py` composes for a launch from the runtime root.
    """
    register_resolvers()
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                f"problem.name={PROBLEM}",
                "pipeline=pypto_tune",
                "memory=none",
                "llm=api",
                "pypto_profile_guidance=off",
                *overrides,
            ],
        )
    cfg.problem.dir = str(ROOT / "problems" / PROBLEM)
    return cfg


def launch_env(monkeypatch):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")


def test_the_launch_line_takes_the_static_operator_and_it_is_on(monkeypatch):
    launch_env(monkeypatch)
    cfg = config()
    assert cfg.pypto_static_shapes is True
    assert cfg.mutation_operator["_target_"] == OPERATOR
    assert cfg.mutation_operator.static_shapes is True


def test_the_launch_line_switches_it_off(monkeypatch):
    launch_env(monkeypatch)
    cfg = config("pypto_static_shapes=false")
    assert cfg.pypto_static_shapes is False
    assert cfg.mutation_operator.static_shapes is False
    assert cfg.mutation_operator["_target_"] == OPERATOR


def test_the_static_operator_keeps_every_setting_of_the_mutation(monkeypatch):
    """The node it replaces is `mutation/llm_rewrite.yaml`: all of it is still there under the new target.
    """
    from omegaconf import OmegaConf

    launch_env(monkeypatch)
    node = OmegaConf.to_container(config().mutation_operator)
    assert set(node) == {
        "_target_",
        "llm_wrapper",
        "mutation_mode",
        "problem_context",
        "strip_comments_and_docstrings",
        "prompts_dir",
        "prompt_fetcher",
        "static_shapes",
    }
    assert node["_target_"] == OPERATOR
    assert all(node[key] is not None for key in ("llm_wrapper", "mutation_mode", "problem_context"))
