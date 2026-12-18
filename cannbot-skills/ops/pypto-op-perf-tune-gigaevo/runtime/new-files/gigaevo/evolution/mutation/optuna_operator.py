# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Optuna parameter-search mutation operators.

Two operators live here:

* ``OptunaRefineMutationOperator`` — a NON-LLM-code-rewrite operator. Given a parent kernel it
  runs a small, SEQUENTIAL Optuna knob-search: an LLM proposes a search space over the kernel's
  tuneable literals (reusing ``OptunaOptimizationStage``), then Optuna tunes those literals
  against the on-device ``device_span`` (few trials, no parallelism — measurement-integrity is
  preserved because each trial is one serial NPU eval). It returns the best-tuned kernel as a
  ``MutationSpec``. Used both in-loop (alongside the LLM operator) and for post-hoc champion
  refinement.

* ``CompositeMutationOperator`` — dispatches ``mutate_single`` across several sub-operators by
  weighted round-robin so an LLM code-rewrite operator and the Optuna knob-search operator can
  co-evolve the population. Routes ``on_program_ingested`` back to the producing operator.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from gigaevo.evolution.mutation.base import MutationOperator, MutationSpec
from gigaevo.programs.stages.optimization.optuna.models import OptunaOptimizationConfig
from gigaevo.programs.stages.optimization.optuna.stage import OptunaOptimizationStage
from gigaevo.programs.stages.optimization.utils import evaluate_single


def _trial_request(stage, context, eval_code) -> dict:
    """What one trial asks the framework's single-evaluation helper, which takes it all by keyword: the
    evaluation code and the name of its evaluation function, the context it runs with, the tag of its log
    lines, and the settings the stage holds (the stage's ``eval_timeout`` is the helper's ``timeout``).
    """
    settings = {
        "score_key": stage.score_key,
        "python_path": stage.python_path,
        "timeout": stage.eval_timeout,
        "max_memory_mb": stage.max_memory_mb,
    }
    return dict(settings, eval_code=eval_code, eval_fn_name="_optuna_eval", context=context, log_tag="OptunaRefine")


class _PyptoOptunaStage(OptunaOptimizationStage):
    """OptunaOptimizationStage variant for pypto kernels.

    The base stage captures the raw program output alongside the validation score so the DAG can
    skip re-execution. For pypto, the program output is ``(make_inputs, call_kernel)`` and
    ``call_kernel`` holds a compiled kernel (``pypto.pypto_impl.Function``) that CANNOT be pickled
    back to the parent process. Each trial here asks for the score ONLY, through the framework's
    own single-evaluation helper, so nothing unpicklable crosses IPC. We don't need the raw
    output — the operator returns the tuned *code*, which the normal DAG re-evaluates.
    """

    async def _evaluate_single(  # type: ignore[override]
        self,
        parameterized_code: str,
        params: dict[str, Any],
        context: dict[str, Any] | None,
    ) -> tuple[dict[str, float] | None, Any, str | None]:
        eval_code = self._build_eval_code(
            parameterized_code,
            params,
            capture_program_output=False,
        )
        scores, error = await evaluate_single(**_trial_request(self, context, eval_code))
        return scores, None, error


if TYPE_CHECKING:
    from gigaevo import database, llm, problems, programs

_VALIDATOR = Path(__file__).parent / "_pypto_devspan_validator.py"
_PRODUCER_KEY = "_producer"


class OptunaRefineMutationOperator(MutationOperator):
    """Sequential Optuna knob-search over a parent kernel's tuneable literals (device-span objective).
    """

    def __init__(
        self,
        *,
        llm_wrapper: llm.models.MultiModelRouter,
        problem_context: problems.context.ProblemContext,
        measure_path: str | Path,
        n_trials: int = 5,
        n_startup_trials: int = 3,
        eval_timeout: int = 200,
    ):
        self.llm_wrapper = llm_wrapper
        self.problem_context = problem_context
        self.measure_path = str(measure_path)
        self.metrics_context = problem_context.metrics_context
        self._primary = self.metrics_context.get_primary_key()
        self._higher_better = self.metrics_context.is_higher_better(self._primary)
        # One trial at a time: two measurements on one device would read each other's traffic.
        # The stage returns the tuned code and leaves the parent as it is.
        total_trials = n_startup_trials + n_trials
        stage_timeout = float(total_trials * eval_timeout + 600)
        self._stage = _PyptoOptunaStage(
            config=OptunaOptimizationConfig(
                n_startup_trials=n_startup_trials, random_state=0
            ),
            llm=llm_wrapper,
            validator_path=_VALIDATOR,
            score_key="device_span_us",
            minimize=True,
            n_trials=n_trials,
            max_parallel=1,
            eval_timeout=eval_timeout,
            function_name="entrypoint",
            validator_fn="validate",
            update_program_code=False,
            add_tuned_comment=True,
            task_description=problem_context.task_description,
            timeout=stage_timeout,
        )
        self._lock = asyncio.Lock()
        logger.info(
            "[OptunaRefineMutationOperator] init n_trials={} eval_timeout={}s measure={}",
            n_trials,
            eval_timeout,
            self.measure_path,
        )

    async def mutate_single(
        self, selected_parents: list[programs.program.Program], memory_instructions: str | None = None
    ) -> MutationSpec | None:
        if not selected_parents:
            return None
        parent = self._best_parent(selected_parents)
        # Tell the validator (running in the eval subprocess, which inherits os.environ) which
        # problem's _measure.measure to use for the device-span objective.
        os.environ["GIGAEVO_PYPTO_MEASURE"] = self.measure_path
        async with (
            self._lock
        ):  # the stage carries mutable _best_* state; serialize calls
            self._stage.attach_inputs({"context": None})
            try:
                out = await self._stage.compute(parent)
            except Exception as e:  # noqa: BLE001
                logger.warning("[OptunaRefineMutationOperator] compute failed: {}", e)
                return None
        code = (out.optimized_code or "").strip()
        if not code or code == parent.code.strip():
            logger.debug("[OptunaRefineMutationOperator] no tunable knobs / no change")
            return None
        model = None
        getter = getattr(self.llm_wrapper, "get_last_model", None)
        if callable(getter):
            model = getter()
        return MutationSpec(
            code=code,
            parents=[parent],
            name=f"Optuna refine ({out.n_trials}t/{out.n_params}p)",
            metadata={
                MutationSpec.META_MODEL: model,
                "optuna_best_params": out.best_params,
                "optuna_best_scores": out.best_scores,
                _PRODUCER_KEY: "optuna",
            },
        )

    async def on_program_ingested(
        self,
        program: programs.program.Program,
        storage: database.program_storage.ProgramStorage,
        outcome: llm.bandit.MutationOutcome | None = None,
    ) -> None:
        # Self-contained refinement — no online feedback channel needed. No-op.
        return None

    def _best_parent(
        self, parents: list[programs.program.Program]
    ) -> programs.program.Program:
        sentinel = float("-inf") if self._higher_better else float("inf")
        keyed = [(p.metrics.get(self._primary, sentinel), p) for p in parents]
        pick = max if self._higher_better else min
        return pick(keyed, key=lambda t: t[0])[1]


class CompositeMutationOperator(MutationOperator):
    """Weighted round-robin over sub-operators (e.g. LLM code-rewrite + Optuna knob-search).
    """

    def __init__(
        self, *, operators: list[MutationOperator], names: list[str], weights: list[int]
    ):
        if not (len(operators) == len(names) == len(weights)) or not operators:
            raise ValueError(
                "operators, names, weights must be non-empty and same length"
            )
        self._operators = operators
        self._names = names
        # Expand a weighted schedule, e.g. weights [3,1] -> [0,0,0,1]
        self._schedule = [
            i for i, w in enumerate(weights) for _ in range(max(1, int(w)))
        ]
        self._by_name = dict(zip(names, operators))
        self._cursor = 0
        logger.info(
            "[CompositeMutationOperator] operators={} weights={}", names, weights
        )

    async def mutate_single(
        self, selected_parents: list[programs.program.Program], memory_instructions: str | None = None
    ) -> MutationSpec | None:
        idx = self._schedule[self._cursor % len(self._schedule)]
        self._cursor += 1
        name = self._names[idx]
        spec = await self._operators[idx].mutate_single(
            selected_parents, memory_instructions
        )
        if spec is not None:
            spec.metadata[_PRODUCER_KEY] = name
        return spec

    async def on_program_ingested(
        self,
        program: programs.program.Program,
        storage: database.program_storage.ProgramStorage,
        outcome: llm.bandit.MutationOutcome | None = None,
    ) -> None:
        producer = program.metadata.get(_PRODUCER_KEY)
        op = self._by_name.get(producer, self._operators[0])
        await op.on_program_ingested(program, storage, outcome)
