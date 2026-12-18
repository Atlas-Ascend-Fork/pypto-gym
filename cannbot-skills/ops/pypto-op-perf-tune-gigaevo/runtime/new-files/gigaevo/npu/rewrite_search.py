# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Profile-guided rewrite search for PyPTO kernels, driven from `run.py`'s configuration.

A sequential alternative to the MAP-Elites engine: each rewrite is written from an
analysis of the selected parent's CANN and PyPTO traces. `run.py` runs it when the
pipeline config says `pypto_profile_guidance=on`; every setting it uses — problem,
tolerances, the fitness measurer, the LLM, the budget, the run directory — is the
composed configuration, so nothing is configured a second time here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from types import SimpleNamespace

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    messages_from_dict,
    messages_to_dict,
)
from loguru import logger

from gigaevo.npu.measurement_validation import require_device_timing
from gigaevo.npu.profile_context import CONTEXT_PROMPT, compact_interpretation
from gigaevo.npu.profile_interpretation import build_interpretation, skill_manifest
from gigaevo.npu.profile_stage import collect_profile_report, inspect_capture
from gigaevo.npu.rewrite_contract import (
    IdeaBatch,
    RewriteReview,
    SourceProposal,
    validate_evidence,
)
from gigaevo.npu.rewrite_evaluation import CORRECTNESS_VERSION, RewritePreflight
from gigaevo.npu.rewrite_population import (
    ModelDeliveryError,
    ProposalRejected,
    RewritePopulation,
    capture_summary_evidence,
    classify_preflight_timeout,
    complete_idea_records,
    intervention_kind,
    is_candidate_execution_error,
    is_transient_npu_error,
    is_worker_crash,
    length_limited_answer,
    retryable_failure,
    source_id,
    structure_id,
    valid_idea_subset,
    validate_rewrite_contract,
    validated_rewrite_review,
)

REPO = Path(__file__).resolve().parents[2]

TASK = """Tune the supplied PyPTO operation on its frozen workload. Parameter
edits and equivalent full compute, layout and dispatch rewrites are eligible.
Use verified API guidance, measure the whole invocation, preserve the reference
semantics and frozen input setup, and bind proposed edits to the selected parent."""

# Fitness is the device span from the pipeline's own measurer (the swimlane one by
# default)
# — exactly as run.py's pypto_tune pipeline configures it for the engine: unmeasured
# warm-ups, an L2 flush, then the measured call. No host wall time enters fitness
# anywhere.
# 900 s is for the first call: it compiles the kernel, and a kernel with a lot of
# compilation work can compile for minutes. The number of calls is not what takes the time.
FITNESS_TIMEOUT = 900


def model_from_config(node):
    """Return run.py's LLM — the run's `llm` config, resolved — and its secret-free settings.

    The model is whatever `run.py` instantiates for this run; nothing about it is
    configured here.
    """
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationResolutionError

    try:
        settings = OmegaConf.to_container(node, resolve=True)
    except InterpolationResolutionError as exc:
        raise RuntimeError(
            "The LLM settings of this run do not resolve. For an OpenAI-protocol "
            "endpoint, put OPENAI_API_KEY and OPENAI_BASE_URL in the runtime root's "
            ".env (run.py loads it) or export them; the engine needs the same. "
            f"({exc})"
        ) from exc
    # `run.py` instantiates the whole config, so the model is built under the `llm`
    # node's `_convert_: all`. Hydra inherits that mode from the calling node only:
    # built from its own node, the model would keep nested `extra_body` entries as
    # DictConfig, which the OpenAI client cannot serialize.
    return instantiate({**settings, "_convert_": "all"}), {
        key: value for key, value in settings.items() if key != "api_key"
    }


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str))
    tmp.replace(path)


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def validated(schema, payload):
    """The payload read as ``schema``, or None when it does not fit it.
    """
    try:
        return schema.model_validate(payload)
    except Exception:
        return None


def error_line(text, default="invalid"):
    """A candidate's failure on one line: its last error and what follows it.
    """
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return default
    if "segment fault" in lines[0].lower():
        # the kernel framework's own report, and the frame it died in
        return " ".join(lines[:2])[:240]
    first = max(
        (i for i, line in enumerate(lines) if "Error" in line or "ErrCode:" in line),
        default=len(lines) - 1,
    )
    return " ".join(lines[first:])[:240]


def failure_reason(record):
    """Why a record is not a measured-correct candidate, on one line — the history tells
    the model how an idea failed, so that it is not proposed again as it was.
    """
    if record.get("valid") and not record.get("correctness_disqualified"):
        return None
    if record.get("correctness_disqualified"):
        return "correctness audit failed"
    if record.get("kind") == "proposal_rejected":
        return "proposal rejected: " + str(record.get("rejection_reason", ""))[:200]
    if record.get("failure"):
        return str(record["failure"])
    metrics = record.get("metrics") or {}
    text = (
        metrics.get("compiler_error")
        or metrics.get("worker_crashed")
        or metrics.get("contract_error")
    )
    if text:
        return error_line(text)
    return "invalid"


def prepared_failure(prepared):
    """Why a candidate's preflight did not pass, from the prepared record's own attempts: the
    last attempt's reason, preceded by the first one's when a repair replaced it.
    """
    reasons = []
    for attempt in prepared.get("repair_attempts") or []:
        result = attempt.get("result") or {}
        reason = error_line(
            result.get("compiler_error")
            or result.get("worker_crashed")
            or result.get("contract_error"),
            "",
        )
        if reason and reason not in reasons:
            reasons.append(reason)
    if prepared.get("repair_intent_error"):
        reasons.append("the repair removed the intended structural rewrite")
    if prepared.get("duplicate_repair"):
        reasons.append("the repaired source repeats one already evaluated")
    if not reasons:
        reasons.append("the correctness preflight failed")
    if len(reasons) == 1:
        return "invalid: " + reasons[0]
    return "invalid: " + reasons[0] + "; after the repair: " + reasons[-1]


_NONE = object()  # an attempt that ended without an answer
_RETRY = object()  # a run to make again


def _load_golden(problem: Path):
    """The problem's golden.py, loaded under the name the engine loads it by.
    """
    spec = importlib.util.spec_from_file_location("golden", problem / "golden.py")
    golden = importlib.util.module_from_spec(spec)
    sys.modules["golden"] = golden
    spec.loader.exec_module(golden)
    return golden


def _stack() -> dict:
    """The software the search runs on, for the record.
    """
    from importlib.metadata import PackageNotFoundError, version

    stack = {dist: version(dist) for dist in ("torch", "torch-npu")}
    spec = importlib.util.find_spec("pypto")
    if spec is None:
        raise RuntimeError("PyPTO is missing from the sourced CANN environment")
    stack["pypto_path"] = spec.origin
    try:
        stack["pypto"] = version("pypto")
    except PackageNotFoundError:
        stack["pypto"] = "bundled in toolkit"
    toolkit = Path(
        os.environ.get(
            "ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"
        )
    ).resolve()
    stack["cann"] = str(toolkit)
    return stack


def _protocol(args, search) -> dict:
    """What a run is bound to. It is saved with the run; a resumed run that finds another one is refused.
    """
    return {
        "version": "pypto-profile-rewrites-v2",
        "stack": _stack(),
        "task": args.problem,
        "arm": args.arm,
        "command_overrides": list(getattr(args, "overrides", ()) or ()),
        "llm": search.llm_settings,
        "structured_output": "json_text",
        "budget": args.candidates,
        "repetition": args.repetition,
        "device": args.device,
        "golden_sha256": hashlib.sha256(
            (search.problem / "golden.py").read_bytes()
        ).hexdigest(),
        "guidance_sha256": hashlib.sha256(search.guide.encode()).hexdigest(),
        "native_skill": skill_manifest(args.skill_dir)
        if args.arm == "profiler"
        else {},
        "seed_source_sha256": hashlib.sha256(search.baseline.encode()).hexdigest(),
        **_protocol_policy(args),
    }


def _protocol_policy(args) -> dict:
    """The part of the protocol that states the search's policy, and how fitness is read.
    """
    measurer = type(args.measurer)
    return {
        "selection": (
            "one best valid source per structural family; normalized "
            "fitness softmax; exploration multiplier 1+3*remaining/3"
        ),
        "boosted_offspring_per_rewrite_lineage": 3,
        "descendants_reset_credits": False,
        "ordinary_fallback_in_profile_arm": False,
        "full_compute_rewrites_in_both_arms": True,
        "within_slot_compile_repairs": 1,
        "validation": "frozen workload and optional problem-specific rewrite cases",
        "fitness": (
            f"device_span_us by {measurer.__module__}.{measurer.__name__}, as the "
            "pipeline configures it; L2 flush before the measured call; no wall time"
        ),
        "atol": args.atol,
        "rtol": args.rtol,
        "inspector_tools": "read-only raw directory tools; no required named tool sequence",
        "profile_extractor": "existing native pypto-op-perf-tune adapter and CANN/PyPTO captures",
        "profile_answer_contract": "rewrite-capable small canonical JSON; cited current numbers validated",
        "reused_ideas": "arm-local; concept reuse needs fresh current-parent applicability/evidence",
        "independent_sampling_seed": args.repetition,
    }


def _records_of(schema, content: str):
    """The complete idea records an answer holds when it did not parse as a whole, if they fit the idea
    batch's schema; None for any other schema, or when they do not.
    """
    if schema is not IdeaBatch:
        return None
    return validated(IdeaBatch, {"ideas": complete_idea_records(content)})


def _say_recovered(directory, stamp, recovered, error) -> None:
    """Saves an answer that was recovered from text that did not parse as a whole.
    """
    save(
        directory / (stamp + "-complete_records.json"),
        {
            "recovered": recovered.model_dump(),
            "original_parsing_error": error,
            "missing_fields_invented": False,
        },
    )


def _parsed_answer(schema, raw, directory, stamp):
    """The answer of one structured request, as ``schema``.

    An answer that did not parse is replaced by the complete idea records it holds, if there are any; else a
    ModelDeliveryError is raised.
    """
    if not (raw.get("parsing_error") or raw.get("parsed") is None):
        result = raw["parsed"]
        return (
            result
            if isinstance(result, schema)
            else schema.model_validate(result)
        )
    recovered = _records_of(schema, raw["raw"].content)
    if recovered is None:
        raise ModelDeliveryError(str(raw.get("parsing_error")))
    _say_recovered(directory, stamp, recovered, str(raw.get("parsing_error")))
    return recovered


def _length_limited(schema, exc, directory, stamp):
    """What an answer the endpoint cut off still holds: the text is saved, and the record is given when it
    fits the schema as it is, or through its complete idea records.
    """
    content = length_limited_answer(exc)
    if content is None:
        return None
    save(
        directory / (stamp + "-length_limited_answer.json"),
        {
            "content": content,
            "completion": exc.completion.model_dump(mode="json"),
        },
    )
    try:
        recovered = schema.model_validate_json(content)
    except Exception:
        recovered = None
    records = complete_idea_records(content) if schema is IdeaBatch else None
    if records:
        recovered = validated(IdeaBatch, {"ideas": records})
    return recovered


def _failed_answer(schema, exc, messages, directory, stamp, attempt, attempts):
    """After a request failed: the failure is saved and a cut-off answer is taken for what it holds.

    Gives (the messages, the record) when something was recovered, else (the messages of a retry, _NONE). At
    the last attempt the failure, which this function is handed, is raised again.
    """
    save(
        directory / (stamp + "-error.json"),
        {"type": type(exc).__name__, "error": str(exc)[:5000]},
    )
    recovered = _length_limited(schema, exc, directory, stamp)
    if recovered is not None:
        _say_recovered(directory, stamp, recovered, str(exc))
        return messages, recovered
    if attempt + 1 == attempts:
        raise exc
    return [
        *messages,
        HumanMessage(
            content="The last answer could not be validated: "
            + str(exc)[:1800]
            + (
                ". Return complete final JSON; preserve the requested decision and evidence, do not provide reasoning "
                "alone."
            )
        ),
    ], _NONE


def _timed_out(code: str, timeout) -> dict:
    """The note left under a candidate's evaluation when its run timed out.
    """
    return {
        "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "correctness_version": CORRECTNESS_VERSION,
        "timeout_seconds": timeout,
        "epoch": time.time(),
    }


def _with_native_log(diagnostic: Path, text: str) -> str:
    """The executor's stderr, then the tail of the native log of the diagnostic directory, if there is one.
    """
    native_log = diagnostic / "native.log"
    if not native_log.is_file():
        return text
    with native_log.open("rb") as log:
        log.seek(max(0, native_log.stat().st_size - 12000))
        return text + "\n" + log.read().decode(errors="replace")


def _idea_refusal(batch, exc, folder, attempt):
    """Saves a refused idea batch and gives the message that asks for a corrected one.

    Raises ProposalRejected at the last attempt.
    """
    save(
        folder / f"rejected_ideas_{attempt}.json",
        {"ideas": batch.model_dump(), "error": str(exc)},
    )
    if attempt == 2:
        raise ProposalRejected(str(exc)) from exc
    return HumanMessage(
        content=str(exc)
        + "; correct citations from the supplied capture; do not invent evidence."
    )


def _source_refusal(proposal, exc, folder, attempt):
    """Saves a refused source proposal and gives the message that asks for a corrected one.

    Raises ProposalRejected at the last attempt.
    """
    save(
        folder / f"rejected_source_{attempt}.json",
        {"proposal": proposal.model_dump(), "error": str(exc)},
    )
    if attempt == 2:
        raise ProposalRejected(str(exc)) from exc
    return HumanMessage(
        content="The proposed source failed the source contract: "
        + str(exc)
        + "\nCorrect that issue while preserving the selected optimization. Previous proposal:\n"
        + proposal.code
    )


def _review_messages(messages, feedback) -> list:
    """The messages of a review request: the inspection, followed by what was wrong with the review it
    corrects.
    """
    if feedback is None:
        return messages
    return [
        *messages,
        HumanMessage(
            content=(
                "The previous rewrite review failed current-capture evidence validation: "
                + feedback
                + (
                    ". Correct the review using only current evidence IDs, metric scopes and values from "
                    "query_profile_evidence or capture_summary_evidence.json. "
                    "Do not invent a metric alias. Use the supplied parent_us/rewrite_us/champion_us for fitness "
                    "comparisons; profile capture timing is a separate observation. "
                    "Return the complete RewriteReview JSON. Preserve the actual measured candidate and make your own "
                    "evidence-supported refinement decision."
                )
            )
        ),
    ]


def _review_question(parent, row, selected, champion_us) -> HumanMessage:
    """What the model is asked about a measured first rewrite of its family.
    """
    return HumanMessage(
        content=(
            "This newly measured rewrite may be slower because its old tiling no longer fits. Decide whether it "
            "deserves normal-loop exploration. Give up to three concrete, untried follow-up ideas and explain the "
            "measured result, not just the intended rewrite. No promise of speedup. The proposal does not change "
            "measured fitness.\n"
        )
        + json.dumps(
            {
                "parent_us": parent["latency_us"],
                "rewrite_us": row["latency_us"],
                "champion_us": champion_us,
                "selected_idea": selected,
            }
        )
    )


def _rejection_row(index, parent, selection, reason, started) -> dict:
    """A slot's record when its proposal was refused before anything ran.
    """
    return {
        "index": index,
        "id": f"{index:03d}-proposal-rejected",
        "configuration_id": source_id(parent["code"]),
        "parent_id": parent["id"],
        "structure_id": parent["structure_id"],
        "code": parent["code"],
        "valid": False,
        "latency_us": 0,
        "metrics": {
            "is_valid": 0.0,
            "fitness": 0.0,
            "proposal_rejected": 1.0,
        },
        "kind": "proposal_rejected",
        "idea": {},
        "idea_batch": [],
        "promising": False,
        "followup_ideas": [],
        "rejection_reason": reason,
        "epoch": time.time(),
        "selection": selection,
        "elapsed_seconds": time.time() - started,
    }


class ProfileSearch:
    def __init__(self, args):
        self.args = args
        self.root = args.root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        os.environ["TILE_FWK_DEVICE_ID"] = str(args.device)
        os.environ["GIGAEVO_NPU_LOCK_FILE"] = f"/tmp/gigaevo_npu_{args.device}.lock"

        self.problem = Path(args.problem_dir).resolve()
        if not self.problem.is_dir():
            raise ValueError(f"Problem directory not found: {self.problem}")
        self.baseline = (self.problem / "initial_programs/baseline.py").read_text()
        self.guide = (self.problem / "task_description.txt").read_text()
        self.pop = RewritePopulation()
        self.golden = _load_golden(self.problem)
        # Fitness is scored by the pipeline's own measurer, exactly as run.py configures
        # it for the engine; the problem may declare inputs a kernel must not touch.
        self.measurer = args.measurer
        self.measurer.pypto_readonly_input_keys = tuple(
            getattr(self.golden, "READONLY_INPUT_KEYS", ())
        )
        self.model = None
        self.llm_settings = {}
        if args.candidates:
            self.model, self.llm_settings = model_from_config(args.llm_config)
        protocol = _protocol(args, self)
        previous = read(self.root / "protocol.json")
        if previous and previous != protocol:
            raise ValueError("Saved protocol differs")
        save(self.root / "protocol.json", protocol)
        if not (self.root / "started.json").exists():
            save(self.root / "started.json", {"epoch": time.time()})
        self._load_records()

    @staticmethod
    def _checkpoint(folder, artifact, binding, histories, messages) -> None:
        """Saves the inspection, so that a resumed slot asks the model nothing again, and the parent it is
        bound to.
        """
        save(
            folder / "inspection_checkpoint.json",
            {
                "binding": binding,
                "artifact_dir": str(artifact),
                "messages": messages_to_dict(messages),
            },
        )
        save(
            folder / "parent_binding.json",
            {
                "parent_id": binding["parent_id"],
                "source_sha256": binding["source_sha256"],
                "artifact_dir": str(artifact),
                "history_captures": list(histories),
            },
        )

    @classmethod
    def from_config(cls, cfg, output_dir, overrides=()):
        """The search as `run.py` configures it: every value is the one the engine would use.

        Problem, tolerances, the fitness measurer, the LLM and the budget come from the
        composed configuration; the search's own knobs are the `profile_*` keys of the
        pipeline config. The device is the one the engine reads, `TILE_FWK_DEVICE_ID`.
        """
        arm = str(cfg.pypto_profile_arm)
        skill_dir = cfg.get("pypto_profile_skill_dir")
        if arm not in ("profiler", "control"):
            raise ValueError("pypto_profile_arm: profiler (CANN + PyPTO captures) or control")
        if arm == "profiler" and not (skill_dir and Path(str(skill_dir)).is_dir()):
            raise ValueError(
                "The profiler arm reads its captures with the sibling skill: pass "
                "pypto_profile_skill_dir=<dir of the installed pypto-op-perf-tune skill> "
                "(or export PYPTO_PERF_SKILL_DIR), or use pypto_profile_arm=control."
            )
        args = SimpleNamespace(
            root=Path(output_dir),
            arm=arm,
            repetition=int(cfg.pypto_profile_repetition),
            candidates=int(cfg.max_mutants),
            skill_dir=Path(str(skill_dir)) if skill_dir else None,
            problem=str(cfg.problem.name),
            problem_dir=Path(str(cfg.problem.dir)),
            atol=float(cfg.pypto_atol),
            rtol=float(cfg.pypto_rtol),
            device=int(os.environ.get("TILE_FWK_DEVICE_ID", "0")),
            llm_config=cfg.llm.models[0],
            measurer=fitness_measurer(cfg),
            overrides=list(overrides),
        )
        if min(args.candidates, args.repetition, args.device) < 0 or not all(
            math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)
        ):
            raise ValueError(
                "Expected a nonnegative budget, repetition, device, and finite tolerances."
            )
        return cls(args)

    def status(self, phase, **fields):
        save(
            self.root / "status.json",
            {
                "phase": phase,
                "epoch": time.time(),
                "arm": self.args.arm,
                "evaluated": len([r for r in self.pop.records if r["index"] > 0]),
                "budget": self.args.candidates,
                **fields,
            },
        )
        logger.info("{} {}", phase, json.dumps(fields))

    async def invoke_model(self, *args, **kwargs):
        # Retry the exact failed inspection call with its completed tool history intact.
        for attempt in range(1, 4):
            try:
                return await self.model.ainvoke(*args, **kwargs)
            except Exception as exc:
                failure = {
                    "type": type(exc).__name__,
                    "error": str(exc),
                    "attempt": attempt,
                    "epoch": time.time(),
                }
                save(
                    self.root / "model_transport_retries" / f"{time.time_ns()}.json",
                    failure,
                )
                if attempt == 3 or not retryable_failure(failure):
                    raise
                logger.warning("retry_same_model_call {}", json.dumps(failure))
                await asyncio.sleep(5 * attempt)

    async def output(self, schema, messages, directory, label, attempts=3):
        messages = [
            *messages,
            HumanMessage(
                content=(
                    "Return one complete JSON object matching this schema. Use only observed evidence.\n"
                    + json.dumps(schema.model_json_schema())
                )
            ),
        ]
        directory.mkdir(parents=True, exist_ok=True)
        for attempt in range(attempts):
            messages, answer = await self._attempt(
                schema, messages, directory, label, attempt, attempts
            )
            if answer is not _NONE:
                return answer
        raise AssertionError("unreachable")

    async def preflight_timeout_result(self, folder, note):
        async def probe():
            return await self.evaluate(
                self.baseline,
                folder / "baseline_health_after_timeout",
                True,
                timeout=120,
            )

        metrics = await classify_preflight_timeout(probe)
        save(
            folder / "result.json",
            {
                "metrics": metrics,
                "timeout_diagnostic": note,
                "baseline_health_directory": str(
                    folder / "baseline_health_after_timeout"
                ),
            },
        )
        return metrics

    async def run_worker(self, **kwargs):
        # Compiled handles (and, under the swimlane measurer, instrumented kernels) are
        # process-local. Recycle on every evaluation so teardown finishes before
        # diagnostic capture starts.
        from gigaevo.npu.device_lock import device_lock
        from gigaevo.programs.stages.python_executors.wrapper import (
            WorkerPool,
            run_exec_runner,
        )

        pool = WorkerPool(max_workers=1)
        with device_lock():
            try:
                return await run_exec_runner(pool=pool, **kwargs)
            finally:
                await pool.shutdown()

    async def evaluate(self, code, folder, preflight, timeout=600):
        name = "preflight" if preflight else "fitness"
        self.status(name, source=source_id(code), directory=str(folder))
        folder.mkdir(parents=True, exist_ok=True)
        evaluator = self._evaluator(preflight)
        save(
            folder / "request.json",
            {
                "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "preflight": preflight,
            },
        )
        note = read(folder / "execution_timeout.json", {})
        if self._timed_out_before(code, note, preflight):
            return await self.preflight_timeout_result(folder, note)
        for attempt in range(3):
            metrics = await self._measure(code, evaluator, folder, preflight, timeout, attempt)
            if metrics is _RETRY:
                continue
            return metrics

    async def capture(self, record):
        folder = self.root / "captures" / record["id"]
        folder.mkdir(parents=True, exist_ok=True)
        code = record["code"]
        candidate_file = folder / "candidate.py"
        if candidate_file.is_file() and candidate_file.read_text() != code:
            raise ValueError("Capture directory belongs to a different source")
        candidate_file.write_text(code)
        self.status("profile_capture", parent=record["id"])
        report = read(folder / "profile_report.json")
        if not report or any(
            report.get("runners", {}).get(r, {}).get("status") != "completed"
            for r in ["cann", "pypto"]
        ):
            report = await asyncio.to_thread(
                collect_profile_report,
                candidate=folder / "candidate.py",
                problem_dir=self.problem,
                artifact_dir=folder,
                runners=("cann", "pypto"),
                timeout=900,
            )
        if any(
            report.get("runners", {}).get(r, {}).get("status") != "completed"
            for r in ["cann", "pypto"]
        ):
            raise ValueError(
                "Current-parent profiling failed; no source-only fallback: "
                + json.dumps(report.get("runners", {}))[:1500]
            )
        native = await asyncio.to_thread(
            build_interpretation,
            report,
            code,
            folder,
            self.args.skill_dir,
            builtin_bindings_v11=True,
        )
        if native.get("source_sha256") != hashlib.sha256(code.encode()).hexdigest():
            raise ValueError("Profile source binding differs")
        if not any(k.get("leaves") for k in native.get("kernels", [])):
            raise ValueError("No parsed current-parent leaves")
        return folder, native

    def history_view(self):
        keys = {
            "id",
            "index",
            "parent_id",
            "kind",
            "valid",
            "latency_us",
            "idea",
            "followup_ideas",
            "promise_reason",
            "promising",
            "lineage_root",
            "used_exploration_credit",
            "outcome",
            "reuse",
            "correctness_disqualified",
            "correctness_audit",
        }
        view = [{k: v for k, v in r.items() if k in keys} for r in self.pop.records]
        for row, record in zip(view, self.pop.records):
            reason = failure_reason(record)
            if reason:
                row["failure"] = reason
        return view

    def reusable_ideas(self):
        """The arm's idea catalog. The idea of a slot whose candidate failed stays in it,
        with that failure: a failed idea can be the best one — measured on mla_prolog_v3,
        the model rebound one idea that did not compile five times under new ids, each with a
        different compiler error, and the sixth attempt became the champion's family — so
        what a retry needs is the reason the last one failed, not a ban.
        """
        ideas = []
        for r in self.pop.records:
            failure = failure_reason(r)
            measured = bool(r.get("valid") and not r.get("correctness_disqualified"))
            for idea in r.get("idea_batch", []):
                entry = {
                    "id": r["id"] + "/" + idea["id"],
                    "idea": idea,
                    "selected": idea["id"] == r.get("idea", {}).get("id"),
                    "candidate_id": r["id"],
                    "candidate_valid": measured,
                    "correctness_disqualified": bool(r.get("correctness_disqualified")),
                    "candidate_latency_us": r.get("latency_us"),
                    "parent_latency_us": next(
                        (
                            x["latency_us"]
                            for x in self.pop.records
                            if x["id"] == r.get("parent_id")
                        ),
                        None,
                    ),
                }
                # the failure belongs to the idea the slot implemented, not to its unselected siblings
                if failure and entry["selected"]:
                    entry["candidate_failure"] = failure
                ideas.append(entry)
            for index, text in enumerate(r.get("followup_ideas", []), 1):
                ideas.append(
                    {
                        "id": r["id"] + f"/followup_{index}",
                        "idea": {"summary": text, "origin": "rewrite_review"},
                        "selected": False,
                        "candidate_id": r["id"],
                        "candidate_valid": measured,
                        "correctness_disqualified": bool(
                            r.get("correctness_disqualified")
                        ),
                        "candidate_latency_us": r.get("latency_us"),
                    }
                )
        return ideas

    async def context(self, parent, folder):
        binding = {
            "parent_id": parent["id"],
            "source_sha256": hashlib.sha256(parent["code"].encode()).hexdigest(),
            "history_ids": [r["id"] for r in self.pop.records],
            "guidance_sha256": hashlib.sha256((TASK + self.guide).encode()).hexdigest(),
        }
        resumed = self._resumed(parent, folder, binding)
        if resumed is not None:
            return resumed
        artifact, native = await self._artifact(parent, folder)
        histories = {
            r["id"]: self.root / "captures" / r["id"]
            for r in self.pop.valid()
            if (self.root / "captures" / r["id"] / "pypto_interpretation.json").exists()
        }
        messages = [SystemMessage(content=self._message(parent, artifact, native))]
        self.status("artifact_inspection", parent=parent["id"], directory=str(artifact))
        messages = await inspect_capture(self.invoke_model, messages, artifact, histories)
        self._checkpoint(folder, artifact, binding, histories, messages)
        return messages, artifact, native

    async def proposal(self, parent, folder):
        proposal_path = folder / "source_proposal.json"
        ideas_path = folder / "idea_batch.json"
        if proposal_path.exists():
            return read(ideas_path), SourceProposal.model_validate(read(proposal_path))
        messages, artifact, native = await self.context(parent, folder)
        ideas = read(ideas_path)
        if ideas is None:
            ideas = await self._ideas(messages, parent, folder, artifact, native, ideas_path)
        author_messages = [
            *messages,
            HumanMessage(
                content=(
                    "Choose exactly one idea below and implement it. Full source is required. You may change "
                    "configuration values, add compiler options, or rewrite compute/dataflow/dispatch. Idea kind is a "
                    "descriptive label; the actual source structure determines the recorded kind. Keep frozen "
                    "make_inputs and entrypoint setup verbatim. You may tune an older, slower parent; do not silently "
                    "substitute the champion. Include idea_id. If this parent’s lineage no longer merits extra "
                    "exploration set abandon_lineage=true.\n"
                )
                + json.dumps(ideas)
            ),
        ]
        proposal = await self._authored(author_messages, parent, folder, ideas)
        save(proposal_path, proposal.model_dump())
        (folder / "candidate.py").write_text(proposal.code)
        return ideas, proposal

    async def prepare_measure(self, parent, folder, ideas, proposal):
        prepared = folder / "prepared.json"
        previous = read(prepared)
        if previous and previous.get("correctness_version") == CORRECTNESS_VERSION:
            return previous
        if previous:
            shutil.copy2(prepared, folder / f"prepared_previous_{time.time_ns()}.json")
        code, attempts = await self._repair(
            parent, folder, ideas, previous["code"] if previous else proposal.code
        )
        value = {
            "code": code,
            "preflight_ok": attempts[-1]["result"].get("is_valid") == 1,
            "repair_attempts": attempts,
            "correctness_version": CORRECTNESS_VERSION,
        }
        self._note_repair(value, parent, proposal, code)
        save(prepared, value)
        (folder / "final_candidate.py").write_text(code)
        return value

    async def run(self):
        await self._seed()
        if self.args.arm == "profiler" and not self.args.candidates:
            await self.capture(self.pop.records[0])
        for index in range(1, self.args.candidates + 1):
            folder = self.root / "candidates" / f"{index:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "record.json").exists():
                continue
            parent, selection = self._select(index, folder)
            self.status(
                "selected_parent",
                candidate=index,
                parent=parent["id"],
                parent_us=parent["latency_us"],
            )
            try:
                ideas, proposal = await self.proposal(parent, folder)
            except ProposalRejected as exc:
                self._close_rejected(index, folder, parent, selection, exc)
                continue
            row = await self._candidate(index, folder, parent, selection, ideas, proposal)
            save(folder / "record.json", row)
            self.pop.ingest(row)
            self.persist()
            self.status(
                "evaluated",
                candidate=index,
                valid=row["valid"],
                candidate_us=row["latency_us"],
                champion_us=self.pop.champion()["latency_us"],
            )
        champion = self.pop.champion()
        save(self.root / "champion.json", champion)
        if self.args.candidates:
            await self.recheck(self.pop.records[0], champion)
        self.status("complete", champion_us=champion["latency_us"])

    async def recheck(self, seed, champion):
        """Interleave independent measurements and resume from completed samples.
        """
        by_source = {row["id"]: row for row in (seed, champion)}
        spans = {key: [] for key in by_source}
        for sample in range(3):
            for key, row in by_source.items():
                folder = self.root / "rechecks" / key / str(sample)
                metrics = read(folder / "result.json", {}).get("metrics")
                if metrics is None or not metrics.get("device_span_us"):
                    metrics = await self.evaluate(
                        row["code"], folder, preflight=False, timeout=FITNESS_TIMEOUT
                    )
                require_device_timing(metrics)
                if metrics.get("is_valid") != 1:
                    raise ValueError(
                        f"Correctness recheck failed for {key}, sample {sample}"
                    )
                spans[key].append(metrics["device_span_us"])
        seed_us = statistics.median(spans[seed["id"]])
        champion_us = statistics.median(spans[champion["id"]])
        save(
            self.root / "recheck.json",
            {
                "samples_us": spans,
                "seed_median_us": seed_us,
                "champion_median_us": champion_us,
                "speedup": seed_us / champion_us,
            },
        )

    def persist(self):
        save(self.root / "population.json", self.pop.dump())
        save(
            self.root / "trajectory.json",
            [{k: v for k, v in r.items() if k != "code"} for r in self.pop.records],
        )
        save(self.root / "champion.json", self.pop.champion())
        save(self.root / "ideas.json", self.reusable_ideas())

    def _load_records(self) -> None:
        """The records a started run left, with the audits of their sources: a resumed run continues them.
        """
        records = sorted(
            (self.root / "candidates").glob("*/record.json"),
            key=lambda path: int(path.parent.name),
        )
        for path in records:
            record = read(path)
            audit = read(
                self.root
                / "audits/source_eligibility"
                / (source_id(record["code"]) + ".json")
            )
            if audit and audit.get("is_valid") == 0:
                record.update(correctness_disqualified=True, correctness_audit=audit)
            self.pop.ingest(record)

    def _say_model_request(self, schema, messages, directory, stamp, label) -> None:
        """Saves what is asked and notes the stage, before the request goes out.
        """
        save(
            directory / (stamp + "-request.json"),
            {
                "messages": [m.model_dump(mode="json") for m in messages],
                "schema": schema.model_json_schema(),
                "model": self.llm_settings.get("model"),
            },
        )
        self.status("model_request", stage=label, request=stamp)

    async def _attempt(self, schema, messages, directory, label, attempt, attempts):
        """One request: (the messages of a next attempt, the answer, or _NONE when it gave none).
        """
        stamp = f"{label}-{time.time_ns()}"
        self._say_model_request(schema, messages, directory, stamp, label)
        try:
            raw = await self.model.with_structured_output(
                schema, method="json_mode", include_raw=True
            ).ainvoke(messages)
            save(
                directory / (stamp + "-response.json"),
                {
                    "raw": raw["raw"].model_dump(mode="json"),
                    "parsing_error": str(raw.get("parsing_error") or ""),
                },
            )
            return messages, _parsed_answer(schema, raw, directory, stamp)
        except Exception as exc:
            return _failed_answer(
                schema, exc, messages, directory, stamp, attempt, attempts
            )

    def _timed_out_before(self, code, note, preflight) -> bool:
        """Whether an earlier preflight of exactly this candidate, under the current correctness gate,
        timed out.
        """
        if not preflight or code == self.baseline:
            return False
        return (
            note.get("source_sha256") == hashlib.sha256(code.encode()).hexdigest()
            and note.get("correctness_version") == CORRECTNESS_VERSION
            and note.get("timeout_seconds") == 600
        )

    def _evaluator(self, preflight):
        """What judges the candidate's worker output: the correctness preflight, or the pipeline's own
        measurer.
        """
        if not preflight:
            return self.measurer
        baseline_path = str(self.problem / "initial_programs/baseline.py")
        return RewritePreflight(
            self.golden.build_golden,
            baseline_path,
            self.args.atol,
            self.args.rtol,
            getattr(self.golden, "validate_rewrite_cases", None),
        )

    async def _measure(self, code, evaluator, folder, preflight, timeout, attempt):
        """One run of the candidate in a worker of its own: the metrics, or _RETRY when a transient device
        error says the run is worth making again. Raises when the run's failure is not the candidate's.
        """
        from gigaevo.programs.stages.python_executors.wrapper import ExecRunnerError

        diagnostic = (
            folder
            if attempt == 0
            else folder / f"infrastructure_retry_{time.time_ns()}"
        )
        diagnostic.mkdir(parents=True, exist_ok=True)
        try:
            metrics, stdout, stderr = await self.run_worker(
                code=code,
                function_name="entrypoint",
                python_path=[self.problem, REPO],
                materialize_source=True,
                worker_side_eval=evaluator,
                env_updates={
                    "TILE_FWK_DEVICE_ID": str(self.args.device),
                    "TILE_FWK_OUTPUT_DIR": str(diagnostic / "pypto"),
                },
                timeout=timeout,
                max_output_size=64 * 1024 * 1024,
                cwd=self.root,
                native_output_path=diagnostic / "native.log",
            )
        except TimeoutError:
            note = _timed_out(code, timeout)
            save(folder / "execution_timeout.json", note)
            if preflight and code != self.baseline and timeout == 600:
                return await self.preflight_timeout_result(folder, note)
            raise
        except ExecRunnerError as exc:
            return await self._worker_failed(exc, code, folder, diagnostic, preflight, attempt)
        save(
            folder / "result.json",
            {
                "metrics": metrics,
                "stdout_tail": str(stdout)[-12000:],
                "stderr_tail": str(stderr)[-12000:],
                "diagnostic_directory": str(diagnostic),
                "infrastructure_attempt": attempt,
            },
        )
        if not preflight:
            require_device_timing(metrics)
        return metrics

    async def _worker_failed(self, exc, code, folder, diagnostic, preflight, attempt):
        """A worker that failed running the candidate.

        Gives _RETRY when a transient device error is worth another run, or the metrics of an invalid
        candidate; raises when the failure is the run's and not the candidate's.
        """
        (diagnostic / "executor_stderr.txt").write_text(exc.stderr)
        save(
            diagnostic / "executor_error.json",
            {"type": type(exc).__name__, "returncode": exc.returncode},
        )
        text = _with_native_log(diagnostic, exc.stderr)
        if is_transient_npu_error(text) and attempt < 2:
            self.status(
                "infrastructure_retry",
                source=source_id(code),
                attempt=attempt + 1,
                error=text[-2000:],
            )
            await asyncio.sleep(5 * (attempt + 1))
            return _RETRY
        # A source that kills its own worker cannot be measured — under the
        # swimlane measurer typically the dynamic-path crash. That is the
        # candidate's property: record it — unless it is the seed, when
        # measurement itself is broken.
        if code != self.baseline and is_worker_crash(exc.returncode, text):
            crashed = {"is_valid": 0.0, "fitness": 0.0, "worker_crashed": text[-6000:]}
            # In the preflight the seed must pass again on the same device
            # before the crash is called the candidate's.
            health = (
                {"is_valid": 1}
                if not preflight
                else await self.evaluate(
                    self.baseline, folder / "baseline_health_after_crash", True, timeout=120
                )
            )
            if health.get("is_valid") == 1:
                return crashed
        # Explicit compiler/runtime errors are invalid candidates; device/transport errors are not.
        if not is_candidate_execution_error(text):
            raise exc
        return {"is_valid": 0.0, "fitness": 0.0, "compiler_error": text[-6000:]}

    def _resumed(self, parent, folder, binding):
        """The inspection a checkpoint of this binding holds: (messages, artifact, interpretation); None
        when there is none.
        """
        checkpoint = folder / "inspection_checkpoint.json"
        cached = read(checkpoint)
        if not cached or cached.get("binding") != binding:
            return None
        artifact = Path(cached["artifact_dir"]).resolve()
        if not artifact.is_relative_to(self.root):
            raise ValueError("Inspection checkpoint outside this arm")
        self.status(
            "inspection_resumed", parent=parent["id"], directory=str(artifact)
        )
        return (
            messages_from_dict(cached["messages"]),
            artifact,
            read(artifact / "pypto_interpretation.json")
            if self.args.arm == "profiler"
            else None,
        )

    async def _artifact(self, parent, folder):
        """The directory the model inspects, prepared: the parent's capture in the profiler arm, else a
        plain copy of its source; the task, the arm's history and its ideas are written into it.
        """
        if self.args.arm == "profiler":
            artifact, native = await self.capture(parent)
        else:
            artifact = folder / "inspection"
            artifact.mkdir(parents=True, exist_ok=True)
            native = None
            (artifact / "candidate.py").write_text(parent["code"])
        (artifact / "AUTHORING.md").write_text(TASK + "\n\n" + self.guide)
        # Structural guidance comes from the full native catalog, not only parameter rules.
        if self.args.arm == "profiler":
            shutil.copy2(
                self.args.skill_dir / "shared/optimization_catalog.md",
                artifact / "PERF_RULES.md",
            )
        save(artifact / "arm_history.json", self.history_view())
        save(artifact / "reusable_ideas.json", self.reusable_ideas())
        if native:
            save(artifact / "compact_profile.json", compact_interpretation(native))
        if native:
            save(
                artifact / "capture_summary_evidence.json",
                capture_summary_evidence(read(artifact / "profile_report.json", {})),
            )
        return artifact, native

    def _message(self, parent, artifact, native) -> str:
        """The system message of an inspection: the task with the authoring guidance, the parent, the
        arm's history and recent ideas, and the current capture's interpretation when there is one.
        """
        message = (
            TASK + "\n\nVerified shared PyPTO authoring/API guidance:\n" + self.guide
        )
        message += (
            "\n\nSELECTED PARENT (bind all ideas to this exact source):\n"
            + parent["code"]
        )
        message += "\n\nArm-local measured history:\n" + json.dumps(self.history_view())
        message += (
            "\n\nRecent reusable ideas (full arm-local catalog is in reusable_ideas.json; not proof of applicability; "
            "rebind to this parent. "
            "`candidate_failure` says how a tried idea's candidate failed: try such an idea again "
            "only with a change that answers it):\n"
            + json.dumps(self.reusable_ideas()[-15:])
        )
        if native:
            message += (
                "\n\nCurrent native metrics/source/leaf interpretation:\n"
                + json.dumps(compact_interpretation(native))
                + "\n"
                + CONTEXT_PROMPT
                + "\nExact raw-runner summary citations (runner scope, not leaf attribution):\n"
                + json.dumps(read(artifact / "capture_summary_evidence.json"))
            )
        else:
            message += (
                "\n\nThis is the ordinary control: no profile, graph, swimlane or profiler-derived outcomes are "
                "available."
            )
        return message

    async def _ideas(self, messages, parent, folder, artifact, native, ideas_path):
        """The model's ideas for this parent, each one checked; saved as the slot's idea batch.
        """
        base_messages = [
            *messages,
            HumanMessage(
                content=(
                    "Propose 1–3 distinct, untried optimization ideas for THIS parent. Choose parameter tuning and/or "
                    "full structural rewrites freely. No fixed candidate sequence. For profile guidance, cite current "
                    "evidence IDs/metrics/values; do not confuse summed parallel work with elapsed span. A reuse needs "
                    "a new applicability argument; old leaf IDs are not current evidence. An idea that failed (its "
                    "`failure` is in the history) may be proposed again only with a change that answers that failure: "
                    "do not repeat it as it was. Give short local IDs. Return IdeaBatch JSON."
                )
            ),
        ]
        for attempt in range(3):
            batch = await self.output(
                IdeaBatch, base_messages, folder / "model", "ideas"
            )
            try:
                batch = self._checked_ideas(batch, parent, folder, artifact, native)
                break
            except ValueError as exc:
                base_messages.append(_idea_refusal(batch, exc, folder, attempt))
        ids = [x.id for x in batch.ideas]
        if len(set(ids)) != len(ids):
            raise ProposalRejected("Duplicate local idea IDs")
        ideas = batch.model_dump()
        save(ideas_path, ideas)
        return ideas

    def _checked_ideas(self, batch, parent, folder, artifact, native):
        """The batch cut down to its ideas that hold: each cites this capture where the arm has one, and
        reuses only an idea of this arm. The refused ones are saved with the batch. Raises ValueError when
        no idea holds.
        """
        catalog = {x["id"] for x in self.reusable_ideas()}

        def validate_idea(idea):
            if native is not None:
                validate_evidence([idea], artifact, parent["code"])
            if idea.reused_idea_id and idea.reused_idea_id not in catalog:
                raise ValueError(
                    "reused_idea_id is not in this arm's idea catalog"
                )

        accepted, rejected = valid_idea_subset(batch.ideas, validate_idea)
        if rejected:
            save(
                folder / f"filtered_ideas_{time.time_ns()}.json",
                {"original": batch.model_dump(), "rejected": rejected},
            )
        if not accepted:
            raise ValueError(
                "No individually valid ideas: " + json.dumps(rejected)
            )
        return IdeaBatch(ideas=accepted)

    async def _authored(self, author_messages, parent, folder, ideas):
        """The model's implementation of one of the ideas, as source that passes the contract and is new.
        """
        for attempt in range(3):
            proposal = await self.output(
                SourceProposal, author_messages, folder / "model", "author"
            )
            try:
                self._refusal(proposal, parent, ideas)
                return proposal
            except (ValueError, SyntaxError, StopIteration) as exc:
                author_messages.extend([_source_refusal(proposal, exc, folder, attempt)])
        raise AssertionError("unreachable")

    def _refusal(self, proposal, parent, ideas) -> None:
        """Raises ValueError unless the proposed source can be evaluated as this parent's candidate.
        """
        if not any(x["id"] == proposal.idea_id for x in ideas["ideas"]):
            raise ValueError("Unknown idea_id")
        validate_rewrite_contract(self.baseline, proposal.code)
        if source_id(proposal.code) == source_id(parent["code"]):
            raise ValueError("Candidate is the unchanged parent")
        seen = {r.get("configuration_id", r["id"]) for r in self.pop.records}
        if source_id(proposal.code) in seen:
            raise ValueError("Already evaluated exact candidate source")

    async def _preflight(self, code, folder):
        """The correctness preflight of a candidate, or the contract's refusal of its source.
        """
        try:
            validate_rewrite_contract(self.baseline, code)
        except Exception as exc:
            return {"is_valid": 0.0, "contract_error": str(exc)}
        return await self.evaluate(code, folder, True)

    async def _repair(self, parent, folder, ideas, code):
        """The candidate through the correctness preflight, repaired from the exact errors once.

        Gives (the code to measure, each attempt with its result).
        """
        attempts = []
        for repair in range(2):
            result = await self._preflight(code, folder / f"preflight_{repair}")
            attempts.append({"code": code, "result": result})
            if result.get("is_valid") == 1 or repair == 1:
                break
            code = await self._repair_proposal(parent, folder, ideas, code, result)
        return code, attempts

    async def _repair_proposal(self, parent, folder, ideas, code, result):
        """The code of the model's repair of a failed candidate, asked for once per slot.
        """
        repair_path = folder / "repair_proposal.json"
        if repair_path.exists():
            return SourceProposal.model_validate(read(repair_path)).code
        repair_messages = [
            SystemMessage(content=TASK + "\n" + self.guide),
            HumanMessage(
                content=(
                    "Repair this candidate once from the exact errors, preserving its optimization intent. Return the "
                    "COMPLETE Python module in code, including all imports, constants, JIT kernels and entrypoint with "
                    "its unchanged make_inputs and returned interface. Do not return only the edited kernel, a patch "
                    "or omitted-code placeholders. No unrelated fallback.\nParent:\n"
                )
                + parent["code"]
                + "\nSelected idea:\n"
                + json.dumps(ideas)
                + "\nFailed code:\n"
                + code
                + "\nErrors:\n"
                + json.dumps(result)
            ),
        ]
        fixed = await self.output(
            SourceProposal, repair_messages, folder / "model", "repair"
        )
        save(repair_path, fixed.model_dump())
        return fixed.code

    def _note_repair(self, value, parent, proposal, code) -> None:
        """Marks a prepared candidate whose repair took back the intended structural rewrite, or whose
        source was evaluated before.
        """
        if (
            value["preflight_ok"]
            and intervention_kind(parent["code"], proposal.code) == "structural_rewrite"
            and intervention_kind(parent["code"], code) != "structural_rewrite"
        ):
            value.update(
                preflight_ok=False,
                repair_intent_error="Repair removed the intended structural rewrite",
            )
        seen = {r.get("configuration_id", r["id"]) for r in self.pop.records}
        if source_id(code) in seen:
            value.update(preflight_ok=False, duplicate_repair=True)

    async def _seed(self) -> None:
        """Measures the baseline once, as the population's first record.
        """
        if self.pop.records:
            return
        self.status("seed_verification")
        validate_rewrite_contract(self.baseline, self.baseline)
        folder = self.root / "candidates/000"
        folder.mkdir(parents=True, exist_ok=True)
        preflight = await self.evaluate(self.baseline, folder / "preflight", True)
        if preflight.get("is_valid") != 1:
            raise ValueError("Original baseline failed the new correctness gate")
        metrics = await self.evaluate(
            self.baseline, folder / "fitness", False, timeout=FITNESS_TIMEOUT
        )
        row = {
            "index": 0,
            "id": source_id(self.baseline),
            "configuration_id": source_id(self.baseline),
            "structure_id": structure_id(self.baseline),
            "code": self.baseline,
            "valid": metrics.get("is_valid") == 1,
            "latency_us": metrics["device_span_us"],
            "metrics": metrics,
            "kind": "seed",
            "parent_id": None,
        }
        if not row["valid"]:
            raise ValueError("Seed failed fitness correctness")
        save(folder / "record.json", row)
        self.pop.ingest(row)
        self.persist()

    def _select(self, index, folder):
        """The parent of a slot and the record of how it was chosen: a saved one, or a fresh draw.
        """
        selection = read(folder / "selection.json")
        if not selection:
            parent, menu = self.pop.select(self.args.repetition * 100000 + index)
            selection = {
                "parent_id": parent["id"],
                "parent_latency_us": parent["latency_us"],
                "champion_id": self.pop.champion()["id"],
                "champion_latency_us": self.pop.champion()["latency_us"],
                "menu": menu,
                "seed": self.args.repetition * 100000 + index,
            }
            save(folder / "selection.json", selection)
        parent = next(r for r in self.pop.records if r["id"] == selection["parent_id"])
        return parent, selection

    def _close_rejected(self, index, folder, parent, selection, exc) -> None:
        """Records a slot whose proposal was refused before anything ran.
        """
        row = _rejection_row(index, parent, selection, str(exc), read(self.root / "started.json")["epoch"])
        save(folder / "record.json", row)
        self.pop.ingest(row)
        self.persist()
        self.status(
            "rejected_before_execution", candidate=index, error=str(exc)
        )

    async def _measured(self, folder, code, prepared):
        """The candidate's fitness: measured unless the preflight failed. A saved measurement without
        device timing is set aside and taken again.
        """
        metrics = read(folder / "fitness/result.json", {}).get("metrics")
        if metrics:
            try:
                require_device_timing(metrics)
            except Exception:
                shutil.copy2(
                    folder / "fitness/result.json",
                    folder / f"fitness/timing_unavailable_{time.time_ns()}.json",
                )
                metrics = None
        if not metrics:
            metrics = (
                await self.evaluate(
                    code, folder / "fitness", False, timeout=FITNESS_TIMEOUT
                )
                if prepared["preflight_ok"]
                else {"is_valid": 0.0, "fitness": 0.0, "preflight_failed": 1.0}
            )
        if not prepared["preflight_ok"]:
            metrics = {"is_valid": 0.0, "fitness": 0.0, "preflight_failed": 1.0}
        return metrics

    async def _review(self, row, folder, parent, selected) -> None:
        """Asks for follow-up ideas for a measured rewrite that opens a family of its own, and adds to the
        record what the review says is worth exploring.
        """
        review_path = folder / "rewrite_review.json"
        review = read(review_path)
        if review is None:
            messages, artifact, native = await self.context(row, folder / "review")
            messages.append(_review_question(parent, row, selected, self.pop.champion()["latency_us"]))

            async def request_review(feedback):
                return await self.output(
                    RewriteReview,
                    _review_messages(messages, feedback),
                    folder / "model",
                    "rewrite_review",
                )

            def validate_review(value):
                if self.args.arm == "profiler" and value.worth_refining:
                    validate_evidence([value], artifact, row["code"])

            def reject_review(attempt, value, error):
                save(
                    folder / f"rejected_rewrite_review_{time.time_ns()}.json",
                    {
                        "attempt": attempt,
                        "review": value.model_dump(),
                        "error": error,
                    },
                )

            review_obj = await validated_rewrite_review(
                request_review, validate_review, reject_review
            )
            review = review_obj.model_dump()
            save(review_path, review)
        row.update(
            promising=review["worth_refining"],
            promise_reason=review["rationale"],
            followup_ideas=review["followup_ideas"],
        )

    async def _candidate(self, index, folder, parent, selection, ideas, proposal):
        """One slot's candidate: prepared, measured, reviewed, and written up as the population's record.
        """
        prepared = await self.prepare_measure(parent, folder, ideas, proposal)
        code = prepared["code"]
        selected = next(x for x in ideas["ideas"] if x["id"] == proposal.idea_id)
        metrics = await self._measured(folder, code, prepared)
        row = {
            "index": index,
            "id": f"{index:03d}-" + source_id(code)[:24],
            "configuration_id": source_id(code),
            "parent_id": parent["id"],
            "structure_id": structure_id(code),
            "code": code,
            "valid": metrics.get("is_valid") == 1,
            "latency_us": metrics.get("device_span_us", 0),
            "metrics": metrics,
            "kind": intervention_kind(parent["code"], code),
            "declared_idea_kind": selected["kind"],
            "idea": selected,
            "idea_batch": ideas["ideas"],
            "abandon_lineage": proposal.abandon_lineage,
            "promising": False,
            "followup_ideas": [],
            "epoch": time.time(),
            "selection": selection,
            "elapsed_seconds": time.time()
            - read(self.root / "started.json")["epoch"],
        }
        if not prepared["preflight_ok"]:
            row["failure"] = prepared_failure(prepared)
        # Exact family admission is a measured-result review, not a special tuning loop.
        if (
            row["valid"]
            and row["kind"] == "structural_rewrite"
            and not parent.get("lineage_root")
        ):
            await self._review(row, folder, parent, selected)
        return row


def fitness_measurer(cfg):
    """The pipeline's own measurer (target, warm-ups, L2 flush, tolerances): the fitness
    definition is shared with the engine by construction.
    """
    from hydra.utils import instantiate

    return instantiate(cfg.dag_blueprint.nodes.CallProgramFunction.worker_side_eval)


def task_overrides():
    """The command-line overrides of the running Hydra application, for the record.
    """
    from hydra.core.hydra_config import HydraConfig

    if not HydraConfig.initialized():
        return []  # not inside a Hydra application
    return list(HydraConfig.get().overrides.task)


@contextmanager
def _one_search_at_a_time(output_dir: Path) -> Iterator[None]:
    """One search per run directory: a second launch would interleave its candidates with the first one's.
    """
    import fcntl

    with (output_dir / ".run.lock").open("a") as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"Another profile-guided search holds {output_dir} (.run.lock); "
                "resume only after it has exited"
            ) from None
        yield


def run_profile_guided(cfg, output_dir) -> None:
    """`run.py`'s `pypto_profile_guidance=on` path: the sequential, profile-guided rewrite search.
    """
    output_dir = Path(output_dir)
    study = None
    try:
        study = ProfileSearch.from_config(cfg, output_dir, task_overrides())
        with _one_search_at_a_time(output_dir):
            asyncio.run(study.run())
    except Exception as exc:
        import traceback

        if output_dir.is_dir():
            save(
                output_dir / "failure.json",
                {
                    "epoch": time.time(),
                    "type": type(exc).__name__,
                    "error": str(exc),
                    "executor_stderr_tail": getattr(exc, "stderr", "")[-6000:],
                    "traceback": traceback.format_exc(),
                },
            )
        if study:
            study.status("failed", error=str(exc)[:2500])
        raise
