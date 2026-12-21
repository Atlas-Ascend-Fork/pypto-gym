# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Optuna ask/tell driver with warmup, guided search, refinement and failure handling."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any
from .... import perf_analyzer_meas
from ....budget import UniqueBudgetAccount
from ....console_out import echo
from ....early_stop import EarlyStopState
from ....feasibility import summarize as summarize_precheck
from ....ledger import LEDGER_ERROR, LEDGER_PENDING, LEDGER_SKIPPED, classify_attempt
from ....npu_pool import run_npu_pool
from ....guided_search import GuidedSearch
from ....heuristic_tiles import heuristic_tiles_active
from ....search_space import build_search_seeds, optuna_startup_warning, seed_kind_for
from ...console.tee import _console_log_path, _tee_console
from ...settings.tune_config import TuneConfig
from ...util import _impl_src_for
from ...worker.run import _attempt_dir_label
from ...space.prechecks import _PrecheckStats, _candidate_config
from ...space.resolved import _external_seeds, _feasibility_context_for, _get_resolved_space
from ...bookkeeping import _budget_key, _optuna_n_trials, _space_provenance, _worker_timeout
from ...ledger_io.reuse import _ingest_reused_points, _log_reuse, _reuse_stats, load_reused_trials
from ...ledger_io.ledger import (
    _best_dict,
    _bundle_from_ledger,
    _extra_tile_slots,
    _finish_ledger_entry,
    _mark_ledger_from_bundle,
    _open_search_ledger,
    _strip,
)
from .codec import (
    _OptunaCodec,
    _add_reused_optuna_trials,
    _cube_sites_for,
    _observe_optuna,
    _tell_study,
    cube_joint_knobs,
)
from ..jobs import (
    Evaluator,
    MeasurementFn,
    WorkerFn,
    _EvalJob,
    _budget_slots_full,
    _eval_error_result,
    _invoke_evaluator,
    _resolve_evaluator,
)
from ..refine import LATE_TIMEOUT_FACTOR, REFINE_ATTEMPTS, REFINE_TOP, _Refiner, _cube_axes_for
from ..guided import _group_splits_for, _make_guided_search
from ..trials import account_fields, record_trial, stop_and_budget_fields, trial_log_tail


def run_optuna(
    tc: TuneConfig,
    baseline_span: float,
    deadline: float,
    log_path: Path,
    *,
    evaluator: Evaluator | None = None,
    worker_fn: WorkerFn | None = None,
    measurement_fn: MeasurementFn | None = None,
) -> dict[str, Any]:
    """Drive Optuna TPESampler over the task search space."""
    with _tee_console(_console_log_path(tc)):
        return _run_optuna(
            tc,
            baseline_span,
            deadline,
            log_path,
            evaluator=evaluator,
            worker_fn=worker_fn,
            measurement_fn=measurement_fn,
        )


def _load_optuna() -> tuple[Any, Any]:
    """Import optuna lazily (it is not needed on CPU-only hosts); return it and ``TPESampler``."""
    import optuna
    from optuna.samplers import TPESampler

    return optuna, TPESampler


def _make_sampler(
    tpe_sampler: Any, seed: int, n_startup: int, multivariate: bool
) -> tuple[Any, bool, bool]:
    """Build the TPE sampler with the richest options this optuna accepts.

    Returns ``(sampler, multivariate, constant_liar)`` as actually used.
    """
    try:
        sampler = tpe_sampler(seed=seed, n_startup_trials=n_startup, multivariate=multivariate, constant_liar=True)
    except TypeError:
        return _fallback_sampler(tpe_sampler, seed, n_startup, multivariate)
    return sampler, multivariate, True


def _fallback_sampler(tpe_sampler: Any, seed: int, n_startup: int, multivariate: bool) -> tuple[Any, bool, bool]:
    """TPE sampler for an optuna without ``constant_liar`` (and possibly without ``multivariate``)."""
    try:
        sampler = tpe_sampler(seed=seed, n_startup_trials=n_startup, multivariate=multivariate)
    except TypeError:
        try:
            sampler = tpe_sampler(seed=seed, n_startup_trials=n_startup)
        except TypeError:
            sampler = tpe_sampler(seed=seed)
        return sampler, False, False
    return sampler, multivariate, False


def _run_optuna(
    tc: TuneConfig,
    baseline_span: float,
    deadline: float,
    log_path: Path,
    *,
    evaluator: Evaluator | None = None,
    worker_fn: WorkerFn | None = None,
    measurement_fn: MeasurementFn | None = None,
) -> dict[str, Any]:
    """Run one Optuna search and return its result dict."""
    run = _OptunaRun(tc, baseline_span, deadline, log_path, evaluator, worker_fn, measurement_fn)
    return run.run()


class _OptunaRun:
    """State and phases of one Optuna ask/tell search over the task space."""

    def __init__(
        self,
        tc: TuneConfig,
        baseline_span: float,
        deadline: float,
        log_path: Path,
        evaluator: Evaluator | None,
        worker_fn: WorkerFn | None,
        measurement_fn: MeasurementFn | None,
    ) -> None:
        """Resolve the space, open the study and ledger, and ingest reused points."""
        optuna, tpe_sampler = _load_optuna()
        self.tc = tc
        self.baseline_span = baseline_span
        self.deadline = deadline
        self.log_path = log_path
        self.spec = tc.spec
        self.resolved = _get_resolved_space(self.spec, impl_src=_impl_src_for(tc), tc=tc)
        self.space = dict(self.resolved.knobs)
        self.seeds = build_search_seeds(
            self.resolved,
            heuristic_tiles=heuristic_tiles_active(tc, self.resolved),
            rng_seed=tc.optuna_seed,
            n_random=None,
            external=_external_seeds(tc, self.resolved),
        )
        self.ev = _resolve_evaluator(evaluator, tc, worker_fn=worker_fn, measurement_fn=measurement_fn)
        self.precheck = _PrecheckStats(
            _feasibility_context_for(tc), audit_rate=getattr(tc, "oom_audit_rate", 0.0), seed=tc.optuna_seed
        )
        self.codec: _OptunaCodec | None = None
        if self.space:
            use_joint = getattr(tc, "cube_joint_tiles", False)
            joint = cube_joint_knobs(self.space, _cube_sites_for(tc)) if use_joint else None
            self.codec = _OptunaCodec(self.space, joint)
        self._init_study(optuna, tpe_sampler)
        self._init_ledger()
        self.pending = deque(self.ledger.pending())
        self.cond = threading.Condition()
        self.in_flight = 0
        self.optuna_asks = 0
        self.n_repeats = 0
        self.fatal: BaseException | None = None
        self.gs: GuidedSearch | None = None
        self._init_guided()
        self.repeats: deque = deque()
        self._init_refine()
        self.max_asks = _optuna_n_trials(tc, self.resolved.size)
        self.distributions = self.codec.distributions if self.codec is not None else {}
        self.devices = tc.devices

    def claim_job(self) -> _EvalJob | None:
        """Pool callback: claim the next job, or None when the search has nothing more to start."""
        with self.cond:
            while True:
                if self._stop_new_work():
                    return None
                done, job = self._claim_step()
                if done:
                    return job

    def run_job(self, job: _EvalJob, device_id: int) -> dict[str, Any]:
        """Pool callback: measure ``job`` on ``device_id``; errors become invalid results."""
        remaining = self.deadline - time.monotonic()
        timeout_s = _worker_timeout(self.tc, remaining)
        if job.timeout_s and remaining > 0:
            timeout_s = min(float(job.timeout_s), float(remaining))
        try:
            return _invoke_evaluator(self.ev, job.full_cfg, job.label, timeout_s, device_id)
        except Exception as exc:
            return _eval_error_result(job.full_cfg, job.label, exc)

    def on_result(self, job: _EvalJob, res: dict[str, Any], device_id: int) -> None:
        """Pool callback: fold a finished job's result into the search state."""
        with self.cond:
            try:
                self.in_flight = max(0, self.in_flight - 1)
                if job.source == "repeat":
                    self._on_repeat(job, res)
                else:
                    self._on_trial(job, res, device_id)
            finally:
                self.cond.notify_all()

    def run(self) -> dict[str, Any]:
        """Run the NPU pool to completion and return the result dict."""
        with self.cond:
            self._feed_guided()
        try:
            run_npu_pool(self.devices, claim_job=self.claim_job, run_job=self.run_job, on_result=self.on_result)
        except Exception as exc:
            self._log(f"study interrupted: {exc}\n")
            if self.fatal is None:
                self.fatal = exc
        if self.fatal is not None:
            raise self.fatal
        if not self.space and not self.acct.should_stop() and not self.state.should_stop():
            self._measure_without_space()
        return self._result()

    def _init_study(self, optuna: Any, tpe_sampler: Any) -> None:
        """Create the TPE sampler and the Optuna study."""
        tc = self.tc
        self.seed = tc.optuna_seed
        self.n_startup = max(int(tc.optuna_n_startup_trials), len(self.seeds))
        self.sampler, self.multivariate, self.constant_liar = _make_sampler(
            tpe_sampler, self.seed, self.n_startup, tc.optuna_multivariate
        )
        self.study = optuna.create_study(direction="minimize", sampler=self.sampler)

    def _init_ledger(self) -> None:
        """Open the ledger and budget account, then ingest resumed or reused points."""
        tc = self.tc
        self.ledger, self.checkpoint_source = _open_search_ledger(tc, self.resolved, self.seeds, method="optuna")
        self.acct = UniqueBudgetAccount(tc.budget, self.resolved.size + _extra_tile_slots(self.ledger, self.resolved))
        self.state = EarlyStopState(
            self.baseline_span,
            tc.early_stop_pct,
            tc.max_consecutive_non_improving,
            early_stop_enabled=tc.early_stop_enabled,
            patience_after_threshold=tc.patience_after_threshold,
        )
        self.trials: list[dict[str, Any]] = []
        if self.checkpoint_source == "resume":
            self.bundle = _bundle_from_ledger(self.ledger, self.resolved)
        else:
            self.bundle = load_reused_trials(tc, self.resolved)
            _mark_ledger_from_bundle(self.ledger, self.bundle, self.resolved)
        _log_reuse(self.log_path, self.bundle)
        reused_idx = _ingest_reused_points(
            self.bundle,
            acct=self.acct,
            cache=None,
            trials=self.trials,
            state=self.state,
            baseline_span=self.baseline_span,
            method="optuna",
            task=tc.task,
            seeds=self.seeds,
        )
        if self.bundle.points:
            _add_reused_optuna_trials(self.study, self.space, self.bundle, codec=self.codec)
        n_reused = len(reused_idx)
        self.sampler_mode = "tpe" if (tc.budget > self.n_startup or n_reused >= self.n_startup) else "random"
        self.startup_warning = optuna_startup_warning(tc.budget, self.n_startup, self.resolved)
        if self.startup_warning:
            self._log(f"WARNING: {self.startup_warning}\n")

    def _init_guided(self) -> None:
        """Create the guided search and replay the finished ledger rows into it."""
        if not (getattr(self.tc, "guided_search", False) and self.space):
            return
        self.gs = _make_guided_search(self.tc, self.spec, self.resolved, self.space, self.log_path)
        # Resume: every finished ledger row is something the guided search knows.
        for row in self.ledger.entries:
            if row.get("status") in (None, LEDGER_PENDING):
                continue
            span = row.get("device_span_us")
            self.gs.observe(
                row.get("config") or {},
                float(span) if (row.get("valid") and span is not None) else math.inf,
                status=row.get("status"),
            )

    def _init_refine(self) -> None:
        """Create the refiner and its counters when refinement is enabled."""
        tc = self.tc
        refine_share = float(getattr(tc, "refine_start", 0.0) or 0.0)
        self.refiner: _Refiner | None = None
        self.refine: dict[str, Any] = {"enabled": False}
        self.late_by_label: dict[str, dict[str, Any]] = {}
        if not (self.space and refine_share > 0):
            return
        gs = self.gs
        self.refiner = _Refiner(
            self.space,
            _cube_axes_for(tc, self.space),
            int(self.seed or 0),
            splits=_group_splits_for(tc, self.spec, self.resolved, self.space),
            late_fn=gs.late_moves if gs is not None else None,
            late_max=int(getattr(tc, "late_retry_max", 0) or 0),
        )
        self.refine = {
            "enabled": True,
            "start_share": refine_share,
            "start_valid": max(1, int(round(tc.budget * refine_share))),
            "started_at_valid": None,
            "proposed": 0,
            "rejected": 0,
            "duplicates": 0,
            "valid": 0,
            "improved": 0,
            "late": [],
        }

    def _log(self, text: str) -> None:
        """Append ``text`` to the search log file."""
        with open(self.log_path, "a") as lf:
            lf.write(text)

    def _record(
        self,
        res: dict[str, Any],
        cfg: dict[str, Any],
        idx_key: tuple,
        trial_no: int,
        label: str,
        device_id: int | None = None,
        seed_kind: str | None = None,
    ) -> float:
        """Account a finished measurement, log its trial line and return its span."""
        kind = seed_kind or (seed_kind_for(cfg, self.seeds) if self.seeds else "heuristic_tiles")
        rec = record_trial(
            self, res, method="optuna", seed_kind=kind, label=label, idx_key=idx_key, device_id=device_id
        )
        line = (
            f"trial {trial_no}: cfg={cfg} idx={list(idx_key)} "
            + trial_log_tail(self, res, rec, device_id, rec["seed_kind"])
        )
        echo(line)
        self._log(line + "\n")
        return res["device_span_us"]

    def _refine_on(self) -> bool:
        """Whether refinement replaces TPE now (logs its start once)."""
        refine = self.refine
        if self.refiner is None or self.acct.valid_measurements < refine["start_valid"]:
            return False
        if self.gs is not None and self.gs.active:
            return False
        if refine["started_at_valid"] is None:
            refine["started_at_valid"] = self.acct.valid_measurements
            self._log(
                f"refine: from {self.acct.valid_measurements} valid on, one- or "
                f"two-knob changes of the top {REFINE_TOP} replace TPE\n"
            )
        return True

    def _late_outcome(self, outcome: str, label: str | None = None) -> dict[str, Any] | None:
        """Record what became of the late move behind the refiner's last proposal."""
        move = self.refiner.last_late if self.refiner is not None else None
        if move is None:
            return None
        rec = {
            "coord": move.get("coord"),
            "change": move.get("change"),
            "why": move.get("why"),
            "guided_span": move.get("span"),
            "guided_ref": move.get("ref"),
            "label": label,
            "outcome": outcome,
        }
        self.refine["late"].append(rec)
        self._log(
            f"refine: late re-try ({move.get('why')}) {move.get('coord')} "
            f"{json.dumps(move.get('change'), default=str)[:160]} -> {label or outcome}\n"
        )
        return rec

    def _claim_refine_job(self) -> _EvalJob | None:
        """Claim the next refinement candidate, skipping duplicates and pre-check rejects."""
        for _attempt in range(REFINE_ATTEMPTS):
            cfg = self.refiner.propose(self.trials) if self.refiner is not None else None
            if cfg is None:
                return None
            job = self._refine_job_for(cfg)
            if job is not None:
                return job
        return None

    def _refine_job_for(self, cfg: dict[str, Any]) -> _EvalJob | None:
        """Turn one refiner proposal into a job, or None when it is skipped."""
        refine = self.refine
        full_cfg = _candidate_config(self.spec, self.resolved, cfg, self.tc)
        idx_key = _budget_key(self.resolved, full_cfg)
        if self.acct.is_cache_hit(idx_key):
            refine["duplicates"] += 1
            self._late_outcome("already measured")
            return None
        reasons = self.precheck.reasons(full_cfg, "refine")
        if reasons:
            refine["rejected"] += 1
            _observe_optuna(self.study, self.space, full_cfg, math.inf, codec=self.codec)
            self._late_outcome("pre-check: " + summarize_precheck(reasons)[:120])
            return None
        row = self.ledger.append_pending(kind="refine", config=full_cfg)
        if row.get("status") != LEDGER_PENDING:
            refine["duplicates"] += 1
            self._late_outcome("already measured")
            return None
        label = row.get("label") or _attempt_dir_label("optuna", row["id"])
        if not self.acct.record_request(idx_key):
            _finish_ledger_entry(
                self.ledger, int(row["id"]), None, label=label, error="already_evaluated", status=LEDGER_ERROR
            )
            refine["duplicates"] += 1
            self._late_outcome("already measured")
            return None
        refine["proposed"] += 1
        self.in_flight += 1
        job = _EvalJob(
            source="refine",
            cfg=full_cfg,
            full_cfg=full_cfg,
            label=label,
            idx_key=idx_key,
            ledger_id=int(row["id"]),
            kind="refine",
            trial=None,
            trial_no=int(row["id"]),
        )
        rec = self._late_outcome("measuring", label)
        if rec is not None:
            self.late_by_label[label] = rec
            if rec["why"] == "timeout":
                job.timeout_s = LATE_TIMEOUT_FACTOR * float(self.tc.worker_timeout_s)
        return job

    def _feed_guided(self) -> None:
        """Queue the next guided request once the warmup queue is empty.

        A ``repeat`` request re-measures an already measured setting outside
        the ledger, the budget and Optuna (the guided search's noise check).
        """
        gs = self.gs
        if gs is None or self.pending or self.repeats:
            return
        for _ in range(10000):
            req = gs.next_request(self.acct.valid_measurements)
            if req is None:
                return
            req_kind, cfg = req
            if req_kind == "repeat":
                self.n_repeats += 1
                self.repeats.append({"cfg": cfg, "label": f"repeat_{self.n_repeats:04d}"})
                return
            full_cfg = _candidate_config(self.spec, self.resolved, cfg, self.tc)
            row = self.ledger.append_pending(kind="guided", config=full_cfg)
            if row.get("status") == LEDGER_PENDING:
                self.pending.append(row)
                return
            span = row.get("device_span_us")
            gs.observe(
                cfg,
                float(span) if (row.get("valid") and span is not None) else math.inf,
                full_cfg=full_cfg,
                status=row.get("status"),
            )

    def _stop_new_work(self) -> bool:
        """Whether no further job may be claimed."""
        acct = self.acct
        if self.fatal is not None:
            return True
        if time.monotonic() >= self.deadline:
            return True
        if self.state.should_stop():
            return True
        if acct.full_space_exhausted or acct.request_cap_reached():
            return True
        if acct.budget_reached() and self.in_flight == 0:
            return True
        return bool(self.precheck.stalled and not self.pending)

    def _skip_seed(
        self, entry: dict[str, Any], cfg: dict[str, Any], full_cfg: dict[str, Any], kind: str, reasons: list
    ) -> None:
        """Mark a pre-check-rejected warmup seed skipped and tell the sampler and guided search."""
        label = entry.get("label") or _attempt_dir_label("optuna", entry.get("id", 0))
        self.precheck.skipped_seeds += 1
        msg = summarize_precheck(reasons)
        _finish_ledger_entry(self.ledger, int(entry["id"]), None, label=label, error=msg, status=LEDGER_SKIPPED)
        if self.space:
            _observe_optuna(self.study, self.space, full_cfg, math.inf, codec=self.codec)
        self._log(f"seed {label} kind={kind}: SKIPPED {msg}\n")
        if self.gs is not None and kind == "guided":
            self.gs.skip(cfg, msg)
            self._feed_guided()

    def _claim_warmup_job(self) -> _EvalJob | None:
        """Claim the next queued warmup/guided seed that passes the pre-check."""
        while self.pending:
            entry = self.pending.popleft()
            cfg = dict(entry.get("config") or {})
            idx_key = _budget_key(self.resolved, cfg)
            label = entry.get("label") or _attempt_dir_label("optuna", entry.get("id", 0))
            kind = str(entry.get("kind") or seed_kind_for(cfg, self.seeds))
            full_cfg = _candidate_config(self.spec, self.resolved, cfg, self.tc)
            reasons = self.precheck.reasons(full_cfg, kind)
            if reasons:
                self._skip_seed(entry, cfg, full_cfg, kind, reasons)
                continue
            if not self.acct.record_request(idx_key):
                _finish_ledger_entry(
                    self.ledger, int(entry["id"]), None, label=label, error="already_evaluated", status=LEDGER_ERROR
                )
                if self.gs is not None and kind == "guided":
                    self.gs.skip(cfg, "already evaluated")
                    self._feed_guided()
                continue
            self.in_flight += 1
            return _EvalJob(
                source="warmup",
                cfg=cfg,
                full_cfg=full_cfg,
                label=label,
                idx_key=idx_key,
                ledger_id=int(entry["id"]),
                kind=kind,
                trial_no=int(entry.get("id", 0)),
            )
        return None

    def _screen_sample(self, trial: Any, full_cfg: dict[str, Any]) -> tuple[bool, str | None]:
        """Pre-check a sampled candidate; returns ``(rejected, audit)``.

        A rejected candidate is never compiled. It gets no ledger row, no budget slot
        and no proposal slot.  ``audit`` is set when a reject is compiled anyway.
        """
        precheck = self.precheck
        reasons = precheck.reasons(full_cfg, "sampled")
        # The source check runs while the scheduler holds its condition lock.
        audit = summarize_precheck(reasons) if precheck.audit(reasons) else None
        if audit is not None:
            precheck.uncount(reasons)
            self._log(f"trial {trial.number}: AUDIT (compiled although {audit[:160]})\n")
        if reasons and audit is None:
            self.optuna_asks -= 1
            precheck.rejected_sampled += 1
            precheck.in_a_row += 1
            _tell_study(self.study, trial, math.inf)
            self._log(f"trial {trial.number}: SKIPPED {summarize_precheck(reasons, limit=160)}\n")
            return True, None
        return False, audit

    def _claim_optuna_job(self) -> _EvalJob | None:
        """Ask Optuna for a candidate and claim it, or settle it without a measurement."""
        if not self.space:
            return None
        if self.optuna_asks >= self.max_asks:
            return None
        trial = self.study.ask(self.distributions)
        self.optuna_asks += 1
        cfg = self.codec.to_cfg(trial.params)
        full_cfg = _candidate_config(self.spec, self.resolved, cfg, self.tc)
        rejected, audit = self._screen_sample(trial, full_cfg)
        if rejected:
            return None
        self.precheck.in_a_row = 0
        idx_key = _budget_key(self.resolved, full_cfg)
        row = self.ledger.append_pending(kind="sampled", config=full_cfg)
        if row.get("status") != LEDGER_PENDING:
            span = row.get("device_span_us")
            _tell_study(self.study, trial, float(span) if span is not None else math.inf)
            return None
        if not self.acct.record_request(idx_key):
            self._settle_cache_hit(trial, row, cfg, idx_key)
            return None
        label = row.get("label") or _attempt_dir_label("optuna", row["id"])
        self.in_flight += 1
        return _EvalJob(
            source="optuna",
            cfg=full_cfg,
            full_cfg=full_cfg,
            label=label,
            idx_key=idx_key,
            ledger_id=int(row["id"]),
            kind="sampled",
            trial=trial,
            trial_no=int(trial.number),
            audit=audit,
        )

    def _settle_cache_hit(self, trial: Any, row: dict[str, Any], cfg: dict[str, Any], idx_key: tuple) -> None:
        """Close the ledger row of an already measured candidate and tell Optuna its span."""
        cached_span = _cached_span_for(self.trials, idx_key)
        _finish_ledger_entry(
            self.ledger, int(row["id"]), None, label=row.get("label"), error="already_evaluated", status=LEDGER_ERROR
        )
        self._log(f"trial {trial.number}: cfg={cfg} CACHE_HIT span={cached_span}\n")
        _tell_study(self.study, trial, cached_span if math.isfinite(cached_span) else math.inf)

    def _repeat_job(self) -> _EvalJob:
        """Claim the next queued guided noise re-measurement."""
        queued = self.repeats.popleft()
        self.in_flight += 1
        return _EvalJob(
            source="repeat",
            cfg=queued["cfg"],
            full_cfg=_candidate_config(self.spec, self.resolved, queued["cfg"], self.tc),
            label=queued["label"],
            idx_key=(),
            ledger_id=-1,
            kind="repeat",
        )

    def _gate(self, blocked: bool) -> tuple[bool, None] | None:
        """None when not ``blocked``; else ``(True, None)`` when idle, ``(False, None)`` after waiting a second."""
        if not blocked:
            return None
        if self.in_flight == 0:
            return True, None
        self.cond.wait(timeout=1.0)
        return False, None

    def _pending_step(self) -> tuple[bool, _EvalJob | None]:
        """Claim step while warmup seeds are queued."""
        gate = self._gate(_budget_slots_full(self.acct, self.in_flight))
        if gate is not None:
            return gate
        job = self._claim_warmup_job()
        return (True, job) if job is not None else (False, None)

    def _sample_step(self) -> tuple[bool, _EvalJob | None]:
        """Claim step that refines or asks Optuna once the warmup is done."""
        if self._refine_on():
            job = self._claim_refine_job()
            if job is not None:
                return True, job
        gate = self._gate(self.optuna_asks >= self.max_asks)
        if gate is not None:
            return gate
        try:
            job = self._claim_optuna_job()
        except Exception as exc:
            self.fatal = exc
            self.cond.notify_all()
            return True, None
        # A cache-hit / already-done ask: go round again.
        return (True, job) if job is not None else (False, None)

    def _claim_step(self) -> tuple[bool, _EvalJob | None]:
        """One pass of the claim loop: ``(True, job)`` to return it, ``(False, None)`` to go round again."""
        if self.repeats:
            return True, self._repeat_job()
        if self.pending:
            return self._pending_step()
        if not self.space:
            return True, None
        gate = self._gate(_budget_slots_full(self.acct, self.in_flight))
        if gate is not None:
            return gate
        return self._sample_step()

    def _on_repeat(self, job: _EvalJob, res: dict[str, Any]) -> None:
        """Log a noise re-measurement and hand its span to the guided search."""
        rs = res.get("device_span_us") if res.get("valid") else math.inf
        rs = float(rs) if rs is not None else math.inf
        self._log(f"repeat {job.label}: span={rs:.2f} status={res.get('status') or classify_attempt(res)}\n")
        if self.gs is not None:
            self.gs.observe_repeat(job.cfg, rs)
            self._feed_guided()

    def _note_refine(self, job: _EvalJob, res: dict[str, Any], span: float, status: str, best_before: float) -> None:
        """Count a refinement result and complete its late-move record."""
        refine = self.refine
        if not (job.kind == "refine" and refine.get("enabled")):
            return
        if res.get("valid"):
            refine["valid"] += 1
            if span < best_before:
                refine["improved"] += 1
        late = self.late_by_label.get(job.label)
        if late is not None:
            late["outcome"] = status
            late["span"] = span if res.get("valid") else None
            late["new_best"] = bool(res.get("valid") and span < best_before)
            late["timeout_s"] = job.timeout_s

    def _on_trial(self, job: _EvalJob, res: dict[str, Any], device_id: int) -> None:
        """Record a finished trial and feed Optuna, the pre-check and the guided search."""
        best_before = self.state.best
        span = self._record(
            res,
            job.cfg,
            job.idx_key,
            job.trial_no,
            job.label,
            device_id=device_id,
            seed_kind=job.kind if job.kind in ("guided", "refine") else None,
        )
        status = self.trials[-1]["status"] if self.trials else classify_attempt(res)
        self._note_refine(job, res, span, status, best_before)
        _finish_ledger_entry(self.ledger, int(job.ledger_id), res, label=job.label)
        if job.trial is not None:
            _tell_study(self.study, job.trial, span)
        elif self.space:
            _observe_optuna(self.study, self.space, job.full_cfg, span, codec=self.codec)
        if job.audit is not None:
            self.precheck.record_audit(job.label, job.audit, res)
        if self.gs is not None:
            self.gs.observe(job.cfg, span if res.get("valid") else math.inf, full_cfg=job.full_cfg, status=status)
            self._feed_guided()
        kind = job.kind or seed_kind_for(job.full_cfg, self.seeds)
        # Only an invalid baseline seed is fatal. A heuristic tile seed is a
        # proposal like any other candidate: when it does not compile, times
        # out or OOMs it is recorded as invalid and the search continues.
        if kind == "baseline" and not res.get("valid"):
            self.fatal = RuntimeError(
                f"baseline search seed failed for {self.tc.task}: {res.get('error') or 'invalid measurement'}"
            )

    def _measure_without_space(self) -> None:
        """Measure the single heuristic candidate of a task that has no search space."""
        tc = self.tc
        cfg: dict[str, Any] = {}
        idx_key: tuple = _budget_key(self.resolved, cfg)
        row = self.ledger.append_pending(kind="baseline", config=cfg)
        if row.get("status") == LEDGER_PENDING and self.acct.record_request(idx_key):
            remaining = self.deadline - time.monotonic()
            res = _invoke_evaluator(
                self.ev,
                _candidate_config(self.spec, self.resolved, cfg, tc),
                "optuna_heuristic",
                _worker_timeout(tc, remaining),
                tc.device_id,
            )
            self._record(res, cfg, idx_key, 0, "optuna_heuristic", device_id=tc.device_id)
            _finish_ledger_entry(self.ledger, int(row["id"]), res, label="optuna_heuristic")

    def _result(self) -> dict[str, Any]:
        """Build the result dict of the finished search."""
        tc = self.tc
        valid = [t for t in self.trials if t["valid"] and math.isfinite(t["device_span_us"])]
        best = min(valid, key=lambda t: t["device_span_us"]) if valid else None
        refiner = self.refiner
        result = {
            "method": "optuna",
            "sampler": "TPESampler" if self.sampler_mode == "tpe" else "random",
            "sampler_mode": self.sampler_mode,
            "seed": self.seed,
            "n_startup_trials": self.n_startup,
            "multivariate": self.multivariate,
            "constant_liar": self.constant_liar,
            "device_ids": list(tc.devices),
            "n_jobs": len(tc.devices),
            "evaluation_budget": tc.budget,
            "budget": tc.budget,
            **account_fields(self.acct, None),
            **stop_and_budget_fields(tc, self.state, self.acct, self.baseline_span),
            "optuna_startup_warning": self.startup_warning,
            "checkpoint": str(self.ledger.path),
            "checkpoint_source": self.checkpoint_source,
            "precheck": self.precheck.to_dict(),
            "failure_handling": _failure_handling(tc),
            "guided_search": self.gs.summary() if self.gs is not None else None,
            "refine": (
                {**self.refine, "split_proposed": refiner.split_proposed, "late_proposed": refiner.late_proposed}
                if refiner is not None
                else self.refine
            ),
            **(self.codec.summary() if self.codec is not None else {}),
            "best": _best_dict(best),
            "trials": _strip(self.trials),
            **_space_provenance(self.spec, self.resolved, self.seeds, tc=tc),
            **_reuse_stats(self.bundle),
        }
        if self.precheck.stalled and not result.get("early_stop_reason"):
            result["early_stop_reason"] = "precheck_stalled"
        result.update(perf_analyzer_meas.measurement_provenance())
        return result


def _failure_handling(tc: "TuneConfig") -> dict[str, Any]:
    """The opt-in failure-handling flags this run used (for the result JSON)."""
    return {
        "oom_precheck": bool(getattr(tc, "oom_precheck", False)),
        "oom_audit_rate": float(getattr(tc, "oom_audit_rate", 0.0)),
        "accept_late_metrics": bool(getattr(tc, "accept_late_metrics", False)),
        "kill_after_metrics_s": float(getattr(tc, "kill_after_metrics_s", -1.0)),
        "cube_joint_tiles": bool(getattr(tc, "cube_joint_tiles", False)),
        "finalist_top_k": int(getattr(tc, "finalist_top_k", 0) or 0),
        "finalist_remeasures": int(getattr(tc, "finalist_remeasures", 2)),
        "guided_search": bool(getattr(tc, "guided_search", False)),
        "guided_share": float(getattr(tc, "guided_share", 0.7)),
        "guided_noise_repeats": int(getattr(tc, "guided_noise_repeats", 0) or 0),
        "guided_max_sweeps": int(getattr(tc, "guided_max_sweeps", 2) or 2),
        "refine_start": float(getattr(tc, "refine_start", 0.0) or 0.0),
        "delivery_test": bool(getattr(tc, "delivery_test", False)),
        "late_retry_max": int(getattr(tc, "late_retry_max", 0) or 0),
        "finalist_noisy_extra": int(getattr(tc, "finalist_noisy_extra", 0) or 0),
        "delivery_fallbacks": int(getattr(tc, "delivery_fallbacks", 0) or 0),
        "joint_tile_pairs": int(getattr(tc, "joint_tile_pairs", 0) or 0),
    }


def _span_of_key(trial: dict[str, Any], idx_key: tuple[int, ...]) -> float | None:
    """The span of ``trial`` when it measured the candidate ``idx_key``, else None."""
    tkey = trial.get("candidate_multidim_index") or trial.get("search_space_index")
    if tkey is None:
        return None
    try:
        if tuple(tkey) == idx_key:
            return float(trial.get("device_span_us", math.inf))
    except (TypeError, ValueError):
        return None
    return None


def _cached_span_for(trials: list[dict[str, Any]], idx_key: tuple[int, ...]) -> float:
    """The span of the latest trial that measured ``idx_key`` (inf when none did)."""
    for t in reversed(trials):
        span = _span_of_key(t, idx_key)
        if span is not None:
            return span
    return math.inf
