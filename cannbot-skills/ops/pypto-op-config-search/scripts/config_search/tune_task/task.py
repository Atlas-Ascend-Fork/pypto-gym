# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``run_task``: one full search of a task, then best impl and report."""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path
from typing import Any
from ..console_out import echo
from ..promotion import pick_best_config as _pick_best_config
from .console.tee import _console_log_path, _tee_console
from .settings.tune_config import TuneConfig
from .util import _dump_json, _impl_src_for
from .patching.patch import patch_impl_source
from .space.prechecks import _candidate_config
from .space.resolved import _get_resolved_space
from .bookkeeping import _worker_timeout
from .search.jobs import (
    Evaluator,
    MeasurementFn,
    WorkerFn,
    _device_label,
    _invoke_evaluator,
    _resolve_evaluator,
)
from .search.optuna.driver import run_optuna
from ..search_space import ResolvedSpace
from .search.finalist import DeliveryTestFn, _delivery_test_candidate, _remeasure_finalists


def _save_best_impl(tc: TuneConfig, best_cfg: dict | None, out_dir: Path) -> None:
    """Write ``best_impl.py``: the impl patched with ``best_cfg`` (the impl itself for the baseline)."""
    spec = tc.spec
    target = out_dir / "best_impl.py"
    if best_cfg is None or best_cfg == spec.baseline_config:
        shutil.copyfile(tc.generated_impl_path, target)
        return
    src = tc.generated_impl_path.read_text(encoding="utf-8")
    target.write_text(patch_impl_source(src, best_cfg, spec), encoding="utf-8")


def run_task(
    tc: TuneConfig,
    *,
    evaluator: Evaluator | None = None,
    worker_fn: WorkerFn | None = None,
    measurement_fn: MeasurementFn | None = None,
    delivery_test_fn: DeliveryTestFn | None = None,
) -> dict[str, Any]:
    """Run one task for the selected methods, then best impl + report."""
    out_dir = tc.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with _tee_console(_console_log_path(tc)):
        return _run_task(
            tc,
            evaluator=evaluator,
            worker_fn=worker_fn,
            measurement_fn=measurement_fn,
            delivery_test_fn=delivery_test_fn,
        )


def _prepare_dirs(tc: TuneConfig) -> None:
    """Create the output and work directories."""
    tc.out_dir.mkdir(parents=True, exist_ok=True)
    tc.workdir_root.mkdir(parents=True, exist_ok=True)


def _truncate_logs(tc: TuneConfig) -> None:
    """Empty the search log unless earlier results are reused."""
    append_logs = bool(getattr(tc, "reuse", True))
    log = tc.out_dir / "optuna.log"
    if not (append_logs and log.is_file()):
        log.write_text("", encoding="utf-8")


def _warn_unfaithful_baseline(tc: TuneConfig, resolved: ResolvedSpace) -> None:
    """Warn when the patched baseline config does not reproduce the impl program."""
    from ..validation import baseline_patch_is_faithful

    spec = tc.spec
    impl_src = _impl_src_for(tc)
    if impl_src is None or not resolved.knobs:
        return
    faithful, detail = baseline_patch_is_faithful(impl_src, {**spec.baseline_config, **resolved.baseline_config}, spec)
    if not faithful:
        echo(
            f"[{tc.task}] WARNING: the patched baseline config does not "
            f"reproduce the impl program; the 'baseline' seed will differ "
            f"from the measured baseline:\n{detail}"
        )


def _measure_baseline(tc: TuneConfig, ev: Evaluator, resolved: ResolvedSpace) -> float:
    """Measure the generated baseline; refuses (raises) when it is invalid."""
    echo(f"[{tc.task}] measuring generated baseline...")
    baseline = _invoke_evaluator(
        ev,
        _candidate_config(tc.spec, resolved, {}),
        "baseline_generated",
        _worker_timeout(tc, tc.method_timeout_s),
        tc.device_id,
        original_source=True,
    )
    baseline_span = baseline["device_span_us"]
    echo(f"[{tc.task}] baseline span={baseline_span:.2f}us valid={baseline['valid']}")
    if not math.isfinite(baseline_span):
        raise RuntimeError(f"[{tc.task}] baseline measurement is invalid; refusing to search")
    return baseline_span


def _search_optuna(tc: TuneConfig, baseline_span: float, **fns: Any) -> dict[str, Any]:
    """Run the Optuna search, store its result JSON and report its outcome."""
    echo(f"[{tc.task}] running Optuna (budget {tc.budget})...")
    optuna_deadline = time.monotonic() + tc.method_timeout_s
    optuna_r = run_optuna(
        tc,
        baseline_span,
        optuna_deadline,
        tc.out_dir / "optuna.log",
        evaluator=fns["evaluator"],
        worker_fn=fns["worker_fn"],
        measurement_fn=fns["measurement_fn"],
    )
    _dump_json(optuna_r, tc.out_dir / "optuna_result.json")
    ob = optuna_r.get("best")
    echo(
        f"[{tc.task}] optuna done: {optuna_r['candidates_evaluated']} candidates, "
        f"best={ob['device_span_us'] if ob else None}us, "
        f"stopped={optuna_r['early_stop_reason']}"
    )
    return optuna_r


def _delivery_test_runner(
    tc: TuneConfig,
    delivery_test_fn: DeliveryTestFn | None,
    injected: bool,
) -> DeliveryTestFn | None:
    """The delivery-test callable for the finalists, or None when the test is off.

    ``injected`` is true when CPU tests inject evaluators: then only an explicit
    ``delivery_test_fn`` runs (the real NPU path alone builds the test runner).
    """
    if not getattr(tc, "delivery_test", False):
        return None
    if delivery_test_fn is not None:
        return delivery_test_fn
    if injected:
        return None

    def dt_fn(cfg: dict[str, Any], label: str, patch: bool) -> dict[str, Any]:
        """Run the op's own test on one finalist."""
        return _delivery_test_candidate(tc, cfg, label, patch)

    return dt_fn


def _deliver_finalists(
    tc: TuneConfig,
    ev: Evaluator,
    resolved: ResolvedSpace,
    optuna_r: dict[str, Any],
    baseline_span: float,
    dt_fn: DeliveryTestFn | None,
) -> dict[str, Any]:
    """Re-measure the finalists, log the delivery tests; returns the finalist record."""
    fin = _remeasure_finalists(tc, ev, resolved, optuna_r, baseline_span, delivery_test_fn=dt_fn)
    optuna_r["finalist"] = fin
    _dump_json(optuna_r, tc.out_dir / "optuna_result.json")
    for chk in fin.get("delivery_tests") or []:
        echo(
            f"[{tc.task}] delivery test {chk.get('label')}: "
            f"{'PASS' if chk.get('passed') else 'FAIL' if chk.get('passed') is False else 'not run'}"
            f" ({chk.get('wall_s')}s{'; ' + str(chk.get('error')) if chk.get('error') else ''})"
        )
    return fin


def _announce(tc: TuneConfig, resolved: ResolvedSpace) -> None:
    """Print the one-line summary of the run and check that the impl file exists."""
    echo(
        f"[{tc.task}] devices {_device_label(tc)} (n_jobs={len(tc.devices)}), "
        f"budget {tc.budget} unique valid "
        f"measurements, "
        f"space_size={resolved.size} shape={resolved.shape} "
        f"impl={tc.spec.impl_path}"
    )
    impl_path = tc.generated_impl_path
    if not impl_path.is_file():
        raise FileNotFoundError(f"impl not found: {impl_path}")


_DELIVERY_NOTES = {
    "unverified": "the delivery test could not judge; the pick is NOT verified",
    "blocked": "a finalist failed the delivery test and the original did not pass either; "
    "nothing could be verified, the original is kept",
    "original": "the original is kept",
}


def _finalist_config(
    tc: TuneConfig,
    ev: Evaluator,
    resolved: ResolvedSpace,
    optuna_r: dict[str, Any],
    delivery: tuple[float, DeliveryTestFn | None, bool],
) -> dict[str, Any] | None:
    """Re-measure the finalists; returns the config to deliver, or None to keep the search's pick.

    ``delivery`` is ``(baseline_span, delivery_test_fn, injected)``.
    """
    baseline_span, delivery_test_fn, injected = delivery
    dt_fn = _delivery_test_runner(tc, delivery_test_fn, injected)
    fin = _deliver_finalists(tc, ev, resolved, optuna_r, baseline_span, dt_fn)
    if not fin.get("delivered_label"):
        return None
    note = _DELIVERY_NOTES.get(str(fin.get("delivery_status")))
    echo(
        f"[{tc.task}] finalist re-measure: delivering "
        f"{fin['delivered_label']} (median {fin['delivered_median_us']:.2f}us)"
        f"{'; ' + note if note else ''}"
    )
    return tc.spec.baseline_config if fin["delivered_label"] == "original" else fin["delivered_config"]


def _run_task(
    tc: TuneConfig,
    *,
    evaluator: Evaluator | None = None,
    worker_fn: WorkerFn | None = None,
    measurement_fn: MeasurementFn | None = None,
    delivery_test_fn: DeliveryTestFn | None = None,
) -> dict[str, Any]:
    """Search one task, deliver the best config and write the report."""
    from .. import report

    spec = tc.spec
    out_dir = tc.out_dir
    _prepare_dirs(tc)
    resolved = _get_resolved_space(spec, impl_src=_impl_src_for(tc), tc=tc)
    _truncate_logs(tc)
    ev = _resolve_evaluator(evaluator, tc, worker_fn=worker_fn, measurement_fn=measurement_fn)
    _announce(tc, resolved)
    _warn_unfaithful_baseline(tc, resolved)
    baseline_span = _measure_baseline(tc, ev, resolved)

    fns = {"evaluator": evaluator, "worker_fn": worker_fn, "measurement_fn": measurement_fn}
    optuna_r = _search_optuna(tc, baseline_span, **fns)
    best_cfg = _pick_best_config(optuna_r, baseline_span=baseline_span, baseline_config=spec.baseline_config)
    if int(getattr(tc, "finalist_top_k", 0) or 0) > 0:
        injected = evaluator is not None or worker_fn is not None or measurement_fn is not None
        delivered = _finalist_config(tc, ev, resolved, optuna_r, (baseline_span, delivery_test_fn, injected))
        if delivered is not None:
            best_cfg = delivered
    _save_best_impl(tc, best_cfg, out_dir)

    report.write_task_report(tc, optuna_r, baseline_span, out_dir)
    echo(f"[{tc.task}] DONE. Report: {out_dir / 'CONFIG_SEARCH_REPORT.md'}")

    return {
        "task": tc.task,
        "baseline_span_us": baseline_span,
        "optuna": optuna_r,
        "best_config": best_cfg,
    }
