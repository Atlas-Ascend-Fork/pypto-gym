#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CLI for config-level PyPTO kernel search.

Subcommands:
  check           Validate an impl/golden/test triple (CPU-only).
  tune            Patch template -> guided search + Optuna -> best impl + report.
  inspect-space   Print the resolved search space (offline by default).
  validate-space  Validate the resolved search space (offline by default; exits nonzero if invalid).

Run via:  python scripts/config_search.py <subcommand> --impl ... --golden ... --test ...
Long ``tune``: scripts/launch_tune.sh (setsid). Do not nohup tune under an agent Shell.
"""

from __future__ import annotations

import argparse
import json as _json
import os
import py_compile
import tempfile

from config_search import fast_measure
from config_search.console_out import echo
from config_search.heuristic_tiles import heuristic_tile_config, heuristic_tiles_active, merge_heuristic_tiles
from config_search.hw_profile import HardwareQueryError
from config_search.kernel import PATCH_SITES, TripleError, load_kernel
from config_search.ledger import LedgerError
from config_search.npu_pool import parse_device_ids
from config_search.quiet_compile import ENV_FLAG as QUIET_COMPILE_ENV
from config_search.search_space import (
    ALL_PATCH_SITES,
    KNOWN_KNOBS,
    OPTION_LEVEL_FULL,
    build_search_seeds,
    optuna_startup_warning,
    parse_option_level,
    validate_space,
)
from config_search.tune_task import TuneConfig, run_task
from config_search.tune_task.patching.materialize import materialize_implicit_options
from config_search.tune_task.space.resolved import _get_resolved_space
from config_search.tune_task.worker.templates import _measure_text, _program_text
from config_search.validation import baseline_patch_is_faithful


def _add_triple_args(p: argparse.ArgumentParser, *, require_output: bool) -> None:
    """Add the --impl/--golden/--test options (and --output-dir when ``require_output``)."""
    p.add_argument("--impl", required=True, help="path to <NAME>_impl.py")
    p.add_argument("--golden", required=True, help="path to <NAME>_golden.py")
    p.add_argument("--test", required=True, help="path to test_<NAME>.py")
    if require_output:
        p.add_argument(
            "--output-dir",
            required=True,
            help="directory for candidates, best_impl.py, and the report " "(inside or outside the repo)",
        )


def _add_space_args(p: argparse.ArgumentParser) -> None:
    # Retained for checkpoint/API compatibility; normal CLI always uses config-search.
    """Add the search-space options shared by tune, inspect-space and validate-space."""
    p.add_argument(
        "--device-id",
        type=_parse_device_id_arg,
        default=None,
        help="comma-separated NPU ids. Space commands query these devices for exact warmup seeds. "
        "Tune uses PYPTO_OP_CONFIG_SEARCH_DEVICE_IDS or TILE_FWK_DEVICE_ID, default 4. One worker "
        "per id. Optuna uses ask/tell (warmup queue first).",
    )
    p.add_argument("--option-level", type=parse_option_level, default=OPTION_LEVEL_FULL, help=argparse.SUPPRESS)
    p.add_argument(
        "--enable-site",
        action="append",
        dest="enable_sites",
        choices=list(PATCH_SITES),
        default=None,
        help="enable a discovered patch site " "(repeatable).",
    )
    p.add_argument(
        "--disable-site",
        action="append",
        dest="disable_sites",
        choices=list(PATCH_SITES),
        default=None,
        help="drop a site from this run (repeatable).",
    )
    p.add_argument(
        "--materialize-vec",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="insert set_vec_tile_shapes after reshape/view/squeeze/unsqueeze "
        "(default on). --no-materialize-vec keeps only the impl's own "
        "setters and still searches those.",
    )
    p.add_argument(
        "--resolve-identifiers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="rewrite NAME=16 identifiers in tile calls (default on). " "--no-resolve-identifiers pins those axes.",
    )
    p.add_argument(
        "--heuristic-tiles",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="center Cube/Vector tiles on SetHeuristicTileShapes (Python port) "
        "and search ±1 power-of-two neighbors (default off: the full "
        "tile grid is searched).",
    )


def _parse_device_id_arg(text: str) -> tuple[int, ...]:
    """Parse a comma-separated NPU id list for argparse; report a bad list as an argument error."""
    try:
        return parse_device_ids(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _add_budget_args(p: argparse.ArgumentParser) -> None:
    """Add the budget, early-stop and timeout options."""
    p.add_argument(
        "--budget",
        type=int,
        default=None,
        help="max unique valid NPU measurements " "(env PYPTO_OP_CONFIG_SEARCH_BUDGET; default 200).",
    )
    p.add_argument(
        "--early-stop-pct",
        type=float,
        default=None,
        help="OPT-IN early-stop improvement threshold %% "
        "(env PYPTO_OP_CONFIG_SEARCH_EARLY_STOP_PCT; default 0.0 = "
        "no acceleration-percentage requirement; the search spends "
        "the full budget). Pass e.g. 8.0 to stop early after >= 8%% "
        "improvement plus patience.",
    )
    p.add_argument(
        "--max-consecutive-non-improving",
        type=int,
        default=None,
        help="consecutive non-improving candidates before stop "
        "(env PYPTO_OP_CONFIG_SEARCH_MAX_NON_IMPROVING; default 0 = "
        "disabled; only threshold+patience apply).",
    )
    p.add_argument(
        "--method-timeout-s",
        type=float,
        default=None,
        help="time limit of the search, seconds "
        "(env PYPTO_OP_CONFIG_SEARCH_METHOD_TIMEOUT_S; default 86400 = 24 h).",
    )
    p.add_argument(
        "--worker-timeout-s",
        type=float,
        default=None,
        help="hard timeout per candidate compile+run, seconds "
        "(env PYPTO_OP_CONFIG_SEARCH_WORKER_TIMEOUT_S; default 300). "
        "Does not kill the Optuna process.",
    )


def _add_precheck_args(p: argparse.ArgumentParser) -> None:
    """Add the pre-compile check switch and the unroll-product limit."""
    p.add_argument(
        "--no-precheck",
        action="store_true",
        default=False,
        help="compile every proposed candidate, even ones that break "
        "a known compiler rule (env PYPTO_OP_CONFIG_SEARCH_NO_PRECHECK). "
        "By default such candidates are skipped before compiling: "
        "Cube L0 <= L1 and L1 %% L0 == 0, kL0/nL0 multiple of 16, "
        "split-K only on FP32/INT32 matmul outputs, nested unroll "
        "budget (--max-unroll-product).",
    )
    p.add_argument(
        "--max-unroll-product",
        type=int,
        default=None,
        help="largest product, over all pypto.loop calls, of each "
        "loop's largest unroll_list factor; deeper candidates are "
        "skipped (env PYPTO_OP_CONFIG_SEARCH_MAX_UNROLL_PRODUCT; "
        "default 256; 0 = no limit). The kernel's own unrolling is "
        "always allowed.",
    )


def _add_oom_args(p: argparse.ArgumentParser) -> None:
    """Add the on-chip-memory pre-check and late-metrics options."""
    p.add_argument(
        "--oom-precheck",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also skip candidates whose patched source overflows UB, "
        "L0A, L0B or L0C, or breaks the dtype-aware Cube alignment "
        "rule, computed statically before compiling "
        "(env PYPTO_OP_CONFIG_SEARCH_OOM_PRECHECK=1; default on).",
    )
    p.add_argument(
        "--oom-audit-rate",
        type=float,
        default=None,
        help="share of on-chip-memory rejects compiled anyway to confirm "
        "the rule; outcomes go to optuna_result.json precheck.audits "
        "(env PYPTO_OP_CONFIG_SEARCH_OOM_AUDIT_RATE; default 0.05).",
    )
    p.add_argument(
        "--accept-late-metrics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="keep the measurement of a worker killed at the timeout after "
        "it wrote a valid metrics.json "
        "(env PYPTO_OP_CONFIG_SEARCH_ACCEPT_LATE_METRICS=1; default on).",
    )
    p.add_argument(
        "--kill-after-metrics-s",
        type=float,
        default=None,
        help="kill the worker this many seconds after it wrote "
        "metrics.json instead of waiting for its teardown "
        "(env PYPTO_OP_CONFIG_SEARCH_KILL_AFTER_METRICS_S; "
        "default 2; -1 = wait for exit).",
    )


def _add_finalist_args(p: argparse.ArgumentParser) -> None:
    """Add the finalist remeasurement options."""
    p.add_argument(
        "--finalist-top-k",
        type=int,
        default=None,
        help="after the search, re-measure this many top candidates and the "
        "original kernel and deliver the lowest median "
        "(env PYPTO_OP_CONFIG_SEARCH_FINALIST_TOP_K; default 3; 0 = off).",
    )
    p.add_argument(
        "--finalist-remeasures",
        type=int,
        default=None,
        help="extra measurements per finalist (env " "PYPTO_OP_CONFIG_SEARCH_FINALIST_REMEASURES; default 2).",
    )


def _add_guided_search_args(p: argparse.ArgumentParser) -> None:
    """Add the guided-search and refinement-start options."""
    p.add_argument(
        "--guided-search",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="before TPE, move one coordinate at a time from the best "
        "candidate (unroll, scope, nbuffer, Vector groups, "
        "Cube pairs, ...) and keep what helps (env "
        "PYPTO_OP_CONFIG_SEARCH_GUIDED_SEARCH=1; default on).",
    )
    p.add_argument(
        "--guided-noise-repeats",
        type=int,
        default=None,
        help="extra measurements of the baseline that estimate the kernel's noise; "
        "small gains on noisy kernels are then confirmed by one more measurement "
        "(env PYPTO_OP_CONFIG_SEARCH_GUIDED_NOISE_REPEATS; default 2).",
    )
    p.add_argument(
        "--guided-share",
        type=float,
        default=None,
        help="the guided search stops at this share of --budget (valid "
        "measurements); TPE spends the rest (env "
        "PYPTO_OP_CONFIG_SEARCH_GUIDED_SHARE; default 0.8).",
    )
    p.add_argument(
        "--guided-max-sweeps",
        type=int,
        default=None,
        help="full passes over the guided coordinates before TPE takes over "
        "(env PYPTO_OP_CONFIG_SEARCH_GUIDED_MAX_SWEEPS; default 1).",
    )
    p.add_argument(
        "--refine-start",
        type=float,
        default=None,
        help="from this share of --budget (valid measurements) on, propose one- "
        "or two-knob changes of the three best candidates instead of TPE "
        "samples (env PYPTO_OP_CONFIG_SEARCH_REFINE_START; "
        "default 0.85; 0 = off).",
    )


def _add_delivery_args(p: argparse.ArgumentParser) -> None:
    """Add the delivery-test and late-retry options."""
    p.add_argument(
        "--delivery-test",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="before delivering, run the op's own test file (golden first, every "
        "test case) on the finalist about to be delivered; a finalist that fails "
        "is never delivered and the next one is tested (env PYPTO_OP_CONFIG_SEARCH_DELIVERY_TEST=1; "
        "default on; needs --finalist-top-k).",
    )
    p.add_argument(
        "--late-retry-max",
        type=int,
        default=None,
        help="the refinement first re-applies up to N guided tile moves that "
        "were rejected as near misses (within 5%%) or timed out to the best "
        "candidate; a timed-out one gets twice the worker timeout (env "
        "PYPTO_OP_CONFIG_SEARCH_LATE_RETRY_MAX; default 6; needs --refine-start and the guided search).",
    )
    p.add_argument(
        "--finalist-noisy-extra",
        type=int,
        default=None,
        help="more finalist re-measure rounds when a finalist's samples vary by 5%% "
        "or more (env PYPTO_OP_CONFIG_SEARCH_FINALIST_NOISY_EXTRA; default 2).",
    )
    p.add_argument(
        "--delivery-fallbacks",
        type=int,
        default=None,
        help="when every finalist fails the delivery test and the original passes, try up to N further "
        "candidates three or more knobs away (env PYPTO_OP_CONFIG_SEARCH_DELIVERY_FALLBACKS; default 4).",
    )
    p.add_argument(
        "--joint-tile-pairs",
        type=int,
        default=None,
        help="the guided search also steps pairs of *_TILE constants together (both "
        "up, both down, one up and one down), at most N pairs in source order "
        "(env PYPTO_OP_CONFIG_SEARCH_JOINT_TILE_PAIRS; default 3; needs the guided search).",
    )
    p.add_argument(
        "--cube-joint-tiles",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="sample each Cube axis as one (L0, L1) choice over the pairs "
        "the compiler accepts instead of L0 and L1 independently "
        "(env PYPTO_OP_CONFIG_SEARCH_CUBE_JOINT_TILES=1; default off).",
    )


def _add_method_args(p: argparse.ArgumentParser) -> None:
    """Add the early-stop switch, measurement and cost options."""
    p.add_argument(
        "--no-early-stop",
        action="store_true",
        default=False,
        help="disable both early-stop triggers; always run the full --budget.",
    )
    p.add_argument(
        "--patience-after-threshold",
        type=int,
        default=None,
        help="additional candidates after threshold met (default 3).",
    )
    p.add_argument(
        "--measurement-backend",
        default=None,
        help="measurement backend (env PYPTO_OP_CONFIG_SEARCH_MEASUREMENT_BACKEND; "
        "default 'perf-analyzer'). Only 'perf-analyzer' supported.",
    )
    p.add_argument(
        "--measurement-skill",
        default=None,
        help="measurement skill (env PYPTO_OP_CONFIG_SEARCH_MEASUREMENT_SKILL; "
        "default 'perf-analyzer'). Only 'perf-analyzer' supported.",
    )
    p.add_argument(
        "--npu-cost-usd-per-s",
        type=float,
        default=None,
        help="NPU-hour cost rate (USD/s) for cost accounting "
        "(env PYPTO_OP_CONFIG_SEARCH_NPU_COST_USD_PER_S; default 0.0).",
    )


def _add_sampler_args(p: argparse.ArgumentParser) -> None:
    """Add the Optuna sampler options."""
    p.add_argument("--optuna-seed", type=int, default=None, help="Optuna seed (default 42).")
    p.add_argument("--optuna-n-startup-trials", type=int, default=None, help="Optuna TPE startup trials (default 2).")
    p.add_argument(
        "--optuna-multivariate", action="store_true", default=None, help="enable Optuna multivariate TPE if supported."
    )


def _add_output_args(p: argparse.ArgumentParser) -> None:
    """Add the reuse, checkpoint and output-retention options."""
    p.add_argument(
        "--reuse",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="reuse the compatible result JSON already in --output-dir (default on). --no-reuse ignores it.",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        default=False,
        help="ignore result JSON in --output-dir (alias for --no-reuse).",
    )
    p.add_argument(
        "--keep-attempt-output",
        action="store_true",
        default=False,
        help="keep compiler output/ and __pycache__/ under each attempt dir. "
        "By default those dirs are deleted as soon as that attempt finishes.",
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="search ledger JSON for interruptible warmup+search "
        "(default: <output-dir>/search_ledger.json). Missing or empty "
        "starts from scratch. A valid file is used instead of regenerating "
        "warmup. Corrupt or incompatible files refuse to start; pass "
        "--fresh to overwrite.",
    )
    p.add_argument(
        "--seed-config",
        default=None,
        help="start the search from another run's settings: a JSON config object, or an "
        "optuna_result.json (its delivered config, else its best). The knobs this space "
        "has are measured as one more warmup candidate; the others are ignored. Use it "
        "to tune the same kernel on another input shape.",
    )


def _add_compile_speed_args(p: argparse.ArgumentParser) -> None:
    """Add opt-in fast-measure and quiet-compile worker options."""
    p.add_argument(
        "--fast-measure",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="time search candidates from the framework's 'AICore End-to-End Time' line and skip "
        "program.json and swimlane files; finalists keep perf-analyzer "
        "(env PYPTO_OP_CONFIG_SEARCH_FAST_MEASURE; default off). Needs patched PyPTO.",
    )
    p.add_argument(
        "--fast-pypto",
        default=None,
        help="directory holding the patched pypto package for --fast-measure; prepended to "
        "search workers' PYTHONPATH (env PYPTO_OP_CONFIG_SEARCH_FAST_PYPTO).",
    )
    p.add_argument(
        "--quiet-compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="compile candidates with PyPTO host logs and compile-stage dumps disabled "
        "(env PYPTO_OP_CONFIG_SEARCH_QUIET_COMPILE; default off).",
    )


def _add_tuning_args(p: argparse.ArgumentParser) -> None:
    """Add every ``tune`` option (triple, budget, checks, search, output and space) to ``p``."""
    _add_triple_args(p, require_output=True)
    _add_budget_args(p)
    _add_precheck_args(p)
    _add_oom_args(p)
    _add_finalist_args(p)
    _add_guided_search_args(p)
    _add_delivery_args(p)
    _add_method_args(p)
    _add_sampler_args(p)
    _add_output_args(p)
    _add_compile_speed_args(p)
    _add_space_args(p)


def _tune_budget_kwargs(args: argparse.Namespace) -> dict:
    """Return the ``TuneConfig.from_env`` keywords for paths, budget, checks and timeouts."""
    return {
        "impl": args.impl,
        "golden": args.golden,
        "test": args.test,
        "output_dir": args.output_dir,
        "device_id": args.device_id,
        "budget": args.budget,
        "early_stop_pct": args.early_stop_pct,
        "max_consecutive_non_improving": args.max_consecutive_non_improving,
        "method_timeout_s": args.method_timeout_s,
        "worker_timeout_s": args.worker_timeout_s,
        "precheck": (False if args.no_precheck else None),
        "max_unroll_product": args.max_unroll_product,
        "oom_precheck": args.oom_precheck,
        "oom_audit_rate": args.oom_audit_rate,
        "accept_late_metrics": args.accept_late_metrics,
        "kill_after_metrics_s": args.kill_after_metrics_s,
    }


def _tune_search_kwargs(args: argparse.Namespace) -> dict:
    """Return the ``TuneConfig.from_env`` keywords for the search strategy and finalists."""
    return {
        "cube_joint_tiles": args.cube_joint_tiles,
        "finalist_top_k": args.finalist_top_k,
        "finalist_remeasures": args.finalist_remeasures,
        "guided_search": args.guided_search,
        "guided_share": args.guided_share,
        "guided_noise_repeats": args.guided_noise_repeats,
        "guided_max_sweeps": args.guided_max_sweeps,
        "refine_start": args.refine_start,
        "delivery_test": args.delivery_test,
        "late_retry_max": args.late_retry_max,
        "finalist_noisy_extra": args.finalist_noisy_extra,
        "delivery_fallbacks": args.delivery_fallbacks,
        "joint_tile_pairs": args.joint_tile_pairs,
        "keep_attempt_output": (True if args.keep_attempt_output else None),
    }


def _tune_method_kwargs(args: argparse.Namespace) -> dict:
    """Return the ``TuneConfig.from_env`` keywords for early stop, measurement and the sampler."""
    return {
        "early_stop_enabled": (False if args.no_early_stop else None),
        "patience_after_threshold": args.patience_after_threshold,
        "measurement_backend": args.measurement_backend,
        "measurement_skill": args.measurement_skill,
        "npu_cost_usd_per_s": args.npu_cost_usd_per_s,
        "optuna_seed": args.optuna_seed,
        "optuna_n_startup_trials": args.optuna_n_startup_trials,
        "optuna_multivariate": (True if args.optuna_multivariate else None),
    }


def _tune_space_kwargs(args: argparse.Namespace) -> dict:
    """Return the ``TuneConfig.from_env`` keywords for the search space, reuse and checkpoint."""
    return {
        "option_level": args.option_level,
        "enable_sites": tuple(args.enable_sites or ()),
        "disable_sites": tuple(args.disable_sites or ()),
        "materialize_vec": args.materialize_vec,
        "resolve_identifiers": args.resolve_identifiers,
        "heuristic_tiles": args.heuristic_tiles,
        "reuse": (False if args.fresh else args.reuse),
        "checkpoint": args.checkpoint,
        "seed_config": args.seed_config,
    }


def _apply_compile_speed_env(args: argparse.Namespace) -> str | None:
    """Apply fast-measure and quiet-compile flags to ``os.environ``; return an error text or None."""
    if args.quiet_compile is not None:
        os.environ[QUIET_COMPILE_ENV] = "1" if args.quiet_compile else "0"
    if args.fast_measure is not None:
        os.environ[fast_measure.ENV_FLAG] = "1" if args.fast_measure else "0"
    if args.fast_pypto:
        os.environ[fast_measure.ENV_PYPTO] = args.fast_pypto
    problem = fast_measure.check_fast_pypto(os.environ.get(fast_measure.ENV_PYPTO))
    return problem if (fast_measure.fast_measure_enabled() and problem) else None


def _cmd_tune(args: argparse.Namespace) -> int:
    """Run ``tune``: build the config from the flags and run the search; return the exit code."""
    problem = _apply_compile_speed_env(args)
    if problem:
        echo(problem)
        return 1
    try:
        tc = TuneConfig.from_env(
            **_tune_budget_kwargs(args),
            **_tune_search_kwargs(args),
            **_tune_method_kwargs(args),
            **_tune_space_kwargs(args),
        )
    except (TripleError, LedgerError, ValueError) as exc:
        echo(str(exc))
        return 1
    try:
        run_task(tc)
    except (LedgerError, HardwareQueryError) as exc:
        echo(str(exc), err=True)
        return 1
    echo(f"\nArtifacts written under: {tc.out_dir}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    """Run ``check``: load the triple and print what was found; return the exit code."""
    try:
        spec = load_kernel(args.impl, args.golden, args.test)
    except TripleError as exc:
        echo(str(exc))
        return 1
    echo(f"name: {spec.name}")
    echo(f"impl: {spec.impl_path}")
    echo(f"golden: {spec.golden_path}")
    echo(f"test: {spec.test_path}")
    echo(f"wrapper: {spec.wrapper_name}")
    echo(f"golden_fn: {spec.golden_name}")
    echo(f"make_inputs: {spec.make_inputs_name}(device)")
    echo(f"atol={spec.atol} rtol={spec.rtol}")
    echo(f"patch_sites: {[k for k, v in spec.patch_sites.items() if v]}")
    for w in spec.warnings:
        echo(f"warning: {w}")
    echo("ok")
    return 0


def _resolve_identifiers_arg(value: bool | None) -> bool:
    """Return ``--resolve-identifiers`` or, when unset, the env default (on)."""
    if value is not None:
        return bool(value)
    raw = os.environ.get("PYPTO_OP_CONFIG_SEARCH_RESOLVE_IDENTIFIERS", "1").strip()
    return raw not in ("0", "false", "False", "no", "off")


def _space_tune_config(args: argparse.Namespace, spec) -> TuneConfig:
    """Same search-space / identifier flags as ``tune``, without ``--output-dir``."""
    return TuneConfig(
        spec=spec,
        option_level=getattr(args, "option_level", OPTION_LEVEL_FULL),
        enable_sites=tuple(getattr(args, "enable_sites", None) or ()),
        disable_sites=tuple(getattr(args, "disable_sites", None) or ()),
        materialize_vec=getattr(args, "materialize_vec", True),
        resolve_identifiers=_resolve_identifiers_arg(getattr(args, "resolve_identifiers", None)),
        heuristic_tiles=getattr(args, "heuristic_tiles", None),
        device_ids=args.device_id or (),
    )


def _site_lists(tc: TuneConfig, resolved) -> tuple[dict, list, list, list]:
    """Return (discovered map, discovered sites, searched sites, deferred sites) in site order."""
    discovered = dict(tc.discovered_patch_sites or {})
    searched = {k: bool(v) for k, v in ((resolved.provenance or {}).get("searched_patch_sites") or {}).items() if v}
    discovered_sites = [s for s in ALL_PATCH_SITES if discovered.get(s)]
    searched_sites = [s for s in ALL_PATCH_SITES if searched.get(s)]
    deferred = [s for s in discovered_sites if s not in searched_sites]
    return discovered, discovered_sites, searched_sites, deferred


def _seed_rows(tc: TuneConfig, resolved, impl_src: str, seeds: list, heur: bool) -> list[dict]:
    """Return the search seeds as rows, with heuristic tiles merged in when active."""
    counts = (resolved.provenance or {}).get("callsite_counts") or {}
    mat_src = materialize_implicit_options(impl_src, tc.spec) if heur else impl_src

    def _seed_row(seed: dict) -> dict:
        """Return one seed's ``{kind, config}`` row."""
        cfg = dict(seed["config"])
        if heur:
            tiles = heuristic_tile_config(
                mat_src, tc.spec, cfg=cfg, n_cube=counts.get("cube"), n_vec=counts.get("vec"), hw=tc.hardware
            )
            cfg = merge_heuristic_tiles(cfg, tiles, sampled=cfg)
        return {"kind": seed["kind"], "config": cfg}

    return [_seed_row(s) for s in seeds]


def _materialize_check(spec) -> tuple[bool, str]:
    """Return (ok, error text) for generating and ``py_compile``-ing the worker programs."""
    try:
        prog = _program_text(spec, device_id=0)
        meas = _measure_text(spec)
        with tempfile.TemporaryDirectory() as td:
            pp = f"{td}/program.py"
            mp = f"{td}/_measure.py"
            with open(pp, "w", encoding="utf-8") as f:
                f.write(prog)
            with open(mp, "w", encoding="utf-8") as f:
                f.write(meas)
            py_compile.compile(pp, doraise=True)
            py_compile.compile(mp, doraise=True)
    except Exception as exc:
        return False, str(exc)
    return True, ""


def _spec_header(spec) -> dict:
    """Return the report keys that describe the kernel triple."""
    return {
        "name": spec.name,
        "impl": str(spec.impl_path),
        "golden": str(spec.golden_path),
        "test": str(spec.test_path),
        "wrapper": spec.wrapper_name,
        "golden_fn": spec.golden_name,
        "make_inputs": spec.make_inputs_name,
        "atol": spec.atol,
        "rtol": spec.rtol,
    }


def _space_provenance_keys(resolved) -> dict:
    """Return the report keys read from the resolved space's provenance."""
    prov = resolved.provenance or {}
    return {
        "pinned_by_heuristic": list(prov.get("pinned_by_heuristic") or []),
        "heuristic_tiles": bool(prov.get("heuristic_tiles")),
        "hardware": prov.get("hardware"),
        "heuristic_neighborhood": dict(prov.get("heuristic_neighborhood") or {}),
        "heuristic_centers": dict(prov.get("heuristic_centers") or {}),
    }


def _space_shape_keys(resolved, baseline_in_space: bool) -> dict:
    """Return the report keys that describe the knobs, shape and baseline of the space."""
    return {
        "knobs": {k: list(v) for k, v in resolved.knobs.items()},
        "search_space_keys": resolved.keys,
        "factorized_shape": resolved.shape,
        "total_configurations": resolved.size,
        "baseline_config": resolved.baseline_config,
        "baseline_in_space": baseline_in_space,
    }


class _SpaceChecks:
    """Validation results of one resolved space (errors, warnings, duplicates, program checks)."""

    def __init__(self, tc: TuneConfig, resolved, seeds: list, impl_src: str) -> None:
        """Run ``validate_space``, the duplicate scans, the materialize check and the faithfulness check."""
        self.vr = validate_space(resolved, patch_sites=dict(tc.spec.patch_sites))
        self.unsupported = resolved.unsupported_knobs(tc.spec.patch_sites)
        self.dup_vals = resolved.duplicate_values()
        self.dup_cfgs = resolved.duplicate_configs() if resolved.size <= 4096 else []
        self.warnings = list(self.vr.warnings)
        if self.unsupported:
            self.warnings.append(f"unsupported knobs (no enabled patch site): {self.unsupported}")
        self.baseline_in_space = resolved.baseline_in_space()
        self.materialize_ok, self.materialize_err = _materialize_check(tc.spec)
        self.startup_warn = optuna_startup_warning(4, max(2, len(seeds)), resolved) if seeds else None
        self.faithful, faithful_detail = baseline_patch_is_faithful(
            impl_src, dict(resolved.baseline_config), tc.spec
        )
        self.errors = list(self.vr.errors)
        if not self.faithful:
            self.errors.append("baseline config does not reproduce the impl program:\n" + faithful_detail)


def _space_report(tc: TuneConfig, spec, impl_src: str, *, offline: bool) -> tuple[dict, list[str], object]:
    """Build the inspect/validate report; also return the warnings (without the kernel's own) and the space."""
    resolved = _get_resolved_space(tc.spec, impl_src=impl_src, tc=tc, offline=offline)
    heur = heuristic_tiles_active(tc, resolved)
    seeds = [] if offline else build_search_seeds(resolved, heuristic_tiles=heur, rng_seed=tc.optuna_seed)
    discovered, discovered_sites, searched_sites, deferred = _site_lists(tc, resolved)
    pins = list((resolved.provenance or {}).get("pinned_by_identifier") or [])
    seed_rows = _seed_rows(tc, resolved, impl_src, seeds, heur)
    chk = _SpaceChecks(tc, resolved, seeds, impl_src)
    if offline:
        chk.warnings.append("Device-specific warmup seeds and tile centers require --device-id.")
    baseline_in_space = chk.baseline_in_space
    prov = resolved.provenance or {}
    report = {
        **_spec_header(spec),
        "option_level": tc.option_level,
        "enable_sites": list(tc.enable_sites),
        "disable_sites": list(tc.disable_sites),
        "resolve_identifiers": bool(tc.resolve_identifiers),
        "discovered_sites": discovered_sites,
        "searched_sites": searched_sites,
        "deferred_to_higher_level": deferred,
        "pinned_by_identifier": pins,
        **_space_provenance_keys(resolved),
        "search_seeds": seed_rows,
        **_space_shape_keys(resolved, baseline_in_space),
        "baseline_patch_faithful": chk.faithful,
        "impl_baseline": dict(prov.get("impl_baseline") or {}),
        "pinned_not_applicable": list(prov.get("pinned_not_applicable") or []),
        "baseline_index": list(resolved.baseline_index()) if baseline_in_space else None,
        "supported_patch_sites": {k: v for k, v in discovered.items() if v},
        "unsupported_knobs": chk.unsupported,
        "duplicate_values": chk.dup_vals,
        "duplicate_configurations": [[list(a), list(b)] for a, b in chk.dup_cfgs],
        "warnings": chk.warnings + list(spec.warnings),
        "errors": chk.errors,
        "valid": chk.vr.valid and chk.materialize_ok and chk.faithful,
        "optuna_startup_warning": chk.startup_warn,
        "materializable": chk.materialize_ok,
        "materialize_error": chk.materialize_err,
        "known_knobs": sorted(KNOWN_KNOBS),
    }
    return report, chk.warnings, resolved


def _echo_space_head(report: dict) -> None:
    """Print the site, pin and heuristic lines of the text report."""
    echo(f"name: {report['name']}")
    echo("search: config-search")
    echo(f"discovered_sites: {report['discovered_sites']}")
    echo(f"searched_sites: {report['searched_sites']}")
    echo(f"unsearched_sites: {report['deferred_to_higher_level']}")
    echo(f"pinned_by_identifier: {report['pinned_by_identifier']}")
    echo(f"heuristic_tiles: {report.get('heuristic_tiles')}")
    echo(f"hardware: {report.get('hardware')}")
    echo(f"pinned_by_heuristic: {report.get('pinned_by_heuristic')}")
    neigh = report.get("heuristic_neighborhood") or {}
    if neigh:
        echo(f"heuristic_neighborhood: {neigh}")


def _echo_space_body(report: dict, resolved) -> None:
    """Print the seeds, knobs, shape and baseline lines of the text report."""
    echo("search_seeds:")
    for row in report["search_seeds"]:
        echo(f"  - {row['kind']}: {row['config']}")
    echo("knobs:")
    for k, v in resolved.knobs.items():
        echo(f"  {k}: {v}  (baseline: {resolved.baseline_config.get(k)})")
    echo(f"factorized_shape: {report['factorized_shape']}")
    echo(f"total_configurations: {report['total_configurations']}")
    echo(f"baseline_in_space: {report['baseline_in_space']}")
    echo(f"baseline_patch_faithful: {report['baseline_patch_faithful']}")
    dead = report.get("pinned_not_applicable") or []
    if dead:
        echo(f"pinned_not_applicable: {dead}")
    if report["baseline_in_space"]:
        echo(f"baseline_index: {report['baseline_index']}")


def _echo_space_tail(report: dict, warnings: list[str]) -> None:
    """Print the supported-site, warning, error and validity lines of the text report."""
    echo(f"supported_patch_sites: {report['discovered_sites']}")
    if report["unsupported_knobs"]:
        echo(f"unsupported_knobs: {report['unsupported_knobs']}")
    if report["duplicate_values"]:
        echo(f"duplicate_values: {report['duplicate_values']}")
    if warnings:
        echo("warnings:")
        for w in warnings:
            echo(f"  - {w}")
    if report["errors"]:
        echo("errors:")
        for e in report["errors"]:
            echo(f"  - {e}")
    echo(f"valid: {report['valid']}")
    if report["optuna_startup_warning"]:
        echo(f"optuna_startup_warning: {report['optuna_startup_warning']}")
    echo(f"materializable: {report['materializable']}")
    if report["materialize_error"]:
        echo(f"materialize_error: {report['materialize_error']}")


def _inspect_or_validate(args: argparse.Namespace, *, emit_json: bool, fail_on_invalid: bool) -> int:
    """Print the resolved search space (JSON or text); optionally fail when it is invalid."""
    try:
        spec = load_kernel(args.impl, args.golden, args.test)
    except TripleError as exc:
        echo(str(exc))
        return 1
    tc = _space_tune_config(args, spec)
    impl_src = spec.impl_path.read_text(encoding="utf-8")
    try:
        report, warnings, resolved = _space_report(tc, spec, impl_src, offline=args.device_id is None)
    except HardwareQueryError as exc:
        echo(str(exc), err=True)
        return 1
    if emit_json:
        echo(_json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        _echo_space_head(report)
        _echo_space_body(report, resolved)
        _echo_space_tail(report, warnings)
    if fail_on_invalid and not report["valid"]:
        return 1
    return 0


def _cmd_inspect_space(args: argparse.Namespace) -> int:
    """Run ``inspect-space``; always exits 0 unless the triple cannot be loaded."""
    return _inspect_or_validate(args, emit_json=args.json, fail_on_invalid=False)


def _cmd_validate_space(args: argparse.Namespace) -> int:
    """Run ``validate-space``; exits nonzero when the space is invalid."""
    return _inspect_or_validate(args, emit_json=args.json, fail_on_invalid=True)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser with the four subcommands."""
    parser = argparse.ArgumentParser(
        prog="config_search.py",
        description="Config-level search for a prepared PyPTO kernel triple.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="validate an impl/golden/test triple")
    _add_triple_args(p_check, require_output=False)
    p_check.set_defaults(func=_cmd_check)

    p_tune = sub.add_parser("tune", help="tune one kernel triple")
    _add_tuning_args(p_tune)
    p_tune.set_defaults(func=_cmd_tune)

    p_inspect = sub.add_parser("inspect-space", help="print the resolved search space (offline by default)")
    _add_triple_args(p_inspect, require_output=False)
    _add_space_args(p_inspect)
    p_inspect.add_argument("--json", action="store_true", default=False)
    p_inspect.set_defaults(func=_cmd_inspect_space)

    p_validate = sub.add_parser("validate-space", help="validate the resolved search space (offline by default)")
    _add_triple_args(p_validate, require_output=False)
    _add_space_args(p_validate)
    p_validate.add_argument("--json", action="store_true", default=False)
    p_validate.set_defaults(func=_cmd_validate_space)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run the chosen subcommand; return its exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def run(argv: list[str] | None = None) -> None:
    """Run :func:`main` and end the process with its exit code."""
    build_parser().exit(main(argv))


if __name__ == "__main__":
    run()
