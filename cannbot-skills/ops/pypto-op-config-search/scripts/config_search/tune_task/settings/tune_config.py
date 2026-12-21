# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""TuneConfig: every knob of one search, built from CLI flags and environment variables."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable
from ...feasibility import DEFAULT_MAX_UNROLL_PRODUCT
from ...kernel import KernelInputs, load_kernel
from ...ledger import DEFAULT_LEDGER_NAME
from ...hw_profile import HardwareProfile, query_devices
from ...npu_pool import parse_device_ids
from ...search_space import (
    OPTION_LEVEL_DEFAULT,
    OPTION_LEVEL_FAILURE_HANDLING,
    OPTION_LEVEL_ROBUST,
    OPTION_LEVEL_FULL,
    apply_option_level,
    parse_option_level,
)
from .constants import (
    FULL_SEARCH_SETTINGS,
    KEEP_ATTEMPT_OUTPUT_DEFAULT,
    LEVEL5_FAILURE_HANDLING,
    LEVEL6_EXTRAS,
    MEASUREMENT_BACKEND_DEFAULT,
    MEASUREMENT_SKILL_DEFAULT,
    NO_FAILURE_HANDLING,
    OPTUNA_N_STARTUP_TRIALS_DEFAULT,
    OPTUNA_SEED_DEFAULT,
    SUPPORTED_MEASUREMENT_BACKENDS,
    WORKER_TIMEOUT_S_DEFAULT,
)
from ..console.tee import WORKER_MODULE_DEFAULT


# --------------------------------------------------------------------------- #
# TuneConfig -- every previously-hardcoded knob is now a field here.
# --------------------------------------------------------------------------- #
def _env_flag(name: str, default: bool = False) -> bool:
    """Boolean value of environment variable ``name``, ``default`` when unset or empty."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


_FALSE_WORDS = ("0", "false", "False", "no", "off")


def _given_or_env(given: Any, name: str, default: Any, cast: Callable[[Any], Any]) -> Any:
    """Return ``given`` unless it is None, else ``cast`` of environment variable ``name`` (or ``default``)."""
    if given is not None:
        return given
    return cast(os.environ.get(name, default))


def _given_or_flag(given: bool | None, name: str, default: bool) -> bool:
    """Return ``given`` unless it is None, else the boolean environment flag ``name``."""
    if given is not None:
        return given
    return _env_flag(name, default)


def _env_not_false(name: str) -> bool:
    """Return False when environment variable ``name`` (default ``1``) holds a false word."""
    raw = os.environ.get(name, "1").strip()
    return raw not in _FALSE_WORDS


def _resolve_device_ids(device_id: Any) -> tuple[int, ...]:
    """Parse the device ids from the argument, else from the environment."""
    if device_id is not None:
        return parse_device_ids(device_id)
    raw_ids = os.environ.get("PYPTO_OP_CONFIG_SEARCH_DEVICE_IDS")
    if not raw_ids:
        raw_ids = os.environ.get("TILE_FWK_DEVICE_ID", "4")
    return parse_device_ids(raw_ids)


def _early_stop_fields(early_stop_enabled: bool | None, patience_after_threshold: int | None) -> dict[str, Any]:
    """Resolve the early-stop switch and its patience."""
    if early_stop_enabled is None:
        early_stop_enabled = os.environ.get("PYPTO_OP_CONFIG_SEARCH_NO_EARLY_STOP", "") == ""
    if patience_after_threshold is None:
        patience_after_threshold = int(os.environ.get("PYPTO_OP_CONFIG_SEARCH_PATIENCE_AFTER_THRESHOLD", 3))
    return {"early_stop_enabled": early_stop_enabled, "patience_after_threshold": patience_after_threshold}


def _measurement_fields(
    measurement_backend: str | None, measurement_skill: str | None, npu_cost_usd_per_s: float | None
) -> dict[str, Any]:
    """Resolve and validate the measurement backend/skill and the NPU price."""
    if measurement_backend is None:
        measurement_backend = os.environ.get(
            "PYPTO_OP_CONFIG_SEARCH_MEASUREMENT_BACKEND", MEASUREMENT_BACKEND_DEFAULT
        )
    if measurement_backend not in SUPPORTED_MEASUREMENT_BACKENDS:
        raise ValueError(
            f"unsupported measurement_backend {measurement_backend!r}; "
            f"supported: {list(SUPPORTED_MEASUREMENT_BACKENDS)}"
        )
    if measurement_skill is None:
        measurement_skill = os.environ.get("PYPTO_OP_CONFIG_SEARCH_MEASUREMENT_SKILL", MEASUREMENT_SKILL_DEFAULT)
    if measurement_skill != MEASUREMENT_SKILL_DEFAULT:
        raise ValueError(
            f"unsupported measurement_skill {measurement_skill!r}; the "
            f"agent must invoke the {MEASUREMENT_SKILL_DEFAULT!r} skill "
            f"for timing (no inline parser fallback)."
        )
    if npu_cost_usd_per_s is None:
        npu_cost_usd_per_s = float(os.environ.get("PYPTO_OP_CONFIG_SEARCH_NPU_COST_USD_PER_S", "0.0"))
    return {
        "measurement_backend": measurement_backend,
        "measurement_skill": measurement_skill,
        "npu_cost_usd_per_s": npu_cost_usd_per_s,
    }


def _optuna_fields(
    optuna_seed: int | None, optuna_n_startup_trials: int | None, optuna_multivariate: bool | None
) -> dict[str, Any]:
    """Resolve the Optuna sampler settings."""
    seed = _given_or_env(optuna_seed, "PYPTO_OP_CONFIG_SEARCH_OPTUNA_SEED", OPTUNA_SEED_DEFAULT, int)
    n_startup = _given_or_env(
        optuna_n_startup_trials, "PYPTO_OP_CONFIG_SEARCH_OPTUNA_N_STARTUP_TRIALS", OPTUNA_N_STARTUP_TRIALS_DEFAULT, int
    )
    if optuna_multivariate is None:
        optuna_multivariate = os.environ.get("PYPTO_OP_CONFIG_SEARCH_OPTUNA_MULTIVARIATE", "0") == "1"
    return {
        "optuna_seed": seed,
        "optuna_n_startup_trials": n_startup,
        "optuna_multivariate": optuna_multivariate,
    }


def _heuristic_tiles_from_env() -> bool | None:
    """Read the tri-state heuristic-tiles switch (False / True / None for unset)."""
    raw = os.environ.get("PYPTO_OP_CONFIG_SEARCH_HEURISTIC_TILES", "").strip()
    if raw in _FALSE_WORDS:
        return False
    if raw in ("1", "true", "True", "yes", "on"):
        return True
    return None


def _site_fields(
    enable_sites: Any,
    disable_sites: Any,
    resolve_identifiers: bool | None,
    reuse: bool | None,
    heuristic_tiles: bool | None,
) -> dict[str, Any]:
    """Resolve the patch-site lists and the identifier/reuse/heuristic switches."""
    if enable_sites is None:
        enable_sites = ()
    if disable_sites is None:
        disable_sites = ()
    if resolve_identifiers is None:
        resolve_identifiers = _env_not_false("PYPTO_OP_CONFIG_SEARCH_RESOLVE_IDENTIFIERS")
    if reuse is None:
        reuse = _env_not_false("PYPTO_OP_CONFIG_SEARCH_REUSE")
    if heuristic_tiles is None:
        heuristic_tiles = _heuristic_tiles_from_env()
    return {
        "enable_sites": tuple(enable_sites),
        "disable_sites": tuple(disable_sites),
        "resolve_identifiers": resolve_identifiers,
        "heuristic_tiles": heuristic_tiles,
        "reuse": reuse,
    }


def _precheck_fields(precheck: bool | None, max_unroll_product: int | None) -> dict[str, Any]:
    """Resolve the pre-check switch and its unroll cap."""
    if precheck is None:
        precheck = os.environ.get("PYPTO_OP_CONFIG_SEARCH_NO_PRECHECK", "").strip() == ""
    max_unroll = _given_or_env(
        max_unroll_product, "PYPTO_OP_CONFIG_SEARCH_MAX_UNROLL_PRODUCT", DEFAULT_MAX_UNROLL_PRODUCT, int
    )
    return {"precheck": bool(precheck), "max_unroll_product": int(max_unroll)}


def _failure_handling_defaults(option_level: Any) -> dict[str, Any]:
    """Return the failure-handling defaults that the option level switches on."""
    lvl = int(option_level) if option_level is not None else 0
    fh = dict(NO_FAILURE_HANDLING)
    if lvl == OPTION_LEVEL_FULL:
        fh.update(FULL_SEARCH_SETTINGS)
        return fh
    if lvl >= OPTION_LEVEL_FAILURE_HANDLING:
        fh.update(LEVEL5_FAILURE_HANDLING)
    if lvl >= OPTION_LEVEL_ROBUST:
        fh.update(LEVEL6_EXTRAS)
    return fh


# (field, environment variable suffix, kind) in the order they are resolved.
_FAILURE_HANDLING_SPECS = (
    ("oom_precheck", "OOM_PRECHECK", "flag"),
    ("oom_audit_rate", "OOM_AUDIT_RATE", "float"),
    ("accept_late_metrics", "ACCEPT_LATE_METRICS", "flag"),
    ("kill_after_metrics_s", "KILL_AFTER_METRICS_S", "float"),
    ("cube_joint_tiles", "CUBE_JOINT_TILES", "flag"),
    ("finalist_top_k", "FINALIST_TOP_K", "int"),
    ("finalist_remeasures", "FINALIST_REMEASURES", "int"),
    ("guided_search", "GUIDED_SEARCH", "flag"),
    ("guided_share", "GUIDED_SHARE", "float"),
    ("guided_noise_repeats", "GUIDED_NOISE_REPEATS", "int"),
    ("guided_max_sweeps", "GUIDED_MAX_SWEEPS", "int"),
    ("refine_start", "REFINE_START", "float"),
    ("delivery_test", "DELIVERY_TEST", "flag"),
    ("late_retry_max", "LATE_RETRY_MAX", "int"),
    ("finalist_noisy_extra", "FINALIST_NOISY_EXTRA", "int"),
    ("delivery_fallbacks", "DELIVERY_FALLBACKS", "int"),
    ("joint_tile_pairs", "JOINT_TILE_PAIRS", "int"),
)
_FAILURE_HANDLING_CASTS = {"int": int, "float": float}


def _failure_handling_fields(option_level: Any, precheck: bool, given: dict[str, Any]) -> dict[str, Any]:
    """Resolve the failure-handling knobs: explicit value, else environment, else the option-level default."""
    fh = _failure_handling_defaults(option_level)
    res: dict[str, Any] = {}
    for field, suffix, kind in _FAILURE_HANDLING_SPECS:
        name = "PYPTO_OP_CONFIG_SEARCH_" + suffix
        if kind == "flag":
            res[field] = _given_or_flag(given[field], name, fh[field])
        else:
            res[field] = _given_or_env(given[field], name, fh[field], _FAILURE_HANDLING_CASTS[kind])
    if not precheck:
        # The on-chip memory rule runs only when the precheck is enabled.
        res.update(oom_precheck=False, oom_audit_rate=0.0)
    return _coerce_failure_handling(res)


def _coerce_failure_handling(res: dict[str, Any]) -> dict[str, Any]:
    """Coerce the resolved failure-handling values to their final types."""
    out = {field: (bool if kind == "flag" else _FAILURE_HANDLING_CASTS[kind])(res[field])
           for field, _suffix, kind in _FAILURE_HANDLING_SPECS}
    out["guided_max_sweeps"] = max(1, out["guided_max_sweeps"])
    for field in ("late_retry_max", "finalist_noisy_extra", "delivery_fallbacks", "joint_tile_pairs"):
        out[field] = max(0, out[field])
    return out


def _budget_fields(
    budget: int | None,
    early_stop_pct: float | None,
    max_consecutive_non_improving: int | None,
    method_timeout_s: float | None,
    worker_timeout_s: float | None,
    keep_attempt_output: bool | None,
) -> dict[str, Any]:
    """Resolve the budget, time limits and attempt-output retention."""
    prefix = "PYPTO_OP_CONFIG_SEARCH_"
    if keep_attempt_output is None:
        keep_attempt_output = (
            os.environ.get(prefix + "KEEP_ATTEMPT_OUTPUT", os.environ.get(prefix + "KEEP_PROGRAM_JSON", ""))
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
        )
    return {
        "budget": int(_given_or_env(budget, prefix + "BUDGET", 200, int)),
        "early_stop_pct": float(_given_or_env(early_stop_pct, prefix + "EARLY_STOP_PCT", 0.0, float)),
        "max_consecutive_non_improving": int(
            _given_or_env(max_consecutive_non_improving, prefix + "MAX_NON_IMPROVING", 0, int)
        ),
        "method_timeout_s": float(_given_or_env(method_timeout_s, prefix + "METHOD_TIMEOUT_S", 86400.0, float)),
        "worker_timeout_s": float(
            _given_or_env(worker_timeout_s, prefix + "WORKER_TIMEOUT_S", WORKER_TIMEOUT_S_DEFAULT, float)
        ),
        "keep_attempt_output": keep_attempt_output,
    }


@dataclass
class TuneConfig:
    """Fully parameterized tuning configuration for one kernel triple."""

    spec: KernelInputs
    output_dir: Path | None = None
    device_id: int = 4
    device_ids: tuple[int, ...] = ()
    budget: int = 4
    # Improvement-threshold early stop is OPT-IN: 0.0 (default) means "no
    # acceleration-percentage requirement at all" -- the search spends the
    # full budget unless --early-stop-pct (or the env var) is set. There is
    # no minimum-improvement requirement for promotion (that gate is pure
    # no-regression, see promotion.pick_best_config).
    early_stop_pct: float = 0.0
    # 0 disables the consecutive-non-improving stop. Without task-level
    # evidence the production default only uses threshold + patience.
    max_consecutive_non_improving: int = 0
    method_timeout_s: float = 900.0
    worker_timeout_s: float = WORKER_TIMEOUT_S_DEFAULT
    keep_attempt_output: bool = KEEP_ATTEMPT_OUTPUT_DEFAULT
    # Pre-compile feasibility check (config_search.feasibility): candidates that
    # break a known compiler rule are skipped without compiling. CPU tests that
    # build a TuneConfig directly keep it off unless they ask for it.
    precheck: bool = False
    # Unroll budget of the feasibility check; <= 0 disables that rule.
    max_unroll_product: int = DEFAULT_MAX_UNROLL_PRODUCT
    # Check the patched source for static UB/L0 overflow when precheck is enabled.
    oom_precheck: bool = False
    # Share of candidates rejected only by the on-chip memory rule that are
    # compiled anyway, to confirm the rule against the compiler (0 = none).
    oom_audit_rate: float = 0.0
    # A worker killed at the timeout after it wrote a valid metrics.json is a
    # measurement, not a timeout.
    accept_late_metrics: bool = False
    # Kill the worker this many seconds after it wrote metrics.json instead
    # of waiting for its interpreter teardown (< 0 = wait for exit).
    kill_after_metrics_s: float = -1.0
    # Optuna samples each Cube axis as one (L0, L1) choice over the pairs the
    # compiler accepts, instead of L0 and L1 independently.
    cube_joint_tiles: bool = False
    # Finalist re-measurement: re-measure the top k valid candidates and the
    # original kernel this many more times each and deliver the lowest median
    # (0 = off; deliver the single best measurement as before).
    finalist_top_k: int = 0
    finalist_remeasures: int = 2
    # Guided search (full search): one-knob moves from the incumbent
    # (unroll, scope, nbuffer, Cube pairs, Vector groups, ...)
    # before TPE; it stops at ``guided_share`` of the budget (valid
    # measurements) and TPE spends the rest around what it found.
    guided_search: bool = False
    guided_share: float = 0.7
    # Extra baseline measurements for the guided search's noise estimate
    # (0 = off: no repeats, every gain above 0.5% is kept).
    guided_noise_repeats: int = 0
    # Full passes over the guided coordinates (the share limit still applies).
    guided_max_sweeps: int = 2
    # Refinement : from this share of the budget (valid
    # measurements) on, one- or two-knob changes of the three best valid
    # candidates replace TPE proposals (0 = off).
    refine_start: float = 0.0
    # Delivery test: run the op's test file on the finalist about to be
    # delivered; on a failure deliver the next finalist (needs finalist_top_k > 0).
    delivery_test: bool = False
    # Late re-tries: the refinement's first proposals re-apply at most this
    # many guided near-miss or timed-out tile moves to the best candidate (0 = off;
    # needs refine_start > 0 and the guided search).
    late_retry_max: int = 0
    # Re-measure rounds added when a finalist's samples vary by FINALIST_NOISY_CV or more
    # (0 turns it off).
    finalist_noisy_extra: int = 0
    # When every finalist fails the delivery test and the original passes, re-measure and
    # test at most this many further candidates, away from the failed ones (0 turns it off).
    delivery_fallbacks: int = 0
    # Guided moves that step two *_TILE constants together, at most this many pairs
    # (0 turns it off).
    joint_tile_pairs: int = 0
    checkpoint: Path | None = None
    # A starting config from another run (plain config JSON or optuna_result.json); it joins
    # the warmup as an ordinary candidate.
    seed_config: Path | None = None
    python_executable: str = sys.executable
    early_stop_enabled: bool = True
    patience_after_threshold: int = 3
    measurement_backend: str = MEASUREMENT_BACKEND_DEFAULT
    measurement_skill: str = MEASUREMENT_SKILL_DEFAULT
    npu_cost_usd_per_s: float = 0.0
    optuna_seed: int = OPTUNA_SEED_DEFAULT
    optuna_n_startup_trials: int = OPTUNA_N_STARTUP_TRIALS_DEFAULT
    optuna_multivariate: bool = False
    worker_module: str = WORKER_MODULE_DEFAULT
    # None = use spec.patch_sites as given (CPU tests). CLI / from_env set 1.
    option_level: int | None = None
    enable_sites: tuple[str, ...] = ()
    disable_sites: tuple[str, ...] = ()
    # None = leave KernelInputs.materialize_vec. CLI passes True/False.
    materialize_vec: bool | None = None
    resolve_identifiers: bool = True
    # False in CPU tests. CLI default None = on when a non-tile site is searched.
    heuristic_tiles: bool | None = False
    discovered_patch_sites: dict[str, bool] | None = None
    reuse: bool = True
    # Optional leftovers used only by CPU tests that drop synthetic files
    # next to a TuneConfig without going through load_kernel.
    root: Path | None = None
    generated_root: Path | None = None
    output_root: Path | None = None
    task: str | None = None

    def __post_init__(self) -> None:
        """Fill derived defaults and normalize device ids and site lists."""
        if self.task is None:
            self.task = self.spec.name
        if self.output_dir is None and self.output_root is not None:
            self.output_dir = Path(self.output_root) / self.task
        if self.device_ids:
            ids = parse_device_ids(self.device_ids)
        else:
            ids = parse_device_ids(self.device_id)
        self.device_ids = ids
        self.device_id = int(ids[0])
        self.enable_sites = tuple(self.enable_sites or ())
        self.disable_sites = tuple(self.disable_sites or ())
        if self.discovered_patch_sites is None:
            self.discovered_patch_sites = {k: bool(v) for k, v in self.spec.patch_sites.items() if v}
        self.spec.resolve_identifiers = self.resolve_identifiers
        if self.materialize_vec is not None:
            self.spec.materialize_vec = bool(self.materialize_vec)
        # Always applied: without an option level, level-4-only sites the
        # discovery found stay off (see apply_option_level).
        self.spec.patch_sites = apply_option_level(
            self.spec.patch_sites,
            self.option_level,
            enable=self.enable_sites,
            disable=self.disable_sites,
        )

    # -- derived paths ---------------------------------------------------- #
    @property
    def generated_impl_path(self) -> Path:
        """Path of the impl file (the generated copy when the original is missing)."""
        p = Path(self.spec.impl_path)
        if p.is_file():
            return p
        if self.generated_root is not None:
            fallback = Path(self.generated_root) / self.task / self.spec.impl_file
            if fallback.is_file():
                return fallback
            return fallback
        return p

    @property
    def generated_golden_path(self) -> Path:
        """Path of the golden file (the generated copy when the original is missing)."""
        p = Path(self.spec.golden_path)
        if p.is_file():
            return p
        if self.generated_root is not None:
            fallback = Path(self.generated_root) / self.task / self.spec.golden_file
            if fallback.is_file():
                return fallback
            return fallback
        return p

    @property
    def generated_test_path(self) -> Path:
        """Path of the test file (the generated copy when the original is missing)."""
        p = Path(self.spec.test_path)
        if p.is_file():
            return p
        if self.generated_root is not None:
            fallback = Path(self.generated_root) / self.task / self.spec.test_file
            if fallback.is_file():
                return fallback
            return fallback
        return p

    @property
    def out_dir(self) -> Path:
        """Output directory of this search."""
        if self.output_dir is not None:
            return Path(self.output_dir)
        if self.output_root is not None:
            return Path(self.output_root) / self.task
        raise ValueError("output_dir is required")

    @property
    def workdir_root(self) -> Path:
        """Directory holding the per-candidate work directories."""
        return self.out_dir / "candidates"

    @property
    def devices(self) -> tuple[int, ...]:
        """Device ids the search may use (at least one)."""
        ids = tuple(int(x) for x in (self.device_ids or ()))
        return ids if ids else (int(self.device_id),)

    @property
    def checkpoint_path(self) -> Path:
        """Path of the search ledger (``--checkpoint``, else ``search_ledger.json`` in the output dir)."""
        if self.checkpoint is not None:
            return Path(self.checkpoint)
        return self.out_dir / DEFAULT_LEDGER_NAME

    @classmethod
    def from_env(
        cls,
        *,
        impl: str | Path,
        golden: str | Path,
        test: str | Path,
        output_dir: str | Path,
        **options: Any,
    ) -> "TuneConfig":
        """Build a TuneConfig from a validated file triple.

        ``output_dir`` is used as-is (inside or outside the repo). ``options``
        are the keywords listed in ``FROM_ENV_OPTIONS`` (each defaults to
        ``None``: take the environment variable, else the built-in default).
        """
        unknown = next((name for name in options if name not in FROM_ENV_OPTIONS), None)
        if unknown is not None:
            raise TypeError(f"TuneConfig.from_env() got an unexpected keyword argument {unknown!r}")
        opt = {name: options.get(name) for name in FROM_ENV_OPTIONS}
        fields = _from_env_main_fields(impl, golden, test, output_dir, opt)
        fields.update(_from_env_search_fields(opt, fields))
        return cls(**fields)

    @cached_property
    def hardware(self) -> HardwareProfile:
        """Query the selected worker devices once when the run first needs hardware."""
        return query_devices(self.devices, self.python_executable)


# Options that ``_failure_handling_fields`` resolves together.
_FAILURE_HANDLING_OPTIONS: tuple[str, ...] = (
    "oom_precheck",
    "oom_audit_rate",
    "accept_late_metrics",
    "kill_after_metrics_s",
    "cube_joint_tiles",
    "finalist_top_k",
    "finalist_remeasures",
    "guided_search",
    "guided_share",
    "guided_noise_repeats",
    "guided_max_sweeps",
    "refine_start",
    "delivery_test",
    "late_retry_max",
    "finalist_noisy_extra",
    "delivery_fallbacks",
    "joint_tile_pairs",
)

# Keyword options of ``TuneConfig.from_env`` (besides the file triple and
# ``output_dir``), in the order of the former explicit signature.
FROM_ENV_OPTIONS: tuple[str, ...] = (
    "device_id",
    "budget",
    "early_stop_pct",
    "max_consecutive_non_improving",
    "method_timeout_s",
    "worker_timeout_s",
    "keep_attempt_output",
    "early_stop_enabled",
    "patience_after_threshold",
    "measurement_backend",
    "measurement_skill",
    "npu_cost_usd_per_s",
    "optuna_seed",
    "optuna_n_startup_trials",
    "optuna_multivariate",
    "worker_module",
    "option_level",
    "enable_sites",
    "disable_sites",
    "materialize_vec",
    "resolve_identifiers",
    "heuristic_tiles",
    "reuse",
    "checkpoint",
    "seed_config",
    "precheck",
    "max_unroll_product",
    *_FAILURE_HANDLING_OPTIONS,
)


def _from_env_main_fields(impl, golden, test, output_dir, opt: dict[str, Any]) -> dict[str, Any]:
    """Fields of ``from_env`` up to the pre-check settings (env lookups in the original order)."""
    spec = load_kernel(impl, golden, test)
    out_p = Path(output_dir).expanduser().resolve()
    dev_ids = _resolve_device_ids(opt.get("device_id"))
    fields: dict[str, Any] = {
        "spec": spec,
        "output_dir": out_p,
        "task": spec.name,
        "device_id": dev_ids[0],
        "device_ids": dev_ids,
    }
    fields.update(_early_stop_fields(opt.get("early_stop_enabled"), opt.get("patience_after_threshold")))
    fields.update(
        _measurement_fields(opt.get("measurement_backend"), opt.get("measurement_skill"), opt.get("npu_cost_usd_per_s"))
    )
    fields.update(
        _optuna_fields(opt.get("optuna_seed"), opt.get("optuna_n_startup_trials"), opt.get("optuna_multivariate"))
    )
    worker_module = opt.get("worker_module")
    if worker_module is None:
        worker_module = os.environ.get("PYPTO_OP_CONFIG_SEARCH_WORKER_MODULE", WORKER_MODULE_DEFAULT)
    option_level = opt.get("option_level")
    if option_level is None:
        option_level = os.environ.get("PYPTO_OP_CONFIG_SEARCH_OPTION_LEVEL", OPTION_LEVEL_DEFAULT)
    option_level = parse_option_level(option_level)
    fields.update(worker_module=worker_module, option_level=option_level)
    site_names = ("enable_sites", "disable_sites", "resolve_identifiers", "reuse", "heuristic_tiles")
    fields.update(_site_fields(*(opt.get(n) for n in site_names)))
    fields.update(_precheck_fields(opt.get("precheck"), opt.get("max_unroll_product")))
    return fields


def _from_env_search_fields(opt: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    """Fields of ``from_env`` after the pre-check settings: failure handling and budget."""
    out: dict[str, Any] = {}
    given = {name: opt.get(name) for name in _FAILURE_HANDLING_OPTIONS}
    out.update(_failure_handling_fields(fields.get("option_level"), fields.get("precheck"), given))
    budget_names = (
        "budget",
        "early_stop_pct",
        "max_consecutive_non_improving",
        "method_timeout_s",
        "worker_timeout_s",
        "keep_attempt_output",
    )
    out.update(_budget_fields(*(opt.get(n) for n in budget_names)))
    out["materialize_vec"] = opt.get("materialize_vec")
    checkpoint = opt.get("checkpoint")
    out["checkpoint"] = Path(checkpoint).expanduser() if checkpoint else None
    seed_config = opt.get("seed_config")
    out["seed_config"] = Path(seed_config).expanduser() if seed_config else None
    if out["seed_config"] is not None and not out["seed_config"].is_file():
        raise FileNotFoundError(f"--seed-config file not found: {out['seed_config']}")
    return out
