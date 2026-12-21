# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Default values, level presets, measurement backends and method selection."""

from __future__ import annotations

from typing import Any


# --------------------------------------------------------------------------- #
# Optimizer-hyperparameter defaults (no hidden literals).
# --------------------------------------------------------------------------- #
OPTUNA_SEED_DEFAULT = 42


# Default budget is 4; startup must be strictly below budget for TPE to start.
OPTUNA_N_STARTUP_TRIALS_DEFAULT = 2


# Optimizer proposal ceiling. Eight trials per grid point is correct for a
# 40-point grid; it is a hang (and silent: no further prints) on a
# million-point grid because invalid candidates never debit --budget.
OPTUNA_N_TRIALS_CAP = 2048


WORKER_TIMEOUT_S_DEFAULT = 300.0


KEEP_ATTEMPT_OUTPUT_DEFAULT = False


# Sampled candidates rejected by the pre-compile feasibility check in a row
# before the optimizer gives up (the feasible part of the space is exhausted
# or too small for the sampler to find).
PRECHECK_MAX_CONSECUTIVE_REJECTS = 2000


ATTEMPT_LABEL_DIGITS = 4


# Delay between the metrics.json write and the worker kill when
# --kill-after-metrics-s is on and the worker has not exited by itself.
WORKER_POLL_S = 0.5


# Source-check verdicts remembered per config (TPE re-proposes points).
SOURCE_CHECK_CACHE_MAX = 20000


# Option-level 5 defaults. Explicit flags and environment variables take precedence.
LEVEL5_FAILURE_HANDLING: dict[str, Any] = {
    "oom_precheck": True,
    "oom_audit_rate": 0.05,
    "accept_late_metrics": True,
    "kill_after_metrics_s": 2.0,
    "cube_joint_tiles": True,
}


# Level 6 also remeasures the top candidates.
LEVEL6_EXTRAS: dict[str, Any] = {
    "finalist_top_k": 3,
    "finalist_remeasures": 2,
}


NO_FAILURE_HANDLING: dict[str, Any] = {
    "oom_precheck": False,
    "oom_audit_rate": 0.0,
    "accept_late_metrics": False,
    "kill_after_metrics_s": -1.0,
    "cube_joint_tiles": False,
    "finalist_top_k": 0,
    "finalist_remeasures": 2,
    "guided_search": False,
    "guided_share": 0.7,
    "guided_noise_repeats": 0,
    "guided_max_sweeps": 2,
    "refine_start": 0.0,
    "delivery_test": False,
    "late_retry_max": 0,
    "finalist_noisy_extra": 0,
    "delivery_fallbacks": 0,
    "joint_tile_pairs": 0,
}


# The full search: level 5's failure
# handling WITHOUT the joint Cube knob for TPE (it made TPE re-draw 8-10 Cube
# axes per candidate and lost sparse / mha_grad; Cube pairs are now explored by
# the guided search one axis at a time), with finalist re-measurement,
# and with the guided search (config_search.guided_search) before TPE.
FULL_SEARCH_SETTINGS: dict[str, Any] = {
    **LEVEL5_FAILURE_HANDLING,
    "cube_joint_tiles": False,
    "finalist_top_k": 3,
    "finalist_remeasures": 2,
    "guided_search": True,
    # Cap the guided phase. A sweep without an improvement can end it earlier.
    "guided_share": 0.8,
    # Estimate timing noise before accepting small improvements.
    "guided_noise_repeats": 2,
    # Leave room for TPE to explore individual settings before refinement.
    "guided_max_sweeps": 1,
    "refine_start": 0.85,
    # The finalist step runs the op's own test file (golden on the NPU
    # first, every test case) on its pick before delivering it (config_search.delivery_test).
    "delivery_test": True,
    # The refinement first re-applies up to 6 guided tile moves that
    # were rejected as near misses or timed out to the best candidate
    # (guided_search.LATE_NEAR_MISS), and noisy finalists get 2 more re-measure rounds.
    "late_retry_max": 6,
    "finalist_noisy_extra": 2,
    # If all faster finalists fail but the original passes, test alternatives
    # far enough from each failure to avoid repeating the same configuration.
    "delivery_fallbacks": 4,
    # Maximum number of tile-constant pairs to explore in source order.
    "joint_tile_pairs": 3,
}


# --------------------------------------------------------------------------- #
# Measurement backend selection.
# --------------------------------------------------------------------------- #
SUPPORTED_MEASUREMENT_BACKENDS = ("perf-analyzer",)


MEASUREMENT_BACKEND_DEFAULT = "perf-analyzer"


MEASUREMENT_SKILL_DEFAULT = "perf-analyzer"


MEASUREMENT_PROVENANCE_FIELDS = (
    "measurement_skill",
    "measurement_backend",
    "measurement_contract",
    "measurement_objective",
    "measurement_entrypoint",
    "measurement_artifact_path",
)


