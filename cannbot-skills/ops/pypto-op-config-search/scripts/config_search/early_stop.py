# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validated early-stop policy over unique valid DEVICE-SPAN measurements."""

from __future__ import annotations

import math


class EarlyStopState:
    """Tracks best-so-far + best-label and the early-stop decision tree.

    ``early_stop_pct <= 0`` (production default) disables the improvement
    threshold: there is no acceleration-percentage requirement, and the
    search spends its full budget (unless the consecutive-non-improving
    stop is armed separately).
    """

    def __init__(
        self,
        baseline_span: float,
        early_stop_pct: float,
        max_consecutive_non_improving: int,
        *,
        early_stop_enabled: bool = True,
        patience_after_threshold: int = 3,
    ):
        """Set the thresholds against ``baseline_span`` and start with no evaluation."""
        self.best = math.inf
        self.best_label: str | None = None
        self.consecutive_non_improving = 0
        self.threshold_met = False
        self.threshold_met_at: int | None = None
        self.evals = 0
        self.baseline = baseline_span
        self.early_stop_pct = early_stop_pct
        self.max_consecutive_non_improving = max_consecutive_non_improving
        self.early_stop_enabled = early_stop_enabled
        self.patience_after_threshold = patience_after_threshold
        self.stopped = False
        self.stop_reason = ""
        self.stopped_after_threshold_patience = False

    def update(self, obj: float, label: str | None = None) -> None:
        """Record one evaluation ``obj``; track the best, the non-improving streak and the threshold."""
        self.evals += 1
        if obj < self.best:
            self.best = obj
            self.best_label = label
            self.consecutive_non_improving = 0
            if not self.threshold_met and self.baseline > 0:
                imp = (self.baseline - obj) / self.baseline * 100.0
                # early_stop_pct <= 0 disables the improvement threshold
                # entirely (no acceleration-percentage requirement; the
                # search runs the full budget).
                if self.early_stop_pct > 0 and imp >= self.early_stop_pct:
                    self.threshold_met = True
                    self.threshold_met_at = self.evals
        else:
            self.consecutive_non_improving += 1

    def should_stop(self) -> bool:
        """Return True (and record why) when an early-stop rule fires."""
        if not self.early_stop_enabled:
            return False
        if self.threshold_met:
            if self.evals - self.threshold_met_at >= self.patience_after_threshold:
                if not self.stop_reason:
                    self.stop_reason = (
                        f"threshold met at candidate {self.threshold_met_at}, "
                        f"patience {self.patience_after_threshold} exhausted"
                    )
                self.stopped = True
                self.stopped_after_threshold_patience = True
                return True
            return False
        if self.max_consecutive_non_improving > 0 and (
            self.consecutive_non_improving >= self.max_consecutive_non_improving
        ):
            if not self.stop_reason:
                self.stop_reason = f"{self.max_consecutive_non_improving} consecutive non-improving"
            self.stopped = True
            return True
        return False
