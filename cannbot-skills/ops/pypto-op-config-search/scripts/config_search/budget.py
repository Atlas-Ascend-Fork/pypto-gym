# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unified request / unique-candidate / NPU / valid-measurement budget."""

from __future__ import annotations

from typing import Any


class UniqueBudgetAccount:
    """Tracks optimizer requests vs. unique candidate evaluations.

    Budget stop uses **valid performance measurements** only. Patch / compile /
    correctness / measurement failures still occupy a unique config slot (so
    the space can exhaust) but do not debit ``--budget``.
    """

    def __init__(self, budget: int, space_size: int, *, request_cap: int | None = None):
        """Start an account with ``budget`` valid measurements and a space of ``space_size``.

        ``request_cap`` optionally limits the number of requests.
        """
        self.budget = max(0, int(budget))
        self.space_size = max(0, int(space_size))
        self.request_cap = request_cap
        self.requests_total = 0
        self.cache_hits = 0
        self.unique_evaluated = 0
        self.npu_executed = 0
        self.valid_measurements = 0
        self._seen: set[tuple[int, ...]] = set()
        self.full_space_exhausted = False

    def is_cache_hit(self, index_key: tuple[int, ...]) -> bool:
        """Return True when the config index was requested before."""
        return index_key in self._seen

    def record_request(self, index_key: tuple[int, ...]) -> bool:
        """Count a request; return True when the config is new (False for a cache hit)."""
        self.requests_total += 1
        if index_key in self._seen:
            self.cache_hits += 1
            return False
        self._seen.add(index_key)
        self.unique_evaluated += 1
        if self.space_size > 0 and self.unique_evaluated >= self.space_size:
            self.full_space_exhausted = True
        return True

    def record_evaluation(self, valid: bool) -> None:
        """Count an NPU execution and, when valid, a valid measurement."""
        self.npu_executed += 1
        if valid:
            self.valid_measurements += 1

    def adopt_reused(self, index_key: tuple[int, ...], valid: bool) -> bool:
        """Register a prior unique config without counting a new NPU request.

        Returns True when ``index_key`` was not already seen. Invalid reused
        trials still occupy the unique-config slot (do not re-try them) but
        do not debit ``--budget``.
        """
        if index_key in self._seen:
            return False
        self._seen.add(index_key)
        self.unique_evaluated += 1
        if self.space_size > 0 and self.unique_evaluated >= self.space_size:
            self.full_space_exhausted = True
        if valid:
            self.valid_measurements += 1
        return True

    def budget_reached(self) -> bool:
        """Return True when the valid-measurement budget is used up."""
        return self.valid_measurements >= self.budget

    def request_cap_reached(self) -> bool:
        """Return True when a request cap is set and reached."""
        return self.request_cap is not None and self.requests_total >= self.request_cap

    def should_stop(self) -> bool:
        """Return True when the budget, the request cap or the whole space is exhausted."""
        return self.budget_reached() or self.full_space_exhausted or self.request_cap_reached()

    def stop_reason(self) -> str:
        """Return the name of the reason to stop (empty when the search may go on)."""
        if self.full_space_exhausted:
            return "full_space_exhausted"
        if self.budget_reached():
            return "unique_evaluation_budget_reached"
        if self.request_cap_reached():
            return "request_cap_reached"
        return ""

    def to_dict(self) -> dict[str, Any]:
        """Return the counters as a JSON-friendly dict."""
        return {
            "evaluation_budget": self.budget,
            "request_cap": self.request_cap,
            "requests_total": self.requests_total,
            "cache_hits": self.cache_hits,
            "unique_candidates_evaluated": self.unique_evaluated,
            "npu_executed": self.npu_executed,
            "valid_measurements": self.valid_measurements,
            "full_space_exhausted": self.full_space_exhausted,
            "search_space_size": self.space_size,
        }
