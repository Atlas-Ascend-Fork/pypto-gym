# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pre-compile candidate checks: on-chip memory rule and rejection statistics."""

from __future__ import annotations

import json
import random
from typing import Any, Callable
from ... import onchip_memory
from ...feasibility import RULE_ONCHIP_MEMORY, FeasibilityContext, check_candidate
from ...kernel import KernelInputs
from ...ledger import LEDGER_ERROR, LEDGER_OK, LEDGER_OOM, classify_attempt
from ...heuristic_tiles import heuristic_tile_config, heuristic_tiles_active, merge_heuristic_tiles
from ...search_space import ResolvedSpace
from ..settings.tune_config import TuneConfig
from ..settings.constants import PRECHECK_MAX_CONSECUTIVE_REJECTS, SOURCE_CHECK_CACHE_MAX
from ..util import _impl_src_for, _read_optional
from ..patching.materialize import materialize_implicit_options
from ..patching.patch import patch_impl_source


class _CandidateSource:
    """Patched candidate source, exactly as :func:`materialize_candidate` writes it.

    Memoized for repeated requests for the same config.
    """

    def __init__(self, tc: TuneConfig, impl_src: str) -> None:
        """Keep the impl template and the kernel spec; nothing is patched yet."""
        self.template = impl_src
        self.spec = tc.spec
        self._key: str | None = None
        self._src: str | None = None

    def __call__(self, cfg: dict[str, Any]) -> str | None:
        """The candidate source for ``cfg``, or None when patching fails."""
        key = _cfg_key(cfg)
        if key != self._key:
            self._key = key
            try:
                self._src = patch_impl_source(self.template, cfg, self.spec)
            except Exception:  # the evaluation reports it
                self._src = None
        return self._src


def _onchip_memory_check(
    tc: TuneConfig,
    source: _CandidateSource,
) -> Callable[[dict[str, Any]], list[tuple[str, str]]]:
    """``onchip_memory`` rule: static UB/L0 overflow of the patched source."""
    test_src = _read_optional(tc.generated_test_path)
    golden_src = _read_optional(tc.generated_golden_path)
    hw = tc.hardware.limits

    cache: dict[str, list[tuple[str, str]]] = {}

    def check(cfg: dict[str, Any]) -> list[tuple[str, str]]:
        """Memory-rule violations of ``cfg`` (at most three), cached by config."""
        key = _cfg_key(cfg)
        if key in cache:
            return list(cache[key])
        src = source(cfg)
        if src is None:
            return []
        out: list[tuple[str, str]] = []
        for v in onchip_memory.check(src, test_src, hw, golden_src)[:3]:
            if v.get("rule") == "cube_alignment":
                out.append((RULE_ONCHIP_MEMORY, f"line {v['line']}: Cube {v.get('detail', 'alignment')}"))
                continue
            op = v.get("for_op") or v.get("op")
            out.append(
                (
                    RULE_ONCHIP_MEMORY,
                    f"line {v['line']}: {op} needs {v['need_bytes']} B " f"of {v['mem']} > {v['limit']} B",
                )
            )
        if len(cache) < SOURCE_CHECK_CACHE_MAX:
            cache[key] = list(out)
        return out

    return check


def _cfg_key(cfg: dict[str, Any]) -> str:
    """A stable string key of ``cfg``."""
    return json.dumps(cfg, sort_keys=True, default=str)


class _PrecheckStats:
    """Counts of candidates the feasibility check kept off the NPU."""

    def __init__(self, ctx: FeasibilityContext | None, *, audit_rate: float = 0.0, seed: int = 0) -> None:
        """Start with zero counts; ``audit_rate`` is the share of memory rejects compiled anyway."""
        self.ctx = ctx
        self.rejected_sampled = 0
        self.skipped_seeds = 0
        self.in_a_row = 0
        self.by_rule: dict[str, int] = {}
        # Audit: a share of on-chip-memory rejects is compiled anyway and the
        # outcome recorded, to confirm the static rule against the compiler.
        self.audit_rate = max(0.0, float(audit_rate))
        self._audit_rng = random.Random(seed)
        self.audits: list[dict[str, Any]] = []

    @property
    def stalled(self) -> bool:
        """Whether too many candidates in a row were rejected."""
        return self.in_a_row >= PRECHECK_MAX_CONSECUTIVE_REJECTS

    def audit(self, reasons: list[tuple[str, str]]) -> bool:
        """True when this on-chip-memory reject should be compiled anyway."""
        if self.audit_rate <= 0 or not reasons:
            return False
        if any(rule != RULE_ONCHIP_MEMORY for rule, _text in reasons):
            return False
        return self._audit_rng.random() < self.audit_rate

    def uncount(self, reasons: list[tuple[str, str]]) -> None:
        """An audited candidate is compiled: it was not kept off the NPU."""
        for rule in {r for r, _text in reasons}:
            self.by_rule[rule] = max(0, self.by_rule.get(rule, 0) - 1)

    def record_audit(self, label: str, predicted: str, res: dict[str, Any]) -> None:
        """Store how an audited (compiled-anyway) reject turned out."""
        status = res.get("status") or classify_attempt(res)
        self.audits.append(
            {
                "label": label,
                "predicted": predicted,
                "status": status,
                # oom (memory) or error (alignment) confirms the rule; a valid
                # measurement is a false rejection; a timeout says nothing.
                "confirmed": status in (LEDGER_OOM, LEDGER_ERROR),
                "false_positive": status == LEDGER_OK,
                "error": str(res.get("error") or "")[:300],
            }
        )

    def reasons(self, cfg: dict[str, Any], kind: str | None) -> list[tuple[str, str]]:
        """The (rule, text) reasons to keep ``cfg`` off the NPU; counts them per rule."""
        # The kernel's own configuration is always measured.
        if self.ctx is None or kind == "baseline":
            return []
        found = check_candidate(cfg, self.ctx)
        for rule in {r for r, _text in found}:
            self.by_rule[rule] = self.by_rule.get(rule, 0) + 1
        return found

    def to_dict(self) -> dict[str, Any]:
        """The pre-check section of the result JSON."""
        out: dict[str, Any] = self.ctx.to_dict() if self.ctx is not None else {"enabled": False}
        out.update(
            {
                "rejected_sampled": self.rejected_sampled,
                "skipped_seeds": self.skipped_seeds,
                "rejected_by_rule": dict(sorted(self.by_rule.items())),
                "stalled": self.stalled,
            }
        )
        if self.audit_rate > 0 or self.audits:
            out["audit_rate"] = self.audit_rate
            out["audits"] = list(self.audits)
            out["audit_confirmed"] = sum(1 for a in self.audits if a["confirmed"])
            out["audit_false_positive"] = sum(1 for a in self.audits if a["false_positive"])
        return out


def _candidate_config(
    spec: KernelInputs,
    resolved: ResolvedSpace,
    cfg: dict[str, Any],
    tc: TuneConfig | None = None,
) -> dict[str, Any]:
    """Merge discovered baseline, expanded per-site baseline, and a trial config.

    When heuristic tiles are active, missing Cube/Vector knobs are filled
    from :func:`heuristic_tile_config`. A seed may override **one** tile
    axis (``{h/2, h, 2h}`` warmup); that sampled value is kept and
    broadcast to other callsites. Cube L1 follows L0.
    """
    out = {**spec.baseline_config, **resolved.baseline_config, **cfg}
    if tc is not None and heuristic_tiles_active(tc, resolved):
        src = _impl_src_for(tc) or ""
        if src:
            src = materialize_implicit_options(src, spec)
        counts = (resolved.provenance or {}).get("callsite_counts") or {}
        tiles = heuristic_tile_config(
            src, spec, cfg=out, n_cube=counts.get("cube"), n_vec=counts.get("vec"), hw=tc.hardware
        )
        out = merge_heuristic_tiles(out, tiles, sampled=cfg)
    return out
