# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pre-compile feasibility checks for config-search candidates.

A candidate that breaks a rule the PyPTO compiler is known to enforce is
skipped before it is materialized, compiled or run: it costs no NPU time and
does not debit ``--budget``. The optimizer is told ``inf`` for it, exactly as
for a candidate that failed on the NPU.

Rules
-----
``cube_tile_relation``
    Copy of ``CheckCubeTiling`` / ``CheckL1L0Tile`` in
    ``framework/src/interface/operation/cube_operation_impl.cpp``: for every
    Cube callsite ``mL0 <= mL1``, ``kL0 <= kL1a``, ``kL0 <= kL1b`` and
    ``nL0 <= nL1``, each L1 value divisible by its L0 value
    (``MatmulErrorCode::ERR_CONFIG_TILE``). ``kL1b`` is the third element of
    the ``k`` list when the impl writes one; otherwise it equals ``kL1a``.
``cube_tile_alignment``
    Same function: ``kL0`` and ``nL0`` must be multiples of 16
    (``MatmulErrorCode::ERR_CONFIG_ALIGNMENT``).
``split_k_out_dtype``
    ``CheckGmAccumulationParam``: ``enable_split_k=True`` (GM accumulation)
    needs an FP32 or INT32 matmul output (``ERR_PARAM_MISMATCH``). Checked
    only when the consumer matmul writes its output dtype as a literal.
``unroll_product``
    Compile-time guard. Multiply the largest ``unroll_list`` factor of each
    ``pypto.loop`` across the kernel, including siblings, because each loop
    can increase compilation work. Reject products above ``max_unroll_product``
    while allowing the kernel's own unrolling. A nonpositive limit disables
    the guard.
``onchip_memory`` (opt-in, ``--oom-precheck``)
    The patched candidate source would overflow UB, L0A, L0B or L0C, or break
    the dtype-aware Cube alignment rule. Computed statically by
    :mod:`config_search.onchip_memory` (no kernel code is executed).
    This check runs on the patched source after the knob checks pass.

Values the check cannot know statically (``IMPL_VALUE`` tokens that are
function-local names, non-literal dtypes) are never treated as violations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .search_space import IMPL_VALUE, site_knob

RULE_CUBE_TILE_RELATION = "cube_tile_relation"
RULE_CUBE_TILE_ALIGNMENT = "cube_tile_alignment"
RULE_SPLIT_K_OUT_DTYPE = "split_k_out_dtype"
RULE_UNROLL_PRODUCT = "unroll_product"
RULE_ONCHIP_MEMORY = "onchip_memory"
RULES: tuple[str, ...] = (
    RULE_CUBE_TILE_RELATION,
    RULE_CUBE_TILE_ALIGNMENT,
    RULE_SPLIT_K_OUT_DTYPE,
    RULE_UNROLL_PRODUCT,
    RULE_ONCHIP_MEMORY,
)

# A source check gets the full candidate config and returns violations.
SourceCheck = Callable[[dict[str, Any]], list[tuple[str, str]]]

DEFAULT_MAX_UNROLL_PRODUCT = 256
# Output dtypes GM accumulation (split-K) accepts.
SPLIT_K_OUT_DTYPES: frozenset[str] = frozenset({"FP32", "INT32"})
CUBE_ALIGN = 16

_CUBE_AXES: tuple[str, ...] = (
    "cube_mL0",
    "cube_mL1",
    "cube_kL0",
    "cube_kL1",
    "cube_nL0",
    "cube_nL1",
)


@dataclass(frozen=True)
class CubeSite:
    """One ``set_cube_tile_shapes`` callsite of the materialized impl.

    ``impl`` maps each Cube axis knob to the int written there (``None`` when
    the token is not a literal). ``inserted`` marks a setter that
    materialization added: when a config requests nothing at such a site the
    patcher writes ``pass`` and the site is not checked. ``k_l1b`` is the
    third ``k`` element (``has_k_l1b`` False when the impl writes two).
    ``out_dtype`` is the consumer matmul's literal output dtype name
    (``"FP32"``, ``"BF16"``, ...) or None when not a literal. ``impl_split``
    is the ``enable_split_k`` the call carries when the config leaves it
    alone (None when not a literal).
    """

    index: int
    n_sites: int
    impl: dict[str, int | None] = field(default_factory=dict)
    inserted: bool = False
    has_k_l1b: bool = False
    k_l1b: int | None = None
    out_dtype: str | None = None
    impl_split: bool | None = False


@dataclass(frozen=True)
class LoopSite:
    """One ``pypto.loop`` callsite and the ``unroll_list`` the impl writes there."""

    index: int
    n_sites: int
    impl: Any = None  # list, None (absent) or IMPL_VALUE (non-literal)


@dataclass
class FeasibilityContext:
    """Per-kernel data for the pre-compile check: Cube and loop sites, the unroll limit and source checks."""
    cube: list[CubeSite] = field(default_factory=list)
    loops: list[LoopSite] = field(default_factory=list)
    max_unroll_product: int = DEFAULT_MAX_UNROLL_PRODUCT
    enabled: bool = True
    # Checks on the patched source, run in order after the knob rules pass;
    # the first one that reports a violation ends the check.
    source_checks: list[tuple[str, SourceCheck]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly summary of the context."""
        return {
            "enabled": self.enabled,
            "max_unroll_product": self.max_unroll_product,
            "cube_sites": len(self.cube),
            "loop_sites": len(self.loops),
            "cube_out_dtypes": [s.out_dtype for s in self.cube],
            "source_checks": [name for name, _fn in self.source_checks],
        }


def _as_int(v: Any) -> int | None:
    """Return ``v`` as an int when it is an int or a digit string (booleans excluded), else None."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


_MISSING = object()


def _site_value(cfg: dict[str, Any], base: str, index: int, n_sites: int) -> Any:
    """Same lookup as the patcher: suffixed key, else unsuffixed broadcast."""
    key = site_knob(base, index, n_sites)
    if key in cfg:
        return cfg[key]
    if base in cfg:
        return cfg[base]
    return _MISSING


def _requested(v: Any) -> bool:
    """A value that makes the patcher write a literal (not 'keep the impl')."""
    if v is _MISSING or v is None:
        return False
    return not (isinstance(v, str) and v == IMPL_VALUE)


def _l1_l0_ok(l0: int, l1: int) -> bool:
    """Return True when an L0 tile is positive, not above its L1 tile, and divides it."""
    return l0 > 0 and l0 <= l1 and l1 % l0 == 0


def _cube_values(cfg: dict[str, Any], site: CubeSite) -> tuple[dict[str, Any], Any, bool]:
    """Return (axis values, split-K flag, whether ``cfg`` requests any value) for one Cube site."""
    i, n = site.index, site.n_sites
    vals: dict[str, Any] = {}
    any_requested = False
    for axis in _CUBE_AXES:
        v = _site_value(cfg, axis, i, n)
        if _requested(v):
            any_requested = True
            vals[axis] = _as_int(v)
        else:
            vals[axis] = site.impl.get(axis)
    split = _site_value(cfg, "enable_split_k", i, n)
    if _requested(split):
        any_requested = True
        split = bool(split)
    else:
        split = site.impl_split
    return vals, split, any_requested


def _relation_reasons(vals: dict[str, Any], site: CubeSite) -> list[tuple[str, str]]:
    """Reasons for every L0/L1 pair of one Cube site that breaks the compiler's relation rule."""
    out: list[tuple[str, str]] = []
    k_l1b = site.k_l1b if site.has_k_l1b else vals["cube_kL1"]
    pairs = (
        ("mL0", vals["cube_mL0"], "mL1", vals["cube_mL1"]),
        ("kL0", vals["cube_kL0"], "kL1a", vals["cube_kL1"]),
        ("kL0", vals["cube_kL0"], "kL1b", k_l1b),
        ("nL0", vals["cube_nL0"], "nL1", vals["cube_nL1"]),
    )
    for n0, l0, n1, l1 in pairs:
        if l0 is None or l1 is None:
            continue
        if not _l1_l0_ok(int(l0), int(l1)):
            out.append(
                (
                    RULE_CUBE_TILE_RELATION,
                    f"cube site {site.index}: {n0}={l0}, {n1}={l1} " f"(need {n0} <= {n1} and {n1} % {n0} == 0)",
                )
            )
    return out


def _cube_reasons(cfg: dict[str, Any], site: CubeSite) -> list[tuple[str, str]]:
    """Reasons (rule, text) for every compiler rule that ``cfg`` breaks at one Cube site."""
    i = site.index
    vals, split, any_requested = _cube_values(cfg, site)
    if site.inserted and not any_requested:
        return []  # patched to ``pass``: no setter at this site
    out = _relation_reasons(vals, site)
    for name, v in (("kL0", vals["cube_kL0"]), ("nL0", vals["cube_nL0"])):
        if v is not None and int(v) % CUBE_ALIGN != 0:
            out.append((RULE_CUBE_TILE_ALIGNMENT, f"cube site {i}: {name}={v} not a multiple of {CUBE_ALIGN}"))
    if split is True and site.out_dtype is not None and site.out_dtype not in SPLIT_K_OUT_DTYPES:
        out.append(
            (
                RULE_SPLIT_K_OUT_DTYPE,
                f"cube site {i}: enable_split_k=True on a {site.out_dtype} "
                f"matmul output (GM accumulation needs FP32 or INT32)",
            )
        )
    return out


def _unroll_factor(v: Any, impl: Any) -> int:
    # Missing / IMPL_VALUE keep the impl's unroll_list; None strips it.
    """Return the largest positive unroll factor of one loop callsite (1 when none)."""
    if v is _MISSING or (isinstance(v, str) and v == IMPL_VALUE):
        v = impl
    if isinstance(v, (list, tuple)) and v:
        ints = [_as_int(x) for x in v]
        ints = [x for x in ints if x is not None and x > 0]
        return max(ints) if ints else 1
    return 1


def unroll_product(cfg: dict[str, Any], ctx: FeasibilityContext) -> int:
    """Product over all loop callsites of each loop's largest unroll factor."""
    prod = 1
    for s in ctx.loops:
        prod *= _unroll_factor(_site_value(cfg, "unroll_list", s.index, s.n_sites), s.impl)
    return prod


def check_candidate(
    cfg: dict[str, Any],
    ctx: FeasibilityContext | None,
) -> list[tuple[str, str]]:
    """List the (rule, reason) pairs for every rule that ``cfg`` breaks; an empty list means feasible."""
    if ctx is None or not ctx.enabled:
        return []
    out: list[tuple[str, str]] = []
    for site in ctx.cube:
        out.extend(_cube_reasons(cfg, site))
    if ctx.max_unroll_product > 0 and ctx.loops:
        prod = unroll_product(cfg, ctx)
        # The kernel's own unrolling is never rejected, however deep.
        limit = max(ctx.max_unroll_product, unroll_product({}, ctx))
        if prod > limit:
            out.append((RULE_UNROLL_PRODUCT, f"unroll factor product {prod} > {limit}"))
    if out:
        return out
    for _name, fn in ctx.source_checks:
        try:
            found = fn(cfg)
        except Exception:  # a checker bug never rejects or aborts
            found = []
        if found:
            return list(found)
    return out


def summarize(reasons: list[tuple[str, str]], limit: int = 300) -> str:
    """One-line ``precheck: ...`` text for logs and ledger errors."""
    text = "; ".join(r for _rule, r in reasons)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return f"precheck: {text}"
