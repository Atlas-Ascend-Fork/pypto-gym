# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Optuna distributions, the parameter codec and joint Cube knobs."""

from __future__ import annotations

import logging
import math
from typing import Any
from ....feasibility import CubeSite
from ....search_space import IMPL_VALUE, site_knob
from ...util import _impl_src_for
from ...patching.materialize import materialize_implicit_options
from ...patching.callsite_values import feasibility_context
from ...space.history import _from_str, _to_str
from ...space.resolved import _search_spec_for
from ...ledger_io.reuse import ReuseBundle, _ReusedPoint


def _add_reused_optuna_trials(
    study: Any,
    space: dict[str, list[Any]],
    bundle: ReuseBundle,
    codec: "_OptunaCodec | None" = None,
) -> None:
    """Replay reused configs into an Optuna study. Failures are non-fatal."""
    try:
        from optuna.trial import TrialState, create_trial

        if codec is None:
            codec = _OptunaCodec(space)
    except Exception:
        logging.getLogger(__name__).debug("Optional operation failed; keeping the existing fallback.", exc_info=True)
        return
    for point in bundle.points:
        params = codec.to_params(point.config)
        if params is None:
            continue
        value = point.span if math.isfinite(point.span) else float("inf")
        try:
            study.add_trial(
                create_trial(
                    state=TrialState.COMPLETE,
                    value=value,
                    params=params,
                    distributions={k: codec.distributions[k] for k in params},
                )
            )
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )
            continue


# (L0 knob, L1 knob, accepted (L0 value, L1 value) pairs) per joint Cube knob.
JointCubeKnobs = dict[str, tuple[str, str, list[tuple[Any, Any]]]]


def _joint_tile_value(v: Any, impl: int | None) -> int | None:
    """Int a Cube knob value stands for; None when not known statically."""
    if isinstance(v, str) and v == IMPL_VALUE:
        return impl
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def _l1_l0_pair_ok(l0: int | None, l1: int | None) -> bool:
    """Whether an (L0, L1) pair passes the Cube tiling rule (unknown values are never excluded)."""
    if l0 is None or l1 is None:
        return True  # unknown statically: never excluded
    return 0 < l0 <= l1 and l1 % l0 == 0


def _accepted_pairs(
    space: dict[str, list[Any]], site: CubeSite, ax: str, knobs: tuple[str, str]
) -> list[tuple[Any, Any]]:
    """The (L0, L1) value pairs of axis ``ax`` at ``site`` that the Cube tiling rule accepts."""
    k0, k1 = knobs
    impl0 = site.impl.get(f"cube_{ax}L0")
    impl1 = site.impl.get(f"cube_{ax}L1")
    fixed_l1b = site.k_l1b if (ax == "k" and site.has_k_l1b) else None
    pairs: list[tuple[Any, Any]] = []
    for a in space[k0]:
        l0 = _joint_tile_value(a, impl0)
        if fixed_l1b is not None and not _l1_l0_pair_ok(l0, fixed_l1b):
            continue
        for b in space[k1]:
            if _l1_l0_pair_ok(l0, _joint_tile_value(b, impl1)):
                pairs.append((a, b))
    return pairs


def cube_joint_knobs(
    space: dict[str, list[Any]],
    cube_sites: list[CubeSite],
) -> JointCubeKnobs:
    """Joint ``cube_{m,k,n}[@i]`` knobs over the (L0, L1) pairs the compiler accepts.

    Independent L0 and L1 draws can violate ``CheckCubeTiling`` (L0 <= L1,
    L1 % L0 == 0, also checked against a fixed ``kL1b`` for ``k``). A proposal
    must satisfy these constraints at every callsite.
    One categorical per axis over the accepted pairs keeps every feasible
    combination reachable -- any ratio, including 320 / 64 -- and makes the
    Cube rule hold by construction. Axes whose pairs all pass stay separate.
    """
    out: JointCubeKnobs = {}
    for site in cube_sites:
        for ax in ("m", "k", "n"):
            k0 = site_knob(f"cube_{ax}L0", site.index, site.n_sites)
            k1 = site_knob(f"cube_{ax}L1", site.index, site.n_sites)
            if k0 not in space or k1 not in space:
                continue
            pairs = _accepted_pairs(space, site, ax, (k0, k1))
            if pairs and len(pairs) < len(space[k0]) * len(space[k1]):
                out[site_knob(f"cube_{ax}", site.index, site.n_sites)] = (k0, k1, pairs)
    return out


class _OptunaCodec:
    """Search config <-> Optuna params.

    Plain knobs are one categorical each (values via :func:`_to_str`). A joint
    Cube knob (``--cube-joint-tiles``) is one categorical over ``"L0:L1"``
    strings and expands to both config keys, so configs, the ledger, the
    budget key and the patcher keep the original per-knob keys.
    """

    def __init__(self, space: dict[str, list[Any]], joint: JointCubeKnobs | None = None) -> None:
        """Build one categorical distribution per plain knob and per joint Cube knob."""
        from optuna.distributions import CategoricalDistribution

        self.space = space
        self.joint: JointCubeKnobs = dict(joint or {})
        consumed = {k for k0, k1, _p in self.joint.values() for k in (k0, k1)}
        self.plain = [k for k in space if k not in consumed]
        self.distributions: dict[str, Any] = {
            k: CategoricalDistribution([_to_str(v) for v in space[k]]) for k in self.plain
        }
        for name, (_k0, _k1, pairs) in self.joint.items():
            self.distributions[name] = CategoricalDistribution([self._pair(a, b) for a, b in pairs])

    @staticmethod
    def _pair(a: Any, b: Any) -> str:
        """The string of an (L0, L1) value pair."""
        return f"{_to_str(a)}:{_to_str(b)}"

    def to_cfg(self, params: dict[str, Any]) -> dict[str, Any]:
        """The search config for Optuna ``params`` (keys in space order)."""
        cfg: dict[str, Any] = {}
        for k in self.plain:
            cfg[k] = _from_str(params[k], k, self.space)
        for name, (k0, k1, _p) in self.joint.items():
            s0, s1 = str(params[name]).split(":", 1)
            cfg[k0] = _from_str(s0, k0, self.space)
            cfg[k1] = _from_str(s1, k1, self.space)
        return {k: cfg[k] for k in self.space}

    def to_params(self, cfg: dict[str, Any]) -> dict[str, str] | None:
        """Optuna params for ``cfg``; None when it is not a point of this space."""
        if any(k not in cfg for k in self.space):
            return None
        params = {k: _to_str(cfg[k]) for k in self.plain}
        for name, (k0, k1, _p) in self.joint.items():
            params[name] = self._pair(cfg[k0], cfg[k1])
        for k, v in params.items():
            if v not in self.distributions[k].choices:
                return None
        return params

    def summary(self) -> dict[str, Any]:
        """The codec's entries of the result JSON."""
        return {
            "optuna_dimensions": len(self.distributions),
            "cube_joint_knobs": {name: len(pairs) for name, (_a, _b, pairs) in self.joint.items()},
        }


def _cube_sites_for(tc: "TuneConfig") -> list[CubeSite]:
    """Cube callsites of the materialized impl (independent of ``precheck``)."""
    impl_src = _impl_src_for(tc)
    if impl_src is None:
        return []
    search_spec = _search_spec_for(tc.spec, tc)
    materialized = materialize_implicit_options(impl_src, search_spec)
    return feasibility_context(materialized, search_spec, resolve_idents=search_spec.resolve_identifiers).cube


def _tell_study(study: Any, trial: Any, value: float) -> None:
    """Report ``value`` for ``trial`` to ``study``; failures are ignored."""
    if study is None or trial is None:
        return
    try:
        study.tell(trial, float(value))
    except Exception:
        try:
            study.tell(int(getattr(trial, "number", trial)), float(value))
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )


def _observe_optuna(
    study: Any,
    space: dict[str, list[Any]],
    cfg: dict[str, Any],
    span: float,
    codec: "_OptunaCodec | None" = None,
) -> None:
    """Add a measured config to ``study`` as a completed trial (nothing for an empty space)."""
    if not space:
        return
    bundle = ReuseBundle()
    bundle.points.append(
        _ReusedPoint(
            index=(),
            config=dict(cfg),
            span=float(span),
            valid=math.isfinite(float(span)),
            source="live",
            raw={},
        )
    )
    _add_reused_optuna_trials(study, space, bundle, codec=codec)
