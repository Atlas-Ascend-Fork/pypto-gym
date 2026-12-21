# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Full-row Vector tiles (full search): the length each tile call covers.

A full-row move sets the last tile axis directly to the traced row length.
For setters with four or more arguments, ``vec_n`` controls the third
argument, leaving the last axis outside the ordinary Vector coordinates.
Even when the axis has a knob, a stepwise search can stop short of a full row.

:func:`vec_site_rows` runs the on-chip-memory checker's interpreter over the
materialized kernel and returns, per Vector setter index, the largest extent of
the tile's last axis over the tensors of the tile's rank that Vector operations
read or write while that setter's tile is active (a setter in a helper function
counts every call). ``vec_full_row@i = True`` sets the i-th call's last
argument to that length (``tune_task.patching.patch._patch_vec_call``); a knob exists only
where the row is longer than the call's (resolved) last argument.
"""

from __future__ import annotations

import hashlib

from .onchip_memory.driver import trace
from .onchip_memory.interp.interpreter import Interp
from .onchip_memory.values import Ten

# Vector operations of the checker's event stream (Cube matmuls and assembles
# carry the active Vector tile too, but do not run under it).
_VECTOR_KINDS = frozenset(
    {"ew1", "ew2", "ews", "ewn", "cast", "full", "transpose", "concat", "reduce", "topk", "gather"}
)


def _is_int(value):
    """True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _digest(*parts):
    """Cache key: SHA-1 of the parts joined with NUL bytes."""
    return hashlib.sha1("\0".join(parts).encode("utf-8")).hexdigest()


class _RowInterp(Interp):
    """The checker's interpreter, also noting which setter line set the active tile."""

    def __init__(self):
        """Start with no tile setter seen and empty extent records."""
        super().__init__()
        self.vt_line = None
        self.rows: dict[int, int] = {}
        # setter line -> largest extent per tile position (two-knob moves)
        self.extents: dict[int, list[int]] = {}
        # Cube setter line -> largest matmul M / K / N under it (whole-axis moves)
        self.ct_line = None
        self.mkn: dict[int, dict[str, int]] = {}

    def pypto_call(self, path, name, a, kw, n, env):
        """Note the line of the tile setter being called, then interpret the call as usual."""
        if path == "pypto" and name == "set_vec_tile_shapes":
            self.vt_line = getattr(n, "lineno", None)
        if path == "pypto" and name == "set_cube_tile_shapes":
            self.ct_line = getattr(n, "lineno", None)
        return super().pypto_call(path, name, a, kw, n, env)

    def emit(self, kind, op, line, ins, outs, attrs):
        """Emit the event as usual and record matmul and Vector tile extents."""
        ev = super().emit(kind, op, line, ins, outs, attrs)
        if kind == "matmul" and self.ct_line is not None:
            self._note_matmul(attrs)
        if self.vt is None or self.vt_line is None or kind not in _VECTOR_KINDS:
            return ev
        self._note_tensors(ev, outs)
        return ev

    def _note_matmul(self, attrs):
        """Record the largest M / K / N of a matmul under the active Cube setter."""
        ext = self.mkn.setdefault(self.ct_line, {})
        for ax in ("M", "K", "N"):
            d = (attrs or {}).get(ax)
            if _is_int(d) and d > ext.get(ax.lower(), 0):
                ext[ax.lower()] = d

    def _note_tensors(self, ev, outs):
        """Record row length and per-position extents of the tensors a Vector op touches."""
        at = self.vt_line
        rank = len(self.vt)
        for t in list(ev.ins) + [o for o in outs if isinstance(o, Ten)]:
            shape = t.shape
            if shape is None or len(shape) != rank:
                continue
            d = shape[rank - 1]
            if _is_int(d) and d > self.rows.get(at, 0):
                self.rows[at] = d
            ext = self.extents.setdefault(at, [0] * rank)
            for p, dp in enumerate(shape):
                if _is_int(dp) and dp > ext[p]:
                    ext[p] = dp


_CACHE: dict[str, dict[int, int]] = {}
_EXT_CACHE: dict[str, dict[int, list[int]]] = {}
_MKN_CACHE: dict[str, dict[int, dict[str, int]]] = {}


def cube_site_extents(
    materialized: str, setter_lines: list[int], test_src: str | None = None, golden_src: str | None = None
) -> dict[int, dict[str, int]]:
    """Cube setter index -> {"m", "k", "n": largest matmul extent while its tile is active}
    (whole-axis moves; {} when the trace fails). ``setter_lines[i]`` is the 1-based
    line of the i-th ``set_cube_tile_shapes`` call of ``materialized``.
    """
    key = _digest(materialized, repr(setter_lines), test_src or "", golden_src or "")
    if key in _MKN_CACHE:
        return {k: dict(v) for k, v in _MKN_CACHE[key].items()}
    out: dict[int, dict[str, int]] = {}
    try:
        res = trace(materialized, test_src, golden_src, interp_cls=_RowInterp)
        mkn = getattr(res.get("interp"), "mkn", {}) if res.get("events") else {}
        for i, line in enumerate(setter_lines):
            if mkn.get(line):
                out[i] = {k: int(v) for k, v in mkn[line].items()}
    except Exception:  # a failed trace only means no whole-axis moves
        out = {}
    _MKN_CACHE[key] = {k: dict(v) for k, v in out.items()}
    return out


def vec_site_extents(
    materialized: str, setter_lines: list[int], test_src: str | None = None, golden_src: str | None = None
) -> dict[int, list[int]]:
    """Vector setter index -> largest extent per tile position of the tensors its tile covers
    ({} when the trace fails). Same trace as :func:`vec_site_rows`.
    """
    key = _digest(materialized, repr(setter_lines), test_src or "", golden_src or "")
    if key in _EXT_CACHE:
        return {k: list(v) for k, v in _EXT_CACHE[key].items()}
    out: dict[int, list[int]] = {}
    try:
        res = trace(materialized, test_src, golden_src, interp_cls=_RowInterp)
        ext = getattr(res.get("interp"), "extents", {}) if res.get("events") else {}
        for i, line in enumerate(setter_lines):
            if ext.get(line):
                out[i] = [int(x) for x in ext[line]]
    except Exception:  # a failed trace only means no extent-based moves
        out = {}
    _EXT_CACHE[key] = {k: list(v) for k, v in out.items()}
    return out


def vec_site_rows(
    materialized: str, setter_lines: list[int], test_src: str | None = None, golden_src: str | None = None
) -> dict[int, int]:
    """Vector setter index -> length its tile's last axis covers ({} when the trace fails).

    ``setter_lines[i]`` is the 1-based line of the i-th ``set_vec_tile_shapes``
    call of ``materialized``.
    """
    key = _digest(materialized, repr(setter_lines), test_src or "", golden_src or "")
    if key in _CACHE:
        return dict(_CACHE[key])
    out: dict[int, int] = {}
    try:
        res = trace(materialized, test_src, golden_src, interp_cls=_RowInterp)
        rows = getattr(res.get("interp"), "rows", {}) if res.get("events") else {}
        for i, line in enumerate(setter_lines):
            if rows.get(line):
                out[i] = int(rows[line])
    except Exception:  # a failed trace only means no full-row moves
        out = {}
    _CACHE[key] = dict(out)
    return out
