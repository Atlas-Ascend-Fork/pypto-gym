# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Interpreter core: state, variable environments, event emission and dispatch."""

from __future__ import annotations

import logging
import ast
from ..values import CTX, Event, Stop, Ten, UNK, dim
from ..shapes import _MISSING


class InterpCore(object):
    """Interpreter state, environments, event emission and the ``ev`` / ``exec_stmt`` dispatch."""

    def __init__(self):
        """Start with empty tile state, events and counters."""
        self.vt = None  # current vec tile (list of int|None) or None
        self.cube = None  # current cube tile ([m],[k],[n])
        self.events = []
        self.certain = True
        self.depth = 0
        self.kernel_calls = []  # captured jit-kernel calls: (name, args, kwargs)
        self.kernel_names = set()
        self.steps = 0
        self.max_steps = 400000
        self.loop_pass = 0
        self.warn = []

    # ------------------------------------------------------------------ utils
    def tick(self):
        """Count one step; stop the interpretation past the step limit."""
        self.steps += 1
        if self.steps > self.max_steps:
            raise Stop()

    def mk(self, shape, dtype, mem='ub', parent=None, host=False, line=0):
        """Create a tensor with dims normalised to ints/None."""
        if shape is not None:
            shape = [dim(d) for d in shape]
        return Ten(shape, dtype, mem, parent, host, line)

    # ------------------------------------------------------------- env helpers
    def lookup(self, name, env):
        """Value of a variable searched through the enclosing environments (``_MISSING`` when absent)."""
        fr = env
        while fr is not None:
            if name in fr['vars']:
                return fr['vars'][name]
            fr = fr.get('up')
        return None if False else _MISSING

    def assign(self, tgt, val, env):
        """Bind ``val`` to an assignment target (names, unpacking and subscript stores)."""
        if isinstance(tgt, ast.Name):
            env['vars'][tgt.id] = val
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            self._assign_unpack(tgt, val, env)
        elif isinstance(tgt, ast.Subscript):
            self._assign_subscript(tgt, val, env)
        # attribute targets are ignored

    # ---------------------------------------------------------------- emission
    def emit(self, kind, op, line, ins, outs, attrs):
        """Record an event with the active tiles and link it to its tensors."""
        ev = Event(
            kind,
            op,
            line,
            [t for t in ins if isinstance(t, Ten)],
            outs,
            list(self.vt) if self.vt is not None else None,
            [list(c) if c is not None else None for c in self.cube] if self.cube is not None else None,
            self.certain and self.loop_pass == 0,
            attrs,
        )
        ev.idx = len(self.events)
        ev.ctx = CTX[0]
        self.events.append(ev)
        seen = set()
        for t in ev.ins:
            if t.id in seen:
                continue
            seen.add(t.id)
            t.cons.append(ev)
        for o in outs:
            if isinstance(o, Ten):
                o.prod = ev
        return ev

    # ------------------------------------------------------------- expressions
    def ev(self, n, env):
        """Evaluate an expression node through its ``ev_<node>`` handler (UNK when there is none)."""
        self.tick()
        m = getattr(self, 'ev_' + type(n).__name__.lower(), None)
        if m is None:
            return UNK
        return m(n, env)

    # ------------------------------------------------------------ statements
    def run_body(self, body, env):
        """Execute a list of statements."""
        for s in body:
            self.tick()
            self.exec_stmt(s, env)

    def exec_stmt(self, s, env):
        """Execute a statement through its ``ex_<node>`` handler (ignored when there is none)."""
        m = getattr(self, 'ex_' + type(s).__name__.lower(), None)
        if m is not None:
            m(s, env)

    def _assign_unpack(self, tgt, val, env):
        """Unpack ``val`` into a tuple/list target (UNK for every part when it is unknown)."""
        vals = None
        if isinstance(val, (list, tuple)):
            vals = list(val)
        n = len(tgt.elts)
        star = [i for i, e in enumerate(tgt.elts) if isinstance(e, ast.Starred)]
        if vals is not None and not star and len(vals) == n:
            for e, v in zip(tgt.elts, vals):
                self.assign(e, v, env)
        else:
            for e in tgt.elts:
                self.assign(e.value if isinstance(e, ast.Starred) else e, UNK, env)

    def _assign_subscript(self, tgt, val, env):
        """Store into ``container[index]``: lists, dicts, and tensors (recorded as an assemble)."""
        cont = self.ev(tgt.value, env)
        idx = self.ev(tgt.slice, env) if not isinstance(tgt.slice, ast.Slice) else None
        if isinstance(cont, list) and isinstance(idx, int) and not isinstance(idx, bool):
            try:
                cont[idx] = val
            except Exception:
                logging.getLogger(__name__).debug(
                    "Optional operation failed; keeping the existing fallback.", exc_info=True
                )
        elif isinstance(cont, Ten) and not cont.host:
            # Subscript store into a tensor: record it as an assemble into that tensor.
            if isinstance(val, Ten):
                self.emit('assemble', 'ASSEMBLE', tgt.lineno, [val], [], {})
        elif isinstance(cont, dict):
            cont[idx] = val

    def _tilestate(self):
        """Copy of the active vector and cube tiles."""
        return (
            list(self.vt) if self.vt is not None else None,
            [list(c) if c is not None else None for c in self.cube] if self.cube is not None else None,
        )
