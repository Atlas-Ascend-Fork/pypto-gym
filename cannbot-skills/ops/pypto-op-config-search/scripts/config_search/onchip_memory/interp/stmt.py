# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Statement handlers of the interpreter."""

from __future__ import annotations

import ast
from ..values import CTX, Fn, Marker, Mod, Sym, Ten, UNK, _Return, dim
from ..shapes import _MISSING


def _loop_count(a):
    """Trip count of ``pypto.loop(n)`` / ``(start, stop[, step])`` arguments (None when unknown)."""
    cnt = None
    try:
        if len(a) == 1:
            cnt = dim(a[0])
        elif len(a) >= 2:
            st = dim(a[2]) if len(a) > 2 else 1
            if dim(a[0]) is not None and dim(a[1]) is not None and st:
                cnt = max(0, -(-(dim(a[1]) - dim(a[0])) // st))
    except Exception:
        cnt = None
    return cnt


class StmtMixin(object):
    """Statement handlers ``ex_<node>``, including ``pypto.loop`` tracing."""

    def ex_expr(self, s, env):
        """Expression statement."""
        self.ev(s.value, env)

    def ex_assign(self, s, env):
        """Assignment to one or more targets."""
        v = self.ev(s.value, env)
        for t in s.targets:
            self.assign(t, v, env)

    def ex_annassign(self, s, env):
        """Annotated assignment."""
        if s.value is not None:
            self.assign(s.target, self.ev(s.value, env), env)

    def ex_augassign(self, s, env):
        """Augmented assignment."""
        tgt = s.target
        if isinstance(tgt, ast.Name):
            cur = self.lookup(tgt.id, env)
            cur = UNK if cur is _MISSING else cur
        else:
            try:
                cur = (
                    self.ev(tgt, env)
                    if not isinstance(tgt, ast.Subscript)
                    else self.ev(ast.Subscript(value=tgt.value, slice=tgt.slice, ctx=ast.Load()), env)
                )
            except Exception:
                cur = UNK
        rhs = self.ev(s.value, env)
        new = self.binop(s.op, cur, rhs, s.lineno)
        self.assign(tgt, new, env)

    def ex_return(self, s, env):
        """Return statement (raises the return signal)."""
        raise _Return(self.ev(s.value, env) if s.value is not None else None)

    def ex_functiondef(self, s, env):
        """Function definition binds a closure."""
        env['vars'][s.name] = Fn(s, env)

    ex_asyncfunctiondef = ex_functiondef

    def ex_with(self, s, env):
        """With statement: bind the targets and run the body."""
        for it in s.items:
            v = self.ev(it.context_expr, env)
            if it.optional_vars is not None:
                self.assign(it.optional_vars, v, env)
        self.run_body(s.body, env)

    def ex_try(self, s, env):
        """Try statement: run the body and the finally part."""
        self.run_body(s.body, env)
        self.run_body(s.finalbody, env)

    def ex_assert(self, s, env):
        """Assertions are ignored."""
        pass

    def ex_if(self, s, env):
        """If statement; undecidable tests run both branches as uncertain."""
        t = self.ev(s.test, env)
        if isinstance(t, (Sym, Ten, Marker)):
            old = self.certain
            self.certain = False
            self.run_body(s.body, env)
            self.run_body(s.orelse, env)
            self.certain = old
        elif t:
            self.run_body(s.body, env)
        else:
            self.run_body(s.orelse, env)

    def is_pypto_loop(self, it):
        """True for a ``<module>.loop*(...)`` call used as a for-loop iterable."""
        return isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr.startswith('loop')

    def ex_for(self, s, env):
        """Run a for loop: ``pypto.loop`` is traced symbolically, other loops over known items."""
        if self.is_pypto_loop(s.iter):
            self._ex_pypto_loop(s, env)
            return
        it = self.ev(s.iter, env)
        if isinstance(it, range):
            it = list(it)
        if isinstance(it, (list, tuple)):
            seq = list(it)
            if len(seq) > 16:
                seq = seq[:2] + seq[-1:]
            for x in seq:
                self.assign(s.target, x, env)
                self.run_body(s.body, env)
            self.run_body(s.orelse, env)
        else:
            old = self.certain
            self.certain = False
            self.assign(s.target, UNK, env)
            self.run_body(s.body, env)
            self.certain = old

    def ex_while(self, s, env):
        """While loops run the body once, uncertain."""
        old = self.certain
        self.certain = False
        self.run_body(s.body, env)
        self.certain = old

    def ex_import(self, s, env):
        """Import statement binds the known modules."""
        for a in s.names:
            nm = (a.asname or a.name).split('.')[0]
            root = a.name.split('.')[0]
            if root in ('pypto', 'torch', 'math', 'torch_npu'):
                env['vars'][nm] = Mod(root if not a.asname else a.name)
                if a.asname:
                    env['vars'][nm] = Mod(root)
            elif root == 'numpy':
                env['vars'][nm] = Mod('np')

    def ex_importfrom(self, s, env):
        """``from`` imports are bound by the module loader."""
        pass

    def _ex_pypto_loop(self, s, env):
        """Trace the body of a ``pypto.loop`` (a second pass when the tile state changes)."""
        a, kw = self.args(s.iter, env)
        self.assign(s.target, UNK, env)
        cnt = _loop_count(a)
        saved_ctx = CTX[0]
        CTX[0] = saved_ctx + (id(s),)
        try:
            st0 = self._tilestate()
            self.run_body(s.body, env)
            st1 = self._tilestate()
            # a second pass is only needed when the tile state at the end of the body differs from the
            # state at its start (the next iteration then starts with the leftover state); its events
            # are only certain when the loop is known to run >= 2 times
            if st0 != st1 and (cnt is None or cnt >= 2):
                old_lp = self.loop_pass
                if cnt is None:
                    self.loop_pass = 1
                self.run_body(s.body, env)
                self.loop_pass = old_lp
        finally:
            CTX[0] = saved_ctx
