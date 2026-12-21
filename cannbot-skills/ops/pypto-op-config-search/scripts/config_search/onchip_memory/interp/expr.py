# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Expression handlers of the interpreter."""

from __future__ import annotations

import ast
import operator
from ..values import DYN, Dtype, Marker, Mod, STAT, Stop, Sym, TORCH_DT, Ten, UNK, isnum
from ..tables import OPNAME
from ..shapes import _BADSL, _MISSING, _SliceUnknown, bshape
from ..builtins import BUILTIN_NAMES


_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda left, right: left in right,
    ast.NotIn: lambda left, right: left not in right,
}

_ARITH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _is_repeat(seq, count, op):
    """True when ``seq * count`` is a small non-negative list/tuple repetition."""
    if not isinstance(seq, (list, tuple)) or not isnum(count):
        return False
    if not isinstance(op, ast.Mult) or not isinstance(count, int):
        return False
    return count >= 0 and len(seq) * count < 100000


def _is_host(t):
    """True for a host tensor (None is not)."""
    return t is not None and t.host


def _host_binop_shape(ta, tb):
    """Broadcast shape of two host operands (either may be None)."""
    if ta and tb:
        return bshape(ta.shape if ta else None, tb.shape if tb else None)
    return (ta or tb).shape


def _seq_binop(op, a, b):
    """Result of ``a op b`` for list/tuple operands, or ``_MISSING`` when not a sequence operation."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and isinstance(op, ast.Add):
        return type(a)(list(a) + list(b)) if type(a) is type(b) else list(a) + list(b)
    if _is_repeat(a, b, op):
        return type(a)(list(a) * b)
    if _is_repeat(b, a, op):
        return type(b)(list(b) * a)
    return _MISSING


def _num_binop(op, a, b):
    """Result of ``a op b`` for two numbers, UNK when it fails or the operator is unsupported."""
    fn = _ARITH_OPS.get(type(op))
    if fn is None:
        return UNK
    try:
        r = fn(a, b)
    except Exception:
        return UNK
    if isinstance(op, ast.Pow) and not isnum(r):
        return UNK
    return r


def _mod_attr(mod, at):
    """Value of attribute ``at`` of the module-like value ``mod``."""
    path = mod.path
    if path == 'pypto':
        if at.startswith('DT_'):
            return Dtype(at[3:])
        if at == 'DYNAMIC':
            return DYN
        if at == 'STATIC':
            return STAT
    elif path in ('torch', 'torch_npu', 'np'):
        if at in TORCH_DT:
            return Dtype(TORCH_DT[at])
    elif path == 'math' and at == 'pi':
        return 3.141592653589793
    return Mod(path + '.' + at)


def _attr_shape(v, line):
    """``tensor.shape``: a tuple (host) or list with UNK for unknown dims."""
    if v.shape is None:
        return UNK
    sh = [d if d is not None else UNK for d in v.shape]
    return tuple(sh) if v.host else sh


def _attr_dtype(v, line):
    """``tensor.dtype`` as a Dtype value."""
    return Dtype(v.dtype) if v.dtype else UNK


def _attr_transposed(v, line):
    """``host_tensor.T``: the reversed-shape host tensor."""
    if not v.host:
        return UNK
    s = v.shape
    return Ten(list(reversed(s)) if s else None, v.dtype, 'ub', None, True, line)


def _attr_device(v, line):
    """``tensor.device`` is unknown."""
    return UNK


def _attr_ndim(v, line):
    """``tensor.ndim`` when the shape is known."""
    return len(v.shape) if v.shape is not None else UNK


_TEN_ATTRS = {
    'shape': _attr_shape,
    'dtype': _attr_dtype,
    'T': _attr_transposed,
    'device': _attr_device,
    'ndim': _attr_ndim,
}


def _seq_subscript(v, idx):
    """``v[idx]`` for a list/tuple with a slice or int index, UNK otherwise."""
    try:
        if isinstance(idx, slice):
            return v[idx]
        if isinstance(idx, int) and not isinstance(idx, bool):
            return v[idx]
    except Exception:
        return UNK
    return UNK


def _lo_is_origin(it):
    """True when an unknown slice starts at a known 0 (or omitted) lower bound."""
    return (it.lo is None or it.lo == 0) and not it.lo_bad


def _slice_len(it, d):
    """Length of slice ``it`` over a dim of extent ``d`` (None when unknown)."""
    if d is None:
        return None
    try:
        return len(range(*it.indices(d)))
    except Exception:
        return None


def _unknown_slice_len(it, d):
    """Length of a ``lo:hi`` slice with partly unknown parts over a dim of extent ``d``."""
    if d is not None and not it.lo_bad and not it.hi_bad:
        return None
    if it.hi_bad is False and it.hi is not None and _lo_is_origin(it):
        return it.hi if d is None else min(d, it.hi)
    return None


def _item_dims(it, d):
    """Output dims contributed by one index item over a dim of extent ``d``."""
    if isinstance(it, slice):
        return [_slice_len(it, d)]
    if isinstance(it, _SliceUnknown):
        return [_unknown_slice_len(it, d)]
    if isinstance(it, int) and not isinstance(it, bool):
        return []
    if isinstance(it, (Ten, Sym)) or it is None:
        return []
    return [None]


class ExprMixin(object):
    """Expression handlers ``ev_<node>`` and tensor indexing/arithmetic helpers."""

    def ev_constant(self, n, env):
        """Literal value."""
        return n.value

    def ev_name(self, n, env):
        """Value of a variable or builtin name (UNK when unknown)."""
        v = self.lookup(n.id, env)
        if v is not _MISSING:
            return v
        b = BUILTIN_NAMES.get(n.id)
        if b is not None:
            return b
        return UNK

    def ev_joinedstr(self, n, env):
        """f-strings are unknown."""
        return UNK

    def ev_list(self, n, env):
        """List display; starred parts are spliced when known."""
        out = []
        for e in n.elts:
            if isinstance(e, ast.Starred):
                v = self.ev(e.value, env)
                if isinstance(v, (list, tuple)):
                    out.extend(v)
                else:
                    out.append(UNK)
            else:
                out.append(self.ev(e, env))
        return out

    def ev_tuple(self, n, env):
        """Tuple display."""
        return tuple(self.ev_list(n, env))

    def ev_dict(self, n, env):
        """Dict display (unhashable keys are skipped)."""
        d = {}
        for k, v in zip(n.keys, n.values):
            if k is None:
                dv = self.ev(v, env)
                if isinstance(dv, dict):
                    d.update(dv)
                continue
            kk = self.ev(k, env)
            try:
                d[kk] = self.ev(v, env)
            except TypeError:
                pass
        return d

    def ev_listcomp(self, n, env):
        """List comprehension."""
        return self.comp(n, env, 'list')

    def ev_generatorexp(self, n, env):
        """Generator expression, evaluated as a list."""
        return self.comp(n, env, 'list')

    def comp(self, n, env, kind):
        """Evaluate a comprehension of the given kind over at most 64 items per generator."""
        sub = {'vars': {}, 'up': env}
        out = []

        def rec(gi):
            """Recurse over generator ``gi`` and collect element values."""
            if gi == len(n.generators):
                out.append(self.ev(n.elt, sub))
                return
            g = n.generators[gi]
            it = self.ev(g.iter, sub)
            if not isinstance(it, (list, tuple, range)):
                out.append(UNK)
                return
            for x in list(it)[:64]:
                self.assign(g.target, x, sub)
                ok = True
                for c in g.ifs:
                    cv = self.ev(c, sub)
                    if cv is False or cv == 0 and isnum(cv):
                        ok = False
                if ok:
                    rec(gi + 1)

        try:
            rec(0)
        except Stop:
            raise
        except Exception:
            return UNK
        return out

    def ev_dictcomp(self, n, env):
        """Dict comprehension over at most 64 items per generator."""
        sub = {'vars': {}, 'up': env}
        out = {}

        def rec(gi):
            """Recurse over generator ``gi`` and collect key/value pairs."""
            if gi == len(n.generators):
                try:
                    out[self.ev(n.key, sub)] = self.ev(n.value, sub)
                except TypeError:
                    pass
                return
            g = n.generators[gi]
            it = self.ev(g.iter, sub)
            if not isinstance(it, (list, tuple, range)):
                return
            for x in list(it)[:64]:
                self.assign(g.target, x, sub)
                rec(gi + 1)

        try:
            rec(0)
        except Stop:
            raise
        except Exception:
            return UNK
        return out

    def ev_ifexp(self, n, env):
        """Conditional expression; symbolic tests only yield a value when both arms agree."""
        t = self.ev(n.test, env)
        if isinstance(t, Sym) or isinstance(t, Ten):
            a = self.ev(n.body, env)
            b = self.ev(n.orelse, env)
            return a if a == b else UNK
        return self.ev(n.body, env) if t else self.ev(n.orelse, env)

    def ev_boolop(self, n, env):
        """and/or over values, decided when a concrete short-circuit exists."""
        vals = [self.ev(v, env) for v in n.values]
        if any(isinstance(v, (Sym, Ten)) for v in vals):
            # still decide when a concrete short-circuit exists
            if isinstance(n.op, ast.And) and any((not isinstance(v, (Sym, Ten))) and not v for v in vals):
                return False
            if isinstance(n.op, ast.Or) and any((not isinstance(v, (Sym, Ten))) and v for v in vals):
                return True
            return UNK
        if isinstance(n.op, ast.And):
            r = True
            for v in vals:
                r = v
                if not v:
                    return v
            return r
        r = False
        for v in vals:
            r = v
            if v:
                return v
        return r

    def ev_unaryop(self, n, env):
        """Unary not, minus, plus and invert."""
        v = self.ev(n.operand, env)
        if isinstance(n.op, ast.Not):
            if isinstance(v, (Sym, Ten)):
                return UNK
            return not v
        if isinstance(v, Ten):
            if isinstance(n.op, ast.USub) and not v.host:
                return self.unary_ten('neg', v, n.lineno)
            return Ten(v.shape, v.dtype, v.mem, None, v.host, n.lineno)
        if isnum(v):
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            if isinstance(n.op, ast.Invert) and isinstance(v, int):
                return ~v
        return UNK

    def ev_compare(self, n, env):
        """Chained comparison; UNK when an operand is symbolic or the operator unsupported."""
        left = self.ev(n.left, env)
        res = True
        for op, c in zip(n.ops, n.comparators):
            right = self.ev(c, env)
            if isinstance(left, (Sym, Ten, Marker)) or isinstance(right, (Sym, Ten, Marker)):
                return UNK
            fn = _CMP_OPS.get(type(op))
            if fn is None:
                return UNK
            try:
                r = fn(left, right)
            except Exception:
                return UNK
            if not r:
                res = False
            left = right
        return res

    def ev_binop(self, n, env):
        """Binary operation on evaluated operands."""
        a = self.ev(n.left, env)
        b = self.ev(n.right, env)
        return self.binop(n.op, a, b, n.lineno)

    def binop(self, op, a, b, line):
        """Apply binary operator ``op`` to two values (tensors, sequences or numbers)."""
        if isinstance(a, Ten) or isinstance(b, Ten):
            return self.ten_binop(op, a, b, line)
        seq = _seq_binop(op, a, b)
        if seq is not _MISSING:
            return seq
        if not (isnum(a) and isnum(b)):
            return UNK
        return _num_binop(op, a, b)

    def ten_binop(self, op, a, b, line):
        """Binary operation where at least one operand is a tensor."""
        name = OPNAME.get(type(op), 'add')
        ta = a if isinstance(a, Ten) else None
        tb = b if isinstance(b, Ten) else None
        host = _is_host(ta) or _is_host(tb)
        if isinstance(op, ast.MatMult):
            return Ten(None, None, 'ub', None, host, line)
        if host:
            sh = _host_binop_shape(ta, tb)
            return Ten(sh, (ta or tb).dtype, 'ub', None, True, line)
        return self.binary_ten(name, a, b, line)

    def ev_attribute(self, n, env):
        """Attribute access: module paths, dtypes and tensor properties."""
        v = self.ev(n.value, env)
        at = n.attr
        if isinstance(v, Mod):
            return _mod_attr(v, at)
        if isinstance(v, Ten):
            handler = _TEN_ATTRS.get(at)
            return handler(v, n.lineno) if handler is not None else UNK
        return UNK

    def ev_subscript(self, n, env):
        """Subscript of a list, tuple, dict or tensor."""
        v = self.ev(n.value, env)
        if isinstance(n.slice, ast.Slice):
            idx = self.sl(n.slice, env)
        elif isinstance(n.slice, ast.Tuple):
            idx = tuple(self.sl(e, env) if isinstance(e, ast.Slice) else self.ev(e, env) for e in n.slice.elts)
        else:
            idx = self.ev(n.slice, env)
        if isinstance(v, (list, tuple)):
            return _seq_subscript(v, idx)
        if isinstance(v, dict):
            try:
                return v.get(idx, UNK)
            except TypeError:
                return UNK
        if isinstance(v, Ten):
            return self.ten_getitem(v, idx, n.lineno)
        return UNK

    def sl(self, s, env):
        """Evaluate a slice node to a slice or an unknown-slice marker."""
        lo = self.ev(s.lower, env) if s.lower is not None else None
        hi = self.ev(s.upper, env) if s.upper is not None else None
        st = self.ev(s.step, env) if s.step is not None else None

        def fix(x):
            """Keep an int (or None), mark anything else as a bad slice part."""
            return x if (x is None or (isinstance(x, int) and not isinstance(x, bool))) else _BADSL

        lo, hi, st = fix(lo), fix(hi), fix(st)
        if lo is _BADSL or hi is _BADSL or st is _BADSL:
            return _SliceUnknown(None if lo is _BADSL else lo, None if hi is _BADSL else hi, lo is _BADSL, hi is _BADSL)
        return slice(lo, hi, st)

    def ten_getitem(self, t, idx, line):
        """Shape of ``t[idx]`` as a view tensor."""
        if t.shape is None:
            return Ten(None, t.dtype, t.mem, t, t.host, line)
        if not isinstance(idx, tuple):
            idx = (idx,)
        shape = list(t.shape)
        out = []
        di = 0
        for it in idx:
            if it is Ellipsis:
                keep = len(shape) - di - (len(idx) - idx.index(Ellipsis) - 1)
                out.extend(shape[di:di + keep])
                di += keep
                continue
            if di >= len(shape):
                break
            out.extend(_item_dims(it, shape[di]))
            di += 1
        out.extend(shape[di:])
        nt = Ten(out, t.dtype, t.mem, t, t.host, line)
        return nt
