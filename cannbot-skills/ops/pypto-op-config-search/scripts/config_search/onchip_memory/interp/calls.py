# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Call handlers of the interpreter (user functions, methods, host, numpy, torch, pypto)."""

from __future__ import annotations

import logging
import ast
from ..values import Dtype, Fn, Mod, Stop, Ten, UNK, _Return, dim, isnum, prod
from ..tables import BINARY, REDUCE, UNARY
from ..shapes import _MISSING, _is_jit, bshape, matmul_shape
from ..builtins import BUILTIN_NAMES


_NOHIT = object()


def _safe_index(base, a):
    """``base.index(a[0])`` or UNK when it raises."""
    try:
        return base.index(a[0])
    except Exception:
        return UNK


def _list_append(base, a):
    """Model ``list.append``."""
    if not a:
        return UNK
    base.append(a[0])
    return None


def _list_extend(base, a):
    """Model ``list.extend`` with a known list/tuple."""
    if not (a and isinstance(a[0], (list, tuple))):
        return UNK
    base.extend(a[0])
    return None


def _list_insert(base, a):
    """Model ``list.insert`` with a known int position."""
    if not (len(a) == 2 and isinstance(a[0], int)):
        return UNK
    base.insert(a[0], a[1])
    return None


def _list_pop(base, a):
    """Model ``list.pop`` (only int arguments are used)."""
    try:
        return base.pop(*[x for x in a if isinstance(x, int)])
    except Exception:
        return UNK


def _list_copy(base, a):
    """Model ``list.copy``."""
    return list(base)


def _list_index(base, a):
    """Model ``list.index``."""
    if not a:
        return UNK
    return _safe_index(base, a)


_LIST_METHODS = {
    'append': _list_append,
    'extend': _list_extend,
    'insert': _list_insert,
    'pop': _list_pop,
    'copy': _list_copy,
    'index': _list_index,
}


def _dict_get(base, a):
    """Model ``dict.get``."""
    try:
        return base.get(a[0], a[1] if len(a) > 1 else None)
    except Exception:
        return UNK


def _dict_items(base, a):
    """Model ``dict.items`` as a list."""
    return list(base.items())


def _dict_keys(base, a):
    """Model ``dict.keys`` as a list."""
    return list(base.keys())


def _dict_values(base, a):
    """Model ``dict.values`` as a list."""
    return list(base.values())


def _dict_update(base, a):
    """Model ``dict.update`` with a known dict."""
    if not (a and isinstance(a[0], dict)):
        return UNK
    base.update(a[0])
    return None


_DICT_METHODS = {
    'get': _dict_get,
    'items': _dict_items,
    'keys': _dict_keys,
    'values': _dict_values,
    'update': _dict_update,
}


def _divides(total, known):
    """True when ``known`` is positive and divides ``total``."""
    return known > 0 and total % known == 0


def resolve_reshape(old, dims):
    """Concrete dims of a reshape of shape ``old`` to ``dims`` (one -1 is inferred)."""
    dims = list(dims)
    out = []
    unk_i = None
    for i, d in enumerate(dims):
        dd = dim(d)
        if dd == -1:
            unk_i = i
            out.append(None)
        else:
            out.append(dd)
    if unk_i is not None and old is not None and all(x is not None for x in old):
        known = prod([x for j, x in enumerate(out) if j != unk_i])
        tot = prod(old)
        if known and tot is not None and _divides(tot, known):
            out[unk_i] = tot // known
    return out


# ------------------------------------------------------------ host tensor methods
def _host_mk(t, line, shape, dtype=None):
    """Host tensor of ``shape`` (dtype defaults to that of ``t``)."""
    return Ten(shape, dtype or t.dtype, 'ub', None, True, line)


def _host_default(line):
    """Host tensor with unknown shape and dtype."""
    return Ten(None, None, 'ub', None, True, line)


def _dims_arg(a):
    """Dims given either as one list/tuple argument or as separate arguments."""
    return a[0] if (len(a) == 1 and isinstance(a[0], (list, tuple))) else list(a)


_HOST_FIXED_DTYPE = {'float': 'FP32', 'half': 'FP16', 'bfloat16': 'BF16', 'int': 'INT32', 'long': 'INT64'}


def _h_keep(t, name, a, kw, line):
    """Methods that keep the shape and possibly change the dtype."""
    d = t.dtype
    if name in _HOST_FIXED_DTYPE:
        d = _HOST_FIXED_DTYPE[name]
    elif name in ('to', 'type'):
        dd = [x for x in list(a) + list(kw.values()) if isinstance(x, Dtype)]
        if dd:
            d = dd[0]
    return _host_mk(t, line, t.shape, d)


def _h_reshape(t, name, a, kw, line):
    """reshape / view / expand / repeat."""
    return _host_mk(t, line, resolve_reshape(t.shape, _dims_arg(a)))


def _h_transpose(t, name, a, kw, line):
    """transpose of two int dims."""
    sh = t.shape
    if not (len(a) >= 2 and sh is not None):
        return _host_default(line)
    i, j = a[0], a[1]
    if isinstance(i, int) and isinstance(j, int):
        s = list(sh)
        try:
            s[i], s[j] = s[j], s[i]
            return _host_mk(t, line, s)
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )
    return _host_mk(t, line, None)


def _h_permute(t, name, a, kw, line):
    """permute with known dims."""
    sh = t.shape
    if sh is None:
        return _host_default(line)
    dims = _dims_arg(a)
    try:
        return _host_mk(t, line, [sh[d] for d in dims])
    except Exception:
        return _host_mk(t, line, None)


def _h_unsqueeze(t, name, a, kw, line):
    """unsqueeze at an int position."""
    sh = t.shape
    if not (sh is not None and a and isinstance(a[0], int)):
        return _host_default(line)
    s = list(sh)
    d = a[0] if a[0] >= 0 else len(s) + 1 + a[0]
    s.insert(d, 1)
    return _host_mk(t, line, s)


def _h_squeeze(t, name, a, kw, line):
    """squeeze one dim or all size-1 dims."""
    sh = t.shape
    if sh is None:
        return _host_default(line)
    if a and isinstance(a[0], int):
        s = list(sh)
        d = a[0] if a[0] >= 0 else len(s) + a[0]
        if 0 <= d < len(s) and s[d] == 1:
            s.pop(d)
        return _host_mk(t, line, s)
    return _host_mk(t, line, [d for d in sh if d != 1])


def _h_dim(t, name, a, kw, line):
    """Number of dims."""
    sh = t.shape
    return len(sh) if sh is not None else UNK


def _h_size(t, name, a, kw, line):
    """size() / size(i)."""
    sh = t.shape
    if sh is None:
        return UNK
    if a and isinstance(a[0], int):
        try:
            v = sh[a[0]]
            return v if v is not None else UNK
        except Exception:
            return UNK
    return tuple(d if d is not None else UNK for d in sh)


def _h_numel(t, name, a, kw, line):
    """Element count when known."""
    sh = t.shape
    p = prod(sh) if sh is not None else None
    return p if p is not None else UNK


def _h_true(t, name, a, kw, line):
    """Methods answering True (is_contiguous)."""
    return True


def _h_unknown(t, name, a, kw, line):
    """Methods answering an unknown scalar (item)."""
    return UNK


def _h_reduce(t, name, a, kw, line):
    """Reductions over an optional int dim."""
    sh = t.shape
    if sh is None:
        return _host_default(line)
    d = kw.get('dim', a[0] if a else None)
    kd = kw.get('keepdim', kw.get('keepdims', False)) is True
    if isinstance(d, int):
        ax = d if d >= 0 else len(sh) + d
        s2 = list(sh)
        if 0 <= ax < len(s2):
            s2[ax:ax + 1] = [1] if kd else []
            return _host_mk(t, line, s2)
    return _host_mk(t, line, None)


def _h_matmul(t, name, a, kw, line):
    """matmul with a known tensor operand."""
    if not (a and isinstance(a[0], Ten)):
        return _host_default(line)
    return _host_mk(t, line, matmul_shape(t.shape, a[0].shape))


def _h_softmax(t, name, a, kw, line):
    """softmax keeps the shape."""
    return _host_mk(t, line, t.shape)


_HOST_KEEP_NAMES = (
    'contiguous', 'cpu', 'float', 'half', 'bfloat16', 'abs', 'clamp_', 'clamp', 'uniform_', 'normal_',
    'clone', 'detach', 'npu', 'cuda', 'copy_', 'fill_', 'zero_', 'neg', 'exp', 'sqrt', 'sigmoid', 'sin',
    'cos', 'square', 'relu', 'to', 'type', 'int', 'long', 'double',
)

_HOST_METHODS = {name: _h_keep for name in _HOST_KEEP_NAMES}
_HOST_METHODS.update({
    'reshape': _h_reshape,
    'view': _h_reshape,
    'expand': _h_reshape,
    'repeat': _h_reshape,
    'transpose': _h_transpose,
    'permute': _h_permute,
    'unsqueeze': _h_unsqueeze,
    'squeeze': _h_squeeze,
    'dim': _h_dim,
    'size': _h_size,
    'numel': _h_numel,
    'is_contiguous': _h_true,
    'item': _h_unknown,
    'max': _h_reduce,
    'amax': _h_reduce,
    'min': _h_reduce,
    'amin': _h_reduce,
    'sum': _h_reduce,
    'mean': _h_reduce,
    'matmul': _h_matmul,
    'softmax': _h_softmax,
})


def _np_cumsum(name, a):
    """np.cumsum of a known list."""
    if not (a and isinstance(a[0], (list, tuple))):
        return UNK
    out = []
    acc = 0
    for x in a[0]:
        if isnum(x) and isnum(acc):
            acc = acc + x
        else:
            acc = UNK
        out.append(acc)
    return out


def _np_prod(name, a):
    """np.prod of a known list of numbers."""
    if not (a and isinstance(a[0], (list, tuple))):
        return UNK
    p = 1
    for x in a[0]:
        if not isnum(x):
            return UNK
        p *= x
    return p


def _np_arange(name, a):
    """np.arange with int arguments."""
    if not (a and all(isinstance(x, int) for x in a)):
        return UNK
    return list(range(*a))


def _np_round(name, a):
    """np.ceil / np.floor of a number."""
    if not (a and isnum(a[0])):
        return UNK
    import math

    return int(getattr(math, name)(a[0]))


_NP_CALLS = {'cumsum': _np_cumsum, 'prod': _np_prod, 'arange': _np_arange, 'ceil': _np_round, 'floor': _np_round}


# ------------------------------------------------------------ torch calls
def _torch_mk(line, shape, dtype=None):
    """Host tensor produced by a torch call."""
    return Ten(shape, dtype, 'ub', None, True, line)


def _t_creation(call, name, a, kw, dt, line):
    """randn / rand / empty / zeros / ones with dims as arguments."""
    dims = a
    if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
        dims = dims[0]
    if isinstance(kw.get('size'), (list, tuple)):
        dims = kw['size']
    return _torch_mk(line, resolve_reshape(None, [d for d in dims]), dt)


def _t_randint(call, name, a, kw, dt, line):
    """randint: the size is the first list/tuple argument."""
    dims = [x for x in a if isinstance(x, (list, tuple))]
    dims = dims[0] if dims else None
    return _torch_mk(line, resolve_reshape(None, dims) if dims is not None else None, dt)


def _t_full(call, name, a, kw, dt, line):
    """full: the size is the first argument."""
    dims = a[0] if a and isinstance(a[0], (list, tuple)) else None
    return _torch_mk(line, resolve_reshape(None, dims) if dims is not None else None, dt)


def _t_like(call, name, a, kw, dt, line):
    """*_like constructors copy shape (and dtype) of the first tensor."""
    if not (a and isinstance(a[0], Ten)):
        return _torch_mk(line, None)
    return _torch_mk(line, a[0].shape, dt or a[0].dtype)


def _t_tensor(call, name, a, kw, dt, line):
    """torch.tensor of a nested list literal."""
    if not a:
        return _torch_mk(line, None)
    v = a[0]
    if isinstance(v, (list, tuple)):
        shp = []
        x = v
        while isinstance(x, (list, tuple)):
            shp.append(len(x))
            x = x[0] if x else None
        return _torch_mk(line, shp, dt)
    return _torch_mk(line, [], dt)


def _t_matmul(call, name, a, kw, dt, line):
    """torch.matmul of two tensors."""
    if not (len(a) >= 2 and isinstance(a[0], Ten) and isinstance(a[1], Ten)):
        return _torch_mk(line, None)
    return _torch_mk(line, matmul_shape(a[0].shape, a[1].shape), a[0].dtype)


def _t_unary(call, name, a, kw, dt, line):
    """Element-wise functions keep shape and dtype."""
    if not (a and isinstance(a[0], Ten)):
        return _torch_mk(line, None)
    return _torch_mk(line, a[0].shape, a[0].dtype)


def _t_reduce(call, name, a, kw, dt, line):
    """Reductions of a tensor over an optional int dim."""
    if not (a and isinstance(a[0], Ten)):
        return _torch_mk(line, None)
    x = a[0]
    d = kw.get('dim', a[1] if len(a) > 1 else None)
    kd = kw.get('keepdim', kw.get('keepdims', False)) is True
    if isinstance(d, int) and x.shape is not None:
        ax = d if d >= 0 else len(x.shape) + d
        sh = list(x.shape)
        if 0 <= ax < len(sh):
            sh[ax:ax + 1] = [1] if kd else []
            r = _torch_mk(line, sh, x.dtype)
            return (r, _torch_mk(line, sh, 'INT64')) if name in ('max', 'min') else r
    return _torch_mk(line, None, x.dtype)


def _t_arange(call, name, a, kw, dt, line):
    """arange / randperm with int arguments."""
    if not (a and all(isinstance(x, int) for x in a)):
        return _torch_mk(line, None)
    if name == 'randperm':
        return _torch_mk(line, [a[0]], 'INT64')
    try:
        return _torch_mk(line, [len(range(*a))], dt or 'INT64')
    except Exception:
        return _torch_mk(line, None)


def _t_where(call, name, a, kw, dt, line):
    """torch.where broadcasts its tensor arguments."""
    if len(a) < 3:
        return _torch_mk(line, None)
    sh = None
    for x in [x for x in a if isinstance(x, Ten)]:
        sh = x.shape if sh is None else bshape(sh, x.shape)
    return _torch_mk(line, sh)


def _t_transpose(call, name, a, kw, dt, line):
    """torch.transpose(x, i, j) as the tensor method."""
    if not (len(a) >= 3 and isinstance(a[0], Ten)):
        return _torch_mk(line, None)
    return call.host_method(a[0], 'transpose', a[1:], {}, line)


def _t_none(call, name, a, kw, dt, line):
    """Calls without a result (seeding, default device)."""
    return None


_TORCH_UNARY_NAMES = (
    'softmax', 'abs', 'exp', 'sqrt', 'sigmoid', 'relu', 'tanh', 'round', 'trunc', 'floor', 'ceil', 'log',
    'neg', 'clamp', 'clip', 'square', 'rsqrt', 'sign',
)

_TORCH_CALLS = {name: _t_creation for name in ('randn', 'rand', 'empty', 'zeros', 'ones')}
_TORCH_CALLS.update({name: _t_like for name in ('empty_like', 'zeros_like', 'ones_like', 'randn_like', 'rand_like')})
_TORCH_CALLS.update({name: _t_unary for name in _TORCH_UNARY_NAMES})
_TORCH_CALLS.update({name: _t_reduce for name in ('max', 'amax', 'min', 'amin', 'sum', 'mean')})
_TORCH_CALLS.update({
    'randint': _t_randint,
    'full': _t_full,
    'tensor': _t_tensor,
    'matmul': _t_matmul,
    'arange': _t_arange,
    'randperm': _t_arange,
    'where': _t_where,
    'transpose': _t_transpose,
    'manual_seed': _t_none,
    'set_default_device': _t_none,
})


# ------------------------------------------------------------ pypto calls
def _p_vec_tile(call, name, a, kw, line):
    """pypto.set_vec_tile_shapes: remember the vector tile."""
    dims = a
    if len(a) == 1 and isinstance(a[0], (list, tuple)):
        dims = a[0]
    call.vt = [dim(d) for d in dims]
    return None


def _p_cube_tile(call, name, a, kw, line):
    """pypto.set_cube_tile_shapes: remember the cube tile and its keywords."""
    parts = []
    for x in a[:3]:
        if isinstance(x, (list, tuple)):
            parts.append([dim(d) for d in x])
        else:
            parts.append(None)
    while len(parts) < 3:
        parts.append(None)
    call.cube = parts
    call.cube_kw = dict(kw)
    return None


def _p_none(call, name, a, kw, line):
    """Option setters without effect on the model."""
    return None


def _p_unknown(call, name, a, kw, line):
    """Calls whose value is unknown (loops, tensor)."""
    return UNK


def _p_view(call, name, a, kw, line):
    """pypto.view."""
    return call.k_view(a, kw, line)


def _p_reshape(call, name, a, kw, line):
    """pypto.reshape(x, shape)."""
    if len(a) >= 2:
        return call.k_reshape(a[0], a[1], line)
    return UNK


def _p_transpose(call, name, a, kw, line):
    """pypto.transpose(x, i, j)."""
    if len(a) >= 3:
        return call.k_transpose(a[0], a[1], a[2], line)
    return UNK


def _p_cast(call, name, a, kw, line):
    """pypto.cast(x, dtype)."""
    dtv = a[1] if len(a) > 1 else kw.get('dtype')
    if isinstance(a[0], Ten) and isinstance(dtv, Dtype):
        return call.k_cast(a[0], dtv, line)
    return UNK


def _p_clone(call, name, a, kw, line):
    """pypto.clone."""
    return call.k_clone(a[0], line) if a and isinstance(a[0], Ten) else UNK


def _p_full(call, name, a, kw, line):
    """full / zeros / ones and their *_like forms."""
    return call.k_full(name, a, kw, line)


def _p_concat(call, name, a, kw, line):
    """pypto.concat."""
    return call.k_concat(a, kw, line)


def _p_matmul(call, name, a, kw, line):
    """pypto.matmul."""
    return call.k_matmul(a, kw, line)


def _p_assemble(call, name, a, kw, line):
    """pypto.assemble: emit an assemble event."""
    if a and isinstance(a[0], Ten):
        call.emit('assemble', 'ASSEMBLE', line, [a[0]], [], {})
    return None


def _p_softmax(call, name, a, kw, line):
    """pypto.softmax(x, dim)."""
    x = a[0] if a else kw.get('input')
    d = a[1] if len(a) > 1 else kw.get('dim', -1)
    if isinstance(x, Ten):
        return call.k_softmax(x, d, line)
    return UNK


def _pypto_reduce(call, name, a, kw, line):
    """pypto reductions (sum, amax, ...) of the first tensor argument."""
    x = a[0] if a else kw.get('input')
    if isinstance(x, Ten):
        return call.k_reduce(name, x, a[1:], kw, line)
    return UNK


def _p_topk(call, name, a, kw, line):
    """pypto.topk."""
    return call.k_topk(a, kw, line)


def _p_gathermask(call, name, a, kw, line):
    """pypto.gathermask."""
    return call.k_gathermask(a, kw, line)


def _p_where(call, name, a, kw, line):
    """pypto.where(cond, x, y)."""
    if len(a) >= 3:
        return call.k_where(a, line)
    return UNK


_PYPTO_OPTION_SETTERS = (
    'set_pass_options', 'set_runtime_options', 'set_codegen_options', 'set_host_options',
    'set_verify_options', 'set_debug_options', 'set_operation_options', 'set_semantic_label',
    'set_cache_policy', 'set_cube_tile_shapes_ex',
)

_PYPTO_CALLS = {name: _p_none for name in _PYPTO_OPTION_SETTERS}
_PYPTO_CALLS.update({
    'set_vec_tile_shapes': _p_vec_tile,
    'set_cube_tile_shapes': _p_cube_tile,
    'loop': _p_unknown,
    'loop_unroll': _p_unknown,
    'view': _p_view,
    'reshape': _p_reshape,
    'transpose': _p_transpose,
    'cast': _p_cast,
    'clone': _p_clone,
    'full': _p_full,
    'zeros': _p_full,
    'ones': _p_full,
    'full_like': _p_full,
    'zeros_like': _p_full,
    'concat': _p_concat,
    'matmul': _p_matmul,
    'assemble': _p_assemble,
    'softmax': _p_softmax,
    'topk': _p_topk,
    'gathermask': _p_gathermask,
    'where': _p_where,
    'tensor': _p_unknown,
})


class CallMixin(object):
    """Call handlers: user functions, methods, host builtins, numpy, torch and pypto calls."""

    @staticmethod
    def host_method(t, name, a, kw, line):
        """Evaluate ``t.name(...)`` on a host (torch) tensor value."""
        handler = _HOST_METHODS.get(name)
        if handler is None:
            return _host_default(line)
        return handler(t, name, a, kw, line)

    # ------------------------------------------------------------------ calls
    def ev_call(self, n, env):
        """Evaluate a call expression (module, method, name or arbitrary callee)."""
        f = n.func
        if isinstance(f, ast.Attribute):
            base = self.ev(f.value, env)
            if isinstance(base, Mod):
                return self.call_mod(base.path, f.attr, n, env)
            return self.call_method(base, f.attr, n, env)
        if isinstance(f, ast.Name):
            fv = self.lookup(f.id, env)
            if fv is _MISSING:
                fv = BUILTIN_NAMES.get(f.id, UNK)
            return self.call_value(fv, f.id, n, env)
        fv = self.ev(f, env)
        return self.call_value(fv, '', n, env)

    def args(self, n, env):
        """Evaluate call arguments to a positional list and a keyword dict."""
        a = []
        for x in n.args:
            if isinstance(x, ast.Starred):
                v = self.ev(x.value, env)
                if isinstance(v, (list, tuple)):
                    a.extend(v)
                else:
                    a.append(UNK)
            else:
                a.append(self.ev(x, env))
        kw = {}
        for k in n.keywords:
            if k.arg is None:
                v = self.ev(k.value, env)
                if isinstance(v, dict):
                    kw.update(v)
            else:
                kw[k.arg] = self.ev(k.value, env)
        return a, kw

    def call_value(self, fv, name, n, env):
        """Call a user function, kernel or builtin value; unknown callees yield UNK."""
        if isinstance(fv, Fn):
            a, kw = self.args(n, env)
            if fv.node.name in self.kernel_names or _is_jit(fv.node):
                self.kernel_calls.append((fv.node.name, a, kw))
                return UNK
            return self.call_user(fv, a, kw)
        if callable(fv) and not isinstance(fv, (Ten, Mod)):
            a, kw = self.args(n, env)
            try:
                return fv(self, a, kw, n)
            except Stop:
                raise
            except Exception:
                return UNK
        # unknown callee: evaluate args for side effects (nested ops)
        self.args(n, env)
        return UNK

    def call_user(self, fn, a, kw):
        """Interpret a user function body with bound arguments; returns its return value."""
        if self.depth > 12:
            return UNK
        node = fn.node
        env = {'vars': {}, 'up': fn.glob}
        ar = node.args
        params = [p.arg for p in ar.posonlyargs] + [p.arg for p in ar.args]
        defaults = [None] * (len(params) - len(ar.defaults)) + list(ar.defaults)
        for i, p in enumerate(params):
            if i < len(a):
                env['vars'][p] = a[i]
            elif p in kw:
                env['vars'][p] = kw[p]
            elif defaults[i] is not None:
                env['vars'][p] = self.ev(defaults[i], fn.glob)
            else:
                env['vars'][p] = UNK
        if ar.vararg:
            env['vars'][ar.vararg.arg] = tuple(a[len(params):])
        for kwp, d in zip(ar.kwonlyargs, ar.kw_defaults):
            if kwp.arg in kw:
                env['vars'][kwp.arg] = kw[kwp.arg]
            elif d is not None:
                env['vars'][kwp.arg] = self.ev(d, fn.glob)
            else:
                env['vars'][kwp.arg] = UNK
        if ar.kwarg:
            env['vars'][ar.kwarg.arg] = {k: v for k, v in kw.items() if k not in params}
        self.depth += 1
        try:
            self.run_body(node.body, env)
            r = None
        except _Return as e:
            r = e.v
        finally:
            self.depth -= 1
        return r

    # --------------------------------------------------------- method calls
    def call_method(self, base, name, n, env):
        """Evaluate ``base.name(...)`` for a non-module base value."""
        a, kw = self.args(n, env)
        if isinstance(base, Ten):
            return self.ten_method(base, name, a, kw, n)
        if isinstance(base, list):
            handler = _LIST_METHODS.get(name)
            return handler(base, a) if handler is not None else UNK
        if isinstance(base, tuple) and name == 'index' and a:
            return _safe_index(base, a)
        if isinstance(base, dict):
            handler = _DICT_METHODS.get(name)
            return handler(base, a) if handler is not None else UNK
        if isnum(base):
            # SymbolicScalar-like methods on concrete ints: (M - off).min(T)
            if name in ('min', 'max') and a and isnum(a[0]):
                return min(base, a[0]) if name == 'min' else max(base, a[0])
        return UNK

    def ten_method(self, t, name, a, kw, n):
        """Evaluate ``t.name(...)`` on a tensor value."""
        line = n.lineno
        if t.host:
            return self.host_method(t, name, a, kw, line)
        # kernel-level tensor methods
        r = self._ten_shape_method(t, name, a, line)
        if r is not _NOHIT:
            return r
        return self._ten_compute_method(t, name, a, kw, line)

    def resolve_reshape(self, old, dims):
        """Concrete dims of a reshape of shape ``old`` to ``dims`` (one -1 is inferred)."""
        return resolve_reshape(old, dims)

    # --------------------------------------------------------- module calls
    def call_mod(self, path, name, n, env):
        """Dispatch a call on a module path (pypto, torch, numpy, math)."""
        a, kw = self.args(n, env)
        line = n.lineno
        root = path.split('.')[0]
        if root == 'pypto':
            return self.pypto_call(path, name, a, kw, n, env)
        if root in ('torch', 'torch_npu'):
            return self.torch_call(path, name, a, kw, line)
        if root == 'np':
            return self.np_call(name, a, kw, line)
        if root == 'math':
            try:
                import math

                f = getattr(math, name)
                if all(isnum(x) for x in a):
                    return f(*a)
            except Exception:
                logging.getLogger(__name__).debug(
                    "Optional operation failed; keeping the existing fallback.", exc_info=True
                )
            return UNK
        return UNK

    def np_call(self, name, a, kw, line):
        """Evaluate the few numpy calls the model understands."""
        handler = _NP_CALLS.get(name)
        return handler(name, a) if handler is not None else UNK

    def torch_call(self, path, name, a, kw, line):
        """Evaluate ``torch.<name>(...)`` as a host tensor with the best known shape."""
        dt = kw.get('dtype')
        dt = dt if isinstance(dt, Dtype) else None
        handler = _TORCH_CALLS.get(name)
        if handler is None:
            return _torch_mk(line, None)
        return handler(self, name, a, kw, dt, line)

    # ---------------------------------------------------------------- pypto
    def pypto_call(self, path, name, a, kw, n, env):
        """Evaluate ``pypto.<name>(...)``: tile settings, kernel ops and tensor builders."""
        if path != 'pypto':
            return UNK
        handler = _PYPTO_CALLS.get(name)
        if handler is not None:
            return handler(self, name, a, kw, n.lineno)
        if name in REDUCE:
            return _pypto_reduce(self, name, a, kw, n.lineno)
        if name in UNARY and a and isinstance(a[0], Ten):
            return self.unary_ten(name, a[0], n.lineno)
        if name in BINARY and len(a) >= 2:
            return self.binary_ten(name, a[0], a[1], n.lineno)
        return UNK

    def _ten_shape_method(self, t, name, a, line):
        """Layout-changing kernel tensor methods; ``_NOHIT`` when ``name`` is not one of them."""
        if name in ('set_cache_policy', 'set_semantic_label', 'set_name'):
            return None
        if name in ('min', 'max') and a and isnum(a[0]):
            return UNK
        if name in ('reshape', 'view') and a:
            return self.k_reshape(t, [a[0]] if len(a) == 1 else list(a), line)
        if name == 'transpose' and len(a) >= 2:
            return self.k_transpose(t, a[0], a[1], line)
        return _NOHIT

    def _ten_compute_method(self, t, name, a, kw, line):
        """Reduction, activation, cast and binary kernel tensor methods."""
        if name in REDUCE:
            return self.k_reduce(name, t, a, kw, line)
        if name == 'softmax':
            return self.k_softmax(t, a[0] if a else kw.get('dim', -1), line)
        if name in UNARY:
            return self.unary_ten(name, t, line)
        if name in ('to', 'cast'):
            d = [x for x in list(a) + list(kw.values()) if isinstance(x, Dtype)]
            return self.k_cast(t, d[0], line) if d else UNK
        if name in BINARY and a:
            return self.binary_ten(name, t, a[0], line)
        if name == 'clone':
            return self.k_clone(t, line)
        return UNK
