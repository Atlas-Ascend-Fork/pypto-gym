# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the impl/test/golden modules and trace the kernel's memory events."""

from __future__ import annotations

import logging
import ast
from .values import DYN, Dtype, Fn, Marker, Mod, STAT, Stop, Ten, UNK, _Return, dim, isnum
from .shapes import _MISSING, _is_jit
from .interp.interpreter import Interp


def _unwrap_index(node):
    """The inner expression of a legacy ``ast.Index`` node (the node itself otherwise)."""
    if hasattr(ast, 'Index') and isinstance(node, getattr(ast, 'Index')) and not isinstance(node, ast.expr):
        return node.value
    return node


def _imported_value(stmt, alias, imports_from, golden_env):
    """Value bound by ``from <module> import alias`` or ``_MISSING`` when nothing is bound."""
    modn = stmt.module or ''
    if golden_env is not None and modn.endswith('_golden') and alias.name in golden_env['vars']:
        return golden_env['vars'][alias.name]
    if imports_from is not None and alias.name in imports_from['vars']:
        return imports_from['vars'][alias.name]
    if stmt.module and stmt.module.split('.')[0] in ('pypto', 'torch', 'math'):
        return Mod(stmt.module.split('.')[0])
    return _MISSING


def _bind_import_from(stmt, genv, imports_from, golden_env):
    """Bind the names of a ``from ... import ...`` statement that have a known value."""
    for a in stmt.names:
        val = _imported_value(stmt, a, imports_from, golden_env)
        if val is not _MISSING:
            genv['vars'][a.asname or a.name] = val


def _exec_declarative(interp, s, genv):
    """Execute one declarative statement; failures other than the step limit are ignored."""
    try:
        interp.exec_stmt(s, genv)
    except Stop:
        raise
    except Exception:
        logging.getLogger(__name__).debug(
            "Optional operation failed; keeping the existing fallback.", exc_info=True
        )


def run_module(interp, tree, genv, imports_from=None, golden_env=None):
    """Execute only declarative top-level statements (constants, imports, defs)."""
    for s in tree.body:
        if isinstance(s, (ast.Import, ast.Assign, ast.AnnAssign, ast.FunctionDef)):
            _exec_declarative(interp, s, genv)
        elif isinstance(s, ast.ImportFrom):
            _bind_import_from(s, genv, imports_from, golden_env)


def find_kernel(tree):
    """The first ``@pypto.frontend.jit`` function defined at module level (None when absent)."""
    best = None
    for s in tree.body:
        if isinstance(s, ast.FunctionDef):
            if _is_jit(s):
                best = best or s
    return best


def _is_tensor_ann(an):
    """True for a ``<module>.Tensor(...)`` annotation call with arguments."""
    if not (isinstance(an, ast.Call) and isinstance(an.func, ast.Attribute)):
        return False
    return an.func.attr == 'Tensor' and bool(an.args)


def _ann_dims(interp, shp, genv):
    """Dims of a Tensor annotation's shape expression (None when it is not a list/tuple)."""
    if not isinstance(shp, (ast.List, ast.Tuple)):
        return None
    dims = []
    for e in shp.elts:
        v = interp.ev(e, genv)
        if isinstance(v, Marker):
            dims.append(v)
        else:
            dims.append(dim(v))
    return dims


def _ann_dtype(interp, an, genv):
    """Dtype name given to a Tensor annotation as second argument or ``dtype`` keyword."""
    dt = None
    if len(an.args) > 1:
        v = interp.ev(an.args[1], genv)
        if isinstance(v, Dtype):
            dt = str(v)
    for kw in an.keywords:
        if kw.arg == 'dtype':
            v = interp.ev(kw.value, genv)
            if isinstance(v, Dtype):
                dt = str(v)
    return dt


def ann_tensor(interp, an, genv):
    """pypto.Tensor([dims], dtype) annotation -> (dims list with ints/DYN/STAT/None, dtype) or None."""
    if not _is_tensor_ann(an):
        return None
    dims = _ann_dims(interp, an.args[0], genv)
    return dims, _ann_dtype(interp, an, genv)


def _find_wrapper(tenv, genv):
    """The test's (or else the implementation's) last ``*_wrapper`` function."""
    wrapper = None
    for nm, v in tenv['vars'].items():
        if isinstance(v, Fn) and v.node is not None:
            if nm.endswith('_wrapper') and v.glob is genv:
                wrapper = v
    if wrapper is None:
        for nm, v in genv['vars'].items():
            if isinstance(v, Fn) and nm.endswith('_wrapper'):
                wrapper = v
    return wrapper


def _call_args(inp):
    """Positional list and keyword dict described by the ``make_inputs`` result (None if unusable)."""
    if isinstance(inp, dict):
        return [], dict(inp)
    if isinstance(inp, (list, tuple)):
        if len(inp) == 2 and isinstance(inp[0], (list, tuple)) and isinstance(inp[1], dict):
            return list(inp[0]), dict(inp[1])
        return list(inp), {}
    return None


def host_shapes(impl_tree, test_tree, genv, kernel, golden_tree=None):
    """Run make_inputs + wrapper abstractly and return the captured kernel call (args, kwargs)."""
    interp = Interp()
    interp.kernel_names = {kernel.name}
    tenv = {'vars': {}, 'up': None}
    genv_g = None
    if golden_tree is not None:
        genv_g = {'vars': {}, 'up': None}
        run_module(interp, golden_tree, genv_g)
    run_module(interp, test_tree, tenv, imports_from=genv, golden_env=genv_g)
    mk = tenv['vars'].get('make_inputs')
    if not isinstance(mk, Fn):
        return None
    wrapper = _find_wrapper(tenv, genv)
    if wrapper is None:
        return None
    inp = interp.call_user(mk, [UNK], {})
    call_args = _call_args(inp)
    if call_args is None:
        return None
    a, kw = call_args
    interp.call_user(wrapper, a, kw)
    if interp.kernel_calls:
        return interp.kernel_calls[0]
    return None


def _arg_dim(argv, j, rank):
    """Dim ``j`` of the actual argument ``argv`` when it is a tensor of the annotated rank."""
    if isinstance(argv, Ten) and argv.shape is not None and len(argv.shape) == rank:
        return argv.shape[j]
    return None


def _annot_shape(dims, argv):
    """Shape of a kernel parameter from its annotation dims, filling static dims from ``argv``."""
    if dims is None:
        return None
    shape = []
    for j, dd in enumerate(dims):
        if isinstance(dd, int):
            shape.append(dd)
        elif dd is DYN:
            shape.append(None)
        elif dd is STAT or dd is None:
            shape.append(_arg_dim(argv, j, len(dims)))
        else:
            shape.append(None)
    return shape


def _param_value(interp, p, d, argv, genv):
    """Initial value of kernel parameter ``p`` (default ``d``, recovered actual argument ``argv``)."""
    t = ann_tensor(interp, p.annotation, genv) if p.annotation is not None else None
    if t is not None:
        dims, dt = t
        shape = _annot_shape(dims, argv)
        if dt is None and isinstance(argv, Ten):
            dt = argv.dtype
        return Ten(shape, dt, 'gm', None, False, p.lineno)
    if isnum(argv):
        return argv
    if d is not None:
        return interp.ev(d, genv)
    return UNK


def _kernel_env(interp, kernel, genv, call):
    """Environment binding the kernel's parameters from the recovered call."""
    kenv = {'vars': {}, 'up': genv}
    ar = kernel.args
    params = [p for p in ar.posonlyargs + ar.args]
    defaults = [None] * (len(params) - len(ar.defaults)) + list(ar.defaults)
    cargs, ckw = (call[1], call[2]) if call else ([], {})
    for i, (p, d) in enumerate(zip(params, defaults)):
        argv = cargs[i] if i < len(cargs) else ckw.get(p.arg, _MISSING)
        kenv['vars'][p.arg] = _param_value(interp, p, d, argv, genv)
    for p, d in zip(ar.kwonlyargs, ar.kw_defaults):
        kenv['vars'][p.arg] = interp.ev(d, genv) if d is not None else UNK
    return kenv


def _recover_call(tree, genv, kernel, test_src, golden_src, info):
    """The kernel call recovered from the test's host code (None when unavailable)."""
    call = None
    if test_src:
        try:
            ttree = ast.parse(test_src)
            gtree = ast.parse(golden_src) if golden_src else None
            call = host_shapes(tree, ttree, genv, kernel, gtree)
        except Stop:
            info['warn'].append('stop-host')
        except Exception as e:  # never let shape recovery break the checker
            info['warn'].append('host: %r' % (e,))
    return call


def trace(impl_src, test_src=None, golden_src=None, interp_cls=None):
    """Returns dict(events, kernel, ok, info, interp); ``interp_cls`` subclasses Interp."""
    info = {'warn': []}
    try:
        tree = ast.parse(impl_src)
    except SyntaxError as e:
        return {'events': [], 'ok': False, 'info': {'warn': ['syntax: %s' % e]}}
    interp = (interp_cls or Interp)()
    genv = {'vars': {}, 'up': None}
    try:
        run_module(interp, tree, genv)
    except Stop:
        info['warn'].append('stop-module')
    kernel = find_kernel(tree)
    if kernel is None:
        return {'events': [], 'ok': False, 'info': {'warn': ['no jit kernel']}}
    interp.kernel_names = {kernel.name}
    call = _recover_call(tree, genv, kernel, test_src, golden_src, info)
    info['shapes_from_test'] = call is not None
    kenv = _kernel_env(interp, kernel, genv, call)
    interp.events = []
    interp.vt = None
    interp.cube = None
    interp.steps = 0
    ok = True
    try:
        interp.run_body(kernel.body, kenv)
    except Stop:
        ok = False
        info['warn'].append('stop-kernel')
    except _Return:
        pass
    return {'events': interp.events, 'ok': ok, 'info': info, 'kernel': kernel.name, 'interp': interp}
