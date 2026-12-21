# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kernel tensor operations of the interpreter."""

from __future__ import annotations

from ..values import BYTES, Dtype, Ten, UNK, dim
from ..tables import REDUCE
from ..shapes import bshape


def _is_host_ten(t):
    """True when ``t`` is a host tensor (None is not)."""
    return bool(t and t.host)


def _can_rescale_last_dim(x, dtp, sh):
    """True when a dtype reinterpret can rescale the last dim of shape ``sh``."""
    if not sh or sh[-1] is None:
        return False
    return x.dtype in BYTES and str(dtp) in BYTES


def _concat_shape(ts, axis):
    """Shape of concatenating tensors ``ts`` along ``axis`` (None when unknown)."""
    if not (all(t.shape is not None for t in ts) and isinstance(axis, int)):
        return None
    sh = list(ts[0].shape)
    ax = axis if axis >= 0 else len(sh) + axis
    try:
        tot = 0
        for t in ts:
            v = t.shape[ax]
            tot = None if (tot is None or v is None) else tot + v
        sh[ax] = tot
    except Exception:
        return None
    return sh


def _reduce_args(rest, kw):
    """Axis and keepdim given to a reduction through positional and keyword arguments."""
    axis = None
    keep = False
    if rest:
        axis = rest[0]
    if 'dim' in kw:
        axis = kw['dim']
    if 'axis' in kw:
        axis = kw['axis']
    if len(rest) > 1 and isinstance(rest[1], bool):
        keep = rest[1]
    if 'keepdim' in kw:
        keep = kw['keepdim'] is True
    if 'keepdims' in kw:
        keep = kw['keepdims'] is True
    return axis, keep


def _reduce_out_shape(x, axis, keep):
    """Normalised reduced axis and output shape of reducing ``x`` over ``axis``."""
    sh = list(x.shape) if x.shape is not None else None
    ax = None
    if sh is not None and isinstance(axis, int) and not isinstance(axis, bool):
        ax = axis if axis >= 0 else len(sh) + axis
    osh = None
    if sh is not None and ax is not None and 0 <= ax < len(sh):
        osh = list(sh)
        if keep:
            osh[ax] = 1
        else:
            osh.pop(ax)
    return ax, osh


def _has_matrix_shapes(tensor_a, tensor_b):
    """True when both matmul operands have known shapes of rank >= 2."""
    if tensor_a.shape is None or tensor_b.shape is None:
        return False
    return len(tensor_a.shape) >= 2 and len(tensor_b.shape) >= 2


def _matmul_dims(tensor_a, tensor_b, ta, tb):
    """M, K, N and batch dims of a matmul (all None when the shapes are unknown)."""
    if not _has_matrix_shapes(tensor_a, tensor_b):
        return None, None, None, None
    m_dim = tensor_a.shape[-1] if ta else tensor_a.shape[-2]
    k_dim = tensor_a.shape[-2] if ta else tensor_a.shape[-1]
    n_dim = tensor_b.shape[-2] if tb else tensor_b.shape[-1]
    batch = (
        bshape(tensor_a.shape[:-2], tensor_b.shape[:-2])
        if (len(tensor_a.shape) > 2 or len(tensor_b.shape) > 2)
        else []
    )
    return m_dim, k_dim, n_dim, batch


class KernelOpMixin(object):
    """Kernel tensor operations ``k_*`` that record memory events."""

    # kernel tensor helpers ------------------------------------------------
    def tile_dims(self, shape, vt=None):
        """Per-dim min(shape, vec tile), None if unknown."""
        vt = self.vt if vt is None else vt
        if shape is None or vt is None or len(vt) < len(shape):
            return None
        out = []
        for d, t in zip(shape, vt):
            out.append(min(d, t) if (d is not None and t is not None) else None)
        return out

    def unary_ten(self, name, x, line):
        """Element-wise unary op on a tensor."""
        if not isinstance(x, Ten):
            return UNK
        if x.host:
            return Ten(x.shape, x.dtype, 'ub', None, True, line)
        out = Ten(list(x.shape) if x.shape is not None else None, x.dtype, 'ub', None, False, line)
        self.emit('ew1', name.upper(), line, [x], [out], {})
        return out

    def binary_ten(self, name, a, b, line):
        """Element-wise binary op of tensor/tensor or tensor/scalar operands."""
        ta = a if isinstance(a, Ten) else None
        tb = b if isinstance(b, Ten) else None
        if ta is None and tb is None:
            return UNK
        if _is_host_ten(ta) or _is_host_ten(tb):
            return Ten((ta or tb).shape, (ta or tb).dtype, 'ub', None, True, line)
        if ta is not None and tb is not None:
            sh = bshape(ta.shape, tb.shape)
            out = Ten(sh, ta.dtype, 'ub', None, False, line)
            self.emit('ew2', name.upper(), line, [ta, tb], [out], {})
            return out
        t = ta or tb
        out = Ten(list(t.shape) if t.shape is not None else None, t.dtype, 'ub', None, False, line)
        self.emit('ews', name.upper() + 'S', line, [t], [out], {'rev': tb is not None})
        return out

    def k_where(self, a, line):
        """``where(cond, x, y)`` on kernel tensors."""
        ts = [x for x in a[:3] if isinstance(x, Ten)]
        if not ts:
            return UNK
        sh = ts[0].shape
        for t in ts[1:]:
            sh = bshape(sh, t.shape)
        out = Ten(sh, ts[1].dtype if len(ts) > 1 else ts[0].dtype, 'ub', None, False, line)
        self.emit('ewn', 'WHERE', line, ts, [out], {})
        return out

    def k_cast(self, x, dt, line):
        """Cast of a tensor to a dtype."""
        if not isinstance(x, Ten):
            return UNK
        out = Ten(list(x.shape) if x.shape is not None else None, str(dt), 'ub', None, False, line)
        self.emit('cast', 'CAST', line, [x], [out], {})
        return out

    def k_clone(self, x, line):
        """Clone of a tensor."""
        out = Ten(list(x.shape) if x.shape is not None else None, x.dtype, 'ub', None, False, line)
        self.emit('ew1', 'CLONE', line, [x], [out], {})
        return out

    def k_full(self, name, a, kw, line):
        """Tensor creation (full / zeros / ones and their like-forms)."""
        shp = None
        dtp = None
        if name in ('full_like', 'zeros_like') and a and isinstance(a[0], Ten):
            shp = a[0].shape
            dtp = a[0].dtype
        elif a and isinstance(a[0], (list, tuple)):
            shp = [dim(d) for d in a[0]]
        for x in list(a[1:]) + list(kw.values()):
            if isinstance(x, Dtype):
                dtp = str(x)
        out = Ten(shp, dtp, 'ub', None, False, line)
        self.emit('full', 'FULL', line, [], [out], {})
        return out

    def k_view(self, a, kw, line):
        """View of a tensor as another shape or dtype."""
        x = a[0] if a else kw.get('input')
        if not isinstance(x, Ten):
            return UNK
        dtp = kw.get('dtype')
        if isinstance(dtp, Dtype) and (len(a) < 2):
            # dtype reinterpret: last dim scales with byte ratio
            sh = list(x.shape) if x.shape is not None else None
            if _can_rescale_last_dim(x, dtp, sh):
                r = BYTES[x.dtype] * sh[-1]
                nb = BYTES[str(dtp)]
                sh[-1] = r // nb if r % nb == 0 else None
            return Ten(sh, str(dtp), x.mem, x, False, line)
        shp = a[1] if len(a) > 1 else kw.get('shape')
        if isinstance(shp, (list, tuple)):
            sh = [dim(d) for d in shp]
        else:
            sh = None
        return Ten(sh, x.dtype, x.mem, x, False, line)

    def k_reshape(self, x, shp, line):
        """Reshape of a tensor."""
        if not isinstance(x, Ten):
            return UNK
        sh = self.resolve_reshape(x.shape, shp) if isinstance(shp, (list, tuple)) else None
        out = Ten(sh, x.dtype, x.mem, x, False, line)
        out.reshaped = True
        return out

    def k_transpose(self, x, i, j, line):
        """Transpose of two axes."""
        if not isinstance(x, Ten) or x.host:
            return UNK
        sh = None
        if x.shape is not None and isinstance(i, int) and isinstance(j, int):
            sh = list(x.shape)
            try:
                sh[i], sh[j] = sh[j], sh[i]
            except Exception:
                sh = None
        out = Ten(sh, x.dtype, 'ub', None, False, line)
        self.emit('transpose', 'TRANSPOSE', line, [x], [out], {'ax': (i, j)})
        return out

    def k_concat(self, a, kw, line):
        """Concatenation of tensors along an axis."""
        lst = a[0] if a else None
        axis = a[1] if len(a) > 1 else kw.get('dim', kw.get('axis', 0))
        if not isinstance(lst, (list, tuple)):
            return UNK
        ts = [t for t in lst if isinstance(t, Ten)]
        if not ts or len(ts) != len(lst):
            return UNK
        sh = _concat_shape(ts, axis)
        out = Ten(sh, ts[0].dtype, 'ub', None, False, line)
        self.emit('concat', 'CONCAT', line, ts, [out], {'axis': axis})
        return out

    def k_reduce(self, name, x, rest, kw, line):
        """Reduction of a tensor along an axis."""
        if not isinstance(x, Ten) or x.host:
            return UNK
        axis, keep = _reduce_args(rest, kw)
        ax, osh = _reduce_out_shape(x, axis, keep)
        out = Ten(osh, 'INT32' if name.startswith('arg') else x.dtype, 'ub', None, False, line)
        self.emit('reduce', REDUCE[name], line, [x], [out], {'axis': ax, 'keep': keep, 'full_in': x.shape})
        return out

    def k_softmax(self, x, d, line):
        """Softmax expanded into its cast, reduce, sub, exp, sum and div ops."""
        if not isinstance(x, Ten):
            return UNK
        if x.dtype != 'FP32':
            xf = self.k_cast(x, Dtype('FP32'), line)
        else:
            xf = x
        rm = self.k_reduce('amax', xf, [d], {'keepdim': True}, line)
        sb = self.binary_ten('sub', xf, rm, line)
        ex = self.unary_ten('exp', sb, line)
        sm = self.k_reduce('sum', ex, [d], {'keepdim': True}, line)
        out = self.binary_ten('div', ex, sm, line)
        if x.dtype != 'FP32' and isinstance(out, Ten) and x.dtype:
            out = self.k_cast(out, Dtype(x.dtype), line)
        return out

    def k_topk(self, a, kw, line):
        """Top-k values and indices along an axis."""
        x = a[0] if a else None
        if not isinstance(x, Ten):
            return UNK
        k = a[1] if len(a) > 1 else kw.get('k')
        d = kw.get('dim', -1)
        sh = None
        if x.shape is not None and isinstance(d, int):
            sh = list(x.shape)
            ax = d if d >= 0 else len(sh) + d
            sh[ax] = dim(k)
        v = Ten(sh, x.dtype, 'ub', None, False, line)
        i = Ten(sh, 'INT32', 'ub', None, False, line)
        self.emit('topk', 'TOPK', line, [x], [v, i], {'k': dim(k), 'axis': d})
        return (v, i)

    def k_gathermask(self, a, kw, line):
        """Mask gather halving (or unknown) last dim."""
        x = a[0] if a else None
        if not isinstance(x, Ten):
            return UNK
        pm = kw.get('pattern_mode', a[1] if len(a) > 1 else None)
        sh = list(x.shape) if x.shape is not None else None
        if sh and sh[-1] is not None and pm in (1, 2):
            sh[-1] = sh[-1] // 2
        elif sh:
            sh[-1] = None
        out = Ten(sh, x.dtype, 'ub', None, False, line)
        self.emit('gather', 'GATHERMASK', line, [x], [out], {'pm': pm})
        return out

    def k_matmul(self, a, kw, line):
        """Matmul of two tensors, recording M, K, N and transposes."""
        if len(a) < 2 or not isinstance(a[0], Ten) or not isinstance(a[1], Ten):
            return UNK
        tensor_a, tensor_b = a[0], a[1]
        od = kw.get('out_dtype')
        if len(a) > 2 and isinstance(a[2], Dtype):
            od = a[2]
        ta = kw.get('a_trans', kw.get('transA', False)) is True
        tb = kw.get('b_trans', kw.get('transB', False)) is True
        m_dim, k_dim, n_dim, batch = _matmul_dims(tensor_a, tensor_b, ta, tb)
        osh = None
        if m_dim is not None or n_dim is not None:
            osh = (batch or []) + [m_dim, n_dim]
        out = Ten(osh, str(od) if isinstance(od, Dtype) else None, 'gm', None, False, line)
        self.emit(
            'matmul',
            'MATMUL',
            line,
            [tensor_a, tensor_b],
            [out],
            {'M': m_dim, 'K': k_dim, 'N': n_dim, 'ta': ta, 'tb': tb, 'od': str(od) if isinstance(od, Dtype) else None},
        )
        return out
