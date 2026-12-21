# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lower-bound memory needs per op: reduce, topk, UB ops and Cube L0."""

from __future__ import annotations

from .values import BYTES, L0C_ELEMENT_BYTES
from .features import OPTS


# ----------------------------------------------------------------------------- rules
def _prod(xs):
    """Product of ``xs``; None when any factor is unknown."""
    p = 1
    for x in xs:
        if x is None:
            return None
        p *= x
    return p


def _tb(tile, dt):
    """bytes of an (unpadded) tile; None when unknown."""
    if tile is None or dt not in BYTES or None in tile:
        return None
    return _prod(tile) * BYTES[dt]


def _align_up(x, a):
    """``x`` rounded up to a multiple of ``a``."""
    return -(-x // a) * a


def _single_tile_reduce(event, vta):
    """True when the reduce axis needs no TILE_PAIR ops (unknown, empty or one tile)."""
    if event is None or vta is None:
        return True
    return vta <= 0 or event <= vta


def pair_plan(event, vta):
    """TILE_PAIR ops of a multi-tile reduce (reduction.cpp TileReduceNew): [(a_axis, b_axis)]"""
    if _single_tile_reduce(event, vta):
        return []
    width = _align_up(event, vta)
    pad = width - event
    p2 = vta
    while width >= p2:
        p2 <<= 1
    p2 >>= 1
    remainder = width - p2
    rem_off = p2
    rem_shape = remainder
    width = p2
    ops = []
    while width >= 2 * vta:
        width >>= 1
        tile_b = min(width, event - width)
        for j in range(0, width, vta):
            ops.append((vta, max(0, min(vta, tile_b - j))))
        if remainder < width:
            continue
        if rem_shape + rem_off > event:
            rem_shape -= pad
        for j in range(0, width, vta):
            ops.append((vta, max(0, min(vta, rem_shape - j))))
        remainder -= width
        rem_off += width
        rem_shape -= width
    return ops


def _reduce_unknown(ish, ax, vt, dt):
    """True when the reduce input shape, axis, vec tile or dtype is unknown."""
    if ish is None or ax is None or vt is None:
        return True
    return dt not in BYTES or len(vt) < len(ish)


def _non_axis_tiles(ish, vt, ax):
    """Tile extents of the non-reduced axes (a missing tile there raises, as min() does)."""
    other_n = []
    for i, (d, t) in enumerate(zip(ish, vt)):
        if i == ax:
            continue
        other_n.append(min(d, t))
    return other_n


def _pair_needs(opn, other_p, bpe, event, vta):
    """Buffer needs of the TILE_PAIR ops of a multi-tile reduce."""
    res = []
    for ra, rb in pair_plan(event, vta):
        tensor_a = other_p * ra * bpe
        tensor_b = other_p * rb * bpe
        res.append({'op': 'PAIR' + opn, 'need': tensor_a + tensor_b + tensor_a, 'ts': [tensor_a, tensor_b, tensor_a]})
    return res


def _row_single_tmp(t_shape, ax, bpe, rank):
    """Scratch bytes of a ROW*_SINGLE reduce over the last axis."""
    t0 = t_shape[max(0, ax - 1)]
    t1 = 32 // bpe
    if t_shape[ax] <= 256 // bpe:
        t0 = 1
    elif t_shape[ax] <= 2 * 256 // bpe:
        t1 = 256 // bpe
    else:
        t1 = (((t_shape[ax] * bpe) // 256) // 2) * 256 // bpe
    if rank == 1:
        return t1 * bpe
    return t0 * t1 * bpe


def _row_op(opn, ax, ish, t_shape, bpe):
    """Name and scratch bytes of the final row reduce op."""
    last = len(ish) - 1
    if opn == 'SUM' or ax == last:
        if ax == last:
            return 'ROW%s_SINGLE' % opn, _row_single_tmp(t_shape, ax, bpe, len(ish))
        t0 = (t_shape[ax] + 1) // 2
        t1 = _align_up(t_shape[last], 8)
        return 'ROW%sLINE' % opn, t0 * t1 * bpe
    return 'ROW%sLINE' % opn, 0


def reduce_needs(e):
    """Per-op buffer needs of a reduce (ROW*_SINGLE / ROW*LINE and TILE_PAIR*)."""
    a = e['attrs']
    ins = e['ins']
    if not ins or not e['outs']:
        return []
    ish = a.get('in_shape')
    ax = a.get('axis')
    vt = e['vt']
    dt = ins[0]['dtype']
    if _reduce_unknown(ish, ax, vt, dt):
        return []
    if any(d is None for d in ish):
        return []
    bpe = BYTES[dt]
    other_p = _prod(_non_axis_tiles(ish, vt, ax))
    event = ish[ax]
    vta = vt[ax]
    if vta is None:
        return []
    opn = e['op']
    # multi-tile pair ops
    res = _pair_needs(opn, other_p, bpe, event, vta)
    axis_t = min(event, vta)
    src_in = other_p * axis_t * bpe
    out_b = other_p * 1 * bpe
    if OPTS['pad_out_assembled'] and e['outs'] and e['outs'][0].get('asm'):
        out_b = other_p * max(1, 32 // bpe) * bpe
    # sourceReg->shape: the non-axis dims of the *tile*, axis = axis_t
    t_shape = []
    for i, (d, t) in enumerate(zip(ish, vt)):
        t_shape.append(axis_t if i == ax else min(d, t))
    row_op, tmp = _row_op(opn, ax, ish, t_shape, bpe)
    res.append({'op': row_op, 'need': src_in + out_b + tmp, 'ts': [src_in, out_b, tmp]})
    return res


def _topk_unknown(ish, vt, k, ax, dt):
    """True when a topk input shape, tile, k, axis or dtype is unknown."""
    if ish is None or vt is None or k is None:
        return True
    if not isinstance(ax, int) or dt not in BYTES:
        return True
    return len(vt) < len(ish)


def topk_needs(e):
    """Buffer needs of a topk (bitsort input, sorted copy and scratch)."""
    a = e['attrs']
    if not e['ins']:
        return []
    i = e['ins'][0]
    ish = i['shape']
    vt = e['vt']
    k = a.get('k')
    ax = a.get('axis')
    dt = i['dtype']
    if _topk_unknown(ish, vt, k, ax, dt):
        return []
    if any(d is None for d in ish) or any(t is None for t in vt[: len(ish)]):
        return []
    ax = ax if ax >= 0 else len(ish) + ax
    bpe = BYTES[dt]
    vta = vt[ax]
    event = ish[ax]
    # the code widens the axis tile (up to 8192 elements); stay a lower bound: use the unwidened tile
    vta = _align_up(vta, 32)
    first = min(vta, event)
    other = [min(d, t) for j, (d, t) in enumerate(zip(ish, vt)) if j != ax]
    op_ = _prod(other)
    in_b = op_ * first * bpe
    remain = _align_up(event, 32)
    bs_axis = min(vta * 2, remain * 2)
    bs_shape = [min(d, t) if j != ax else bs_axis for j, (d, t) in enumerate(zip(ish, vt))]
    bs_b = _prod(bs_shape) * bpe
    tmp_b = bs_shape[-1] * bpe
    res = [{'op': 'BITSORT', 'need': in_b + bs_b + tmp_b, 'ts': [in_b, bs_b, tmp_b]}]
    return res


def _transpose_needs(e):
    """Buffer need of a transpose: the input tile."""
    ins = e['ins']
    if not ins:
        return []
    b = _tb(ins[0]['tile'], ins[0]['dtype'])
    return [{'op': e['op'], 'need': b, 'ts': [b]}] if b else []


def _gather_needs(e):
    """Buffer need of a gather: the input tile plus the (halved) result tile."""
    ins = e['ins']
    outs = e['outs']
    if not ins or not outs:
        return []
    ib = _tb(ins[0]['tile'], ins[0]['dtype'])
    # result tile is the input tile with the last dim halved (pattern 1/2)
    t = ins[0]['tile']
    if ib is None or t is None:
        return []
    pm = e['attrs'].get('pm')
    if pm not in (1, 2):
        return [{'op': e['op'], 'need': ib, 'ts': [ib]}]
    ot = list(t)
    ot[-1] = outs[0]['tile'][-1] if outs[0]['tile'] and outs[0]['tile'][-1] is not None else None
    ob = _tb(ot, outs[0]['dtype'])
    if ob is None:
        return [{'op': e['op'], 'need': ib, 'ts': [ib]}]
    return [{'op': e['op'], 'need': ib + ob, 'ts': [ib, ob]}]


def _takes_over_input(i, b, out, out_bytes):
    """True when the output may reuse input ``i``'s buffer (single consumer, same size)."""
    if i['fam'] > 1:
        return False
    if i['dtype'] not in BYTES or out['dtype'] not in BYTES:
        return False
    return BYTES[i['dtype']] == BYTES[out['dtype']] and b == out_bytes


def _elementwise_needs(e):
    """Buffer need of an element-wise op (ew1 ews cast ew2 ewn full): inputs plus output."""
    ins = e['ins']
    outs = e['outs']
    ib = [_tb(i['tile'], i['dtype']) for i in ins]
    ob = [_tb(o['tile'], o['dtype']) for o in outs]
    if any(x is None for x in ib + ob) or not outs:
        return []
    out = outs[0]
    # inputs that are views of one tensor may share a single buffer: count the largest only
    grp = {}
    for i, b in zip(ins, ib):
        grp[i.get('root', i['id'])] = max(grp.get(i.get('root', i['id']), 0), b)
    in_sum = sum(grp.values())
    reuse = False
    for i, b in zip(ins, ib):
        if _takes_over_input(i, b, out, ob[0]):
            reuse = True
    need = in_sum + (0 if (reuse and OPTS['reuse'] == 'lb') else ob[0])
    return [{'op': e['op'], 'need': need, 'ts': ib + ob}]


def ub_op_needs(e):
    """List of {'op','need','ts'} describing UB buffer needs for one event (lower bounds)."""
    k = e['kind']
    if k in ('assemble', 'matmul', 'concat'):
        return []
    if k == 'reduce':
        return reduce_needs(e)
    if k == 'topk':
        return topk_needs(e)
    if k == 'transpose':
        return _transpose_needs(e)
    if k == 'gather':
        return _gather_needs(e)
    return _elementwise_needs(e)


def cube_needs(e):
    """L0A/L0B/L0C bytes of a matmul with the active cube tile (clipped to the matmul extents)."""
    c = e.get('cube')
    a = e['attrs']
    if not c or any(x is None for x in c):
        return []
    m_dim, k_dim, n_dim = a.get('M'), a.get('K'), a.get('N')
    ad, bd = e.get('a_dtype'), e.get('b_dtype')
    if None in (m_dim, k_dim, n_dim) or ad not in BYTES or bd not in BYTES:
        return []
    try:
        m0, k0, n0 = c[0][0], c[1][0], c[2][0]
    except Exception:
        return []
    if None in (m0, k0, n0):
        return []
    mm, kk, nn = min(m0, m_dim), min(k0, k_dim), min(n0, n_dim)
    if OPTS['l0_pad']:
        # PadLocalBuffer: both matmul axes of an L0A/L0B tile are padded to 16 (32 for 8-bit operands),
        # L0C tiles to (16, 16)
        pad = 32 if (BYTES[ad] == 1 or BYTES[bd] == 1) else 16
        pa, pb = (
            _align_up(mm, pad) * _align_up(kk, pad) * BYTES[ad],
            _align_up(kk, pad) * _align_up(nn, pad) * BYTES[bd],
        )
        pc = _align_up(mm, 16) * _align_up(nn, 16) * L0C_ELEMENT_BYTES
        return [
            {'op': 'L0A', 'need': pa, 'mem': 'L0A'},
            {'op': 'L0B', 'need': pb, 'mem': 'L0B'},
            {'op': 'L0C', 'need': pc, 'mem': 'L0C'},
        ]
    return [
        {'op': 'L0A', 'need': mm * kk * BYTES[ad], 'mem': 'L0A'},
        {'op': 'L0B', 'need': kk * nn * BYTES[bd], 'mem': 'L0B'},
        {'op': 'L0C', 'need': mm * nn * L0C_ELEMENT_BYTES, 'mem': 'L0C'},
    ]


def cube_align_violations(e):
    """ERR_CONFIG_ALIGNMENT of CheckCubeTiling (dtype aware)."""
    c = e.get('cube')
    a = e['attrs']
    if not c or any(x is None for x in c):
        return []
    ad, bd = e.get('a_dtype'), e.get('b_dtype')
    if ad not in BYTES or bd not in BYTES:
        return []
    try:
        m0, k0, n0 = c[0][0], c[1][0], c[2][0]
    except Exception:
        return []
    out = []
    if k0 is not None and (k0 * BYTES[ad]) % 32 != 0:
        out.append(('kL0*bytes(A) %% 32', k0 * BYTES[ad]))
    if n0 is not None and (n0 * BYTES[bd]) % 32 != 0:
        out.append(('nL0*bytes(B) %% 32', n0 * BYTES[bd]))
    if a.get('ta') and m0 is not None and (m0 * BYTES[ad]) % 32 != 0:
        out.append(('mL0*bytes(A) %% 32 (transA)', m0 * BYTES[ad]))
    return out


def _norm_hw(hw):
    """Require a positive queried byte count for each independent buffer."""
    out = {}
    alias = {
        'UB': ('UB', 'ub', 'ub_bytes'),
        'L0A': ('L0A', 'l0a', 'l0a_max_size', 'l0a_bytes'),
        'L0B': ('L0B', 'l0b', 'l0b_max_size', 'l0b_bytes'),
        'L0C': ('L0C', 'l0c', 'l0c_max_size', 'l0c_bytes'),
    }
    for key, names in alias.items():
        for n in names:
            if hw and isinstance(hw.get(n), int) and hw[n] > 0:
                out[key] = hw[n]
                break
        else:
            raise ValueError(f"missing or invalid {key} capacity")
    return out
