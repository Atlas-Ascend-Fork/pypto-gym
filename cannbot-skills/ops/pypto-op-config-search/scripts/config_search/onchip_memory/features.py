# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-event features (tile dims, families) used by the memory rules."""

from __future__ import annotations


# rule options (calibration switches; defaults are the validated production setting)
OPTS = {'reuse': 'lb', 'pad_out_assembled': True, 'l0_pad': True}


def _root_family(t):
    """Tensors whose consumers share the memory of t: alias family inside UB, own family for GM."""
    r = t
    if t.mem != 'gm':
        while r.parent is not None and r.parent.mem != 'gm':
            r = r.parent
    return r


def _root_all(t):
    """Topmost ancestor of tensor ``t`` (itself when it has no parent)."""
    r = t
    while r.parent is not None:
        r = r.parent
    return r


def _build_family_counts(events):
    """fam[root_id] = distinct consumer *sites* (line, kind, op) of the UB alias family of root.

    A lower bound of the true consumer count (only certain events in the same graph scope as the
    tensor are counted), because fam <= 1 is what allows an output to take over an input buffer.
    """
    fam = {}
    for ev in events:
        if not ev.certain:
            continue
        site = (ev.line, ev.kind, ev.op)
        for t in ev.ins:
            r = _root_family(t)
            if r.ctx != ev.ctx:
                continue
            fam.setdefault(r.id, set()).add(site)
    return fam


def tile_dims(shape, vt):
    """Per-dim min(shape, vec tile), None if unknown."""
    if shape is None or vt is None or len(vt) < len(shape):
        return None
    out = []
    for d, t in zip(shape, vt):
        out.append(min(d, t) if (d is not None and t is not None) else None)
    return out


def _assembled_ids(events):
    """Ids of every tensor read by an assemble event."""
    assembled = set()
    for ev in events:
        if ev.kind == 'assemble':
            for t in ev.ins:
                assembled.add(t.id)
    return assembled


def _input_features(ev, fam, assembled):
    """Feature dicts of the distinct input tensors of one event."""
    vt = ev.vt
    ins = []
    seen = set()
    for t in ev.ins:
        if t.id in seen:
            continue
        seen.add(t.id)
        r = _root_family(t)
        # GM-resident tensors (kernel inputs, matmul results, views of them) are re-loaded per consumer,
        # so no consumer-count based "no reuse" claim is made for them
        nfam = len(fam.get(r.id, ())) if (r.mem != 'gm' and r.prod is not None) else 1
        ins.append(
            {
                'id': t.id,
                'root': _root_all(t).id,
                'shape': t.shape,
                'dtype': t.dtype,
                'mem': t.mem,
                'tile': tile_dims(t.shape, vt),
                'fam': nfam,
                'alias': t.parent is not None,
                'prod': t.prod.kind if t.prod is not None else None,
                'asm': t.id in assembled,
            }
        )
    return ins


def _output_features(ev, assembled):
    """Feature dicts of the output tensors of one event."""
    outs = []
    for t in ev.outs:
        outs.append(
            {'shape': t.shape, 'dtype': t.dtype, 'tile': tile_dims(t.shape, ev.vt), 'asm': t.id in assembled}
        )
    return outs


def _event_feature(ev, ins, outs):
    """Feature dict of one event from its input and output features."""
    f = {
        'ln': ev.line,
        'kind': ev.kind,
        'op': ev.op,
        'vt': ev.vt,
        'certain': ev.certain,
        'ins': ins,
        'outs': outs,
        'attrs': {k: v for k, v in ev.attrs.items() if k != 'full_in'},
    }
    if ev.kind == 'reduce':
        f['attrs']['in_shape'] = ev.attrs.get('full_in')
    if ev.kind == 'matmul':
        f['cube'] = ev.cube
        f['a_dtype'] = ev.ins[0].dtype if ev.ins else None
        f['b_dtype'] = ev.ins[1].dtype if len(ev.ins) > 1 else None
    return f


def _feature_key(f):
    """Key identifying duplicate traces of the same op (one per loop pass)."""
    key = (
        f['ln'],
        f['kind'],
        f['op'],
        str(f['vt']),
        str(f.get('cube')),
        str([i['shape'] for i in f['ins']]),
        str([o['shape'] for o in f['outs']]),
        str([i['fam'] for i in f['ins']]),
        f['certain'],
    )
    return key


def event_features(events):
    """Feature dicts for the events, without duplicates of the same traced op."""
    fam = _build_family_counts(events)
    assembled = _assembled_ids(events)
    feats = []
    seen_keys = set()
    for ev in events:
        ins = _input_features(ev, fam, assembled)
        outs = _output_features(ev, assembled)
        f = _event_feature(ev, ins, outs)
        key = _feature_key(f)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        feats.append(f)
    return feats
