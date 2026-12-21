# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Public checks: ``check``, ``check_ex``, ``check_features`` and ``utilization``."""

from __future__ import annotations

from .driver import trace
from .features import event_features
from .rules import _norm_hw, cube_align_violations, cube_needs, ub_op_needs


def _matmul_violations(e, hw):
    """Violations of one matmul event: L0 allocations and cube alignment."""
    out = []
    for r in cube_needs(e):
        if r['need'] > hw[r['mem']]:
            out.append(
                {
                    'rule': 'l0_alloc',
                    'line': e['ln'],
                    'op': 'ALLOC',
                    'mem': r['mem'],
                    'need_bytes': r['need'],
                    'limit': hw[r['mem']],
                }
            )
    for why, v in cube_align_violations(e):
        out.append(
            {
                'rule': 'cube_alignment',
                'line': e['ln'],
                'op': 'MATMUL',
                'mem': 'L0',
                'need_bytes': v,
                'limit': 32,
                'detail': why,
            }
        )
    return out


def _vector_violations(e, ub):
    """Violations of one non-matmul event: UB tile allocation and total op footprint."""
    out = []
    for r in ub_op_needs(e):
        tmax = max(r['ts']) if r.get('ts') else r['need']
        if tmax > ub:
            out.append(
                {
                    'rule': 'ub_alloc',
                    'line': e['ln'],
                    'op': 'ALLOC',
                    'mem': 'UB',
                    'need_bytes': tmax,
                    'limit': ub,
                    'for_op': r['op'],
                }
            )
        if r['need'] > ub:
            out.append(
                {
                    'rule': 'ub_op_total',
                    'line': e['ln'],
                    'op': r['op'],
                    'mem': 'UB',
                    'need_bytes': r['need'],
                    'limit': ub,
                }
            )
    return out


def check_features(feats, hw):
    """Memory violations of the featurised events, worst first (duplicates removed)."""
    ub = hw['UB']
    out = []
    for e in feats:
        if not e['certain']:
            continue
        if e['kind'] == 'matmul':
            out.extend(_matmul_violations(e, hw))
            continue
        out.extend(_vector_violations(e, ub))

    # de-duplicate (the same op is traced once per loop pass)
    seen = set()
    uniq = []
    for v in out:
        key = (v['rule'], v['line'], v['op'], v['mem'], v['need_bytes'])
        if key not in seen:
            seen.add(key)
            uniq.append(v)
    uniq.sort(key=lambda v: (-(v['need_bytes'] / max(1, v['limit'])), v['line']))
    return uniq


def utilization(feats, hw):
    """max need/limit per memory type over certain events (same rules as check_features)."""
    u = {'UB': 0.0, 'L0A': 0.0, 'L0B': 0.0, 'L0C': 0.0}
    for e in feats:
        if not e['certain']:
            continue
        if e['kind'] == 'matmul':
            for x in cube_needs(e):
                u[x['mem']] = max(u[x['mem']], x['need'] / float(hw[x['mem']]))
            continue
        for x in ub_op_needs(e):
            tmax = max(x['ts']) if x.get('ts') else x['need']
            u['UB'] = max(u['UB'], max(x['need'], tmax) / float(hw['UB']))
    return u


def check_ex(impl_source, test_source=None, hw=None, golden_source=None):
    """Return violations and trace information for the supplied memory limits."""
    import time as _t

    hw = _norm_hw(hw)
    t0 = _t.time()
    info = {'ok': False, 'events': 0, 'checked': 0, 'warn': []}
    try:
        tr = trace(impl_source, test_source, golden_source)
        feats = event_features(tr['events'])
        info['ok'] = bool(tr.get('ok'))
        info['warn'] = list(tr['info'].get('warn', []))
        info['shapes_from_test'] = bool(tr['info'].get('shapes_from_test'))
        info['kernel'] = tr.get('kernel')
        info['events'] = len(feats)
        n_chk = 0
        for e in feats:
            if e['kind'] == 'matmul':
                n_chk += bool(cube_needs(e))
            elif e['kind'] != 'assemble':
                n_chk += bool(ub_op_needs(e))
        info['checked'] = n_chk
        viol = check_features(feats, hw)
        info['util'] = utilization(feats, hw)
    except Exception as exc:  # a checker bug must never reject a candidate
        info['warn'].append('exception: %r' % (exc,))
        viol = []
    info['ms'] = round((_t.time() - t0) * 1000.0, 1)
    return viol, info


def check(impl_source, test_source=None, hw=None, golden_source=None):
    """Statically check a (materialised) PyPTO impl for on-chip memory overflows.

    impl_source   : source text of the candidate <k>_impl.py (never executed)
    test_source   : source of test_<k>.py (only make_inputs() is interpreted, to learn tensor shapes)
    hw            : queried UB, L0A, L0B and L0C capacities in bytes
    golden_source : optional <k>_golden.py, needed for kernels whose make_inputs() calls golden.gen_inputs
    returns       : list of {'rule','line','op','mem','need_bytes','limit', ...}; empty list = feasible/unknown.
    Rules are lower bounds of what the PyPTO compiler needs; unresolved shapes/dtypes never reject.
    """
    return check_ex(impl_source, test_source, hw, golden_source)[0]
