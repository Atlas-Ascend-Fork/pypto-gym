# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical comparison (pure): the ONE elementwise tolerance verdict.

No tolerance inflation to force a PASS; ULP-level debugging belongs to
the specialist op skills (ops/pypto-precision-*).  A FAIL also records
diagnostic facts (max_abs/max_rel, worst violation ratio, fraction
outside tolerance, cosine, argmax agreement + first-mismatch margin) —
to separate a broad small shift / 1-ULP drift from a semantic divergence.
Diagnostics never change the verdict or the frozen tolerance.
"""


def compare_tensors(got, ref, atol, rtol):
    """Every element must satisfy |got - ref| <= atol + rtol * |ref|."""
    if got.shape != ref.shape:
        return {
            "within_tolerance": False,
            "reason": f"shape {tuple(got.shape)} != {tuple(ref.shape)}",
        }

    g = got.float()
    r = ref.float()
    diff = (g - r).abs()
    tol = atol + rtol * r.abs()
    inside = diff <= tol                     # NaN stays OUTSIDE (verdict
    max_abs = diff.max().item() if diff.numel() else 0.0  # parity: <= .all())
    res = {
        "max_abs": max_abs,
        "within_tolerance": bool(inside.all().item()),
        "dtype_got": str(got.dtype),
        "dtype_ref": str(ref.dtype),
    }
    n = diff.numel()
    if not n:
        return res
    # ---- failure diagnostics (facts; the verdict above is untouched)
    res["max_rel"] = (diff / r.abs().clamp_min(1e-12)).max().item()
    res["frac_out_of_tol"] = 1.0 - inside.float().mean().item()
    res["worst_violation_ratio"] = (
        (diff - tol).clamp_min(0) / tol.clamp_min(1e-12)).max().item()
    fg, fr = g.reshape(-1), r.reshape(-1)
    res["cosine"] = float(
        (fg @ fr) / (fg.norm() * fr.norm()).clamp_min(1e-12))
    if r.dim() >= 1 and r.shape[-1] >= 2:
        k = min(5, r.shape[-1])
        tg = g.topk(k, dim=-1).indices
        tr = r.topk(k, dim=-1).indices
        top1_mismatch = tg[..., 0] != tr[..., 0]
        res["top1_agreement"] = 1.0 - top1_mismatch.float().mean().item()
        res["top5_set_agreement"] = float(
            (tg[..., None] == tr[..., None, :]).any(-1).float().mean().item())
        if bool(top1_mismatch.any().item()):
            row = int(top1_mismatch.reshape(-1).nonzero()[0])
            rv = r.reshape(-1, r.shape[-1])[row]
            m = rv.topk(2).values
            res["argmax_margin_at_first_mismatch"] = \
                round(float(m[0] - m[1]), 6)
    return res
