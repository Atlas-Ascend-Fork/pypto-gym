# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See the License in the root of the software repository for the full text of the License.
"""Precision comparator for DeepSeek-V4 MixedQuantSparseFlashMla."""

import torch


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def assert_mqsmla_close(
    out: torch.Tensor,
    ref_out: torch.Tensor,
    lse: torch.Tensor,
    ref_lse: torch.Tensor,
    *,
    bf16_atol: float = 2e-2,
    bf16_rtol: float = 2e-2,
    lse_atol: float = 1e-3,
    min_cos_sim: float = 0.9995,
) -> dict:
    out_f = out.detach().cpu().to(torch.float32)
    ref_f = ref_out.detach().cpu().to(torch.float32)
    _check(out_f.shape == ref_f.shape, f"out shape mismatch: {out_f.shape} vs {ref_f.shape}")
    _check(bool(torch.isfinite(out_f).all()), "Non-finite values in out")

    abs_diff = (out_f - ref_f).abs()
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() else 0.0
    ref_norm = float(ref_f.norm().item())
    out_norm = float(out_f.norm().item())
    if ref_norm > 1e-6 and out_norm > 1e-6:
        cos_sim = float(torch.nn.functional.cosine_similarity(out_f.flatten(), ref_f.flatten(), dim=0).item())
    else:
        cos_sim = 1.0 if max_abs <= 1e-5 else 0.0

    rel_ok = abs_diff <= (bf16_atol + bf16_rtol * ref_f.abs())
    pass_rate = float(rel_ok.float().mean().item()) if rel_ok.numel() else 1.0

    _check(
        cos_sim >= min_cos_sim,
        f"Cosine similarity {cos_sim:.6f} < {min_cos_sim} (max_abs={max_abs:.6f})",
    )
    _check(pass_rate >= 0.995, f"Element pass rate {pass_rate:.4f} < 0.995 (max_abs={max_abs:.6f})")

    lse_max_abs = 0.0
    if ref_lse.numel() > 0:
        lse_f = lse.detach().cpu().to(torch.float32)
        ref_lse_f = ref_lse.detach().cpu().to(torch.float32)
        _check(lse_f.shape == ref_lse_f.shape, f"lse shape mismatch: {lse_f.shape} vs {ref_lse_f.shape}")
        _check(bool(torch.isfinite(lse_f).all()), "Non-finite values in lse")
        lse_max_abs = float((lse_f - ref_lse_f).abs().max().item())
        _check(lse_max_abs <= lse_atol, f"LSE max_abs {lse_max_abs:.6f} > {lse_atol}")
    else:
        _check(
            lse.numel() == 0,
            f"Expected empty lse when return_softmax_lse=False, got {lse.shape}",
        )

    return {"max_abs": max_abs, "cos_sim": cos_sim, "pass_rate": pass_rate, "lse_max_abs": lse_max_abs}
