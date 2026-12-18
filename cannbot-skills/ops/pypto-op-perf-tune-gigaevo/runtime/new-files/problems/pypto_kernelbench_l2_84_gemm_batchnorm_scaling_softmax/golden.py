# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Frozen L2/84 forward in the official evaluator's training mode.
"""


def build_golden(inputs):
    import torch
    import torch.nn.functional as F

    x = F.linear(inputs["x"], inputs["weight"], inputs["bias"])
    x = F.batch_norm(
        x,
        None,
        None,
        inputs["gamma"],
        inputs["beta"],
        training=True,
        momentum=0.1,
        eps=1e-5,
    )
    return torch.softmax(x * inputs["scale"], dim=1)


READONLY_INPUT_KEYS = ("x", "weight", "bias", "gamma", "beta", "scale")


def _scaled_random(values, key: str):
    """Case 1's scale of a random tensor: small weights and biases, gamma and scale around one.
    """
    if key == "weight":
        return values * 0.04
    if key == "bias":
        return values * 0.03
    if key == "gamma":
        return values * 0.2 + 0.9
    if key == "beta":
        return values * 0.1
    if key == "scale":
        return values * 0.3 + 1.2
    return values


def _prepare_case(inputs, index: int) -> None:
    """Replace the read-only inputs of a case: random values at a plausible scale (1), values around zero and
    one with a short ramp for beta (2), a wide scale (3), a large bias (4). Case 0 keeps what it was given.
    """
    import torch

    if index == 1:
        gen = torch.Generator(device=inputs["x"].device).manual_seed(9184 + index)
        for key in READONLY_INPUT_KEYS:
            tensor = inputs[key]
            values = torch.randn(
                tensor.shape, device=tensor.device, dtype=tensor.dtype, generator=gen
            )
            tensor.copy_(_scaled_random(values, key))
    elif index == 2:
        for key in READONLY_INPUT_KEYS:
            tensor = inputs[key]
            values = (
                torch.zeros_like(tensor)
                if key in ("weight", "bias")
                else torch.ones_like(tensor)
            )
            if key == "x":
                values.fill_(0.125)
            if key == "beta":
                values = torch.linspace(
                    -0.1,
                    0.1,
                    tensor.numel(),
                    device=tensor.device,
                    dtype=tensor.dtype,
                ).reshape(tensor.shape)
            tensor.copy_(values)
    elif index == 3:
        inputs["scale"].fill_(64.0)
    elif index == 4:
        inputs["beta"].fill_(1000.0)


def _case_record(index: int, valid, error, out, inputs, original) -> dict:
    """What one case showed: a correct and finite output, and inputs as they were.
    """
    import torch

    unmodified = all(
        torch.equal(inputs[k], original[k]) for k in READONLY_INPUT_KEYS
    )
    finite = bool(torch.isfinite(out).all().item())
    return {
        "case": index,
        "correct": bool(valid and finite),
        "output_finite": finite,
        "inputs_preserved": unmodified,
        "max_abs_error": error,
    }


def validate_cases(payload, golden, atol=0.001, rtol=0.0):
    import torch

    from gigaevo.npu.pypto_devspan import _check

    make_inputs, call_kernel = payload
    cases = []
    for index in range(5):
        inputs = make_inputs()
        _prepare_case(inputs, index)
        original = {k: inputs[k].clone() for k in READONLY_INPUT_KEYS}
        expected = golden(original)
        out = call_kernel(inputs)
        torch.npu.synchronize()
        valid, error = _check(out, expected, rtol, atol)
        cases.append(_case_record(index, valid, error, out, inputs, original))
    return {
        "ok": all(c["correct"] and c["inputs_preserved"] for c in cases),
        "cases": cases,
    }


def validate_rewrite_cases(payload, golden, atol, rtol):
    result = validate_cases(payload, golden, atol, rtol)
    return {
        "is_valid": float(result["ok"]),
        "max_abs_error": max(case["max_abs_error"] for case in result["cases"]),
        "rewrite_validation": result,
    }
