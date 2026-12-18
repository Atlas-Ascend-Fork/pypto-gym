# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Verify rewrite candidates using each problem's frozen workload and tolerance.
"""

from collections.abc import Callable
from dataclasses import dataclass

from gigaevo.npu.pypto_devspan import (
    _check,
    captured_settings,
    golden_from_pristine,
    literal_settings_from_source,
    make_inputs_fingerprint,
    make_inputs_fingerprint_from_source,
)

CORRECTNESS_VERSION = "frozen-workload-v1"


@dataclass
class RewritePreflight:
    golden: Callable
    baseline: str
    atol: float
    rtol: float
    problem_cases: Callable | None = None

    def __call__(self, payload):
        make_inputs, call_kernel = payload
        expected_hash = make_inputs_fingerprint_from_source(self.baseline)
        settings = captured_settings(make_inputs)
        literals = literal_settings_from_source(self.baseline, set(settings))
        if make_inputs_fingerprint(make_inputs) != expected_hash or any(
            settings[key] != expected for key, expected in literals.items()
        ):
            return {"is_valid": 0.0, "error": "candidate changed the frozen workload"}
        if self.problem_cases:
            return self.problem_cases(payload, self.golden, self.atol, self.rtol)
        inputs = make_inputs()
        reference = golden_from_pristine(self.golden, inputs)
        output = call_kernel(inputs)
        valid, error = _check(output, reference, self.rtol, self.atol)
        return {"is_valid": float(valid), "max_abs_error": error}
