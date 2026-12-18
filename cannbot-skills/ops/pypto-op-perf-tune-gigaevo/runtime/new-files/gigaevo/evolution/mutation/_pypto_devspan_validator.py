# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Validator for the Optuna device-span mutation operator.

The generated eval script calls ``entrypoint()`` (no args) -> ``(make_inputs, call_kernel)``
and then ``validate(entrypoint_result)``. We run the pypto problem's ``_measure.measure()``
on that payload (INSIDE this subprocess, so the PyCapsule kernel never crosses IPC) and return
the on-device ``device_span_us`` as the Optuna objective (minimize).

The problem's ``_measure.py`` path is passed via the ``GIGAEVO_PYPTO_MEASURE`` env var, set by
``OptunaRefineMutationOperator`` before it invokes the stage (run_exec_runner inherits os.environ).
"""

import os


def validate(entrypoint_result):
    import importlib.util

    measure_path = os.environ["GIGAEVO_PYPTO_MEASURE"]
    spec = importlib.util.spec_from_file_location("_pypto_measure_val", measure_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    r = module.measure(entrypoint_result)
    valid = bool(r.get("is_valid", 0.0))
    ds = float(r.get("device_span_us", 0.0))
    # Minimize device span; invalid / empty-swimlane candidates get a large sentinel so
    # Optuna's TPE steers away from them (the stage keeps them out of the "best" too).
    return {
        "device_span_us": ds if (valid and ds > 0.0) else 1.0e9,
        "is_valid": 1.0 if valid else 0.0,
        "max_abs_error": float(r.get("max_abs_error", 0.0)),
    }
