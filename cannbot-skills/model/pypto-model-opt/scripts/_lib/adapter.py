# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Adapter loading and contract validation."""
from __future__ import annotations

import argparse
import importlib.util

from _lib import SkillError

REQUIRED = ("add_args", "build", "execution_config", "prepare_workload",
            "run_prefill", "run_decode_step", "run_decode",
            "describe_execution", "snapshot_state")


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("model_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    missing = [name for name in REQUIRED if not hasattr(mod, name)]
    if missing:
        raise SkillError(
            f"adapter {path} must define: {', '.join(missing)}; "
            "see adapters/hf_causal_lm.py")
    return mod


def adapter_args(adapter, rest):
    ap = argparse.ArgumentParser(prog="adapter")
    adapter.add_args(ap)
    return ap.parse_args(rest)


def default_execution(adapter, ns):
    """Adapter-defined default execution config."""
    if hasattr(adapter, "default_execution"):
        return adapter.default_execution(ns)
    return adapter.execution_config(ns)
