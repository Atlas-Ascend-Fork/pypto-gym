# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Config-level search for generated PyPTO kernels.

Public API
----------
``kernel``        -- validate an impl/golden/test triple and discover patch sites
``tune_task``     -- guided search + Optuna tuning driver
``report``        -- per-run JSON / Markdown writers

This package is self-contained within this skill. The NPU worker subprocess
is started only when its code path is exercised (the CPU-only test suite
injects fakes for it).
"""

__all__ = ["KernelInputs", "TripleError", "load_kernel", "search_space"]

from . import search_space
from .kernel import KernelInputs, TripleError, load_kernel
