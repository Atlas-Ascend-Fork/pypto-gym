# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""GDR Backward PyPTO kernel package (qwen3_5).

Re-exports the fused chunk gated-delta-rule backward wrapper.
The golden reference implementation has been moved to
``ops/tensor/qwen3_5/gdr_bwd/tests/gdr_bwd_golden.py``.
"""
__all__ = [
    "chunk_gated_delta_rule_backward_wrapper",
]

from .op_kernel.gdr_bwd_impl import chunk_gated_delta_rule_backward_wrapper
