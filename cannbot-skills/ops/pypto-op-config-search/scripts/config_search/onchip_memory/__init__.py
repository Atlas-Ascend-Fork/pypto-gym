# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static on-chip memory check for patched PyPTO candidates (``onchip_memory`` rule).

Entry point: :func:`check` (``check_ex`` also returns trace info). It walks the
Python AST of the candidate impl (kernel, helpers, host wrapper), of the test's
``make_inputs`` and, when needed, of the golden's ``gen_inputs`` to learn
tensor shapes and dtypes. No kernel code is imported or executed.

Per-op rules reproduce the PyPTO compiler checks that raise
``TENSOR_MEMORY_ALLOCATION`` / ``ERR_CONFIG_ALIGNMENT``:

* UB: ``CheckOpBufferSize`` (``schedule_base.h``) sums the raw tile bytes of the
  distinct tensors of one op; vector tiles are clipped to the tensor shape
  (``binary.cpp``); an output may reuse an input buffer only when that input
  has one consumer and the same byte size (``merge_src_dst_buffer.cpp``).
  Multi-tile reduces (``TILE_PAIR*``), single-tile reduces (``ROW*_SINGLE``),
  topk/``BITSORT`` and casts carry the workspace of ``reduction.cpp`` /
  ``sort.cpp``.
* L0A/L0B/L0C: clipped Cube L0 tiles, padded per ``pad_local_buffer.cpp``.
* ``CheckCubeTiling`` alignment: ``kL0*bytes(A)`` and ``nL0*bytes(B)`` multiples
  of 32 bytes.

Every rule is a lower bound. Unresolved shapes or dtypes do not trigger rejection.
Re-validate after a PyPTO upgrade (workspace formulas and padding may change).
"""

__all__ = ["check", "check_ex"]

from .check import check, check_ex
