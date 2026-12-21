# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``Interp``: the interpreter composed of its mixins."""

from __future__ import annotations

from .core import InterpCore
from .expr import ExprMixin
from .calls import CallMixin
from .kernel_ops import KernelOpMixin
from .stmt import StmtMixin


class Interp(StmtMixin, KernelOpMixin, CallMixin, ExprMixin, InterpCore):
    """Abstract interpreter of a PyPTO impl that records on-chip memory events.

    ``ev`` dispatches an expression node to ``ev_<node type>`` and ``exec_stmt``
    a statement to ``ex_<node type>`` (lower-case); a missing handler yields
    ``UNK`` / does nothing.  The handlers live in the mixins this class composes.
    """
