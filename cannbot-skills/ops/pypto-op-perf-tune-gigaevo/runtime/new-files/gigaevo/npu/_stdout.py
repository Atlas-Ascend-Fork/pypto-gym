# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The answer of a command: lines on stdout, through the logging module and with nothing added around them.

A command whose stdout is read by a caller or a person at a terminal writes its lines with :func:`answer`. The
lines are log records, as the repository's rule for output asks, and they reach stdout as they are: no level, no
logger name, no timestamp.
"""

from __future__ import annotations

import logging
import sys

_CHANNEL = "gigaevo.command"


def answer(text: str = "") -> None:
    """Write ``text`` and a newline to stdout.
    """
    channel = logging.getLogger(_CHANNEL)
    channel.setLevel(logging.INFO)   # on its own: the root logger's level would drop these lines
    channel.handlers.clear()
    channel.propagate = False
    channel.addHandler(logging.StreamHandler(sys.stdout))
    channel.info("%s", text)
