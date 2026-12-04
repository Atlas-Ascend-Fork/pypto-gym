# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared logging configuration for the pypto-dashboard-visualizer CLI scripts."""

import logging
import sys


def configure_logging(logger):
    """Send INFO to stdout and WARNING/ERROR to stderr, with a message-only format."""
    fmt = logging.Formatter("%(message)s")
    h_out = logging.StreamHandler(sys.stdout)
    h_out.setFormatter(fmt)
    h_out.addFilter(lambda rec: rec.levelno < logging.WARNING)
    h_err = logging.StreamHandler(sys.stderr)
    h_err.setFormatter(fmt)
    h_err.setLevel(logging.WARNING)
    logger.setLevel(logging.INFO)
    logger.addHandler(h_out)
    logger.addHandler(h_err)
    logger.propagate = False
