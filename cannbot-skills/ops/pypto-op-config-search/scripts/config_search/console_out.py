# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Human-readable console output through :mod:`logging`.

Config-search reports progress on stdout (``console.log``, the launcher log and
the agent read it) and a few errors on stderr.  :func:`echo` writes exactly the
text that ``print`` would write, through the ``config_search.out`` /
``config_search.err`` loggers.  Their handlers look up ``sys.stdout`` /
``sys.stderr`` at every record, so output still reaches a stream that was
swapped after import (the console tee of a search, pytest's capture).
"""

from __future__ import annotations

import logging
import sys

OUT_LOGGER_NAME = "config_search.out"
ERR_LOGGER_NAME = "config_search.err"


class CurrentStreamHandler(logging.StreamHandler):
    """Stream handler that writes to the current ``sys.<name>`` at each record."""

    def __init__(self, stream_name: str) -> None:
        """Bind the handler to ``sys.stdout`` (``"stdout"``) or ``sys.stderr``."""
        self._stream_name = stream_name
        super().__init__()
        self.terminator = ""  # echo() passes the line ending itself
        self.setFormatter(logging.Formatter("%(message)s"))

    @property
    def stream(self):
        """The stream ``sys.<name>`` refers to now."""
        return getattr(sys, self._stream_name)

    @stream.setter
    def stream(self, _value) -> None:
        """Ignore assignments: the stream is always looked up at emit time."""


def _console_logger(name: str, stream_name: str) -> logging.Logger:
    """Return logger ``name`` with one current-stream handler and no propagation."""
    logger = logging.getLogger(name)
    if not any(isinstance(h, CurrentStreamHandler) for h in logger.handlers):
        logger.addHandler(CurrentStreamHandler(stream_name))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


OUT = _console_logger(OUT_LOGGER_NAME, "stdout")
ERR = _console_logger(ERR_LOGGER_NAME, "stderr")


def echo(*parts: object, sep: str = " ", end: str = "\n", err: bool = False) -> None:
    """Write ``parts`` exactly as ``print`` with the same ``sep`` and ``end`` would, flushed.

    With ``err`` set, the text goes to stderr instead of stdout.  Every record
    is flushed at once.
    """
    text = sep.join(str(p) for p in parts) + end
    (ERR if err else OUT).info("%s", text)
