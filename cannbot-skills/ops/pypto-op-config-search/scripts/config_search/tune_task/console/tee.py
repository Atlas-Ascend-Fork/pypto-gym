# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Copy of the search's stdout/stderr into ``<out>/console.log``."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from pathlib import Path
from typing import Any


# The NPU worker subprocess module. Default is the in-repo worker.
# Override with PYPTO_OP_CONFIG_SEARCH_WORKER_MODULE if an external worker
# is required. The agent-driven workflow (see
# pypto-op-config-search/SKILL.md) runs the kernel directly and does NOT need
# this worker -- it is only used by the CLI `tune` subcommand's default
# run_worker, and tests inject a fake worker_fn that never shells out.
WORKER_MODULE_DEFAULT = "config_search.inrepo_worker"


CONSOLE_LOG_NAME = "console.log"


_CONSOLE_TEE_DEPTH = 0


_WORKER_LOG_TAIL = 65536


class _TeeStream:
    """Write to the original stream and a log file."""

    def __init__(self, primary: Any, log_fh: Any):
        """Wrap the stream ``primary`` and the log file handle ``log_fh``."""
        self.primary = primary
        self.log_fh = log_fh

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attributes to the wrapped stream."""
        return getattr(self.primary, name)

    def write(self, data: Any) -> int:
        """Write ``data`` to the stream and the log; return the text length."""
        text = data if isinstance(data, str) else os.fsdecode(data)
        try:
            self.primary.write(text)
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )
        try:
            self.log_fh.write(text)
            self.log_fh.flush()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )
        return len(text)

    def flush(self) -> None:
        """Flush the stream and the log."""
        try:
            self.primary.flush()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )
        try:
            self.log_fh.flush()
        except Exception:
            logging.getLogger(__name__).debug(
                "Optional operation failed; keeping the existing fallback.", exc_info=True
            )

    def isatty(self) -> bool:
        """Whether the wrapped stream is a terminal."""
        try:
            return bool(self.primary.isatty())
        except Exception:
            return False


def _console_log_path(tc: "TuneConfig") -> Path:
    """Path of ``console.log`` in the output directory of ``tc``."""
    return tc.out_dir / CONSOLE_LOG_NAME


def _append_console(path: Path | None, text: str) -> None:
    """Append ``text`` to the console log ``path`` (no-op without a path); I/O errors are ignored."""
    if path is None or not text:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)
            if not text.endswith("\n"):
                fh.write("\n")
    except OSError:
        pass


@contextlib.contextmanager
def _tee_console(path: Path):
    """Duplicate stdout, stderr, and the Optuna logger into ``path``."""
    global _CONSOLE_TEE_DEPTH
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a", encoding="utf-8")
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(levelname)s %(asctime)s] %(name)s: %(message)s"))
    optuna_log = logging.getLogger("optuna")
    optuna_log.addHandler(handler)
    if optuna_log.level == logging.NOTSET or optuna_log.level > logging.INFO:
        optuna_log.setLevel(logging.INFO)
    if _CONSOLE_TEE_DEPTH > 0:
        try:
            yield path
        finally:
            optuna_log.removeHandler(handler)
            handler.close()
            fh.close()
        return
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(old_out, fh)
    sys.stderr = _TeeStream(old_err, fh)
    _CONSOLE_TEE_DEPTH += 1
    try:
        yield path
    finally:
        _CONSOLE_TEE_DEPTH -= 1
        sys.stdout, sys.stderr = old_out, old_err
        optuna_log.removeHandler(handler)
        handler.close()
        fh.close()
