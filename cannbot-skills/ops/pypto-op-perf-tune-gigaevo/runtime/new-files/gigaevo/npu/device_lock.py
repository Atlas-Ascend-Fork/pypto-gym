# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Optional cross-process lock for repair preflight and Ascend measurement.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

_PROCESS_LOCKS: dict[str, tuple[int, int]] = {}


def _open_lock(path: str) -> int:
    """Create the lock file where the variable names it, readable by this account only, and return its descriptor.
    """
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)


def _held_by_this_process() -> str | None:
    """The lock file this process already holds, if any.
    """
    path = os.environ.get("GIGAEVO_NPU_LOCK_FILE")
    held = _PROCESS_LOCKS.get(path, (None, None))[0] if path else None
    return path if held == os.getpid() else None


def hold_device_for_process() -> None:
    """Acquire before device initialization; retain until this worker exits.

    Use only in one-shot or per-task-recycled workers. Function-level locking
    alone leaves entrypoint setup and interpreter/device teardown uncovered.
    """
    path = os.environ.get("GIGAEVO_NPU_LOCK_FILE")
    if not path or _held_by_this_process():
        return
    descriptor = _open_lock(path)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    except BaseException:
        os.close(descriptor)
        raise
    _PROCESS_LOCKS[path] = (os.getpid(), descriptor)


@contextmanager
def device_lock() -> Iterator[None]:
    """Hold the device for the body of the ``with`` block; a worker that already holds it for its whole
    life passes straight through. Closing the descriptor releases the lock, on every exit of the block.
    """
    if _held_by_this_process() or not os.environ.get("GIGAEVO_NPU_LOCK_FILE"):
        yield
        return
    descriptor = _open_lock(os.environ["GIGAEVO_NPU_LOCK_FILE"])
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)
