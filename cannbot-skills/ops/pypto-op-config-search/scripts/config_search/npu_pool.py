# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One coordinator thread per NPU; each compile/measure is a fresh process.

The pool threads only claim jobs and call Optuna ask/tell (that study must
stay in one process). They do not JIT-compile. ``run_job`` shells out to a
new process group per candidate and kills that group when the job ends, the
same isolation sequential ``tune`` always had.

Each coordinator is pinned to one device id and pulls the next job atomically:

* if the warmup/pending pool is non-empty, pop from it
* otherwise ask Optuna

``claim_job`` / ``on_result`` are supplied by the search driver and must
serialize ledger, budget, and Optuna ask/tell themselves.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable, Sequence


def parse_device_ids(value: Any) -> tuple[int, ...]:
    """Parse ``4`` / ``"0,1,2"`` / ``(0, 1)`` into a unique ordered tuple."""
    if value is None:
        raise ValueError("device id list is empty")
    if isinstance(value, bool):
        raise ValueError(f"invalid device id: {value!r}")
    if isinstance(value, int):
        parts: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("device id list is empty")
        parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("device id list is empty")
    seen: set[int] = set()
    out: list[int] = []
    for raw in parts:
        try:
            device = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid device id: {raw!r}") from exc
        if device < 0:
            raise ValueError(f"device id must be >= 0, got {device}")
        if device in seen:
            continue
        seen.add(device)
        out.append(device)
    if not out:
        raise ValueError("device id list is empty")
    return tuple(out)


def run_npu_pool(
    device_ids: Sequence[int],
    *,
    claim_job: Callable[[], Any | None],
    run_job: Callable[[Any, int], Any],
    on_result: Callable[[Any, Any, int], None] | None = None,
) -> None:
    """Run ``claim_job`` / ``run_job`` on one coordinator thread per NPU.

    ``claim_job`` returns the next job or ``None`` to stop that coordinator.
    ``run_job(job, device_id)`` must spawn a fresh compile process (and kill
    it afterwards). ``on_result(job, result, device_id)`` records the outcome.
    An exception from ``claim_job``, ``run_job``, or ``on_result`` stops that
    coordinator; remaining coordinators keep claiming until they also see
    ``None``. The first exception is re-raised after the pool joins.
    """
    devices = parse_device_ids(tuple(int(d) for d in device_ids))
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def _capture(exc: BaseException) -> None:
        """Remember an exception raised in a worker thread."""
        with errors_lock:
            errors.append(exc)

    def worker(device_id: int) -> None:
        """Claim and run jobs on one NPU until none are left or one fails."""
        while True:
            try:
                job = claim_job()
            except BaseException as exc:  # surface to caller
                _capture(exc)
                return
            if job is None:
                return
            try:
                result = run_job(job, int(device_id))
                if on_result is not None:
                    on_result(job, result, int(device_id))
            except BaseException as exc:  # surface to caller
                _capture(exc)
                return

    with ThreadPoolExecutor(
        max_workers=len(devices),
        thread_name_prefix="npu-eval",
    ) as pool:
        futs = [pool.submit(worker, device) for device in devices]
        wait(futs)
        for fut in futs:
            exc = fut.exception()
            if exc is not None:
                errors.append(exc)
    if errors:
        raise errors[0]
