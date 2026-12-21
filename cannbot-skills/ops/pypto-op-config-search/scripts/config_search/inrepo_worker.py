#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""In-repo NPU worker for the config-search CLI.

The default ``run_worker`` path shells out to ``config_search.inrepo_worker``.
Override with ``PYPTO_OP_CONFIG_SEARCH_WORKER_MODULE`` if an external worker is required.
This module is invoked the same way
(``python -m config_search.inrepo_worker --program <path> --output <metrics>``)
with ``cwd`` set to the candidate workdir.

It does three things, all inside the candidate workdir:

1. Loads the auto-generated ``program.py`` (``entrypoint()`` -> ``make_inputs`` /
   ``call_kernel``) and the auto-generated ``_measure.py`` (``measure_payload``).
2. Calls ``measure_payload((make_inputs, call_kernel), output_dir=os.getcwd())``,
   which runs the kernel with ``pypto.set_debug_options(runtime_debug_mode=1)``
   (so the framework writes ``bubble_analysis.log`` under ``./output/output_<ts>/``),
   validates the kernel output against the golden, and parses the device span
   via the perf-analyzer skill's ``analyze_perf.py``.
3. Writes the returned metrics dict to the ``--output`` path as JSON.

The CLI's ``_measure_via_perf_analyzer`` then re-parses ``bubble_analysis.log``
through ``perf_analyzer_meas.parse_device_span`` (the same perf-analyzer
``analyze_perf.py``) for the authoritative timing, so the device-span provenance
is the perf-analyzer skill, not this worker.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from config_search.console_out import echo


class _RobustEncoder(json.JSONEncoder):
    """Encode numpy / jax scalars and arrays that may sneak into metrics."""

    def default(self, o):
        """Return a JSON-able stand-in for ``o`` (list, scalar or None for nan/inf)."""
        if hasattr(o, "tolist"):
            try:
                return o.tolist()
            except Exception:
                pass  # last-resort coercion: fall through to the next conversion
        if hasattr(o, "item"):
            try:
                v = o.item()
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    return None
                return v
            except Exception:
                pass  # fall through to the base encoder's TypeError
        return super().default(o)


def _load_module_from_path(name: str, path: str):
    """Import the file ``path`` as module ``name`` (registered in ``sys.modules``) and return it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name!r} from {path!r}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    """Run the generated program once; write its metrics JSON to ``--output``. Return the exit code."""
    p = argparse.ArgumentParser(prog="config_search.inrepo_worker")
    p.add_argument("--program", required=True, help="path to the auto-generated candidate program.py")
    p.add_argument("--output", required=True, help="path to write the metrics JSON file")
    args = p.parse_args(argv)

    workdir = os.getcwd()
    sys.path.insert(0, workdir)

    program_path = args.program
    measure_path = os.path.join(workdir, "_measure.py")
    if not os.path.isfile(measure_path):
        echo(f"inrepo_worker: _measure.py missing in workdir {workdir}", err=True)
        return 2

    try:
        program_mod = _load_module_from_path("candidate_program", program_path)
        measure_mod = _load_module_from_path("candidate_measure", measure_path)

        payload = program_mod.entrypoint()
        metrics = measure_mod.measure_payload(payload, output_dir=workdir)
    except Exception as exc:  # capture for diagnosis
        import traceback

        tb = traceback.format_exc()
        err_path = Path(workdir) / "_worker_error.txt"
        try:
            err_path.write_text(tb, encoding="utf-8")
        except Exception:
            pass  # the traceback is echoed below anyway
        echo(f"inrepo_worker: measure_payload failed: {exc}\n{tb}", err=True)
        return 3

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic: the coordinator may read metrics.json while this process is
    # still alive (--kill-after-metrics-s, --accept-late-metrics).
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(metrics, indent=2, cls=_RobustEncoder), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
