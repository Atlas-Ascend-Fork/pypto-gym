# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Profile one already validated PyPTO candidate in an isolated Ascend process.

Usage: python -m gigaevo.npu.profile_worker --runner cann|pypto ...
The two runners use separate processes because PyPTO debug instrumentation is
fixed at first compilation and must not contaminate the CANN capture.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

from gigaevo.npu._stdout import answer
from gigaevo.npu.device_lock import device_lock, hold_device_for_process
from gigaevo.npu.profile_metrics import summarize_cann, summarize_pypto_dir


def _load_candidate(path: Path, problem_dir: Path):
    sys.path.insert(0, str(problem_dir))
    spec = importlib.util.spec_from_file_location("pypto_profile_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.entrypoint()


def _run_cann(candidate: Path, problem_dir: Path, out_dir: Path) -> dict:
    import torch
    import torch_npu

    make_inputs, call_kernel = _load_candidate(candidate, problem_dir)
    inputs = make_inputs()
    call_kernel(inputs)  # compile outside the collection window
    torch.npu.synchronize()
    inputs = make_inputs()  # discard any buffer mutations from warmup
    from gigaevo.npu.pypto_devspan_dynamic import experimental_config

    experimental = experimental_config(
        torch_npu.profiler,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        l2_cache=True,
        export_type=[torch_npu.profiler.ExportType.Text],
    )
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        experimental_config=experimental,
        record_shapes=True,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
            str(out_dir), analyse_flag=True
        ),
    ) as profiler:
        call_kernel(inputs)
        torch.npu.synchronize()
        profiler.step()
    return summarize_cann(out_dir)


def _run_pypto(candidate: Path, problem_dir: Path, out_dir: Path) -> dict:
    import pypto
    import torch

    os.environ["TILE_FWK_OUTPUT_DIR"] = str(out_dir)
    pypto.set_debug_options(runtime_debug_mode=1)  # before first candidate compile
    log_path = out_dir / "runtime.log"
    saved_stdout, saved_stderr = os.dup(1), os.dup(2)
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        make_inputs, call_kernel = _load_candidate(candidate, problem_dir)
        properties = torch.npu.get_device_properties(
            int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
        )
        hardware = {
            key: int(getattr(properties, key))
            for key in ("cube_core_num", "vector_core_num")
            if getattr(properties, key, None) is not None
        }
        inputs = make_inputs()
        call_kernel(inputs)
        torch.npu.synchronize()
    finally:
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        os.close(log_fd)
        pypto.set_debug_options(runtime_debug_mode=0)
    summary = summarize_pypto_dir(out_dir)
    summary["hardware"] = hardware
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, choices=("cann", "pypto"))
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--problem-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        hold_device_for_process()
        with device_lock():
            if args.runner == "cann":
                summary = _run_cann(args.candidate, args.problem_dir, args.out_dir)
            else:
                summary = _run_pypto(args.candidate, args.problem_dir, args.out_dir)
    except Exception as exc:
        summary = {
            "status": "failed",
            "source": args.runner,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-5000:],
        }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    answer(
        json.dumps(
            {"status": summary["status"], "summary": str(args.out_dir / "summary.json")}
        )
    )
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
