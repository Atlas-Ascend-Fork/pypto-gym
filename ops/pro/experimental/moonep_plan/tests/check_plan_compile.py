# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify
# it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file
# except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF
# ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
# FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text
# of the License.
"""Compile the actual multi-AIV fused kernel; no NPU launch."""

import logging
import argparse
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_kernel"))
from moonep_plan_distributed import moonep_latest_kernel as moonep_dist_kernel
from moonep_plan_layout import (
    padded_experts,
    public_elems,
    route_count,
    workspace_total,
)
from moonep_plan_single_rank import moonep_local_latest_kernel
from pypto_pro.runtime.platform import normalize_arch
from pypto_pro.runtime.compile_config import get_jit_compile_config

logging.basicConfig(
    level=logging.INFO, stream=sys.stdout, format="%(message)s"
)
jit_runtime = import_module("pypto_pro.runtime.jit")
parser = argparse.ArgumentParser()
parser.add_argument("--ranks", type=int, default=4)
parser.add_argument("--experts", type=int, default=4)
parser.add_argument("--tokens", type=int, default=129)
parser.add_argument("--topk", type=int, default=2)
parser.add_argument(
    "--trusted",
    action="store_true",
    help="Label a trusted build (strict mode is a runtime argument)",
)
a = parser.parse_args()
moonep_latest_kernel = (
    moonep_local_latest_kernel if a.ranks == 1 else moonep_dist_kernel
)

r, e, s, k = a.ranks, a.experts, a.tokens, a.topk
routes = route_count(s, k)
pad = padded_experts(e)
shapes = dict(
    workspace=(workspace_total(r, e, s, k),),
    tpe=(e,),
    topk=(s, k),
    public=(public_elems(r, e, routes),),
    padded_dem=(1 if r == 1 else r, pad),
)
if r > 1:
    shapes["ready"] = (r * 64,)
bound = getattr(moonep_latest_kernel, "_bind_static_shapes")(shapes)
arch = normalize_arch("3510")
validation_mode = "trusted" if a.trusted else "strict"
build_dir = (
    Path.cwd()
    / ".pypto-env/plan-build"
    / f"r{r}-e{e}-s{s}-k{k}-{validation_mode}"
)
build_dir.mkdir(parents=True, exist_ok=True)
parse_ir = getattr(jit_runtime, "_parse_ir", None)
codegen = getattr(jit_runtime, "_codegen")
if parse_ir is not None:
    prepared = parse_ir(
        moonep_latest_kernel,
        arch,
        bound_signature=bound,
        build_dir=str(build_dir),
    )
    cg = codegen(prepared)
else:
    # Earlier registered-memory releases combine parsing with CCE generation.
    cg = codegen(
        moonep_latest_kernel.to_kernel_def(),
        arch,
        False,
        out_dir=str(build_dir),
        bound_signature=bound,
        static_signature=bound.static_signature,
    )
target = get_jit_compile_config().resolve_kernel_target(
    arch, has_cube=cg.has_cube, has_vector=cg.has_vector
)
so = getattr(jit_runtime, "_build_jit_so")(
    cg, arch, False, 180, target=target, schedmode=1
)
if not (so):
    raise AssertionError("binary compilation failed")
stage_barriers = cg.content.count("AscendC::SyncAll") + cg.content.count(
    "SYNCALL<"
)
if not (stage_barriers >= 2):
    raise AssertionError("expected conditional stage barriers")
logging.info("%s %s", "Fused binary PASS", so)
