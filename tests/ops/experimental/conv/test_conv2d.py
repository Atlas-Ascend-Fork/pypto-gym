#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conv2D (PyPTO-Pro) performance-scenario suite — 19 convolution specs
(shape / stride / padding / dilation / dtype / groups) with analytically
derived, per-spec measured launch configs. Kernel lives in
ops/pro/experimental/conv/op_kernel/conv2d.py (padding-runtime,
multi-core grid-stride, double-buffered, chunked weight residency).

Each case runs in a fresh interpreter via subprocess: torch_npu refuses
NPU re-initialization in a forked child once the runtime was initialized
in the parent (conftest queries the SoC version there), so exec is the
safe pattern — same approach as the xrunfk runner.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_CONV = Path(__file__).resolve().parents[4] / "ops" / "pro" / "experimental" / "conv"
_KERNEL = _CONV / "op_kernel"

SPECS = [
    ("ConvPerf_001", [6, 32, 352, 640], [64, 32, 3, 3], [2, 2], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_002", [6, 64, 176, 320], [64, 64, 3, 3], [2, 2], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_003", [6, 64, 88, 160], [64, 64, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_004", [6, 64, 176, 320], [64, 64, 1, 1], [2, 2], [0, 0, 0, 0], [1, 1]),
    ("ConvPerf_005", [6, 64, 88, 160], [128, 64, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_006", [6, 128, 88, 160], [128, 128, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_007", [6, 64, 88, 160], [128, 64, 1, 1], [1, 1], [0, 0, 0, 0], [1, 1]),
    ("ConvPerf_008", [6, 128, 88, 160], [128, 128, 3, 3], [2, 2], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_009", [6, 128, 44, 80], [128, 128, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_010", [6, 128, 88, 160], [128, 128, 1, 1], [2, 2], [0, 0, 0, 0], [1, 1]),
    ("ConvPerf_011", [6, 128, 44, 80], [256, 128, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_012", [6, 256, 44, 80], [256, 256, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_013", [6, 128, 44, 80], [256, 128, 1, 1], [1, 1], [0, 0, 0, 0], [1, 1]),
    ("ConvPerf_014", [6, 256, 44, 80], [256, 256, 3, 3], [2, 2], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_015", [6, 256, 22, 40], [256, 256, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_016", [6, 256, 44, 80], [256, 256, 1, 1], [2, 2], [0, 0, 0, 0], [1, 1]),
    ("ConvPerf_017", [6, 256, 22, 40], [512, 256, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_018", [6, 512, 22, 40], [512, 512, 3, 3], [1, 1], [1, 1, 1, 1], [1, 1]),
    ("ConvPerf_019", [6, 256, 22, 40], [512, 256, 1, 1], [1, 1], [0, 0, 0, 0], [1, 1]),
]

# Measured per-spec winner (structure A = weight-resident c_out-outer,
# structure B = fmap-hoisted chunked residency), profiled with the CANN
# profiler; see ops/pro/experimental/conv/RESULTS.md. ``lh`` is the L1 window
# row count (l1_h): chosen so that lh*out_w is a multiple of BM (no M padding)
# and the L0C accumulators stay under ~128KiB. ``wr`` is weight_resident_steps:
# leading c_in steps whose weights stay resident in L1 (the rest are streamed
# per row group), letting case_018 use BN=64 although its full weight set
# exceeds L1.
TUNED_CONFIGS = {
    'ConvPerf_001': {'tile': '[320, 16, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 48, 'lh': 2},
    'ConvPerf_002': {'tile': '[320, 16, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 48, 'lh': 6},
    'ConvPerf_003': {'tile': '[320, 16, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 48, 'lh': 6},
    'ConvPerf_004': {'tile': '[320, 64, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 32, 'lh': 2},
    'ConvPerf_005': {'tile': '[160, 32, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'l0k': 96, 'lh': 3},
    'ConvPerf_006': {'tile': '[320, 16, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 48, 'lh': 6},
    'ConvPerf_007': {'tile': '[160, 64, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'l0k': 64, 'lh': 2},
    'ConvPerf_008': {'tile': '[80, 16, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 3},
    'ConvPerf_009': {'tile': '[80, 16, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 3},
    'ConvPerf_010': {'tile': '[80, 128, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'lh': 2},
    'ConvPerf_011': {'tile': '[96, 16, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 6},
    'ConvPerf_012': {'tile': '[96, 32, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 6},
    'ConvPerf_013': {'tile': '[80, 128, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'lh': 4},
    'ConvPerf_014': {'tile': '[80, 16, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 6},
    'ConvPerf_015': {'tile': '[80, 16, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 6},
    'ConvPerf_016': {'tile': '[112, 128, 64]', 'chunk': 2, 'l1': None, 'resident': False, 'lh': 2},
    'ConvPerf_017': {'tile': '[112, 32, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 14},
    'ConvPerf_018': {'tile': '[112, 32, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'l0k': 144, 'lh': 11,
                     'wr': 3},
    'ConvPerf_019': {'tile': '[80, 128, 64]', 'chunk': 1, 'l1': None, 'resident': False, 'lh': 6},
}

pytestmark = pytest.mark.soc("950")


def _run_case(spec):
    name, fmap, weight, stride, padding, dilation = spec
    tuned = TUNED_CONFIGS[name]
    tile = tuned["tile"]
    if isinstance(tile, str):
        tile = json.loads(tile)
    case = {
        "case_index": name,
        "batch_size": fmap[0], "input_shape": fmap[2:], "in_channels": fmap[1],
        "out_channels": weight[0], "kernel_size": weight[2:], "stride": stride,
        "padding": padding[:2], "dilation": dilation, "groups": 1,
        "dtype": "bfloat16", "tile_shape": tile, "core_num": 32,
    }
    cmd = [sys.executable, "-c",
           "import sys, json; sys.path.insert(0, {op_kernel!r}); "
           "from conv2d import run_case; "
           "run_case(0, json.loads(sys.argv[1]), c_out_chunk={chunk}, "
           "weight_l0_resident={resident}, l1_shape={l1}, l0_k={l0k}, l1_h={lh}, "
           "weight_resident_steps={wr})".format(
               op_kernel=str(_KERNEL), chunk=tuned["chunk"],
               resident=tuned["resident"], l1=tuned["l1"], l0k=tuned.get("l0k"),
               lh=tuned.get("lh", 1), wr=tuned.get("wr")),
           json.dumps(case)]
    env = dict(os.environ)
    env.setdefault("TILE_FWK_DEVICE_ID", "0")
    r = subprocess.run(cmd, env=env, cwd=str(_CONV))
    assert r.returncode == 0, f"{name} failed, see output above"


@pytest.mark.parametrize("spec", SPECS, ids=[s[0] for s in SPECS])
def test_conv2d_perf_spec(spec):
    _run_case(spec)
