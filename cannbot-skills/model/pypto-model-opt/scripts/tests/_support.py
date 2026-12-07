# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared test helpers (repo pattern — ops/pypto-op-perf-panko-manual `scripts/tests/_support.py`):
ONE copy of the NPU probe + import preamble, so contracts cannot drift between test files.

- `import torch` BEFORE `import torch_npu` (a torch_npu-first import poisons
  the process env with TORCH_DEVICE_BACKEND_AUTOLOAD=0, breaking every later
  subprocess cell — importing this module fixes the order);
- device from TILE_FWK_DEVICE_ID, NEVER ASCEND_RT_VISIBLE_DEVICES (repo
  test convention);
- owns the sys.path preamble (scripts/ + this dir) and loads run.py once as
  `run_cli`, so _lib imports exactly as run.py imports them.
"""

import importlib.util
import os
import sys
from pathlib import Path

import torch

SKILL_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = SKILL_DIR / "scripts"
RUN_PY = SCRIPTS_DIR / "run.py"

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_spec = importlib.util.spec_from_file_location("run_cli", str(RUN_PY))
run_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_cli)


def npu_device(require_graph=False):
    """The NPU device for tests ('npu:<TILE_FWK_DEVICE_ID>') or None when
    NPU/torch_npu is unavailable.  require_graph: also require the
    NPUGraph capture API (torch.npu.NPUGraph / torch.npu.graph).
    """
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return None
    if not getattr(torch, "npu", None) or not torch.npu.is_available():
        return None
    if require_graph and not (hasattr(torch.npu, "NPUGraph")
                              and hasattr(torch.npu, "graph")):
        return None
    return f"npu:{int(os.environ.get('TILE_FWK_DEVICE_ID', 0))}"
