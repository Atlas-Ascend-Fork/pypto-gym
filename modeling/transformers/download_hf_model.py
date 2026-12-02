#!/usr/bin/env python3
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Repository entry point for the standalone model-download utility."""

import importlib.util
from pathlib import Path
import shlex

_SCRIPT = (Path(__file__).resolve().parents[2] / "cannbot-skills/model/"
           "pypto-fused-op-integration/scripts/download_hf_model.py")
_SPEC = importlib.util.spec_from_file_location("_pypto_gym_model_downloader", _SCRIPT)
_DOWNLOADER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DOWNLOADER)

parse_args = _DOWNLOADER.parse_args
download_model = _DOWNLOADER.download_model
logger = _DOWNLOADER.logger


def main():
    args = parse_args()
    local_path = download_model(args)
    logger.info("Downloaded %s to %s", args.model_id, local_path)
    logger.info("export MODEL_PATH=%s", shlex.quote(local_path))


if __name__ == "__main__":
    main()
