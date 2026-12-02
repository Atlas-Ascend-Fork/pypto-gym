# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import json
import logging

from host_support import CONVERT, definitions


def test_failed_model_load_replaces_prior_success_evidence(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"pt": {"status": "PASS"}}))

    def fail_load(*args):
        raise ValueError("controlled missing local model")

    from contextlib import nullcontext

    function = definitions(
        CONVERT / "run.py",
        ["process_model"],
        OUT=tmp_path / "outputs",
        RESULTS=tmp_path,
        CACHE=tmp_path,
        TARGET_FORMATS=["pt", "onnx"],
        load=fail_load,
        master_logger=lambda: logging.getLogger(__name__),
        timed=lambda *args: nullcontext(),
        json=json,
    )["process_model"]
    result = function("model")
    assert json.loads(path.read_text()) == result
    assert all(r["status"] == "LOAD_FAIL" for r in result.values())
