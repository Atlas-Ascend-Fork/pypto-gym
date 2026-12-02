# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

from dataclasses import dataclass

import pytest

from host_support import CONVERT, definitions


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_port_rejects_source_alias_before_loading_or_writing(tmp_path, alias):
    source = tmp_path / "model.pt"
    source.write_bytes(b"original model evidence")
    target = source
    if alias != "same":
        target = tmp_path / "out.onnx"
        if alias == "symlink":
            target.symlink_to(source)
        else:
            import os

            os.link(source, target)
    namespace = definitions(
        CONVERT / "port.py",
        ["PortOptions", "_port"],
        dataclass=dataclass,
        VALID_FORMATS=("pt", "onnx", "safetensors"),
    )
    with pytest.raises(ValueError, match="same file"):
        namespace["_port"](
            source, target, namespace["PortOptions"]("pt", "onnx", (1,), None)
        )
    assert source.read_bytes() == b"original model evidence"


def test_equal_formats_keep_existing_error(tmp_path):
    namespace = definitions(
        CONVERT / "port.py",
        ["PortOptions", "_port"],
        dataclass=dataclass,
        VALID_FORMATS=("pt", "onnx", "safetensors"),
    )
    with pytest.raises(ValueError, match="nothing to do"):
        namespace["_port"](
            tmp_path / "a.pt",
            tmp_path / "b.pt",
            namespace["PortOptions"]("pt", "pt", (1,), None),
        )
