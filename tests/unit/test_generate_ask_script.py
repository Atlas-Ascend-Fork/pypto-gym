# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test the generated CLI with and without its optional PyPTO kernel package."""

import json
import os
from pathlib import Path
import subprocess
import sys


GENERATOR = (
    Path(__file__).resolve().parents[2]
    / "cannbot-skills/model/pypto-fused-op-integration/scripts/generate_ask_script.py"
)
MISSING_PACKAGE = "pypto_gym_test_missing_kernels"


def _write_model_stubs(tmp_path):
    (tmp_path / "torch.py").write_text(
        "from contextlib import nullcontext\n"
        "from types import SimpleNamespace\n"
        "npu = SimpleNamespace(set_device=lambda _: None, reset_peak_memory_stats=lambda: None, "
        "synchronize=lambda: None, max_memory_allocated=lambda: 0)\n"
        "float16 = None\nno_grad = nullcontext\n",
        encoding="utf-8",
    )
    (tmp_path / "torch_npu.py").touch()
    (tmp_path / "transformers.py").write_text(
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "class Tokens(dict):\n"
        "    input_ids = SimpleNamespace(shape=(1, 1))\n"
        "    def to(self, device): return self\n"
        "class AutoTokenizer:\n"
        "    pad_token_id = 0\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, *args, **kwargs): return cls()\n"
        "    def __call__(self, *args, **kwargs): return Tokens()\n"
        "    def decode(self, *args, **kwargs): return 'example'\n"
        "class AutoModelForCausalLM:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, *args, **kwargs):\n"
        "        Path('model_loaded').touch()\n"
        "        return cls()\n"
        "    def generate(self, **kwargs): return Output()\n"
        "class Output:\n"
        "    shape = (1, 2)\n"
        "    def __getitem__(self, index): return [0, 1]\n",
        encoding="utf-8",
    )


def _run_generated_cli(args, directory):
    return subprocess.run(
        args,
        cwd=directory,
        env=dict(os.environ, PYTHONPATH=str(directory)),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )


def test_generated_cli_requires_kernels_only_when_requested(tmp_path):
    _write_model_stubs(tmp_path)
    model_loaded = tmp_path / "model_loaded"
    generated = tmp_path / "generated"
    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(GENERATOR),
            "--model-name",
            "Example",
            "--script-dir",
            str(generated),
            "--pto-package",
            MISSING_PACKAGE,
        ],
        check=True,
        timeout=20,
    )
    report = tmp_path / "report.json"
    cmd = [
        sys.executable,
        "-S",
        "-X",
        "utf8",
        str(generated / "ask_Example.py"),
        "--model-path",
        str(tmp_path),
        "--report-file",
        str(report),
    ]
    failed = _run_generated_cli([*cmd, "--use-pto"], tmp_path)

    assert failed.returncode != 0
    assert "PyPTO requested" in failed.stderr and MISSING_PACKAGE in failed.stderr
    assert not model_loaded.exists()
    assert not report.exists()

    eager = _run_generated_cli(cmd, tmp_path)

    assert eager.returncode == 0, eager.stderr
    assert model_loaded.is_file()
    assert json.loads(report.read_text(encoding="utf-8"))["mode"] == "eager"
