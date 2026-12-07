#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the real checkpoint loader and precision CLI using host files."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

import torch

SOURCE = Path(
    os.environ.get(
        "JIT_ACCURACY_SOURCE",
        Path(__file__).resolve().parents[1] / "scripts" / "compare_accuracy.py",
    )
)
SPEC = importlib.util.spec_from_file_location("jit_accuracy_under_test", SOURCE)
ACCURACY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ACCURACY
SPEC.loader.exec_module(ACCURACY)

PATH_CASES = [
    ("ordinary", "1_point"),
    ("dataset.data", "1_point"),
    ("ordinary", "1_point.data"),
    ("parent.data/child.data", "1_point.data.data"),
]
DTYPES = [
    (6, torch.float16),
    (7, torch.float32),
    (16, torch.float64),
    (3, torch.int32),
    (4, torch.int64),
    (8, torch.bfloat16),
]


def write_checkpoint(directory, checkpoint, tensor, dtype_id):
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory / f"{checkpoint}_0.data"
    filename.write_bytes(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    shape = "x".join(str(size) for size in tensor.shape)
    filename.with_suffix(".csv").write_text(f"dtype,{dtype_id}\nshape,{shape}\n")
    return filename


class CheckpointMetadataPathTest(unittest.TestCase):
    def test_actual_loader_preserves_path_dtype_shape_values(self):
        for (dtype_id, dtype), (folder, checkpoint) in product(DTYPES, PATH_CASES):
            with self.subTest(dtype=dtype, folder=folder, checkpoint=checkpoint):
                with tempfile.TemporaryDirectory() as directory:
                    expected = torch.arange(1, 7, dtype=dtype).reshape(2, 3)
                    filename = write_checkpoint(
                        Path(directory) / folder, checkpoint, expected, dtype_id
                    )
                    actual, found_dtype = ACCURACY.read_jit_data(str(filename))
                    self.assertEqual(found_dtype, dtype_id)
                    self.assertIsNotNone(actual)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_existing_decoy_metadata_in_other_directory_is_not_used(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = torch.tensor([1.0, 2.0], dtype=torch.float32)
            filename = write_checkpoint(
                Path(directory) / "dataset.data", "1_point", expected, 7
            )
            decoy = Path(str(filename).replace(".data", ".csv"))
            decoy.parent.mkdir(parents=True)
            decoy.write_text("dtype,3\nshape,2\n")
            actual, dtype_id = ACCURACY.read_jit_data(str(filename))
            self.assertEqual(dtype_id, 7)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_missing_adjacent_metadata_is_still_rejected(self):
        for folder in ["ordinary", "dataset.data"]:
            with (
                self.subTest(folder=folder),
                tempfile.TemporaryDirectory() as directory,
            ):
                filename = write_checkpoint(
                    Path(directory) / folder, "1_point", torch.ones(2), 7
                )
                filename.with_suffix(".csv").unlink()
                if folder == "dataset.data":
                    decoy = Path(str(filename).replace(".data", ".csv"))
                    decoy.parent.mkdir(parents=True)
                    decoy.write_text("dtype,7\nshape,2\n")
                self.assertEqual(ACCURACY.read_jit_data(str(filename)), (None, None))

    def test_real_cli_matches_saved_golden(self):
        for folder, checkpoint in PATH_CASES:
            with self.subTest(folder=folder, checkpoint=checkpoint):
                with tempfile.TemporaryDirectory() as directory:
                    work = Path(directory) / folder
                    tensor_dir = work / "output/output_host/tensor"
                    expected = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
                    write_checkpoint(tensor_dir, checkpoint, expected, 7)
                    golden = work / "golden"
                    golden.mkdir()
                    torch.save(expected, golden / f"golden_{checkpoint}.pt")
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(SOURCE),
                            "--work-dir",
                            str(work),
                            "--golden-dir",
                            str(golden),
                            "--output-dir",
                            "output_host",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )


if __name__ == "__main__":
    unittest.main()
