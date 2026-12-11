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
"""Test submission failures with simulated compiler, launcher and tensors."""

import ast
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

KERNEL_DIR = Path(__file__).resolve().parents[1] / "op_kernel"


def host_class(filename, name, **dependencies):
    # The surrounding module decorates NPU kernels on import. Load the actual
    # host class independently so these tests can run without the NPU library.
    path = KERNEL_DIR / filename
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == name
    )
    exec(
        compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"),
        dependencies,
    )
    return dependencies[name]


class PlanSubmissionTest(unittest.TestCase):
    def setUp(self):
        self.torch = MagicMock()
        self.torch.npu.current_device.return_value = 0
        self.torch.npu.current_stream.return_value.npu_stream = 11
        cls = host_class(
            "moonep_plan_distributed.py",
            "LatestDistributedPlan",
            torch=self.torch,
        )
        self.plan = p = cls.__new__(cls)
        p.device = SimpleNamespace(index=0)
        p.stream, p.workers = 11, 4
        p.r, p.e, p.s, p.k = 2, 4, 1, 2
        p.win, p.ready, p.lock = object(), object(), threading.Lock()
        setattr(p, "_epoch", 0)
        setattr(p, "_strict_mode", 0)
        setattr(p, "_submission_failed", False)
        setattr(p, "_prepared", False)
        setattr(p, "_aligned_public_outputs", False)
        p.closed = False
        kernel = MagicMock()
        setattr(p, "_plan_kernel", kernel)
        self.launch = kernel.__getitem__.return_value
        self.kernel = kernel
        p.buffers = [MagicMock() for _ in range(18)]
        p.workspace = object()
        p.public = object()
        p.cu_out, p.etc_out, p.vid_out = (
            p.buffers[6],
            p.buffers[5],
            p.buffers[15],
        )
        p.zero_out, p.err_out = p.buffers[16], p.buffers[17]
        p.padded_tpe, p.padded_dem, p.hist_error, p.validation = (
            object() for _ in range(4)
        )

        def tensor(shape):
            return SimpleNamespace(
                shape=shape,
                dtype=self.torch.int32,
                device=p.device,
                is_contiguous=lambda: True,
            )

        self.inputs = tensor((4,)), tensor((1, 2))

    def test_first_compile_failure_retries_epoch_one(self):
        getattr(self.kernel, "_ensure_compiled").side_effect = [
            RuntimeError("compile"),
            None,
        ]
        with self.assertRaisesRegex(RuntimeError, "compile"):
            self.plan(*self.inputs)
        self.assertEqual(self.plan.epoch, 0)
        self.launch.assert_not_called()
        self.plan(*self.inputs)
        self.plan(*self.inputs)
        self.assertEqual(
            [call.args[-2] for call in self.launch.call_args_list], [1, 2]
        )
        self.assertEqual(
            getattr(self.kernel, "_ensure_compiled").call_count, 2
        )

    def test_uncertain_submission_blocks_retry_and_resize(self):
        self.launch.side_effect = RuntimeError("enqueue")
        with self.assertRaisesRegex(RuntimeError, "enqueue"):
            self.plan(*self.inputs)
        self.assertEqual(self.plan.epoch, 0)
        with self.assertRaisesRegex(RuntimeError, "recreate"):
            self.plan(*self.inputs)
        context_cls = host_class("moonep_plan_runtime.py", "_ContextPlan")
        context = context_cls.__new__(context_cls)
        context.plan = self.plan
        with self.assertRaisesRegex(RuntimeError, "recreate"):
            context.launch(
                self.inputs[0], SimpleNamespace(shape=(2, 2)), None, None
            )
        self.launch.assert_called_once()

    def test_completed_launch_commits_epoch_even_if_output_packing_fails(self):
        setattr(
            self.plan, "_epoch", 7
        )  # New shape sharing the existing context window.
        self.torch.cat.side_effect = RuntimeError("pack")
        with self.assertRaisesRegex(RuntimeError, "pack"):
            getattr(self.plan, "_launch")(*self.inputs, packed=object())
        self.assertEqual(self.plan.epoch, 8)
        self.assertEqual(self.launch.call_args.args[-2], 8)
        with self.assertRaisesRegex(RuntimeError, "recreate"):
            self.plan(*self.inputs)
        self.launch.assert_called_once()
        getattr(self.kernel, "_ensure_compiled").assert_called_once()


if __name__ == "__main__":
    unittest.main()
