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
"""Single-launch strict/trusted MoonEP plan with exact integer outputs.

Strict mode checks inputs on the device. Trusted mode expects in-range
expert IDs
and their exact local histogram. Demand exchange, placement and VID assignment
share one launch. Workspace and public outputs are packed tensors.
"""

from itertools import count
import threading
from weakref import WeakKeyDictionary
import torch
import pypto_pro.language as pl
import pypto_pro.language.distribute as pld
from moonep_plan_single_rank import moonep_local_latest_kernel
from moonep_plan_flow import run_dist_plan
from moonep_plan_layout import (
    cu_elems,
    etc_end,
    padded_experts,
    public_elems,
    workspace_spans,
)


@pl.jit(arch="3510", auto_mutex=False, schedmode=1)
def moonep_latest_kernel(
    win: pld.Window,
    ready: pl.Tensor[[pl.STATIC], pl.DT_INT64],
    workspace: pl.Tensor[[pl.STATIC], pl.DT_INT32],
    tpe: pl.Tensor[[pl.STATIC], pl.DT_INT32],
    topk: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_INT32],
    public: pl.Tensor[[pl.STATIC], pl.DT_INT32],
    padded_dem: pl.Tensor[[pl.STATIC, pl.STATIC], pl.DT_INT32],
    workers: pl.DT_INT64, epoch: pl.DT_INT64, strict_mode: pl.DT_INT64,
):
    with pl.section_vector():
        run_dist_plan(
            win, ready, workspace, tpe, topk, public, padded_dem, workers,
            epoch, strict_mode,
        )


def _plan_kernel(kernel):
    """Reuse shape binding within this plan; retain JIT launch and
    exception metadata."""
    from copy import copy

    bind = getattr(kernel, "_bind_runtime_args", None)
    spec = getattr(kernel, "_shape_signature_spec", None)
    if bind is None or spec is None:
        return kernel
    local = copy(kernel)
    slots = tuple(t.parameter_index for t in spec.tensors)
    previous_key = previous_binding = None

    def bind_if_changed(args):
        nonlocal previous_key, previous_binding
        # Include every tensor dimension and dtype; no address or tensor
        # is retained.
        tensors = (args[i] for i in slots)
        key = tuple(
            (t.shape, t.dtype) if isinstance(t, torch.Tensor) else type(t)
            for t in tensors
        )
        if key != previous_key:
            binding = bind(args)
            previous_binding, previous_key = binding, key
        return previous_binding

    setattr(local, "_bind_runtime_args", bind_if_changed)
    return local


_window_numbers = WeakKeyDictionary()


class _PlanWindow:
    """Own the registered buffers and their collective window on one
    process group."""

    def __init__(self, group, expert_capacity, device):
        ranks = group.size()
        row_width = (expert_capacity + 7) // 8 * 8
        self.rows = torch.empty(
            ranks * row_width, dtype=torch.int32, device=device
        )
        self.ready = torch.zeros(ranks * 64, dtype=torch.int64, device=device)
        # Collective construction order is identical on the ranks of
        # this group.
        number = next(_window_numbers.setdefault(group, count()))
        self.handle = pld.create_window(
            group,
            name=f"moonep_plan_{number}",
            memories=[
                (self.rows, pld.Protocol.UB_MEM),
                (self.ready, pld.Protocol.UB_MEM),
            ],
        )

    def close(self):
        self.handle.close()


class LatestDistributedPlan:
    """Latest single-home policy, one JIT launch and two intra-rank barriers.

    The default validate_inputs=False trusts in-range expert IDs and an
    exact local
    histogram. Results for invalid device values are undefined.
    The zero placeholders are read-only in trusted mode. Host shape/dtype,
    stream, epoch and lifetime checks remain enabled in both modes.

    Experimental matched-core probe accepts up to min(resident, 56) workers.
    This isolated build is not a generalization claim.
    This acceptance bound does not establish a hardware or framework limit.

    Collectively construct once; call in identical order on every rank.

    Input tpe[E] is the local topk histogram. No host tensor operations or
    data collectives implement exchange. Direct calls use the creating NPU
    stream. Consume outputs on that stream before the next call reuses them.
    """

    def __init__(
        self,
        group,
        experts,
        tokens,
        topk,
        workers=None,
        validate_inputs=False,
        *,
        _window=None,
        _initial_epoch=0,
    ):
        """Allocate workspace for fixed E, S and K on the current NPU
        and stream.

        Multi-rank callers create the Window collectively unless the context
        supplies one. A single-rank plan uses local storage for demand.
        """
        r, e, s, k = group.size(), experts, tokens, topk
        self._validate_dimensions(r, e, s, k, validate_inputs)
        self._strict_mode = int(validate_inputs)
        self.workers = self._choose_workers(r, s, k, validate_inputs, workers)
        self._plan_kernel = _plan_kernel(
            moonep_local_latest_kernel if r == 1 else moonep_latest_kernel
        )
        self.r, self.e, self.s, self.k = r, e, s, k
        self.device = torch.device("npu", torch.npu.current_device())
        self.stream = torch.npu.current_stream().npu_stream
        self._epoch = _initial_epoch
        self._prepared = False
        self._submission_failed = False
        self.closed = False
        self.lock = threading.Lock()
        aligned = self._allocate_workspace(r, e, s, k, validate_inputs)
        self._owns_window = r > 1 and _window is None
        self.window = (
            _PlanWindow(group, e, self.device)
            if self._owns_window
            else _window
        )
        self.win = None if self.window is None else self.window.handle
        if r == 1:
            self.padded_dem = torch.empty(
                (1, aligned), dtype=torch.int32, device=self.device
            )
        else:
            if self.win.nrank() != r or self.window.rows.numel() < r * aligned:
                raise ValueError("window does not cover the demand matrix")
            self.padded_dem = self.window.rows[: r * aligned].view(r, aligned)
            self.ready = self.window.ready
        if _initial_epoch:
            # A resized workspace shares a live Window and its monotonic epoch.
            self.buffers[16].zero_()

    def __call__(self, tpe, topk):
        """Enqueue one round with a local histogram [E] and expert IDs [S, K].

        Both inputs must be contiguous int32 tensors on the creating device.
        The six returned tensors are (zero, cu, copies, zero, flat_vids,
        status).
        The two zero entries alias. Consume or copy the results on the creating
        stream before the next round reuses their storage.
        """
        return self._launch(tpe, topk)

    @property
    def epoch(self):
        """Return the epoch of the last successful kernel submission."""
        return self._epoch

    @property
    def submission_failed(self):
        """Return whether a submission error prevents reuse of this plan."""
        return self._submission_failed

    @staticmethod
    def _validate_dimensions(r, e, s, k, validate_inputs):
        if not (1 <= r <= 128 and r <= e <= 1024 and e % r == 0):
            raise ValueError("invalid R/E")
        if not (s >= 1 and k >= 1) or (validate_inputs and s * k >= 2**31):
            raise ValueError("S/K invalid or int32 overflow")
        if validate_inputs and k > e:
            raise ValueError(
                "strict validation requires distinct expert IDs within "
                "each token"
            )
        if not isinstance(validate_inputs, bool):
            raise ValueError("validate_inputs must be bool")

    @staticmethod
    def _choose_workers(r, s, k, validate_inputs, workers):
        from pypto_pro.runtime.platform import get_platform_info

        try:
            resident = int(get_platform_info().vector_core_num)
        except Exception:
            resident = 8
        resident = min(resident if resident > 0 else 8, 64)
        default_workers = (
            min(r, 8)
            if validate_inputs
            else min(resident, 32, max(r, (s * k + 127) // 128))
        )
        selected = default_workers if workers is None else workers
        if not isinstance(selected, int) or not 1 <= selected <= min(
            resident, 56
        ):
            raise ValueError(
                "workers exceed resident AIV cores or current "
                "acceptance-domain limit (experimental strict/trusted: 56)"
            )
        return selected

    def launch_packed(self, tpe, topk, packed, stream):
        """Submit into the caller's packed output on its transport stream."""
        self._launch(tpe, topk, packed=packed, stream=stream)

    def close(self):
        """Synchronize the device and close any Window owned by this plan.

        All ranks participate when closing an owned Window. The context closes
        a borrowed Window. Repeated calls after successful closure are safe.
        """
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("concurrent close")
        try:
            self._release_window()
        finally:
            self.lock.release()

    def _release_window(self):
        if self.closed:
            return
        torch.npu.synchronize(self.device)
        self._close_owned_window()
        self.closed = True

    def _close_owned_window(self):
        if self.win is None:
            return
        if self._owns_window:
            self.win.close()

    def _allocate_workspace(self, r, e, s, k, _validate_inputs):
        # Validation slots stay one per token. The flag selects
        # strict_mode only.
        spans, total = workspace_spans(r, e, s, k)
        self.workspace = torch.empty(
            total, dtype=torch.int32, device=self.device
        )
        if self.workspace.data_ptr() % 512:
            raise RuntimeError(
                "workspace allocator must provide 512-byte alignment"
            )
        views = {}
        for name, shape, offset, size in spans:
            views[name] = self.workspace.narrow(0, offset, size).view(shape)
        self._bind_public(r, e, s * k)
        self._bind_buffer_list(views)
        self.dem = views.get("dem")
        self.padded_tpe = views.get("padded_tpe")
        self.hist_error = views.get("hist_error")
        self.validation = views.get("validation")
        self.zero_out = views.get("zero")
        self.err_out = views.get("errors")
        return padded_experts(e)

    def _bind_public(self, ranks, experts, routes):
        # Consecutive public outputs may share a 512-byte producer line.
        self.public = torch.empty(
            public_elems(ranks, experts, routes),
            dtype=torch.int32,
            device=self.device,
        )
        cu_count = cu_elems(ranks, experts)
        end = etc_end(ranks, experts)
        self._cu_size = cu_count
        self._etc_end = end
        aligned_cu = cu_count % 128 == 0
        aligned_etc = end % 128 == 0
        self._aligned_public_outputs = aligned_cu and aligned_etc
        self.cu_out = self.public.narrow(0, 0, cu_count)
        self.etc_out = self.public.narrow(0, cu_count, experts).view(
            ranks, experts // ranks
        )
        self.vid_out = self.public.narrow(0, end, routes)

    def _bind_buffer_list(self, views):
        buffers = [None] * 18
        slots = (
            ("dem", 0),
            ("rem", 1),
            ("order", 2),
            ("loads", 3),
            ("jrep", 4),
            ("overflow", 7),
            ("counts", 8),
            ("pcnt", 9),
            ("dpre", 10),
            ("fixed", 11),
            ("ord_rank", 12),
            ("ord_end", 13),
            ("state", 14),
            ("zero", 16),
            ("errors", 17),
        )
        for name, index in slots:
            buffers[index] = views.get(name)
        buffers[5] = self.etc_out
        buffers[6] = self.cu_out
        buffers[15] = self.vid_out
        self.buffers = buffers

    def _submit(self, args, next_epoch):
        # Separate the first compile (retryable) from a potentially
        # submitted launch.
        if not self._prepared:
            getattr(self._plan_kernel, "_ensure_compiled")(args)
            self._prepared = True
        launch = self._plan_kernel[None, self.workers]
        try:
            launch(*args)
        except BaseException:
            # The launcher may already have enqueued work using next_epoch.
            self._submission_failed = True
            raise
        self._epoch = next_epoch

    def _check_launch(self, tpe, topk, stream):
        if self.closed:
            raise RuntimeError("Window closed")
        if self._submission_failed:
            raise RuntimeError(
                "Previous kernel submission failed; collectively recreate "
                "the MoonEP context"
            )
        expected_stream = self.stream if stream is None else stream.npu_stream
        if (
            torch.npu.current_device() != self.device.index
            or torch.npu.current_stream().npu_stream != expected_stream
        ):
            raise RuntimeError("use the creating stream")
        for value, shape in ((tpe, (self.e,)), (topk, (self.s, self.k))):
            invalid_layout = value.shape != shape or not value.is_contiguous()
            if (
                invalid_layout
                or value.dtype != torch.int32
                or value.device != self.device
            ):
                raise ValueError(
                    "input shape/dtype/device/contiguity mismatch"
                )
        if self._epoch >= 2**63 - 1:
            raise OverflowError("recreate Window before epoch wraps")

    def _public_for_launch(self, packed):
        if packed is None:
            return self.public
        if self._aligned_public_outputs:
            return packed
        return self.public

    def _kernel_args(self, tpe, topk, public, next_epoch):
        tail = (
            self.workspace,
            tpe,
            topk,
            public,
            self.padded_dem,
            self.workers,
            next_epoch,
            self._strict_mode,
        )
        if self.r == 1:
            return (0, *tail)
        return (self.win, self.ready, *tail)

    def _finish_outputs(self, packed):
        if packed is None:
            values = (
                self.zero_out,
                self.cu_out,
                self.etc_out,
                self.zero_out,
                self.vid_out,
                self.err_out,
            )
            return values
        if self._aligned_public_outputs:
            return None
        try:
            torch.cat(
                (self.cu_out, self.etc_out.view(-1), self.vid_out), out=packed
            )
        except BaseException:
            # The public caller has not recorded its transport event yet.
            self._submission_failed = True
            raise
        return None

    def _launch(self, tpe, topk, *, packed=None, stream=None):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("concurrent use of DistributedPlan")
        try:
            self._check_launch(tpe, topk, stream)
            next_epoch = self._epoch + 1
            public = self._public_for_launch(packed)
            self._submit(
                self._kernel_args(tpe, topk, public, next_epoch), next_epoch
            )
            return self._finish_outputs(packed)
        finally:
            self.lock.release()
