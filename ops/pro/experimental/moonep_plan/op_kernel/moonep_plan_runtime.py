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
"""Reuse a context Window and launch its plan on the caller's NPU stream."""

from weakref import WeakMethod

import torch
import torch.distributed as dist

from moonep_context import MAX_E
from moonep_plan_distributed import LatestDistributedPlan, _PlanWindow


def _same_process_group(group, context):
    if group.rank() != context.rank:
        return False
    if group.size() != context.rank_size:
        return False
    return True


def _group_for_context(context):
    world = getattr(dist.distributed_c10d, "_world")
    groups = [dist.group.WORLD] + list(world.pg_map)
    for group in groups:
        if not _same_process_group(group, context):
            continue
        backend = getattr(group, "_get_backend")(torch.device("npu"))
        if backend.get_hccl_comm_name(dist.get_rank()) == context.group_name:
            return group
    return None


class _ContextPlan:
    def __init__(self, context):
        self.plan = None
        self.window = None
        self.workspace_stream = None
        self.group = context.group
        if self.group is None:
            # A context created with only a communicator name needs its
            # PyTorch group.
            self.group = _group_for_context(context)
            if self.group is None:
                raise RuntimeError(
                    "no PyTorch EP group matches the MoonEP context"
                )
        # Buffer.destroy calls context.close before destroying its
        # process group.
        self._close_context = WeakMethod(context.close)
        context.close = self.close

    def close(self):
        if self.plan is not None:
            self.plan.close()
            self.plan = None
        if self.window is not None:
            self.window.close()
            self.window = None
        original = self._close_context()
        if original is not None:
            original()

    def launch(self, tpe, topk, caller, packed):
        if self.plan is not None and self.plan.submission_failed:
            raise RuntimeError(
                "plan submission failed; close and recreate the context"
            )
        s, k = topk.shape
        e = tpe.shape[0]
        if self.plan is None or (self.plan.e, self.plan.s, self.plan.k) != (
            e,
            s,
            k,
        ):
            if self.group.size() > 1 and self.window is None:
                self.window = _PlanWindow(self.group, MAX_E, tpe.device)
            epoch = 0 if self.plan is None else self.plan.epoch
            new_plan = LatestDistributedPlan(
                self.group, e, s, k, _window=self.window, _initial_epoch=epoch
            )
            if self.plan is not None and self.workspace_stream != caller:
                # The caller already waits for the previous transport
                # event. Order
                # recycling of the old scratch on its allocation stream
                # after that use.
                self.workspace_stream.wait_stream(caller)
            self.plan = new_plan
            self.workspace_stream = caller
        # PyPTO receives raw device pointers. Keep a borrowed input
        # alive even if
        # its owner allocated it on a different stream and drops it
        # after return.
        tpe.record_stream(caller)
        self.plan.launch_packed(tpe.contiguous(), topk, packed, caller)


def launch_plan(context, tpe, topk, caller_stream, packed):
    """Submit after the caller stream has acquired the transport context."""
    state = getattr(context, "_pypto_plan_state", None)
    if state is None:
        state = _ContextPlan(context)
        setattr(context, "_pypto_plan_state", state)
    state.launch(tpe, topk, caller_stream, packed)
