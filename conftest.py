#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pytest 配置控制
"""
import os
import json
import sys
from pathlib import Path

import torch
import pytest
from typing import Optional  # 必须加在 conftest 顶部！
import logging  # 顶部加


# 算子测试资产路径注入(集中在此, 各用例文件无需 sys.path 操作):
#   <op>/tests/         用例间互相 import / 算子级共享 helper
#   <op>/tests/assets/  golden/参考实现(模块名以算子名作前缀, 避免跨算子撞名)
#   <op>/op_kernel/     jit 模式的 kernel 宿主入口
_COMMON_UTILS_DIR = Path(__file__).resolve().parent / "tests" / "ops" / "tensor"
if _COMMON_UTILS_DIR.is_dir() and str(_COMMON_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_UTILS_DIR))
for _tests_dir in sorted((Path(__file__).resolve().parent / "ops").rglob("tests")):
    for _path_dir in (_tests_dir, _tests_dir / "assets", _tests_dir.parent / "op_kernel"):
        _path_str = str(_path_dir)
        if _path_dir.is_dir() and _path_str not in sys.path:
            sys.path.insert(0, _path_str)


def duration_estimate(seconds: float):
    """
    Decorator: annotate a test case with estimated duration (seconds).

    This decorator marks test cases with their expected execution time,
    allowing pytest to reorder tests for optimal parallel execution.

    Args:
        seconds: Estimated execution time in seconds

    Example:
        @duration_estimate(120)
        def test_something():
            ...
    """
    def decorator(func):
        func.duration_estimate = seconds
        return func
    return decorator


def _set_process_desc(desc: str):
    try:
        import setproctitle
        setproctitle.setproctitle(desc)
    except ModuleNotFoundError:
        pass


@pytest.fixture
def device():
    device_id = int(os.environ.get('TILE_FWK_DEVICE_ID', 0))
    torch.npu.set_device(device_id)
    return f"npu:{device_id}"


@pytest.fixture
def device_id():
    device_id = int(os.environ.get('TILE_FWK_DEVICE_ID', 0))
    torch.npu.set_device(device_id)
    return device_id


def pytest_configure(config):
    """按 --mode 注入运行时环境(sys.path / 环境变量), 供 op_caller 消费."""
    from op_caller import configure_op_entries

    mode = config.getoption("--mode", "jit")
    os.environ["GYM_TEST_MODE"] = mode
    try:
        configure_op_entries(config.getoption("--op-entry"), mode=mode,
                             base_dir=config.invocation_params.dir)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error

    if mode == "aclnn":
        lib_dir = config.getoption("--aclnn-lib-dir", "")
        if not lib_dir:
            soc = os.environ.get("GYM_SOC", "ascend950")
            repo_root = os.path.dirname(os.path.abspath(__file__))
            lib_dir = os.path.join(repo_root, "build", soc, "tests")
        if os.path.isdir(lib_dir):
            sys.path.insert(0, lib_dir)
        else:
            pytest.exit(
                f"[conftest] pybind11 bridge dir not found: {lib_dir}\n"
                f"  - build with ENABLE_TESTS=ON, or\n"
                f"  - pass --aclnn-lib-dir=<path>, or\n"
                f"  - run with --mode jit (default)",
                returncode=1)


def pytest_addoption(parser: pytest.Parser):
    parser.addoption("--device", nargs="+", type=int,
                     help="Device ID, default 0")
    parser.addoption(
        "--test_case_info", action="store", default="", help="Test case info."
    )
    parser.addoption(
        "--cards-per-case", type=int, default=1,
        help="Number of cards required for each test case. Default is 1 (single-card cases)."
    )
    parser.addoption(
        "--mode", choices=["jit", "aclnn", "torch"], default="jit",
        help="Test execution mode: jit / aclnn (test bridge) / torch (installed binary Torch binding)"
    )
    parser.addoption(
        "--aclnn-lib-dir", default="",
        help="Directory containing pybind11 bridge .so (default: <repo>/build/<soc>/tests/)"
    )
    parser.addoption(
        "--op-entry", action="append", default=[], metavar="OP=FILE.py:CALLABLE",
        help="Select a candidate public JIT entry for tests using get_op_caller; repeat for multiple operators"
    )


def pytest_terminal_summary(terminalreporter):
    from op_caller import loaded_op_entries, unused_op_entries

    for op, identity in sorted(loaded_op_entries().items()):
        terminalreporter.write_line(
            f"JIT entry {op}: {identity['path']}:{identity['callable']} "
            f"sha256={identity['sha256']}"
        )
    if unused_op_entries():
        terminalreporter.write_line(
            "Requested JIT entries were not loaded: " + ", ".join(unused_op_entries()),
            yellow=True,
        )


def pytest_sessionfinish(session, exitstatus):
    from op_caller import unused_op_entries

    if hasattr(session.config, "workeroutput"):
        return

    if exitstatus == 0 and not session.config.option.collectonly and unused_op_entries():
        session.exitstatus = pytest.ExitCode.USAGE_ERROR


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    from op_caller import loaded_op_entries

    outcome = yield
    entries = loaded_op_entries()
    if call.when == "call" and entries:
        outcome.get_result().user_properties.append(("pypto_gym_entries", json.dumps(entries)))


def pytest_runtest_logreport(report):
    from op_caller import merge_op_entry_identities

    for name, value in report.user_properties:
        if name == "pypto_gym_entries":
            merge_op_entry_identities(json.loads(value))


def _is_case_match_cards(item, target_cards) -> bool:
    cards_marker = item.get_closest_marker("world_size")
    if cards_marker is None:
        return True
    required_cards = cards_marker.args
    if not required_cards:
        return True
    if isinstance(required_cards[0], int):
        return target_cards == required_cards[0]
    return True


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """Configure devices for each worker node"""
    print(f"========== pytest_configure_node called for node {node.gateway.id} ==========", flush=True)

    # 从环境变量获取设备列表
    available_devices_env = os.environ.get("PYTEST_AVAILABLE_DEVICES", "")
    if not available_devices_env:
        return

    device_id_lst = [int(d.strip()) for d in available_devices_env.split(",") if d.strip()]
    cards_per_case: int = node.config.getoption("--cards-per-case", 1)

    worker_id = str(node.gateway.id)
    worker_idx = int(worker_id.lstrip("gw"))

    if cards_per_case > 1:
        num_groups = len(device_id_lst) // cards_per_case
        if worker_idx >= num_groups:
            return
        start_idx = worker_idx * cards_per_case
        end_idx = start_idx + cards_per_case
        device_group = device_id_lst[start_idx:end_idx]
        device_group_str = ",".join(map(str, device_group))

        # 使用 remote_exec 设置环境变量
        node.gateway.remote_exec(
            f'import os; os.environ["ASCEND_VISIBLE_DEVICES"] = "{device_group_str}"'
        )
        node.gateway.remote_exec(
            f'import os; os.environ["TILE_FWK_DEVICE_ID_LIST"] = "{device_group_str}"'
        )
    else:
        if worker_idx >= len(device_id_lst):
            return
        device_id = device_id_lst[worker_idx]

        node.gateway.remote_exec(
            f'import os; os.environ["ASCEND_VISIBLE_DEVICES"] = "{device_id}"'
        )
        node.gateway.remote_exec(
            f'import os; os.environ["TILE_FWK_DEVICE_ID"] = "{device_id}"'
        )


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    device_list_str: Optional[str] = os.environ.get("TILE_FWK_DEVICE_ID_LIST", None)
    if device_list_str is not None:
        device_list = device_list_str.split(",")
        _set_process_desc(f"Devices[{','.join(device_list)}]")
    else:
        device_id: Optional[str] = os.environ.get("TILE_FWK_DEVICE_ID", None)
        if device_id is not None:
            _set_process_desc(f"Device[{device_id}]")
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    device_list_str: Optional[str] = os.environ.get("TILE_FWK_DEVICE_ID_LIST", None)
    case_name: str = str(item.name)
    if device_list_str is not None:
        device_list = device_list_str.split(",")
        _set_process_desc(f"Case(Devices[{','.join(device_list)}]::{case_name})")
    else:
        device_id: Optional[str] = os.environ.get("TILE_FWK_DEVICE_ID", None)
        if device_id is not None:
            _set_process_desc(f"Case(Device[{device_id}]::{case_name})")
    return None


def _get_test_time_cost(item):
    if hasattr(item.function, 'duration_estimate'):
        return item.function.duration_estimate
    if hasattr(item, 'cls') and item.cls and hasattr(item.cls, 'duration_estimate'):
        return item.cls.duration_estimate
    time_marker = item.get_closest_marker("duration_estimate")
    if time_marker and time_marker.args:
        return time_marker.args[0]
    return None


def _get_soc_version():
    try:
        import torch_npu
        soc_version = torch_npu.npu.get_soc_version()
        return soc_version
    except Exception as e:
        pytest.exit(f"Error: Failed to get soc version, error info: {str(e)}", returncode=1)
        return None


def _is_case_match_soc(item, target_soc):
    soc_marker = item.get_closest_marker("soc")
    if soc_marker is None:
        supported_socs = ["910"]
    else:
        supported_socs = soc_marker.args
        if isinstance(supported_socs[0], str):
            supported_socs = [soc.strip() for soc in supported_socs]
        elif isinstance(supported_socs[0], list):
            supported_socs = [soc.strip() for soc in supported_socs[0]]
    if target_soc == 260:
        target_tag = "950"
    else:
        target_tag = "910"
    return target_tag in supported_socs


def _is_host_only(item) -> bool:
    """Host-only unit tests live under tests/unit and must bypass device filtering."""
    path = Path(str(item.fspath)).resolve()
    return (Path(__file__).resolve().parent / "tests" / "unit") in path.parents


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if not items:
        return

    # tests/unit do not require an NPU, so never query the SoC version for them.
    host_items = [item for item in items if _is_host_only(item)]
    device_items = [item for item in items if not _is_host_only(item)]
    filtered_items = list(host_items)
    if device_items:
        target_soc = _get_soc_version()
        filtered_items += [item for item in device_items if _is_case_match_soc(item, target_soc)]

    cards_per_case = config.getoption("--cards-per-case", 1)
    card_filtered_items = [item for item in filtered_items
                          if _is_case_match_cards(item, cards_per_case)]

    timed_tests = []
    untimed_tests = []
    for item in card_filtered_items:
        time_cost = _get_test_time_cost(item)
        if time_cost is not None:
            timed_tests.append((item, time_cost))
        else:
            untimed_tests.append(item)

    timed_tests.sort(key=lambda x: x[1], reverse=True)
    reordered_items = [item for item, _ in timed_tests] + untimed_tests

    items[:] = reordered_items
