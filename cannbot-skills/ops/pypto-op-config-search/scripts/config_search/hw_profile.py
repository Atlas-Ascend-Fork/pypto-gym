# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Query the hardware used by a search, in a fresh process per logical NPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path


class HardwareQueryError(RuntimeError):
    """The selected devices could not supply one usable hardware profile."""


@dataclass(frozen=True)
class HardwareProfile:
    """User-available per-core capacities in bytes and the logical device's Cube count."""

    soc: str
    ub_bytes: int
    l0a_max_size: int
    l0b_max_size: int
    l0c_max_size: int
    cube_cores: int

    def __post_init__(self) -> None:
        """Reject missing or invalid readings before constructing a search space."""
        if not isinstance(self.soc, str) or not self.soc.strip():
            raise ValueError("missing device SoC name")
        for name, value in asdict(self).items():
            if name != "soc" and (type(value) is not int or value <= 0):
                raise ValueError(f"invalid hardware reading {name}={value!r}")

    @property
    def limits(self) -> dict[str, int]:
        """Buffer capacities keyed by the compiler's memory names."""
        return {"UB": self.ub_bytes, "L0A": self.l0a_max_size, "L0B": self.l0b_max_size, "L0C": self.l0c_max_size}


def _device_capabilities(device: int) -> HardwareProfile:
    """Read the selected device through torch_npu and its SoC memory sizes through CANN."""
    import torch_npu
    from tbe.common import platform

    torch_npu.npu.set_device(device)
    props = torch_npu.npu.get_device_properties(device)
    platform.set_current_compile_soc_info(props.name)
    return HardwareProfile(
        soc=props.name,
        ub_bytes=platform.get_soc_spec("UB_SIZE"),
        l0a_max_size=platform.get_soc_spec("L0A_SIZE"),
        l0b_max_size=platform.get_soc_spec("L0B_SIZE"),
        l0c_max_size=platform.get_soc_spec("L0C_SIZE"),
        cube_cores=props.cube_core_num,
    )


def query_device(device: int, python: str) -> HardwareProfile:
    """Isolate the NPU context and CANN's process-wide compile target from the search."""
    env = {**os.environ, "TILE_FWK_DEVICE_ID": str(device), "ASCEND_DEVICE_ID": str(device)}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "capabilities.json"
            subprocess.run(
                [python, __file__, str(device), str(result)],
                env=env, capture_output=True, text=True, timeout=60, check=True,
            )
            return HardwareProfile(**json.loads(result.read_text(encoding="utf-8")))
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()[-1500:]
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as exc:
        detail = str(exc)
    raise HardwareQueryError(f"Cannot query NPU {device}. Load the CANN and torch_npu environment. {detail}")


def query_devices(devices: tuple[int, ...], python: str = sys.executable) -> HardwareProfile:
    """Require matching SoC, memory limits and core count for one shared search and ledger."""
    first = query_device(devices[0], python)
    for device in devices[1:]:
        current = query_device(device, python)
        if current != first:
            raise HardwareQueryError(
                f"NPU {device} reports {current}, while NPU {devices[0]} reports {first}. "
                "Run separate searches for devices with different capabilities."
            )
    return first


if __name__ == "__main__":
    capabilities = _device_capabilities(int(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(asdict(capabilities)), encoding="utf-8")
