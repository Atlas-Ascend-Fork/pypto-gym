# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared CPU-only fixtures for config-search tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from config_search.kernel import KernelInputs, PATCH_SITES
from config_search.tune_task import TuneConfig


SKILL_ROOT = Path(__file__).resolve().parents[1]


def required_executable(name: str) -> str:
    """Resolve the same PATH-selected executable to an absolute command path."""
    executable = shutil.which(name)
    if executable is None:
        raise FileNotFoundError(name)
    return executable


def make_kernel(
    *,
    name: str = "toy",
    patch_sites: dict[str, bool] | None = None,
    impl_path: Path | None = None,
    golden_path: Path | None = None,
    test_path: Path | None = None,
    **kwargs: Any,
) -> KernelInputs:
    """Build a KernelInputs with every patch site off except the given ones."""
    sites = {s: False for s in PATCH_SITES}
    if patch_sites:
        sites.update(patch_sites)
    else:
        sites.update(loop_unroll=True, stitch=True, device_sched=True)
    baseline = kwargs.pop("baseline_config", None)
    if baseline is None:
        baseline = {
            "unroll_list": None,
            "stitch_function_max_num": None,
            "device_sched_mode": None,
        }
    return KernelInputs(
        name=name,
        impl_path=impl_path or Path(f"{name}_impl.py"),
        golden_path=golden_path or Path(f"{name}_golden.py"),
        test_path=test_path or Path(f"test_{name}.py"),
        wrapper_name=kwargs.pop("wrapper_name", f"{name}_wrapper"),
        golden_name=kwargs.pop("golden_name", f"{name}_golden"),
        make_inputs_name=kwargs.pop("make_inputs_name", "make_inputs"),
        atol=float(kwargs.pop("atol", 1e-3)),
        rtol=float(kwargs.pop("rtol", 1e-3)),
        patch_sites=sites,
        baseline_config=baseline,
        **kwargs,
    )


def cube_kernel(**kwargs: Any) -> KernelInputs:
    """Kernel with Cube, stitch and device-sched sites enabled."""
    return make_kernel(
        name=kwargs.pop("name", "grouped_matmul"),
        patch_sites={"cube": True, "stitch": True, "device_sched": True},
        baseline_config=kwargs.pop(
            "baseline_config",
            {
                "cube_kL1": 128,
                "enable_split_k": False,
                "stitch_function_max_num": None,
                "device_sched_mode": None,
            },
        ),
        **kwargs,
    )


def vec_kernel(**kwargs: Any) -> KernelInputs:
    """Kernel with Cube, Vec, stitch and device-sched sites enabled."""
    return make_kernel(
        name=kwargs.pop("name", "quant_matmul"),
        patch_sites={
            "cube": True,
            "vec": True,
            "stitch": True,
            "device_sched": True,
        },
        materialize_vec=kwargs.pop("materialize_vec", False),
        baseline_config=kwargs.pop(
            "baseline_config",
            {
                "cube_kL1": 128,
                "enable_split_k": False,
                "vec_n": 64,
                "stitch_function_max_num": None,
                "device_sched_mode": None,
            },
        ),
        **kwargs,
    )


TOY_IMPL = """\
import pypto
global_run_mode = 1
@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})
def toy_wrapper(x):
    for i in pypto.loop(8, idx_name='m'):
        pass
    return x
"""

RICH_IMPL = """\
import pypto
VEC_M = 16
VEC_N = 64
global_run_mode = 1
_nbuf = {"vec_nbuffer_setting": {-2: 1, -1: 1}}
@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})
def toy_wrapper(x):
    pypto.set_cube_tile_shapes([128, 128], [128, 128], [128, 128])
    pypto.set_vec_tile_shapes(VEC_M, VEC_N)
    for i in pypto.loop(8, idx_name='m'):
        pass
    return x
"""

TOY_GOLDEN = """\
def toy_golden(x, **kw):
    return x
"""

TOY_TEST = """\
import torch
from toy_impl import toy_wrapper
from toy_golden import toy_golden

ATOL = 1e-3
RTOL = 1e-3


def make_inputs(device):
    x = torch.randn(4, 4, device=device)
    return (x,), {}
"""


def write_toy_triple(directory: Path, *, impl_src: str | None = None) -> tuple[Path, Path, Path]:
    """Write the toy impl/golden/test triple under ``directory`` and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    impl = directory / "toy_impl.py"
    golden = directory / "toy_golden.py"
    test = directory / "test_toy.py"
    impl.write_text(impl_src if impl_src is not None else TOY_IMPL, encoding="utf-8")
    golden.write_text(TOY_GOLDEN, encoding="utf-8")
    test.write_text(TOY_TEST, encoding="utf-8")
    return impl, golden, test


def write_rich_triple(directory: Path) -> tuple[Path, Path, Path]:
    """Cube + vec identifiers + loop + jit + nbuffer, so all option levels apply."""
    return write_toy_triple(directory, impl_src=RICH_IMPL)


def make_tc(tmp_path: Path, spec: KernelInputs | None = None, **overrides: Any) -> TuneConfig:
    """Build a swi_glu TuneConfig with a never-stopping early-stop setup; ``overrides`` win."""
    spec = spec or make_kernel(name="swi_glu")
    defaults = dict(
        spec=spec,
        task=spec.name,
        root=tmp_path,
        generated_root=tmp_path / "gen",
        output_root=tmp_path / "out",
        device_id=0,
        budget=4,
        early_stop_pct=99.0,
        max_consecutive_non_improving=99,
        method_timeout_s=60.0,
    )
    defaults.update(overrides)
    return TuneConfig(**defaults)


def nbuffer_kernel() -> KernelInputs:
    """Kernel whose only patch sites are loop unroll and the vec_nbuffer literal."""
    return make_kernel(
        name="iarn",
        patch_sites={
            "loop_unroll": True,
            "vec_nbuffer": True,
            "stitch": False,
            "device_sched": False,
            "cube": False,
            "vec": False,
        },
        baseline_config={"unroll_list": None, "vec_nbuffer": None},
    )


def vec_patch_spec() -> KernelInputs:
    """Vec kernel for patch tests that operate on synthetic source, not a bundled YAML spec."""
    spec = vec_kernel()
    spec.materialize_vec = False
    spec.patch_sites["cube"] = False
    return spec


def swi_glu_tc(tmp_path: Path, **overrides: Any) -> TuneConfig:
    """swi_glu TuneConfig for patience tests (budget 8, 8 % threshold, 2 non-improving)."""
    defaults = dict(budget=8, early_stop_pct=8.0, max_consecutive_non_improving=2)
    defaults.update(overrides)
    return make_tc(tmp_path, **defaults)


def write_generated_swi_glu(tmp_path: Path) -> KernelInputs:
    """Write the generated swi_glu impl and golden under ``tmp_path/gen`` and return its spec."""
    spec = make_kernel(name="swi_glu")
    gen_dir = tmp_path / "gen" / "swi_glu"
    gen_dir.mkdir(parents=True)
    fake_impl = (
        "import pypto\n"
        "global_run_mode = 1\n"
        "@pypto.frontend.jit(runtime_options={'run_mode': global_run_mode})\n"
        f"def {spec.wrapper_name}(x, dim=0):\n"
        "    for i in pypto.loop(8192, idx_name='m'):\n"
        "        pass\n"
        "    return x\n"
    )
    (gen_dir / spec.impl_file).write_text(fake_impl, encoding="utf-8")
    (gen_dir / spec.golden_file).write_text(f"def {spec.golden_name}(x, **kw):\n    return x\n", encoding="utf-8")
    return spec


def make_generated_tc(tmp_path: Path, **overrides: Any) -> TuneConfig:
    """TuneConfig (budget 3) over a freshly written generated swi_glu kernel; ``overrides`` win."""
    spec = write_generated_swi_glu(tmp_path)
    return make_tc(tmp_path, spec, **{"budget": 3, **overrides})


def parse_tune_args(*extra: str) -> Any:
    """Parse ``tune`` with dummy required paths plus ``extra`` CLI arguments."""
    from config_search.cli import build_parser

    required = ["tune", "--impl", "a.py", "--golden", "b.py", "--test", "c.py", "--output-dir", "out"]
    return build_parser().parse_args([*required, *extra])


def toy_tc(tmp_path: Path, impl_src: str | None = None, **kwargs: Any) -> TuneConfig:
    """TuneConfig.from_env over a toy triple with ``impl_src``; heuristic tiles off, ``kwargs`` win."""
    impl, golden, test = write_toy_triple(tmp_path, impl_src=impl_src)
    return TuneConfig.from_env(
        impl=impl, golden=golden, test=test, output_dir=tmp_path / "out", heuristic_tiles=False, **kwargs
    )


def run_cli_script(*args: str) -> subprocess.CompletedProcess:
    """Run ``scripts/config_search.py`` in a child process; the exit status comes back as returncode."""
    script = SKILL_ROOT / "scripts" / "config_search.py"
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, check=False)


def write_script(tmp_path: Path, name: str, body: str) -> Path:
    """Write ``body`` to ``tmp_path/name`` and return the path."""
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path
