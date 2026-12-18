# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Deterministic tile legalizers for PyPTO kernels.

Project a DESIRED tile (the model's creative choice) onto the nearest VALID tile, so an
LLM-picked tile always compiles. These do NOT restrict the search: the model still
chooses the tile shape/size; the helpers only snap illegal points to their nearest legal
neighbor. Illegal tiles never compile, so they have zero value — the entire useful search
space IS the legal set, and the model roams it freely by varying its input.

Where the numbers come from. No capacity or alignment is typed here from a document. Each is
read from PyPTO's own description of the hardware: the spec INI PyPTO ships in
``<pypto package>/lib/configs/``, one file per SoC family (``A2A3.ini`` for the Ascend 910B
family, for instance). :func:`find_soc_spec` picks the file for the device — the device's
name against the ``[version]`` of each file, the way PyPTO's framework does — and reads
``[AICoreSpec]`` (``l0_a_size``, ``l0_b_size``, ``l0_c_size``, ``l1_size``, ``ub_size``,
``ubblock_size``) and ``[DtypeMKN]``. ``python -m gigaevo.npu.tile_helpers --spec`` prints
the file and its numbers, for a task text or a check by hand.

The L2 is not among them, and must not be read from those files: they are one per family,
and the chips of a family do not all share one L2 (the file of a family describes its head
chip). The L2 comes from the device's own platform description, the one the CANN toolkit
names for the device: :func:`find_l2_bytes` reads ``[SoCInfo] l2_size`` from
``platform_config/<device>.ini``, and where no description states it, says what was looked
for, so that the operator can be asked.

Constraints enforced:
  cube: the L0 tiles are multiples of the alignment the spec gives the dtype
        (``[DtypeMKN]``, ``M,K,N`` in elements); every L1 % L0 == 0; L0 <= L1; the K
        (reduction) tiles DIVIDE K — a K with no aligned divisor takes its largest plain
        divisor, which pypto pads. mL0 is exempt from the alignment. M/N tiles are NOT
        capped at the axis (pypto pads them; oversized tiles are often faster) — only a
        padding cap (~8x the axis) keeps them sane. And the L0 tile fits the Cube buffers
        of the spec, which the compiler enforces ("exceeds MEM_L0B size [...]"; measured
        on one kernel: 18 mutants lost to a tile that was handed over above L0B):
            mL0 * kL0 * dtype_bytes <= l0_a_size      kL0 * nL0 * dtype_bytes <= l0_b_size
            mL0 * nL0 * 4            <= l0_c_size     (the accumulator is fp32)
        An ask above a budget comes back smaller instead of being rejected: for L0B nL0 and then kL0, for
        L0A mL0, for L0C nL0 and then mL0. The L1 budget is not enforced. With the buffers enforced, a
        low-effort run on that kernel gave 7 of 23 mutants valid (the best 5.93x), and the compiler
        rejected none of them for a Cube buffer.
  vec:  one tile per output dim (rank match); 1 <= tile <= dim; last-dim bytes a multiple
        of ``ubblock_size``; prod(tile) * dtype_bytes * live_buffers <= ub_size.

Both return plain lists/tuples ready to splat into pypto.set_*_tile_shapes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re

_ACC_BYTES = 4  # a matmul accumulates in fp32, so that is the width of one element of L0C

_DTYPE_BYTES = {
    "fp32": 4,
    "float32": 4,
    "f32": 4,
    "int32": 4,
    "i32": 4,
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "half": 2,
    "f16": 2,
    "int8": 1,
    "uint8": 1,
    "i8": 1,
    "u8": 1,
    "fp64": 8,
    "float64": 8,
    "double": 8,
    "int64": 8,
    "bool": 1,
}

# PyPTO's framework roots its spec files at <its own library directory>/configs, and reads the
# device it is configured for from global.platform.device_platform of the JSON beside them.
_CONFIGS = Path("lib") / "configs"
_PLATFORM_JSON = "tile_fwk_config.json"
_PLATFORM_KEYS = ("global", "platform", "device_platform")
_MEMORY_INI = "platforminfo.ini"  # names memory paths, not a device: never a candidate
# The toolkit's default install; ASCEND_HOME_PATH is looked in first.
_CANN_ROOT = Path("/usr/local/Ascend/ascend-toolkit")
_L2_SECTION, _L2_KEY = "SoCInfo", "l2_size"  # where a platform description states the L2
_PLATFORM_CONFIG = (  # where a toolkit root keeps its platform descriptions, one directory per architecture
    "*-linux/data/platform_config",
    "*/data/platform_config",
    "data/platform_config",
    "*/*-linux/data/platform_config",
    "*/*/data/platform_config",
)

_CAPACITIES = (  # [AICoreSpec] keys, and the attribute each is read into
    ("l0_a_size", "l0_a"),
    ("l0_b_size", "l0_b"),
    ("l0_c_size", "l0_c"),
    ("l1_size", "l1"),
    ("ub_size", "ub"),
    ("ubblock_size", "ub_block"),
)


def _dbytes(dtype) -> int:
    if isinstance(dtype, int):
        return dtype
    key = _normalize(dtype)
    return _DTYPE_BYTES.get(key, 2)


def _normalize(dtype) -> str:
    """A dtype as the tables know it: lower case, without a module prefix
    (``pypto.DT_BF16``, ``torch.float32`` -> ``bf16``, ``float32``).
    """
    name = str(dtype).lower().replace("dt_", "")
    return name.rsplit(".", 1)[-1].strip()


def _dt_keys(dtype) -> tuple[str, ...]:
    """The ``[DtypeMKN]`` keys a dtype may be listed under, in the order they are tried.
    """
    key = _normalize(dtype)
    if key in ("fp32", "float32", "f32"):
        return ("DT_FLOAT", "DT_FP32")
    if key in ("int32", "i32"):
        return ("DT_INT32",)
    if key == "bf16":
        return ("DT_BF16",)
    if key in ("fp16", "float16", "half", "f16"):
        return ("DT_FP16", "DT_FLOAT16")
    if key in ("int8", "i8"):
        return ("DT_INT8",)
    if key in ("uint8", "u8"):
        return ("DT_UINT8",)
    return ("DT_" + key.upper(),)


def _read_ini(path: Path) -> dict[str, dict[str, str]]:
    """The sections and keys of an INI, as text. Comments and blank lines are skipped; a key keeps its first value.
    """
    sections: dict[str, dict[str, str]] = {}
    current = sections.setdefault("", {})
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line[0] == "[" and line.endswith("]"):
            current = sections.setdefault(line[1:-1].strip(), {})
        elif "=" in line:
            key, _, value = line.partition("=")
            current.setdefault(key.strip(), value.strip())
    return sections


@dataclass(frozen=True)
class SocSpec:
    """One device's hardware as PyPTO's spec file states it: bytes and element counts, as the file has them.
    """

    path: Path
    device: str  # the device the file was chosen for
    source: str  # what named that device
    soc_version: str  # [version] SoC_version
    short_soc_version: str  # [version] Short_SoC_version
    aic_version: str  # [version] AIC_version
    arch: str  # [version] NpuArch
    l0_a: int
    l0_b: int
    l0_c: int
    l1: int
    ub: int
    ub_block: int
    dtype_mkn: tuple[tuple[str, str], ...]  # [DtypeMKN], as (key, "M,K,N") pairs

    def alignments(self) -> list[tuple[str, tuple[int, int, int]]]:
        """Every (M, K, N) alignment the spec lists, as element counts.
        """
        out = []
        for key, value in self.dtype_mkn:
            parts = tuple(int(x) for x in value.split(",") if x.strip())
            if len(parts) == 3:
                out.append((key, parts))  # type: ignore[misc]
        return out

    def alignment(self, dtype) -> tuple[int, int, int]:
        """(M, K, N) elements a Cube L0 tile of this dtype is a multiple of, per the spec's [DtypeMKN].
        """
        listed = dict(self.dtype_mkn)
        for key in (*_dt_keys(dtype), "Default"):
            parts = tuple(int(x) for x in listed.get(key, "").split(",") if x.strip())
            if len(parts) == 3:
                return parts  # type: ignore[return-value]
        raise LookupError(f"{self.path}: [DtypeMKN] has no entry for {dtype!r} and no Default")

    def block(self) -> str:
        """The capacities as a section for a task text: its heading, where the numbers come from,
        and the numbers as the file has them.
        """
        lines = [
            "## BUFFER CAPACITIES OF THIS DEVICE",
            "Read from PyPTO's own hardware spec by `gigaevo.npu.tile_helpers`, which sizes every tile by these "
            "numbers; nothing here is typed by hand.",
            f"Spec file : {self.path}",
            f"Device    : {self.device}   (SoC {self.soc_version}, short {self.short_soc_version}, "
            f"{self.aic_version}, NpuArch {self.arch})",
            f"Cube L0A  : {self.l0_a} B     mL0 × kL0 × dtype_bytes of a Cube tile must not exceed it",
            f"Cube L0B  : {self.l0_b} B     kL0 × nL0 × dtype_bytes of a Cube tile must not exceed it",
            f"Cube L0C  : {self.l0_c} B     mL0 × nL0 × 4 of a Cube tile must not exceed it (the accumulator is fp32)",
            f"Cube L1   : {self.l1} B",
            f"Vector UB : {self.ub} B     every live tensor of a vector tile, taken together, must not exceed it",
            "Cube tile alignment in elements (M, K, N), by dtype — Default where the dtype is not listed: "
            + "; ".join(f"{key} {m},{k},{n}" for key, (m, k, n) in self.alignments()),
        ]
        return "\n".join(lines)


def _key(name) -> str:
    """A device name reduced to what identifies a SoC: lower case, no separators (``ASCEND_910B2`` = ``Ascend910B2``).
    """
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _configs_dir() -> Path:
    try:
        import pypto
    except ImportError as exc:
        raise LookupError(
            "PyPTO is not importable here, so its spec files cannot be found; pass configs_dir=<dir>"
        ) from exc
    return Path(pypto.__file__).parent / _CONFIGS


def _torch_device() -> str | None:
    """The device torch sees, when every visible device is of one kind.
    """
    try:
        import torch
        import torch_npu  # noqa: F401  (registers the npa backend)
    except Exception:
        return None
    try:
        names = {str(torch.npu.get_device_name(i)) for i in range(torch.npu.device_count())}
    except Exception:
        return None
    return names.pop() if len(names) == 1 else None


def _configured_device(configs_dir: Path) -> str | None:
    """The device PyPTO is configured for, from the JSON beside its spec files.
    """
    try:
        node = json.loads((configs_dir / _PLATFORM_JSON).read_text(encoding="utf-8"))
        for key in _PLATFORM_KEYS:
            node = node[key]
    except Exception:
        return None
    return str(node) if isinstance(node, str) and node.strip() else None


def _reported_arch() -> str:
    """The architecture PyPTO reports for this box (``DAV_2201`` -> ``2201``); empty when it reports none.
    """
    try:
        import pypto

        value = pypto.platform.npuarch
    except Exception:
        return ""
    return re.sub(r"\D", "", str(value or ""))


def _device_to_read(device: str | None, configs_dir: Path) -> tuple[str, str | None]:
    """The device to read a spec file for, and where its name comes from.

    A device the caller named is taken as it is. One the caller did not name is looked for on this box: the one
    torch reports, else the one PyPTO is configured for. The source is recorded in the spec.
    """
    if device is not None:
        return "argument", device
    source, found = "torch.npu.get_device_name", _torch_device()
    if found is None:
        source, found = _PLATFORM_JSON, _configured_device(configs_dir)
    return source, found


def _spec_files(configs_dir: Path) -> list[Path]:
    """The spec files of a configs directory, the one that only names memory paths aside.
    """
    files = sorted(p for p in configs_dir.glob("*.ini") if p.name != _MEMORY_INI)
    if not files:
        raise LookupError(f"no spec file (*.ini) under {configs_dir}")
    return files


def _describing(files: list[Path], versions: dict, device: str) -> Path:
    """The one spec file whose ``[version]`` names `device`: its ``SoC_version`` exactly, else the longest
    ``Short_SoC_version`` the device's name begins with.
    """
    want = _key(device)
    named = [p for p in files if _key(versions[p].get("SoC_version", "")) == want]
    if not named:
        shorts = {p: _key(versions[p].get("Short_SoC_version", "")) for p in files}
        longest = max((len(s) for s in shorts.values() if s and want.startswith(s)), default=0)
        named = [p for p in files if longest > 0 and len(shorts[p]) == longest and want.startswith(shorts[p])]
    if len(named) != 1:
        _refuse_choice(files, versions, device, len(named))
    return named[0]


def _refuse_choice(files: list[Path], versions: dict, device: str, count: int) -> None:
    """Say that ``count`` spec files describe the device where exactly one is needed, and which files there are.
    """
    have = ", ".join(f"{p.name} ({versions[p].get('SoC_version', '?')})" for p in files) or "none"
    raise LookupError(
        f"{count} spec files under {files[0].parent} describe {device!r}: need exactly one; they name {have}"
    )


def _read_spec(path: Path, device: str, source: str) -> SocSpec:
    """The spec one file states; ``LookupError`` when a capacity is missing from it, so it cannot be read.
    """
    sections = _read_ini(path)
    version, core = sections.get("version", {}), sections.get("AICoreSpec", {})
    missing = [key for key, _ in _CAPACITIES if not core.get(key, "").strip()]
    if "Default" not in sections.get("DtypeMKN", {}):
        missing.append("DtypeMKN.Default")
    if missing:
        raise LookupError(f"{path}: {', '.join(missing)} missing or empty, so the capacities cannot be read")
    return SocSpec(
        path=path,
        device=str(device),
        source=source,
        soc_version=version.get("SoC_version", ""),
        short_soc_version=version.get("Short_SoC_version", ""),
        aic_version=version.get("AIC_version", ""),
        arch=version.get("NpuArch", ""),
        **{attr: int(core[key]) for key, attr in _CAPACITIES},
        dtype_mkn=tuple(sections["DtypeMKN"].items()),
    )


def find_soc_spec(configs_dir=None, device=None) -> SocSpec:
    """PyPTO's spec of `device`, from the spec files in `configs_dir`.

    Both default to what this box has: the directory PyPTO installed its spec files in, and the device torch
    reports — or, where torch reports none, the device PyPTO is configured for. The file is the one whose
    ``[version]`` names the device: its ``SoC_version`` exactly, else the longest ``Short_SoC_version`` the
    device's name begins with. When the device was found on this box, the file's ``NpuArch`` must be the
    architecture PyPTO reports.

    Raises ``LookupError`` naming what was looked for when there is no such file, or a capacity is missing.
    """
    discovered = device is None
    configs_dir = Path(_configs_dir() if configs_dir is None else configs_dir)
    source, device = _device_to_read(device, configs_dir)
    if not device:
        raise LookupError(
            f"no device to read a spec file for: torch_npu reports none and {_PLATFORM_JSON} names none "
            f"under {configs_dir}"
        )
    files = _spec_files(configs_dir)
    versions = {p: _read_ini(p).get("version", {}) for p in files}
    spec = _read_spec(_describing(files, versions, device), device, source)
    reported = _reported_arch() if discovered else ""
    if reported and spec.arch and reported != spec.arch:
        raise LookupError(
            f"{spec.path} describes NpuArch {spec.arch}, but PyPTO reports {reported} for this box: "
            f"it is not this device's spec"
        )
    return spec


@lru_cache(maxsize=1)
def _spec() -> SocSpec:
    return find_soc_spec()


def _device_name() -> str | None:
    """The device torch reports, when every visible device is of one kind; else the one PyPTO is configured for.
    """
    return _torch_device() or _configured_device(_configs_dir())


def platform_config_dirs(root: Path) -> list[Path]:
    """The directories of platform descriptions under a CANN toolkit root: one per architecture it was installed for.
    """
    seen: set[Path] = set()
    out: list[Path] = []
    for pattern in _PLATFORM_CONFIG:
        for directory in sorted(root.glob(pattern)):
            resolved = directory.resolve()
            if directory.is_dir() and resolved not in seen:
                seen.add(resolved)
                out.append(directory)
    return out


def toolkit_roots() -> list[Path]:
    """Where to look for the platform descriptions: the toolkit ASCEND_HOME_PATH names, then the default install.
    """
    named = os.environ.get("ASCEND_HOME_PATH", "").strip()
    roots = [Path(named)] if named else []
    return roots + [root for root in (_CANN_ROOT,) if root not in roots]


def find_platform_description(device: str, roots=None) -> Path | None:
    """The platform description named for `device` exactly; None where no toolkit root has one.

    The name is compared without case and separators (``ASCEND_910B4`` is ``Ascend910B4``), and
    a file spelled exactly as the device is named is preferred to one spelled differently. A
    description whose stem differs is another chip's, and is never taken for the device: the
    chips of one family do not all share one L2.
    """
    want = _key(device)
    for root in roots if roots is not None else toolkit_roots():
        matches = []
        for directory in platform_config_dirs(root):
            matches += [p for p in sorted(directory.glob("*.ini")) if _key(p.stem) == want]
        if matches:
            exact = [p for p in matches if p.stem == device]
            return (exact or matches)[0]
    return None


def find_l2_bytes(device: str | None = None, roots=None) -> tuple[int, Path]:
    """The L2 of `device` in bytes, and the platform description it was read from.

    The description is the one the CANN toolkit names for the device (``platform_config/<device>.ini``),
    and the size is its ``[SoCInfo] l2_size``: 0 where it says the device has none. `device`
    defaults to the device torch reports. Nothing is assumed: where no description is named for
    the device, or none states the size, ``LookupError`` says what was looked for, so that the
    operator can be asked.

    `roots` replaces the toolkit roots, for a test.
    """
    if not device:
        device = _device_name()
    if not device:
        raise LookupError("no device to read an L2 for: torch_npu reports none and PyPTO's configuration names none")
    roots = list(roots) if roots is not None else toolkit_roots()
    path = find_platform_description(device, roots)
    if path is None:
        looked = ", ".join(str(root) for root in roots) or "no toolkit root"
        raise LookupError(f"the CANN toolkit has no platform description named for {device!r} (looked under {looked})")
    stated = _read_ini(path).get(_L2_SECTION, {}).get(_L2_KEY, "").strip()
    try:
        l2 = int(stated, 0)
    except ValueError:
        l2 = -1
    if l2 < 0:
        raise LookupError(f"{path}: [{_L2_SECTION}] states no {_L2_KEY}")
    return l2, path


def _nearest(cands: list[int], target: float) -> int:
    return min(cands, key=lambda v: (abs(v - target), v))


def _near_mult(target: float, base: int, lo: int, hi: int) -> int:
    """Nearest multiple of `base` in [lo, hi] to target (pypto pads M/N, so tiles may
    exceed the axis — only the buffer budgets bound them).
    """
    base = max(1, int(base))
    lo = max(base, ((int(lo) + base - 1) // base) * base)
    hi = max(lo, (int(hi) // base) * base)
    v = round(target / base) * base
    return max(lo, min(hi, v))


def _fit(value: int, floor: int, ok) -> int:
    """`value` stepped down by halves — never below `floor`, always a multiple of it — until `ok(value)` holds.
    """
    v = value
    while v > floor and not ok(v):
        v = max(floor, (v // 2) // floor * floor)
    return v


def _k_l1_candidates(k_l0: int, dim_k: int) -> list[int]:
    """The K L1 tiles (by the ask's names): they divide K and are multiples of its L0 tile.
    """
    return [v for v in range(k_l0, dim_k + 1, k_l0) if dim_k % v == 0] or [k_l0]


def cube_tile(m, k, n, *, dims, dtype="bf16", max_tile=2048):
    """Legalize a desired cube tile. m/k/n each = (L0, L1) the model wants; dims=(M,K,N)
    the actual matmul dims. Returns [[mL0,mL1],[kL0,kL1],[nL0,nL1]] — always valid.

    Only the K (reduction) tiles must DIVIDE K; M and N tiles are free (pypto pads them, and
    oversized tiles are often faster — so they are NOT capped at the axis length). What bounds
    the L0 tile is the device's spec: L0B (kL0 × nL0 × bytes), L0A (mL0 × kL0 × bytes) and L0C
    (mL0 × nL0 × 4). An ask above one of them comes back smaller, never above it.

    Raises ``ValueError`` when K has no K tile that fits beside the N tile (a K whose only
    divisor is itself, larger than L0B allows).
    """
    spec = _spec()
    b = _dbytes(dtype)
    align_m, align_k, align_n = spec.alignment(dtype)
    dim_m, dim_k, dim_n = (int(x) for x in dims)

    # K reduction: kL0 = an aligned divisor of K; kL1 = a multiple of kL0 that divides K. A K with no aligned
    # divisor (8, 24, …) takes its largest plain divisor, which pypto pads: it divides K, where the alignment
    # itself did not (24 % 16 != 0).
    k_l0_cands = [v for v in range(align_k, dim_k + 1, align_k) if dim_k % v == 0]
    if not k_l0_cands:
        k_l0_cands = [next((v for v in range(dim_k, 0, -1) if dim_k % v == 0), dim_k)]
    k_l0 = _nearest(k_l0_cands, k[0])
    k_l1 = _nearest(_k_l1_candidates(k_l0, dim_k), max(k[1], k_l0))

    # N (padded): a multiple of its alignment. M (padded): exempt from the alignment. The caps are padding
    # caps (~8x the axis), not hardware numbers.
    n_cap = min(max_tile, max(8 * align_n, ((dim_n + align_n - 1) // align_n) * align_n * 8))
    m_cap = min(max_tile, max(16, dim_m * 16))
    n_l0 = _near_mult(n[0], align_n, align_n, n_cap)
    m_l0 = _near_mult(m[0], 1, 1, m_cap)

    # The Cube buffers of the spec, one at a time. L0B holds B (kL0 × nL0): N comes down first — the cheapest
    # tile to give up — to its floor, and only then does K step down to its next divisor. L0A holds A
    # (mL0 × kL0): M comes down. L0C holds the product (mL0 × nL0): with M already at what L0A allows, N
    # comes down, and M after it.
    n_l0 = _fit(n_l0, align_n, lambda v: k_l0 * v * b <= spec.l0_b)
    while k_l0 * n_l0 * b > spec.l0_b:  # N is at its floor and the B tile still does not fit
        lower = [c for c in k_l0_cands if c < k_l0]
        if not lower:
            raise ValueError(
                f"K={dim_k} has no K tile that fits L0B ({spec.l0_b} B) "
                f"beside an N tile of {n_l0} in {dtype}"
            )
        k_l0 = _nearest(lower, k_l0 / 2)
    m_l0 = _fit(m_l0, 1, lambda v: v * k_l0 * b <= spec.l0_a)
    n_l0 = _fit(n_l0, align_n, lambda v: m_l0 * v * _ACC_BYTES <= spec.l0_c)
    m_l0 = _fit(m_l0, 1, lambda v: v * n_l0 * _ACC_BYTES <= spec.l0_c)
    if m_l0 * n_l0 * _ACC_BYTES > spec.l0_c:
        raise ValueError(f"no M and N tiles fit L0C ({spec.l0_c} B) beside K={k_l0}, N={n_l0}")

    k_l1 = _nearest(_k_l1_candidates(k_l0, dim_k), k_l1)
    n_l1 = _near_mult(max(n[1], n_l0), n_l0, n_l0, n_cap * 8)
    m_l1 = _near_mult(max(m[1], m_l0), m_l0, m_l0, m_cap * 8)
    return [[m_l0, m_l1], [k_l0, k_l1], [n_l0, n_l1]]


def vec_tile(*desired, dims, dtype="fp32", live_buffers=4):
    """Legalize a desired vec tile: one int per output dimension. dims = the output
    tensor's shape. Returns a tuple of ints — always valid (rank-matched, last-dim
    aligned as the spec's UB block asks, inside the Unified Buffer of the spec for
    `live_buffers` simultaneous tensors).

    The UB is one tile's estimate: a tensor the compiler keeps whole (a reshape across the
    tile, a matmul's full output) is not bounded by any tile.
    """
    spec = _spec()
    dims = tuple(int(d) for d in dims)
    if not dims:
        return tuple()
    b = _dbytes(dtype)
    t = [max(1, min(int(d), int(dim))) for d, dim in zip(desired, dims)]
    t += list(dims[len(t):])  # pad missing dims to full extent
    t = t[: len(dims)]  # rank == len(dims), guaranteed

    # The last dim in whole UB blocks: a multiple of (ubblock_size // bytes) elements, at most its extent.
    elem = max(1, spec.ub_block // b)
    last_extent = dims[-1]
    step = (
        elem if last_extent % elem == 0 else 1
    )  # if extent is not block-aligned, fall back to any <= extent
    cands = [v for v in range(step, last_extent + 1, step)] or [last_extent]
    t[-1] = _nearest(cands, t[-1])

    def prod(x):
        p = 1
        for v in x:
            p *= v
        return p

    # The UB of the spec: prod(tile) * bytes * live_buffers <= ub_size. Shrink the largest non-last axis, then the last.
    live = max(1, int(live_buffers))
    while prod(t) * b * live > spec.ub:
        non_last = [a for a in range(len(t) - 1) if t[a] > 1]
        if non_last:
            t[max(non_last, key=lambda a: t[a])] //= 2
            continue
        smaller = [v for v in cands if v < t[-1]]
        if not smaller:
            break  # nothing left that keeps the block alignment
        t[-1] = smaller[-1]
    return tuple(t)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m gigaevo.npu.tile_helpers",
        description="PyPTO's hardware spec of this device, as the tile legalizers read it.",
    )
    parser.add_argument(
        "--device",
        help="the device to read the spec for (default: the device torch reports, else PyPTO's configured one)",
    )
    parser.add_argument(
        "--spec", action="store_true",
        help="print the spec file and its numbers as a task-text section (the default)",
    )
    parser.add_argument("--path", action="store_true", help="print the spec file's path only")
    args = parser.parse_args(argv)
    # The command's answer goes out through the logging module.
    from gigaevo.npu._stdout import answer

    spec = find_soc_spec(device=args.device)
    answer(spec.path if args.path else spec.block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
