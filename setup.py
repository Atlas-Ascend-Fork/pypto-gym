#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the platform wheel or serve it from a lightweight PyPI sdist."""

import email.parser
import gzip
import hashlib
import http.client
import io
import json
import logging
import os
import platform
import re
import shlex
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple
from datetime import datetime, timedelta, timezone

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import Tag, parse_tag, sys_tags
from packaging.utils import InvalidName, InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version
from setuptools import setup
from setuptools.dist import Distribution
from setuptools.command.build_ext import build_ext
from setuptools.command.build import build as _build
from setuptools.command.develop import develop
from setuptools.command.editable_wheel import editable_wheel
from setuptools.command.egg_info import egg_info as _egg_info
from setuptools.command.sdist import sdist as _sdist

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # older setuptools: fall back to the wheel package
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDistribution(Distribution):
    """Force a platform-specific wheel (Root-Is-Purelib: false).

    The full form ships the vendor tree (kernel .o, host libraries) as package
    data; without this, bdist_wheel would tag the wheel py3-none-any and pip
    would install it on incompatible platforms.
    """

    def has_ext_modules(self):
        return True


class Py3NonePlatformWheel(_bdist_wheel):
    """Tag the full form py3-none-<plat>.

    The binaries aboard are Python/torch ABI free (device kernels + C-API host
    libraries; bindings are JIT compiled against the runtime torch), so the
    cpXX-cpXX interpreter lock of the default platform tag would wrongly
    reject compatible interpreters (decision 22/28).
    """

    def finalize_options(self):
        super().finalize_options()
        self.python_tag = "py3"

    def run(self):
        # bdist_wheel removes its staging dir after a successful build, but a
        # failed/interrupted round can leave stale files behind. Start clean.
        if getattr(self, "bdist_dir", None):
            shutil.rmtree(self.bdist_dir, ignore_errors=True)
        super().run()

    def get_tag(self):
        _python, _abi, plat = super().get_tag()
        return "py3", "none", plat


class CustomEggInfo(_egg_info):
    """Write build provenance as custom_metadata.json into the wheel dist-info.

    bdist_wheel converts the egg-info directory into *.dist-info verbatim
    (setuptools' egg2dist copies the tree and excludes only PKG-INFO/requires.txt/
    SOURCES.txt/not-zip-safe), so a file written here ships inside the wheel and
    is picked up by the generated RECORD. Keeping the build identity out of
    METADATA avoids non-standard X-* headers, which PyPI's strict metadata
    validation rejects (packaging: "invalid or unparsed metadata").

    The JIT cache keys on this build identity (see _loader/jit.py): same-version
    rebuilds must not reuse a stale binding cache. BuildCtrl supplies tagInfo,
    the same environment variable used by CANN to write version.info.
    """

    def run(self):
        # Rebuild the metadata from scratch: a stale SOURCES.txt/metadata from a
        # previous round must not leak into this build.
        if self.egg_info and Path(self.egg_info).is_dir():
            shutil.rmtree(self.egg_info, ignore_errors=True)
        super().run()
        self._write_custom_metadata()

    def _write_custom_metadata(self):
        if not Path(self.egg_info).is_dir():
            # -e 模式下没有 egg-info 目录
            logging.warning("Can't get egg-info dir in %s", self.egg_info)
            return
        timestamp = ""
        tag_info = os.environ.get("tagInfo")
        if tag_info:
            parts = tag_info.split("_")
            if len(parts) >= 4:
                timestamp = "_".join(parts[-3:-1])
        if not timestamp:
            timestamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S%f")[:-3]
        info = {
            "schema": 1,
            "build_timestamp": timestamp,
        }
        (Path(self.egg_info) / "custom_metadata.json").write_text(
            json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class CustomBuild(_build):
    """Share the per-SoC build root between setuptools and CMake.

    build_ci exports GYM_BUILD_BASE_DIR=<cwd>/build/<soc>/build, which becomes
    setuptools' build_base: build_temp.<plat>-<cache> holds the CMake binary
    dir and build_lib.<plat>-<cache> the CMake install prefix. Different SoCs
    therefore stay apart. Standalone PEP 517 builds leave it unset and keep
    setuptools' default build/.
    """

    def finalize_options(self):
        build_base = os.environ.get("GYM_BUILD_BASE_DIR")
        if build_base:
            self.build_base = build_base
        super().finalize_options()

    def run(self):
        # build_py stages the Python sources into build_lib; clear stale
        # staging first so removed files from a previous round cannot leak.
        build_lib = Path(self.build_lib).resolve()
        if build_lib.exists():
            shutil.rmtree(build_lib)
        super().run()


class CustomDevelop(develop):
    """Mark legacy ``setup.py develop`` runs as editable builds."""

    def run(self):
        self.distribution.get_command_obj("build_ext").gym_editable_mode = True
        super().run()


class CustomEditableWheel(editable_wheel):
    """Mark PEP 660 editable builds as editable for CMakeBuild.

    CMake installs generated payload (``_opp``, bindings) into the source tree
    in this mode. RECORD writeback for those files is intentionally not
    implemented yet, so pip uninstall leaves them behind.
    """

    def run(self):
        self.distribution.get_command_obj("build_ext").gym_editable_mode = True
        super().run()


class CMakeBuild(build_ext):
    """Build and install the complete wheel payload through CMake."""

    user_options = build_ext.user_options + [
        ("cmake-options=", None, "Additional CMake configure options"),
    ]

    @staticmethod
    def _blank_orphan_rpath(path: Path, old: str) -> bool:
        """Zero the RPATH string patchelf leaves behind in .dynstr (ELF64 LE only).

        Removing DT_RPATH/RUNPATH keeps the path bytes in the string table, so a release
        grep for build paths still hits them. The bytes are blanked only when no dynamic
        symbol, version name or string-valued dynamic entry points into that range.
        """
        data = bytearray(path.read_bytes())
        if data[:6] != b"\x7fELF\x02\x01":
            return False
        shoff = struct.unpack_from("<Q", data, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
        sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
        strtab_off = sections[shstrndx][4]

        def name(section):
            start = strtab_off + section[0]
            return bytes(data[start:data.index(b"\0", start)]).decode()

        dynstr = next((s for s in sections if name(s) == ".dynstr"), None)
        if dynstr is None:
            return False
        base, size = dynstr[4], dynstr[5]
        referenced = set()
        string_tags = {1, 14, 15, 29, 0x6FFFFEFA, 0x6FFFFFEF, 0x7FFFFFFD, 0x7FFFFFFF}  # NEEDED SONAME RPATH RUNPATH AUDIT DEPAUDIT AUXILIARY FILTER
        for section in sections:
            if section[6] != sections.index(dynstr):
                continue
            start, entsize = section[4], section[9]
            count = section[5] // entsize if entsize else 0
            if section[1] == 11:      # SHT_DYNSYM: st_name of every symbol
                referenced.update(struct.unpack_from("<I", data, start + i * entsize)[0] for i in range(count))
            elif section[1] == 6:     # SHT_DYNAMIC: d_val of string-valued tags
                referenced.update(struct.unpack_from("<Q", data, start + i * entsize + 8)[0] for i in range(count)
                                  if struct.unpack_from("<Q", data, start + i * entsize)[0] in string_tags)
            elif section[1] in (0x6FFFFFFE, 0x6FFFFFFD):   # SHT_GNU_verneed / SHT_GNU_verdef
                cnt_at, aux_at, next_at = (2, 8, 12) if section[1] == 0x6FFFFFFE else (6, 12, 16)
                pos = start
                while pos < start + section[5]:
                    cnt = struct.unpack_from("<H", data, pos + cnt_at)[0]
                    aux = struct.unpack_from("<I", data, pos + aux_at)[0]
                    for _ in range(cnt):                   # Vernaux: vna_name @8, vna_next @12
                        referenced.add(struct.unpack_from("<I", data, pos + aux + 8)[0])
                        aux = struct.unpack_from("<I", data, pos + aux + 12)[0]
                        if aux == 0:
                            break
                    nxt = struct.unpack_from("<I", data, pos + next_at)[0]
                    if nxt == 0:
                        break
                    pos += nxt
        needle, blanked, pos = old.encode() + b"\0", 0, base
        while (found := bytes(data).find(needle, pos, base + size)) != -1:
            pos = found + 1
            rel = found - base
            if any(rel <= ref < rel + len(needle) for ref in referenced):
                continue
            data[found:found + len(old)] = b"\0" * len(old)
            blanked += 1
        if blanked:
            path.write_bytes(data)
        return blanked > 0

    def initialize_options(self):
        super().initialize_options()
        self.cmake_options = None

    def finalize_options(self):
        super().finalize_options()
        # CLI --cmake-options wins; GYM_CMAKE_OPTIONS is only the default.
        if self.cmake_options is None:
            self.cmake_options = os.environ.get("GYM_CMAKE_OPTIONS", "")

    def run(self):
        src_root = Path(__file__).parent.resolve()
        build_dir = self._get_cmake_build_prefix()
        build_dir.mkdir(parents=True, exist_ok=True)

        prefix = self._get_cmake_install_prefix(pre_clean=True)
        cmake = os.environ.get("CMAKE_COMMAND", "cmake")

        # Configure
        configure = [
            cmake, "-S", str(src_root), "-B", str(build_dir),
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
        ]
        if self.cmake_options:
            configure.extend(shlex.split(self.cmake_options))
        logging.info("CMake Configure, Cmd: %s", " ".join(configure))
        subprocess.run(configure, capture_output=False, check=True, text=True, encoding='utf-8')

        # Build
        build_cmd = [cmake, "--build", str(build_dir)]
        jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "")
        if jobs:
            build_cmd.extend(["--parallel", jobs])
        if os.environ.get("VERBOSE") == "1":
            build_cmd.append("--verbose")
        logging.info("CMake Build, Cmd: %s", " ".join(build_cmd))
        subprocess.run(build_cmd, capture_output=False, check=True, text=True, encoding='utf-8')

        # Install
        install_cmd = [cmake, "--install", str(build_dir), "--prefix", str(prefix),
                       "--component", "pypto_gym"]
        logging.info("CMake Install, Cmd: %s", " ".join(install_cmd))
        subprocess.run(install_cmd, check=True)

        # Post process
        self._strip_elf_rpath(prefix)

    def _edit_mode(self) -> bool:
        """Whether this is an editable install (legacy develop or PEP 660)."""
        if getattr(self, "gym_editable_mode", False):
            return True
        return bool(getattr(self, "editable_mode", False))

    def _get_cmake_build_prefix(self) -> Path:
        """CMake binary dir.

        setuptools' build_temp (build_base/temp.<plat>-<cache>) is used for
        regular wheel builds; editable installs use source-tree build/editable
        so they never mix with build_ci's build/<soc>/ tree.
        """
        build_dir = Path(self.build_temp)
        if self._edit_mode():
            build_dir = Path(__file__).parent.resolve() / "build" / "editable"
        return build_dir.resolve()

    def _get_cmake_install_prefix(self, pre_clean: bool = False) -> Path:
        """CMake install prefix: build_lib for wheels, python/ for editable.

        :param pre_clean: remove stale generated payload under the configured
            top-level package directories before returning, so a failed,
            previous or other-SoC round cannot survive the merge install.
            Python sources are staged by setuptools build_py, not removed here.
        """
        prefix = Path(self.build_lib)
        if self._edit_mode():
            prefix = Path(__file__).parent.resolve() / "python"
            logging.warning("Run in editable mode, use %s as cmake install prefix.", prefix)
        prefix = prefix.resolve()
        if pre_clean:
            # Derive the top-level package dirs from the configured packages
            # instead of hardcoding the CMake install layer name.
            package_roots = sorted({name.split(".")[0] for name in (self.distribution.packages or [])})
            if not package_roots:
                logging.warning("No packages configured; skip install-prefix pre-clean")
            for root in package_roots:
                package = prefix / root
                for relative in ("_opp", "_bindings/frontends", "ops"):
                    shutil.rmtree(package / relative, ignore_errors=True)
                (package / "_bindings/operators.json").unlink(missing_ok=True)
                for path in (package / "_bindings/csrc").glob("*.cpp"):
                    path.unlink()
        return prefix

    def _strip_elf_rpath(self, root: Path):
        """Remove absolute RPATH/RUNPATH entries from every ELF shared library under root.

        Cross toolchains (e.g. the conda-forge gcc) inject ``-rpath <toolchain>/lib``
        into every link, so the staged tree would ship a build-machine path inside the
        wheel. ``$ORIGIN``-relative entries are legitimate and are kept. patchelf is
        only required when something actually has to be rewritten.
        """
        stripped, missing = [], None
        seen = set()
        for path in sorted(root.rglob("*.so*")):
            real = path.resolve()
            if real in seen or not real.is_file():
                continue
            seen.add(real)
            with open(real, "rb") as handle:
                if handle.read(4) != b"\x7fELF":
                    continue
            dynamic = subprocess.run(["readelf", "-d", str(real)], check=True,
                                     capture_output=True, text=True).stdout
            if "(RPATH)" not in dynamic and "(RUNPATH)" not in dynamic:
                continue
            patchelf = shutil.which("patchelf")
            if patchelf is None:
                missing = missing or str(real)
                continue
            old = subprocess.run([patchelf, "--print-rpath", str(real)], check=True,
                                 capture_output=True, text=True).stdout.strip()
            entries = old.split(":") if old else []
            keep = [entry for entry in entries if entry.startswith("$ORIGIN")]
            if keep == entries:
                continue
            new = ":".join(keep)
            command = [patchelf, "--set-rpath", new, str(real)] if new else [patchelf, "--remove-rpath", str(real)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            if self._blank_orphan_rpath(real, old):
                logging.info("orphan RPATH string blanked in %s", real.relative_to(root))
            stripped.append((str(real.relative_to(root)), old, new))
            logging.info("RPATH stripped: %s  [%s] -> [%s]", stripped[-1][0], old, new)
        if missing:
            raise RuntimeError(
                f"staged wheel carries a build-tree RPATH ({missing}); install patchelf "
                "(pip install patchelf) or put it on PATH so build_ext can strip it")
        if not stripped:
            logging.info("RPATH check: no absolute RPATH/RUNPATH in staged ELF libraries")


class PyPISdist(_sdist):
    """Build a lightweight PyPI archive from published wheels."""

    URLS_ENV = "GYM_PYPI_WHEEL_URLS"
    WHEEL_SIZE_LIMIT = 1 << 30

    def run(self):
        urls = self._parse_wheel_urls()
        self.src_root = Path(__file__).resolve().parent
        Path(self.dist_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pypto_gym_wheels_") as temp:
            backend = DownloadWheelInSdist(Path(temp))
            artifacts = self._collect_release_wheels(backend, urls)
            manifest = self._build_release_manifest(backend, artifacts)
            archive = self._write_pypi_sdist(backend, manifest, artifacts)
        self.archive_files = [str(archive)]

    def _parse_wheel_urls(self) -> List[str]:
        try:
            urls = json.loads(os.environ[self.URLS_ENV])
        except json.JSONDecodeError as error:
            raise RuntimeError(f"invalid JSON in {self.URLS_ENV}: {error}") from None
        if not isinstance(urls, list) or not urls or not all(isinstance(url, str) and url.strip() for url in urls):
            raise RuntimeError(f"{self.URLS_ENV} must be a non-empty JSON array of wheel URLs")
        return urls

    def _collect_release_wheels(self, backend, urls: List[str]) -> List[Dict]:
        """Download the published wheels and cross-check them as one release.

        :param backend: Loaded release backend
        :param urls: Public URLs of the release wheels
        :return: Artifact records with path, size, SHA-256 and URL
        """
        artifacts = []
        for index, url in enumerate(urls):
            # Different SoCs may have identical wheel basenames.
            filename = urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]
            backend.check_artifact_url(url, filename)
            if not filename.endswith(".whl"):
                raise RuntimeError(f"expected a wheel URL, got {url!r}")
            directory = backend.build_out / str(index)
            directory.mkdir()
            path = directory / filename
            logging.info("Release wheel download: %s", url)
            size, sha256 = backend.download_to_file(url, path, self.WHEEL_SIZE_LIMIT)
            info = backend.inspect_wheel(path)
            artifacts.append({**info, "path": path, "size": size, "sha256": sha256, "url": url})
        versions = sorted({artifact["version"] for artifact in artifacts})
        if len(versions) != 1:
            raise RuntimeError(f"wheels disagree on the project version: {versions}")

        def headers_of(artifact: Dict) -> List:
            return [pair for pair in backend.metadata_headers(artifact["metadata"])
                    if pair[0] != "Generator"]

        reference = headers_of(artifacts[0])
        for artifact in artifacts[1:]:
            headers = headers_of(artifact)
            if headers != reference:
                differing = sorted({name for name, _ in set(headers) ^ set(reference)})
                raise RuntimeError(f"{artifact['filename']}: core metadata differs from "
                                   f"{artifacts[0]['filename']} in {differing}")
        return artifacts

    def _build_release_manifest(self, backend, artifacts: List[Dict]) -> Dict:
        """Freeze the downloaded wheels into a validated release manifest.

        :param backend: Loaded release backend
        :param artifacts: Records returned by :meth:`_collect_release_wheels`
        :return: Validated manifest
        """
        manifest = {
            "schema_version": backend.MANIFEST_SCHEMA_VERSION,
            "project": backend.PROJECT_NAME,
            "version": artifacts[0]["version"],
            "source_commit": self._source_commit(),
            "artifacts": [{name: artifact[name] for name in backend.ARTIFACT_KEYS}
                          for artifact in sorted(artifacts, key=lambda item: (item["soc"], item["filename"]))],
        }
        return backend.validate_manifest(manifest)

    def _source_commit(self) -> str:
        """Record the Git checkout used to assemble the lightweight sdist."""
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.src_root, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"cannot determine the source commit of {self.src_root}; "
                               "run build_ci from a git checkout")
        return result.stdout.strip()

    def _write_pypi_sdist(self, backend, manifest: Dict, artifacts: List[Dict]) -> Path:
        """Write the whitelisted release files into the lightweight sdist ``pypto_gym-<version>.tar.gz``.

        The same files always produce the same archive bytes.

        :param backend: Loaded release backend
        :param manifest: Validated release manifest
        :param artifacts: Records returned by :meth:`_collect_release_wheels`
        :return: Path of the lightweight sdist
        """
        reference = artifacts[0]
        files = {
            "pyproject.toml": (self.src_root / "pyproject_pypi_sdist.toml").read_bytes(),
            backend.PKG_INFO_NAME: reference["metadata"],
            "setup.py": (self.src_root / "setup.py").read_bytes(),
            backend.MANIFEST_NAME: (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
        }
        licenses = self._read_license_files(backend, reference["path"], reference["metadata"])
        if files.keys() & licenses.keys():
            raise RuntimeError("license file conflicts with a lightweight sdist file")
        files.update(licenses)
        top_dir = f"{backend.PROJECT_NAME.replace('-', '_')}-{Version(manifest['version'])}"
        archive = Path(self.dist_dir) / f"{top_dir}.tar.gz"
        with archive.open("wb") as raw:
            # A fixed timestamp and normalised headers keep the archive independent of build time and user
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar:
                    for name in sorted(files):
                        info = tarfile.TarInfo(f"{top_dir}/{name}")
                        info.size, info.mtime, info.mode, info.uid, info.gid = len(files[name]), 0, 0o644, 0, 0
                        info.uname = info.gname = ""
                        tar.addfile(info, io.BytesIO(files[name]))
        return archive

    def _read_license_files(self, backend, path: Path, metadata: bytes) -> Dict[str, bytes]:
        """Return the license files that a wheel declares in METADATA.

        :param backend: Loaded release backend
        :param path: Wheel file
        :param metadata: Raw core metadata of the wheel
        :return: License file names mapped to their content
        """
        files = {}
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            dist_info = backend.dist_info_dir(names)
            for name in backend.parse_metadata(metadata).get_all("License-File", []):
                if name.startswith("/") or any(part in ("", ".", "..") for part in name.split("/")) or "\\" in name:
                    raise RuntimeError(f"{path.name}: invalid license path {name!r}")
                for candidate in (f"{dist_info}/licenses/{name}", f"{dist_info}/{name}"):
                    if candidate in names:
                        files[name] = archive.read(candidate)
                        break
                else:
                    raise RuntimeError(f"{path.name}: license file {name!r} declared in METADATA is missing")
        return files


class DownloadWheelInSdist:
    """Select and verify a published wheel from the lightweight sdist's manifest."""
    # file
    MANIFEST_NAME = "wheel_manifest.json"
    PKG_INFO_NAME = "PKG-INFO"

    # manifest
    MANIFEST_KEYS = ("schema_version", "project", "version", "source_commit", "artifacts")
    MANIFEST_SCHEMA_VERSION = 2
    PROJECT_NAME = "pypto-gym"
    ARTIFACT_KEYS = ("soc", "filename", "size", "sha256", "url")
    SOC_PATTERN = re.compile(r"ascend[0-9]+")
    SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

    BUILD_INFO_PATH = "pypto_gym/_opp/vendors/pypto_gym/build_info.json"
    SOC_ENV = "PYPTO_GYM_SOC"

    CHIP_NAME_PATTERN = re.compile(r"(?:ascend[ _-]?)?([0-9]+)[a-z0-9_\-]*")
    DOWNLOAD_TIMEOUT_SECONDS = 30
    DOWNLOAD_ATTEMPTS = 3
    RETRY_DELAYS_SECONDS = (1.0, 2.0)
    RETRY_HTTP_STATUS = frozenset({408, 429})
    DOWNLOAD_CHUNK_SIZE = 1 << 20
    USER_AGENT = "pypto-gym-release-backend"
    NPU_SMI_TIMEOUT_SECONDS = 10

    def __init__(self, build_out: Path):
        self.src_root: Path = Path(__file__).resolve().parent  # pip 解压 sdist 后源码根目录
        self.build_out: Path = build_out.resolve()
        self._manifest: Optional[Dict] = None
        self._install_context: Optional[Dict[str, str]] = None

    @staticmethod
    def parse_metadata(data: bytes) -> email.message.Message:
        """Parse the headers of a METADATA or PKG-INFO file.

        :param data: Raw core metadata
        :return: Header-only email message
        """
        return email.parser.BytesParser().parsebytes(data, headersonly=True)

    @staticmethod
    def _host_description() -> str:
        preferred = [str(tag) for tag in sys_tags() if tag.interpreter == "py3"][:3]
        return f"{platform.system()} {platform.machine()} (preferred wheel tags: {', '.join(preferred)})"

    def download_wheel_for_host(self) -> str:
        """Download the verified wheel for this interpreter and SoC into ``build_out``."""
        self._manifest = self._load_manifest()
        self._install_context = {
            "version": self._manifest["version"],
            "soc": "unresolved",
            "wheel": "unselected",
        }
        pkg_info = (self.src_root / self.PKG_INFO_NAME).read_bytes()
        self._check_pkg_info(pkg_info, self._manifest)
        self._check_requires_python(pkg_info, self._manifest["version"])
        soc = self._resolve_soc(self._manifest)
        self._install_context["soc"] = soc
        artifact = self._select_artifact(self._manifest, soc)
        self._install_context["wheel"] = artifact["filename"]
        return self._fetch_wheel(artifact).name

    def metadata_headers(self, data: bytes) -> List[Tuple[str, str]]:
        """Return the core metadata headers as sorted ``(name, value)`` pairs.

        Repeated headers are joined and folded whitespace is collapsed, so two
        metadata files compare equal when their headers agree.

        :param data: Raw core metadata
        :return: Sorted header pairs
        """
        message = self.parse_metadata(data)
        return sorted((name, " ".join(" ".join(message.get_all(name, [])).split())) for name in set(message.keys()))

    def dist_info_dir(self, names: Sequence[str]) -> str:
        """Return the single ``*.dist-info`` directory of a wheel.

        :param names: ZIP member names of the wheel
        :return: Directory name without a trailing slash
        """
        dirs = sorted({name.split("/")[0] for name in names if name.split("/")[0].endswith(".dist-info")})
        if len(dirs) != 1:
            raise self._error(f"expected exactly one .dist-info directory, found {dirs}")
        return dirs[0]

    def inspect_wheel(self, path: Path, filename: Optional[str] = None) -> Dict:
        """Read a wheel's identity from its file name, WHEEL, METADATA and build_info.json.

        Every inconsistency between these sources is reported as an error.

        :param path: Wheel file
        :param filename: File name to validate against when ``path`` is a temporary download
        :return: version, tags, requires_python, soc and the raw METADATA bytes
        """
        path = Path(path)
        filename = filename or path.name
        version, tags = self._parse_wheel_name(filename)
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                dist_info = self.dist_info_dir(names)
                wheel = self.parse_metadata(archive.read(f"{dist_info}/WHEEL"))
                metadata_bytes = archive.read(f"{dist_info}/METADATA")
                if f"{dist_info}/RECORD" not in names:
                    raise self._error(f"{filename}: RECORD is missing")
                build_info = json.loads(archive.read(self.BUILD_INFO_PATH))
        except (zipfile.BadZipFile, KeyError, OSError, ValueError) as error:
            raise self._error(f"{filename}: cannot read wheel metadata: {error}") from None
        if wheel.get("Wheel-Version", "").split(".")[0] != "1":
            raise self._error(f"{filename}: unsupported Wheel-Version {wheel.get('Wheel-Version')!r}")
        wheel_tags = frozenset(tag for value in wheel.get_all("Tag", []) for tag in parse_tag(value))
        if wheel_tags != tags:
            raise self._error(f"{filename}: WHEEL tags {sorted(map(str, wheel_tags))} differ from the file name")
        metadata = self.parse_metadata(metadata_bytes)
        try:
            metadata_version = Version(metadata.get("Version", ""))
        except InvalidVersion:
            metadata_version = None
        if canonicalize_name(metadata.get("Name", "")) != self.PROJECT_NAME or metadata_version != version:
            raise self._error(
                f"{filename}: METADATA describes {metadata.get('Name')!r} "
                f"{metadata.get('Version')!r}, expected {self.PROJECT_NAME} {version}"
            )
        soc = build_info.get("soc_version") if isinstance(build_info, dict) else None
        if not isinstance(soc, str) or not self.SOC_PATTERN.fullmatch(soc):
            raise self._error(f"{filename}: {self.BUILD_INFO_PATH} has no valid soc_version: {soc!r}")
        return {"filename": filename, "version": str(version), "tags": tags,
                "requires_python": metadata.get("Requires-Python"), "soc": soc, "metadata": metadata_bytes}

    def check_artifact_url(self, url, filename: str) -> None:
        if not isinstance(url, str):
            raise self._error(f"artifact url must be a string, got {type(url).__name__}")
        self._url_origin(url)
        parts = urllib.parse.urlsplit(url)
        if parts.query or parts.fragment:
            raise self._error(f"artifact url {url!r} must not contain a query or fragment")
        if not parts.path.endswith(f"/{filename}"):
            raise self._error(f"artifact url {url!r} must point to a file named {filename}")

    def validate_manifest(self, data) -> Dict:
        """Check the structure of a parsed release manifest and return it unchanged.

        :param data: Parsed ``wheel_manifest.json``
        :return: The validated manifest
        """
        if not isinstance(data, dict) or set(data) != set(self.MANIFEST_KEYS):
            raise self._error(f"release manifest must contain exactly the keys {sorted(self.MANIFEST_KEYS)}")
        if data["schema_version"] != self.MANIFEST_SCHEMA_VERSION:
            raise self._error(f"unsupported manifest schema_version {data['schema_version']!r}")
        if not isinstance(data["project"], str) or canonicalize_name(data["project"]) != self.PROJECT_NAME:
            raise self._error(f"release manifest project {data['project']!r} is not {self.PROJECT_NAME}")
        try:
            version = Version(data["version"])
        except (InvalidVersion, TypeError):
            raise self._error(f"invalid manifest version {data['version']!r}") from None
        if not isinstance(data["source_commit"], str) or not data["source_commit"].strip():
            raise self._error("manifest source_commit must be a non-empty string")
        if not isinstance(data["artifacts"], list) or not data["artifacts"]:
            raise self._error("release manifest lists no artifacts")
        seen_targets, seen_urls = set(), set()
        for artifact in data["artifacts"]:
            if not isinstance(artifact, dict) or set(artifact) != set(self.ARTIFACT_KEYS):
                raise self._error(f"each artifact must contain exactly the keys {sorted(self.ARTIFACT_KEYS)}")
            soc, filename, size, sha256, url = (artifact[name] for name in self.ARTIFACT_KEYS)
            if not isinstance(soc, str) or not self.SOC_PATTERN.fullmatch(soc):
                raise self._error(f"artifact SoC {soc!r} is not an ascend<number> target")
            artifact_version, tags = self._parse_wheel_name(filename)
            if artifact_version != version:
                raise self._error(f"artifact {filename} does not belong to manifest version {version}")
            if type(size) is not int or size <= 0:
                raise self._error(f"artifact {filename} has an invalid size {size!r}")
            if not isinstance(sha256, str) or not self.SHA256_PATTERN.fullmatch(sha256):
                raise self._error(f"artifact {filename} has an invalid sha256 {sha256!r}")
            self.check_artifact_url(url, filename)
            target = (soc, tags)
            if target in seen_targets or url in seen_urls:
                raise self._error(f"artifact {filename} duplicates another {soc} entry")
            seen_targets.add(target)
            seen_urls.add(url)
        return data

    def download_to_file(self, url: str, path: Path, size_limit: int, opener=None) -> Tuple[int, str]:
        """Download a wheel with transport retries and return its size and SHA-256.

        Each attempt overwrites the staging file. A transfer failure removes the
        partial file.
        """
        if opener is None:
            opener = self._build_opener(self._url_origin(url))
        try:
            for attempt in range(1, self.DOWNLOAD_ATTEMPTS + 1):
                try:
                    return self._stream_to_file(opener, url, path, size_limit)
                except urllib.error.HTTPError as error:
                    error.close()
                    detail = f"HTTP {error.code} from {url}"
                    if error.code not in self.RETRY_HTTP_STATUS and not 500 <= error.code <= 599:
                        raise self._error(detail) from None
                except (urllib.error.URLError, socket.timeout, ConnectionError, http.client.HTTPException) as error:
                    detail = f"{type(error).__name__}: {error}"
                if attempt == self.DOWNLOAD_ATTEMPTS:
                    raise self._error(f"download from {url} failed after {attempt} attempts: {detail}")
                time.sleep(self.RETRY_DELAYS_SECONDS[attempt - 1])
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def _error(self, message: str) -> RuntimeError:
        context = self._install_context
        if context is not None:
            message = (
                f"{message} [{self.PROJECT_NAME} {context['version']}, SoC {context['soc']}, "
                f"wheel {context['wheel']}, host {self._host_description()}]"
            )
        return RuntimeError(message)

    def _parse_wheel_name(self, filename: str) -> Tuple[Version, FrozenSet[Tag]]:
        """Parse a PyPTO-Gym wheel file name.

        :param filename: Wheel file name such as ``pypto_gym-0.1.3-py3-none-manylinux2014_x86_64.whl``
        :return: Project version and the tag set of the file name
        """
        try:
            name, version, _build, tags = parse_wheel_filename(filename)
        except (InvalidWheelFilename, InvalidName, InvalidVersion) as error:
            raise self._error(f"invalid wheel file name {filename!r}: {error}") from None
        if canonicalize_name(name) != self.PROJECT_NAME:
            raise self._error(f"{filename}: wheel name {name} is not {self.PROJECT_NAME}")
        return version, tags

    def _url_origin(self, url: str) -> Tuple[str, int]:
        """Return the ``(host, port)`` of an HTTPS URL.

        :param url: URL to check
        :return: Lower-case host name and effective port
        """
        if not isinstance(url, str):
            raise self._error(f"expected a URL string, got {type(url).__name__}")
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username is not None or parts.password is not None:
            raise self._error(f"only HTTPS URLs without credentials are allowed: {url!r}")
        return parts.hostname, parts.port or 443

    def _load_manifest(self) -> Dict:
        """Load and validate the lightweight sdist's manifest."""
        path = self.src_root / self.MANIFEST_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise self._error(f"cannot read release manifest {path}: {error}") from None
        return self.validate_manifest(data)

    def _manifest_socs(self, manifest: Mapping) -> List[str]:
        """Return the SoC targets covered by a manifest.

        :param manifest: Validated release manifest
        :return: Sorted SoC names
        """
        return sorted({artifact["soc"] for artifact in manifest["artifacts"]})

    def _check_pkg_info(self, pkg_info: bytes, manifest: Mapping) -> None:
        """Check that PKG-INFO describes the release named by the manifest.

        :param pkg_info: Raw PKG-INFO of the sdist
        :param manifest: Validated release manifest
        """
        message = self.parse_metadata(pkg_info)
        try:
            version = Version(message.get("Version", ""))
        except InvalidVersion:
            version = None
        if canonicalize_name(message.get("Name", "")) != self.PROJECT_NAME or version != Version(manifest["version"]):
            raise self._error(
                f"PKG-INFO describes {message.get('Name')!r} {message.get('Version')!r}, "
                f"expected {self.PROJECT_NAME} {manifest['version']}"
            )

    def _check_requires_python(self, pkg_info: bytes, version: str) -> None:
        """Check that PKG-INFO's Requires-Python accepts the running interpreter.

        :param pkg_info: Raw PKG-INFO of the sdist
        :param version: Project version for the error message
        """
        message = self.parse_metadata(pkg_info)
        requires_python = message.get("Requires-Python")
        if not requires_python:
            return
        try:
            specifier = SpecifierSet(requires_python)
        except InvalidSpecifier:
            raise self._error(f"PKG-INFO has an invalid Requires-Python {requires_python!r}") from None
        current = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        if not specifier.contains(current, prereleases=True):
            raise self._error(
                f"{self.PROJECT_NAME} {version} requires Python {requires_python}; "
                f"this interpreter is {current}"
            )

    def _normalize_soc(self, value: str) -> str:
        """Normalize an explicit ``PYPTO_GYM_SOC`` value.

        :param value: User input such as ``950`` or ``ascend950``
        :return: Build target such as ``ascend950``
        """
        text = value.strip().lower()
        if re.fullmatch(r"[0-9]+", text):
            text = f"ascend{text}"
        if not self.SOC_PATTERN.fullmatch(text):
            raise self._error(f"invalid SoC {value!r}; expected a form such as 950 or ascend950")
        return text

    def _soc_from_chip_name(self, name: str) -> Optional[str]:
        """Map an ``npu-smi`` chip name to a build target, for example ``Ascend910`` to ``ascend910``.

        The names printed for the Ascend 950 series must be confirmed against real
        ``npu-smi info -m`` output before a release relies on them.

        :param name: Chip Name column of ``npu-smi info -m``
        :return: Build target or None for names without a chip number
        """
        match = self.CHIP_NAME_PATTERN.fullmatch(name.strip().lower())
        return f"ascend{match.group(1)}" if match else None

    def _parse_npu_smi_mapping(self, text: str) -> Tuple[Set[str], Set[str]]:
        """Extract the chip names from ``npu-smi info -m`` output.

        :param text: Standard output of the command
        :return: Detected build targets and chip names without a known mapping
        """
        socs, unknown = set(), set()
        for line in text.splitlines()[1:]:
            fields = line.split()
            if len(fields) < 4 or fields[2] == "-":
                continue
            soc = self._soc_from_chip_name(fields[-1])
            if soc:
                socs.add(soc)
            else:
                unknown.add(fields[-1])
        return socs, unknown

    def _detect_soc(self, timeout: float = NPU_SMI_TIMEOUT_SECONDS) -> Tuple[Set[str], Set[str]]:
        """Query the driver for the chip names visible on this host.

        :param timeout: Seconds to wait for ``npu-smi``
        :return: Detected build targets and unknown chip names; both empty when
            ``npu-smi`` is unavailable, fails or reports no device
        """
        executable = shutil.which("npu-smi")
        if not executable:
            return set(), set()
        try:
            result = subprocess.run([executable, "info", "-m"], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return set(), set()
        if result.returncode != 0:
            return set(), set()
        return self._parse_npu_smi_mapping(result.stdout)

    def _resolve_soc(
        self, manifest: Mapping, environ: Optional[Mapping[str, str]] = None, detect=None
    ) -> str:
        """Return the target SoC: ``PYPTO_GYM_SOC`` when set, otherwise the detected device.

        :param manifest: Validated release manifest
        :param environ: Environment to read, defaults to ``os.environ``
        :param detect: Device probe returning detected and unknown chip targets, defaults to :meth:`_detect_soc`
        :return: Build target covered by the manifest
        """
        environ = os.environ if environ is None else environ
        available = self._manifest_socs(manifest)
        detected, unknown = (detect or self._detect_soc)()
        explicit = environ.get(self.SOC_ENV, "").strip()
        if explicit:
            target = self._normalize_soc(explicit)
            if target not in available:
                raise self._error(
                    f"{self.SOC_ENV}={explicit} has no wheel in this release; "
                    f"available SoC: {', '.join(available)}"
                )
            if detected and target not in detected:
                raise self._error(
                    f"{self.SOC_ENV}={explicit} conflicts with the detected device {sorted(detected)}; "
                    "install the wheel of the intended SoC from the release manifest directly"
                )
            return target
        if not detected and not unknown:
            raise self._error(
                f"no Ascend device is visible through npu-smi; set {self.SOC_ENV}=<soc> for a cardless "
                "environment or install the wheel from the release manifest directly"
            )
        if unknown:
            raise self._error(
                f"unsupported Ascend chip model(s) {sorted(unknown)}; this release provides "
                f"{', '.join(available)}"
            )
        if len(detected) != 1:
            raise self._error(
                f"multiple Ascend targets {sorted(detected)} are visible; install the wheel of the "
                "intended SoC from the release manifest directly"
            )
        target = next(iter(detected))
        if target not in available:
            raise self._error(
                f"detected device {target} has no wheel in this release; "
                f"available SoC: {', '.join(available)}"
            )
        return target

    def _select_artifact(self, manifest: Mapping, soc: str, tags: Optional[Sequence[Tag]] = None) -> Dict:
        """Pick the artifact of ``soc`` whose tags rank best on the given interpreter tags.

        :param manifest: Validated release manifest
        :param soc: Target SoC
        :param tags: Interpreter tags in priority order, defaults to ``sys_tags()``
        :return: The single best artifact
        """
        rank_of = {tag: rank for rank, tag in enumerate(tags if tags is not None else sys_tags())}
        offered = [artifact["filename"] for artifact in manifest["artifacts"] if artifact["soc"] == soc]
        best_rank, best = None, []
        for artifact in manifest["artifacts"]:
            if artifact["soc"] != soc:
                continue
            ranks = [rank_of[tag] for tag in self._parse_wheel_name(artifact["filename"])[1] if tag in rank_of]
            if not ranks:
                continue
            rank = min(ranks)
            if best_rank is None or rank < best_rank:
                best_rank, best = rank, [artifact]
            elif rank == best_rank:
                best.append(artifact)
        if not best:
            raise self._error(
                f"no wheel for SoC {soc} matches this host {self._host_description()}; "
                f"the release offers {offered}"
            )
        if len(best) != 1:
            raise self._error(
                f"ambiguous release manifest: {[artifact['filename'] for artifact in best]} share the "
                f"best wheel tags for SoC {soc}"
            )
        return best[0]

    def _build_opener(self, origin: Tuple[str, int]) -> urllib.request.OpenerDirector:
        """Create the HTTPS client used for release downloads.

        Proxy settings come from the environment and certificates from the system
        trust store; redirects are limited to ``origin``.

        :param origin: Allowed ``(host, port)`` of the release download origin
        :return: Opener for release URLs
        """
        handlers = [urllib.request.ProxyHandler(), urllib.request.HTTPSHandler(context=ssl.create_default_context()),
                    self._OriginRedirectHandler(self, origin)]
        return urllib.request.build_opener(*handlers)

    def _stream_to_file(self, opener, url: str, path: Path, size_limit: int) -> Tuple[int, str]:
        request = urllib.request.Request(url, headers={"User-Agent": self.USER_AGENT})
        digest = hashlib.sha256()
        written = 0
        with path.open("wb") as output, opener.open(request, timeout=self.DOWNLOAD_TIMEOUT_SECONDS) as response:
            if response.status != 200:
                raise self._error(f"unexpected HTTP status {response.status} from {url}")
            while True:
                chunk = response.read(self.DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > size_limit:
                    raise self._error(f"download from {url} exceeds the size limit of {size_limit} bytes")
                digest.update(chunk)
                output.write(chunk)
        return written, digest.hexdigest()

    def _fetch_wheel(self, artifact: Mapping, opener=None) -> Path:
        """Download an artifact into ``build_out`` after verifying it against the manifest.

        The bytes stream into a temporary file in ``build_out``. The file takes the wheel name only after the size,
        SHA-256, wheel metadata and SoC all match. Partial files are removed on
        every failure.

        :param artifact: Entry of ``manifest['artifacts']``
        :param opener: Client to use instead of the default HTTPS client
        :return: Path of the verified wheel
        """
        url = artifact["url"]
        with tempfile.NamedTemporaryFile(dir=self.build_out, prefix=".pypto_gym-", suffix=".part",
                                         delete=False) as handle:
            temporary = Path(handle.name)
        try:
            written, sha256 = self.download_to_file(url, temporary, artifact["size"], opener)
            if written != artifact["size"]:
                raise self._error(f"download from {url} is truncated: {written} of {artifact['size']} bytes")
            if sha256 != artifact["sha256"]:
                raise self._error(
                    f"SHA-256 mismatch for {artifact['filename']}: downloaded {sha256}, "
                    f"manifest {artifact['sha256']}"
                )
            info = self.inspect_wheel(temporary, filename=artifact["filename"])
            if info["soc"] != artifact["soc"]:
                raise self._error(
                    f"{artifact['filename']}: wheel SoC {info['soc']} does not match the manifest "
                    f"SoC {artifact['soc']}"
                )
            destination = self.build_out / artifact["filename"]
            os.replace(temporary, destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)

    class _OriginRedirectHandler(urllib.request.HTTPRedirectHandler):
        """Follow redirects only while they stay on the download's HTTPS origin."""

        def __init__(self, backend: "DownloadWheelInSdist", origin: Tuple[str, int]):
            super().__init__()
            self.backend = backend
            self.origin = origin

        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if self.backend._url_origin(newurl) != self.origin:
                raise self.backend._error(
                    f"redirect to {newurl} leaves the release origin {self.origin[0]}:{self.origin[1]}"
                )
            return super().redirect_request(req, fp, code, msg, headers, newurl)


class SetupCtrl:
    """Register setuptools commands for the requested distribution."""

    _LICENSE_EXPR: str = "LicenseRef-CANN-Open-Software-License-Agreement-Version-2.0"
    _LICENSE_FILES: List[str] = ["LICENSE"]

    @classmethod
    def main(cls):
        ts = datetime.now(tz=timezone.utc)
        try:
            cls._main()
        except KeyboardInterrupt:
            logging.error("Operation cancelled by user")
            raise
        # Calculate total duration
        duration = int((datetime.now(tz=timezone.utc) - ts).seconds)
        logging.info("Setuptools Finish, Duration %s secs.", duration)

    @classmethod
    def _main(cls):
        if PyPISdist.URLS_ENV in os.environ:
            cmdclass = {"sdist": PyPISdist}
        else:
            cmdclass = {
                "build": CustomBuild,  # 管理构建目录
                "bdist_wheel": Py3NonePlatformWheel,
                "build_ext": CMakeBuild,
                "editable_wheel": CustomEditableWheel,  # setuptools>=58.0.0, pip>=21.3 会触发 editable_wheel
                "develop": CustomDevelop,  # pip<21.3 会触发 develop, 需同样设置 editable 标记
                "egg_info": CustomEggInfo,  # 写入自定义参数
            }

        setup(
            # 1. SPDX expression; newer setuptools maps it to the License-Expression field
            # 2. license_files packs LICENSE into dist-info/licenses across setuptools versions
            license=cls._LICENSE_EXPR,
            license_files=cls._LICENSE_FILES,
            distclass=BinaryDistribution,
            cmdclass=cmdclass,
        )


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """PEP 517 hook for the lightweight PyPI sdist."""
    backend = DownloadWheelInSdist(Path(wheel_directory))
    return backend.download_wheel_for_host()


if __name__ == "__main__":
    logging.basicConfig(format='%(asctime)s - %(filename)s:%(lineno)d - %(levelname)s: %(message)s',
                        level=logging.INFO)
    SetupCtrl.main()
