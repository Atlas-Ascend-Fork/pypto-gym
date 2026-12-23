#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PyPTO-GYM build CI scenario control entry point

Build PyPTO-GYM source archives, wheels and CPack installers.

By default, build one source archive and an Ascend wheel plus its run wrapper:
    python build_ci.py -c --soc 950

Use --pkg-type none for the source archive and wheel without a CPack package.
Use --stest to test the installed artifact.
"""

import abc
import argparse
import json
import logging
import os
import platform
import shutil
import signal
import shlex
import subprocess
import sys
import tarfile
import time
import zipfile

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta, timezone
from importlib import metadata

from packaging import requirements


class CMakeParam(abc.ABC):
    """CMake parameter abstract base class

    Defines the common interface for all parameter classes that need to pass Options to CMake.
    Subclasses must implement reg_args() to register CLI arguments and get_cfg_cmd() to generate
    CMake configuration commands.
    """

    @staticmethod
    def get_system_processor() -> str:
        """Get the system processor architecture name

        Retrieves the current system processor architecture via platform.machine()
        and maps common aliases to standard names.

        :return: Standardized processor architecture name, such as x86_64 or aarch64
        :rtype: str
        """
        machine = platform.machine().lower()
        # Map common architectures directly
        arch_map = {
            "x86_64": "x86_64",
            "amd64": "x86_64",
            "aarch64": "aarch64",
            "arm64": "aarch64",
        }
        return arch_map.get(machine, machine)

    @staticmethod
    @abc.abstractmethod
    def reg_args(parser):
        """Register command-line arguments

        Registers the command-line arguments supported by the current class to the argument parser.

        :param parser: ArgumentParser instance
        """
        pass

    @abc.abstractmethod
    def get_cfg_cmd(self) -> str:
        """Generate CMake Configure command

        :return: CMake configuration parameter string
        """
        pass


class FeatureParam(CMakeParam):
    """Feature parameter class

    Manages feature options during the build process: package selection,
    operator scope and target SoC.

    Multi-soc semantics: one .run package per soc, each soc runs a full isolated
    build round.
    """

    RUN_WHEEL_PLATFORM = "manylinux2014"

    def __init__(self, args):
        """Initialize FeatureParam instance

        :param args: Parsed command-line arguments
        """
        self.ops: str = args.ops or "ALL"  # Operators to build (comma separated)
        self.soc: str = args.soc or "ascend950"  # Soc versions (comma separated)
        self.whl_isolation: bool = args.isolation  # Compile whl package in isolation mode
        self.package_type: str = "none" if args.pkg_type == "whl" else args.pkg_type  # CPack package type: run/rpm/deb/all/none
        self.torch_bindings: bool = not args.no_torch_bindings
        packaging = self.package_type != "none"
        plat_name = args.plat_name
        if packaging:
            if plat_name and plat_name != self.RUN_WHEEL_PLATFORM:
                raise argparse.ArgumentTypeError(
                    f"packaging requires --plat-name {self.RUN_WHEEL_PLATFORM}, got {plat_name}. "
                    "Use --pkg-type none to build with a different platform tag."
                )
            plat_name = self.RUN_WHEEL_PLATFORM
        self.whl_plat_name: str = f"{plat_name}_{self.get_system_processor()}" if plat_name else ""

    def __str__(self) -> str:
        """Return string representation of feature parameters

        :return: Formatted feature parameter string
        :rtype: str
        """
        desc = "\nFeature"
        desc += f"\n    Ops                     : {self.ops}"
        run_count = len(self.soc_list)
        desc += f"\n    Soc                     : {self.soc} ({run_count} run{'s' if run_count > 1 else ''})"
        desc += f"\n    Isolation               : {self.whl_isolation}"
        desc += f"\n    PlatName                : {self.whl_plat_name}"
        desc += f"\n    PackageType             : {self.package_type}"
        return desc

    @property
    def soc_list(self) -> List[str]:
        """Normalized soc list (lowercase, stripped, deduplicated, order preserved)

        CMake side matching is case-sensitive, so lowercase normalization is done here.

        :return: Soc list
        :rtype: List[str]
        """
        seen = []
        for s in self.soc.split(","):
            s = s.strip().lower()
            if s and s not in seen:
                seen.append(s)
        return seen or ["ascend950"]

    @staticmethod
    def reg_args(parser):
        parser.add_argument(
            "--ops",
            nargs="?",
            type=str,
            default="ALL",
            help="operators to build (comma separated); ALL uses ops/pro/build_ops.yaml. Default ALL.",
        )
        parser.add_argument(
            "--soc",
            nargs="?",
            type=lambda soc: f"ascend{soc}" if soc.isdecimal() else soc,
            default="ascend950",
            choices=["ascend950"],
            help="target SoC (950 or ascend950).",
        )
        parser.add_argument(
            "--isolation",
            action="store_true",
            default=False,
            help="build Python packages in an isolated virtual environment (default: no isolation, "
            "build dependencies must be installed in the current environment).",
        )
        parser.add_argument(
            "--plat-name", "--plat_name",
            nargs="?",
            choices=["manylinux2014", "manylinux_2_24", "manylinux_2_28"],
            help="wheel platform tag before the architecture suffix. Packaging requires "
                 "manylinux2014 and uses it by default. With --pkg-type none, setuptools "
                 "selects the default platform tag.",
        )
        parser.add_argument(
            "--pkg-type",
            dest="pkg_type",
            default="none",
            choices=["run", "rpm", "deb", "all", "none", "whl"],
            help="CPack package type: run/rpm/deb/all/none (default: none). "
                 "Use none or whl to build only the source archive and wheel.",
        )
        parser.add_argument(
            "--no-torch-bindings",
            action="store_true",
            help="omit Torch binding sources from the wheel and CPack packages",
        )

    def get_cfg_cmd(self) -> str:
        """Generate CMake Configure command for feature options

        ASCEND_COMPUTE_UNIT is set by BuildCtrl for each build round.

        :return: CMake configuration parameter string
        :rtype: str
        """
        bindings = "ON" if self.torch_bindings else "OFF"
        return f" -DASCEND_OP_NAME={shlex.quote(self.ops)} -DENABLE_TORCH_BINDINGS={bindings}"


class BuildParam(CMakeParam):
    """Build parameter class

    Configure the native CMake build that produces the wheel payload.
    Sanitizers apply to host targets. The opc/bisheng toolchain compiles the
    device kernels separately.
    """

    def __init__(self, args):
        """Initialize BuildParam instance

        :param args: Parsed command-line arguments
        """
        self.build_type: str = args.build_type  # CMake build type
        self.asan: bool = args.asan  # Enable AddressSanitizer
        self.ubsan: bool = args.ubsan  # Enable UndefinedBehaviorSanitizer

    def __str__(self) -> str:
        """Return string representation of build parameters

        :return: Formatted build parameter string
        :rtype: str
        """
        desc = "\nBuild"
        desc += f"\n    BuildType               : {self.build_type}"
        desc += f"\n    ASan                    : {self.asan}"
        desc += f"\n    UbSan                   : {self.ubsan}"
        return desc

    @staticmethod
    def reg_args(parser):
        parser.add_argument(
            "--build-type",
            default="Release",
            choices=["Debug", "Release", "MinSizeRel", "RelWithDebInfo"],
            help="native CMake build type (default: Release).",
        )
        parser.add_argument(
            "--asan",
            action="store_true",
            default=False,
            help="Enable AddressSanitizer.",
        )
        parser.add_argument(
            "--ubsan",
            action="store_true",
            default=False,
            help="Enable UndefinedBehaviorSanitizer.",
        )

    def get_cfg_cmd(self) -> str:
        """Generate CMake Configure command for build parameters

        :return: CMake configuration parameter string
        :rtype: str
        """
        cmd = f" -DCMAKE_BUILD_TYPE={self.build_type}"
        cmd += f" -DENABLE_ASAN={'ON' if self.asan else 'OFF'}"
        cmd += f" -DENABLE_UBSAN={'ON' if self.ubsan else 'OFF'}"
        return cmd


class TestParam(CMakeParam):
    """System test parameter (on-board pytest execution).

    --stest without a value runs all selected operator tests; with a value the
    value is used as a pytest -k expression (comma-separated entries are joined
    with "or"). UTest is intentionally not registered yet.
    """

    def __init__(self, args):
        """Initialize TestParam instance.

        :param args: Parsed command-line arguments
        """
        self.stest_pkg = args.stest_pkg
        self.stest = args.stest  # False (not requested) / True (no filter) / str (filter)
        self.stest_mode: str = args.stest_mode  # auto / jit / torch / aclnn
        # With no explicit device, pytest inherits the environment and its default.
        self.devices: List[int] = sorted(set(args.device or []))

    def __str__(self) -> str:
        if not self.enabled:
            return ""
        desc = "\nTests"
        desc += f"\n    STest                   : {'ON' if not self.filter_expr else self.filter_expr}"
        desc += f"\n    STestMode               : {self.stest_mode}"
        desc += f"\n    STestDevices            : {self.devices or 'environment/default'}"
        return desc

    @property
    def enabled(self) -> bool:
        """Whether system test execution is requested."""
        return self.stest is not False

    @property
    def filter_expr(self) -> str:
        """Return the pytest -k expression derived from --stest=<value>."""
        return self.stest if isinstance(self.stest, str) else ""

    @staticmethod
    def _parse_filter(value: str) -> str:
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if not parts:
            raise argparse.ArgumentTypeError(
                "expected a non-empty test filter; omit the value to run all selected tests")
        return " or ".join(parts)

    @staticmethod
    def reg_args(parser):
        parser.add_argument(
            "-s",
            "--stest",
            nargs="?",
            const=True,
            default=False,
            type=TestParam._parse_filter,
            help="run on-board system tests; optional value is a pytest -k filter "
                 "(comma-separated entries are ORed), e.g. --stest=test_fa_mask_info",
        )
        parser.add_argument(
            "-d",
            "--device",
            type=int,
            action="append",
            help="device ID for parallel stest, repeatable (e.g. -d 0 -d 1); multiple "
                 "devices shard test cases across cards via pytest-xdist "
                 "(conftest binds each worker with TILE_FWK_DEVICE_ID). A single device "
                 "runs serially. Without -d, pytest uses the environment or device 0.",
        )
        parser.add_argument(
            "--stest-mode",
            choices=["auto", "jit", "torch", "aclnn"],
            default="auto",
            help="system test mode: "
                 "auto = Torch for operators with bindings and ACLNN for the rest; "
                 "jit = run kernel tests with the installed artifact on PYTHONPATH; "
                 "torch = force Torch mode; aclnn = force C++ bridge mode.",
        )
        parser.add_argument(
            "--stest-pkg",
            type=Path,
            help="run system tests against a prebuilt .run package from the compile stage",
        )

    def get_cfg_cmd(self, has_unbound_ops: bool) -> str:
        """Build the ACLNN test bridge when the selected test mode will use it."""
        enable = self.enabled and (self.stest_mode == "aclnn"
                                   or (self.stest_mode == "auto" and has_unbound_ops))
        return f" -DENABLE_TESTS={'ON' if enable else 'OFF'}"


class BuildCtrl(CMakeParam):
    """Build process control class

    This class contains control flags/parameters specified or parsed from the command line
    to control build process execution. It serves as the entry point and controller for the
    entire build flow, responsible for coordinating the whole build process.
    """

    STAGE_BUILD = "build"  # CMake binary dir driven by build (setuptools backend)
    STAGE_CPACK = "cpack"  # CMake binary dir driven by CPack (.run packaging)

    def __init__(self, args):
        """Initialize BuildCtrl instance

        Parses and initializes all build-related configuration from command-line arguments.

        :param args: Parsed command-line arguments
        """
        # Args
        self.clean_flg: bool = args.clean  # Force clean Build-Tree and Install-Tree marker
        self.origin_timeout: Optional[int] = args.timeout if args.timeout and args.timeout > 0 else None
        self.remain_timeout: Optional[float] = self.origin_timeout
        self.jobs: Optional[int] = args.jobs
        # 3rd lib cache path: CLI > env CANN_3RD_LIB_PATH > None (cmake falls back to repo third_party/)
        third_party_path = args.cann_3rd_lib_path or os.environ.get("CANN_3RD_LIB_PATH")
        self.third_party_path: Optional[Path] = Path(third_party_path).resolve() if third_party_path else None
        self.verbose: bool = args.verbose
        self.release_wheels: List[str] = list(args.whl_url or [])  # Published wheel URLs of the lightweight PyPI sdist
        self.feature: FeatureParam = FeatureParam(args=args)
        self.build: BuildParam = BuildParam(args=args)
        self.tests: TestParam = TestParam(args=args)

        # Env
        deps = {"build": ">=1.0.3"}
        self.cmake = None
        if self.release_wheels:
            deps["twine"] = ""
        else:
            self.cmake = self.which_cmake()
            if not self.cmake:
                raise RuntimeError("Can't find system cmake (pip cmake package is excluded)")
        self.check_pip_dependencies(deps=deps, raise_err=True)
        self.tag_info = self.determine_tag_info()

        # Path
        self.src_root: Path = Path(__file__).parent.resolve()
        self._build_root: Path = Path(Path.cwd(), "build")  # CMake binary dir root
        self.install_root: Path = Path(self._build_root.parent, "build_out")  # Install dir root
        self.sdist_dir = self.install_root / "sdist"
        self.sdist_pypi_dir = self.install_root / "sdist_pypi"

        # Ops
        self.op_dirs = [] if self.release_wheels else self._selected_build_dirs()
        self.ops_torch_bound: List[str] = sorted(
            op.name for op in self.op_dirs
            if self.feature.torch_bindings and (op / "torch_extension" / "CMakeLists.txt").is_file()
        )
        self.ops_torch_unbound: List[str] = sorted(
            {op.name for op in self.op_dirs} - set(self.ops_torch_bound)
        )
        self.ops_tests_exists: List[str] = sorted(
            op.name for op in self.op_dirs if (op / "tests").is_dir()
        )
        self.ops_tests_absent: List[str] = sorted(
            {op.name for op in self.op_dirs} - set(self.ops_tests_exists)
        )

    def __str__(self) -> str:
        """Return string representation of build control parameters

        :return: Formatted build control parameter string
        :rtype: str
        """
        py3_ver = sys.version_info
        desc = ""
        desc += "\nEnviron"
        desc += f"\n    Python3                 : {sys.executable} ({py3_ver.major}.{py3_ver.minor}.{py3_ver.micro})"
        desc += "\nPath"
        desc += f"\n    Source  Dir             : {self.src_root}"
        desc += f"\n    Build   Root Dir        : {self._build_root}"
        desc += f"\n    Install Dir             : {self.install_root}"
        desc += f"\n    3rd     Dir             : {self.third_party_path}"
        desc += "\nFlag"
        desc += f"\n    Clean                   : {self.clean_flg}"
        desc += f"\n    Verbose                 : {self.verbose}"
        desc += f"\n    Jobs                    : {self.jobs}"
        desc += "\nOthers"
        desc += f"\n    Timeout                 : {self.origin_timeout}"
        desc += f"\n    TorchBoundOps           : {', '.join(self.ops_torch_bound) or '(none)'}"
        desc += f"\n    PyPISdistWheels         : {len(self.release_wheels) or '(none)'}"
        desc += f"{self.feature}"
        desc += f"{self.build}"
        desc += f"{self.tests}"
        desc += "\n"
        return desc

    @staticmethod
    def which_cmake() -> Optional[Path]:
        """Find system-level CMake executable path

        Excludes interference from the cmake pip package (whose cmake entry is a
        Python script, not an ELF binary): walks PATH directories one by one and
        returns the first cmake whose first 4 bytes are the ELF magic.

        :return: Absolute path to system-level cmake executable, returns None if not found
        :rtype: Optional[Path]
        """
        path_dir_lst = [d.strip() for d in os.environ.get("PATH", "").split(os.pathsep) if d.strip()]
        valid_path_lst = []
        for path_dir in path_dir_lst:
            if path_dir in valid_path_lst:  # deduplicate PATH entries
                continue
            valid_path_lst.append(path_dir)
            # Limit shutil.which to the current single directory
            cmake_str = shutil.which("cmake", path=path_dir)
            if not cmake_str:
                continue
            cmake_file = Path(cmake_str).resolve()
            if not cmake_file.exists() or not cmake_file.is_file():
                continue
            if cmake_file.stat().st_size <= 4:
                continue
            with open(cmake_file, "rb") as fh:
                if fh.read(4) != b"\x7fELF":  # ELF magic check excludes pip cmake script entries
                    continue
            return cmake_file
        return None

    @staticmethod
    def determine_tag_info() -> str:
        # Used to unify the build timestamp for run and whl
        timestamp = ""
        tag_info: str = os.environ.get('tagInfo') or ""
        if tag_info:
            parts = tag_info.split('_')
            if len(parts) >= 4:
                timestamp = '_'.join(parts[-3:-1])
        if not timestamp:
            # tagInfo format must be prefix_date_time_suffix (at least 4 segments), consistent with
            # generate_version_info.py in cmake common repo and setup.py, both using split('_')[-3:-1]
            # to extract date_time. If the external environment variable content does not match,
            # regenerate it.
            timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S%f')[:-3]
            tag_info = f"pypto_{timestamp}_build"
        return tag_info

    @staticmethod
    def reg_args(parser):
        parser.add_argument(
            "--wheel-url",
            dest="whl_url",
            action="append",
            default=[],
            metavar="URL",
            help="build a lightweight PyPI sdist from published HTTPS wheel URLs. Repeat for each wheel. "
                 "The wheels determine the target SoCs.",
        )
        parser.add_argument(
            "-c",
            "--clean",
            action="store_true",
            default=False,
            help="clean, clean Build-Tree and Install-Tree before build.",
        )
        parser.add_argument(
            "--timeout",
            nargs="?",
            type=int,
            default=None,
            help="Total timeout.",
        )
        parser.add_argument(
            "-j",
            "--jobs",
            nargs="?",
            type=int,
            default=None,
            help="build parallelism, default is cpu count.",
        )
        parser.add_argument(
            "--cann-3rd-lib-path",
            "--third-party-path",
            nargs="?",
            type=str,
            default="",
            dest="cann_3rd_lib_path",
            help="Specify 3rd libraries cache path (cann-cmake / makeself); "
            "default: <repo>/third_party/",
        )
        parser.add_argument(
            "--verbose",
            action="store_true",
            default=False,
            help="verbose, enable verbose output.",
        )

    @staticmethod
    def _find_artifact(directory: Path, pattern: str) -> Path:
        """Return the sole matching artifact in the output directory.

        build_ci writes directly into build_out/, so the output directories are
        expected to be clean for the current run (CI removes them before
        invoking build_ci). Extra matches are reported rather than guessed.
        """
        files = list(directory.glob(pattern))
        if len(files) != 1:
            raise RuntimeError(f"expected one artifact matching {pattern!r} under {directory}, found {len(files)}")
        return files[0]

    @staticmethod
    def _prepend_env(name: str, value: str) -> str:
        """Prepend a path to an existing environment variable value."""
        old = os.environ.get(name, "")
        return f"{value}:{old}" if old else value

    @staticmethod
    def _check_wheel_soc(wheel: Path, soc: str) -> None:
        """Validate the SoC recorded by the wheel's native build."""
        metadata_path = "pypto_gym/_opp/vendors/pypto_gym/build_info.json"
        try:
            with zipfile.ZipFile(wheel) as archive:
                info = json.loads(archive.read(metadata_path))
        except (zipfile.BadZipFile, KeyError, OSError, ValueError) as error:
            raise RuntimeError(f"{wheel}: cannot read SoC metadata: {error}") from error
        actual_soc = info.get("soc_version") if isinstance(info, dict) else None
        if actual_soc != soc:
            raise RuntimeError(f"{wheel}: wheel SoC {actual_soc!r} does not match {soc!r}")

    @classmethod
    def main(cls):
        """Main entry point with exception handling and duration statistics"""
        ts = datetime.now(tz=timezone.utc)
        try:
            cls._main()
        except KeyboardInterrupt as e:
            logging.error("Operation cancelled by user")
            raise e
        except subprocess.TimeoutExpired as e:
            logging.error("Operation timeout, %s", e)
            raise e
        # Calculate total duration
        duration = int((datetime.now(tz=timezone.utc) - ts).seconds)
        logging.info("Build[CI] Finish, Duration %s secs.", duration)

    @classmethod
    def check_pip_dependencies(cls, deps: Dict[str, str], raise_err: bool = False, log_err: bool = True) -> bool:
        """Check whether pip packages meet the version requirements

        :param deps: Package dependencies, e.g. {"build": ">=1.0.3"}
        :param raise_err: Raise RuntimeError when check fails
        :param log_err: Log error details when check fails
        :return: True if all dependencies are satisfied
        :rtype: bool
        """
        info_lst = []
        for pkg, ver in deps.items():
            info = cls._check_pip_pkg(pkg=pkg, ver=ver)
            info_lst.extend(info)
        if info_lst:
            if log_err:
                logging.error("%s", info_lst)
                install_cmd = " ".join([f"{pkg}{deps[pkg]}" for pkg in deps])
                logging.error("Please install the missing dependencies first [%s]", install_cmd)
            if raise_err:
                raise RuntimeError("\n".join(info_lst))
            return False
        return True

    @classmethod
    def _check_pip_pkg(cls, pkg: str, ver: str) -> List[str]:
        """Check whether a single pip package satisfies the version requirement

        :param pkg: Package name
        :param ver: Version requirement string, e.g. ">=1.0.3"
        :return: Empty list when satisfied, otherwise a list of problem descriptions
        :rtype: List[str]
        """
        info_lst = []
        requirement_str = f"{pkg}{ver}"
        try:
            req = requirements.Requirement(requirement_str)
            try:
                installed_version = metadata.version(pkg)
                if ver and not req.specifier.contains(installed_version, prereleases=True):
                    info_lst.append(f"{pkg}: version {installed_version} not satisfy {ver}")
            except metadata.PackageNotFoundError:
                info_lst.append(f"package {pkg} has not been installed")
        except Exception as e:
            info_lst.append(f"package {pkg} check fail {e}")
        return info_lst

    @classmethod
    def _main(cls):
        """Main processing flow"""
        parser = argparse.ArgumentParser(description="PyPTO-GYM Build Ctrl.", epilog="Best Regards!")
        # Register arguments
        FeatureParam.reg_args(parser=parser)
        BuildParam.reg_args(parser=parser)
        TestParam.reg_args(parser=parser)
        BuildCtrl.reg_args(parser=parser)

        # Parse arguments
        args = parser.parse_args()
        ctrl = BuildCtrl(args=args)
        if ctrl.verbose:
            logging.getLogger().setLevel(logging.DEBUG)

        # Process flow
        logging.info("%s", ctrl)
        if ctrl.release_wheels:
            ctrl.build_sdist_pypi()
        elif ctrl.tests.stest_pkg:
            ctrl.tests_prebuilt_run()
        else:
            ctrl.tests_validate()
            ctrl.clean()
            pkgs = ctrl.build_packages()
            ctrl.tests_package(pkgs)

    def get_cfg_cmd(self, soc: str) -> str:
        cmake_options = (
            self.feature.get_cfg_cmd() + self.build.get_cfg_cmd()
            + self.tests.get_cfg_cmd(bool(self.ops_torch_unbound))
            + f" -DASCEND_COMPUTE_UNIT={soc}"
            + f" -DPython3_EXECUTABLE={shlex.quote(sys.executable)}"
        )
        if self.third_party_path:
            cmake_options += f" -DCANN_3RD_LIB_PATH={shlex.quote(str(self.third_party_path))}"
        return cmake_options

    def clean(self):
        """Clean build intermediate results.

        Output artifacts are reset by build_packages() on every invocation.
        """
        if not self.clean_flg:
            return
        if self._build_root.exists():
            logging.info("Clean Build-Root-Tree(%s)", self._build_root)
            shutil.rmtree(self._build_root)

    def build_packages(self) -> List[Tuple[str, Path, Optional[Path]]]:
        pkgs: List[Tuple[str, Path, Optional[Path]]] = []
        self._clean_build_out()
        self.build_sdist()
        for soc in self.feature.soc_list:
            whl = self.build_bdist(soc)
            run = (self.build_cpack(soc, whl) if self.feature.package_type != "none" else None)
            pkgs.append((soc, whl, run))
        return pkgs

    def build_sdist(self):
        """Build one source archive per invocation, independent of SoC."""
        self.sdist_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "build", "--sdist",
                   f"--outdir={self.sdist_dir}", str(self.src_root)]
        if not self.feature.whl_isolation:
            command.append("--no-isolation")
        self._run_build_cmd(
            shlex.join(command),
            update_env={"tagInfo": self.tag_info},
            pg_desc="build-sdist",
        )
        archive = self._find_artifact(self.sdist_dir, "pypto_gym-*.tar.gz")
        logging.info("sdist package: %s", archive)

    def build_sdist_pypi(self) -> Path:
        """Build the lightweight sdist and expose its embedded manifest for release checks."""
        shutil.rmtree(self.sdist_pypi_dir, ignore_errors=True)
        self.sdist_pypi_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "build", "--sdist",
                   f"--outdir={self.sdist_pypi_dir}", str(self.src_root)]
        if not self.feature.whl_isolation:
            command.append("--no-isolation")
        self._run_build_cmd(
            shlex.join(command),
            update_env={"GYM_PYPI_WHEEL_URLS": json.dumps(self.release_wheels)},
            pg_desc="build-sdist-pypi",
        )
        archive = self._find_artifact(self.sdist_pypi_dir, "pypto_gym-*.tar.gz")
        self._run_build_cmd(
            shlex.join([sys.executable, "-m", "twine", "check", str(archive)]),
            pg_desc="twine-check",
        )
        manifest = "wheel_manifest.json"
        with tarfile.open(archive, "r:gz") as package:
            member = package.getmember(f"{archive.name.removesuffix('.tar.gz')}/{manifest}")
            if not member.isfile():
                raise RuntimeError(f"{archive}: expected a regular file for {manifest}")
            with package.extractfile(member) as stream:
                (self.sdist_pypi_dir / manifest).write_bytes(stream.read())
        return archive

    def build_bdist(self, soc: str) -> Path:
        """wheel package compilation

        setuptools drives CMake through setup.py's build_ext command. CMake
        installs the complete wheel payload directly into build_lib.
        Version carries no soc/torch segment (PyPI rejects local versions;
        bindings are JIT compiled against the runtime torch).
        The plat tag (default manylinux2014_<arch>) is forwarded to
        bdist_wheel via --config-setting for PyPI-compatible tags.
        """
        bdist_install_dir = self.install_root / "bdist" / f"{soc}"
        bdist_install_dir.mkdir(parents=True, exist_ok=True)

        cmd = shlex.join([sys.executable, "-m", "build", "--wheel",
                          f"--outdir={bdist_install_dir}", str(self.src_root)])
        cmd += " --no-isolation" if not self.feature.whl_isolation else ""
        if self.feature.whl_plat_name:
            cmd += f" --config-setting=--build-option='bdist_wheel --plat-name={self.feature.whl_plat_name}'"
        update_env = {
            "tagInfo": self.tag_info,
            "CMAKE_COMMAND": str(self.cmake),
            "CMAKE_BUILD_PARALLEL_LEVEL": str(self.jobs or os.cpu_count() or 8),
            "GYM_BUILD_BASE_DIR": str(self._build_dir(soc, self.STAGE_BUILD)),
            "GYM_CMAKE_OPTIONS": self.get_cfg_cmd(soc),
        }
        if self.verbose:
            update_env["VERBOSE"] = "1"
        self._run_build_cmd(cmd, update_env=update_env, pg_desc="build-wheel")
        return self._find_artifact(bdist_install_dir, "pypto_gym-*.whl")

    def build_cpack(self, soc: str, wheel: Path) -> Optional[Path]:
        """Wrap the completed wheel and return the .run package, if any."""
        self._check_wheel_soc(wheel, soc)
        build_dir = self._build_dir(soc, self.STAGE_CPACK)
        package_dir = self.install_root / "cpack"
        package_dir.mkdir(parents=True, exist_ok=True)
        update_env = {"tagInfo": self.tag_info}
        command = [
            str(self.cmake), "-S", str(self.src_root), "-B", str(build_dir),
            "-DENABLE_FEATURE_PACKING_WHL_INTO_RUN=ON",
            f"-DWHL_FILE_PATH={wheel}", f"-DRUN_OUTPUT_DIR={package_dir}",
            f"-DASCEND_COMPUTE_UNIT={soc}", f"-DPACKAGE_TYPE={self.feature.package_type}",
        ]
        if self.third_party_path:
            command.append(f"-DCANN_3RD_LIB_PATH={self.third_party_path}")
        self._run_build_cmd(shlex.join(command), update_env=update_env, pg_desc="configure-package")

        # cann-cmake's version target tracks files but does not depend on tagInfo.
        (build_dir / "version.pypto_gym.info").unlink(missing_ok=True)

        command = [str(self.cmake), "--build", str(build_dir), "--target", "package"]
        if self.verbose:
            command.append("--verbose")
        self._run_build_cmd(shlex.join(command), update_env=update_env, pg_desc="package")

        suffixes = {
            "run": (".run",),
            "rpm": (".rpm",),
            "deb": (".deb",),
            "all": (".deb", ".rpm", ".run"),
        }[self.feature.package_type]
        chip = soc.removeprefix("ascend")
        packages = [self._find_artifact(package_dir, f"cann-{chip}-*{suffix}") for suffix in suffixes]

        # Only run packaging emits a manifest next to the package.
        run_package = next((package for package in packages if package.suffix == ".run"), None)
        if run_package is not None:
            manifest = self._find_artifact(package_dir, "pypto_gym-*.json")
            manifest.replace(package_dir / f"{run_package.stem}.json")
        for package in packages:
            logging.info("%s package: %s", package.suffix.lstrip("."), package)
        return run_package

    def tests_validate(self) -> None:
        """Validate --stest scope before starting a build."""
        if not self.tests.enabled:
            return
        if len(self.feature.soc_list) != 1:
            raise ValueError("--stest supports exactly one SoC")
        if self.ops_tests_absent:
            raise ValueError(f"operator tests not found for {self.ops_tests_absent}")
        if self.tests.stest_mode == "torch":
            if self.ops_torch_unbound:
                raise ValueError(
                    f"Torch stest requires bindings for every selected operator. "
                    f"Missing: {', '.join(self.ops_torch_unbound)}")

    def tests_prebuilt_run(self) -> None:
        """Run system tests against the compile-stage .run package."""
        if not self.tests.enabled or self.tests.stest_mode == "jit":
            raise ValueError("--stest-pkg requires --stest in auto, torch or aclnn mode")
        self.tests_validate()
        package = self.tests.stest_pkg.resolve()
        if not package.is_file() or package.suffix != ".run":
            raise ValueError(f"--stest-pkg requires an existing .run file: {package}")
        if self.install_root in package.parents or self._build_root in package.parents:
            raise ValueError("--stest-pkg must live outside the build and build_out directories")

        soc = self.feature.soc_list[0]
        bridge_needed = self.tests.stest_mode == "aclnn" or (
            self.tests.stest_mode == "auto" and bool(self.ops_torch_unbound)
        )
        self.clean_flg = True
        self.clean()
        self._clean_build_out()
        if bridge_needed:
            bridge_build = self._build_dir(soc, self.STAGE_BUILD) / "temp.stest"
            configure = shlex.join([str(self.cmake), "-S", str(self.src_root), "-B", str(bridge_build)])
            self._run_build_cmd(configure + self.get_cfg_cmd(soc), pg_desc="configure-stest-bridges")
            self._run_build_cmd(
                shlex.join([str(self.cmake), "--build", str(bridge_build), "--target", "gym_test_bridges",
                            "--parallel", str(self.jobs or os.cpu_count() or 8)]),
                pg_desc="build-stest-bridges",
            )
        self.tests_package([(soc, package, package)])

    def tests_package(self, pkgs: List[Tuple[str, Path, Optional[Path]]]) -> None:
        """Install the selected package and run system tests for one SoC."""
        if not self.tests.enabled:
            return
        if len(pkgs) != 1:
            raise ValueError("--stest supports exactly one SoC")

        # 确定包信息，并安装包
        soc, whl, run = pkgs[0]
        op_dirs = self.op_dirs
        mode = self.tests.stest_mode
        logging.info("STest operators: %s (mode=%s)", [d.name for d in op_dirs], mode)

        if run is None:
            site_dir = self._install_whl_for_test(soc, whl)
        else:
            site_dir = self._install_run_for_test(soc, run)
        update_env = {"PYTHONPATH": self._prepend_env("PYTHONPATH", str(site_dir))}

        package = site_dir / "pypto_gym"
        if not package.is_dir():
            raise RuntimeError(f"test install did not produce package dir: {package}")
        vendor = package / "_opp" / "vendors" / "pypto_gym"
        if not vendor.is_dir():
            raise RuntimeError(f"test install did not produce vendor dir: {vendor}")

        if mode == "jit":
            self._run_pytest(op_dirs, mode="jit", soc=soc, update_env=update_env)
            return
        if mode == "aclnn":
            self._run_aclnn_pytest(op_dirs, soc, vendor, update_env)
            return

        manifest = package / "_bindings" / "operators.json"
        bound_names = set(json.loads(manifest.read_text(encoding="utf-8"))) if manifest.is_file() else set()
        unbound_ops = [op for op in op_dirs if op.name not in bound_names]
        if mode == "torch":
            if unbound_ops:
                raise RuntimeError(
                    f"Installed artifact is missing Torch bindings: {[op.name for op in unbound_ops]}")
            self._run_pytest(op_dirs, mode="torch", soc=soc, update_env=update_env)
            return

        torch_ops = [op for op in op_dirs if op.name in bound_names]
        if torch_ops:
            self._run_pytest(torch_ops, mode="torch", soc=soc, update_env=update_env)
        if unbound_ops:
            self._run_aclnn_pytest(unbound_ops, soc, vendor, update_env)

    def _clean_build_out(self) -> None:
        """Keep only this invocation's artifacts, even without -c."""
        if not self.install_root.exists():
            return
        logging.info("Clean Output-Tree(%s)", self.install_root)
        shutil.rmtree(self.install_root)

    def _build_dir(self, soc: str, stage: str) -> Path:
        """Per-SoC build stage root.

        The build stage root doubles as setuptools' build_base; setuptools then
        derives temp.<plat>-<cache>/ for the CMake binary dir and
        lib.<plat>-<cache>/ for the install prefix.

        :param soc: SoC of the current build round, e.g. ascend950
        :param stage: STAGE_BUILD for the setuptools-driven wheel build,
                      STAGE_CPACK for the .run packaging round
        :return: build/<soc>/<stage>, e.g. build/ascend950/build
        :rtype: Path
        """
        return self._build_root / soc / stage

    def _aclnn_bridge_dir(self, soc: str) -> Path:
        """Locate the ACLNN test bridges inside the CMake build tree.

        The bridges are test-only and stay under CMAKE_BINARY_DIR (setuptools'
        build_temp); the exact temp.* name is discovered instead of derived.
        """
        stage = self._build_dir(soc, self.STAGE_BUILD)
        matches = sorted(stage.glob("temp.*/tests"))
        if len(matches) != 1:
            raise RuntimeError(
                f"expected one ACLNN bridge dir under {stage}, found {len(matches)}; "
                "build with --stest-mode aclnn (ENABLE_TESTS=ON)")
        return matches[0]

    def _pytest_filter_args(self) -> List[str]:
        expr = self.tests.filter_expr
        return ["-k", expr] if expr else []

    def _check_torch_toolchain(self):
        """Fail fast when the Torch binding toolchain is missing.

        torch-mode stest JIT-compiles the bindings on first use; without this
        check every test case would fail individually with the same error.
        """
        missing = []
        if not shutil.which("ninja"):
            missing.append("ninja (pip install ninja)")
        if not (shutil.which("c++") or shutil.which("g++")):
            missing.append("g++/c++ (GCC 9.4.0+)")
        if missing:
            raise RuntimeError(
                "torch-mode stest JIT-compiles the bindings and requires: "
                + ", ".join(missing))

    def _run_aclnn_pytest(self, op_dirs: List[Path], soc: str, vendor: Path, update_env: Dict[str, str]) -> None:
        """Run ACLNN tests against the installed vendor libraries."""
        aclnn_env = {
            **update_env,
            "ASCEND_CUSTOM_OPP_PATH": self._prepend_env("ASCEND_CUSTOM_OPP_PATH", str(vendor)),
            "LD_LIBRARY_PATH": self._prepend_env("LD_LIBRARY_PATH", str(vendor / "op_api" / "lib")),
        }
        self._run_pytest(op_dirs, mode="aclnn", soc=soc, update_env=aclnn_env)

    def _run_pytest(self, op_dirs: List[Path], mode: str, soc: str,
                    update_env: Optional[Dict[str, str]]) -> None:
        """Run pytest once per operator tests directory.

        A single pytest invocation over several operators fails collection when
        their tests share module basenames (every operator ships
        ``test_static_kernel_compile.py``): pytest reports
        "imported module ... has this __file__ attribute" / import file mismatch.
        Separate processes also isolate per-operator static-kernel run packages.
        """
        for op_dir in op_dirs:
            self._run_pytest_single(op_dir, mode, soc, update_env)

    def _run_pytest_single(self, op_dir: Path, mode: str, soc: str,
                           update_env: Optional[Dict[str, str]]) -> None:
        """Run pytest in a child process with an isolated environment."""
        if mode == "torch":
            self._check_torch_toolchain()
        if mode == "jit":
            op_rel = op_dir.relative_to(self.src_root / "ops")
            if op_rel.parts[0] == "pro":
                update_env = {
                    **(update_env or {}),
                    "GYM_TEST_OP_MODULE": ".".join(("pypto_gym", "ops", *op_rel.parts)),
                }
        args = [sys.executable, "-m", "pytest", str(op_dir / "tests")]
        args += ["-c", str(self.src_root / "pytest.ini"), "--mode", mode, "-v",
                 "--durations=0", "-s", "--capture=no"]
        devices = self.tests.devices
        if len(devices) == 1:
            update_env = dict(update_env or {})
            update_env["TILE_FWK_DEVICE_ID"] = str(devices[0])
        elif devices:
            # 多卡并行: 用例经 pytest-xdist 按 worker 分片; conftest.py 的
            # pytest_configure_node 按 PYTEST_AVAILABLE_DEVICES 给每个 worker 绑卡
            # (TILE_FWK_DEVICE_ID -> torch.npu.set_device), collection 侧已有
            # duration_estimate 降序排序以均衡长尾.
            args += ["-n", str(len(devices))]
            update_env = dict(update_env or {})
            update_env["PYTEST_AVAILABLE_DEVICES"] = ",".join(str(d) for d in devices)
            logging.info("STest sharding across devices %s (xdist -n %s)", devices, len(devices))
        if mode == "aclnn":
            args += ["--aclnn-lib-dir", str(self._aclnn_bridge_dir(soc))]
        if mode in ("aclnn", "torch"):
            args += ["-m", "not jit_only"]
        args += self._pytest_filter_args()
        cmd = " ".join(shlex.quote(a) for a in args)
        logging.info("pytest(%s), Cmd: %s, Timeout: %s secs", mode, cmd, self.remain_timeout)
        _, duration = self._run_build_cmd(cmd=cmd, update_env=update_env, pg_desc=f"pytest-{mode}")
        logging.info("pytest(%s) success, %s", mode, duration)

    def _install_whl_for_test(self, soc: str, whl: Path) -> Path:
        """Install the current wheel into the isolated SoC test directory."""
        site_dir = self.install_root / "tests" / soc / "whl"
        site_dir.mkdir(parents=True, exist_ok=True)
        cmd = (f"{sys.executable} -m pip install --target {shlex.quote(str(site_dir))} "
               f"--no-deps --no-compile {shlex.quote(str(whl))}")
        logging.info("Install whl for test, Cmd: %s, Timeout: %s secs", cmd, self.remain_timeout)
        _, duration = self._run_build_cmd(cmd=cmd, pg_desc="pip-install-whl")
        logging.info("Install whl for test success, %s", duration)
        return site_dir

    def _install_run_for_test(self, soc: str, run_pkg: Path) -> Path:
        """Install the current run package into the isolated SoC test root."""
        install_path = self.install_root / "tests" / soc / "run"
        install_path.mkdir(parents=True, exist_ok=True)
        install_cmd = (f"bash {shlex.quote(str(run_pkg))} --run --pylocal --install-path="
                       f"{shlex.quote(str(install_path))}")
        logging.info("Install run for test, Cmd: %s, Timeout: %s secs", install_cmd, self.remain_timeout)
        _, duration = self._run_build_cmd(cmd=install_cmd, pg_desc="run-install")
        logging.info("Install run for test success, %s", duration)
        return install_path / "cann" / "python" / "site-packages"

    def _selected_build_dirs(self) -> List[Path]:
        """Resolve --ops into binary-buildable operator dirs (no tests required)."""
        scope = subprocess.run(
            [sys.executable, str(self.src_root / "cmake/scripts/select_run_ops.py"),
             "--source-root", str(self.src_root), "--ops", self.feature.ops, "--format", "paths"],
            capture_output=True, text=True)
        if scope.returncode:
            raise ValueError(f"Could not select operators: {scope.stderr.strip()}")
        return [self.src_root / path for path in scope.stdout.splitlines()]

    def _duration(self, started: float) -> str:
        """Calculate stage duration and update remaining timeout

        :param started: Monotonic stage start time
        :return: Duration description string
        :rtype: str
        """
        duration = time.monotonic() - started
        duration_str = f"Duration {duration:.1f} secs"
        if self.remain_timeout is not None:
            self.remain_timeout = max(self.remain_timeout - duration, 0)
            duration_str += f" Remain {self.remain_timeout:.1f} secs"
        return duration_str

    def _run_build_cmd(self, cmd: str, update_env: Optional[Dict[str, str]] = None,
                      check: bool = True, pg_desc: str = "CMake") -> Tuple[subprocess.CompletedProcess, str]:
        """Execute a specific build command

        This function is used instead of calling subprocess.run directly for the following reasons:
            1. Supports multi-stage builds, where build duration shares a common timeout configuration;
            2. In the run build scenario, the process invocation chain is:
                   build_ci.py(main process) -> process1(CMake) -> process2(CMake Generator, make/ninja)
                   -> process3(Python: codegen/opc) -> process4(compiler)
               If process1 times out, it needs to notify all child/grandchild processes to terminate

        :param cmd: Build command
        :param update_env: Environment variables (additional updates)
        :param check: Check return value
        :param pg_desc: Process Group Description
        """

        def _stop_pg(_msg: str, _p: subprocess.Popen):
            """Notify all child/grandchild processes to terminate via SIGINT signal"""
            _pgid = os.getpgid(_p.pid)
            logging.info("%s. Send terminate event to %s[%s]", _msg, pg_desc, _pgid)
            os.killpg(_pgid, signal.SIGINT)

        started = time.monotonic()
        stdout = None
        stderr = None
        env = os.environ.copy()
        env.update(update_env if update_env else {})
        with subprocess.Popen(
            shlex.split(cmd), env=env, text=True, encoding="utf-8", start_new_session=True
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=self.remain_timeout)
            except subprocess.TimeoutExpired as e:
                _stop_pg(_msg=f"Timeout({self.remain_timeout})", _p=process)
                raise e
            except KeyboardInterrupt as e:
                _stop_pg(_msg="KeyboardInterrupt", _p=process)
                raise e
            except Exception as e:
                process.kill()
                raise e
            finally:
                stdout = stdout or ""
                stderr = stderr or ""
            ret_code = process.poll()
            if check and ret_code:
                raise subprocess.CalledProcessError(ret_code, process.args, output=stdout, stderr=stderr)
        # Update remaining timeout
        duration = self._duration(started)
        return subprocess.CompletedProcess(process.args, ret_code, stdout, stderr), duration


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(filename)s:%(lineno)d - %(levelname)s: %(message)s",
                        level=logging.INFO)
    BuildCtrl.main()
