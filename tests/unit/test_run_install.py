"""Exercise the CANN run installer with pypto-compatible install semantics.

The run package follows the same layout as pypto: ``--install-path`` points at a
top-level Ascend directory, the package is installed into ``<root>/cann``, and
the wheel lives under ``<root>/cann/<arch>-linux/lib64``.
"""
import base64
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
CAN_CMAKE_SCRIPTS = ROOT / "third_party/cann-cmake/scripts/install"

_COMMON_SCRIPTS = (
    "check_version_required.awk",
    "common_func_v2.inc",
    "common_func.inc",
    "common_installer.inc",
    "common_interface.csh",
    "common_interface.fish",
    "common_interface.sh",
    "install_common_parser.sh",
    "multi_version.inc",
    "script_operator.inc",
    "version_cfg.inc",
    "version_compatiable.inc",
)
_GYM_SCRIPTS = (
    "install.sh",
    "run_pypto_gym_install.sh",
    "run_pypto_gym_uninstall.sh",
    "pypto_gym_custom_install.sh",
    "pypto_gym_custom_uninstall.sh",
    "pypto_gym_func.sh",
    "uninstall.sh",
    "help.info",
    "ver_check.sh",
    "cleanup.sh",
)


def _wheel_arch() -> str:
    machine = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)


_WHEEL_ARCH = _wheel_arch()
_WHEEL_NAME = f"pypto_gym-0.0.0-py3-none-manylinux2014_{_WHEEL_ARCH}.whl"


def make_wheel(path: Path, init_body: str = 'VALUE = "installed"\n'):
    dist_info = "pypto_gym-0.0.0.dist-info"
    files = {
        "pypto_gym/__init__.py": init_body,
        "pypto_gym/_loader/__init__.py": "# loader fixture\n",
        "pypto_gym/_bindings/operators.json": '["example_op"]\n',
    }
    metadata = "Metadata-Version: 2.1\nName: pypto-gym\nVersion: 0.0.0\n"
    wheel_meta = (
        "Wheel-Version: 1.0\nGenerator: gym-test\n"
        f"Root-Is-Purelib: false\nTag: py3-none-manylinux2014_{_WHEEL_ARCH}\n"
    )
    records = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for arc, content in list(files.items()) + [
                (f"{dist_info}/METADATA", metadata), (f"{dist_info}/WHEEL", wheel_meta)]:
            zf.writestr(arc, content)
            data = content.encode()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            records.append(f"{arc},sha256={digest},{len(data)}")
        records.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", "\n".join(records) + "\n")


def _filelist_entry(module, operation, src, dst, mod="550", in_docker="TRUE", install_type="all"):
    return ",".join([
        module, operation, src, dst, in_docker, mod,
        r"\$username:\$usergroup", install_type, "NA", "all", "N", "FALSE",
        "NA", "pypto_gym", "NA", "all",
    ])


def make_filelist(script_dir: Path):
    lines = ["module,operation,relative_path_in_pkg,relative_install_path,is_in_docker,permission,"
             "owner:group,install_type,softlink,feature,is_common_path,configurable,hash,block,"
             "pkg_inner_softlink,chip"]
    for directory, mod in (
            ("share", "750"), ("share/info", "750"),
            ("share/info/pypto_gym", "550"), ("share/info/pypto_gym/script", "550"),
            (f"{_WHEEL_ARCH}-linux", "750"), (f"{_WHEEL_ARCH}-linux/lib64", "550")):
        lines.append(_filelist_entry("pypto_gym", "mkdir", "NA", directory, mod=mod))
    wheel = f"{_WHEEL_ARCH}-linux/lib64/{_WHEEL_NAME}"
    lines.append(_filelist_entry("pypto_gym_wheel", "copy", wheel, wheel))
    lines.append(_filelist_entry("NA", "copy", "share/info/pypto_gym/scene.info",
                                 "share/info/pypto_gym/scene.info", mod="644"))
    for name in _GYM_SCRIPTS + _COMMON_SCRIPTS:
        rel = f"share/info/pypto_gym/script/{name}"
        lines.append(_filelist_entry("pypto_gym_script", "copy", rel, rel))
    version = "share/info/pypto_gym/version.info"
    lines.append(_filelist_entry("pypto_gym_script", "copy", version, version, mod="440"))
    filelist = "share/info/pypto_gym/script/filelist.csv"
    lines.append(_filelist_entry("pypto_gym_script", "copy", filelist, filelist))
    (script_dir / "filelist.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


class RunInstallTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gym_run_install_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        os.chmod(self.root, 0o755)
        self.top = self.root / "ascend"
        self.top.mkdir()
        os.chmod(self.top, 0o755)
        self.cann = self.top / "cann"
        self.payload = self.root / "payload"
        script_dir = self.payload / "share/info/pypto_gym/script"
        script_dir.mkdir(parents=True)
        for name in _GYM_SCRIPTS:
            shutil.copy2(ROOT / "scripts/package/pypto_gym/scripts" / name, script_dir / name)
        for name in _COMMON_SCRIPTS:
            shutil.copy2(CAN_CMAKE_SCRIPTS / name, script_dir / name)
        os.chmod(script_dir / "install.sh", 0o755)
        (self.payload / "share/info/pypto_gym/version.info").write_text(
            'Version=0.0.0\nversion_dir=cann\nrequired_package_pypto_version=">=9.2.1"\n')
        (self.payload / "share/info/pypto_gym/scene.info").write_text(
            f"os=linux\nos_version=\narch={_WHEEL_ARCH}\n")
        make_wheel(self.payload / f"{_WHEEL_ARCH}-linux/lib64" / _WHEEL_NAME)
        make_filelist(script_dir)
        self.script = script_dir / "install.sh"
        self.env = dict(os.environ, ASCEND_HOME_PATH=str(self.top))
        self.install_args = ("--run", "--pylocal", f"--install-path={self.top}")

    def run_installer(self, *args, success=True, cwd=None):
        result = subprocess.run(
            ["bash", str(self.script), "--fixture.run", "--" + str(self.root), *args],
            cwd=str(cwd or self.payload), env=self.env, capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    @property
    def site(self):
        return self.cann / "python/site-packages"

    @property
    def info(self):
        return self.cann / "share/info/pypto_gym"

    def test_standard_install_import_and_uninstall(self):
        self.run_installer(*self.install_args, "--quiet")
        init = self.site / "pypto_gym/__init__.py"
        self.assertTrue(init.is_file())
        self.assertEqual(len(list(self.site.glob("pypto_gym-*.dist-info"))), 1)
        self.assertTrue((self.info / "version.info").is_file())
        self.assertTrue((self.info / "scene.info").is_file())
        self.assertTrue((self.info / "script/uninstall.sh").is_file())
        result = subprocess.run(
            [sys.executable, "-c", "import pypto_gym; print(pypto_gym.VALUE)"],
            cwd=self.root, env=dict(self.env, PYTHONPATH=str(self.site)),
            check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(), "installed")
        subprocess.run(["bash", str(self.info / "script/uninstall.sh"), "--quiet"],
                       env=self.env, check=True, capture_output=True, text=True)
        self.assertFalse(init.exists())
        self.assertFalse(list(self.site.glob("pypto_gym-*.dist-info")))
        self.assertFalse(self.info.exists())

    def test_install_path_adds_version_directory(self):
        custom = self.root / "custom"
        custom.mkdir()
        os.chmod(custom, 0o755)
        self.run_installer("--run", "--pylocal", f"--install-path={custom}", "--quiet")
        self.assertTrue((custom / "cann/python/site-packages/pypto_gym/__init__.py").is_file())
        self.run_installer("--uninstall", f"--install-path={custom}", "--quiet")
        self.assertFalse((custom / "cann").exists())

    def test_check_mode_does_not_install(self):
        result = self.run_installer("--check", "--quiet")
        self.assertIn("Check version matched", result.stdout + result.stderr)
        self.assertFalse((self.site / "pypto_gym").exists())

    def test_upgrade_replaces_installed_tree(self):
        self.run_installer(*self.install_args, "--quiet")
        self.run_installer("--upgrade", "--pylocal", f"--install-path={self.top}", "--quiet")
        self.assertTrue((self.site / "pypto_gym/__init__.py").is_file())
        self.run_installer("--uninstall", f"--install-path={self.top}", "--quiet")

    def test_missing_wheel_fails(self):
        (self.payload / f"{_WHEEL_ARCH}-linux/lib64" / _WHEEL_NAME).unlink()
        result = self.run_installer(*self.install_args, "--quiet", success=False)
        self.assertIn("can not find", result.stdout + result.stderr)
        self.assertFalse((self.site / "pypto_gym").exists())

    def test_install_for_all_is_world_readable(self):
        self.run_installer(*self.install_args, "--install-for-all", "--quiet")
        mode = (self.site / "pypto_gym/__init__.py").stat().st_mode
        self.assertTrue(mode & 0o004, f"installed file is not world-readable: {oct(mode)}")
        self.run_installer("--uninstall", f"--install-path={self.top}", "--quiet")

    def test_uninstall_removes_package_but_keeps_sibling_files(self):
        self.run_installer(*self.install_args, "--quiet")
        package_foreign = self.site / "pypto_gym/foreign.txt"
        package_foreign.write_text("package-local file\n")
        sibling = self.site / "foreign.txt"
        sibling.write_text("not ours\n")
        subprocess.run(["bash", str(self.info / "script/uninstall.sh"), "--quiet"],
                       env=self.env, check=True, capture_output=True, text=True)
        self.assertFalse((self.site / "pypto_gym/__init__.py").exists())
        self.assertTrue(sibling.is_file())

    def test_cleanup_requires_install_marker(self):
        target = self.root / "cleanup_target"
        target.mkdir()
        (target / "keep.txt").write_text("keep\n")
        result = subprocess.run(
            ["bash", str(self.payload / "share/info/pypto_gym/script/cleanup.sh")],
            cwd=str(target), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(target.is_dir())

        marker = target / "share/info/pypto_gym"
        marker.mkdir(parents=True)
        result = subprocess.run(
            ["bash", str(self.payload / "share/info/pypto_gym/script/cleanup.sh")],
            cwd=str(target), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(target.exists())

    def test_version_reports_embedded_version(self):
        result = self.run_installer("--version")
        self.assertEqual(result.stdout.strip(), "0.0.0")

    def test_install_from_foreign_cwd_does_not_chmod_caller(self):
        """copy_all chmods the payload root, not whatever directory invoked install.sh."""
        decoy = self.root / "decoy"
        decoy.mkdir()
        os.chmod(decoy, 0o755)
        keep = decoy / "keep.txt"
        keep.write_text("keep\n")
        os.chmod(keep, 0o600)
        tool = decoy / "tool.py"
        tool.write_text("print(1)\n")
        os.chmod(tool, 0o644)

        self.run_installer(*self.install_args, "--quiet", cwd=decoy)

        self.assertEqual(keep.stat().st_mode & 0o777, 0o600)
        self.assertEqual(tool.stat().st_mode & 0o777, 0o644)
        self.assertTrue((self.site / "pypto_gym/__init__.py").is_file())
        self.run_installer("--uninstall", f"--install-path={self.top}", "--quiet")


if __name__ == "__main__":
    unittest.main()
