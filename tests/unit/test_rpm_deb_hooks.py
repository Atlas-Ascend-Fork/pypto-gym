"""RPM/DEB hooks follow the pypto CANN layout without invoking pip for real."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HOOK_DIR = ROOT / "scripts/package/pypto_gym/rpm_deb"


class RpmDebHookTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gym_rpm_deb_hook_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cann = self.root / "cann-9.3.0"
        self.lib = self.cann / "x86_64-linux/lib64"
        self.info = self.cann / "share/info/pypto_gym"
        self.db = self.cann / "var/ascend_package_db.info"
        self.lib.mkdir(parents=True)
        (self.info / "script").mkdir(parents=True)
        (self.cann / "var").mkdir()
        self.wheel = self.lib / "pypto_gym-0.0.0-py3-none-manylinux2014_x86_64.whl"
        self.wheel.write_text("wheel")
        (self.info / "script/install.sh").write_text("#!/bin/bash\n")
        self.db.write_text("")

        # Replace python3 with a stub: the hooks only need pip to succeed.
        self.bin = self.root / "bin"
        self.bin.mkdir()
        stub = self.bin / "python3"
        stub.write_text("#!/bin/bash\nexit 0\n")
        stub.chmod(0o755)
        self.env = dict(os.environ, INSTALL_PATH=str(self.cann), DB_FILE=str(self.db),
                        PKG_ARCH_NAME="x86_64", PATH=f"{self.bin}:{os.environ['PATH']}")

    def run_hook(self, name):
        subprocess.run(["bash", str(HOOK_DIR / name)], env=self.env, check=True,
                       capture_output=True, text=True)

    def test_postinst_installs_wheel_and_writes_pypto_metadata(self):
        self.run_hook("custom_postinst.sh")

        self.assertEqual(self.wheel.stat().st_mode & 0o777, 0o444)
        install_info = (self.info / "ascend_install.info").read_text()
        self.assertIn(f"PyPTO_GYM_Install_Path_Param={self.cann.parent}", install_info)
        self.assertIn("PyPTO_GYM_Install_Type=full", install_info)
        self.assertIn("PyptoGymSo|pypto_gym", self.db.read_text())
        self.assertIn("pypto_gym|pypto_gym", self.db.read_text())

    def test_prerm_removes_metadata_and_database_records(self):
        (self.info / "ascend_install.info").write_text("PyPTO_GYM_Install_Type=full\n")
        (self.cann / "cann_uninstall.sh").write_text("#!/bin/bash\n")
        self.db.write_text("PyptoGymSo|pypto_gym\npypto_gym|pypto_gym\n")

        self.run_hook("custom_prerm.sh")

        self.assertFalse((self.info / "ascend_install.info").exists())
        self.assertFalse((self.cann / "cann_uninstall.sh").exists())
        self.assertEqual(self.db.read_text(), "")


if __name__ == "__main__":
    unittest.main()
