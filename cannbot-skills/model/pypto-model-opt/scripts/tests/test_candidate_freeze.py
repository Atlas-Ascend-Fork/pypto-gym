# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contract tests for candidate implementation freezing.

The FULL candidate-owned file set is snapshotted BEFORE benchmarking and
verified after the A/B, before promotion and before every later command;
modified/added/deleted/renamed files refuse promotion and execution.
"""

import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

from _support import SCRIPTS_DIR, run_cli
from _lib import SkillError
from _lib import campaign as campaign_lib
from _lib import enable as enable_lib
from _lib import benchmark as benchmark_lib

ENABLE_WITH_KERNEL = '''\
from . import kernel_impl

_calls = [0]


def enable(model):
    orig = model.forward

    def counted(*args, **kwargs):
        _calls[0] += 1
        kernel_impl.touch()
        return orig(*args, **kwargs)

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''

KERNEL_V1 = "def touch():\n    return 1\n"
KERNEL_V2 = "def touch():\n    return 2\n"

ENABLE_ONLY = '''\
_calls = [0]


def enable(model):
    orig = model.forward

    def counted(*args, **kwargs):
        _calls[0] += 1
        return orig(*args, **kwargs)

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''

ENABLE_ISOLATION = '''\
from . import kernel_impl

import isolation_log

_calls = [0]


def enable(model):
    orig = model.forward

    def counted(*args, **kwargs):
        _calls[0] += 1
        isolation_log.calls.append(kernel_impl.touch())
        return orig(*args, **kwargs)

    model.forward = counted


enable.__call_counter__ = lambda: _calls[0]
'''

KERNEL_A = 'MARKER = "c1"\n\n\ndef touch():\n    return MARKER\n'
KERNEL_B = 'MARKER = "c2"\n\n\ndef touch():\n    return MARKER\n'

# same-length OLD/NEW pairs: the stale-pyc window needs an unchanged (mtime, size) pair
ENABLE_PYNC_V1 = '''\
from . import kernel_impl


def enable(model):
    model.wired = "A"
    model.helper_value = kernel_impl.touch()


enable.__call_counter__ = lambda: 0
'''

ENABLE_PYNC_V2 = ENABLE_PYNC_V1.replace('"A"', '"B"')

ENABLE_NESTED = '''\
from .kernel import sub


def enable(model):
    model.sub_value = sub.touch()


enable.__call_counter__ = lambda: 0
'''


class _CandidateDir:
    """A candidate directory with enable.py + kernel_impl.py (+ optional
    non-python artifacts a kernel implementation may load).
    """

    def __init__(self, root, enable=ENABLE_WITH_KERNEL, kernel=KERNEL_V1,
                 extra=None):
        self.dir = os.path.join(root, "c1")
        os.makedirs(self.dir, exist_ok=True)
        self.enable_path = os.path.join(self.dir, "enable.py")
        self.kernel_path = os.path.join(self.dir, "kernel_impl.py")
        with open(self.enable_path, "w") as f:
            f.write(enable)
        with open(self.kernel_path, "w") as f:
            f.write(kernel)
        for rel, text in (extra or {}).items():
            p = os.path.join(self.dir, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(text)

    def snapshot(self):
        return enable_lib.save_implementation_snapshot(self.dir,
                                                       self.enable_path)

    def verify(self):
        return enable_lib.verify_implementation_snapshot(self.dir)


def _toy_campaign(wd):
    """A pinned toy campaign at `wd` (repo_enable + frozen execution record) — the shared fixture of the
    CLI-level tests."""
    os.makedirs(wd, exist_ok=True)
    c = campaign_lib.create(wd, "toy", campaign_lib.BaselineSpec(
        adapter=str(SCRIPTS_DIR / "adapters" / "hf_causal_lm.py"),
        adapter_args=["--model-dir", "m"],
        repo_enable="repo_enable.json",
        default_path={"execution_mode": "eager"}, atol=1e-2, rtol=1e-2))
    with open(os.path.join(wd, "repo_enable.json"), "w") as f:
        json.dump({"sys_path": [], "enable": []}, f)
    ex = c["original_baseline"]["execution"]
    ex["pinned"] = True
    ex.update({"mode": "eager", "cache": "DynamicCache",
               "cache_request": None, "steps": 2, "warmup": 1,
               "emit_tokens": 1, "dtype": "torch.float32",
               "device_set": ["cpu"], "prompt_len": 16})
    campaign_lib.save(wd, c)
    return c


def _stage_candidate(wd, cid, depends_on=None):
    """A new candidate with a full frozen implementation (enable +
    kernel_impl) in the toy campaign at `wd`.
    """
    c = campaign_lib.load(wd)
    campaign_lib.new_candidate(c, "EXTEND_REGION", f"decode/{cid}",
                               depends_on=depends_on)
    cand_dir = os.path.join(wd, "candidates", cid)
    os.makedirs(cand_dir, exist_ok=True)
    for name, text in (("enable.py", ENABLE_WITH_KERNEL),
                       ("kernel_impl.py", KERNEL_V1)):
        with open(os.path.join(cand_dir, name), "w") as f:
            f.write(text)
    campaign_lib.get_candidate(c, cid)["enable"] = \
        os.path.join("candidates", cid, "enable.py")
    enable_lib.save_implementation_snapshot(
        cand_dir, os.path.join(cand_dir, "enable.py"))
    campaign_lib.save(wd, c)
    return c


def _align_to_second():
    """Sleep past the next second boundary (+50ms): write -> load (caches .pyc) -> rewrite then shares
    ONE mtime second — the deterministic stale-pyc window (no timestamp forging).
    """
    now = time.time()
    time.sleep((int(now) + 1) - now + 0.05)


def _pyc_exists(pyc_dir, stem):
    """A cached .pyc for `stem` exists — the stale window is armed."""
    return os.path.isdir(pyc_dir) and any(
        n.startswith(stem + ".") and n.endswith(".pyc")
        for n in os.listdir(pyc_dir))


class TestSnapshotBasics(unittest.TestCase):
    """A deterministic manifest + hashes of the candidate files;
    generated evidence never belongs to it.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="freeze_basic_")
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.cand = _CandidateDir(self.root)

    def test_snapshot_covers_enable_and_kernel(self):
        snap = self.cand.snapshot()
        paths = [e["path"] for e in snap["files"]]
        self.assertEqual(paths, ["enable.py", "kernel_impl.py"])
        for e in snap["files"]:
            self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(snap["manifest_sha"], r"^[0-9a-f]{16}$")

    def test_deterministic(self):
        s1 = self.cand.snapshot()
        s2 = self.cand.snapshot()
        self.assertEqual(s1, s2)

    def test_generated_evidence_excluded(self):
        self.cand.snapshot()
        os.makedirs(os.path.join(self.cand.dir, "ab"), exist_ok=True)
        with open(os.path.join(self.cand.dir, "ab", "baseline_0_0.json"),
                  "w") as f:
            f.write("{}")
        with open(os.path.join(self.cand.dir, "validation.json"), "w") as f:
            f.write("{}")
        os.makedirs(os.path.join(self.cand.dir, "__pycache__"), exist_ok=True)
        with open(os.path.join(self.cand.dir, "__pycache__",
                               "kernel_impl.cpython-311.pyc"),
                  "w") as f:
            f.write("junk")
        # correctness-cell output (run_comparison writes these next to the
        # reports): saved logits + cell reports
        for name in ("validate_base.json", "validate_base.prefill_logits.pt",
                     "validate_base.decode_logits.pt",
                     "validate_cand.json", "validate_cand.prefill_logits.pt"):
            with open(os.path.join(self.cand.dir, name), "w") as f:
                f.write("{}")
        os.makedirs(os.path.join(self.cand.dir, "path_validity"),
                    exist_ok=True)
        with open(os.path.join(self.cand.dir, "path_validity.json"),
                  "w") as f:
            f.write("{}")
        ok, issues = self.cand.verify()
        self.assertTrue(ok, issues)


class TestNonPythonArtifacts(unittest.TestCase):
    """Artifacts are not only .py (config/binary/shared object): ALL
    candidate-owned files freeze; tampering with any is detected.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="freeze_artifacts_")
        self.addCleanup(tmp.cleanup)
        self.cand = _CandidateDir(
            tmp.name,
            extra={"kernel_config.json": '{"tile": 128}\n',
                   "data/weights.bin": "\x00\x01\x02\x03",
                   "kernel/__init__.py": "",
                   "kernel/sub.py": "X = 1\n"})
        self.cand.snapshot()

    def test_artifacts_in_snapshot(self):
        snap = enable_lib.build_implementation_snapshot(
            self.cand.dir, self.cand.enable_path)
        paths = [e["path"] for e in snap["files"]]
        self.assertEqual(paths, ["data/weights.bin", "enable.py",
                                 "kernel/__init__.py", "kernel/sub.py",
                                 "kernel_config.json", "kernel_impl.py"])

    def test_config_change_detected(self):
        with open(os.path.join(self.cand.dir, "kernel_config.json"),
                  "w") as f:
            f.write('{"tile": 256}\n')
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("modified: kernel_config.json", issues)

    def test_binary_change_detected(self):
        with open(os.path.join(self.cand.dir, "data", "weights.bin"),
                  "wb") as f:
            f.write(b"\xff\xff")
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("modified: data/weights.bin", issues)

    def test_nested_py_added_detected(self):
        with open(os.path.join(self.cand.dir, "kernel", "new.py"),
                  "w") as f:
            f.write("Y = 2\n")
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("added: kernel/new.py", issues)


class TestSnapshotMismatchDetection(unittest.TestCase):
    """Modified/added/deleted/renamed files are detected; unchanged passes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="freeze_mismatch_")
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.cand = _CandidateDir(self.root)
        self.cand.snapshot()

    def test_unchanged_passes(self):
        ok, issues = self.cand.verify()
        self.assertTrue(ok, issues)

    def test_kernel_change_detected(self):
        with open(self.cand.kernel_path, "w") as f:
            f.write(KERNEL_V2)
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("modified: kernel_impl.py", issues)

    def test_enable_change_detected(self):
        with open(self.cand.enable_path, "w") as f:
            f.write(ENABLE_ONLY)
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("modified: enable.py", issues)

    def test_added_file_detected(self):
        with open(os.path.join(self.cand.dir, "helper.py"), "w") as f:
            f.write("X = 1\n")
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("added: helper.py", issues)

    def test_deleted_file_detected(self):
        os.remove(self.cand.kernel_path)
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("deleted: kernel_impl.py", issues)

    def test_renamed_file_detected(self):
        os.rename(self.cand.kernel_path,
                  os.path.join(self.cand.dir, "kernel_impl2.py"))
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("deleted: kernel_impl.py", issues)
        self.assertIn("added: kernel_impl2.py", issues)

    def test_missing_snapshot_is_failure(self):
        os.remove(os.path.join(self.cand.dir,
                               enable_lib.SNAPSHOT_FILENAME))
        ok, issues = self.cand.verify()
        self.assertFalse(ok)
        self.assertIn("snapshot missing", " ".join(issues))

    def test_promote_gate_rejects_modified_kernel(self):
        """cmd_promote refuses a candidate whose kernel_impl.py changed after benchmarking (the enable_sha
        alone would have passed).
        """
        self._campaign_with_measured_candidate()
        with open(os.path.join(self.wd, "candidates", "c1",
                               "kernel_impl.py"), "w") as f:
            f.write(KERNEL_V2)          # post-benchmark tampering
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c1"))
        self.assertIn("modified: kernel_impl.py", str(cm.exception))

    def test_promote_gate_accepts_unchanged(self):
        self._campaign_with_measured_candidate()
        run_cli.cmd_promote(_Args(work_dir=self.wd, id="c1"))
        cand = campaign_lib.get_candidate(campaign_lib.load(self.wd), "c1")
        self.assertEqual(cand["status"], "PROMOTED")

    def test_stage_enable_persists_invalidation_before_snapshot_rewrite(self):
        """An interrupted re-measure leaves no promotable stale PROVEN evidence: the invalidation reaches
        campaign.json BEFORE the snapshot rebuild.
        """
        self._campaign_with_measured_candidate()
        c = campaign_lib.load(self.wd)
        cand = campaign_lib.get_candidate(c, "c1")
        with mock.patch.object(
                enable_lib, "save_implementation_snapshot",
                side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_cli.stage_enable(
                    _Args(work_dir=self.wd, id="c1", enable=None), self.wd,
                    c, cand)
        stale = campaign_lib.get_candidate(campaign_lib.load(self.wd), "c1")
        self.assertIsNone(stale["measurement"])
        self.assertNotIn("enable_sha", stale)
        self.assertNotIn("impl_manifest_sha", stale)
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c1"))
        self.assertIn("no completed measurement", str(cm.exception))

    def test_promote_refuses_unbound_or_mismatched_manifest(self):
        """Promotion requires the result bound to the exact measured manifest — a missing or mismatched
        impl_manifest_sha refuses.
        """
        self._campaign_with_measured_candidate()
        cand_dir = os.path.join(self.wd, "candidates", "c1")
        with open(os.path.join(cand_dir, "kernel_impl.py"), "w") as f:
            f.write(KERNEL_V2)
        # rebuild the frozen snapshot WITHOUT updating the campaign record
        # (frozen == disk, so _assert_candidate_snapshot passes)
        enable_lib.save_implementation_snapshot(
            cand_dir, os.path.join(cand_dir, "enable.py"))
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c1"))
        self.assertIn("not bound to the current implementation snapshot",
                      str(cm.exception))
        c = campaign_lib.load(self.wd)
        del campaign_lib.get_candidate(c, "c1")["impl_manifest_sha"]
        campaign_lib.save(self.wd, c)
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c1"))
        self.assertIn("not bound to the current implementation snapshot",
                      str(cm.exception))

    def test_measure_gate_blocks_new_candidate_while_open_is_stale(self):
        """While an OPEN candidate's implementation is stale, measuring a DIFFERENT candidate is refused."""
        self._campaign_with_measured_candidate()
        with open(os.path.join(self.wd, "candidates", "c1",
                               "kernel_impl.py"), "w") as f:
            f.write(KERNEL_V2)
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_measure(_Args(work_dir=self.wd, id=None,
                                       cls="EXTEND_REGION",
                                       target="decode/G1"))
        self.assertIn("implementation snapshot mismatch", str(cm.exception))

    def test_remeasure_modified_candidate_rebuilds_and_invalidates(self):
        """Re-measure of a modified candidate rebuilds the snapshot, discards the stale PROVEN evidence
        and produces fresh evidence.
        """
        self._campaign_with_measured_candidate()
        cand_dir = os.path.join(self.wd, "candidates", "c1")
        with open(os.path.join(cand_dir, "kernel_impl.py"), "w") as f:
            f.write(KERNEL_V2)          # post-benchmark modification
        ran = []
        with mock.patch.object(run_cli, "_run_validation",
                               side_effect=lambda *a, **k: (
                                   ran.append("validate"),
                                   {"kind": "VALID", "valid": True,
                                    "observed": {}})[1]), \
             mock.patch.object(run_cli, "_pin_or_drift"), \
             mock.patch.object(benchmark_lib, "run_ab",
                               side_effect=lambda *a, **k: (
                                   ran.append("ab"),
                                   {"verdict": "PROVEN", "gain_pct": 20.0,
                                    "noise_pct": 1.0})[1]):
            with self.assertRaises(run_cli.CliExit) as cm:
                run_cli.cmd_measure(_Args(work_dir=self.wd, id="c1"))
            self.assertEqual(cm.exception.code, 0)      # PROVEN exit
        self.assertEqual(ran, ["validate", "ab"])
        # snapshot rebuilt over the NEW implementation; integrity holds
        ok, issues = enable_lib.verify_implementation_snapshot(cand_dir)
        self.assertTrue(ok, issues)
        with open(os.path.join(cand_dir, "kernel_impl.py")) as f:
            self.assertEqual(f.read(), KERNEL_V2)
        # stale evidence replaced by the fresh run
        c = campaign_lib.load(self.wd)
        cand = campaign_lib.get_candidate(c, "c1")
        self.assertEqual(cand["measurement"]["verdict"], "PROVEN")
        self.assertEqual(cand["enable_sha"],
                         campaign_lib.file_sha(os.path.join(cand_dir,
                                                            "enable.py")))
        # the fresh result is BOUND to the rebuilt implementation manifest
        self.assertEqual(cand["impl_manifest_sha"],
                         enable_lib.frozen_manifest_sha(cand_dir))
        # and the refreshed candidate now promotes cleanly
        run_cli.cmd_promote(_Args(work_dir=self.wd, id="c1"))
        self.assertEqual(campaign_lib.get_candidate(
            campaign_lib.load(self.wd), "c1")["status"], "PROMOTED")

    def test_post_benchmark_integrity_checked_in_cmd_measure(self):
        """cmd_measure verifies the snapshot AFTER the A/B too — a change during benchmarking invalidates
        the measurement.
        """
        wd = self._setup_campaign()
        c = campaign_lib.load(wd)
        cand = campaign_lib.new_candidate(c, "EXTEND_REGION", "decode/G0")
        campaign_lib.save(wd, c)
        cand_dir = os.path.join(wd, "candidates", cand["id"])
        os.makedirs(cand_dir, exist_ok=True)
        run_cli.stage_enable(_Args(work_dir=wd, id=cand["id"], cls=None,
                                    target=None,
                                    enable=self.cand.enable_path,
                                    depends_on=None), wd, c, cand)
        # NOTE: stage_enable copies ONLY enable.py into the candidate dir;
        # the full implementation (kernel_impl.py) is the source tree next
        # to it — simulate by copying it in as part of the frozen set
        with open(self.cand.kernel_path) as f:
            kernel = f.read()
        kernel_dst = os.path.join(cand_dir, "kernel_impl.py")
        with open(kernel_dst, "w") as f:
            f.write(kernel)
        enable_lib.save_implementation_snapshot(cand_dir,
                                                os.path.join(cand_dir,
                                                             "enable.py"))

        def tamper_then_return(*a, **k):
            with open(kernel_dst, "w") as f:
                f.write(KERNEL_V2)
            return {"verdict": "PROVEN", "gain_pct": 10.0, "noise_pct": 1.0}
        with mock.patch.object(run_cli, "_run_validation",
                               return_value={"kind": "VALID", "valid": True,
                                             "observed": {}}), \
             mock.patch.object(run_cli, "_pin_or_drift"), \
             mock.patch.object(benchmark_lib, "run_ab",
                               side_effect=tamper_then_return):
            with self.assertRaises(run_cli.CliExit) as cm:
                run_cli.cmd_measure(_Args(work_dir=wd, id=cand["id"],
                                          cls=None, target=None, enable=None,
                                          depends_on=None))
        self.assertIn("implementation snapshot mismatch", str(cm.exception))

    # ---------------------------------------------------------- fixtures
    def _setup_campaign(self):
        self.wd = os.path.join(self.root, "work")
        _toy_campaign(self.wd)
        return self.wd

    def _campaign_with_measured_candidate(self):
        wd = self._setup_campaign()
        c = campaign_lib.load(wd)
        cand = campaign_lib.new_candidate(c, "EXTEND_REGION", "decode/G0")
        cand_dir = os.path.join(wd, "candidates", cand["id"])
        os.makedirs(cand_dir, exist_ok=True)
        # the candidate dir IS a full implementation (enable+kernel)
        for name in ("enable.py", "kernel_impl.py"):
            with open(os.path.join(self.cand.dir, name)) as f:
                text = f.read()
            with open(os.path.join(cand_dir, name), "w") as f:
                f.write(text)
        cand["enable"] = os.path.join("candidates", cand["id"], "enable.py")
        enable_lib.save_implementation_snapshot(cand_dir,
                                                os.path.join(cand_dir,
                                                             "enable.py"))
        cand["enable_sha"] = campaign_lib.file_sha(
            os.path.join(cand_dir, "enable.py"))
        cand["baseline_revision"] = campaign_lib.baseline_revision(c)
        cand["impl_manifest_sha"] = enable_lib.frozen_manifest_sha(cand_dir)
        cand["measurement"] = {"verdict": "PROVEN", "gain_pct": 10.0}
        campaign_lib.save(wd, c)
        return c


class TestReplacementSetBinding(unittest.TestCase):
    """A declared replacement set remaps the A/B's candidate side to the
    install configuration; promote accepts exactly that set (fail-closed
    for legacy unbound records).
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="replacement_")
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.wd = os.path.join(self.root, "work")
        _toy_campaign(self.wd)

    def test_measure_supersedes_binds_replacement_plan(self):
        """The declared set remaps the candidate side to the install
        configuration; paths + per-side fingerprints (dict) forward; the
        result is bound to the set.
        """
        self._candidate_with_impl("c1")
        self._promoted("c1")
        self._candidate_with_impl("c2")
        self._candidate_with_impl("c3")
        self._promoted("c3")
        plans, seen = [], {}
        self._mocked_measure(plans, seen, supersedes=["c1"])
        c1_e = os.path.join(self.wd, "candidates", "c1", "enable.py")
        c3_e = os.path.join(self.wd, "candidates", "c3", "enable.py")
        c2_e = os.path.join(self.wd, "candidates", "c2", "enable.py")
        # plans: (base, cand, eager) from validation + (base, cand) from
        # the A/B call — the A/B pair is what the benchmark consumes
        base_plan, cand_plan = plans[3], plans[4]
        self.assertEqual(base_plan.enables, (c1_e, c3_e))
        self.assertEqual(cand_plan.enables, (c3_e,))     # c1 subtracted
        self.assertEqual(cand_plan.proof_enables, (c2_e,))
        # the benchmark layer receives the declared enable PATHS and the
        # per-side validated fingerprints (dict form)
        self.assertEqual(seen["val_declared"], (c1_e,))
        self.assertEqual(seen["ab_declared"], (c1_e,))
        self.assertEqual(seen["exp_fp"], {"baseline": "fpBase",
                                          "candidate": "fpCand"})
        # the result is bound to the declared replacement set
        c = campaign_lib.load(self.wd)
        cand = campaign_lib.get_candidate(c, "c2")
        self.assertEqual(cand["declared_supersedes"], ["c1"])
        # a re-measure attempt clears the binding FIRST and PERSISTS the
        # clear (an interrupted re-measure never leaves it standing)
        run_cli.stage_enable(_Args(work_dir=self.wd, id="c2", enable=None),
                             self.wd, c, cand)
        self.assertNotIn("declared_supersedes",
                          campaign_lib.get_candidate(
                              campaign_lib.load(self.wd), "c2"))
        # the cleared candidate re-measured as a PLAIN pair: the declared
        # set is gone and the validated fingerprint forwards as-is
        self._mocked_measure(plans, seen)
        self.assertIsNone(seen["ab_declared"])
        self.assertEqual(seen["exp_fp"], "fpBase")

    def test_promote_refuses_mismatched_replacement_set(self):
        """Every declared-vs-actual mismatch refuses; a legacy unbound record refuses --supersedes (plain
        promote still works).
        """
        self._candidate_with_impl("c1")
        self._promoted("c1")
        self._candidate_with_impl("c2")
        self._candidate_with_impl("c3")
        self._promoted("c3")
        # declared {c1}: promote without --supersedes
        self._measured("c2", declared=["c1"])
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c2"))
        self.assertIn("exactly the measured configuration",
                      str(cm.exception))
        # declared {}: promote with --supersedes
        self._measured("c2", declared=[])
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c2",
                                      supersedes=["c1"]))
        self.assertIn("exactly the measured configuration",
                      str(cm.exception))
        # declared {c1}: a superset --supersedes
        self._measured("c2", declared=["c1"])
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c2",
                                      supersedes=["c1", "c3"]))
        self.assertIn("exactly the measured configuration",
                      str(cm.exception))
        # legacy unbound: --supersedes refuses, plain promote works
        self._measured("c2", legacy=True)
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_promote(_Args(work_dir=self.wd, id="c2",
                                      supersedes=["c1"]))
        self.assertIn("not bound to a replacement set", str(cm.exception))
        run_cli.cmd_promote(_Args(work_dir=self.wd, id="c2"))
        c = campaign_lib.load(self.wd)
        self.assertEqual(
            [p["id"] for p in c["current_configuration"]["promoted"]],
            ["c1", "c3", "c2"])

    # ------------------------------------------------------------ helpers
    def _candidate_with_impl(self, cid, depends_on=None):
        return _stage_candidate(self.wd, cid, depends_on=depends_on)

    def _measured(self, cid, declared=(), legacy=False):
        """Complete a candidate as a finished measure would: PROVEN result bound to the implementation
        (and the declared set)."""
        c = campaign_lib.load(self.wd)
        cand = campaign_lib.get_candidate(c, cid)
        cand_dir = os.path.join(self.wd, "candidates", cid)
        cand["measurement"] = {"verdict": "PROVEN", "gain_pct": 10.0}
        cand["enable_sha"] = campaign_lib.file_sha(
            os.path.join(cand_dir, "enable.py"))
        cand["baseline_revision"] = campaign_lib.baseline_revision(c)
        cand["impl_manifest_sha"] = enable_lib.frozen_manifest_sha(cand_dir)
        if not legacy:
            cand["declared_supersedes"] = list(declared)
        else:
            cand.pop("declared_supersedes", None)   # predates the field
        campaign_lib.save(self.wd, c)

    def _promoted(self, cid):
        """A measured candidate promoted through the real gates (this is the baseline the next candidate
        is measured against)."""
        self._measured(cid)
        run_cli.cmd_promote(_Args(work_dir=self.wd, id=cid))
        c = campaign_lib.load(self.wd)
        c["needs_reanalysis"] = False        # a fresh analyze ran
        campaign_lib.save(self.wd, c)
        return c

    def _mocked_measure(self, plans, seen, supersedes=None):
        """One cmd_measure under mocked validation/A/B/cells; plans and the
        benchmark-layer arguments land in the shared lists/dicts."""
        def fake_cell(report_file, plan):
            plans.append(plan)
            return ["fake-cell"]

        def fake_run_validation(base_cmd, cand_cmd, out_dir, atol, rtol,
                                eager_ref_cmd=None, declared=None):
            seen["val_declared"] = declared
            return {"kind": "VALID", "valid": True,
                    "observed": {"fingerprint": "fpBase",
                                 "candidate_fingerprint": "fpCand",
                                 "impl": {"baseline": [], "candidate": []}}}

        def fake_run_ab(base_cmd, cand_cmd, out_dir, policy=None,
                        expected_impl=None, expected_fingerprint=None,
                        declared=None):
            seen["ab_declared"] = declared
            seen["exp_fp"] = expected_fingerprint
            return {"verdict": "PROVEN", "gain_pct": 10.0,
                    "noise_pct": 1.0}

        kw = {"supersedes": supersedes} if supersedes else {}
        with mock.patch.object(benchmark_lib, "run_validation",
                               side_effect=fake_run_validation), \
             mock.patch.object(run_cli, "_pin_or_drift"), \
             mock.patch.object(benchmark_lib, "run_ab",
                               side_effect=fake_run_ab), \
             mock.patch.object(run_cli, "_cell", side_effect=fake_cell):
            with self.assertRaises(run_cli.CliExit) as cm:
                run_cli.cmd_measure(_Args(work_dir=self.wd, id="c2", **kw))
            self.assertEqual(cm.exception.code, 0)   # PROVEN exit


class _Args:
    """argparse.Namespace stand-in for the CLI subcommands."""

    def __init__(self, **kw):
        defaults = dict(id=None, cls=None, target=None, enable=None,
                        depends_on=None, mode=None, cache=None, steps=None,
                        warmup=None, emit_tokens=None, supersedes=None)
        defaults.update(kw)
        self.__dict__.update(defaults)


class _Model:
    """The minimal model the enable contract needs: a forward to wrap."""

    @staticmethod
    def forward(*args, **kwargs):
        return None


class TestCandidateModuleIsolation(unittest.TestCase):
    """Reviewer repro (#7): two candidates in ONE process never share
    helper modules (fresh package namespaces); an absolute import of a
    candidate-local module is refused.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="isolation_")
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def test_two_candidates_same_helper_name_isolated(self):
        """Reviewer regression (#7): two candidates with the same kernel_impl.py name — each forward calls
        its own module.
        """
        with open(os.path.join(self.root, "isolation_log.py"), "w") as f:
            f.write("calls = []\n")
        sys.path.insert(0, self.root)
        self.addCleanup(sys.path.remove, self.root)
        self.addCleanup(sys.modules.pop, "isolation_log", None)

        e1 = self._candidate("c1", KERNEL_A)
        e2 = self._candidate("c2", KERNEL_B)
        fn1, counter1 = enable_lib.load_enable(e1)
        fn2, counter2 = enable_lib.load_enable(e2)

        model = _Model()
        fn1(model)
        fn2(model)
        model.forward()

        import isolation_log
        self.assertEqual(isolation_log.calls, ["c2", "c1"])
        self.assertEqual(counter1(), 1)
        self.assertEqual(counter2(), 1)

    def test_absolute_local_import_fails_closed(self):
        """The legacy sys.path.insert + absolute import pattern is refused before execution."""
        for line in ("import kernel_impl", "from kernel_impl import touch"):
            text = ("import os\nimport sys\n\n"
                    "sys.path.insert(0, os.path.dirname(__file__))\n"
                    + line + "\n")
            e = self._candidate("c1", KERNEL_A, enable=text)
            with self.assertRaises(SkillError) as cm:
                enable_lib.load_enable(e)
            self.assertIn("candidate-local module 'kernel_impl'",
                          str(cm.exception))

    # ------------------------------------------------------------ helpers
    def _candidate(self, cid, kernel, enable=ENABLE_ISOLATION):
        """A candidate directory: enable.py + kernel_impl.py (the same module name for every candidate —
        the collision under test)."""
        cand_dir = os.path.join(self.root, cid)
        os.makedirs(cand_dir, exist_ok=True)
        enable_path = os.path.join(cand_dir, "enable.py")
        with open(enable_path, "w") as f:
            f.write(enable)
        with open(os.path.join(cand_dir, "kernel_impl.py"), "w") as f:
            f.write(kernel)
        return enable_path


class TestCandidateClose(unittest.TestCase):
    """An OPEN candidate can be closed with a reason (terminal, no
    verdict, evidence kept) — never re-measured or promoted.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="close_")
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.wd = os.path.join(self.root, "work")
        _toy_campaign(self.wd)

    def test_close_invalid_candidate_allows_finalize(self):
        """Reviewer repro (#13): close records the reason, keeps the evidence byte-for-byte, blocks
        re-measure/promote and unblocks finalize.
        """
        self._invalid_wiring("c1")
        enable_path = os.path.join(self.wd, "candidates", "c1", "enable.py")
        val_path = os.path.join(self.wd, "candidates", "c1",
                                "validation.json")
        with open(enable_path) as f:
            enable_before = f.read()
        with open(val_path) as f:
            val_before = f.read()

        run_cli.cmd_close(_Args(work_dir=self.wd, id="c1",
                                reason="wiring unverifiable: the proof "
                                "counter never moves in this mode"))

        c = campaign_lib.load(self.wd)
        cand = campaign_lib.get_candidate(c, "c1")
        self.assertEqual(cand["status"], "CLOSED")
        self.assertEqual(cand["reason"],
                         "wiring unverifiable: the proof counter never "
                         "moves in this mode")
        with open(enable_path) as f:
            self.assertEqual(f.read(), enable_before)
        with open(val_path) as f:
            self.assertEqual(f.read(), val_before)
        # never re-measured
        with self.assertRaises(run_cli.CliExit) as cm:
            run_cli.cmd_measure(_Args(work_dir=self.wd, id="c1"))
        self.assertIn("c1 is CLOSED", str(cm.exception))
        # never promoted: the status gate fires before any verdict logic
        with self.assertRaises(SkillError) as cm:
            campaign_lib.promote(c, self.wd, cand, enable_path)
        self.assertIn("is CLOSED", str(cm.exception))
        # finalize now runs and cites the close
        run_cli.cmd_finalize(_Args(work_dir=self.wd))
        with open(os.path.join(self.wd, "final", "final.json")) as f:
            final = json.load(f)
        self.assertEqual(final["classification"],
                         "NO PROVEN MODEL-LEVEL IMPROVEMENT")
        self.assertIn("proof counter never moves",
                      final["candidates"][0]["reason"])
        cd = final["closed_directions"][0]
        self.assertEqual(cd["status"], "CLOSED")
        self.assertEqual(cd["validation_detail"]["kind"], "INVALID")
        self.assertIsNone(cd["verdict"])
        self.assertIn("closed", (cd["lesson"] or "").lower())

    # ------------------------------------------------------------ helpers
    def _candidate(self, cid):
        return _stage_candidate(self.wd, cid)

    def _invalid_wiring(self, cid):
        """The reviewer scenario: validation INVALID, candidate OPEN, evidence on disk."""
        c = self._candidate(cid)
        campaign_lib.get_candidate(c, cid)["validation"] = "INVALID"
        campaign_lib.save(self.wd, c)
        with open(os.path.join(self.wd, "candidates", cid,
                               "validation.json"), "w") as f:
            json.dump({"kind": "INVALID", "valid": False,
                       "reason": "proof counter did not move"}, f, indent=1)
        return c


class TestBytecodeCachePurge(unittest.TestCase):
    """Reviewer repro (P1): a same-size same-second edit keeps a timestamp-validated .pyc stale —
    staging purges candidate-local caches so execution matches the frozen source.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pycache_")
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.wd = os.path.join(self.root, "work")
        _toy_campaign(self.wd)

    def test_staging_executes_frozen_source_after_same_second_edit(self):
        """Same-second edits of the copied wiring AND a relative helper: after staging both execute the
        new source, which the frozen manifest matches.
        """
        c, cand, cand_dir, enable_src = self._new_candidate("G0")
        kernel_path = os.path.join(cand_dir, "kernel_impl.py")

        # ONE mtime second must hold: v1 write -> load (caches .pyc) ->
        # rewrite -> re-copy — the .pyc headers freeze the v1 mtimes
        _align_to_second()
        with open(kernel_path, "w") as f:
            f.write(KERNEL_V1)
        with open(enable_src, "w") as f:
            f.write(ENABLE_PYNC_V1)
        run_cli.stage_enable(_Args(enable=enable_src), self.wd, c, cand)
        fn, _ = enable_lib.load_enable(os.path.join(cand_dir, "enable.py"))
        m1 = _Model()
        fn(m1)
        self.assertEqual((m1.wired, m1.helper_value), ("A", 1))
        pyc_dir = os.path.join(cand_dir, "__pycache__")
        self.assertTrue(_pyc_exists(pyc_dir, "enable")
                        and _pyc_exists(pyc_dir, "kernel_impl"),
                        "no .pyc cached — stale window not armed")
        second = int(os.stat(kernel_path).st_mtime)

        # same-second same-size edits: helper in place, wiring via the next copy
        with open(enable_src, "w") as f:
            f.write(ENABLE_PYNC_V2)
        with open(kernel_path, "w") as f:
            f.write(KERNEL_V2)
        self.assertEqual(int(os.stat(kernel_path).st_mtime), second,
                         "the rewrite left the aligned second — re-run")

        run_cli.stage_enable(_Args(enable=enable_src), self.wd, c, cand)
        self.assertEqual(
            int(os.stat(os.path.join(cand_dir, "enable.py")).st_mtime),
            second, "the enable re-copy left the aligned second — re-run")
        fn2, _ = enable_lib.load_enable(os.path.join(cand_dir, "enable.py"))
        m2 = _Model()
        fn2(m2)
        self.assertEqual((m2.wired, m2.helper_value), ("B", 2))
        ok, issues = enable_lib.verify_implementation_snapshot(cand_dir)
        self.assertTrue(ok, issues)

    def test_staging_purges_nested_helper_caches(self):
        """Nested helper subpackage: the purge reaches every depth; the edit executes."""
        c, cand, cand_dir, enable_src = self._new_candidate("G1")
        os.makedirs(os.path.join(cand_dir, "kernel"), exist_ok=True)
        sub_path = os.path.join(cand_dir, "kernel", "sub.py")
        with open(os.path.join(cand_dir, "kernel", "__init__.py"), "w") as f:
            f.write("")

        _align_to_second()
        with open(sub_path, "w") as f:
            f.write(KERNEL_V1)
        with open(enable_src, "w") as f:
            f.write(ENABLE_NESTED)
        run_cli.stage_enable(_Args(enable=enable_src), self.wd, c, cand)
        fn, _ = enable_lib.load_enable(os.path.join(cand_dir, "enable.py"))
        m1 = _Model()
        fn(m1)
        self.assertEqual(m1.sub_value, 1)
        self.assertTrue(_pyc_exists(
            os.path.join(cand_dir, "kernel", "__pycache__"), "sub"),
            "no kernel/sub.pyc — stale window not armed")
        second = int(os.stat(sub_path).st_mtime)

        with open(sub_path, "w") as f:
            f.write(KERNEL_V2)
        self.assertEqual(int(os.stat(sub_path).st_mtime), second,
                         "the rewrite left the aligned second — re-run")

        # re-measure staging without a fresh --enable copy
        run_cli.stage_enable(_Args(enable=None), self.wd, c, cand)
        for d, dns, _ in os.walk(cand_dir):    # no cache survives, any depth
            self.assertNotIn("__pycache__", dns, d)
        fn2, _ = enable_lib.load_enable(os.path.join(cand_dir, "enable.py"))
        m2 = _Model()
        fn2(m2)
        self.assertEqual(m2.sub_value, 2)
        ok, issues = enable_lib.verify_implementation_snapshot(cand_dir)
        self.assertTrue(ok, issues)

    def _new_candidate(self, cid):
        """A fresh OPEN candidate: (campaign, cand, cand_dir, enable_src)."""
        c = campaign_lib.load(self.wd)
        cand = campaign_lib.new_candidate(c, "EXTEND_REGION", f"decode/{cid}")
        campaign_lib.save(self.wd, c)
        cand_dir = os.path.join(self.wd, "candidates", cand["id"])
        os.makedirs(cand_dir, exist_ok=True)
        os.makedirs(os.path.join(self.root, "src"), exist_ok=True)
        return c, cand, cand_dir, os.path.join(self.root, "src", "enable.py")


if __name__ == "__main__":
    unittest.main()
