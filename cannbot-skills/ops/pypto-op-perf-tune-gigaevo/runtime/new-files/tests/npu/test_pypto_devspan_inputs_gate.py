# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The make_inputs correctness-gate hole (pypto-gym#489, review finding 2).

The device-span gate compares ``kernel(inputs)`` against ``golden(inputs)`` using the
ONE inputs dict that the candidate program itself produced. A mutant that edits
``make_inputs`` therefore changes the timed workload while the comparison stays
self-consistent: ``is_valid=1.0`` on a different problem. These tests pin the
fingerprint gate that closes it.
"""

from __future__ import annotations

import pytest

from gigaevo.npu.pypto_devspan import make_inputs_fingerprint, measure_devspan


def _baseline_make_inputs():
    import torch

    q = torch.zeros(4)
    k = torch.ones(4)
    return {"q": q, "k": k}


def _tampered_make_inputs():
    import torch

    q = torch.zeros(4)
    k = torch.ones(4)  # noqa: F841 - left dangling by the tamper, as in the real mutant
    return {"q": q, "k": q}  # the reported tamper: "k": k -> "k": q


def _recommented_make_inputs():
    """A docstring the baseline did not have.
    """
    import torch

    # plus a comment, and blank lines

    q = torch.zeros(4)
    k = torch.ones(4)
    return {"q": q, "k": k}


def test_fingerprint_is_stable_under_comments_and_docstrings():
    assert make_inputs_fingerprint(_baseline_make_inputs) == make_inputs_fingerprint(
        _recommented_make_inputs
    )


def test_fingerprint_changes_when_the_inputs_dict_is_tampered():
    assert make_inputs_fingerprint(_baseline_make_inputs) != make_inputs_fingerprint(
        _tampered_make_inputs
    )


def test_tampered_make_inputs_is_rejected_without_touching_the_device():
    """The gate must fire BEFORE pypto/NPU work, so a tampered mutant is never timed.
    """
    expected = make_inputs_fingerprint(_baseline_make_inputs)

    def _call_kernel(_inputs):
        raise AssertionError("kernel must not be called for a tampered make_inputs")

    def _golden(_inputs):
        raise AssertionError("golden must not be called for a tampered make_inputs")

    metrics = measure_devspan(
        (_tampered_make_inputs, _call_kernel),
        _golden,
        make_inputs_sha=expected,
    )

    assert metrics["is_valid"] == 0.0
    assert metrics["fitness"] == 0.0
    assert metrics["device_span_us"] == 0.0


def test_gate_is_opt_in_and_absent_sha_does_not_reject(monkeypatch):
    """An unconfigured gate passes through to the device dependency.
    """
    import sys

    monkeypatch.setitem(sys.modules, "pypto", None)
    with pytest.raises(ModuleNotFoundError, match="pypto"):
        measure_devspan(
            (_baseline_make_inputs, lambda inputs: inputs), lambda inputs: inputs
        )


def test_source_and_runtime_fingerprints_agree_on_a_nested_make_inputs(tmp_path):
    """The reference is taken statically from baseline.py; the gate checks the live
    closure. A nested `make_inputs` must fingerprint identically either way.
    """
    from gigaevo.npu.pypto_devspan import make_inputs_fingerprint_from_source

    src = tmp_path / "baseline.py"
    src.write_text(
        "def entrypoint():\n"
        "    scale = 2.0\n"
        "    def make_inputs():\n"
        "        # a comment the runtime copy also has\n"
        "        return {'q': scale, 'k': scale + 1}\n"
        "    return make_inputs, None\n",
        encoding="utf-8",
    )
    ns: dict = {}
    exec(compile(src.read_text(), str(src), "exec"), ns)
    live_make_inputs, _ = ns["entrypoint"]()

    assert make_inputs_fingerprint_from_source(str(src)) == make_inputs_fingerprint(
        live_make_inputs
    )


def test_real_baseline_fingerprints_and_detects_a_one_token_tamper(tmp_path):
    """End-to-end on a shipped problem baseline: fingerprint it, then flip one token.
    """
    import pathlib
    import shutil as _shutil

    from gigaevo.npu.pypto_devspan import make_inputs_fingerprint_from_source

    real = pathlib.Path(
        "problems/pypto_bench_sparse_flash_attn_antiquant/initial_programs/baseline.py"
    )
    if not real.exists():
        pytest.skip("problem baseline not present")

    base_sha = make_inputs_fingerprint_from_source(str(real))
    assert len(base_sha) == 64

    tampered = tmp_path / "baseline.py"
    _shutil.copy(real, tampered)
    text = tampered.read_text(encoding="utf-8")
    assert '"q_rope": q_rope,' in text
    tampered.write_text(
        text.replace('"q_rope": q_rope,', '"q_rope": q_nope,', 1), encoding="utf-8"
    )

    assert make_inputs_fingerprint_from_source(str(tampered)) != base_sha


def test_rejected_metrics_match_the_declared_problem_schema():
    """The gate must not widen the metric schema: a rejected candidate returns exactly
    the keys every pypto problem's metrics.yaml declares (no NPU needed to check).
    """
    import pathlib

    import yaml

    from gigaevo.npu.pypto_devspan import _rejected

    spec = pathlib.Path("problems/pypto_bench_sparse_flash_attn_antiquant/metrics.yaml")
    if not spec.exists():
        pytest.skip("problem metrics.yaml not present")

    declared = set(yaml.safe_load(spec.read_text(encoding="utf-8"))["specs"])
    assert set(_rejected()) == declared
    assert all(isinstance(v, float) for v in _rejected().values())


def test_rejected_metrics_use_the_declared_sentinels_not_zero():
    """aic/aiv/max_abs_error are lower-is-better, so 0.0 would read as a perfect score.
    """
    import pathlib

    import yaml

    from gigaevo.npu.pypto_devspan import _rejected

    spec = pathlib.Path("problems/pypto_bench_sparse_flash_attn_antiquant/metrics.yaml")
    if not spec.exists():
        pytest.skip("problem metrics.yaml not present")
    declared = yaml.safe_load(spec.read_text(encoding="utf-8"))["specs"]
    got = _rejected()
    for key in ("aic_span_us", "aiv_span_us", "max_abs_error"):
        # float(): YAML 1.1 needs `1.0e+7`, so the file's `1.0e7` loads as a STRING.
        # Pydantic coerces it for MetricSpec, but a raw yaml reader sees "1.0e7".
        assert got[key] == float(declared[key]["sentinel_value"]), key


def test_a_decorated_make_inputs_is_fingerprinted_by_its_real_body():
    """Without unwrapping, every decorated make_inputs hashes to the wrapper's source.
    """
    import functools

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            return fn(*a, **k)

        return wrapper

    def honest():
        return {"q": 0, "k": 1}

    def tampered():
        return {"q": 0, "k": 0}

    assert make_inputs_fingerprint(deco(honest)) == make_inputs_fingerprint(honest)
    assert make_inputs_fingerprint(deco(honest)) != make_inputs_fingerprint(
        deco(tampered)
    )
