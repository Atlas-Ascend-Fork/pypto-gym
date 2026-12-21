# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Which source patterns the call-site scanner reads: comments and strings, aliases, conditional setters."""

from __future__ import annotations

import ast

import pytest

from helpers import write_toy_triple
from config_search.kernel import TripleError, load_kernel
from config_search.source_patterns import alias_errors, blank_inert, conditional_setter_warnings, inert_spans
from config_search.tune_task import TuneConfig
from config_search.tune_task.patching.patch import patch_impl_source
from config_search.tune_task.space.resolved import _get_resolved_space
from config_search.tune_task.util import _impl_src_for
from config_search.tune_task.patching.tokens import _CUBE_SETTER_RE, _call_spans

HEAD = """\
import pypto


@pypto.frontend.jit(runtime_options={"run_mode": 1})
def toy_wrapper(a, b):
"""
# The reviewer's example: a setter example in a comment, then two executable setters.
COMMENTED = (
    HEAD
    + '''\
    """Docstring example: pypto.set_cube_tile_shapes([8, 8], [8, 8], [8, 8])."""
    # Example: pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])
    pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])
    c = pypto.matmul(a, b)  # not pypto.set_cube_tile_shapes([4, 4], [4, 4], [4, 4])

    pypto.set_cube_tile_shapes([16, 16], [64, 256], [64, 64])
    d = pypto.matmul(c, b)
    return d
'''
)
CONDITIONAL = (
    HEAD
    + """\
    if a is None:
        pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])

    c = pypto.matmul(a, b)
    return c
"""
)
SAME_BRANCH = (
    HEAD
    + """\
    if a is None:
        pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])
        c = pypto.matmul(a, b)
    else:
        c = pypto.matmul(b, a)
    for i in pypto.loop(4):
        pypto.set_vec_tile_shapes(16, 64)
        c = pypto.add(c, c)
    return c
"""
)


def _tc(tmp_path, impl_src):
    """Toy TuneConfig over ``impl_src`` at the full search."""
    impl, golden, test = write_toy_triple(tmp_path, impl_src=impl_src)
    return TuneConfig.from_env(
        impl=impl, golden=golden, test=test, output_dir=tmp_path / "out", heuristic_tiles=False, option_level="full"
    )


# --------------------------------------------------------------------------- comments and strings
def test_call_text_in_comments_and_strings_is_not_a_site():
    """Only the two executable setters are call sites."""
    spans = _call_spans(COMMENTED, _CUBE_SETTER_RE)
    assert [COMMENTED[a:b] for a, b in spans] == [
        "pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])",
        "pypto.set_cube_tile_shapes([16, 16], [64, 256], [64, 64])",
    ]
    assert len(inert_spans(COMMENTED)) == 4  # the "run_mode" key, the docstring and two comments


def test_code_inside_an_f_string_expression_is_still_a_site():
    """The literal part of an f-string is inert; an expression in its braces is code."""
    src = 'x = f"pypto.loop(1) {pypto.loop(2)}"\ny = "pypto.loop(3)"\nz = pypto.loop(4)\n'
    found = [src[a:b] for a, b in _call_spans(src, r"pypto\.loop\(")]
    assert "pypto.loop(4)" in found and "pypto.loop(3)" not in found and "pypto.loop(1)" not in found


def test_a_source_that_does_not_tokenize_is_scanned_as_before():
    """A broken source has no inert spans: every match counts (the old behaviour)."""
    broken = "x = (\n# pypto.loop(1)\npypto.loop(2)\n'''unterminated"
    assert inert_spans(broken) == ()
    assert len(_call_spans(broken, r"pypto\.loop\(")) == 2


def test_site_ids_count_executable_setters_only(tmp_path):
    """The reviewer's case: ``cube_kL1@1`` is the second executable setter, not the first."""
    tc = _tc(tmp_path, COMMENTED)
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    cube_sites = sorted({k.split("@")[1] for k in resolved.keys if k.startswith("cube_kL1@")})
    assert cube_sites == ["0", "1"]
    patched = patch_impl_source(COMMENTED, {"cube_kL1@1": 512}, tc.spec)
    assert "pypto.set_cube_tile_shapes([16, 16], [64, 512], [64, 64])\n    d = pypto.matmul(c, b)" in patched
    assert "pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])\n    c = pypto.matmul(a, b)" in patched
    # the comment and the docstring keep their text
    assert "# Example: pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])" in patched
    assert "Docstring example: pypto.set_cube_tile_shapes([8, 8], [8, 8], [8, 8])" in patched


def test_a_loop_example_in_a_comment_is_not_a_loop_site(tmp_path):
    """A commented-out ``pypto.loop(...)`` must not count as a loop."""
    src = HEAD + "    # Plain pypto.loop(t, unroll_list=[1]) is slower here.\n"
    src += "    for i in pypto.loop(8, unroll_list=[1]):\n        pass\n    return a\n"
    tc = _tc(tmp_path, src)
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    assert [k for k in resolved.keys if k.startswith("unroll_list")] in (["unroll_list"], ["unroll_list@0"])
    knob = next(k for k in resolved.keys if k.startswith("unroll_list"))
    patched = patch_impl_source(src, {knob: [2, 1]}, tc.spec)
    assert "# Plain pypto.loop(t, unroll_list=[1]) is slower here." in patched
    assert "pypto.loop(8, unroll_list=[2, 1])" in patched


# --------------------------------------------------------------------------- aliases
@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        ("import pypto as p", "import pypto as p"),
        ("from pypto import matmul, DataType", "from pypto import matmul"),
        ("from pypto import *", "from pypto import *"),
    ],
)
def test_aliased_pypto_imports_are_reported(line, fragment):
    """The reviewer's case: ``import pypto as p`` hides the calls from the scanner."""
    errors = alias_errors(ast.parse(line + "\n"))
    assert len(errors) == 1 and "impl line 1" in errors[0] and fragment in errors[0]


def test_plain_imports_are_fine():
    """``import pypto`` and imports of names the scanner does not look for are accepted."""
    tree = ast.parse("import pypto\nimport torch as t\nfrom pypto import DataType\nimport pypto.frontend\n")
    assert alias_errors(tree) == []


def test_check_refuses_an_aliased_impl(tmp_path):
    """``load_kernel`` (the ``check`` command) fails and names the line."""
    src = "import pypto as p\n\n\n@p.frontend.jit()\ndef toy_wrapper(a, b):\n    return p.matmul(a, b)\n"
    with pytest.raises(TripleError) as err:
        load_kernel(*write_toy_triple(tmp_path, impl_src=src))
    assert any("import pypto as p" in e for e in err.value.errors)


# --------------------------------------------------------------------------- conditional setters
def test_a_setter_alone_in_a_branch_gets_a_warning(tmp_path):
    """The reviewer's case: the setter is conditional, the matmul is not."""
    warnings = conditional_setter_warnings(ast.parse(CONDITIONAL))
    assert len(warnings) == 1 and "pypto.set_cube_tile_shapes" in warnings[0]
    assert "impl line 7" in warnings[0] and "conditional block at line 6" in warnings[0]
    spec = load_kernel(*write_toy_triple(tmp_path, impl_src=CONDITIONAL))
    assert spec.warnings == warnings  # `check` prints them; the search still runs


def test_a_setter_with_its_operation_in_the_same_branch_or_loop_is_fine(tmp_path):
    """A setter followed by an operation in the same branch, or inside a loop body, is supported."""
    assert conditional_setter_warnings(ast.parse(SAME_BRANCH)) == []
    assert load_kernel(*write_toy_triple(tmp_path, impl_src=SAME_BRANCH)).warnings == []


# --------------------------------------------------------------------------- one definition for every scanner
def test_blank_inert_keeps_offsets_and_lines():
    """The executable view has the same length and line breaks; comments and strings are spaces."""
    view = blank_inert(COMMENTED)
    assert len(view) == len(COMMENTED) and view.count("\n") == COMMENTED.count("\n")
    assert "Example" not in view and "Docstring" not in view and "run_mode" not in view
    assert view.count("pypto.set_cube_tile_shapes(") == 2 and view.count("pypto.matmul(") == 2
    for start, end in _call_spans(COMMENTED, _CUBE_SETTER_RE):
        assert view[start:end] == COMMENTED[start:end]


def test_a_form_feed_or_carriage_return_does_not_shift_the_spans():
    """Line numbers follow the tokenizer ("\\n" only), so odd characters in a comment are harmless."""
    src = "x = 1  # page\x0cbreak pypto.loop(1)\r\n# pypto.loop(2)\ny = pypto.loop(3)\n"
    assert [src[a:b] for a, b in _call_spans(src, r"pypto\.loop\(")] == ["pypto.loop(3)"]


def test_site_presence_follows_the_same_rule_as_site_counting(tmp_path):
    """A kernel that names ``pypto.matmul(`` only in a comment has no Cube site (and still loads)."""
    src = HEAD + "    # no pypto.matmul(a, b) here, see pypto.transpose(a) in the notes\n"
    src += "    pypto.set_vec_tile_shapes(16, 64)\n    c = pypto.add(a, b)\n    return c\n"
    spec = load_kernel(*write_toy_triple(tmp_path, impl_src=src))
    assert spec.patch_sites["vec"] is True
    assert spec.patch_sites["cube"] is False and spec.patch_sites["cube_options"] is False
    assert spec.patch_sites["vec_transpose"] is False
    tc = _tc(tmp_path / "t", src)
    resolved = _get_resolved_space(tc.spec, impl_src=_impl_src_for(tc), tc=tc)
    assert not [k for k in resolved.keys if k.startswith("cube_")]
    assert patch_impl_source(src, dict(resolved.baseline_config), tc.spec).count("pypto.matmul(") == 1


def test_a_jit_decorator_in_a_comment_is_not_a_kernel(tmp_path):
    """``@pypto.frontend.jit`` named only in a comment does not count as the decorator."""
    src = "import pypto\n\n\n# decorate with @pypto.frontend.jit(...)\ndef toy_wrapper(a, b):\n    return a\n"
    with pytest.raises(TripleError) as err:
        load_kernel(*write_toy_triple(tmp_path, impl_src=src))
    assert any("@pypto.frontend.jit" in e for e in err.value.errors)


def test_setters_on_both_paths_and_try_bodies_are_not_reported():
    """An ``if`` / ``else`` that sets the tiles on both paths, and a ``try`` body, get no warning."""
    both = HEAD + "    if a is None:\n        pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])\n"
    both += "    else:\n        pypto.set_cube_tile_shapes([8, 8], [32, 64], [32, 32])\n    return pypto.matmul(a, b)\n"
    assert conditional_setter_warnings(ast.parse(both)) == []
    tried = HEAD + "    try:\n        pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])\n"
    tried += "    finally:\n        pass\n    return pypto.matmul(a, b)\n"
    assert conditional_setter_warnings(ast.parse(tried)) == []
    handler = HEAD + "    try:\n        c = pypto.matmul(a, b)\n    except ValueError:\n"
    handler += "        pypto.set_cube_tile_shapes([16, 16], [64, 128], [64, 64])\n    return pypto.matmul(a, b)\n"
    assert len(conditional_setter_warnings(ast.parse(handler))) == 1
