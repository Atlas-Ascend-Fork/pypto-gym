# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The tile legalizer: its numbers are PyPTO's own, and a Cube tile never leaves above a Cube buffer.

The spec files here are small stand-ins laid out like the ones PyPTO ships; the last test reads the real ones.
Nothing touches a device or compiles a kernel.
"""

import itertools
import json
import sys

import pytest

from gigaevo.npu import tile_helpers as th


def private(name):
    """One of the module's private helpers, by name: the tests pin them although they are not its interface.
    """
    return getattr(th, name)


ACC = 4  # the fp32 accumulator, the width of one element of L0C

ASCEND = """
[version]
SoC_version=Ascend910B1
Short_SoC_version=Ascend910B
AIC_version=AIC-C-220
NpuArch=2201

[SoCInfo]
ai_core_cnt=24

[AICoreSpec]
cube_m_size=16
l0_a_size=65536
l0_b_size=65536
l0_c_size=131072
l1_size=524288
ubblock_size=32
ub_size=196608

[DtypeMKN]
Default=16,16,16
DT_INT8=16,32,16
"""
NINE_FIFTY = """
[version]
SoC_version=Ascend950PR_9579
Short_SoC_version=Ascend950
AIC_version=AIC-C-310
NpuArch=3510

[AICoreSpec]
l0_a_size=65536
l0_b_size=65536
l0_c_size=262144
l1_size=524288
ubblock_size=32
ub_size=253952

[DtypeMKN]
Default=16,16,16
DT_INT8=16,32,16
DT_FLOAT=16,8,16
"""
KIRIN = """
[version]
SoC_version=KirinX90
Short_SoC_version=KirinX90
AIC_version=AIC-L-300
NpuArch=3003

[AICoreSpec]
cube_m_size=16
cube_n_size=8
l0_a_size=65536
l0_b_size=65536
l0_c_size=131072
l1_size=1048576
ubblock_size=32
ub_size=131072

[DtypeMKN]
Default=16,16,8
DT_INT8=16,32,16
DT_INT2=
"""


def write(directory, name, text):
    (directory / name).write_text(text.lstrip(), encoding="utf-8")
    return directory / name


@pytest.fixture
def specs(tmp_path):
    """A stand-in for `<pypto>/lib/configs/`: three devices' files, the JSON beside them,
    and the file that is not a device.
    """
    write(tmp_path, "A2A3.ini", ASCEND)
    write(tmp_path, "950PR_957x.ini", NINE_FIFTY)
    write(tmp_path, "KirinX90.ini", KIRIN)
    write(tmp_path, "tile_fwk_config.json", json.dumps({"global": {"platform": {"device_platform": "ASCEND_910B2"}}}))
    write(tmp_path, "platforminfo.ini", "2201 : {\n    PATHS : [\n        MEM_L1->MEM_L0B,\n    ]\n}\n")
    return tmp_path


@pytest.fixture
def this_box(specs, monkeypatch):
    """No device and no PyPTO on this box unless a test says otherwise.
    """
    monkeypatch.setattr(th, "_torch_device", lambda: None)
    monkeypatch.setattr(th, "_reported_arch", lambda: "")
    return specs


@pytest.fixture
def ascend(specs, monkeypatch):
    """The legalizer reads the Ascend 910B family's file, whatever this box has.
    """
    spec = th.find_soc_spec(configs_dir=specs, device="Ascend910B4")
    monkeypatch.setattr(th, "_spec", lambda: spec)
    return spec


def buffers(tile, b, spec):
    """How full L0A, L0B and L0C are under an (m, k, n) L0 tile, as fractions of the spec's capacities.
    """
    (m0, _), (k0, _), (n0, _) = tile
    return m0 * k0 * b / spec.l0_a, k0 * n0 * b / spec.l0_b, m0 * n0 * ACC / spec.l0_c


# ---- the spec file ----------------------------------------------------------------------------------


def test_the_file_is_chosen_for_the_device_by_what_its_own_version_says(this_box):
    spec = th.find_soc_spec(configs_dir=this_box, device="Ascend910B4")
    assert spec.path == this_box / "A2A3.ini"  # its Short_SoC_version, Ascend910B, is the longest name it begins with
    assert (spec.soc_version, spec.short_soc_version, spec.aic_version, spec.arch) == (
        "Ascend910B1",
        "Ascend910B",
        "AIC-C-220",
        "2201",
    )
    capacities = (spec.l0_a, spec.l0_b, spec.l0_c, spec.l1, spec.ub, spec.ub_block)
    assert capacities == (65536, 65536, 131072, 524288, 196608, 32)


def test_a_device_named_exactly_takes_its_file_however_it_is_spelled(this_box):
    assert th.find_soc_spec(configs_dir=this_box, device="ASCEND_950PR_9579").path == this_box / "950PR_957x.ini"
    kirin = th.find_soc_spec(configs_dir=this_box, device="KirinX90")
    assert kirin.path == this_box / "KirinX90.ini"
    assert (kirin.l0_c, kirin.l1, kirin.ub) == (131072, 1048576, 131072)


def test_a_device_no_file_describes_is_refused_by_name(this_box):
    with pytest.raises(LookupError, match="Ascend910C4"):
        th.find_soc_spec(configs_dir=this_box, device="Ascend910C4")


def test_two_files_for_one_device_are_refused_rather_than_guessed(this_box, tmp_path):
    write(tmp_path, "Twin.ini", ASCEND.replace("SoC_version=Ascend910B1", "SoC_version=Ascend910B3"))
    with pytest.raises(LookupError, match="2 spec files"):
        th.find_soc_spec(configs_dir=tmp_path, device="Ascend910B4")


def test_a_capacity_missing_from_the_file_is_named(this_box, tmp_path):
    write(tmp_path, "A2A3.ini", ASCEND.replace("l0_c_size=131072\n", ""))
    with pytest.raises(LookupError, match="l0_c_size"):
        th.find_soc_spec(configs_dir=tmp_path, device="Ascend910B4")


def test_without_a_device_in_the_call_torch_names_it_and_else_pypto_s_configuration_does(this_box, monkeypatch):
    monkeypatch.setattr(th, "_torch_device", lambda: "Ascend910B4")
    assert th.find_soc_spec(configs_dir=this_box).source == "torch.npu.get_device_name"
    monkeypatch.setattr(th, "_torch_device", lambda: None)
    spec = th.find_soc_spec(configs_dir=this_box)
    assert (spec.path, spec.device, spec.source) == (this_box / "A2A3.ini", "ASCEND_910B2", "tile_fwk_config.json")


def test_nothing_naming_a_device_is_refused(this_box, tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    write(bare, "A2A3.ini", ASCEND)  # a file, but no JSON beside it, and torch names nothing
    with pytest.raises(LookupError, match="no device"):
        th.find_soc_spec(configs_dir=bare)


def test_a_file_of_another_architecture_is_not_taken_for_this_box(this_box, monkeypatch):
    monkeypatch.setattr(th, "_torch_device", lambda: "Ascend910B4")
    monkeypatch.setattr(th, "_reported_arch", lambda: "3510")
    with pytest.raises(LookupError, match="NpuArch 2201, but PyPTO reports 3510"):
        th.find_soc_spec(configs_dir=this_box)
    # asked for by name, it is a file like any other: nothing is checked against this box
    assert th.find_soc_spec(configs_dir=this_box, device="Ascend910B4").arch == "2201"


def test_pypto_absent_is_said(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypto", None)
    with pytest.raises(LookupError, match="PyPTO is not importable"):
        private("_configs_dir")()


def test_the_block_states_where_the_numbers_come_from_and_the_numbers(this_box):
    block = th.find_soc_spec(configs_dir=this_box, device="Ascend910B4").block()
    # a whole section: the task text needs no heading of its own
    assert block.splitlines()[0] == "## BUFFER CAPACITIES OF THIS DEVICE"
    assert str(this_box / "A2A3.ini") in block
    assert "Cube L0B  : 65536 B" in block and "Vector UB : 196608 B" in block
    assert "Default 16,16,16; DT_INT8 16,32,16" in block


def test_the_command_prints_the_block_the_path_or_another_devices(this_box, monkeypatch, capsys):
    monkeypatch.setattr(th, "_configs_dir", lambda: this_box)
    monkeypatch.setattr(th, "_torch_device", lambda: "Ascend910B4")
    monkeypatch.setattr(th, "_reported_arch", lambda: "2201")
    assert th.main(["--spec"]) == 0
    assert "Cube L0C  : 131072 B" in capsys.readouterr().out  # the flag the task template names
    assert th.main([]) == 0
    assert capsys.readouterr().out.startswith("## BUFFER CAPACITIES OF THIS DEVICE")  # and the same without it
    assert th.main(["--path"]) == 0
    assert capsys.readouterr().out.strip() == str(this_box / "A2A3.ini")
    assert th.main(["--device", "KirinX90", "--path"]) == 0
    assert capsys.readouterr().out.strip() == str(this_box / "KirinX90.ini")


# ---- the L2: the device's own platform description, never the family's file --------------------------------

DESCRIPTION = """[version]
SoC_version=%s
Short_SoC_version=%s

[SoCInfo]
ai_core_cnt=24
l2_size=%s

[AICoreSpec]
l0_a_size=65536
"""


def toolkit(root, files):
    """A stand-in for a CANN toolkit root: platform descriptions, one directory per architecture, as given.
    """
    for arch in ("aarch64-linux", "arm64-linux"):
        d = root / arch / "data" / "platform_config"
        d.mkdir(parents=True)
        for name, text in files.items():
            (d / name).write_text(text, encoding="utf-8")
    return root


NINE_FIFTY_SIX = 96 * 1024 * 1024
ONE_NINETY_TWO = 192 * 1024 * 1024
B4 = "Ascend910B4"


def only_this_toolkit(monkeypatch, root):
    """No toolkit on this box but the stand-in: the one ASCEND_HOME_PATH names, and a default install that is nowhere.
    """
    monkeypatch.setenv("ASCEND_HOME_PATH", str(root))
    monkeypatch.setattr(th, "_CANN_ROOT", root / "nowhere")


def test_the_l2_is_read_from_the_description_named_for_the_device(tmp_path, monkeypatch):
    only_this_toolkit(monkeypatch, toolkit(tmp_path, {
        "Ascend910B4.ini": DESCRIPTION % (B4, "Ascend910B", str(NINE_FIFTY_SIX)),
        "Ascend910B1.ini": DESCRIPTION % ("Ascend910B1", "Ascend910B", str(ONE_NINETY_TWO)),
    }))
    l2, path = th.find_l2_bytes(B4)
    assert (l2, path.name) == (NINE_FIFTY_SIX, "Ascend910B4.ini")


def test_the_family_heads_file_is_not_taken_for_another_chip_of_the_family(tmp_path, monkeypatch):
    """PyPTO's spec for this device is the family's file, whose SoC is the head chip's: its L2 is not this chip's.
    """
    only_this_toolkit(
        monkeypatch,
        toolkit(tmp_path, {"Ascend910B1.ini": DESCRIPTION % ("Ascend910B1", "Ascend910B", str(ONE_NINETY_TWO))}),
    )
    with pytest.raises(LookupError, match="no platform description named for 'Ascend910B4'"):
        th.find_l2_bytes(B4)


def test_a_description_that_states_no_l2_is_refused(tmp_path, monkeypatch):
    only_this_toolkit(monkeypatch, toolkit(tmp_path, {B4 + ".ini": DESCRIPTION % (B4, "Ascend910B", "")}))
    with pytest.raises(LookupError, match=r"Ascend910B4\.ini: \[SoCInfo\] states no l2_size"):
        th.find_l2_bytes(B4)


def test_a_description_saying_the_device_has_no_l2_gives_zero(tmp_path, monkeypatch):
    only_this_toolkit(monkeypatch, toolkit(tmp_path, {"KirinX90.ini": DESCRIPTION % ("KirinX90", "KirinX90", "0")}))
    assert th.find_l2_bytes("KirinX90")[0] == 0


def test_the_device_may_be_spelled_either_way_and_its_own_spelling_is_preferred(tmp_path, monkeypatch):
    only_this_toolkit(monkeypatch, toolkit(tmp_path, {
        "ascend_910b4.ini": DESCRIPTION % (B4, "Ascend910B", str(ONE_NINETY_TWO)),
        B4 + ".ini": DESCRIPTION % (B4, "Ascend910B", str(NINE_FIFTY_SIX)),
    }))
    found = tmp_path / "aarch64-linux/data/platform_config" / (B4 + ".ini")
    assert th.find_l2_bytes("ASCEND_910B4") == (NINE_FIFTY_SIX, found)


def test_without_ascend_home_the_default_install_is_looked_in(tmp_path, monkeypatch):
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.setattr(
        th, "_CANN_ROOT", toolkit(tmp_path, {B4 + ".ini": DESCRIPTION % (B4, "Ascend910B", str(NINE_FIFTY_SIX))})
    )
    assert th.find_l2_bytes(B4)[0] == NINE_FIFTY_SIX


def test_the_device_torch_reports_is_taken_when_none_is_named(tmp_path, monkeypatch):
    only_this_toolkit(
        monkeypatch, toolkit(tmp_path, {B4 + ".ini": DESCRIPTION % (B4, "Ascend910B", str(NINE_FIFTY_SIX))})
    )
    monkeypatch.setattr(th, "_torch_device", lambda: B4)
    assert th.find_l2_bytes()[0] == NINE_FIFTY_SIX


def test_no_device_at_all_is_refused_for_the_l2(monkeypatch):
    monkeypatch.setattr(th, "_torch_device", lambda: None)
    monkeypatch.setattr(th, "_configured_device", lambda configs_dir: None)
    with pytest.raises(LookupError, match="no device to read an L2 for"):
        th.find_l2_bytes()


# ---- cube tiles -------------------------------------------------------------------------------------


def test_a_tile_inside_the_buffers_comes_back_as_asked(ascend):
    seed = ((16, 16), (512, 512), (64, 64))
    assert th.cube_tile(*seed, dims=(16, 4096, 1024)) == [[16, 16], [512, 512], [64, 64]]  # at exactly L0B


def test_an_n_tile_above_l0b_comes_back_at_l0b_not_above_it(ascend):
    # the ask of a stored mutant: 512 x 256 x 2 B = 4x L0B; the compiler rejected it
    tile = th.cube_tile((16, 16), (512, 512), (256, 512), dims=(16, 4096, 32768))
    assert tile == [[16, 16], [512, 512], [64, 512]]
    assert buffers(tile, 2, ascend) == (0.25, 1.0, 16 * 64 * ACC / ascend.l0_c)


def test_an_n_tile_twice_l0b_comes_down_the_same_way(ascend):
    assert th.cube_tile((16, 16), (512, 1024), (128, 256), dims=(16, 4096, 32768)) == [[16, 16], [512, 1024], [64, 256]]
    assert th.cube_tile((16, 16), (512, 512), (64, 128), dims=(16, 1024, 32768)) == [[16, 16], [512, 512], [64, 128]]


def test_the_rows_of_a_batched_matmul_are_capped_by_l0a(ascend):
    tile = th.cube_tile((512, 512), (512, 512), (64, 64), dims=(512, 4096, 64))
    assert tile == [[64, 512], [512, 512], [64, 64]]  # 64 x 512 x 2 B = L0A exactly


def test_l0c_bounds_m_and_n_together(ascend):
    tile = th.cube_tile((1024, 1024), (16, 16), (1024, 1024), dims=(1024, 512, 1024))
    assert tile == [[1024, 1024], [16, 16], [32, 1024]]  # 1024 x 32 x 4 B = L0C exactly


def test_n_at_its_floor_the_k_tile_steps_down_to_the_next_divisor(ascend):
    tile = th.cube_tile((16, 16), (8192, 8192), (16, 16), dims=(16, 16384, 16))
    assert tile == [[16, 16], [2048, 8192], [16, 16]]  # 2048 x 16 x 2 B = L0B exactly; L1 keeps what was asked


def test_a_k_whose_only_divisor_cannot_fit_is_refused_by_name(ascend):
    with pytest.raises(ValueError, match="K=2053"):
        th.cube_tile((16, 16), (16, 16), (16, 16), dims=(16, 2053, 16))


def test_a_k_without_an_aligned_divisor_takes_its_largest_divisor(ascend):
    assert th.cube_tile((16, 16), (512, 512), (64, 64), dims=(16, 24, 512))[1] == [24, 24]  # 16 did not divide 24
    assert th.cube_tile((16, 16), (512, 512), (64, 64), dims=(16, 8, 512))[1] == [8, 8]


def test_the_alignment_is_the_one_the_spec_gives_the_dtype(specs, monkeypatch):
    nine_fifty = th.find_soc_spec(configs_dir=specs, device="Ascend950PR_9579")
    monkeypatch.setattr(th, "_spec", lambda: nine_fifty)
    assert nine_fifty.alignment("bf16") == (16, 16, 16)
    assert nine_fifty.alignment("int8") == (16, 32, 16)
    assert nine_fifty.alignment("pypto.DT_FP32") == (16, 8, 16)  # this file lists fp32; the 910B file does not
    assert th.cube_tile((16, 16), (12, 12), (64, 64), dims=(16, 4096, 512), dtype="int8")[1] == [32, 32]
    assert th.cube_tile((16, 16), (12, 12), (64, 64), dims=(16, 4096, 512), dtype="fp32")[1] == [8, 8]
    assert nine_fifty.alignment("fp32") != th.find_soc_spec(configs_dir=specs, device="Ascend910B4").alignment("fp32")


def test_an_alignment_the_file_leaves_empty_falls_back_to_its_default(this_box):
    kirin = th.find_soc_spec(configs_dir=this_box, device="KirinX90")
    assert kirin.alignment("int2") == (16, 16, 8)  # DT_INT2 is listed empty: Default answers


@pytest.mark.parametrize(
    "dtype, width",
    [
        ("pypto.DT_FP32", 4),
        ("torch.float32", 4),
        ("fp32", 4),
        ("pypto.DT_BF16", 2),
        ("torch.bfloat16", 2),
        ("DT_FP16", 2),
        ("pypto.DT_INT8", 1),
        ("float64", 8),
    ],
)
def test_a_dtype_is_read_with_its_width_whatever_its_spelling(dtype, width):
    assert private("_dbytes")(dtype) == width


def test_an_fp32_vec_tile_named_the_pypto_way_is_sized_in_four_bytes(ascend):
    # the legalizer before this one read `pypto.DT_FP32` as two bytes, and answered (16, 1024): 393,216 B for six
    assert th.vec_tile(16, 1024, dims=(16, 1024), dtype="pypto.DT_FP32", live_buffers=6) == (8, 1024)


def test_the_n_alignment_of_the_file_is_used(this_box, monkeypatch):
    kirin = th.find_soc_spec(configs_dir=this_box, device="KirinX90")
    monkeypatch.setattr(th, "_spec", lambda: kirin)
    assert th.cube_tile((16, 16), (16, 16), (24, 24), dims=(16, 512, 512))[2] == [24, 24]  # a multiple of 8, not of 16


@pytest.mark.parametrize("dtype", ["bf16", "fp32", "int8"])
@pytest.mark.parametrize("dim_k", [16, 24, 512, 1024, 7168, 16384])
def test_whatever_is_asked_for_the_tile_that_comes_back_is_legal(this_box, dtype, dim_k):
    spec = th.find_soc_spec(configs_dir=this_box, device="Ascend910B4")
    b = private("_dbytes")(dtype)
    align_m, align_k, align_n = spec.alignment(dtype)
    asks = itertools.product(
        (1, 16, 17, 128, 512, 4096), (8, 16, 100, 512, 2048), (8, 16, 64, 128, 256, 1024)
    )
    shapes = ((16, 512), (512, 64), (16, 32768))
    for (m, k, n), (dim_m, dim_n) in itertools.product(asks, shapes):
        tile = th.cube_tile((m, m * 4), (k, k * 2), (n, n * 2), dims=(dim_m, dim_k, dim_n), dtype=dtype)
        (m0, m1), (k0, k1), (n0, n1) = tile
        assert m0 <= m1 and k0 <= k1 and n0 <= n1
        assert m1 % m0 == 0 and k1 % k0 == 0 and n1 % n0 == 0
        assert n0 % align_n == 0
        if dim_k % align_k == 0:  # else the tile is K's largest divisor, which pypto pads
            assert k0 % align_k == 0 and k1 % align_k == 0
        assert dim_k % k0 == 0 and dim_k % k1 == 0
        parts = buffers(tile, b, spec)
        assert all(part <= 1.0 for part in parts), (tile, dtype, dim_k, parts)


# ---- vector tiles -----------------------------------------------------------------------------------


def test_a_vec_tile_is_sized_by_the_ub_of_the_file(specs, monkeypatch):
    monkeypatch.setattr(th, "_spec", lambda: th.find_soc_spec(configs_dir=specs, device="Ascend910B4"))
    assert th.vec_tile(64, 1024, dims=(64, 1024), dtype="fp32", live_buffers=6) == (8, 1024)  # 196,608 B
    monkeypatch.setattr(th, "_spec", lambda: th.find_soc_spec(configs_dir=specs, device="KirinX90"))
    assert th.vec_tile(64, 1024, dims=(64, 1024), dtype="fp32", live_buffers=6) == (4, 1024)  # its UB is 131,072 B


def test_the_last_dim_moves_in_the_ub_blocks_of_the_file(this_box, tmp_path, monkeypatch):
    monkeypatch.setattr(th, "_spec", lambda: th.find_soc_spec(configs_dir=this_box, device="Ascend910B4"))
    assert th.vec_tile(1, 104, dims=(1, 1024), dtype="fp32") == (1, 104)  # blocks of 8 elements
    write(tmp_path, "A2A3.ini", ASCEND.replace("ubblock_size=32", "ubblock_size=64"))
    monkeypatch.setattr(th, "_spec", lambda: th.find_soc_spec(configs_dir=tmp_path, device="Ascend910B4"))
    assert th.vec_tile(1, 104, dims=(1, 1024), dtype="fp32") == (1, 96)  # blocks of 16 elements


def test_a_vec_tile_keeps_the_rank_of_its_output_and_shrinks_to_the_ub(ascend):
    assert th.vec_tile(16, 64, 64, dims=(16, 64, 512), dtype="bf16", live_buffers=6) == (16, 16, 64)  # 196,608 B
    assert th.vec_tile(16, 64, 64, dims=(16, 64, 512), dtype="bf16", live_buffers=3) == (16, 32, 64)
    assert th.vec_tile(4, dims=(16, 64)) == (4, 64)
    assert th.vec_tile(dims=()) == ()


def test_an_impossible_number_of_live_buffers_ends_on_the_smallest_aligned_tile(ascend):
    assert th.vec_tile(16, 64, 64, dims=(16, 64, 512), dtype="bf16", live_buffers=100000) == (1, 1, 16)


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("live", [1, 2, 4, 6, 10, 32])
def test_a_vec_tile_that_can_fit_is_inside_the_ub(this_box, dtype, live):
    spec = th.find_soc_spec(configs_dir=this_box, device="Ascend910B4")
    b = private("_dbytes")(dtype)
    for dims in ((16, 64), (16, 512), (64, 1024), (16, 64, 512), (128, 128, 128)):
        tile = th.vec_tile(*dims, dims=dims, dtype=dtype, live_buffers=live)
        assert len(tile) == len(dims) and all(1 <= t <= d for t, d in zip(tile, dims))
        size = b * live
        for t in tile:
            size *= t
        assert size <= spec.ub, (dims, dtype, live, tile)
        assert tile[-1] * b % spec.ub_block == 0


# ---- this box ---------------------------------------------------------------------------------------


def test_this_box_pypto_ships_its_own_spec_and_the_legalizer_reads_it():
    pytest.importorskip("pypto")
    pytest.importorskip("torch_npu")
    spec = th.find_soc_spec()
    assert spec.path.is_file() and spec.path.parent.name == "configs"
    assert min(spec.l0_a, spec.l0_b, spec.l0_c, spec.l1, spec.ub, spec.ub_block) > 0
    assert len(spec.alignment("bf16")) == 3
    private("_spec").cache_clear()
    (m0, _), (k0, _), (n0, _), b = *th.cube_tile((16, 16), (512, 512), (64, 64), dims=(16, 4096, 1024)), 2
    assert k0 * n0 * b <= spec.l0_b and m0 * k0 * b <= spec.l0_a
