# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Query and weight projection scheduling for fused Full Index."""

import pypto_pro.language as pl

try:
    from . import mega_qw_config as qw_config_ops
    from . import mega_qw_vector as qw_vf
    from . import mega_tiles as tiles
except ImportError:
    import mega_qw_config as qw_config_ops
    import mega_qw_vector as qw_vf
    import mega_tiles as tiles
ipqw_build_lut_vf = qw_vf.ipqw_build_lut_vf
ipqw_epilogue_vf = qw_vf.ipqw_epilogue_vf
make_layout_group = tiles.make_layout_group
make_untracked_group = tiles.make_untracked_group
make_valid_group = tiles.make_valid_group
make_vector_group = tiles.make_vector_group
qw_reduce_first_half = qw_vf.qw_reduce_first_half
qw_reduce_second_half = qw_vf.qw_reduce_second_half
AMAX_LEN = qw_config_ops.AMAX_LEN
BASE_M = qw_config_ops.BASE_M
D = qw_config_ops.D
DIM = qw_config_ops.DIM
DR = qw_config_ops.DR
HB_K = qw_config_ops.HB_K
HPB_K = qw_config_ops.HPB_K
K0 = qw_config_ops.K0
KW = qw_config_ops.KW
LUT_LEN = qw_config_ops.LUT_LEN
NWK = qw_config_ops.NWK
N_HEADS = qw_config_ops.N_HEADS
QLORA = qw_config_ops.QLORA
ROWS_RED = qw_config_ops.ROWS_RED
ROWS_VEC = qw_config_ops.ROWS_VEC
SK0 = qw_config_ops.SK0
SPLIT_W_TILES = qw_config_ops.SPLIT_W_TILES
SQ_ALL = qw_config_ops.SQ_ALL
WK0 = qw_config_ops.WK0
WSUB = qw_config_ops.WSUB
WSW = qw_config_ops.WSW


def _qw_step_6(data, h0, hpb_k, k_round, lh, q_acc, sw_k, wqb_nz, wqb_zn):
    """Execute the step phase in its original operation order."""
    head = h0 + lh
    beat = k_round * hpb_k + lh
    acc = q_acc[beat % 2]
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    pl.set_validshape(sw_k.current(), [SQ_ALL, D])
    pl.load(sw_k.current(), data.descale_wqb, [head * D, 0, 0], order=[1, 0])
    wqn0 = wqb_nz[0]
    wqz0 = wqb_zn[0]
    pl.set_validshape(wqn0, [D, KW])
    pl.load(wqn0, data.wqb, [head * D, 0], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    return pl.make_tuple(acc=acc, beat=beat, head=head, wqz0=wqz0)


def _qw_step_7(data, h0, hpb_k, k_round, lh, q_acc, sw_k, wqb_nz, wqb_zn):
    """Execute the step phase in its original operation order."""
    stage_record_1 = _qw_step_6(
        data, h0, hpb_k, k_round, lh, q_acc, sw_k, wqb_nz, wqb_zn
    )
    wqn1 = wqb_nz[1]
    wqz1 = wqb_zn[1]
    pl.set_validshape(wqn1, [D, KW])
    pl.load(
        wqn1,
        data.wqb,
        [stage_record_1.head * D, 256],
        l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
    )
    wqn2 = wqb_nz[2]
    wqz2 = wqb_zn[2]
    pl.set_validshape(wqn2, [D, KW])
    pl.load(
        wqn2,
        data.wqb,
        [stage_record_1.head * D, 512],
        l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep,
    )
    wqn3 = wqb_nz[3]
    return pl.make_tuple(
        acc=stage_record_1.acc,
        beat=stage_record_1.beat,
        head=stage_record_1.head,
        wqn3=wqn3,
        wqz0=stage_record_1.wqz0,
        wqz1=wqz1,
        wqz2=wqz2,
    )


def _qw_step_9(data, head, phase_7, scale_a_l0_ns, wqb_nz, wqb_zn, wqn3):
    """Execute the step phase in its original operation order."""
    wqz3 = wqb_zn[3]
    pl.set_validshape(wqn3, [D, KW])
    pl.load(wqn3, data.wqb, [head * D, 768], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    wqn4 = wqb_nz[4]
    wqz4 = wqb_zn[4]
    pl.set_validshape(wqn4, [D, KW])
    pl.load(wqn4, data.wqb, [head * D, 1024], l2_cache_mode=pl.TLoadL2Hint.NotAllocKeep)
    sa = scale_a_l0_ns[0]
    return pl.make_tuple(
        sa=sa, wqz1=phase_7.wqz1, wqz2=phase_7.wqz2, wqz3=wqz3, wqz4=wqz4
    )


def _qw_step_10(l0a_q_ns, l0b_q_ns, qr_l1, rows_q, sa, scale_b_l0_ns, sq_k, sw_k, wqz0):
    """Execute the step phase in its original operation order."""
    pl.move(sa, sq_k.current(), offset=[0, 0])
    l0b = l0b_q_ns[0]
    pl.move(l0b, wqz0, offset=[0, 0])
    l0a = l0a_q_ns[0]
    pl.set_validshape(l0a, [rows_q, K0])
    pl.move(l0a, qr_l1.current(), offset=[0, 0])
    sb = scale_b_l0_ns[0]
    pl.move(sb, sw_k.current(), offset=[0, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    return pl.make_tuple(l0a=l0a, l0b=l0b, sb=sb)


def _qw_step_11(
    acc, l0a_q_ns, l0b_q_ns, qr_l1, rows_q, sa, scale_b_l0_ns, sq_k, sw_k, wqz0
):
    """Execute the step phase in its original operation order."""
    stage_record_2 = _qw_step_10(
        l0a_q_ns, l0b_q_ns, qr_l1, rows_q, sa, scale_b_l0_ns, sq_k, sw_k, wqz0
    )
    pl.matmul_mx(acc, stage_record_2.l0a, stage_record_2.l0b, sa, stage_record_2.sb)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=3)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=6)
    return pl.make_tuple(
        l0a=stage_record_2.l0a, l0b=stage_record_2.l0b, sb=stage_record_2.sb
    )


def _qw_step_12(l0a_q_ns, l0b_q_ns, qr_l1, rows_q, scale_a_l0_ns, sq_k, wqz1):
    """Execute the step phase in its original operation order."""
    sa = scale_a_l0_ns[1]
    pl.move(sa, sq_k.current(), offset=[0, 8])
    l0b = l0b_q_ns[1]
    pl.move(l0b, wqz1, offset=[0, 0])
    l0a = l0a_q_ns[1]
    pl.set_validshape(l0a, [rows_q, K0])
    pl.move(l0a, qr_l1.current(), offset=[0, 256])
    return pl.make_tuple(l0a=l0a, l0b=l0b, sa=sa)


def _qw_step_13(acc, l0a, l0b, l0b_q_ns, sa, scale_a_l0_ns, scale_b_l0_ns, sq_k, sw_k):
    """Execute the step phase in its original operation order."""
    sb = scale_b_l0_ns[1]
    pl.move(sb, sw_k.current(), offset=[8, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=1)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=1)
    pl.matmul_mx_acc(acc, acc, l0a, l0b, sa, sb)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=3)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    sa = scale_a_l0_ns[0]
    pl.move(sa, sq_k.current(), offset=[0, 16])
    l0b = l0b_q_ns[0]
    return pl.make_tuple(l0b=l0b, sa=sa, sb=sb)


def _qw_step_14(l0a_q_ns, l0b, qr_l1, rows_q, scale_b_l0_ns, sw_k, wqz2):
    """Execute the step phase in its original operation order."""
    pl.move(l0b, wqz2, offset=[0, 0])
    l0a = l0a_q_ns[0]
    pl.set_validshape(l0a, [rows_q, K0])
    pl.move(l0a, qr_l1.current(), offset=[0, 512])
    sb = scale_b_l0_ns[0]
    pl.move(sb, sw_k.current(), offset=[16, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    return pl.make_tuple(l0a=l0a, sb=sb)


def _qw_step_15(acc, l0a, l0a_q_ns, l0b, l0b_q_ns, sa, sb, scale_a_l0_ns, sq_k, wqz3):
    """Execute the step phase in its original operation order."""
    pl.matmul_mx_acc(acc, acc, l0a, l0b, sa, sb)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=3)
    sa = scale_a_l0_ns[1]
    pl.move(sa, sq_k.current(), offset=[0, 24])
    l0b = l0b_q_ns[1]
    pl.move(l0b, wqz3, offset=[0, 0])
    l0a = l0a_q_ns[1]
    return pl.make_tuple(l0a=l0a, l0b=l0b, sa=sa)


def _qw_step_16(acc, l0a, l0b, qr_l1, rows_q, sa, scale_a_l0_ns, scale_b_l0_ns, sw_k):
    """Execute the step phase in its original operation order."""
    pl.set_validshape(l0a, [rows_q, K0])
    pl.move(l0a, qr_l1.current(), offset=[0, 768])
    sb = scale_b_l0_ns[1]
    pl.move(sb, sw_k.current(), offset=[24, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=1)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=1)
    pl.matmul_mx_acc(acc, acc, l0a, l0b, sa, sb)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=3)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    sa = scale_a_l0_ns[0]
    return pl.make_tuple(sa=sa, sb=sb)


def _qw_step_17(l0a_q_ns, l0b_q_ns, qr_l1, rows_q, sa, scale_b_l0_ns, sq_k, wqz4):
    """Execute the step phase in its original operation order."""
    pl.move(sa, sq_k.current(), offset=[0, 32])
    l0b = l0b_q_ns[0]
    pl.move(l0b, wqz4, offset=[0, 0])
    l0a = l0a_q_ns[0]
    pl.set_validshape(l0a, [rows_q, K0])
    pl.move(l0a, qr_l1.current(), offset=[0, 1024])
    sb = scale_b_l0_ns[0]
    return pl.make_tuple(l0a=l0a, l0b=l0b, sb=sb)


def _qw_step_18(config, hb_k, hpb_k, work):
    """Execute the step phase in its original operation order."""
    tile = work // hb_k
    hb = work % hb_k
    h0 = hb * hpb_k
    tile_row = tile * BASE_M
    rows_full = pl.min(BASE_M, config.t_live - tile_row)
    return pl.make_tuple(
        h0=h0, hb=hb, rows_full=rows_full, tile=tile, tile_row=tile_row
    )


def _qw_step_19(n_tiles, rows_full, w_start, work):
    """Execute the step phase in its original operation order."""
    rows_r = (rows_full + 15) // 16 * 16
    rows_q = pl.max((rows_full + 15) // 16 * 16, pl.min(32, n_tiles * 16))
    rows_vec = rows_q // 2
    k_round = work - w_start
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=7)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=7)
    return pl.make_tuple(
        k_round=k_round, rows_q=rows_q, rows_r=rows_r, rows_vec=rows_vec
    )


def _qw_step_20(descale_qr, qr, qr_l1, rows_full, sq_k, tile_row):
    """Execute the step phase in its original operation order."""
    pl.set_validshape(qr_l1.current(), [rows_full, QLORA])
    pl.load(qr_l1.current(), qr, [tile_row, 0])
    pl.set_validshape(sq_k.current(), [rows_full, SQ_ALL])
    pl.load(sq_k.current(), descale_qr, [tile_row, 0, 0], order=[0, 1])
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=3)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=6)


def _qw_step_21():
    """Execute the step phase in its original operation order."""
    a_sq = 327680
    a_sw = 332800
    a_wqb = [163840, 196608, 229376, 262144, 294912]
    wqb_ids = [2, 17, 28, 11, 12]
    a_x = [337920, 370688]
    a_ww = [403456, 411648]
    a_wwk = 419840
    a_xk = 440320
    qr_l1 = make_valid_group(
        [BASE_M, QLORA], pl.DT_FP8E4M3FN, pl.MemorySpace.Mat, pl.NZ, [-1, -1], 0, [0]
    )
    sq_k = make_valid_group(
        [BASE_M, SQ_ALL], pl.DT_FP8E8M0, pl.MemorySpace.Mat, pl.ZZ, [-1, -1], a_sq, [1]
    )
    return pl.make_tuple(
        a_sw=a_sw,
        a_wqb=a_wqb,
        a_ww=a_ww,
        a_wwk=a_wwk,
        a_x=a_x,
        a_xk=a_xk,
        qr_l1=qr_l1,
        sq_k=sq_k,
        wqb_ids=wqb_ids,
    )


def _qw_step_23():
    """Execute the step phase in its original operation order."""
    projected_record_1 = _qw_step_21()
    phase_21 = projected_record_1
    wqb_nz = make_valid_group(
        [D, KW],
        pl.DT_FP8E4M3FN,
        pl.MemorySpace.Mat,
        pl.NZ,
        [-1, -1],
        projected_record_1.a_wqb,
        phase_21.wqb_ids,
    )
    wqb_zn = make_valid_group(
        [KW, D],
        pl.DT_FP8E4M3FN,
        pl.MemorySpace.Mat,
        pl.ZN,
        [-1, -1],
        projected_record_1.a_wqb,
        phase_21.wqb_ids,
    )
    return pl.make_tuple(
        a_sw=projected_record_1.a_sw,
        a_ww=projected_record_1.a_ww,
        a_wwk=projected_record_1.a_wwk,
        a_x=phase_21.a_x,
        a_xk=phase_21.a_xk,
        qr_l1=phase_21.qr_l1,
        sq_k=phase_21.sq_k,
        wqb_nz=wqb_nz,
        wqb_zn=wqb_zn,
    )


def _qw_step_25():
    """Execute the step phase in its original operation order."""
    projected_record_2 = _qw_step_23()
    phase_23 = projected_record_2
    sw_k = make_valid_group(
        [SQ_ALL, D],
        pl.DT_FP8E8M0,
        pl.MemorySpace.Mat,
        pl.NN,
        [-1, -1],
        projected_record_2.a_sw,
        [3],
    )
    x_l1 = make_valid_group(
        [BASE_M, WK0],
        pl.DT_BF16,
        pl.MemorySpace.Mat,
        pl.NZ,
        [-1, -1],
        projected_record_2.a_x,
        [4, 30],
    )
    return pl.make_tuple(
        a_ww=projected_record_2.a_ww,
        a_wwk=projected_record_2.a_wwk,
        a_xk=phase_23.a_xk,
        qr_l1=phase_23.qr_l1,
        sq_k=phase_23.sq_k,
        sw_k=sw_k,
        wqb_nz=phase_23.wqb_nz,
        wqb_zn=phase_23.wqb_zn,
        x_l1=x_l1,
    )


def _qw_step_27():
    """Execute the step phase in its original operation order."""
    projected_record_3 = _qw_step_25()
    phase_25 = projected_record_3
    ww_nz = make_layout_group(
        [N_HEADS, WK0],
        pl.DT_BF16,
        pl.MemorySpace.Mat,
        pl.NZ,
        projected_record_3.a_ww,
        [5, 31],
    )
    ww_zn = make_layout_group(
        [WK0, N_HEADS],
        pl.DT_BF16,
        pl.MemorySpace.Mat,
        pl.ZN,
        projected_record_3.a_ww,
        [5, 31],
    )
    return pl.make_tuple(
        a_wwk=projected_record_3.a_wwk,
        a_xk=projected_record_3.a_xk,
        qr_l1=projected_record_3.qr_l1,
        sq_k=phase_25.sq_k,
        sw_k=phase_25.sw_k,
        wqb_nz=phase_25.wqb_nz,
        wqb_zn=phase_25.wqb_zn,
        ww_nz=ww_nz,
        ww_zn=ww_zn,
        x_l1=phase_25.x_l1,
    )


def _qw_step_29():
    """Execute the step phase in its original operation order."""
    projected_record_4 = _qw_step_27()
    phase_27 = projected_record_4
    xk_l1 = make_valid_group(
        [BASE_M, WSW],
        pl.DT_BF16,
        pl.MemorySpace.Mat,
        pl.NZ,
        [-1, -1],
        projected_record_4.a_xk,
        [25],
    )
    wwk_nz = make_layout_group(
        [N_HEADS, WSW],
        pl.DT_BF16,
        pl.MemorySpace.Mat,
        pl.NZ,
        projected_record_4.a_wwk,
        [26],
    )
    return pl.make_tuple(
        a_wwk=projected_record_4.a_wwk,
        qr_l1=projected_record_4.qr_l1,
        sq_k=projected_record_4.sq_k,
        sw_k=phase_27.sw_k,
        wqb_nz=phase_27.wqb_nz,
        wqb_zn=phase_27.wqb_zn,
        ww_nz=phase_27.ww_nz,
        ww_zn=phase_27.ww_zn,
        wwk_nz=wwk_nz,
        x_l1=phase_27.x_l1,
        xk_l1=xk_l1,
    )


def _qw_step_31():
    """Execute the step phase in its original operation order."""
    projected_record_5 = _qw_step_29()
    phase_29 = projected_record_5
    wwk_zn = make_layout_group(
        [WSW, N_HEADS],
        pl.DT_BF16,
        pl.MemorySpace.Mat,
        pl.ZN,
        projected_record_5.a_wwk,
        [26],
    )
    _l0a_q = make_layout_group(
        [BASE_M, K0], pl.DT_FP8E4M3FN, pl.MemorySpace.Left, pl.NZ, 0, [6, 18]
    )
    return pl.make_tuple(
        qr_l1=projected_record_5.qr_l1,
        sq_k=projected_record_5.sq_k,
        sw_k=projected_record_5.sw_k,
        wqb_nz=phase_29.wqb_nz,
        wqb_zn=phase_29.wqb_zn,
        ww_nz=phase_29.ww_nz,
        ww_zn=phase_29.ww_zn,
        wwk_nz=phase_29.wwk_nz,
        wwk_zn=wwk_zn,
        x_l1=phase_29.x_l1,
        xk_l1=phase_29.xk_l1,
    )


def _qw_step_33():
    """Execute the step phase in its original operation order."""
    projected_record_6 = _qw_step_31()
    phase_31 = projected_record_6
    _l0b_q = make_layout_group(
        [K0, D], pl.DT_FP8E4M3FN, pl.MemorySpace.Right, pl.ZN, 0, [7, 19]
    )
    l0a_q_ns = make_untracked_group(
        [BASE_M, K0], pl.DT_FP8E4M3FN, pl.MemorySpace.Left, pl.NZ, 0, 2
    )
    return pl.make_tuple(
        l0a_q_ns=l0a_q_ns,
        qr_l1=projected_record_6.qr_l1,
        sq_k=projected_record_6.sq_k,
        sw_k=projected_record_6.sw_k,
        wqb_nz=projected_record_6.wqb_nz,
        wqb_zn=phase_31.wqb_zn,
        ww_nz=phase_31.ww_nz,
        ww_zn=phase_31.ww_zn,
        wwk_nz=phase_31.wwk_nz,
        wwk_zn=phase_31.wwk_zn,
        x_l1=phase_31.x_l1,
        xk_l1=phase_31.xk_l1,
    )


def _qw_step_35():
    """Execute the step phase in its original operation order."""
    projected_record_7 = _qw_step_33()
    phase_33 = projected_record_7
    l0b_q_ns = make_untracked_group(
        [K0, D], pl.DT_FP8E4M3FN, pl.MemorySpace.Right, pl.ZN, 0, 2
    )
    return pl.make_tuple(
        l0a_q_ns=projected_record_7.l0a_q_ns,
        l0b_q_ns=l0b_q_ns,
        qr_l1=projected_record_7.qr_l1,
        sq_k=projected_record_7.sq_k,
        sw_k=projected_record_7.sw_k,
        wqb_nz=phase_33.wqb_nz,
        wqb_zn=phase_33.wqb_zn,
        ww_nz=phase_33.ww_nz,
        ww_zn=phase_33.ww_zn,
        wwk_nz=phase_33.wwk_nz,
        wwk_zn=phase_33.wwk_zn,
        x_l1=phase_33.x_l1,
        xk_l1=phase_33.xk_l1,
    )


def _phase_qw_step_39_1():
    """Execute a bounded phase without changing operation order."""
    projected_record_9 = _qw_step_35()
    phase_35 = projected_record_9
    _projected_record_1 = make_layout_group(
        [BASE_M, SK0],
        pl.DT_FP8E8M0,
        pl.MemorySpace.ScaleLeft,
        pl.ZZ,
        [0, 2048],
        [8, 20],
    )
    projected_record_10 = pl.make_tuple(
        sw_k=phase_35.sw_k,
        wqb_nz=phase_35.wqb_nz,
        wqb_zn=phase_35.wqb_zn,
        ww_nz=phase_35.ww_nz,
        ww_zn=phase_35.ww_zn,
        wwk_nz=phase_35.wwk_nz,
        wwk_zn=phase_35.wwk_zn,
        x_l1=phase_35.x_l1,
        xk_l1=phase_35.xk_l1,
    )
    phase_37 = projected_record_10
    _scale_b_l0 = make_layout_group(
        [SK0, D], pl.DT_FP8E8M0, pl.MemorySpace.ScaleRight, pl.NN, [0, 2048], [9, 21]
    )
    scale_a_l0_ns = make_untracked_group(
        [BASE_M, SK0], pl.DT_FP8E8M0, pl.MemorySpace.ScaleLeft, pl.ZZ, [0, 2048], 2
    )
    return pl.make_tuple(
        phase_35=phase_35,
        phase_37=phase_37,
        projected_record_9=projected_record_9,
        scale_a_l0_ns=scale_a_l0_ns,
    )


def _qw_step_39():
    """Execute the step phase in its original operation order."""
    native_result_1 = _phase_qw_step_39_1()
    return pl.make_tuple(
        l0a_q_ns=native_result_1.projected_record_9.l0a_q_ns,
        l0b_q_ns=native_result_1.projected_record_9.l0b_q_ns,
        qr_l1=native_result_1.projected_record_9.qr_l1,
        scale_a_l0_ns=native_result_1.scale_a_l0_ns,
        sq_k=native_result_1.projected_record_9.sq_k,
        sw_k=native_result_1.phase_35.sw_k,
        wqb_nz=native_result_1.phase_35.wqb_nz,
        wqb_zn=native_result_1.phase_35.wqb_zn,
        ww_nz=native_result_1.phase_35.ww_nz,
        ww_zn=native_result_1.phase_37.ww_zn,
        wwk_nz=native_result_1.phase_37.wwk_nz,
        wwk_zn=native_result_1.phase_37.wwk_zn,
        x_l1=native_result_1.phase_37.x_l1,
        xk_l1=native_result_1.phase_37.xk_l1,
    )


def _qw_step_42(phase_39):
    """Execute the step phase in its original operation order."""
    scale_b_l0_ns = make_untracked_group(
        [SK0, D], pl.DT_FP8E8M0, pl.MemorySpace.ScaleRight, pl.NN, [0, 2048], 2
    )
    q_acc = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_M, D],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
        ),
        addrs=[0, 65536],
        mutex_ids=[10, 29],
    )
    return pl.make_tuple(
        q_acc=q_acc,
        scale_b_l0_ns=scale_b_l0_ns,
        sq_k=phase_39.sq_k,
        sw_k=phase_39.sw_k,
        wqb_nz=phase_39.wqb_nz,
        wqb_zn=phase_39.wqb_zn,
        ww_nz=phase_39.ww_nz,
        ww_zn=phase_39.ww_zn,
        wwk_nz=phase_39.wwk_nz,
        wwk_zn=phase_39.wwk_zn,
        x_l1=phase_39.x_l1,
        xk_l1=phase_39.xk_l1,
    )


def _qw_step_44(phase_39):
    """Execute the step phase in its original operation order."""
    projected_record_11 = _qw_step_42(phase_39)
    phase_42 = projected_record_11
    l0a_w = make_layout_group(
        [BASE_M, WK0], pl.DT_BF16, pl.MemorySpace.Left, pl.NZ, 32768, [18]
    )
    return pl.make_tuple(
        l0a_w=l0a_w,
        q_acc=projected_record_11.q_acc,
        scale_b_l0_ns=projected_record_11.scale_b_l0_ns,
        sq_k=projected_record_11.sq_k,
        sw_k=projected_record_11.sw_k,
        wqb_nz=phase_42.wqb_nz,
        wqb_zn=phase_42.wqb_zn,
        ww_nz=phase_42.ww_nz,
        ww_zn=phase_42.ww_zn,
        wwk_nz=phase_42.wwk_nz,
        wwk_zn=phase_42.wwk_zn,
        x_l1=phase_42.x_l1,
        xk_l1=phase_42.xk_l1,
    )


def _qw_step_48(phase_44):
    """Execute the step phase in its original operation order."""
    projected_record_2 = make_layout_group(
        [WK0, N_HEADS], pl.DT_BF16, pl.MemorySpace.Right, pl.ZN, 32768, [19]
    )
    projected_record_13 = pl.make_tuple(
        l0b_w=projected_record_2,
        sw_k=phase_44.sw_k,
        wqb_nz=phase_44.wqb_nz,
        wqb_zn=phase_44.wqb_zn,
        ww_nz=phase_44.ww_nz,
        ww_zn=phase_44.ww_zn,
        wwk_nz=phase_44.wwk_nz,
        wwk_zn=phase_44.wwk_zn,
        x_l1=phase_44.x_l1,
        xk_l1=phase_44.xk_l1,
    )
    phase_46 = projected_record_13
    l0a_wk = make_layout_group(
        [BASE_M, WSUB], pl.DT_BF16, pl.MemorySpace.Left, pl.NZ, 32768, [18]
    )
    l0b_wk = make_layout_group(
        [WSUB, N_HEADS], pl.DT_BF16, pl.MemorySpace.Right, pl.ZN, 32768, [19]
    )
    return pl.make_tuple(
        l0a_wk=l0a_wk,
        l0b_w=projected_record_2,
        l0b_wk=l0b_wk,
        sw_k=phase_44.sw_k,
        wqb_nz=phase_44.wqb_nz,
        wqb_zn=phase_44.wqb_zn,
        ww_nz=phase_46.ww_nz,
        ww_zn=phase_46.ww_zn,
        wwk_nz=phase_46.wwk_nz,
        wwk_zn=phase_46.wwk_zn,
        x_l1=phase_46.x_l1,
        xk_l1=phase_46.xk_l1,
    )


def _qw_step_50(phase_44):
    """Execute the step phase in its original operation order."""
    projected_record_14 = _qw_step_48(phase_44)
    phase_48 = projected_record_14
    w_acc = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_M, N_HEADS],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            compact=0,
        ),
        addrs=131072,
        mutex_ids=[13],
    )
    return pl.make_tuple(
        l0a_wk=projected_record_14.l0a_wk,
        l0b_w=projected_record_14.l0b_w,
        l0b_wk=projected_record_14.l0b_wk,
        sw_k=projected_record_14.sw_k,
        w_acc=w_acc,
        wqb_nz=phase_48.wqb_nz,
        wqb_zn=phase_48.wqb_zn,
        ww_nz=phase_48.ww_nz,
        ww_zn=phase_48.ww_zn,
        wwk_nz=phase_48.wwk_nz,
        wwk_zn=phase_48.wwk_zn,
        x_l1=phase_48.x_l1,
        xk_l1=phase_48.xk_l1,
    )


def _qw_step_53(n_tiles, phase_50):
    """Execute the step phase in its original operation order."""
    split_w = n_tiles <= SPLIT_W_TILES
    return pl.make_tuple(
        split_w=split_w,
        wwk_nz=phase_50.wwk_nz,
        wwk_zn=phase_50.wwk_zn,
        x_l1=phase_50.x_l1,
        xk_l1=phase_50.xk_l1,
    )


def _qw_step_54(core_id, n_tiles, num_cores):
    """Execute the step phase in its original operation order."""
    hb_k = HB_K
    hpb_k = HPB_K
    n_work = n_tiles * hb_k
    chunk = (n_work + num_cores - 1) // num_cores
    w_start = core_id * chunk
    return pl.make_tuple(
        chunk=chunk, hb_k=hb_k, hpb_k=hpb_k, n_work=n_work, w_start=w_start
    )


def _qw_step_55(split_w):
    """Execute the step phase in its original operation order."""
    if split_w:
        pl.system.bar_all()
        pl.system.set_cross_core(
            pipe=pl.PipeType.FIX, event_id=4, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
        )
        pl.system.wait_cross_core(
            pipe=pl.PipeType.S, event_id=4, sync_mode=pl.CrossCoreSyncMode.INTER_BLOCK
        )
        pl.system.set_cross_core(
            pipe=pl.PipeType.MTE3,
            event_id=5,
            sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK,
        )


def _qw_step_56(hb_k, hpb_k, work):
    """Execute the step phase in its original operation order."""
    tile = work // hb_k
    hb = work % hb_k
    h0 = hb * hpb_k
    tile_row = tile * BASE_M
    return pl.make_tuple(h0=h0, hb=hb, tile=tile, tile_row=tile_row)


def _qw_step_57(band, config, workspace, wred_band):
    """Execute the step phase in its original operation order."""
    row0 = band * ROWS_RED
    rows_here = pl.min(ROWS_RED, config.t_live - row0)
    b0 = wred_band[0]
    pl.set_validshape(b0, [rows_here, N_HEADS])
    pl.load(b0, workspace, [0 * config.t_live + row0, 0])
    b1 = wred_band[1]
    pl.set_validshape(b1, [rows_here, N_HEADS])
    pl.load(b1, workspace, [1 * config.t_live + row0, 0])
    b2 = wred_band[2]
    pl.set_validshape(b2, [rows_here, N_HEADS])
    return pl.make_tuple(b0=b0, b1=b1, b2=b2, row0=row0, rows_here=rows_here)


def _qw_step_58(b2, config, row0, rows_here, workspace, wred_band):
    """Execute the step phase in its original operation order."""
    pl.load(b2, workspace, [2 * config.t_live + row0, 0])
    b3 = wred_band[3]
    pl.set_validshape(b3, [rows_here, N_HEADS])
    pl.load(b3, workspace, [3 * config.t_live + row0, 0])
    b4 = wred_band[4]
    pl.set_validshape(b4, [rows_here, N_HEADS])
    pl.load(b4, workspace, [4 * config.t_live + row0, 0])
    b5 = wred_band[5]
    pl.set_validshape(b5, [rows_here, N_HEADS])
    pl.load(b5, workspace, [5 * config.t_live + row0, 0])
    return pl.make_tuple(b3=b3, b4=b4, b5=b5)


def _phase_qw_step_59_step_1_2(band, config, workspace, wred_band):
    """Execute a bounded phase without changing operation order."""
    stage_record_16 = _qw_step_57(band, config, workspace, wred_band)
    stage_record_17 = _qw_step_58(
        stage_record_16.b2,
        config,
        stage_record_16.row0,
        stage_record_16.rows_here,
        workspace,
        wred_band,
    )
    b6 = wred_band[6]
    pl.set_validshape(b6, [stage_record_16.rows_here, N_HEADS])
    return pl.make_tuple(
        b0=stage_record_16.b0,
        b1=stage_record_16.b1,
        b2=stage_record_16.b2,
        b3=stage_record_17.b3,
        b4=stage_record_17.b4,
        b5=stage_record_17.b5,
        b6=b6,
        row0=stage_record_16.row0,
        rows_here=stage_record_16.rows_here,
    )


def _phase_qw_step_59_step_1_3(config, core_id, num_cores, sub):
    """Execute a bounded phase without changing operation order."""
    pl.system.wait_cross_core(
        pipe=pl.PipeType.S, event_id=5, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK
    )
    worker = core_id * pl.get_subblock_num() + sub
    n_aiv = num_cores * pl.get_subblock_num()
    n_bands = (config.t_live + ROWS_RED - 1) // ROWS_RED
    return pl.make_tuple(n_aiv=n_aiv, n_bands=n_bands, worker=worker)


def _phase_phase_qw_step_59_step_1_4_1(band, config, workspace, wred_band):
    """Execute a bounded phase without changing operation order."""
    native_result_2 = _phase_qw_step_59_step_1_2(band, config, workspace, wred_band)
    pl.load(
        native_result_2.b6, workspace, [6 * config.t_live + native_result_2.row0, 0]
    )
    b7 = wred_band[7]
    pl.set_validshape(b7, [native_result_2.rows_here, N_HEADS])
    pl.load(b7, workspace, [7 * config.t_live + native_result_2.row0, 0])
    b8 = wred_band[8]
    pl.set_validshape(b8, [native_result_2.rows_here, N_HEADS])
    pl.load(b8, workspace, [8 * config.t_live + native_result_2.row0, 0])
    b9 = wred_band[9]
    pl.set_validshape(b9, [native_result_2.rows_here, N_HEADS])
    pl.load(b9, workspace, [9 * config.t_live + native_result_2.row0, 0])
    b10 = wred_band[10]
    return pl.make_tuple(b10=b10, b7=b7, b8=b8, b9=b9, native_result_2=native_result_2)


def _phase_qw_step_59_step_1_4(
    config, n_aiv, native_result_3, w, workspace, wred_acc, wred_band
):
    """Execute a bounded phase without changing operation order."""
    for band in pl.range(native_result_3.worker, native_result_3.n_bands, n_aiv):
        native_result_1 = _phase_phase_qw_step_59_step_1_4_1(
            band, config, workspace, wred_band
        )
        b10 = native_result_1.b10
        b7 = native_result_1.b7
        b8 = native_result_1.b8
        b9 = native_result_1.b9
        native_result_2 = native_result_1.native_result_2
        pl.set_validshape(b10, [native_result_2.rows_here, N_HEADS])
        pl.load(b10, workspace, [10 * config.t_live + native_result_2.row0, 0])
        b11 = wred_band[11]
        pl.set_validshape(b11, [native_result_2.rows_here, N_HEADS])
        pl.load(b11, workspace, [11 * config.t_live + native_result_2.row0, 0])
        b12 = wred_band[12]
        pl.set_validshape(b12, [native_result_2.rows_here, N_HEADS])
        pl.load(b12, workspace, [12 * config.t_live + native_result_2.row0, 0])
        b13 = wred_band[13]
        pl.set_validshape(b13, [native_result_2.rows_here, N_HEADS])
        pl.load(b13, workspace, [13 * config.t_live + native_result_2.row0, 0])
        b14 = wred_band[14]
        pl.set_validshape(b14, [native_result_2.rows_here, N_HEADS])
        pl.load(b14, workspace, [14 * config.t_live + native_result_2.row0, 0])
        b15 = wred_band[15]
        pl.set_validshape(b15, [native_result_2.rows_here, N_HEADS])
        pl.load(b15, workspace, [15 * config.t_live + native_result_2.row0, 0])
        acc = wred_acc.current()
        pl.set_validshape(acc, [native_result_2.rows_here, N_HEADS])
        qw_reduce_first_half(
            native_result_2.b0,
            native_result_2.b1,
            native_result_2.b2,
            native_result_2.b3,
            native_result_2.b4,
            native_result_2.b5,
            native_result_2.b6,
            b7,
            acc,
        )
        qw_reduce_second_half(b8, b9, b10, b11, b12, b13, b14, b15, acc)
        pl.store(w, acc, [native_result_2.row0, 0])


def _qw_step_59_step_1(
    config, core_id, num_cores, sub, w, workspace, wred_acc, wred_band
):
    """Execute the step phase in its original operation order."""
    native_result_3 = _phase_qw_step_59_step_1_3(config, core_id, num_cores, sub)
    _phase_qw_step_59_step_1_4(
        config,
        native_result_3.n_aiv,
        native_result_3,
        w,
        workspace,
        wred_acc,
        wred_band,
    )


def _qw_step_59(config, core_id, num_cores, sub, w, workspace, wred_acc, wred_band):
    """Execute the step phase in its original operation order."""
    _qw_step_59_step_1(
        config, core_id, num_cores, sub, w, workspace, wred_acc, wred_band
    )


def _qw_step_60():
    """Execute the step phase in its original operation order."""
    q_ub = make_vector_group([ROWS_VEC, D // 2], pl.DT_UINT8, [65536, 69632], [16, 17])
    _dsc_all = make_vector_group([ROWS_VEC, N_HEADS], pl.DT_INT32, 73728, [18])
    amax_ub = make_vector_group([1, AMAX_LEN], pl.DT_FP32, 81920, [20])
    off_ub = make_vector_group([1, AMAX_LEN], pl.DT_INT32, 82944, [21])
    cos_ub = make_vector_group([ROWS_VEC, DR], pl.DT_FP32, 83968, [22])
    return pl.make_tuple(amax_ub=amax_ub, cos_ub=cos_ub, off_ub=off_ub, q_ub=q_ub)


def _qw_step_61():
    """Execute the step phase in its original operation order."""
    stage_record_18 = _qw_step_60()
    sin_ub = make_vector_group([ROWS_VEC, DR], pl.DT_FP32, 100352, [23])
    dsc2 = make_vector_group([ROWS_VEC, 8], pl.DT_INT32, 116736, [19])
    lut_ub = make_vector_group([1, LUT_LEN], pl.DT_INT32, 118784, [24])
    wred_acc = make_vector_group([ROWS_RED, N_HEADS], pl.DT_FP32, 131072, [27])
    return pl.make_tuple(
        amax_ub=stage_record_18.amax_ub,
        cos_ub=stage_record_18.cos_ub,
        dsc2=dsc2,
        lut_ub=lut_ub,
        off_ub=stage_record_18.off_ub,
        q_ub=stage_record_18.q_ub,
        sin_ub=sin_ub,
        wred_acc=wred_acc,
    )


def _qw_step_63():
    """Execute the step phase in its original operation order."""
    projected_record_15 = _qw_step_61()
    phase_61 = projected_record_15
    wred_band = make_vector_group(
        [ROWS_RED, N_HEADS],
        pl.DT_FP32,
        [
            139264,
            139520,
            139776,
            140032,
            140288,
            140544,
            140800,
            141056,
            141312,
            141568,
            141824,
            142080,
            142336,
            142592,
            142848,
            143104,
        ],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    )
    pl.set_validshape(projected_record_15.lut_ub.current(), [1, LUT_LEN])
    ipqw_build_lut_vf(projected_record_15.lut_ub.current())
    return pl.make_tuple(
        amax_ub=projected_record_15.amax_ub,
        cos_ub=projected_record_15.cos_ub,
        dsc2=projected_record_15.dsc2,
        lut_ub=projected_record_15.lut_ub,
        off_ub=phase_61.off_ub,
        q_ub=phase_61.q_ub,
        sin_ub=phase_61.sin_ub,
        wred_acc=phase_61.wred_acc,
        wred_band=wred_band,
    )


def _qw_step_66(n_tiles):
    """Execute the step phase in its original operation order."""
    sub = pl.get_subblock_idx()
    split_w = n_tiles <= SPLIT_W_TILES
    hb_k = HB_K
    hpb_k = HPB_K
    n_work = n_tiles * hb_k
    return pl.make_tuple(
        hb_k=hb_k, hpb_k=hpb_k, n_work=n_work, split_w=split_w, sub=sub
    )


def _qw_step_67(config, data):
    """Execute the step phase in its original operation order."""
    x = pl.make_tensor(data.x_ptr, [config.t_live, DIM], dtype=pl.DT_BF16)
    qr = pl.make_tensor(data.qr_ptr, [config.t_live, QLORA], dtype=pl.DT_FP8E4M3FN)
    descale_qr = pl.make_tensor(
        data.descale_qr_ptr, [config.t_live, 20, 2], dtype=pl.DT_FP8E8M0
    )
    rope_sin = pl.make_tensor(data.rope_sin_ptr, [config.t_live, DR], dtype=pl.DT_FP32)
    rope_cos = pl.make_tensor(
        config.rope_cos_ptr, [config.t_live, DR], dtype=pl.DT_FP32
    )
    n_tiles = 1
    ws_rows = HB_K * config.t_live
    w = pl.make_tensor(config.w_ptr, [config.t_live, N_HEADS], dtype=pl.DT_FP32)
    workspace = pl.make_tensor(
        config.workspace_ptr, [ws_rows, N_HEADS], dtype=pl.DT_FP32
    )
    num_cores = pl.get_block_num()
    return pl.make_tuple(
        descale_qr=descale_qr,
        n_tiles=n_tiles,
        num_cores=num_cores,
        qr=qr,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        w=w,
        workspace=workspace,
        x=x,
    )


def _qw_step_69(config, data):
    """Execute the step phase in its original operation order."""
    projected_record_16 = _qw_step_67(config, data)
    phase_67 = projected_record_16
    core_id = pl.get_block_idx() // pl.get_subblock_num()
    q2 = pl.make_tensor(
        config.q_ptr, [config.t_live, N_HEADS * (D // 2)], dtype=pl.DT_UINT8
    )
    dq_i32 = pl.make_tensor(
        config.descale_q_ptr, [config.t_live, N_HEADS], dtype=pl.DT_INT32
    )
    cv_ub = make_vector_group([ROWS_VEC, D], pl.DT_FP32, [0, 32768], [14, 15])
    return pl.make_tuple(
        core_id=core_id,
        cv_ub=cv_ub,
        descale_qr=projected_record_16.descale_qr,
        dq_i32=dq_i32,
        n_tiles=projected_record_16.n_tiles,
        num_cores=projected_record_16.num_cores,
        q2=q2,
        qr=projected_record_16.qr,
        rope_cos=phase_67.rope_cos,
        rope_sin=phase_67.rope_sin,
        w=phase_67.w,
        workspace=phase_67.workspace,
        x=phase_67.x,
    )


def _phase_run_qw_phase_5(
    data, h0, hpb_k, k_round, lh, q_acc, scale_a_l0_ns, sw_k, wqb_nz, wqb_zn
):
    """Execute a bounded phase without changing operation order."""
    phase_7 = _qw_step_7(data, h0, hpb_k, k_round, lh, q_acc, sw_k, wqb_nz, wqb_zn)
    stage_record_32 = pl.make_tuple(
        acc=phase_7.acc,
        beat=phase_7.beat,
        head=phase_7.head,
        wqn3=phase_7.wqn3,
        wqz0=phase_7.wqz0,
    )
    stage_record_33 = _qw_step_9(
        data,
        stage_record_32.head,
        phase_7,
        scale_a_l0_ns,
        wqb_nz,
        wqb_zn,
        stage_record_32.wqn3,
    )
    return pl.make_tuple(
        acc=stage_record_32.acc,
        beat=stage_record_32.beat,
        sa=stage_record_33.sa,
        stage_record_33=stage_record_33,
        wqz0=stage_record_32.wqz0,
        wqz1=stage_record_33.wqz1,
        wqz2=stage_record_33.wqz2,
        wqz3=stage_record_33.wqz3,
    )


def _phase_run_qw_phase_6(
    l0a_q_ns, l0b_q_ns, native_result_5, qr_l1, rows_q, scale_b_l0_ns, sq_k, sw_k
):
    """Execute a bounded phase without changing operation order."""
    stage_record_34 = _qw_step_11(
        native_result_5.acc,
        l0a_q_ns,
        l0b_q_ns,
        qr_l1,
        rows_q,
        native_result_5.sa,
        scale_b_l0_ns,
        sq_k,
        sw_k,
        native_result_5.wqz0,
    )
    return pl.make_tuple(
        acc=native_result_5.acc,
        beat=native_result_5.beat,
        stage_record_34=stage_record_34,
        wqz1=native_result_5.wqz1,
        wqz2=native_result_5.wqz2,
        wqz3=native_result_5.wqz3,
        wqz4=native_result_5.stage_record_33.wqz4,
    )


def _phase_run_qw_phase_7(
    l0a_q_ns, l0b_q_ns, native_result_5, qr_l1, rows_q, scale_b_l0_ns, sq_k, sw_k
):
    """Execute a bounded phase without changing operation order."""
    native_result_6 = _phase_run_qw_phase_6(
        l0a_q_ns, l0b_q_ns, native_result_5, qr_l1, rows_q, scale_b_l0_ns, sq_k, sw_k
    )
    return pl.make_tuple(
        acc=native_result_6.acc,
        beat=native_result_6.beat,
        wqz1=native_result_6.wqz1,
        wqz2=native_result_6.wqz2,
        wqz3=native_result_6.wqz3,
        wqz4=native_result_6.wqz4,
    )


def _phase_run_qw_phase_8(
    acc, l0b_q_ns, scale_a_l0_ns, scale_b_l0_ns, sq_k, stage_record_35, sw_k
):
    """Execute a bounded phase without changing operation order."""
    l0b = stage_record_35.l0b
    sa = stage_record_35.sa
    stage_record_36 = _qw_step_13(
        acc,
        stage_record_35.l0a,
        l0b,
        l0b_q_ns,
        sa,
        scale_a_l0_ns,
        scale_b_l0_ns,
        sq_k,
        sw_k,
    )
    l0b = stage_record_36.l0b
    sa = stage_record_36.sa
    return pl.make_tuple(l0b=l0b, sa=sa)


def _phase_run_qw_phase_9(
    l0a_q_ns,
    l0b_q_ns,
    native_result_5,
    qr_l1,
    rows_q,
    scale_a_l0_ns,
    scale_b_l0_ns,
    sq_k,
    sw_k,
):
    """Execute a bounded phase without changing operation order."""
    native_result_7 = _phase_run_qw_phase_7(
        l0a_q_ns, l0b_q_ns, native_result_5, qr_l1, rows_q, scale_b_l0_ns, sq_k, sw_k
    )
    stage_record_35 = _qw_step_12(
        l0a_q_ns, l0b_q_ns, qr_l1, rows_q, scale_a_l0_ns, sq_k, native_result_7.wqz1
    )
    native_result_8 = _phase_run_qw_phase_8(
        native_result_7.acc,
        l0b_q_ns,
        scale_a_l0_ns,
        scale_b_l0_ns,
        sq_k,
        stage_record_35,
        sw_k,
    )
    stage_record_37 = _qw_step_14(
        l0a_q_ns,
        native_result_8.l0b,
        qr_l1,
        rows_q,
        scale_b_l0_ns,
        sw_k,
        native_result_7.wqz2,
    )
    return pl.make_tuple(
        acc=native_result_7.acc,
        beat=native_result_7.beat,
        l0b=native_result_8.l0b,
        sa=native_result_8.sa,
        stage_record_37=stage_record_37,
        wqz3=native_result_7.wqz3,
        wqz4=native_result_7.wqz4,
    )


def _phase_run_qw_phase_10(state):
    """Execute a bounded phase without changing operation order."""
    native_result_5 = _phase_run_qw_phase_5(
        state.data,
        state.h0,
        state.hpb_k,
        state.k_round,
        state.lh,
        state.q_acc,
        state.scale_a_l0_ns,
        state.sw_k,
        state.wqb_nz,
        state.wqb_zn,
    )
    native_result_9 = _phase_run_qw_phase_9(
        state.l0a_q_ns,
        state.l0b_q_ns,
        native_result_5,
        state.qr_l1,
        state.rows_q,
        state.scale_a_l0_ns,
        state.scale_b_l0_ns,
        state.sq_k,
        state.sw_k,
    )
    stage_record_38 = _qw_step_15(
        native_result_9.acc,
        native_result_9.stage_record_37.l0a,
        state.l0a_q_ns,
        native_result_9.l0b,
        state.l0b_q_ns,
        native_result_9.sa,
        native_result_9.stage_record_37.sb,
        state.scale_a_l0_ns,
        state.sq_k,
        native_result_9.wqz3,
    )
    return pl.make_tuple(
        acc=native_result_9.acc,
        beat=native_result_9.beat,
        stage_record_38=stage_record_38,
        wqz4=native_result_9.wqz4,
    )


def _phase_run_qw_phase_11(state):
    """Execute a bounded phase without changing operation order."""
    native_result_10 = _phase_run_qw_phase_10(
        pl.make_tuple(
            data=state.data,
            h0=state.h0,
            hpb_k=state.hpb_k,
            k_round=state.k_round,
            l0a_q_ns=state.l0a_q_ns,
            l0b_q_ns=state.l0b_q_ns,
            lh=state.lh,
            q_acc=state.q_acc,
            qr_l1=state.qr_l1,
            rows_q=state.rows_q,
            scale_a_l0_ns=state.scale_a_l0_ns,
            scale_b_l0_ns=state.scale_b_l0_ns,
            sq_k=state.sq_k,
            sw_k=state.sw_k,
            wqb_nz=state.wqb_nz,
            wqb_zn=state.wqb_zn,
        )
    )
    sa = native_result_10.stage_record_38.sa
    stage_record_39 = _qw_step_16(
        native_result_10.acc,
        native_result_10.stage_record_38.l0a,
        native_result_10.stage_record_38.l0b,
        state.qr_l1,
        state.rows_q,
        sa,
        state.scale_a_l0_ns,
        state.scale_b_l0_ns,
        state.sw_k,
    )
    sa = stage_record_39.sa
    return pl.make_tuple(
        acc=native_result_10.acc,
        beat=native_result_10.beat,
        sa=sa,
        wqz4=native_result_10.wqz4,
    )


def _phase_run_qw_phase_12():
    """Execute a bounded phase without changing operation order."""
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=3)
    pl.system.sync_dst(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=6)


def _phase_run_qw_phase_13():
    """Execute a bounded phase without changing operation order."""
    projected_record_18 = _qw_step_39()
    stage_record_24 = pl.make_tuple(
        l0a_q_ns=projected_record_18.l0a_q_ns,
        l0b_q_ns=projected_record_18.l0b_q_ns,
        phase_39=projected_record_18,
        qr_l1=projected_record_18.qr_l1,
        scale_a_l0_ns=projected_record_18.scale_a_l0_ns,
    )
    projected_record_19 = _qw_step_44(stage_record_24.phase_39)
    stage_record_25 = pl.make_tuple(
        l0a_w=projected_record_19.l0a_w,
        phase_44=projected_record_19,
        q_acc=projected_record_19.q_acc,
        scale_b_l0_ns=projected_record_19.scale_b_l0_ns,
        sq_k=projected_record_19.sq_k,
    )
    return pl.make_tuple(
        l0a_q_ns=stage_record_24.l0a_q_ns,
        l0a_w=stage_record_25.l0a_w,
        l0b_q_ns=stage_record_24.l0b_q_ns,
        phase_44=stage_record_25.phase_44,
        q_acc=stage_record_25.q_acc,
        qr_l1=stage_record_24.qr_l1,
        scale_a_l0_ns=stage_record_24.scale_a_l0_ns,
        stage_record_25=stage_record_25,
    )


def _phase_run_qw_phase_14():
    """Execute a bounded phase without changing operation order."""
    native_result_13 = _phase_run_qw_phase_13()
    projected_record_20 = _qw_step_50(native_result_13.phase_44)
    return pl.make_tuple(
        l0a_q_ns=native_result_13.l0a_q_ns,
        l0a_w=native_result_13.l0a_w,
        l0b_q_ns=native_result_13.l0b_q_ns,
        projected_record_20=projected_record_20,
        q_acc=native_result_13.q_acc,
        qr_l1=native_result_13.qr_l1,
        scale_a_l0_ns=native_result_13.scale_a_l0_ns,
        scale_b_l0_ns=native_result_13.stage_record_25.scale_b_l0_ns,
        sq_k=native_result_13.stage_record_25.sq_k,
    )


def _phase_run_qw_phase_15():
    """Execute a bounded phase without changing operation order."""
    native_result_14 = _phase_run_qw_phase_14()
    stage_record_26 = pl.make_tuple(
        l0a_wk=native_result_14.projected_record_20.l0a_wk,
        l0b_w=native_result_14.projected_record_20.l0b_w,
        l0b_wk=native_result_14.projected_record_20.l0b_wk,
        phase_50=native_result_14.projected_record_20,
        sw_k=native_result_14.projected_record_20.sw_k,
    )
    return pl.make_tuple(
        l0a_q_ns=native_result_14.l0a_q_ns,
        l0a_w=native_result_14.l0a_w,
        l0a_wk=stage_record_26.l0a_wk,
        l0b_q_ns=native_result_14.l0b_q_ns,
        q_acc=native_result_14.q_acc,
        qr_l1=native_result_14.qr_l1,
        scale_a_l0_ns=native_result_14.scale_a_l0_ns,
        scale_b_l0_ns=native_result_14.scale_b_l0_ns,
        sq_k=native_result_14.sq_k,
        stage_record_26=stage_record_26,
    )


def _phase_run_qw_phase_16(native_result_15):
    """Execute a bounded phase without changing operation order."""
    stage_record_27 = pl.make_tuple(
        w_acc=native_result_15.stage_record_26.phase_50.w_acc,
        wqb_nz=native_result_15.stage_record_26.phase_50.wqb_nz,
        wqb_zn=native_result_15.stage_record_26.phase_50.wqb_zn,
        ww_nz=native_result_15.stage_record_26.phase_50.ww_nz,
        ww_zn=native_result_15.stage_record_26.phase_50.ww_zn,
    )
    return pl.make_tuple(
        l0b_q_ns=native_result_15.l0b_q_ns,
        l0b_w=native_result_15.stage_record_26.l0b_w,
        l0b_wk=native_result_15.stage_record_26.l0b_wk,
        phase_50=native_result_15.stage_record_26.phase_50,
        q_acc=native_result_15.q_acc,
        qr_l1=native_result_15.qr_l1,
        scale_a_l0_ns=native_result_15.scale_a_l0_ns,
        scale_b_l0_ns=native_result_15.scale_b_l0_ns,
        sq_k=native_result_15.sq_k,
        stage_record_27=stage_record_27,
        sw_k=native_result_15.stage_record_26.sw_k,
    )


def _phase_run_qw_phase_17(phase_50, phase_69, projected_record_17):
    """Execute a bounded phase without changing operation order."""
    stage_record_28 = _qw_step_53(phase_69.n_tiles, phase_50)
    stage_record_29 = _qw_step_54(
        projected_record_17.core_id, phase_69.n_tiles, phase_69.num_cores
    )
    return pl.make_tuple(
        chunk=stage_record_29.chunk,
        hb_k=stage_record_29.hb_k,
        hpb_k=stage_record_29.hpb_k,
        n_work=stage_record_29.n_work,
        split_w=stage_record_28.split_w,
        w_start=stage_record_29.w_start,
        wwk_nz=stage_record_28.wwk_nz,
        wwk_zn=stage_record_28.wwk_zn,
        x_l1=stage_record_28.x_l1,
        xk_l1=stage_record_28.xk_l1,
    )


def _phase_run_qw_phase_18(phase_50, phase_69, projected_record_17):
    """Execute a bounded phase without changing operation order."""
    native_result_17 = _phase_run_qw_phase_17(phase_50, phase_69, projected_record_17)
    w_end = pl.min(
        native_result_17.w_start + native_result_17.chunk, native_result_17.n_work
    )
    return pl.make_tuple(
        hb_k=native_result_17.hb_k,
        hpb_k=native_result_17.hpb_k,
        split_w=native_result_17.split_w,
        w_end=w_end,
        w_start=native_result_17.w_start,
        wwk_nz=native_result_17.wwk_nz,
        wwk_zn=native_result_17.wwk_zn,
        x_l1=native_result_17.x_l1,
        xk_l1=native_result_17.xk_l1,
    )


def _phase_run_qw_phase_19(config, hb_k, hpb_k, phase_69, sub, w_start, work):
    """Execute a bounded phase without changing operation order."""
    stage_record_44 = _qw_step_56(hb_k, hpb_k, work)
    rows_full = pl.min(BASE_M, config.t_live - stage_record_44.tile_row)
    rows_q = pl.max((rows_full + 15) // 16 * 16, pl.min(32, phase_69.n_tiles * 16))
    rows_vec = rows_q // 2
    ro = stage_record_44.tile_row + sub * rows_vec
    avail = pl.min(rows_vec, pl.max(config.t_live - ro, 0))
    store_rows = avail
    k_round = work - w_start
    return pl.make_tuple(
        h0=stage_record_44.h0,
        k_round=k_round,
        ro=ro,
        rows_vec=rows_vec,
        store_rows=store_rows,
    )


def _phase_run_qw_phase_20():
    """Execute a bounded phase without changing operation order."""
    projected_record_21 = _qw_step_63()
    stage_record_41 = pl.make_tuple(
        amax_ub=projected_record_21.amax_ub,
        cos_ub=projected_record_21.cos_ub,
        dsc2=projected_record_21.dsc2,
        lut_ub=projected_record_21.lut_ub,
        phase_63=projected_record_21,
    )
    stage_record_42 = pl.make_tuple(
        off_ub=stage_record_41.phase_63.off_ub,
        q_ub=stage_record_41.phase_63.q_ub,
        sin_ub=stage_record_41.phase_63.sin_ub,
        wred_acc=stage_record_41.phase_63.wred_acc,
        wred_band=stage_record_41.phase_63.wred_band,
    )
    return pl.make_tuple(
        amax_ub=stage_record_41.amax_ub,
        cos_ub=stage_record_41.cos_ub,
        dsc2=stage_record_41.dsc2,
        lut_ub=stage_record_41.lut_ub,
        off_ub=stage_record_42.off_ub,
        q_ub=stage_record_42.q_ub,
        sin_ub=stage_record_42.sin_ub,
        stage_record_42=stage_record_42,
        wred_acc=stage_record_42.wred_acc,
    )


def _phase_run_qw_phase_21(phase_69, projected_record_17):
    """Execute a bounded phase without changing operation order."""
    stage_record_43 = _qw_step_66(phase_69.n_tiles)
    chunk = (stage_record_43.n_work + phase_69.num_cores - 1) // phase_69.num_cores
    w_start = projected_record_17.core_id * chunk
    w_end = pl.min(w_start + chunk, stage_record_43.n_work)
    return pl.make_tuple(
        hb_k=stage_record_43.hb_k,
        hpb_k=stage_record_43.hpb_k,
        split_w=stage_record_43.split_w,
        sub=stage_record_43.sub,
        w_end=w_end,
        w_start=w_start,
    )


def _phase_phase_run_qw_phase_22_2(state, work):
    """Execute a bounded phase without changing operation order."""
    native_result_19 = _phase_run_qw_phase_19(
        state.config,
        state.hb_k,
        state.hpb_k,
        state.phase_69,
        state.native_result_21.sub,
        state.native_result_21.w_start,
        work,
    )
    if native_result_19.store_rows > 0:
        pl.set_validshape(state.cos_ub.current(), [native_result_19.store_rows, DR])
        pl.set_validshape(state.sin_ub.current(), [native_result_19.store_rows, DR])
        pl.load(
            state.cos_ub.current(), state.phase_69.rope_cos, [native_result_19.ro, 0]
        )
        pl.load(
            state.sin_ub.current(), state.phase_69.rope_sin, [native_result_19.ro, 0]
        )
    for lh in pl.range(state.hpb_k):
        head = native_result_19.h0 + lh
        beat = native_result_19.k_round * state.hpb_k + lh
        pl.system.wait_cross_core(pipe=pl.PipeType.V, event_id=beat % 2)
        slot = state.projected_record_17.cv_ub[beat % 2]
        pl.set_validshape(slot, [native_result_19.rows_vec, D])
        qt = state.q_ub[beat % 2]
        pl.set_validshape(qt, [native_result_19.rows_vec, D // 2])
        pl.set_validshape(state.dsc2.current(), [native_result_19.rows_vec, 8])
        ipqw_epilogue_vf(
            slot,
            qt,
            state.dsc2.current(),
            state.off_ub.current(),
            state.amax_ub.current(),
            state.cos_ub.current(),
            state.sin_ub.current(),
            state.lut_ub.current(),
            native_result_19.store_rows,
            lh,
        )
        if native_result_19.store_rows > 0:
            pl.set_validshape(qt, [native_result_19.store_rows, D // 2])
            pl.store(state.phase_69.q2, qt, [native_result_19.ro, head * (D // 2)])
        pl.system.set_cross_core(pipe=pl.PipeType.V, event_id=2 + beat % 2)
    return pl.make_tuple(native_result_19=native_result_19)


def _phase_run_qw_phase_22(state):
    """Execute a bounded phase without changing operation order."""
    for work in pl.range(state.native_result_21.w_start, state.native_result_21.w_end):
        native_result_2 = _phase_phase_run_qw_phase_22_2(state, work)
        native_result_19 = native_result_2.native_result_19
        if native_result_19.store_rows > 0:
            pl.set_validshape(
                state.dsc2.current(), [native_result_19.store_rows, state.hpb_k]
            )
            pl.store(
                state.projected_record_17.dq_i32,
                state.dsc2.current(),
                [native_result_19.ro, native_result_19.h0],
            )
    return pl.make_tuple(sub=state.native_result_21.sub)


def _phase_run_qw_phase_23(
    amax_ub, config, cos_ub, dsc2, native_result_20, phase_69, projected_record_17
):
    """Execute a bounded phase without changing operation order."""
    native_result_21 = _phase_run_qw_phase_21(phase_69, projected_record_17)
    native_result_22 = _phase_run_qw_phase_22(
        pl.make_tuple(
            amax_ub=amax_ub,
            config=config,
            cos_ub=cos_ub,
            dsc2=dsc2,
            hb_k=native_result_21.hb_k,
            hpb_k=native_result_21.hpb_k,
            lut_ub=native_result_20.lut_ub,
            native_result_21=native_result_21,
            off_ub=native_result_20.off_ub,
            phase_69=phase_69,
            projected_record_17=projected_record_17,
            q_ub=native_result_20.q_ub,
            sin_ub=native_result_20.sin_ub,
        )
    )
    return pl.make_tuple(
        native_result_22=native_result_22,
        split_w=native_result_21.split_w,
        wred_acc=native_result_20.wred_acc,
        wred_band=native_result_20.stage_record_42.wred_band,
    )


def _phase_run_qw_phase_24(config, phase_69, projected_record_17):
    """Execute a bounded phase without changing operation order."""
    with pl.section_vector():
        native_result_20 = _phase_run_qw_phase_20()
        native_result_23 = _phase_run_qw_phase_23(
            native_result_20.amax_ub,
            config,
            native_result_20.cos_ub,
            native_result_20.dsc2,
            native_result_20,
            phase_69,
            projected_record_17,
        )
        if native_result_23.split_w:
            _qw_step_59(
                config,
                projected_record_17.core_id,
                phase_69.num_cores,
                native_result_23.native_result_22.sub,
                phase_69.w,
                phase_69.workspace,
                native_result_23.wred_acc,
                native_result_23.wred_band,
            )


def _accumulate_weight_slice(native_result_15, native_result_16, native_result_18, c):
    pl.move(
        native_result_15.l0a_wk.current(),
        native_result_18.xk_l1.current(),
        offset=[0, c * WSUB],
    )
    pl.move(
        native_result_16.l0b_wk.current(),
        native_result_18.wwk_zn.current(),
        offset=[c * WSUB, 0],
    )
    pl.matmul_acc(
        native_result_16.stage_record_27.w_acc.current(),
        native_result_16.stage_record_27.w_acc.current(),
        native_result_15.l0a_wk.current(),
        native_result_16.l0b_wk.current(),
    )


def _phase_run_qw_phase_3(
    data,
    k_block,
    native_result_15,
    native_result_16,
    native_result_18,
    phase_69,
    stage_record_30,
):
    """Execute a bounded phase without changing operation order."""
    pl.set_validshape(
        native_result_18.xk_l1.current(), [stage_record_30.rows_full, WSW]
    )
    pl.set_validshape(native_result_18.wwk_nz.current(), [N_HEADS, WSW])
    pl.load(
        native_result_18.xk_l1.current(),
        phase_69.x,
        [stage_record_30.tile_row, stage_record_30.hb * k_block],
    )
    pl.load(
        native_result_18.wwk_nz.current(), data.ww, [0, stage_record_30.hb * k_block]
    )
    pl.move(
        native_result_15.l0a_wk.current(),
        native_result_18.xk_l1.current(),
        offset=[0, 0],
    )
    pl.move(
        native_result_16.l0b_wk.current(),
        native_result_18.wwk_zn.current(),
        offset=[0, 0],
    )
    pl.matmul(
        native_result_16.stage_record_27.w_acc.current(),
        native_result_15.l0a_wk.current(),
        native_result_16.l0b_wk.current(),
    )
    for c in pl.range(1, WSW // WSUB):
        _accumulate_weight_slice(
            native_result_15, native_result_16, native_result_18, c
        )


def _phase_run_qw_phase_4(
    data,
    k_block,
    native_result_15,
    native_result_16,
    native_result_18,
    nwin,
    phase_69,
    stage_record_30,
):
    """Execute a bounded phase without changing operation order."""
    _phase_run_qw_phase_3(
        data,
        k_block,
        native_result_15,
        native_result_16,
        native_result_18,
        phase_69,
        stage_record_30,
    )
    for kw in pl.range(1, nwin):
        pl.set_validshape(
            native_result_18.xk_l1.current(), [stage_record_30.rows_full, WSW]
        )
        pl.set_validshape(native_result_18.wwk_nz.current(), [N_HEADS, WSW])
        pl.load(
            native_result_18.xk_l1.current(),
            phase_69.x,
            [stage_record_30.tile_row, stage_record_30.hb * k_block + kw * WSW],
        )
        pl.load(
            native_result_18.wwk_nz.current(),
            data.ww,
            [0, stage_record_30.hb * k_block + kw * WSW],
        )
        for c in pl.range(WSW // WSUB):
            _accumulate_weight_slice(
                native_result_15, native_result_16, native_result_18, c
            )
    pl.set_validshape(
        native_result_16.stage_record_27.w_acc.current(),
        [stage_record_30.rows_full, N_HEADS],
    )


def _phase_run_qw_phase_25(
    config,
    data,
    native_result_15,
    native_result_16,
    native_result_18,
    phase_69,
    stage_record_30,
    stage_record_31,
):
    """Execute a bounded phase without changing operation order."""
    if stage_record_30.hb == 0:
        xa = native_result_18.x_l1.next()
        pl.set_validshape(xa, [stage_record_31.rows_r, WK0])
        wa = native_result_16.stage_record_27.ww_nz.next()
        pl.set_validshape(wa, [N_HEADS, WK0])
        pl.load_tile(xa, phase_69.x, [stage_record_30.tile, 0])
        pl.load(wa, data.ww, [0, 0])
        pl.move(native_result_15.l0a_w.current(), xa)
        pl.move(
            native_result_16.l0b_w.current(),
            native_result_16.stage_record_27.ww_zn.next(),
        )
        pl.matmul(
            native_result_16.stage_record_27.w_acc.current(),
            native_result_15.l0a_w.current(),
            native_result_16.l0b_w.current(),
        )
        for kw in pl.range(1, NWK):
            xa = native_result_18.x_l1.next()
            pl.set_validshape(xa, [stage_record_31.rows_r, WK0])
            wa = native_result_16.stage_record_27.ww_nz.next()
            pl.set_validshape(wa, [N_HEADS, WK0])
            pl.load_tile(xa, phase_69.x, [stage_record_30.tile, kw])
            pl.load(wa, data.ww, [0, kw * WK0])
            pl.move(native_result_15.l0a_w.current(), xa)
            pl.move(
                native_result_16.l0b_w.current(),
                native_result_16.stage_record_27.ww_zn.next(),
            )
            pl.matmul_acc(
                native_result_16.stage_record_27.w_acc.current(),
                native_result_16.stage_record_27.w_acc.current(),
                native_result_15.l0a_w.current(),
                native_result_16.l0b_w.current(),
            )
        pl.set_validshape(
            native_result_16.stage_record_27.w_acc.current(),
            [stage_record_30.rows_full, N_HEADS],
        )
        pl.store(
            phase_69.w,
            native_result_16.stage_record_27.w_acc.current(),
            [stage_record_30.tile_row, 0],
            scale=config.softmax_scale,
        )


def _phase_run_qw_phase_26(
    data,
    lh,
    native_result_15,
    native_result_16,
    native_result_18,
    stage_record_30,
    stage_record_31,
):
    """Execute a bounded phase without changing operation order."""
    native_result_11 = _phase_run_qw_phase_11(
        pl.make_tuple(
            data=data,
            h0=stage_record_30.h0,
            hpb_k=native_result_18.hpb_k,
            k_round=stage_record_31.k_round,
            l0a_q_ns=native_result_15.l0a_q_ns,
            l0b_q_ns=native_result_16.l0b_q_ns,
            lh=lh,
            q_acc=native_result_16.q_acc,
            qr_l1=native_result_16.qr_l1,
            rows_q=stage_record_31.rows_q,
            scale_a_l0_ns=native_result_16.scale_a_l0_ns,
            scale_b_l0_ns=native_result_16.scale_b_l0_ns,
            sq_k=native_result_16.sq_k,
            sw_k=native_result_16.sw_k,
            wqb_nz=native_result_16.stage_record_27.wqb_nz,
            wqb_zn=native_result_16.stage_record_27.wqb_zn,
        )
    )
    stage_record_40 = _qw_step_17(
        native_result_15.l0a_q_ns,
        native_result_16.l0b_q_ns,
        native_result_16.qr_l1,
        stage_record_31.rows_q,
        native_result_11.sa,
        native_result_16.scale_b_l0_ns,
        native_result_16.sq_k,
        native_result_11.wqz4,
    )
    pl.move(stage_record_40.sb, native_result_16.sw_k.current(), offset=[32, 0])
    pl.system.sync_src(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    pl.system.sync_dst(set_pipe=pl.PipeType.MTE1, wait_pipe=pl.PipeType.M, event_id=0)
    pl.matmul_mx_acc(
        native_result_11.acc,
        native_result_11.acc,
        stage_record_40.l0a,
        stage_record_40.l0b,
        native_result_11.sa,
        stage_record_40.sb,
    )
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=2)
    pl.system.sync_src(set_pipe=pl.PipeType.M, wait_pipe=pl.PipeType.MTE1, event_id=6)
    return pl.make_tuple(native_result_11=native_result_11)


def _phase_run_qw_phase_27(config, data, state, work):
    """Execute a bounded phase without changing operation order."""
    stage_record_30 = _qw_step_18(
        config, state.native_result_18.hb_k, state.native_result_18.hpb_k, work
    )
    stage_record_31 = _qw_step_19(
        state.phase_69.n_tiles,
        stage_record_30.rows_full,
        state.native_result_18.w_start,
        work,
    )
    if state.native_result_18.split_w:
        _phase_run_qw_phase_4(
            data,
            state.k_block,
            state.native_result_15,
            state.native_result_16,
            state.native_result_18,
            state.nwin,
            state.phase_69,
            stage_record_30,
        )
        pl.store(
            state.phase_69.workspace,
            state.native_result_16.stage_record_27.w_acc.current(),
            [stage_record_30.hb * config.t_live + stage_record_30.tile_row, 0],
            scale=config.softmax_scale,
        )
    else:
        _phase_run_qw_phase_25(
            config,
            data,
            state.native_result_15,
            state.native_result_16,
            state.native_result_18,
            state.phase_69,
            stage_record_30,
            stage_record_31,
        )
    _qw_step_20(
        state.projected_record_17.descale_qr,
        state.phase_69.qr,
        state.native_result_16.qr_l1,
        stage_record_30.rows_full,
        state.native_result_16.sq_k,
        stage_record_30.tile_row,
    )
    return pl.make_tuple(
        stage_record_30=stage_record_30, stage_record_31=stage_record_31
    )


def _phase_run_qw_phase_28(
    config,
    data,
    native_result_15,
    native_result_16,
    native_result_18,
    phase_69,
    projected_record_17,
):
    """Execute a bounded phase without changing operation order."""
    k_block = DIM // native_result_18.hb_k
    nwin = k_block // WSW
    projection = pl.make_tuple(
        k_block=k_block,
        native_result_15=native_result_15,
        native_result_16=native_result_16,
        native_result_18=native_result_18,
        nwin=nwin,
        phase_69=phase_69,
        projected_record_17=projected_record_17,
    )
    for work in pl.range(native_result_18.w_start, native_result_18.w_end):
        native_result_27 = _phase_run_qw_phase_27(config, data, projection, work)
        stage_record_30 = native_result_27.stage_record_30
        stage_record_31 = native_result_27.stage_record_31
        for lh in pl.range(native_result_18.hpb_k):
            native_result_26 = _phase_run_qw_phase_26(
                data,
                lh,
                native_result_15,
                native_result_16,
                native_result_18,
                stage_record_30,
                stage_record_31,
            )
            native_result_11 = native_result_26.native_result_11
            if native_result_11.beat >= 2:
                pl.system.wait_cross_core(
                    pipe=pl.PipeType.FIX, event_id=2 + native_result_11.beat % 2
                )
            slot = projected_record_17.cv_ub[native_result_11.beat % 2]
            pl.set_validshape(native_result_11.acc, [stage_record_31.rows_q, D])
            pl.set_validshape(slot, [stage_record_31.rows_vec, D])
            pl.move(
                slot,
                native_result_11.acc,
                acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM,
            )
            pl.system.set_cross_core(
                pipe=pl.PipeType.FIX, event_id=native_result_11.beat % 2
            )
        _phase_run_qw_phase_12()
    _qw_step_55(native_result_18.split_w)


def run_qw_phase(data, config):
    """Project and quantize Q/W for the supported T <= 64 Full Index geometry."""
    projected_record_17 = _qw_step_69(config, data)
    phase_69 = projected_record_17
    with pl.section_cube():
        native_result_15 = _phase_run_qw_phase_15()
        native_result_16 = _phase_run_qw_phase_16(native_result_15)
        native_result_18 = _phase_run_qw_phase_18(
            native_result_16.phase_50, phase_69, projected_record_17
        )
        _phase_run_qw_phase_28(
            config,
            data,
            native_result_15,
            native_result_16,
            native_result_18,
            phase_69,
            projected_record_17,
        )
    _phase_run_qw_phase_24(config, phase_69, projected_record_17)
