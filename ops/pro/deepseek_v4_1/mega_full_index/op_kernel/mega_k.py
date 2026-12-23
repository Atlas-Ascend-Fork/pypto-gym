# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Key projection, normalization, RoPE and cache writes for fused Full Index."""

import pypto_pro.language as pl

try:
    from . import mega_tiles as tiles
except ImportError:
    import mega_tiles as tiles
make_layout_group = tiles.make_layout_group
make_plain_group = tiles.make_plain_group
make_vector_group = tiles.make_vector_group
BASE_M = 16
BASE_N = 64
BASE_N_WIDE = 128
BASE_K = 128
NZ_ALIGN = 16
FP4_GROUP_SIZE = 32
E2M1_VALUES_PER_BYTE = 2
ROPE_PAIR_SIZE = 2
CACHE_ABI_DIM2 = 1
DEFAULT_CUBE_CORES = 32
DEFAULT_VECTOR_CORES = 64
FUSED_T_MAX = 2048


def _align_up(value, alignment=32):
    return (value + alignment - 1) // alignment * alignment


def _ub_addrs(dim):
    if dim <= 1024:
        return (0, 4096, 8192, 12288, 16384)
    proj = 0
    norm = _align_up(proj + 2 * dim)
    pub = _align_up(norm + 2 * dim)
    gamma = _align_up(pub + 2 * dim)
    red = _align_up(gamma + 4 * dim)
    return (proj, norm, pub, gamma, red)


_N_MODE = {BASE_N_WIDE: 0, BASE_N: 1, NZ_ALIGN: 2}
_K_MODE = {BASE_K: 0, NZ_ALIGN: 1}
FUSED_M_SMALL = BASE_M
FUSED_M_ONE_WAVE = 64
FUSED_M_MULTI_WAVE = 128
FUSED_M_SMALL_ROWS = 128
FUSED_N64_T_MAX = 64


def _make_postprocess_row(
    *, dim, rd, storage_mode, write_actual_scale, threads, tail_start
):
    """构造后处理的 SIMT 行函数（块内协作处理一行）。

    ``dim`` / ``rd`` / ``storage_mode`` / ``write_actual_scale`` / ``tail_start`` 作为闭包按解析期
    常量折叠，故 mode 分支与列宽均在编译期确定。供后处理 kernel 与融合 kernel 共用，避免重复。
    """

    @pl.vector_function(mode="simt", max_threads=threads)
    def _normalize_rope_row(
        proj, gamma, norm, pub, red, rope_sin, rope_cos, row, epsilon
    ):
        """块内协作处理一行：每线程一个元素，一个 warp 覆盖一个 MXFP4 group。"""
        t = pl.simt.linear_thread_idx()
        lane = pl.simt.lane_id()
        if t == 0:
            red[0, 0] = 0.0
        pl.simt.syncthreads()
        x = pl.simt.cast(proj[0, t], pl.DT_FP32)
        partial = pl.simt.warp_reduce_add(x * x)
        if lane == 0:
            pl.simt.atomic_add(red, [0, 0], partial)
        pl.simt.syncthreads()
        if t == 0:
            red[1, 0] = pl.simt.rsqrt(red[0, 0] * (1.0 / dim) + epsilon)
        pl.simt.syncthreads()
        inverse = red[1, 0]
        v = x * inverse * gamma[0, t]
        norm[0, t] = pl.simt.cast(v, pl.DT_BF16, mode=pl.RoundMode.CAST_RINT)
        pl.simt.syncthreads()
        if t < tail_start:
            pub[0, t] = norm[0, t]
        else:
            local = t - tail_start
            ce = rope_cos[row, local]
            se = rope_sin[row, local]
            if local % 2 == 0:
                a = pl.simt.cast(norm[0, t], pl.DT_FP32)
                b = pl.simt.cast(norm[0, t + 1], pl.DT_FP32)
                r = a * ce - b * se
            else:
                b = pl.simt.cast(norm[0, t], pl.DT_FP32)
                a = pl.simt.cast(norm[0, t - 1], pl.DT_FP32)
                r = b * ce + a * se
            pub[0, t] = pl.simt.cast(r, pl.DT_BF16, mode=pl.RoundMode.CAST_RINT)

    @pl.vector_function(mode="simt")
    def _cache_scale_exponent(val):
        """Compute the original warp-shared ceil power-of-two exponent."""
        group_amax = pl.simt.warp_reduce_max(pl.simt.abs(val))
        safe_amax = pl.simt.max(group_amax, 6.0 * 2.0 ** (-126))
        raw_scale = safe_amax * (1.0 / 6.0)
        bits = pl.simt.bitcast(raw_scale, pl.DT_UINT32)
        exponent = pl.simt.cast(bits >> 23 & 255, pl.DT_UINT32)
        if bits & 8388607 != 0:
            exponent = pl.simt.cast(exponent + 1, pl.DT_UINT32)
        return exponent

    @pl.vector_function(mode="simt")
    def _cache_signed_nibble(val, exponent):
        """Apply the original E2M1 thresholds, including signed zero."""
        inv_scale = pl.simt.bitcast(
            pl.simt.cast(254 - exponent << 23, pl.DT_UINT32), pl.DT_FP32
        )
        n = pl.simt.abs(val) * inv_scale
        code = 7
        if n <= 5.0:
            code = 6
        if n < 3.5:
            code = 5
        if n <= 2.5:
            code = 4
        if n < 1.75:
            code = 3
        if n <= 1.25:
            code = 2
        if n < 0.75:
            code = 1
        if n <= 0.25:
            code = 0
        val_bits = pl.simt.bitcast(val, pl.DT_UINT32)
        if val_bits & 2147483648 != 0:
            code = code + 8
        return code

    @pl.vector_function(mode="simt", max_threads=threads)
    def _quantize_cache_row(pub, cache, scale_cache, cache_base, scale_base):
        """Pack one cache row using scalar SIMT helpers and unchanged lane ownership."""
        t = pl.simt.linear_thread_idx()
        lane = pl.simt.lane_id()
        val = pl.simt.cast(pub[0, t], pl.DT_FP32)
        exponent = _cache_scale_exponent(val)
        code = _cache_signed_nibble(val, exponent)
        odd_code = pl.simt.warp_shfl_xor(code, 1)
        if lane % 2 == 0:
            packed = code | odd_code << 4
            byte_col = t // 2
            cache[cache_base + byte_col] = pl.simt.cast(packed, pl.DT_UINT8)
        if lane == 0:
            group = t // FP4_GROUP_SIZE
            if storage_mode == 1:
                cache[scale_base + group] = pl.simt.cast(exponent, pl.DT_UINT8)
            if storage_mode == 0:
                if write_actual_scale:
                    scale_cache[scale_base + group] = pl.simt.cast(
                        exponent, pl.DT_UINT8
                    )

    def postprocess_row(projection, caches, location):
        """Publish RMSNorm/RoPE at BF16 boundaries, then pack the cache row."""
        proj, gamma, norm, pub, red, rope_sin, rope_cos = projection
        cache, scale_cache = caches
        row, cache_base, scale_base, epsilon = location
        _normalize_rope_row[threads](
            proj, gamma, norm, pub, red, rope_sin, rope_cos, row, epsilon
        )
        _quantize_cache_row[threads](pub, cache, scale_cache, cache_base, scale_base)

    return postprocess_row


def _mode_geometry(storage_mode, group_size, cache_slots, value_bytes):
    """统一 mode0/mode1 的 owner/dest 常量；mode0 视作 G=1 的退化情形，kernel 内无需 mode 分支。"""
    g_eff = 1 if storage_mode == 0 else group_size
    raw_eff = int(cache_slots) * g_eff
    scale_base = 0 if storage_mode == 0 else group_size * value_bytes
    return (g_eff, raw_eff, scale_base)


def _cache_geometry(dim, storage_mode, group_size, write_scale_cache):
    """返回 ``(write_actual_scale, scale_boxes, cache_width)``。"""
    value_bytes = dim // E2M1_VALUES_PER_BYTE
    scale_bytes = dim // FP4_GROUP_SIZE
    write_actual_scale = storage_mode == 0 and write_scale_cache
    scale_boxes = scale_bytes if write_actual_scale else 1
    cache_width = (
        value_bytes if storage_mode == 0 else group_size * (value_bytes + scale_bytes)
    )
    return (write_actual_scale, scale_boxes, cache_width)


_FUSED_CACHE = {}
_POSTPROCESS_CACHE = {}


def make_fused_kernel_dynamic(storage_mode, write_scale_cache):
    """Build a plain inline helper for K fusion with runtime T and page count."""
    dim = 128
    head_dim = 512
    index_head_dim = 128
    rope_head_dim = 64
    combined_block_size = 8
    rd = rope_head_dim
    group_size = combined_block_size
    tail_start = dim - rd
    value_bytes = dim // E2M1_VALUES_PER_BYTE
    scale_bytes = dim // FP4_GROUP_SIZE
    cache_slots = 16 if storage_mode == 1 else 128
    g_eff, raw_eff, scale_base = _mode_geometry(
        storage_mode, group_size, cache_slots, value_bytes
    )
    write_actual_scale, scale_boxes, cache_width = _cache_geometry(
        dim, storage_mode, group_size, write_scale_cache
    )
    base_n, base_k, n_tiles, k_tiles = (16, 256, 8, 2)
    base_m = BASE_M
    scan_blocks = 0
    threads = dim
    postprocess_row = _make_postprocess_row(
        dim=dim,
        rd=rd,
        storage_mode=storage_mode,
        write_actual_scale=write_actual_scale,
        threads=threads,
        tail_start=tail_start,
    )
    proj_addr, norm_addr, pub_addr, gamma_addr, red_addr = _ub_addrs(dim)

    def _phase_phase_key_step_4_step_2_1_1(
        a_l1, a_left, acc, b_l1, b_l1_nz, b_right, config, data, tile_idx
    ):
        """Execute a bounded phase without changing operation order."""
        m_idx = tile_idx // n_tiles
        n_idx = tile_idx % n_tiles
        acc_tile = acc.next()
        valid_m = pl.min(base_m, config.t_rows - m_idx * base_m)
        if valid_m < base_m:
            pl.set_validshape(acc_tile, [valid_m, base_n])
            for k_idx in pl.range(0, k_tiles):
                a_tile = a_l1.next()
                b_nz_tile = b_l1_nz.next()
                b_tile = b_l1.next()
                pl.set_validshape(a_tile, [valid_m, base_k])
                pl.load(a_tile, data.latent, [m_idx * base_m, k_idx * base_k])
                pl.set_validshape(b_nz_tile, [base_n, base_k])
                pl.load(b_nz_tile, data.wk, [n_idx * base_n, k_idx * base_k])
                pl.set_validshape(b_tile, [base_k, base_n])
                left_tile = a_left.next()
                right_tile = b_right.next()
                pl.set_validshape(left_tile, [valid_m, base_k])
                pl.move(left_tile, a_tile)
                pl.set_validshape(right_tile, [base_k, base_n])
                pl.move(right_tile, b_tile)
                if k_idx == 0:
                    pl.matmul(acc_tile, left_tile, right_tile)
                else:
                    pl.matmul_acc(acc_tile, acc_tile, left_tile, right_tile)
        else:
            for k_idx in pl.range(0, k_tiles):
                a_tile = a_l1.next()
                b_nz_tile = b_l1_nz.next()
                b_tile = b_l1.next()
                pl.load(a_tile, data.latent, [m_idx * base_m, k_idx * base_k])
                pl.load(b_nz_tile, data.wk, [n_idx * base_n, k_idx * base_k])
                left_tile = a_left.next()
                right_tile = b_right.next()
                pl.move(left_tile, a_tile)
                pl.move(right_tile, b_tile)
                if k_idx == 0:
                    pl.matmul(acc_tile, left_tile, right_tile)
                else:
                    pl.matmul_acc(acc_tile, acc_tile, left_tile, right_tile)
        pl.store(config.projected, acc_tile, [m_idx * base_m, n_idx * base_n])

    def _phase_key_step_4_step_2_1(
        a_l1, a_left, acc, b_l1, b_l1_nz, b_right, config, data, tile_idx
    ):
        """Execute a bounded phase without changing operation order."""
        _phase_phase_key_step_4_step_2_1_1(
            a_l1, a_left, acc, b_l1, b_l1_nz, b_right, config, data, tile_idx
        )

    def _key_step_4_step_2(
        a_l1, a_left, acc, b_l1, b_l1_nz, b_right, config, data, tile_idx
    ):
        """Execute the step phase in its original operation order."""
        _phase_key_step_4_step_2_1(
            a_l1, a_left, acc, b_l1, b_l1_nz, b_right, config, data, tile_idx
        )

    def _key_step_4(a_l1, a_left, acc, b_l1, b_l1_nz, b_right, config, data, tile_idx):
        """Execute the step phase in its original operation order."""
        _key_step_4_step_2(
            a_l1, a_left, acc, b_l1, b_l1_nz, b_right, config, data, tile_idx
        )

    def _key_step_5(config):
        """Execute the step phase in its original operation order."""
        num_cores = pl.get_block_num()
        core_id = pl.get_block_idx()
        m_tiles = (config.t_rows + base_m - 1) // base_m
        total_tiles = m_tiles * n_tiles
        a_l1 = make_plain_group(
            [base_m, base_k], pl.DT_BF16, pl.MemorySpace.Mat, 0, [0, 1]
        )
        b_l1 = make_layout_group(
            [base_k, base_n], pl.DT_BF16, pl.MemorySpace.Mat, pl.ZN, 65536, [2, 3]
        )
        b_l1_nz = make_layout_group(
            [base_n, base_k], pl.DT_BF16, pl.MemorySpace.Mat, pl.NZ, 65536, [2, 3]
        )
        return pl.make_tuple(
            a_l1=a_l1,
            b_l1=b_l1,
            b_l1_nz=b_l1_nz,
            core_id=core_id,
            num_cores=num_cores,
            total_tiles=total_tiles,
        )

    def _phase_phase_key_step_6_step_3_2_2(
        config, data, gamma_tile, norm_g, proj_g, pub_g, red_g, row
    ):
        """Execute a bounded phase without changing operation order."""
        cr = pl.getval(data.cache_index, row)
        if cr != -1:
            skip = 0
            for other in pl.range(row + 1, config.t_rows):
                if pl.getval(data.cache_index, other) == cr:
                    skip = 1
            if skip == 0:
                block_id_c = cr // raw_eff
                slot = cr % raw_eff
                dest0 = block_id_c
                dest1 = slot // g_eff
                data_col = slot % g_eff * value_bytes
                scale_col = scale_base + slot % g_eff * scale_bytes
                if storage_mode == 1:
                    dest_base = dest0 * config.page_stride + dest1 * cache_width
                    cache_base = dest_base + data_col
                    scale_base_row = dest_base + scale_col
                else:
                    cache_base = (
                        dest0 * config.page_stride + dest1 * cache_width + data_col
                    )
                    scale_base_row = (
                        dest0 * config.scale_page_stride + dest1 * scale_bytes
                    )
                proj_tile = proj_g.next()
                norm_tile = norm_g.next()
                pub_tile = pub_g.next()
                red_tile = red_g.current()
                pl.load(proj_tile, config.projected, [row, 0])
                postprocess_row(
                    (
                        proj_tile,
                        gamma_tile,
                        norm_tile,
                        pub_tile,
                        red_tile,
                        data.rope_sin,
                        data.rope_cos,
                    ),
                    (data.cache, config.scale_cache),
                    (row, cache_base, scale_base_row, config.epsilon),
                )

    def _phase_key_step_6_step_3_2(
        config, data, gamma_tile, norm_g, proj_g, pub_g, red_g, row
    ):
        """Execute a bounded phase without changing operation order."""
        _phase_phase_key_step_6_step_3_2_2(
            config, data, gamma_tile, norm_g, proj_g, pub_g, red_g, row
        )

    def _key_step_6_step_3(config, data, gamma_tile, norm_g, proj_g, pub_g, red_g, row):
        """Execute the step phase in its original operation order."""
        _phase_key_step_6_step_3_2(
            config, data, gamma_tile, norm_g, proj_g, pub_g, red_g, row
        )

    def _key_step_6(config, data, gamma_tile, norm_g, proj_g, pub_g, red_g, row):
        """Execute the step phase in its original operation order."""
        _key_step_6_step_3(config, data, gamma_tile, norm_g, proj_g, pub_g, red_g, row)

    def _key_step_7(data):
        """Execute the step phase in its original operation order."""
        pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
        proj_g = make_vector_group([1, dim], pl.DT_BF16, [proj_addr], [0])
        norm_g = make_vector_group([1, dim], pl.DT_BF16, [norm_addr], [1])
        pub_g = make_vector_group([1, dim], pl.DT_BF16, [pub_addr], [2])
        gamma_g = make_vector_group([1, dim], pl.DT_FP32, [gamma_addr], [3])
        red_g = make_vector_group([8, 1], pl.DT_FP32, [red_addr], [4])
        gamma_tile = gamma_g.current()
        pl.load(gamma_tile, data.gamma, [0, 0])
        return pl.make_tuple(
            gamma_tile=gamma_tile,
            norm_g=norm_g,
            proj_g=proj_g,
            pub_g=pub_g,
            red_g=red_g,
        )

    def _key_step_8_step_4(config, data):
        """Execute the step phase in its original operation order."""
        with pl.section_cube():
            phase_5 = _key_step_5(config)
            a_left = make_plain_group(
                [base_m, base_k], pl.DT_BF16, pl.MemorySpace.Left, 0, [4, 5]
            )
            b_right = make_plain_group(
                [base_k, base_n], pl.DT_BF16, pl.MemorySpace.Right, 0, [6, 7]
            )
            acc = make_plain_group(
                [base_m, base_n], pl.DT_FP32, pl.MemorySpace.Acc, 0, [8]
            )
            for tile_idx in pl.range(
                phase_5.core_id, phase_5.total_tiles, phase_5.num_cores
            ):
                _key_step_4(
                    phase_5.a_l1,
                    a_left,
                    acc,
                    phase_5.b_l1,
                    phase_5.b_l1_nz,
                    b_right,
                    config,
                    data,
                    tile_idx,
                )
            pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

    def _key_step_8(config, data):
        """Execute the step phase in its original operation order."""
        _key_step_8_step_4(config, data)

    def _k_fused_dynamic(data, config):
        """Cube 段投影 → MIX 全局屏障 → Vector 段 RMSNorm/RoPE/MXFP4 散写。"""
        _shape_refs = (
            cache_slots
            + head_dim
            + index_head_dim
            + rd
            + dim
            + cache_width
            + scale_boxes
        )
        _key_step_8(config, data)
        with pl.section_vector():
            stage_record_1 = _key_step_7(data)
            block_id = pl.get_block_idx()
            sub_num = pl.get_subblock_num()
            base_blocks = scan_blocks if scan_blocks > 0 else pl.get_block_num()
            num_workers = base_blocks * sub_num
            for row in pl.range(block_id, config.t_rows, num_workers):
                _key_step_6(
                    config,
                    data,
                    stage_record_1.gamma_tile,
                    stage_record_1.norm_g,
                    stage_record_1.proj_g,
                    stage_record_1.pub_g,
                    stage_record_1.red_g,
                    row,
                )

    return _k_fused_dynamic
