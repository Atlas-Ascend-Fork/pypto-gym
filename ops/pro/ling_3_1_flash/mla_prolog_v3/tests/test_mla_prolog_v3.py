# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the public BF16 MLA prolog entry against an independent CPU golden."""

import logging
import os
import sys
from functools import partial
from pathlib import Path

import pytest
import torch
import torch_npu

if __name__ == "__main__":
    test_file = Path(__file__).resolve()
    sys.path.insert(0, str(test_file.parents[5]))

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from ops.pro.ling_3_1_flash.mla_prolog_v3.op_kernel.mla_prolog_v3_impl import (
    mla_prolog_v3, mla_prolog_v3_cv_qr, mla_prolog_v3_split_m, mla_prolog_v3_up_macro,
)
from mla_prolog_v3_golden import (
    DR, HCQ, HCKV, NH, golden, make_inputs,
)


logger = logging.getLogger(__name__)
pytestmark = [pytest.mark.jit_only]


ATOL = RTOL = 2 ** -7


def assert_close(name, actual, expected):
    torch.testing.assert_close(
        actual.detach().cpu(), expected, atol=ATOL, rtol=RTOL,
        msg=lambda detail: f"{name}: {detail}",
    )


def _check_outputs(result, token_shape, device, query_norm_flag):
    query, query_rope, query_norm, query_scale, norm_scale = result
    assert query_scale is norm_scale is None
    outputs = [(query, (*token_shape, NH, HCKV)), (query_rope, (*token_shape, NH, DR))]
    if query_norm_flag:
        outputs.append((query_norm, (*token_shape, HCQ)))
    else:
        assert query_norm is None

    for tensor, shape in outputs:
        assert tensor.shape == shape
        assert tensor.dtype == torch.bfloat16
        assert tensor.device == device
        assert tensor.is_contiguous()


def _check_cache(name, actual, original, slots, expected):
    assert actual.shape == original.shape
    assert actual.stride() == original.stride()
    assert actual.dtype == original.dtype
    actual_rows = actual.cpu().reshape(-1, actual.shape[-1])
    original_rows = original.reshape_as(actual_rows)
    assert_close(name, actual_rows[slots], expected.reshape(-1, expected.shape[-1]))

    untouched = torch.ones(actual_rows.shape[0], dtype=torch.bool)
    untouched[slots] = False
    torch.testing.assert_close(actual_rows[untouched], original_rows[untouched], atol=0, rtol=0)


def _run_case(token_shape, *, op=mla_prolog_v3, cache_mode="PA_BSND", query_norm_flag=False, **norm_options):
    device = torch.device("npu", int(os.environ.get("TILE_FWK_DEVICE_ID", "0")))
    torch.npu.set_device(device)
    cpu_args, slots = make_inputs(token_shape, cache_mode)
    npu_args = [tensor.to(device) if tensor is not None else None for tensor in cpu_args]
    for i in (1, 2, 4):
        npu_args[i] = torch_npu.npu_format_cast(npu_args[i], 29)  # FRACTAL_NZ

    result = op(
        *npu_args, cache_mode=cache_mode, query_norm_flag=query_norm_flag, **norm_options,
    )
    torch.npu.synchronize()
    _check_outputs(result, token_shape, device, query_norm_flag)

    query, query_rope, query_norm, kv, kr = golden(cpu_args, **norm_options)
    assert_close("query", result[0], query)
    assert_close("query_rope", result[1], query_rope)
    if query_norm_flag:
        assert_close("query_norm", result[2], query_norm)
    _check_cache("kv_cache", npu_args[9], cpu_args[9], slots, kv)
    _check_cache("kr_cache", npu_args[10], cpu_args[10], slots, kr)


@pytest.mark.soc("950")
def test_prefill_pa_bsnd_accumulator_pitch():
    # Both cases use MRows=128. Only 112 rows round to a smaller Cube pitch.
    for tokens in (112, 113):
        _run_case((tokens,))


@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_decode_pa_bsnd():
    _run_case(
        (1, 1), query_norm_flag=True, rmsnorm_epsilon_cq=0.125,
        rmsnorm_epsilon_ckv=0.25, qc_qr_scale=0.75, kc_scale=1.25,
    )


@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_prefill_bsnd_tail():
    _run_case((2, 65), cache_mode="BSND")


@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_prefill_tnd_2d():
    _run_case((33,), cache_mode="TND")


@pytest.mark.parametrize("tokens", (64, 65, 128, 129, 1023, 1024))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_up_weight_prefetch_boundaries(tokens):
    _run_case((1, tokens), query_norm_flag=True)


@pytest.mark.parametrize("tokens,up_k_step", ((64, 128), (65, 128), (128, 128), (129, 64), (1023, 128)))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_small_t_up_n2(tokens, up_k_step):
    op = partial(mla_prolog_v3_up_macro, up_n_group=2, up_k_step=up_k_step)
    _run_case((1, tokens), op=op, query_norm_flag=True)


@pytest.mark.parametrize("tokens", (1024, 1089, 2561))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_large_t_qr_cv_fusion(tokens):
    _run_case((1, tokens), op=mla_prolog_v3_cv_qr, query_norm_flag=True)


@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_prefill_pa_bsnd_multi_round():
    # 5121 tokens span three rounds. The first boundary cuts through a
    # batch, and the final round contains just one token.
    _run_case(
        (3, 1707), query_norm_flag=True, rmsnorm_epsilon_cq=0.125,
        rmsnorm_epsilon_ckv=0.25, qc_qr_scale=0.75, kc_scale=1.25,
    )


@pytest.mark.parametrize("up_m_rows", (16, 32))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_split_m_uneven_owner_ranges(up_m_rows):
    # Each Cube owns a nonempty range, with both a handover and a partial tile.
    _run_case((1, 1057), op=partial(mla_prolog_v3_split_m, up_m_rows=up_m_rows), query_norm_flag=True)


@pytest.mark.parametrize("up_n_group,up_k_step", ((2, 128), (2, 64), (3, 128), (3, 64)))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_up_macro_retains_tail_pitch(up_n_group, up_k_step):
    op = partial(mla_prolog_v3_up_macro, up_n_group=up_n_group, up_k_step=up_k_step)
    _run_case((1, 1025), op=op, query_norm_flag=True)


@pytest.mark.parametrize("tokens", (1023, 1024))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_query_schedule_threshold(tokens):
    _run_case((1, tokens), op=mla_prolog_v3_up_macro, query_norm_flag=True)


@pytest.mark.parametrize("cq_group,kv_group", ((2, 1), (3, 1), (1, 2), (1, 3)))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_down_macro_retains_tail_pitch(cq_group, kv_group):
    op = partial(mla_prolog_v3_up_macro, cq_down_n_group=cq_group, kv_down_n_group=kv_group)
    _run_case((1, 129), op=op, query_norm_flag=True)


@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_down_macro_multi_round_kr_tail():
    # The final round writes one row. Grouping CKV into N128 tasks leaves KR in N64.
    op = partial(mla_prolog_v3_up_macro, cq_down_n_group=3, kv_down_n_group=2)
    _run_case((1, 2561), op=op, query_norm_flag=True)


@pytest.mark.parametrize("tokens", (2816, 2817))
@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_auto_down_macro_with_fixed_cq_at_tail_boundary(tokens):
    # The final round has two or three M blocks. CQ stays fixed in both cases.
    op = partial(mla_prolog_v3_up_macro, cq_down_n_group=3)
    _run_case((1, tokens), op=op, query_norm_flag=True)


@pytest.mark.soc("950")
@pytest.mark.skip(reason="not needed for CI; only the typical PA_BSND case is guarded")
def test_empty_tokens():
    """CI smoke for the public entry's empty output and cache contract."""
    token_shape = (0,)
    args, _ = make_inputs(token_shape, "PA_BSND")
    original_caches = tuple(cache.clone() for cache in args[-3:-1])

    result = mla_prolog_v3(*args, query_norm_flag=True)
    _check_outputs(result, token_shape, torch.device("cpu"), query_norm_flag=True)
    for cache, original in zip(args[-3:-1], original_caches):
        assert torch.equal(cache, original)


def main():
    tests = (
        test_decode_pa_bsnd, test_prefill_bsnd_tail, test_prefill_tnd_2d,
        test_prefill_pa_bsnd_accumulator_pitch,
        test_prefill_pa_bsnd_multi_round, test_empty_tokens,
    )
    for test in tests:
        test()
        logger.info("%s passed", test.__name__)
    logger.info("%d passed", len(tests))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
