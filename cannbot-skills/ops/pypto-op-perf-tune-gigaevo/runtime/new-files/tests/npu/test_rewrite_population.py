# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Policy tests can run without NPU, model services, or optional framework deps.
"""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "_rewrite_population_test_subject", ROOT / "gigaevo/npu/rewrite_population.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
BASE = (
    ROOT
    / "problems/pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax/initial_programs/baseline.py"
).read_text()


def record(
    index, latency, kind="parameter_tuning", parent=None, structure=None, **more
):
    return dict(
        index=index,
        id=str(index),
        parent_id=parent,
        structure_id=structure or str(index),
        valid=True,
        latency_us=latency,
        kind=kind,
        **more,
    )


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.p = m.RewritePopulation()
        self.p.ingest(record(0, 100, "seed"))

    def rewrite(self):
        self.p.ingest(
            record(
                1,
                150,
                "structural_rewrite",
                "0",
                promising=True,
                promise_reason="Fused dataflow; new row tile remains untuned",
                followup_ideas=["Tune the new vector row tile"],
            )
        )

    def test_slower_correct_rewrite_survives_without_replacing_champion(self):
        self.rewrite()
        self.assertEqual(self.p.champion()["id"], "0")
        menu = self.p.selection_menu()
        self.assertEqual(len(menu), 2)
        self.assertGreater(
            next(r for r in menu if r["id"] == "1")["exploration_multiplier"], 1
        )

    def test_three_offspring_share_credit_across_structural_descendants(self):
        self.rewrite()
        for i in range(2, 5):
            self.p.ingest(
                record(
                    i,
                    160 - i,
                    "structural_rewrite",
                    str(i - 1),
                    promising=True,
                    followup_ideas=["Again"],
                )
            )
        self.assertEqual(list(self.p.lineages), ["1"])
        self.assertEqual(self.p.lineages["1"]["spent"], 3)
        self.p.ingest(
            record(
                5,
                160,
                "structural_rewrite",
                "4",
                promising=True,
                followup_ideas=["Again"],
            )
        )
        self.assertEqual(self.p.lineages["1"]["spent"], 3)
        self.assertTrue(
            all(r["exploration_multiplier"] == 1 for r in self.p.selection_menu())
        )

    def test_invalid_offspring_consumes_credit_but_cannot_be_parent(self):
        self.rewrite()
        r = record(2, 0, parent="1")
        r["valid"] = False
        self.p.ingest(r)
        self.assertEqual(self.p.lineages["1"]["spent"], 1)
        self.assertNotIn("2", [r["id"] for r in self.p.selection_menu()])

    def test_failed_rewrite_gets_no_bonus(self):
        r = record(
            1, 0, "structural_rewrite", "0", promising=True, followup_ideas=["Tune"]
        )
        r["valid"] = False
        self.p.ingest(r)
        self.assertFalse(self.p.lineages)

    def test_no_followup_is_not_promising(self):
        self.p.ingest(
            record(1, 150, "structural_rewrite", "0", promising=True, followup_ideas=[])
        )
        self.assertFalse(self.p.lineages)

    def test_historical_timing_retained_but_disqualified_source_not_selected(self):
        self.p.ingest(record(1, 20, parent="0", correctness_disqualified=True))
        self.assertEqual(self.p.champion()["id"], "0")
        self.assertNotIn("1", [x["id"] for x in self.p.selection_menu()])
        self.assertEqual(self.p.records[-1]["latency_us"], 20)
        self.assertTrue(self.p.records[-1]["valid"])

    def test_sampler_can_revisit_slower_parent_in_ordinary_iterations(self):
        self.rewrite()
        selected = {self.p.select(i)[0]["id"] for i in range(50)}
        self.assertEqual(selected, {"0", "1"})
        self.assertEqual(self.p.select(84), self.p.select(84))

    def test_tile_siblings_do_not_multiply_selection_mass(self):
        self.rewrite()
        self.p.ingest(record(2, 120, parent="1", structure="1"))
        menu = self.p.selection_menu()
        self.assertEqual(len(menu), 2)
        self.assertIn("2", [r["id"] for r in menu])
        self.assertNotIn("1", [r["id"] for r in menu])

    def test_replay_preserves_population_and_remaining_allowance(self):
        self.rewrite()
        self.p.ingest(record(2, 125, parent="1"))
        recovered = m.RewritePopulation()
        for row in json.loads(json.dumps(self.p.records)):
            recovered.ingest(row)
        self.assertEqual(self.p.dump(), recovered.dump())
        self.assertEqual(self.p.select(42), recovered.select(42))

    def test_explicit_abandon_removes_only_bonus(self):
        self.rewrite()
        self.p.ingest(record(2, 120, parent="1", abandon_lineage=True))
        self.assertTrue(
            all(x["exploration_multiplier"] == 1 for x in self.p.selection_menu())
        )
        self.assertEqual(len(self.p.valid()), 3)

    def test_better_descendant_updates_real_champion(self):
        self.rewrite()
        self.p.ingest(record(2, 80, parent="1"))
        self.assertEqual(self.p.champion()["id"], "2")

    def test_normalized_fitness_weights_are_scale_invariant(self):
        a = m.fitness_weights([1, 2, 3])
        b = m.fitness_weights([100, 200, 300])
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y)
        self.assertAlmostEqual(sum(a), 1)
        self.assertLess(a[0], a[2])


class SourceContractTests(unittest.TestCase):
    def test_existing_configuration_call_may_gain_options(self):
        changed = BASE.replace(
            "pypto.set_pass_options(sg_set_scope=1)",
            "pypto.set_pass_options(sg_set_scope=1, vec_nbuffer_setting={-2:1,-1:2}, cube_l1_reuse_setting={-1:4})",
            1,
        )
        self.assertNotEqual(BASE, changed)
        m.validate_rewrite_contract(BASE, changed)
        self.assertEqual(m.intervention_kind(BASE, changed), "parameter_tuning")

    def test_actual_compute_change_classified_independently_of_idea_label(self):
        changed = BASE.replace(
            "normalized_t = pypto.div(centered_t, pypto.sqrt(pypto.add(variance_t, 1e-5)))",
            "normalized_t = pypto.mul(centered_t, pypto.rsqrt(pypto.add(variance_t, 1e-5)))",
        )
        self.assertEqual(m.intervention_kind(BASE, changed), "structural_rewrite")

    def test_pypto_parser_failure_enters_repair_without_masking_transport(self):
        self.assertTrue(
            m.is_candidate_execution_error(
                "pypto.error.RenderedParserError: ASSERT FAILED: ErrCode: FC3000! "
                "Enum: MatmulErrorCode::ERR_PARAM_INVALID\n"
                "Bias tensor shape of the penultimate dimension mismatch"
            )
        )
        for message in [
            "ConnectionResetError: worker disconnected",
            "TimeoutError: worker exceeded deadline",
            "No device timing found",
        ]:
            self.assertFalse(m.is_candidate_execution_error(message))
        transient = "pypto.error.PyptoGeneralError: ErrCode: F71008! Enum: HostLauncherErr::MAP_REG_ADDR_FAILED"
        self.assertTrue(m.is_transient_npu_error(transient))
        self.assertFalse(m.is_candidate_execution_error(transient))
        self.assertFalse(
            m.is_transient_npu_error(
                "pypto.error.RenderedParserError: FC3000 bias mismatch"
            )
        )

    def test_baseline_and_parameter_edit_allowed(self):
        m.validate_rewrite_contract(BASE, BASE)
        changed = BASE.replace("BN_VEC_N = 32", "BN_VEC_N = 64")
        m.validate_rewrite_contract(BASE, changed)
        self.assertEqual(m.structure_id(BASE), m.structure_id(changed))
        self.assertNotEqual(m.source_id(BASE), m.source_id(changed))

    def test_compute_rewrite_allowed_and_has_new_structure(self):
        changed = BASE.replace(
            "normalized_t = pypto.div(centered_t, pypto.sqrt(pypto.add(variance_t, 1e-5)))",
            "normalized_t = pypto.mul(centered_t, pypto.rsqrt(pypto.add(variance_t, 1e-5)))",
        )
        m.validate_rewrite_contract(BASE, changed)
        self.assertNotEqual(m.structure_id(BASE), m.structure_id(changed))

    def test_inputs_dimensions_and_host_arithmetic_remain_guarded(self):
        for old, new in [
            ("manual_seed(84)", "manual_seed(85)"),
            ("_M = 64", "_M = 32"),
            ("return inputs['out']", "return torch.softmax(inputs['x'], dim=1)"),
        ]:
            with self.assertRaises(ValueError):
                m.validate_rewrite_contract(BASE, BASE.replace(old, new))

    def test_dispatch_can_split_into_multiple_jit_calls(self):
        extra = (
            '\n@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})\n'
            'def another_kernel(out: pypto.Tensor([_M, _N], pypto.DT_FP32)):\n'
            '    out[:] = pypto.add(out, 0.0)\n'
        )
        changed = BASE + extra
        changed = changed.replace(
            "        torch.npu.synchronize()",
            "        another_kernel(inputs['out'])\n        torch.npu.synchronize()",
        )
        m.validate_rewrite_contract(BASE, changed)

    def test_arbitrary_module_execution_and_missing_entrypoint_rejected(self):
        with self.assertRaises(ValueError):
            m.validate_rewrite_contract(BASE, BASE + '\nprint("wrong")\n')
        with self.assertRaises(ValueError):
            m.validate_rewrite_contract(
                BASE, BASE.replace("def entrypoint():", "def different_entrypoint():")
            )


class CaptureSummaryTests(unittest.TestCase):
    def test_invalid_reference_does_not_discard_independent_valid_idea(self):
        ideas = [
            SimpleNamespace(id="bad-reuse"),
            SimpleNamespace(id="valid-profile-idea"),
            SimpleNamespace(id="bad-metric"),
        ]

        def validate(idea):
            if idea.id != "valid-profile-idea":
                raise ValueError("invalid citation or reuse reference")

        accepted, rejected = m.valid_idea_subset(ideas, validate)
        self.assertEqual([x.id for x in accepted], ["valid-profile-idea"])
        self.assertEqual([x["id"] for x in rejected], ["bad-reuse", "bad-metric"])

    def test_exact_runner_metrics_and_unambiguous_kernel_fields_are_citable(self):
        report = {
            "runners": {
                "pypto": {
                    "status": "completed",
                    "metrics": {"program_sync_op_count": 91},
                    "kernels": [{"task_duration_max_us": 8.66015625}],
                },
                "cann": {
                    "status": "completed",
                    "metrics": {},
                    "top_kernels": [
                        {
                            "pipe_counters": {
                                "aiv_scalar_ratio": 0.787,
                                "aiv_scalar_time(us)": 14.316,
                            }
                        }
                    ],
                },
            }
        }
        facts = {r["evidence_id"]: r for r in m.capture_summary_evidence(report)}
        self.assertEqual(facts["pypto"]["program_sync_op_count"], 91)
        self.assertEqual(facts["pypto"]["task_duration_max_us"], 8.66015625)
        self.assertEqual(facts["cann"]["aiv_scalar_ratio"], 0.787)
        self.assertEqual(facts["cann.k0"]["aiv_scalar_time_us"], 14.316)
        self.assertEqual(facts["cann.k0"]["aiv_scalar_time(us)"], 14.316)

    def test_multi_kernel_counters_require_qualified_scope_and_failed_capture_is_excluded(
        self,
    ):
        report = {
            "runners": {
                "cann": {
                    "status": "completed",
                    "metrics": {},
                    "top_kernels": [
                        {"pipe_counters": {"aiv_scalar_ratio": 0.3}},
                        {"pipe_counters": {"aiv_scalar_ratio": 0.8}},
                    ],
                },
                "pypto": {"status": "failed", "metrics": {"program_sync_op_count": 91}},
            }
        }
        facts = {r["evidence_id"]: r for r in m.capture_summary_evidence(report)}
        self.assertNotIn("aiv_scalar_ratio", facts["cann"])
        self.assertEqual(facts["cann.k1"]["aiv_scalar_ratio"], 0.8)
        self.assertNotIn("pypto", facts)


class ReviewRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_source_timeout_can_be_repaired_after_successful_health_probe(self):
        async def probe():
            return {"is_valid": 1.0}

        result = await m.classify_preflight_timeout(probe)
        self.assertEqual(result["is_valid"], 0)
        self.assertEqual(result["execution_timeout"], 1)
        self.assertNotIn("device_span_us", result)

    async def test_failed_health_does_not_label_candidate_invalid(self):
        async def probe():
            return {"is_valid": 0.0}

        with self.assertRaises(TimeoutError):
            await m.classify_preflight_timeout(probe)

    async def test_device_probe_failure_stays_an_infrastructure_failure(self):
        async def probe():
            raise ConnectionError("device unavailable")

        with self.assertRaises(ConnectionError):
            await m.classify_preflight_timeout(probe)

    async def test_invalid_review_gets_feedback_before_accepting_corrected_review(self):
        calls = []
        rejected = []

        async def request(feedback):
            calls.append(feedback)
            return "bad" if feedback is None else "correct"

        def validate(value):
            if value == "bad":
                raise ValueError(
                    "Unrecognized current metric citation: k0.AIV/start_wave_count"
                )

        result = await m.validated_rewrite_review(
            request, validate, lambda *args: rejected.append(args)
        )
        self.assertEqual(result, "correct")
        self.assertEqual(len(calls), 2)
        self.assertIn("start_wave_count", calls[1])
        self.assertEqual(len(rejected), 1)

    async def test_invalid_review_is_bounded_and_never_silently_accepted(self):
        calls = []
        rejected = []

        async def request(feedback):
            calls.append(feedback)
            return "bad"

        def validate(value):
            raise ValueError("unsupported metric")

        with self.assertRaises(m.ModelDeliveryError):
            await m.validated_rewrite_review(
                request, validate, lambda *args: rejected.append(args)
            )
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(rejected), 3)


class DeliveryRecoveryTests(unittest.TestCase):
    def test_sdk_completion_limit_is_a_bounded_delivery_retry(self):
        self.assertTrue(
            m.retryable_failure(
                {"type": "LengthFinishReasonError", "error": "length limit reached"}
            )
        )

    def test_sdk_length_exception_exposes_only_answer_content(self):
        exc = type("LengthFinishReasonError", (Exception,), {})()
        exc.completion = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"ideas":[{"id":"complete"}, {"id":"trunc',
                        reasoning_content="hidden",
                    )
                )
            ]
        )
        self.assertEqual(
            m.complete_idea_records(m.length_limited_answer(exc)), [{"id": "complete"}]
        )

    def test_sdk_length_exception_never_recovers_reasoning_as_answer(self):
        exc = type("LengthFinishReasonError", (Exception,), {})()
        exc.completion = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None, reasoning_content='{"ideas":[{"id":"hidden"}]}'
                    )
                )
            ]
        )
        self.assertIsNone(m.length_limited_answer(exc))
        self.assertIsNone(m.length_limited_answer(ValueError("unrelated")))

    def test_incomplete_upstream_payload_is_retriable(self):
        self.assertTrue(
            m.retryable_failure(
                {
                    "type": "APIError",
                    "error": "Upstream error from DeepInfra: Exception: Response payload is not completed",
                }
            )
        )
        self.assertTrue(
            m.retryable_failure(
                {
                    "type": "ValueError",
                    "error": "Unterminated string starting at: line 1 column 3571 (char 3570)",
                }
            )
        )

    def test_auth_and_source_contract_failures_are_not_transport_retries(self):
        for item in [
            {"type": "AuthenticationError", "error": "Invalid key"},
            {
                "type": "ValueError",
                "error": "make_inputs must remain identical to the frozen baseline",
            },
        ]:
            self.assertFalse(m.retryable_failure(item))

    def test_retry_allowance_resets_after_checkpoint_progress(self):
        budget = m.CheckpointRetryBudget()
        for candidate in range(12):
            self.assertTrue(budget.note_failure(str(candidate)))
            self.assertEqual(budget.failures, 1)

    def test_same_checkpoint_failure_bound_survives_reload(self):
        budget = m.CheckpointRetryBudget()
        for _ in range(4):
            self.assertTrue(budget.note_failure("candidate5:ideas"))
        restored = m.CheckpointRetryBudget(**budget.dump())
        self.assertFalse(restored.note_failure("candidate5:ideas"))

    def test_complete_records_before_truncated_idea_are_preserved_exactly(self):
        idea = {
            "id": "valid",
            "summary": 'quoted "value" with } and [ chars',
            "evidence": [{"value": 1.25}],
        }
        text = '{"ideas":[' + json.dumps(idea) + ', {"id":"trunca'
        self.assertEqual(m.complete_idea_records(text), [idea])

    def test_incomplete_first_record_or_unrelated_envelope_is_not_repaired(self):
        self.assertEqual(m.complete_idea_records('{"ideas":[{"id":"cut'), [])
        self.assertEqual(m.complete_idea_records('{"reasoning":[{"id":"valid"}]}'), [])


if __name__ == "__main__":
    unittest.main()
