# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Markdown report writers for the config-level search."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from . import perf_analyzer_meas
from .tune_task import TuneConfig
from .tune_task.space.resolved import _get_resolved_space


def _fmt_us(x: float | None) -> str:
    """Format a microsecond value: ``—`` for None, ``inf`` for non-finite, else two decimals."""
    if x is None:
        return "—"
    return f"{x:.2f}" if math.isfinite(x) else "inf"


def _torch_speedup(reference: float, span: float) -> str:
    """Only report a ratio if Torch was measured."""
    if not math.isfinite(reference) or reference <= 0:
        return "N/A"
    return f"{reference / span:.3f}×"


def convergence_table(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one row per trial with the columns of the convergence table."""
    rows = []
    for t in trials:
        rows.append(
            {
                "iteration": t.get("iteration"),
                "method": t.get("method"),
                "task": t.get("task"),
                "label": t.get("label"),
                "device_span_us": t.get("device_span_us"),
                "best_so_far_us": t.get("best_so_far_us"),
                "best_so_far_label": t.get("best_so_far_label"),
                "correctness": t.get("correctness"),
                "status": t.get("status"),
            }
        )
    return rows


def _method_ran(result: dict[str, Any]) -> bool:
    """Return True when ``result`` is the result of a method that actually ran."""
    return bool(result and result.get("method"))


class _ReportData:
    """The inputs of one report plus the values every section derives from them."""

    def __init__(
        self,
        tc: TuneConfig,
        optuna_r: dict[str, Any],
        baseline_span: float,
    ) -> None:
        """Derive the search's best span, the NPU label and the reference timings."""
        self.tc = tc
        self.spec = tc.spec
        self.optuna_r = optuna_r
        self.optuna_ran = _method_ran(optuna_r)
        self.ob = optuna_r.get("best") if self.optuna_ran else None
        self.ob_span = self.ob["device_span_us"] if self.ob else None
        self.npu = ",".join(str(i) for i in (getattr(tc, "device_ids", None) or (tc.device_id,)))
        self.t_us = self.spec.torch_us
        self.g_us = baseline_span
        self.sk_us = self.spec.skill_us


def _measurement_provenance(data: _ReportData) -> dict[str, str]:
    """Return the measurement provenance, overridden by the keys the search result recorded."""
    prov: dict[str, str] = perf_analyzer_meas.measurement_provenance()
    src_result = data.optuna_r if data.optuna_ran else {}
    if src_result:
        for k in (
            "measurement_skill",
            "measurement_backend",
            "measurement_contract",
            "measurement_objective",
            "measurement_entrypoint",
            "measurement_artifact_path",
        ):
            if src_result.get(k):
                prov[k] = src_result[k]
    return prov


def _budget_line(tc: TuneConfig) -> str:
    """Return the overview line that describes the budget and early-stop rule."""
    if tc.early_stop_pct and tc.early_stop_pct > 0:
        return (
            f"- Budget: {tc.budget} valid measurements. Early stop if "
            f">= {tc.early_stop_pct}% improvement or "
            f"{tc.max_consecutive_non_improving} consecutive non-improving."
        )
    return (
        f"- Budget: {tc.budget} valid measurements. No improvement-"
        f"threshold early stop (no acceleration-percentage "
        f"requirement); stops on {tc.max_consecutive_non_improving} "
        f"consecutive non-improving if armed."
    )


def _search_phases(tc: TuneConfig) -> str:
    """Name the phases of the search that this run's settings switch on."""
    phases = ["warmup"]
    if getattr(tc, "guided_search", False):
        phases.append("guided configuration moves")
    phases.append("Optuna TPE")
    if float(getattr(tc, "refine_start", 0.0) or 0.0) > 0:
        phases.append("refinement")
    return ", ".join(phases)


def _overview_section(data: _ReportData) -> list[str]:
    """Return the lines of section 1 (overview)."""
    tc, spec = data.tc, data.spec
    prov = _measurement_provenance(data)
    meas_entry = prov.get("measurement_entrypoint")
    meas_skill = prov.get("measurement_skill", perf_analyzer_meas.MEASUREMENT_SKILL)
    return [
        f"# {tc.task} — Black-Box Tuning Report\n",
        "## 1. Overview\n",
        f"- Operator: `{tc.task}`",
        f"- Impl: `{spec.impl_path}`",
        f"- Golden: `{spec.golden_path}`",
        f"- Test: `{spec.test_path}`",
        f"- Device: NPU device(s) {data.npu}, `runtime_debug_mode=1`",
        "- Objective: minimize `device_span_us`",
        f"- Measurement skill: `{meas_skill}` (the agent MUST invoke "
        f"this skill for timing -- importing analyze_perf.py is NOT "
        f"equivalent to invoking the skill).",
        f"- Measurement backend: `{prov.get('measurement_backend')}` "
        f"(contract: {prov.get('measurement_contract')}, objective: "
        f"{prov.get('measurement_objective')}). Timing is parsed from "
        f"`bubble_analysis.log` by the same `analyze_perf.py` the "
        f"perf-analyzer skill uses -- no inline parser fallback.",
        f"- Measurement entrypoint: `{meas_entry}`",
        f"- Search: {_search_phases(tc)}.",
        _budget_line(tc),
        "- Scope: kernel configuration knobs. Every candidate must pass the golden comparison.\n",
    ]


def _method_row(data: _ReportData, name: str, result: dict[str, Any], best_span: float | None) -> str:
    """Return the comparison-table row of the search (or its not-run row)."""
    npu, t_us, g_us = data.npu, data.t_us, data.g_us
    if not _method_ran(result):
        return f"| {name} | — | — | — | — | — | — | — | not run |"
    if best_span:
        return (
            f"| {name} | CPU | NPU:{npu} | {best_span:.2f} | "
            f"{_torch_speedup(t_us, best_span)} | {g_us / best_span:.3f}× | "
            f"{result['candidates_evaluated']} | PASS | "
            f"{result['early_stop_reason'] or 'budget_exhausted'} |"
        )
    return f"| {name} | CPU | NPU:{npu} | — | — | — | {result['candidates_evaluated']} | — | no valid candidate |"


# Correctness column of the delivered row, by ``finalist.delivery_status``: the candidates'
# golden comparison passed in every case; the op's own test is reported next to it.
_DELIVERY_VERDICTS = {
    "passed": "PASS (delivery test passed)",
    "unverified": "PASS (delivery test could not judge)",
    "blocked": "original kept (delivery test fails here)",
    "original": "PASS",
    "not_tested": "PASS",
}


def _finalist_row(data: _ReportData) -> list[str]:
    """Return the comparison-table row of the delivered finalist, if there is one."""
    fin = data.optuna_r.get("finalist") if data.optuna_ran else None
    if not (fin and fin.get("delivered_label")):
        return []
    verdict = _DELIVERY_VERDICTS.get(str(fin.get("delivery_status")), "PASS")
    f_us = float(fin["delivered_median_us"])
    t_us, g_us = data.t_us, data.g_us
    return [
        f"| delivered: finalist re-measure (median) | — | NPU:{data.npu} | {f_us:.2f} | "
        f"{_torch_speedup(t_us, f_us)} | {g_us / f_us:.3f}× | "
        f"{len(fin.get('finalists') or [])} × {1 + int(fin.get('remeasures', 0))} | "
        f"{verdict} | {fin['delivered_label']} |"
    ]


def _comparison_section(data: _ReportData) -> list[str]:
    """Return the lines of section 2 (comparison table)."""
    npu, t_us, g_us, sk_us = data.npu, data.t_us, data.g_us, data.sk_us
    lines = [
        "## 2. Comparison\n",
        "| method | optimizer_device | evaluation_device | device_span_us | "
        "speedup_vs_torch | speedup_vs_generated | candidates | correctness | status |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| generated PyPTO | — | NPU:{npu} | {_fmt_us(g_us)} | "
        f"{_torch_speedup(t_us, g_us)} | 1.000× | 1 | "
        f"{'PASS' if math.isfinite(g_us) else 'FAIL'} | baseline |",
    ]
    if sk_us > 0:
        lines.append(
            f"| pypto-op-perf-tune | — | NPU:{npu} | {_fmt_us(sk_us)} | "
            f"{_torch_speedup(t_us, sk_us)} | {g_us / sk_us:.3f}× | — | PASS | reference (skill) |"
        )
    lines.append(_method_row(data, "Optuna", data.optuna_r, data.ob_span))
    lines.extend(_finalist_row(data))
    lines.append("")
    return lines


def _space_section(resolved) -> list[str]:
    """Return the lines of section 3 (search space)."""
    lines = [
        "## 3. Search space\n",
        "- Grid: DEFAULT_KNOB_GRIDS filtered by discovered patch sites",
        f"- Factorized shape: `{resolved.shape}`",
        f"- Total configurations: {resolved.size}",
        f"- Baseline in space: `{resolved.baseline_in_space()}`",
        "```",
    ]
    for knob, vals in resolved.knobs.items():
        lines.append(f"  {knob} ∈ {vals}  (baseline: {resolved.baseline_config.get(knob)})")
    lines.append("```\n")
    return lines


def _result_header(tc: TuneConfig, result: dict[str, Any], best: dict[str, Any], best_span: float) -> list[str]:
    """Return the best/candidates lines that open a method's result section."""
    return [
        f"- Best: **{best_span:.2f}us** (config: `{best['config']}`)",
        f"- Candidates: {result['candidates_evaluated']}/{tc.budget}, stopped: {result['early_stop_reason'] or 'no'}",
        "",
    ]


def _optuna_section(data: _ReportData) -> list[str]:
    """Return the lines of section 4 (Optuna result)."""
    lines = ["## 4. Optuna result\n"]
    if data.optuna_ran and data.ob:
        lines.extend(_result_header(data.tc, data.optuna_r, data.ob, data.ob_span))
        lines.append("| trial | config | device_span_us | valid |")
        lines.append("|---|---|---|---|")
        for t in data.optuna_r["trials"]:
            lines.append(
                f"| {t.get('label')} | {t.get('config')} | " f"{_fmt_us(t.get('device_span_us'))} | {t.get('valid')} |"
            )
    elif data.optuna_ran:
        lines.append("- No valid candidate.")
    else:
        lines.append("- The search did not run.")
    lines.append("")
    return lines


def write_task_report(
    tc: TuneConfig,
    optuna_r: dict[str, Any],
    baseline_span: float,
    out_dir: Path,
) -> None:
    """Write ``CONFIG_SEARCH_REPORT.md`` (overview, comparison, space, results, convergence) to ``out_dir``."""
    resolved = _get_resolved_space(
        tc.spec,
        impl_src=tc.generated_impl_path.read_text(encoding="utf-8") if tc.generated_impl_path.is_file() else None,
        tc=tc,
    )
    data = _ReportData(tc, optuna_r, baseline_span)
    lines = _overview_section(data)
    lines.extend(_comparison_section(data))
    lines.extend(_space_section(resolved))
    lines.extend(_optuna_section(data))
    lines.append("## 5. Convergence (iteration vs best_so_far_us)\n")
    lines.append(_convergence_md(optuna_r.get("trials", []) if data.optuna_ran else []))
    (out_dir / "CONFIG_SEARCH_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _convergence_md(optuna_trials: list[dict]) -> str:
    """Return the markdown convergence table of the search's trials."""
    out = ["| method | iteration | device_span_us | best_so_far_us | best_so_far_label |", "|---|---|---|---|---|"]
    for t in optuna_trials:
        out.append(
            f"| optuna | {t.get('iteration')} | "
            f"{_fmt_us(t.get('device_span_us'))} | "
            f"{_fmt_us(t.get('best_so_far_us'))} | {t.get('best_so_far_label')} |"
        )
    out.append("")
    return "\n".join(out)
