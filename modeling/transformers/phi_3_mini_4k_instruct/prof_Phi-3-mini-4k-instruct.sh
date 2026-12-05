#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# CANN Open Software License Agreement Version 2.0

# Kernel-level profiling for Phi-3-mini-4k-instruct using msprof
# Compares baseline vs PyPTO at the operator level

set -e

MSPROF="$(which msprof 2>/dev/null || echo 'msprof')"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_PATH="${PHI3_MODEL_PATH:?请设置环境变量 PHI3_MODEL_PATH，指向模型权重目录}"
INPUT_FILE="${SCRIPT_DIR}/sample_inputs.txt"
OUTPUT_LENGTH=20
PROF_OUTPUT="${SCRIPT_DIR}/msprof_output"

ASK_SCRIPT="${SCRIPT_DIR}/ask_Phi-3-mini-4k-instruct.py"
BASELINE_CMD="python3 ${ASK_SCRIPT} --model-path ${MODEL_PATH} --sentence_file ${INPUT_FILE} --output_length ${OUTPUT_LENGTH}"
PYPTO_CMD="python3 ${ASK_SCRIPT} --model-path ${MODEL_PATH} --sentence_file ${INPUT_FILE} --output_length ${OUTPUT_LENGTH} --use_pypto"

echo "========================================"
echo "  msprof Kernel-Level Profiling"
echo "  Model: Phi-3-mini-4k-instruct"
echo "========================================"
echo ""
echo "Output tokens per run: ${OUTPUT_LENGTH} (keep small for profiling)"
echo "Output dir: ${PROF_OUTPUT}"
echo ""

# ---- Phase 1: Baseline ----
echo ">>> Phase 1: Profiling Baseline..."
rm -rf "${PROF_OUTPUT}/baseline"
${MSPROF} \
    --output="${PROF_OUTPUT}/baseline" \
    --application="${BASELINE_CMD}" \
    --aic-metrics=ArithmeticUtilization \
    --task-time=on \
    --ai-core=on

echo ""

# ---- Phase 2: PyPTO ----
echo ">>> Phase 2: Profiling PyPTO..."
rm -rf "${PROF_OUTPUT}/pypto"
${MSPROF} \
    --output="${PROF_OUTPUT}/pypto" \
    --application="${PYPTO_CMD}" \
    --aic-metrics=ArithmeticUtilization \
    --task-time=on \
    --ai-core=on

echo ""
echo "========================================"
echo "  Profiling Complete"
echo "========================================"
echo ""
echo "Output directories:"
echo "  Baseline: ${PROF_OUTPUT}/baseline"
echo "  PyPTO:    ${PROF_OUTPUT}/pypto"
echo ""
echo "Key files in each directory:"
echo "  device_*/summary/op_statistic_*.csv   — op timing summary"
echo "  device_*/timeline/*.json              — Chrome trace timeline"
echo "  device_*/aicore_metrics_*.csv         — AI Core utilization"
echo ""
echo "Compare: diff <(sort baseline/summary/op_statistic_*.csv) <(sort pypto/summary/op_statistic_*.csv)"
echo ""

# ---- Quick op-level comparison if files exist ----
echo ""
echo ">>> Op-level time comparison:"
python3 -c "
import glob, csv
from collections import defaultdict

def read_op_summary(dir_label):
    pattern = f'${PROF_OUTPUT}/{dir_label}/device_*/summary/op_statistic_*.csv'
    files = glob.glob(pattern)
    if not files:
        print(f'  {dir_label}: no op_statistic_*.csv found')
        return {}
    ops = {}
    with open(files[0]) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get('Op Name', row.get('op_name', ''))
            try:
                time_us = float(row.get('Task Time(us)', row.get('task_time', 0)))
            except (ValueError, TypeError):
                continue
            ops[name] = time_us
    return ops

baseline = read_op_summary('baseline')
pypto = read_op_summary('pypto')

if baseline and pypto:
    all_ops = sorted(set(baseline) | set(pypto), key=lambda x: baseline.get(x,0)+pypto.get(x,0), reverse=True)[:15]
    print(f\"{'Operator':<40} {'Baseline(us)':>14} {'PyPTO(us)':>14} {'Diff':>10}\")
    print('-' * 80)
    for op in all_ops:
        bv = baseline.get(op, 0)
        pv = pypto.get(op, 0)
        diff = pv - bv
        print(f'{op:<40} {bv:>14.1f} {pv:>14.1f} {diff:>+10.1f}')
"
