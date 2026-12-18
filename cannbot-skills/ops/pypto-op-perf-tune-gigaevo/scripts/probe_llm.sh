#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# probe_llm.sh — will the saved mutation LLM carry a launch? Prints a verdict; never prints the key.
#
#   probe_llm.sh reach                 1. the saved endpoint, key and model answer at all
#                                     (the preflight of SKILL.md Step 0.5a, after the bootstrap)
#   probe_llm.sh <NAME>                1-3 on problem <NAME>: also how many requests the key serves at
#                                     once, and whether the engine's own mutation request on the
#                                     baseline comes back as a program that parses
#                                     (after the baseline gate, before the launch)
#
#   <NAME> is the problem's name under the runtime's problems/, or its directory's path.
#
# The settings are the ones the launch will use, read as the LLM block of SKILL.md Step 5b
# reads them: saved once by scripts/configure_llm.sh, with the operator's word for this run
# only in front of the script, as in front of the LLM block:
#   MODE=engine|guided   default guided, the skill's default mode (engine: the saved effort, a
#                        fan-out of MAX_IN_FLIGHT, default 8; guided: the effort low, no fan-out)
#   MODEL=<code>   LLM_REASONING_EFFORT=<effort>   MAX_TOKENS=<n>   USER_ENDPOINT=<url the user named>
#   LLM_STRUCTURED_OUTPUT_METHOD=<json_schema|function_calling|json_mode|auto>   default json_schema,
#                        the preset's value (a strict JSON-schema response format); the word an
#                        endpoint without it needs, as in front of the LLM block
#   MAX_IN_FLIGHT=<fan-out of the launch>
#   BASELINE_GATE_LOG=<file>   the baseline gate's saved output: the probe reads the baseline's
#                              metrics from its `BASELINE OK: {...}` line. Default: the problem's
#                              own baseline_gate.log, when there is one. BASELINE_METRICS='<one JSON
#                              object>' gives them directly. With neither, the block the probe sends
#                              carries the metric sentinels and says so
#   GIGAEVO_NPU_ROOT, GIGAEVO_PYTHON, GIGAEVO_LLM_ENV as for the launch; unset, they come from
#   the record the bootstrap wrote (<skill>/_runtime/runtime_env.json)
#
# A mutation request at the max effort takes minutes (measured: 6-20 min; about a minute at
# low): run the full probe detached, as the launch runs, and read its log (SKILL.md Step 0.5a).
#
# Exit status: 0 the launch may go, 1 it may not (the last lines say why), 2 the probe could
# not run. The key goes to the probe's process only, in its environment, and is printed masked.
set -u

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd 2>/dev/null)"   # as bootstrap_runtime.sh locates it
[ -f "$SKILL_DIR/scripts/bootstrap_runtime.sh" ] || { echo "probe_llm.sh: cannot locate the skill directory (got '$SKILL_DIR')" >&2; exit 2; }
RECORD="$SKILL_DIR/_runtime/runtime_env.json"

usage() {
    sed -n '/^# probe_llm.sh/,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}
die() { echo "probe_llm.sh: $*" >&2; exit 2; }

case "${1:-}" in -h|--help|help) usage; exit 0 ;; esac
[ -f "$RECORD" ] || die "no $RECORD — run scripts/bootstrap_runtime.sh first"

field() { sed -n 's/^ *"'"$1"'": *"\(.*\)",\{0,1\}$/\1/p' "$RECORD" 2>/dev/null; }
ROOT="${GIGAEVO_NPU_ROOT:-$(field gigaevo_root)}"
LLM_ENV="${GIGAEVO_LLM_ENV:-$(field llm_env)}"
GIGAEVO_PYTHON="${GIGAEVO_PYTHON:-$(field python)}"
[ -n "$GIGAEVO_PYTHON" ] || GIGAEVO_PYTHON=python3
[ -n "$ROOT" ] && [ -f "$ROOT/run.py" ] || die "no runtime at '${ROOT:-?}' — run scripts/bootstrap_runtime.sh (or set GIGAEVO_NPU_ROOT)"
[ -f "$ROOT/tools/probe_llm.py" ] || die "$ROOT has no tools/probe_llm.py — run scripts/bootstrap_runtime.sh: it brings a runtime up to date"

# --- the LLM: the settings saved once (Step 5a), read as data, never with `source`. ---
saved() { { sed -n "s/^$1=//p" "$LLM_ENV" 2>/dev/null || true; } | tail -1 | tr -d "\"'\r"; }
SAVED_KEY="$(saved OPENAI_API_KEY)"
SAVED_URL="$(saved OPENAI_BASE_URL)"
SAVED_MODEL="$(saved GIGAEVO_MODEL)"
SAVED_EFFORT="$(saved GIGAEVO_LLM_REASONING_EFFORT)"
SAVED_TOKENS="$(saved GIGAEVO_MAX_TOKENS)"
if [ -z "$SAVED_KEY" ] || [ -z "$SAVED_URL" ] || [ -z "$SAVED_MODEL" ]; then
    cat <<ADVICE
probe_llm.sh: no usable LLM settings for this skill's mutations: ${LLM_ENV:-<no settings file: no llm_env in $RECORD>}
(the endpoint base URL, the API key and the model code must all be saved there).
Ask the user for them (SKILL.md Step 5a) and save them once; every later run reuses them:

    bash $SKILL_DIR/scripts/configure_llm.sh                     # asks, on a terminal
    bash $SKILL_DIR/scripts/configure_llm.sh --set OPENAI_BASE_URL=<endpoint> OPENAI_API_KEY=<key> GIGAEVO_MODEL=<model-code>

Do not look for credentials anywhere else and never use another account's key.
ADVICE
    exit 2
fi

WHAT=all
NAME=""
case "${1:-}" in
    reach) WHAT=reach ;;
    ?*) NAME="$1" ;;
esac
if [ "$WHAT" = all ]; then
    NAME="${NAME:-${PROBLEM:-}}"
    [ -n "$NAME" ] || { usage >&2; echo >&2; echo "probe_llm.sh: name the problem (problems/<NAME> of the runtime), or set PROBLEM" >&2; exit 2; }
    case "$NAME" in /*|./*) PROBLEM_DIR="$NAME" ;; *) PROBLEM_DIR="$ROOT/problems/$NAME" ;; esac
    [ -f "$PROBLEM_DIR/metrics.yaml" ] || die "$PROBLEM_DIR is not a problem directory (no metrics.yaml)"
fi

# The operator's word in THIS conversation, for this run only; unset = the default. The mode's
# default effort is the LLM block's: low for the profile-guided search, and the saved one for
# the engine — low as well, unless another was saved.
MODE="${MODE:-guided}"
case "$MODE" in
    engine) DEFAULT_EFFORT="${SAVED_EFFORT:-low}" ;;
    guided) DEFAULT_EFFORT=low ;;
    *) die "MODE must be engine or guided (got '$MODE')" ;;
esac
FANOUT=0   # the search is sequential: it has no fan-out
if [ "$MODE" = engine ]; then
    FANOUT="${MAX_IN_FLIGHT:-8}"   # what the key serves (the probe's number, then the LLM block's)
    case "$FANOUT" in ""|*[!0-9]*|0) echo "FATAL: MAX_IN_FLIGHT must be a positive integer (the fan-out the launch will use); got '$FANOUT'"; exit 2 ;; esac
fi
MODEL="${MODEL:-$SAVED_MODEL}"
MAX_TOKENS="${MAX_TOKENS:-${SAVED_TOKENS:-65536}}"
USER_ENDPOINT="${USER_ENDPOINT:-}"   # only the endpoint the user named in chat. Never pass it empty.
LLM_REASONING_EFFORT="${LLM_REASONING_EFFORT:-$DEFAULT_EFFORT}"
# How the shape of an answer is asked for: the preset's value unless the operator's word names
# another — the same word, and the same list of values, as in front of the LLM block.
method_args=()
case "${LLM_STRUCTURED_OUTPUT_METHOD:-}" in
    "") ;;
    json_schema|function_calling|json_mode|auto) method_args=(--structured-output-method "$LLM_STRUCTURED_OUTPUT_METHOD") ;;
    *) die "LLM_STRUCTURED_OUTPUT_METHOD must be json_schema, function_calling, json_mode or auto (got '$LLM_STRUCTURED_OUTPUT_METHOD')" ;;
esac

common=("--base-url" "${USER_ENDPOINT:-$SAVED_URL}" "--model" "$MODEL")
if [ "$WHAT" = reach ]; then
    OPENAI_API_KEY="$SAVED_KEY" exec "$GIGAEVO_PYTHON" "$ROOT/tools/probe_llm.py" reach "${common[@]}"
fi
args=("${common[@]}" "--effort" "$LLM_REASONING_EFFORT" "--max-tokens" "$MAX_TOKENS"
      "--mode" "$MODE" "--fanout" "$FANOUT" "--problem-dir" "$PROBLEM_DIR")
[ ${#method_args[@]} -gt 0 ] && args+=("${method_args[@]}")
if [ -n "${BASELINE_METRICS:-}" ]; then args+=(--metrics "$BASELINE_METRICS")
else
    BASELINE_GATE_LOG="${BASELINE_GATE_LOG:-$PROBLEM_DIR/baseline_gate.log}"
    [ ! -f "$BASELINE_GATE_LOG" ] || args+=(--metrics "$(cat "$BASELINE_GATE_LOG")")
fi
[ -n "${PROBE_LADDER_SECONDS:-}" ] && args+=(--ladder-seconds "$PROBE_LADDER_SECONDS")   # a slow endpoint: longer ladder requests
OPENAI_API_KEY="$SAVED_KEY" exec "$GIGAEVO_PYTHON" "$ROOT/tools/probe_llm.py" all "${args[@]}"
