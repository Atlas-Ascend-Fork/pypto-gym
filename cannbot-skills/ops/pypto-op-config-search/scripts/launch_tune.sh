#!/usr/bin/env bash
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Start ``config_search.py tune`` in a **new session** and return immediately.
#
# Cursor / agent Shell tools kill their process group when the wait expires.
# ``nohup`` alone does not leave that group, so SIGTERM still kills Optuna.
# This wrapper uses ``setsid`` so the search survives after the launcher exits.
#
# Usage (same flags as ``config_search.py tune``; --output-dir is required):
#   scripts/launch_tune.sh --impl I --golden G --test T --output-dir OUT [tune flags...]
# Exit 3 (nothing started) while a search for the same OUT is still running.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --output-dir)
      if (( i + 1 < ${#args[@]} )); then
        OUT="${args[$((i + 1))]}"
      fi
      ;;
    --output-dir=*)
      OUT="${args[$i]#--output-dir=}"
      ;;
  esac
done

if [[ -z "${OUT}" ]]; then
  echo "launch_tune.sh: --output-dir is required" >&2
  exit 2
fi

mkdir -p "${OUT}"
LOG="${OUT}/launcher.log"
PIDFILE="${OUT}/tune.pid"

# Serialize the PID check and publication. Keep this inode across launches.
exec 9>>"${OUT}/.tune.lock"
flock -n -E 3 9 || {
  rc=$?
  echo "launch_tune.sh: cannot acquire launch lock for ${OUT} (exit ${rc})." >&2
  exit "${rc}"
}

# Concurrent searches can contend for the NPU and overwrite the same ledger.
# Ignore stale or reused PIDs so an interrupted search can resume.
if [[ -f "${PIDFILE}" ]]; then
  OLD_PID="$(tr -dc '0-9' <"${PIDFILE}" 2>/dev/null || true)"
  if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
    OLD_ARGS="$(ps -o args= -p "${OLD_PID}" 2>/dev/null || true)"
    if [[ "${OLD_ARGS}" == *"config_search.py tune"* ]]; then
      echo "launch_tune.sh: a search is already running for ${OUT} (pid ${OLD_PID}); not starting another." >&2
      echo "Wait for it (poll console.log / the ledger); to restart it, stop pid ${OLD_PID} first." >&2
      exit 3
    fi
  fi
fi
export PYTHONPATH="${HERE}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN=python
fi

# New session + ignore hangup. Background so this script can exit 0 quickly
# (docker exec / agent Shell then return without holding the child).
nohup setsid "${PYTHON_BIN}" "${HERE}/config_search.py" tune "$@" \
  9>&- </dev/null >>"${LOG}" 2>&1 &
echo $! >"${PIDFILE}"
disown $! 2>/dev/null || true

echo "tune pid $(cat "${PIDFILE}")"
echo "launcher log ${LOG}"
echo "console log ${OUT}/console.log"
echo "ledger ${OUT}/search_ledger.json"
echo "do not wait on this process; poll console.log / the ledger"
