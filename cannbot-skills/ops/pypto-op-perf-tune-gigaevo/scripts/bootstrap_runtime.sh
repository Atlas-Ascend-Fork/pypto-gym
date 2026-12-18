#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# bootstrap_runtime.sh — install/verify the gigaevo-npu runtime for this skill.
#
# Idempotent. Safe to re-run. Fails loudly (never silently degrades).
#
# What it does:
#   1. Take the runtime in GIGAEVO_TARGET_DIR if there is one, else download the pinned
#      gigaevo-core release archive (the tree only, no history) and check it is the
#      pinned commit's content; either way, bring it to this skill's delta
#      (runtime/npu.patch + runtime/new-files/), file by file when it carries an older patch
#   2. pip install -e . --no-deps into the python env that has torch_npu+pypto
#   3. Verify imports (gigaevo + gigaevo.npu.pypto_devspan)
#   4. READ THE L2 CACHE SIZE of the target device from its own platform description
#      — REQUIRED, never assumed, and no table of values is kept here: the CANN
#      toolkit's platform_config/<device>.ini, [SoCInfo] l2_size, read by
#      gigaevo.npu.tile_helpers.find_l2_bytes. Where no description states it, the
#      operator's answer is taken (GIGAEVO_L2_BYTES, GIGAEVO_L2_SOURCE); without one
#      the bootstrap stops on the question to ask the user. The "L2 check:" line
#      names the file. The L2-flush buffer in the measurer is sized from this value
#      (2x the L2, min 384 MB).
#   5. Emit runtime_env.json (root, python, commit, l2_bytes, llm_env) for the launch,
#      plus a copy inside the runtime checkout (<root>/_runtime/) for the measurer.
#
# Env:
#   GIGAEVO_NPU_ROOT   a runtime checkout of your own to take instead (optional): it must be
#                      complete, and it is taken as it is - the delta is applied only to the
#                      runtime this script installed (GIGAEVO_TARGET_DIR), which every re-run
#                      brings up to date
#   GIGAEVO_TARGET_DIR install location (default: <skill>/_runtime/gigaevo-core)
#   GIGAEVO_PYTHON     the interpreter that has torch_npu and pypto (optional): tried first,
#                      then `python3` and `python` on PATH. No interpreter path and no venv
#                      location is written in this script; a virtualenv's interpreter is named
#                      here, by its own path
#   GIGAEVO_L2_BYTES   the L2 cache size of the device in bytes — the user's answer, for a
#                      device whose platform description states none (optional);
#                      GIGAEVO_L2_SOURCE says where the number comes from
#   TILE_FWK_DEVICE_ID device whose L2 is checked (default 0)

set -eu

SKILL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RT="$SKILL_DIR/runtime"
TARGET_DIR="${GIGAEVO_TARGET_DIR:-$SKILL_DIR/_runtime/gigaevo-core}"
DEVICE_ID="${TILE_FWK_DEVICE_ID:-0}"

# --- source the pin ---
UPSTREAM=$(grep '^GIGAEVO_UPSTREAM=' "$RT/pin.env" | cut -d= -f2)
COMMIT=$(grep '^GIGAEVO_COMMIT=' "$RT/pin.env" | cut -d= -f2)
TAG=$(grep '^GIGAEVO_TAG=' "$RT/pin.env" | cut -d= -f2)
TREE_SHA256=$(grep '^GIGAEVO_TREE_SHA256=' "$RT/pin.env" | cut -d= -f2)
[ -n "$UPSTREAM" ] && [ -n "$COMMIT" ] && [ -n "$TAG" ] && [ -n "$TREE_SHA256" ] \
    || { echo "FATAL: cannot read $RT/pin.env"; exit 1; }

# The release archive of the tag, i.e. the source at GIGAEVO_COMMIT without the history.
ARCHIVE="${UPSTREAM%.git}/archive/refs/tags/${TAG}.tar.gz"

# An archive carries no commit id, so the unpacked tree is checked by content against
# GIGAEVO_TREE_SHA256: the sha256 of every file with its path, sorted, then the symlink
# targets — the same recipe that produced the value in pin.env.
tree_digest() {
    ( cd "$1" && { find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
                   find . -type l -printf '%p -> %l\n' | LC_ALL=C sort; } \
        | sha256sum | cut -d' ' -f1 )
}

for tool in tar patch sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FATAL: $tool is required to install the runtime"; exit 1; }
done

# fetch <url> <file>: the archive saved to <file>. A dropped connection is retried
# twice; each attempt starts the file afresh. (curl and wget both honor the proxy variables.)
fetch() {
    local attempt
    for attempt in 1 2 3; do
        if command -v curl >/dev/null 2>&1; then
            curl -fsSL --connect-timeout 30 "$1" > "$2" && return 0
        elif command -v wget >/dev/null 2>&1; then
            wget -qO- "$1" > "$2" && return 0
        else
            echo "FATAL: need curl or wget to download the runtime archive"; exit 1
        fi
        sleep 2
    done
    return 1
}

# --- 1. locate / create the runtime checkout ---
# Files the later steps use on top of run.py; a checkout without them is not this
# skill's runtime (a bare gigaevo-core, or one bootstrapped from an older delta).
NEEDED="gigaevo/npu/pypto_devspan.py config/pipeline/pypto_tune.yaml config/llm/api.yaml
gigaevo/npu/profile_stage.py gigaevo/npu/rewrite_population.py gigaevo/npu/rewrite_search.py"
missing_files() {  # print the NEEDED files that are absent under $1
    local f; for f in $NEEDED; do [ -f "$1/$f" ] || echo "  $f"; done
}
# bring_patch_up_to_date <runtime dir> <npu.patch>: a runtime that carries an OLDER
# npu.patch is brought to this one file by file — each file's own section of the patch is
# either applied already or applies cleanly. Every section is classified before anything
# is written, so a section that is neither (a different tree, or an edited one) leaves the
# runtime exactly as it was, and the result must then be the whole of the patch. The
# runtime directory holds the problems and the run results: a fresh install would take them.
bring_patch_up_to_date() {
    local root="$1" whole="$2" parts p applied=0 kept=0
    parts="$(mktemp -d)" || return 1
    awk -v dir="$parts" '/^diff --git /{n++; f=sprintf("%s/%03d.patch", dir, n)} n{print > f}' "$whole" || { rm -rf "$parts"; return 1; }
    for p in "$parts"/*.patch; do
        if patch -R -p1 -s -F0 --dry-run -d "$root" -i "$p" >/dev/null 2>&1; then
            kept=$((kept+1))
        elif patch -p1 -s -F0 --dry-run -d "$root" -i "$p" >/dev/null 2>&1; then
            applied=$((applied+1))
        else
            rm -rf "$parts"; return 1
        fi
    done
    for p in "$parts"/*.patch; do
        patch -R -p1 -s -F0 --dry-run -d "$root" -i "$p" >/dev/null 2>&1 && continue
        patch -p1 -s -F0 --no-backup-if-mismatch -d "$root" -i "$p" || { rm -rf "$parts"; return 1; }
    done
    rm -rf "$parts"
    patch -R -p1 -s -F0 --dry-run -d "$root" -i "$whole" >/dev/null 2>&1 || return 1
    echo "npu.patch brought up to date: $applied file(s) patched now, $kept already applied"
}
canon() { readlink -f "$1" 2>/dev/null || echo "$1"; }
if [ -n "${GIGAEVO_NPU_ROOT:-}" ] && [ "$(canon "$GIGAEVO_NPU_ROOT")" != "$(canon "$TARGET_DIR")" ]; then
    # A checkout the operator pointed at: taken as it is, delta and all. (This skill's own
    # install, GIGAEVO_NPU_ROOT or not, is brought up to date below like any re-run.)
    if [ -f "$GIGAEVO_NPU_ROOT/run.py" ] && [ -z "$(missing_files "$GIGAEVO_NPU_ROOT")" ]; then
        ROOT="$GIGAEVO_NPU_ROOT"
        echo "reusing existing runtime: $ROOT"
        echo "  (named by GIGAEVO_NPU_ROOT: taken as it is — the vendored delta is not applied to a checkout of your own)"
    else
        echo "FATAL: GIGAEVO_NPU_ROOT=$GIGAEVO_NPU_ROOT is not a complete runtime for this skill. Missing:"
        [ -f "$GIGAEVO_NPU_ROOT/run.py" ] || echo "  run.py"
        missing_files "$GIGAEVO_NPU_ROOT"
        echo "       Unset GIGAEVO_NPU_ROOT to bootstrap a fresh runtime, or update that checkout."
        exit 1
    fi
else
    ROOT="$TARGET_DIR"
    if [ -n "${GIGAEVO_NPU_ROOT:-}" ]; then
        echo "GIGAEVO_NPU_ROOT names this skill's own install: it is brought up to date like any re-run"
    fi
    if [ ! -f "$ROOT/run.py" ]; then
        if [ -e "$ROOT" ] && [ -n "$(ls -A "$ROOT" 2>/dev/null)" ]; then
            echo "FATAL: $ROOT exists but has no run.py, so it is not a runtime. Remove it, or point GIGAEVO_NPU_ROOT at a complete runtime."
            exit 1
        fi
        mkdir -p "$(dirname "$ROOT")"
        # Staged beside the target: an incomplete or unpinned download never becomes it.
        STAGING="$(mktemp -d "$ROOT.download.XXXXXX")"
        TARBALL="$(mktemp "$ROOT.archive.XXXXXX")"
        trap 'rm -rf "$STAGING" "$TARBALL"' EXIT
        echo "downloading $ARCHIVE (commit $COMMIT) -> $ROOT"
        fetch "$ARCHIVE" "$TARBALL" || { echo "FATAL: could not download $ARCHIVE"; exit 1; }
        tar -xzf "$TARBALL" -C "$STAGING" --strip-components=1
        GOT="$(tree_digest "$STAGING")"
        if [ "$GOT" != "$TREE_SHA256" ]; then
            echo "FATAL: $ARCHIVE is not the tree of commit $COMMIT: sha256 $GOT, expected $TREE_SHA256"
            exit 1
        fi
        rmdir "$ROOT" 2>/dev/null || true
        mv "$STAGING" "$ROOT"
    fi
    echo "applying vendored NPU delta (patch + new-files)"
    # A re-run finds the patch already applied, and a runtime on an older npu.patch is
    # brought up to date file by file; anything else that stops the patch from applying —
    # a different tree, or an edited one — is a broken delta and must not be papered over.
    # patch(1) works relative to the runtime directory, so an enclosing git repository
    # (the skill's own, usually) cannot divert the paths.
    if patch -R -p1 -s -F0 --dry-run -d "$ROOT" -i "$RT/npu.patch" >/dev/null 2>&1; then
        echo "npu.patch already applied"
    elif ! patch -p1 -s -F0 --dry-run -d "$ROOT" -i "$RT/npu.patch" >/dev/null 2>&1; then
        # Checked before anything is written: a runtime that cannot be brought up to date stays as it is.
        if ! bring_patch_up_to_date "$ROOT" "$RT/npu.patch"; then
            echo "FATAL: runtime/npu.patch does not apply to $UPSTREAM @ $COMMIT (not the pinned tree, or half applied). Remove $ROOT to install afresh — after moving its problems/ and outputs/ (your problems and run results) out of it."
            exit 1
        fi
    else
        patch -p1 -s -F0 --no-backup-if-mismatch -d "$ROOT" -i "$RT/npu.patch"
    fi
    cp -a "$RT/new-files/." "$ROOT/"
fi

# --- 2. resolve the python env with torch_npu + pypto ---
# No interpreter path and no venv location is written in this script: GIGAEVO_PYTHON is tried
# first (a virtualenv's interpreter is named by its own path, through that variable), then
# `python3`, then `python`, on PATH.
PY=""
for c in "${GIGAEVO_PYTHON:-}" "$(command -v python3)" "$(command -v python)"; do
    [ -n "$c" ] && [ -x "$c" ] && "$c" -c "import torch_npu, pypto" 2>/dev/null && { PY="$c"; break; }
done
[ -n "$PY" ] || { echo "FATAL: no python env with torch_npu+pypto importable. Set GIGAEVO_PYTHON to the interpreter that has both (a virtualenv's, by its own path), or put it on PATH as python3."; exit 1; }
# Later steps launch with GIGAEVO_PYTHON whenever it is set, in preference to what this script
# records: say it when the variable's interpreter was not the one taken.
[ -z "${GIGAEVO_PYTHON:-}" ] || [ "$PY" = "$GIGAEVO_PYTHON" ] || echo "WARN: GIGAEVO_PYTHON=$GIGAEVO_PYTHON does not import torch_npu and pypto (or is not an executable); taking $PY instead. Fix GIGAEVO_PYTHON or unset it: a later step that finds it set launches with it."
echo "python env: $PY"

# --- 3. editable install (no deps: the NPU stack must not be disturbed) ---
"$PY" -m pip install -e "$ROOT" --no-deps --no-cache-dir --quiet

# --- 3b. install ONLY the missing gigaevo deps from requirements-npu.txt ---
# gigaevo is installed --no-deps (its pyproject pins numpy>=2.0/pandas==2.2.2
# which would break torch_npu). The curated safe subset lives in
# runtime/requirements-npu.txt; each missing entry is probed by import name,
# and any pip resolution that would upgrade numpy/torch/pandas is rejected
# (fall back to --no-deps for that entry and warn).
install_missing_deps() {
    local req="$RT/requirements-npu.txt" missing=()
    local -A import_of=(
        [python-dotenv]=dotenv [hydra-core]=hydra [omegaconf]=omegaconf
        [loguru]=loguru [matplotlib]=matplotlib [pydantic]=pydantic
        [orjson]=orjson [PyYAML]=yaml [ruamel.yaml]=ruamel.yaml [click]=click
        [cloudpickle]=cloudpickle [tqdm]=tqdm [diffpatch]=diffpatch
        [jinja2]=jinja2 [networkx]=networkx [psutil]=psutil [openai]=openai
        [langchain]=langchain [langchain-core]=langchain_core
        [langchain-openai]=langchain_openai [langgraph]=langgraph
        [langfuse]=langfuse [optuna]=optuna [plotly]=plotly
        [tensorboardX]=tensorboardX
    )
    while IFS= read -r line; do
        line="${line%%#*}"; line="$(printf '%s' "$line" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"; [ -z "$line" ] && continue
        # Two statements: in one `local` the right-hand side is expanded before
        # `pkg` is assigned (set -u then aborts with "pkg: unbound variable").
        local pkg="${line%%[>=<; ]*}"
        local mod="${import_of[$pkg]:-}"
        if [ -z "$mod" ] || ! "$PY" -c "import $mod" 2>/dev/null; then missing+=("$pkg"); fi
    done < <(grep -vE '^\s*#|^\s*$' "$req" | sed 's/^\s*//')
    [ ${#missing[@]} -eq 0 ] && { echo "deps: all $(grep -cve '^\s*#\|^\s*$' "$req") requirements satisfied"; return 0; }
    echo "deps: installing missing: ${missing[*]}"
    for pkg in "${missing[@]}"; do
        if resolution_is_safe "$pkg"; then
            "$PY" -m pip install --quiet "$pkg"
        else
            echo "WARN: $pkg resolution touches numpy/pandas/torch (or failed) -> --no-deps"
            "$PY" -m pip install --no-deps --quiet "$pkg"
        fi
    done
}
# resolution_is_safe <pkg>: exit 0 when pip can resolve <pkg> without moving
# numpy/pandas/torch* (the NPU-critical pins). Exit 1 = would move them;
# exit 2 = pip could not resolve at all (network etc. — caller falls back to
# --no-deps so the real error surfaces there).
resolution_is_safe() {
    local rep; rep="$(mktemp)"
    if ! "$PY" -m pip install --dry-run --report "$rep" "$1" >/dev/null 2>&1; then
        rm -f "$rep"; return 2
    fi
    "$PY" - "$rep" <<'PYG'
import json, sys
r = json.load(open(sys.argv[1]))
names = [i["metadata"]["name"].lower() for i in r.get("install", [])]
bad = any(n in ("numpy", "pandas") or n.startswith("torch") for n in names)
sys.exit(1 if bad else 0)
PYG
    local rc=$?
    rm -f "$rep"; return $rc
}
install_missing_deps

# --- 4. verify imports ---
"$PY" - <<PYV
import gigaevo
from gigaevo.npu.pypto_devspan import PyptoDevspanMeasurer
print("import verify: OK  gigaevo:", gigaevo.__file__)
PYV

# --- 5. READ THE L2 CACHE SIZE from the device's own platform description (required — never assume) ---
# No host-python runtime query exists (torch_npu device props expose no L2 attribute;
# GetCoreMemSize(L2) is AscendC tiling-side only), and no table of values is kept in
# this skill. The CANN toolkit ships a platform description per chip —
# platform_config/<device>.ini, [SoCInfo] l2_size — and gigaevo.npu.tile_helpers.find_l2_bytes
# reads the one named for the device. PyPTO's spec files are not asked: they are one per
# family, and the chips of a family do not all share one L2. Where no description states
# the L2 of the device, the operator's answer is taken (GIGAEVO_L2_BYTES, with
# GIGAEVO_L2_SOURCE saying where it comes from); without one the bootstrap stops on the
# question to ask the user. Nothing is assumed.
DEV_NAME=$("$PY" - <<PYV
import torch, torch_npu
torch.npu.set_device($DEVICE_ID)
print(torch.npu.get_device_properties($DEVICE_ID).name)
PYV
)
# Four fields on one line: the size in bytes, where it comes from, the file or the operator's
# source, and what the platform description states when the answer was taken over it.
L2_LINE=$("$PY" - "$DEV_NAME" "${GIGAEVO_L2_BYTES:-}" "${GIGAEVO_L2_SOURCE:-}" <<'PYV'
import sys

from gigaevo.npu.tile_helpers import find_l2_bytes

device, answer, source = sys.argv[1:4]
try:
    stated, path = find_l2_bytes(device)
except LookupError as exc:
    stated, path = None, str(exc)
if answer:
    if not (answer.isascii() and answer.isdigit()) or len(answer) > 18:
        sys.exit(f"FATAL: GIGAEVO_L2_BYTES must be a size in bytes, as the user gave it (got {answer!r})")
    taken = int(answer)
    print("\x1f".join((str(taken), "the operator's answer (GIGAEVO_L2_BYTES)", source,
                       f"the platform description of the device states {stated} B" if stated is not None and stated != taken else "")))
elif stated is None:
    print("\x1f".join(("NOT STATED", path, "", "")))
else:
    print("\x1f".join((str(stated), "the platform description the CANN toolkit names for the device", str(path), "")))
PYV
)
IFS=$'\x1f' read -r L2_BYTES L2_WHERE L2_DETAIL L2_NOTE <<< "$L2_LINE"
if [ "$L2_BYTES" = "NOT STATED" ]; then
    echo "The L2 cache size of device $DEV_NAME is stated by no platform description on this machine: $L2_WHERE"
    echo "ASK THE USER: the L2 cache size of this device in bytes, and where the number comes from. Then re-run with:"
    echo "    GIGAEVO_L2_BYTES=<bytes> GIGAEVO_L2_SOURCE='<where it comes from>' bash scripts/bootstrap_runtime.sh"
    echo "Nothing is assumed in its place: the flush before a measured call is scaled by it (2x the L2, min 384 MB)."
    exit 1
fi
case "$L2_BYTES" in ''|*[!0-9]*) echo "FATAL: no L2 size in bytes for the device (got '$L2_BYTES')"; exit 1 ;; esac
L2_FROM="$L2_WHERE${L2_DETAIL:+ ($L2_DETAIL)}${L2_NOTE:+; $L2_NOTE}"
if [ "$L2_BYTES" -gt 0 ]; then
    echo "L2 check: device=$DEV_NAME L2=$L2_BYTES B, from $L2_FROM"
    L2_SOURCE="$L2_FROM"
else
    echo "L2 check: device=$DEV_NAME — $L2_FROM states no L2 for it (l2_size = 0): the flush is its floor, 402653184 B"
    L2_SOURCE="$L2_FROM, l2_size = 0 (no L2 stated for the device; the flush is its floor)"
fi

# --- 6. emit runtime_env.json for the measurer/launch ---
# "deps" records the INSTALLED version of every runtime requirement plus the
# NPU-critical pins (numpy/torch*/pandas), PANKO-style: a report must name the
# instrument that ran, and the python env is part of that instrument.
# "llm_env" is where scripts/configure_llm.sh saves the LLM settings (<skill>/_runtime):
# a launch runs from the runtime root and finds the file through this record.
mkdir -p "$SKILL_DIR/_runtime"
OUT="$SKILL_DIR/_runtime/runtime_env.json"
"$PY" - "$OUT" "$RT/requirements-npu.txt" <<PYV
import json, re, sys
from importlib.metadata import version, PackageNotFoundError
req_names = []
for line in open(sys.argv[2]):
    line = line.split("#")[0].strip()
    if line:
        req_names.append(re.match(r"[A-Za-z0-9_.\-]+", line).group(0))
deps = {}
for name in req_names + ["numpy", "torch", "torch_npu", "pandas"]:
    try:
        deps[name] = version(name)
    except PackageNotFoundError:
        deps[name] = None
json.dump({
    "gigaevo_root": "$ROOT",
    "llm_env": "$SKILL_DIR/_runtime/llm.env",
    "python": "$PY",
    "commit": "$COMMIT",
    "device_id": $DEVICE_ID,
    "device_name": "$DEV_NAME",
    "l2_bytes": $L2_BYTES,
    "l2_source": "$L2_SOURCE",
    "flush_bytes": max(2 * $L2_BYTES, 384 * 1024 * 1024),
    "deps": deps,
}, open(sys.argv[1], "w"), indent=2)
print("runtime_env.json written:", sys.argv[1])
PYV
# The measurer sizes its L2 flush from the copy inside the runtime checkout, so it
# does not depend on where the skill keeps its own record.
mkdir -p "$ROOT/_runtime"
cp "$OUT" "$ROOT/_runtime/runtime_env.json"
printf '*\n' > "$ROOT/_runtime/.gitignore"  # per-machine record; keep the checkout clean
echo "BOOTSTRAP_OK"
