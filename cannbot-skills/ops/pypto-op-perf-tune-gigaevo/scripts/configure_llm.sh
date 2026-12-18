#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# configure_llm.sh — set, once, which LLM pypto-op-perf-tune-gigaevo uses for its mutations.
#
#   configure_llm.sh                    ask (needs a terminal); a saved answer is the default
#   configure_llm.sh --set K=V [K=V …]  change the named settings without asking
#   configure_llm.sh --show             print the saved settings, the key masked
#   configure_llm.sh --path             print the path of the settings file
#
# The settings file (dotenv, mode 600), in the skill's own per-machine directory — the
# one the bootstrap installs the runtime into (<skill>/_runtime, ignored by git):
#   ${GIGAEVO_LLM_ENV:-<skill>/_runtime/llm.env}
#   OPENAI_BASE_URL               the URL the key is valid for
#   OPENAI_API_KEY                the key, for the account that will be billed
#   GIGAEVO_MODEL                 the model code the endpoint knows (model_name at launch)
#   GIGAEVO_LLM_REASONING_EFFORT  max | high | medium | low | minimal   (default low; the
#                                 engine's effort — the profile-guided search launches with low)
#   GIGAEVO_MAX_TOKENS            completion budget, thinking + answer  (default 65536)
#
# The installer (plugins-official/pypto-op-orchestrator/init.sh) runs this once, when the
# skill is installed and nothing is saved yet. The skill reads the file at every launch
# (SKILL.md Step 5): the model, the effort and the token budget go on the launch line, and
# it writes the key and the URL into the runtime root's .env, which is where run.py reads
# them. scripts/bootstrap_runtime.sh records the file's path in runtime_env.json (llm_env),
# which is how a launch finds it. Without a terminal and without --set this script only says
# where the settings go: nothing is read from stdin and nothing is guessed. The key is never
# printed: it is typed unseen and shown masked.
set -u

SKILL_NAME="pypto-op-perf-tune-gigaevo"
SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd 2>/dev/null)"   # as bootstrap_runtime.sh locates it
[ -f "$SKILL_DIR/scripts/bootstrap_runtime.sh" ] || { echo "configure_llm.sh: cannot locate the skill directory (got '$SKILL_DIR')" >&2; exit 2; }
FILE="${GIGAEVO_LLM_ENV:-$SKILL_DIR/_runtime/llm.env}"
DEFAULT_EFFORT="low"
DEFAULT_TOKENS="65536"
EFFORTS="minimal low medium high max"

if [ -t 1 ]; then
    GREEN='\033[0;32m'; YELLOW='\033[0;33m'; RED='\033[0;31m'; DIM='\033[2m'; BOLD='\033[1m'; NC='\033[0m'
else
    GREEN=''; YELLOW=''; RED=''; DIM=''; BOLD=''; NC=''
fi
ok()   { echo -e "  ${GREEN}✓${NC} $*"; }
warn() { echo -e "  ${YELLOW}⚠${NC} $*"; }
err()  { echo -e "  ${RED}✗${NC} $*" >&2; }

current() {  # current <KEY>: the saved value, or nothing
    [ -f "$FILE" ] || return 0
    sed -n "s/^$1=//p" "$FILE" | tail -1 | tr -d "\"'\r"
}

masked() {  # masked <KEY>: enough to recognise the key, not enough to use it
    if [ "${#1}" -ge 12 ]; then printf '%s…%s' "${1:0:5}" "${1: -3}"; else printf '****'; fi
}

no_space() { case "$1" in *[[:space:]]*) return 1 ;; *) return 0 ;; esac; }
valid_url() { case "$1" in http://?*|https://?*) no_space "$1" ;; *) return 1 ;; esac; }
no_quote() { case "$1" in *'"'*|*"'"*) return 1 ;; *) return 0 ;; esac; }
valid_url() { case "$1" in http://?*|https://?*) no_space "$1" && no_quote "$1" ;; *) return 1 ;; esac; }
valid_key() {
    # The alphabet real keys are made of — what every reader of the file, and run.py's own
    # dotenv parser, take literally, so the key that is saved is always the key that runs.
    [ -n "$1" ] && case "$1" in *[!A-Za-z0-9._~+/=:-]*) return 1 ;; *) return 0 ;; esac
}
valid_model() {
    [ -n "$1" ] && no_space "$1" && no_quote "$1" && case "$1" in *=*) return 1 ;; *) return 0 ;; esac
}
valid_effort() { case " $EFFORTS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
valid_tokens() { case "$1" in ''|*[!0-9]*) return 1 ;; *) [ "$1" -gt 0 ] ;; esac; }

check() {  # check <URL> <KEY> <MODEL> <EFFORT> <TOKENS>: say what is wrong; 0 = all good
    local bad=0
    valid_url "$1"    || { err "endpoint base URL must be an http:// or https:// address without spaces or quotes (got '$1')"; bad=1; }
    valid_key "$2"    || { err "API key is required: letters, digits and . _ ~ + / = : - only"; bad=1; }
    valid_model "$3"  || { err "model code is required, without spaces, quotes or '=' (got '$3')"; bad=1; }
    valid_effort "$4" || { err "reasoning effort must be one of: $EFFORTS (got '$4')"; bad=1; }
    valid_tokens "$5" || { err "max tokens must be a positive integer (got '$5')"; bad=1; }
    return $bad
}

save() {  # write the five settings; the file is created readable by its owner only
    local dir tmp rc=0 old_umask
    dir="$(dirname "$FILE")"
    [ ! -d "$FILE" ] || { err "$FILE is a directory, not the settings file"; return 2; }
    mkdir -p "$dir" || { err "cannot create $dir"; return 2; }   # its mode is the bootstrap's business; the file below is 600
    old_umask="$(umask)"; umask 077
    tmp="$(mktemp "$dir/.llm.env.XXXXXX")" || { umask "$old_umask"; err "cannot write in $dir"; return 2; }
    {
        echo "# LLM that $SKILL_NAME uses for its mutations. Set once by the CANNBot installer"
        echo "# or by scripts/configure_llm.sh; change it with that script. Mode 600: it holds the key."
        printf 'OPENAI_BASE_URL=%s\n' "$URL"
        printf 'OPENAI_API_KEY=%s\n' "$KEY"
        printf 'GIGAEVO_MODEL=%s\n' "$MODEL"
        printf 'GIGAEVO_LLM_REASONING_EFFORT=%s\n' "$EFFORT"
        printf 'GIGAEVO_MAX_TOKENS=%s\n' "$TOKENS"
    } > "$tmp" || rc=$?
    if [ "$rc" -eq 0 ]; then
        mv -f "$tmp" "$FILE" || rc=$?
    fi
    [ -e "$tmp" ] && rm -f "$tmp"
    umask "$old_umask"
    if [ "$rc" -eq 0 ]; then chmod 600 "$FILE" || rc=$?; fi
    return "$rc"
}

key_state_after() {  # key_state_after <typed 0|1>: how the saved key relates to the previous one
    if [ "$1" -eq 0 ]; then echo "as saved"
    elif [ -f "$FILE" ]; then echo "changed"
    else echo "new"
    fi
}

effort_note() {  # effort_note <effort>: one rule, wherever an effort is saved
    case "$1" in
        low) ;;
        high|max) warn "reasoning effort '$1' is above the default (low): a call then takes minutes — one mutation call at max measured 6-20 min — and may come out better code" ;;
        *) warn "reasoning effort '$1' is not a tuning tier (the default is low; high or max think more)" ;;
    esac
}

report() {  # report <indent> [<key state>]
    echo "${1:-  }model    : $MODEL"
    echo "${1:-  }effort   : $EFFORT"
    echo "${1:-  }tokens   : $TOKENS"
    echo "${1:-  }endpoint : $URL"
    echo "${1:-  }key      : $(masked "$KEY")  (${2:-as saved})"
    echo "${1:-  }file     : $FILE"
}

load_saved() {
    URL="$(current OPENAI_BASE_URL)"
    KEY="$(current OPENAI_API_KEY)"
    MODEL="$(current GIGAEVO_MODEL)"
    EFFORT="$(current GIGAEVO_LLM_REASONING_EFFORT)"
    TOKENS="$(current GIGAEVO_MAX_TOKENS)"
}

case "${1:-}" in
    --path)
        echo "$FILE"
        exit 0
        ;;
    --show)
        if [ ! -f "$FILE" ]; then echo "no saved LLM settings for $SKILL_NAME ($FILE)"; exit 1; fi
        load_saved
        : "${EFFORT:=$DEFAULT_EFFORT}" "${TOKENS:=$DEFAULT_TOKENS}"
        report
        exit 0
        ;;
    --set)
        shift
        [ $# -gt 0 ] || { err "usage: configure_llm.sh --set KEY=VALUE [KEY=VALUE …]"; exit 1; }
        load_saved
        key_typed=0
        for pair in "$@"; do
            case "$pair" in *=*) ;; *) err "expected KEY=VALUE, got '$pair'"; err "nothing saved"; exit 1 ;; esac
            name="${pair%%=*}"; value="${pair#*=}"
            case "$name" in
                OPENAI_BASE_URL) URL="$value" ;;
                OPENAI_API_KEY) KEY="$value"; key_typed=1 ;;
                GIGAEVO_MODEL) MODEL="$value" ;;
                GIGAEVO_LLM_REASONING_EFFORT) EFFORT="$value" ;;
                GIGAEVO_MAX_TOKENS) TOKENS="$value" ;;
                *) err "unknown setting '$name': expected OPENAI_BASE_URL, OPENAI_API_KEY, GIGAEVO_MODEL, GIGAEVO_LLM_REASONING_EFFORT or GIGAEVO_MAX_TOKENS"; err "nothing saved"; exit 1 ;;
            esac
        done
        : "${EFFORT:=$DEFAULT_EFFORT}" "${TOKENS:=$DEFAULT_TOKENS}"
        if ! check "$URL" "$KEY" "$MODEL" "$EFFORT" "$TOKENS"; then err "nothing saved"; exit 1; fi
        key_state="$(key_state_after "$key_typed")"
        save || exit 2
        ok "saved the LLM for $SKILL_NAME mutations:"
        report "    " "$key_state"
        effort_note "$EFFORT"
        exit 0
        ;;
    "")
        ;;
    *)
        err "unknown option '$1' (expected --set KEY=VALUE …, --show or --path)"
        exit 1
        ;;
esac

# No option: ask. Only with a terminal — otherwise nothing is read and nothing is guessed.
echo ""
if [ ! -t 0 ] || [ ! -t 1 ]; then
    echo "  → $SKILL_NAME: the LLM for its mutations was not asked (no terminal)."
    echo "      set or change it later:   bash $0"
    echo "      (the skill asks for it at its first tuning run if it is still missing)"
    exit 0
fi

eof() { err "no answer (end of input): nothing saved"; exit 1; }

ask() {  # ask <VARIABLE> <prompt>: one line; Enter keeps the value in brackets
    local input
    if [ -n "${!1}" ]; then printf '  %s [%s]: ' "$2" "${!1}"; else printf '  %s: ' "$2"; fi
    IFS= read -r input || eof
    [ -n "$input" ] && printf -v "$1" '%s' "$input"
}

ask_secret() {  # ask_secret <VARIABLE> <prompt>: like ask, but what is typed is not echoed
    local input
    if [ -n "${!1}" ]; then printf '  %s (Enter keeps %s): ' "$2" "$(masked "${!1}")"; else printf '  %s: ' "$2"; fi
    IFS= read -r -s input || { echo; eof; }
    echo
    [ -n "$input" ] && { printf -v "$1" '%s' "$input"; key_typed=1; }
}

ask_valid() {  # ask_valid <VARIABLE> <prompt> <validator> <complaint> [secret]
    local kept="${!1}"
    while :; do
        if [ "${5:-}" = secret ]; then ask_secret "$1" "$2"; else ask "$1" "$2"; fi
        "$3" "${!1}" && return 0
        err "$4"
        printf -v "$1" '%s' "$kept"   # an invalid answer is not offered again as the default
    done
}

load_saved
key_typed=0
echo -e "  ${BOLD}LLM for $SKILL_NAME mutations${NC}${DIM} — set once; every tuning run of the skill reuses it.${NC}"
echo -e "  ${DIM}Change it later by running this script again. Enter keeps the value in brackets.${NC}"
ask_valid URL "Endpoint base URL (the URL the key is valid for)" valid_url \
    "enter an http:// or https:// address without spaces or quotes"
ask_valid KEY "API key (the account that will be billed; typed unseen)" valid_key \
    "the key is required: letters, digits and . _ ~ + / = : - only" secret
ask_valid MODEL "Model code the endpoint knows, as its own listing names it" valid_model \
    "the model code is required, without spaces, quotes or '='"
: "${EFFORT:=$DEFAULT_EFFORT}" "${TOKENS:=$DEFAULT_TOKENS}"
ask_valid EFFORT "Reasoning effort ($EFFORTS)" valid_effort \
    "reasoning effort must be one of: $EFFORTS"
ask_valid TOKENS "Max tokens: the completion budget, thinking + answer" valid_tokens \
    "max tokens must be a positive integer"
effort_note "$EFFORT"
echo ""
echo "  About to save:"
report "    " "$(key_state_after "$key_typed")"
printf '  Save? [Y/n]: '
IFS= read -r answer || eof
case "$answer" in
    [Nn]*) echo "  nothing saved."; exit 0 ;;
esac
save || exit 2
ok "saved. The skill's next tuning run uses it."
