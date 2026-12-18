---
name: pypto-op-perf-tune-gigaevo
description: |
  Evolve faster PyPTO kernels on Ascend NPUs with GigaEvo. Use when a user asks to
  tune or optimize a canonical, argparse-style, gallery, or fused multi-kernel PyPTO
  operation through LLM-guided evolution. An additional Stage-7 tuning strategy
  alongside `pypto-op-perf-tune` and the PANKO search path: the three coexist and
  add up, and this one is loaded only when evolutionary tuning is explicitly
  requested. Scaffold the GigaEvo problem and frozen
  Torch golden, verify the baseline, minimize correctness-gated on-device device span,
  launch and monitor evolution, inspect validity, and extract champion programs.
  Profile guidance (the default) uses CANN and PyPTO captures to propose and review
  structural rewrites; it tunes static kernels only — a dynamic kernel is tuned by the
  plain engine (`pypto_profile_guidance=off`) on the CANN measurer. Requires the gigaevo-npu
  runtime, installed by this skill's
  `scripts/bootstrap_runtime.sh` (public gigaevo-core, commit-pinned in `runtime/pin.env`,
  plus the vendored NPU delta); run from its root (it provides run.py, pipeline=pypto_tune,
  the NPU measurers and the profile-guided rewrite search) — plus a compatible
  CANN/PyPTO/Torch-NPU stack, an Ascend NPU for evaluation, and the LLM chosen at
  installation (the installer asks once; every run reuses it). Read
  `references/pypto-and-env.md` before scaffolding and use
  `references/pypto-guidance.md` verbatim in generated task descriptions.
allowed-tools: Read, Write, Edit, Bash
---

> **Delivery / installation.** This skill is installed by the official
> `plugins-official/pypto-op-orchestrator/init.sh` (it is on that installer's `INCLUDED_SKILLS`
> whitelist). It is **an additional Stage-7 tuning strategy**: step-by-step
> (`pypto-op-perf-tune`), PANKO search (`pypto-op-perf-panko-manual`) and LLM-guided evolution
> (this skill) coexist and add up, and choosing between them is the orchestrator's routing
> decision — no tuning skill injects another. The default
> Stage-7 route is unchanged: `pypto-op-perf-tune` remains the automatic path, and this skill is
> loaded only when the user explicitly asks for evolutionary tuning, in the same way the PANKO
> path is. It additionally requires an external runtime (installed by this skill's
> `scripts/bootstrap_runtime.sh`, see below) and an Ascend NPU. The installer asks,
> once, which LLM this skill's mutations use; the skill's `scripts/configure_llm.sh` saves
> the answer, every tuning run reuses it, and the same script changes it on demand.

# `pypto-op-perf-tune-gigaevo` — PyPTO kernel evolution

## Prerequisite — obtaining the gigaevo-npu runtime

This skill orchestrates an external runtime (gigaevo-npu: the gigaevo-core python
package + the NPU delta). It is NOT vendored as a python package — the skill's bootstrap
script installs it, in this order. It **downloads the `FusionBrainLab/gigaevo-core` release
archive from GitHub into the skill's `_runtime` directory** (`<skill>/_runtime/gigaevo-core`,
or `GIGAEVO_TARGET_DIR`): the source archive of the release pinned in `runtime/pin.env`,
which is the pinned commit's tree without the repository history. It checks the unpacked
tree against the content digest in `pin.env`; only then does it apply `runtime/npu.patch`
and copy `runtime/new-files/`. A re-run on a runtime that carries an older `npu.patch`
brings it up to date file by file — the scaffolded problems and every run's results live
inside the runtime directory, so a fresh install would take them — and refuses one it
cannot bring up to date, naming what to move out first. After that it installs gigaevo itself with
`--no-deps` (its pyproject pins would break torch_npu — see §0.5 item 4 for the
dependency policy), installs the **missing gigaevo deps** from
`runtime/requirements-npu.txt` (probe-guarded: never moves numpy/pandas/torch),
verifies imports, **checks the ACTUAL L2 cache size of the target
device** (never assume — see below), and emits `_runtime/runtime_env.json` for the launch (root, python, L2 size, and `llm_env` —
the file where the LLM settings are saved; plus a copy inside the runtime,
`<root>/_runtime/runtime_env.json`, from which the measurer sizes its L2 flush). A runtime
already in that directory is what a re-run brings up to date. `GIGAEVO_NPU_ROOT` names a
different checkout to take instead — the operator's own — and it is taken as it is: it
must be complete (`run.py` and this skill's files; the bootstrap says what is missing),
and neither the patch nor `runtime/new-files/` is applied to it, on the first run or on
any later one. **Not while an evolution is running from that runtime:** a re-run rewrites
the files, and every measurement starts a fresh worker that imports them — let the runs
finish first, or install a second runtime elsewhere (`GIGAEVO_TARGET_DIR`) for the other
run. A run itself only reads the runtime, so two runs read one side by side without harm.

**Licences.** The archive the bootstrap downloads is the upstream's, under the MIT licence
([its `LICENSE`](https://github.com/FusionBrainLab/gigaevo-core/blob/v1.0.0/LICENSE) — kept in the installed tree as `LICENSE`). No file of it is
copied into this repository: `runtime/npu.patch` edits ten of its files after the
download, `runtime/new-files/` adds files that upstream does not have, and
`runtime/requirements-npu.txt` lists the dependencies the NPU pipeline needs. All three
are written for this repository, are part of it, and are under its licence, the CANN Open Software License Agreement Version 2.0
(the root `LICENSE`); the Python and shell files among them carry its standard header.

```bash
scripts/bootstrap_runtime.sh        # GIGAEVO_TARGET_DIR is where it installs; GIGAEVO_NPU_ROOT, a checkout of your own to take instead;
                                    # GIGAEVO_PYTHON, the interpreter that has torch_npu and pypto (else python3 or python on PATH)
export GIGAEVO_NPU_ROOT="<resolved root from runtime_env.json>"   # every later step runs from the root the bootstrap named
```

**The LLM (generic, set once)**: the mutations run on an OpenAI-protocol endpoint chosen
once — the installer asks for the endpoint URL, the key, the model code, the reasoning
effort and the completion budget when this skill is installed, and this skill's
`scripts/configure_llm.sh` saves them and changes them later on demand (Step 5a). Every
launch reuses the saved settings. The model, the effort and the budget go on the launch
line of the generic preset (`llm=api model_name=<model-code>
llm_reasoning_effort=<effort> max_tokens=<n>`); the key and its URL are written by the
skill into the runtime root's `.env`, which is where `run.py` reads them — harness
credentials do not transfer. **Before every launch the skill says, in chat, which model
and reasoning effort it is about to use** (Step 5b). `llm_base_url=<endpoint>` joins the
launch line only when the user names the endpoint in the conversation, for that run.
**Providers are derived, not listed.** This skill names no model and no vendor. A provider
qualifies by how its endpoint behaves, which the probe establishes (Step 0.5a): it answers
the OpenAI-protocol requests the preset sends, holds the model to the answer's schema and
accepts a reasoning-effort word. The operator names the endpoint and the model code.
**The reasoning effort is `low` by default, in both modes**: the
engine takes the saved one (`low` unless another was saved), and the profile-guided search
takes **`low`** whatever is saved — it reads traces and writes small structured answers, and
at a high effort it is slow (Step 0.5a). The default buys time: at `max` one call takes
minutes (measured on one endpoint, 353–1174 s for one mutation call), at `low` about one.
What it costs the engine depends on the kernel — measured on that endpoint, the engine at
`low` reached 1.32× on apply_adam where `max` reached 3.26×; on mla_prolog_v3 it made none
of 73 mutants valid in three runs before the static-shape option and the legalizer's Cube
budgets, and with both on 7 of 23 in one later run, the best 5.93×, where the `max` run,
made before them, compiled 4 of 15 (Step 0.5a) — so for an engine run whose result matters
more than its time, the operator's word is `high` or `max`. The operator's word for one run
raises or lowers either.
`max_tokens` MUST cover thinking + answer (one reasoning model at max effort produced
39252 reasoning tokens on one mutation — a 32768 cap truncates mid-thought with
zero answer content) — and whether the endpoint enforces it is a second question: the
budget has two names on the wire, and this endpoint reads one of them (Step 5b,
`max_tokens`; Step 0.5a says which).

**L2 cache is read from the device's own description, never assumed.** The flush buffer
that stabilizes the measured call is sized from the device's L2 (flush = 2x L2, min
384 MB). No host runtime query exists (torch_npu device props expose no L2 attr;
`GetCoreMemSize(L2)` is AscendC tiling-side only), and this skill keeps no table of
values. The CANN toolkit ships a platform description per chip
(`platform_config/<device>.ini`), and the bootstrap reads `l2_size` from the `[SoCInfo]`
of the one named for the device (`gigaevo.npu.tile_helpers.find_l2_bytes`). It does not
ask PyPTO's spec files for the L2: they are one per family, and the chips of a family do
not all share one L2. It records `l2_bytes` and the file (`l2_source`) in
`runtime_env.json`; its `L2 check:` line names the file. **When no description states the
L2 of the device, the bootstrap stops on a question — ask the user** for the size in bytes
and where the number comes from, then re-run with `GIGAEVO_L2_BYTES` and
`GIGAEVO_L2_SOURCE`; the record then says the size is the operator's answer. A
description that states `l2_size = 0` is said on the `L2 check:` line, the flush then
being the 384 MB floor.

The runtime upstream is public (`FusionBrainLab/gigaevo-core`), pinned at commit `2fccecc6`
(release `v1.0.0`) with the NPU delta from `runtime/` — a different commit/patch may not accept
the same measurer arguments. Every later step runs from `$GIGAEVO_NPU_ROOT`, which provides
`run.py`, `pipeline=pypto_tune`, the device-span measurers and the profile-guided rewrite
search. `run.py` is the one launcher for both modes: with `pypto_profile_guidance=on` (the
default) it runs the search instead of the MAP-Elites engine, from the same launch line.

It is the public gigaevo-core with the NPU delta applied, so it carries the upstream
problem set too. Of the PyPTO problems it ships only the worked example
`pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax`; every other PyPTO problem is
scaffolded by this skill (Step 2).

## Args

| Arg | Required | Default | Meaning |
|---|---|---|---|
| `<op.py>` | yes | — | Path to PyPTO operation file. Canonical, argparse-style, or demo-gallery. |
| `max_mutants=N` | no | `20` | Mutation budget. 20 is a fast tuning loop (the budget that was tested end-to-end); ramp to 100–500 for deeper search. The engine's budget counts the mutants it creates, and the ones still in its pipeline when the count is reached are never measured: for a number of measured mutants, ask for that number with headroom (pypto-and-env.md §5.11). The profile-guided search spends it one slot at a time. (Framework rename from `max_generations` on 2026-05-14.) |
| `hints="..."` | no | `""` | Freeform string appended verbatim to `task_description.txt` under `## Researcher hints`. May contain structured directives `shape: ...`, `golden: ...`, `kernel=...`, `atol=...`, `rtol=...`. |
| `selector=<name>` | no | — | Explicit kernel pick for demo-gallery inputs. |
| `pypto_profile_guidance=on\|off` | no | `on` | Inspect CANN and PyPTO captures of the selected parent and review eligible measured rewrites before selecting further parents. `off` runs ordinary evolution without captures. Both are one `run.py` launch line. `on` is sequential by nature (each kernel is written from the previous one's traces); `off` can run mutants in parallel. |

**Shape is REQUIRED in `hints`.** The skill refuses to scaffold without one (`hints="shape: M=4096 K=4096 N=4096"`).

## Safety rules (non-negotiable)

- **Disk storage only — no Redis.** This build uses the default `storage=disk` backend. Every run writes to its OWN Hydra output dir (`outputs/<date>/<time>/`), so there is no shared database to pick, clear, or clobber, and no `gigaevo flush`. Never add a Redis dependency or pass `storage=redis`.
- **Never delete a previous run's output dir.** Results live under `outputs/`; leave them for the user to inspect. The skill does not remove run data.
- **Never launch end-to-end with someone else's API key** without explicit permission — you will burn their credit.

## Step 0 — Resolve Python binary

The Ascend machine and the dev machine use different Python binaries. Resolve once at skill start:

```bash
resolve_python() {
    if [ -n "$GIGAEVO_PYTHON" ] && [ -x "$GIGAEVO_PYTHON" ]; then
        echo "$GIGAEVO_PYTHON"; return 0
    fi
    for candidate in \
        "$(command -v python3)" \
        "$(command -v python)"
    do
        if [ -x "$candidate" ] && "$candidate" -c "import gigaevo" 2>/dev/null; then
            echo "$candidate"; return 0
        fi
    done
    echo "ERROR: no python with gigaevo importable. Set \$GIGAEVO_PYTHON." >&2
    return 1
}
GIGAEVO_PYTHON="$(resolve_python)" || exit 1
```

Use `$GIGAEVO_PYTHON run.py ...` (never hardcoded `python3`). No interpreter path and no venv
location is written in this skill: a virtualenv's interpreter is named through `GIGAEVO_PYTHON`,
and Step 0 and the preflight's 0a take theirs from it, or from `python3` and `python` on `PATH`.

## Step 0.5 — Environment preflight (do this BEFORE scaffolding)

Run the five checks in `references/pypto-and-env.md` §0 (0a–0e) and fix anything broken
first — they are the top time-sinks on this box and a weak model will silently
trip on all of them:

1. **CANN toolchain sourced** + **PyPTO↔CANN branch match** — a stock pypto
   example must compile (`COMPILE_CODE_FAILED` / missing `pto::` symbols ⇒ pypto is
   on the wrong branch; reinstall from the CANN-matching branch). This is a HARD
   blocker: if it fails, *no* kernel compiles, including a perfect scaffold.
2. **LLM endpoint + region/proxy** — the endpoint and the model are the ones saved at
   installation (Step 5a); if nothing is saved, ask the user now and save it (Step 5a):
   nothing here can be verified without them. The endpoint may be region-blocked here; route
   through the proxy with **all four** proxy env vars set to the literal URL
   (empty lowercase `https_proxy=` silently disables proxying). Verify the exact
   slug returns 200 before launching.
3. **A free Ascend NPU** (`npu-smi info`) and the default `storage=disk` backend (no Redis, nothing to pre-clear).
4. **Dependency guard — the NPU-critical triple is what the bootstrap recorded** — the
   framework's pins can conflict with the host stack and break the box (`numpy>=2.0` vs
   the `1.26.x` that `torch_npu` requires). Only `scripts/bootstrap_runtime.sh` (Step 0)
   installs the runtime: `pip install -e . --no-deps`, then **only the missing** entries
   of `runtime/requirements-npu.txt`, one at a time, refusing any pip resolution that
   would move numpy, pandas or torch. The check installs nothing: it fails loudly when
   `torch` / `torch_npu` / `numpy` do not import, or are no longer the versions the
   bootstrap recorded (`deps` in `_runtime/runtime_env.json`) — something moved them
   since. A broken `torch_npu` costs more than the whole tuning run.
   **The missing set is not left to guesswork**: `runtime/requirements-npu.txt` lists
   the curated gigaevo dependencies the NPU pipeline imports (hydra, omegaconf, loguru,
   langchain-openai stack, optuna, matplotlib, …) plus the exclusion list and why
   (redis/fakeredis unused on disk storage; numpy/pandas/scipy/catboost conflict or
   off-path).

Do not proceed to scaffolding until the stock-example compile passes.

### 0.5a — Probe the mutation LLM (one script, three questions)

"The key returns 200" is not a working endpoint. The mutation system prompt is about 30 K
characters (measured: the task text and the metric list of one problem bring it to 30 K) and
the baseline's code goes on top of it, and reasoning models emit long thinking — so a key
that passes a one-token probe still fails every real mutation. `scripts/probe_llm.sh` asks
the three questions in the order they can be answered, with the settings a launch would use:
the saved ones, with the operator's word for this run in front of it, as in front of the LLM
block (Step 5b) — `MODEL`, `LLM_REASONING_EFFORT`, `MAX_TOKENS`, `USER_ENDPOINT`,
`MAX_IN_FLIGHT`; and `GIGAEVO_NPU_ROOT`, `GIGAEVO_PYTHON`, `GIGAEVO_LLM_ENV` as for the
launch. It prints a verdict and never prints the key.

```bash
# 1. The preflight, right after the bootstrap: does the saved endpoint, key and model answer
#    at all? Seconds, in the foreground.
bash <skill>/scripts/probe_llm.sh reach

# 2 and 3. After the baseline gate (Step 4.7) and before the first launch: the probe sends the
#    engine's own mutation request on this problem's baseline, and at the engine's effort one
#    such request takes minutes (measured: 9-12 min at `max`; the whole probe under two minutes at `low`) — run it detached, as a launch
#    runs (references/pypto-and-env.md §5.8), and read the log. <skill> is this skill's
#    directory, as your harness gave it to you.
cd "$GIGAEVO_NPU_ROOT"
MODE=engine                                 # the profile-guided search: MODE=guided (the default)
NAME='<generated-problem-name>'             # the problem you scaffolded in Step 4
PROBE_LOG=probe_$(date +%s).log
setsid bash <skill>/scripts/probe_llm.sh "$NAME" > "$PROBE_LOG" 2>&1 < /dev/null &
echo "probe launched  PID=$!  LOG=$PROBE_LOG"
```

| The probe's question | How it asks |
|---|---|
| 1. **Reachability** | one small request with the saved key and model: answered in N s, or the HTTP status and the endpoint's own message. In the full probe, one more: does the endpoint stop at the completion budget **as the launch line sends it** — 16 tokens asked through the runtime's own client |
| 2. **Concurrency** | `N` small requests fired together, `N` stepped up to what the launch needs (below): per step how many answered, were refused (HTTP 429) or waited behind others |
| 3. **The mutation request** | the engine's own: `gigaevo/prompts/mutation/system.txt` filled with the problem's task text and metric list and `user.txt` with the baseline's code and its measured metrics, sent with the `llm=api` preset's request body (thinking enabled, the effort the launch will use, a strict JSON-schema response format), through the router that the engine builds (`json_schema`, its startup check, its parse path). Three times |

`<NAME>` is the problem's name under the runtime's `problems/`, or its directory's path. The
log ends with the verdict:

- **`LLM PROBE OK`** (exit 0) — the launch may go. For the engine the last line is
  `MAX_IN_FLIGHT=<n>`: what the key serves. Put it in front of the LLM block.
- **`LLM PROBE FAILED`** (exit 1) — the lines above it say what came back and what to change;
  do not launch. The failures and their remedies are below.
- **Exit 2** — the probe could not run: no saved settings (it says where they go), no
  runtime, an unknown problem or mode, baseline numbers it cannot read.

**The baseline's numbers.** The mutation request carries the baseline's measured metrics the
way the engine shows them in a parent block. The probe reads them from the gate's saved
output — run the gate of Step 4.7 with its output redirected to
`problems/<NAME>/baseline_gate.log` (or name the file in `BASELINE_GATE_LOG=<file>`); it
finds the gate's `BASELINE OK: {...}` line there. `BASELINE_METRICS='<one JSON object>'`
gives them directly. With neither the request goes with the metric sentinels, and the probe
says so.

**Read question 3 as the run would fail.** A request that fails there fails in the run:

- `HTTP 504`, or a timeout — a **server-side generation cap**. In the run it surfaces as an
  HTML 504 that the framework can only retry: one failed cycle burns `request_timeout` ×
  retries (observed up to 2400 s with call success down to ~30%). Set `max_tokens` *below*
  the endpoint's cap rather than relying on the model to stop early.
- `finish=length` and no code — the thinking ate the budget: raise `max_tokens` within the
  endpoint's cap, or lower the effort (by the operator's decision, Step 5a).
- a `code` that does not parse — the model does not follow the output rules; do not launch.
- `the completion budget … IGNORED` (section 1) — the endpoint does not read the name the library
  sends the budget under, and the launch line's `max_tokens=<n>` caps nothing there: a generation
  ends where the model ends it, and `request_timeout` is what bounds it. The override of Step 5b
  (`max_tokens`) enforces the budget under the other name — at a price, since the cap bounds the
  reasoning too: read that bullet before adding it.
- **the engine's startup check failed** — before its first call the router asks the endpoint
  for `GET <base_url>/models`; an endpoint that answers chat and not that does not carry a
  run, and this is where it shows.
- `HTTP 429` on all three — the key is at its limit (another run on it? question 2's ladder
  says what it serves).
- **all three refused or unreadable, and the endpoint's own message names `response_format`**
  — it has no JSON-schema response format, which the `llm=api` preset asks for. Such an
  endpoint gets the forced tool call instead: `LLM_STRUCTURED_OUTPUT_METHOD=function_calling`
  in front of the probe and of the LLM block — the probe then asks the way that run would,
  and what that costs is below.

The answer is a structured JSON object whose `code` field is Python. **A JSON object is valid
Python syntax, so `ast.parse` on the raw answer proves nothing**: the probe reads the answer
through the engine's own path, which also reads an answer that came as JSON text where a tool
call was forced (`references/pypto-and-env.md` §5.12). That is why the question
is asked by the probe and not by a request written on the spot: an agent that built its own
spent a dozen tool calls on it, and its first attempt sent the prompt with no schema and got
plain text back.

**The shape of an answer: asked for, where the endpoint enforces it.** The `llm=api` preset
sets `structured_output_method: json_schema`: the request carries the answer's schema as a
strict JSON-schema response format, and the endpoint holds the model to it. A stock preset of
the runtime instead forces a tool call (`function_calling`): the schema travels as the tool's
parameters, and the JSON is the model's to write. At the `low` effort it sometimes writes a
list wrong — every item inside one object, the keys repeating — and JSON keeps only the last
pair of a repeated key: the list arrives with one item, misses the schema's minimum length,
and the runtime drops the answer. The call is not made again; the program goes on without
that analysis (`references/pypto-and-env.md` §5.12). Measured on one endpoint, at
`low`: in one engine run (42 mutants, mla_prolog_v3) 7 of 41 lineage answers and
2 of 42 insights answers were lost that way — the mutation operator's 42 answers were all
read. Under `json_schema`, on the same kernel and budget (that run was stopped after
20 min), 62 answers — 21 insights, 20 lineage, 21 mutation — and every one read, none
refused. The same lineage request sent ten times per format: 9 read under the forced tool call
(one of them only because the runtime reads an answer that came as text) and 10 under
`json_schema`, in the same 11–15 s and with 19–83 reasoning tokens in both — the format
decides whether an answer survives, not how much the model thinks. `json_mode` and no format
at all put no schema on the wire, and the answers show it: under `json_mode` no insights
answer of 3 and no mutation answer of 2 could be read, and with no format none of 3 insights
and none of 2 mutation answers could — the insights ones one object where the schema wants a
list (a bare array, with no format), the mutation ones strings where it wants objects in
`insight_ids_used`. `auto` is not used: it tries `json_schema`, then the tool call, then
JSON mode, and keeps whichever first succeeds — one refused call at the start of a run would
keep the engine on the tool call for the rest of it.

**Concurrency: measured, not assumed.** The engine keeps `max_in_flight` mutation calls in
flight, plus the two calls of the one program being measured (its insights and its lineage
analysis, which run side by side) — 10 requests on the endpoint at the default fan-out of 8.
An endpoint that limits a key shows one of two faces, and the probe's ladder finds either:

- **The requests of the batch wait for each other.** The key serves one or two at a time, and
  the default fan-out would stall the entire batch until every call times out (`llm_active=8`
  stuck for tens of minutes). The ladder shows it as requests that waited behind others, and
  says how many were served at a time.
- **The requests above the limit are refused at once** — `HTTP 429` — while the rest answer.

Both take the same setting: the probe's `MAX_IN_FLIGHT=<n>` in front of the LLM block
(Step 5b) — `1` for a key that serves one or two at a time. Even then the engine keeps three
requests on the endpoint — a mutation call, and the insights and lineage calls of the program
being measured, which run side by side — so on such a key they queue behind each other and
each queueing pair must fit the stage's `stage_timeout`. A key that **refuses** the second
request does not carry the engine at all: the probe fails it and says so (the search, which
is sequential, still fits). Leave `llm_max_concurrent` out of it: that cap sits
inside the call, a caller above it waits for a slot, and the wait counts against the stage's
`stage_timeout` (1800 s on the launch line).

Measured on one key: six requests fired together were always answered, and of
seven or eight fired together one to three came back 429. So it went with two engine runs on
one key, at the `low` effort — one at a fan-out of 2, one single-flight: in the five minutes
they overlapped, 7 of their first 27 calls came back 429, each one of a program's insights or
lineage call, and those stages FAILED; once one run had finished, none of the next fifty was
refused. A short call makes this likelier, not rarer: at `low` the engine asks several times a
minute. A probe of two requests — all this
text used to ask for — cannot see such a limit. The ladder is run with the key under the load
it will have at the launch: another run on the same key counts, and the number the probe
prints is what is left. This is a **different** constraint from the NPU-side
`max_concurrent_dags=1` serialization: that one protects timing, this one protects throughput.

**One model code behind a router is many deployments.** A routing service serves
one model code from dozens of providers — first-party and third-party, some of them 4- or
8-bit builds — and picks one per request by price and availability. They do not behave
alike, and nothing in the request says which one answered; only a field of the response
does. Measured with one and the same request of the engine's (its insights-analyst prompt,
sent with a forced tool call, `max`, 65536 tokens) against one model code: one
provider returned reasoning only, cut at 4096
completion tokens, with no tool call (`finish_reason=length`, `max_tokens` ignored); one
answered in 15 s with no reasoning token at all; one ran to the full 65536 without a tool
call; two refused the request outright (400, 422); two returned a proper tool call after
8-11 K reasoning tokens. In an engine run that reads as `JSONDecodeError` on the
`[LLM_CALL]` lines of the log, retries whose mutants carry no thinking, and a budget spent
on nothing. **The probe names the deployments that answered its three requests (one
`answered by:` line), and when they differ pin the deployment for the run** — behind a router, with
one more launch-line override, carried in `llm_args` with the rest:

```bash
PIN='+llm.models.0.extra_body.provider={order:["<provider>"],allow_fallbacks:false}'
llm_args+=("$PIN")     # <provider>: one that passed the probe under this very pin
```

A model's first-party deployment may not be a candidate for a forced tool call behind a
router: one such service drops it from any request that carries `tool_choice`, which is
what `function_calling` sends (the word for an endpoint without the JSON-schema response
format). Name the pin in the report (Step 6b): runs with different pins are different instruments.

**Replay a prompt with its own schema.** Should you ever send a request of the engine's by
hand: its agents share a log (`llm_io/`) but not a schema — a mutation-operator prompt goes
with the mutation schema, an insights-analyst prompt with the insights schema. A prompt sent
with another agent's schema, forced tool call or not, comes back as plain text (measured: 3
of 3) — that says nothing about the endpoint.

**Reasoning: `low` by default, in both modes.** Thinking mode and effort are a
quality-versus-time axis — the default buys time, the operator's word buys thinking.
Measured on one endpoint, at about 65 tokens/s: at `max`, one engine
mutation call takes 353–1174 s (19–67 K reasoning tokens over twelve calls of one
mla_prolog_v3 run), an insights call 267–834 s and a lineage call 102–509 s — about 16 min
per mutant created, most of it spent waiting on the model; at `low`, the profile-guided
search's call that writes a whole program from an idea took a median 56 s (126 s at most)
over 64 calls of a 40-slot run, and the engine's mutation call a median of 78 s with about
1.2 K reasoning tokens. **What `low` costs the engine, measured on the same settings:**
on apply_adam, four mutants each — at `low` the run took 5 min, every mutant compiled, each
mutation call reasoned for 55–283 tokens, and the best mutant reached 1202 µs by hand
against the seed's 1589 (1.32×) with small edits: a buffer setting, loop flags, reciprocals
computed on the host; at `max` it took 46 min, the calls reasoned for 19–41 K tokens, and
the best reached 483 µs (3.26×) with static shapes and a tile twice as large in each
direction. On mla_prolog_v3, at `low` 42 mutants in 32 min and not one compiled — 21 asked
for more memory than L0B or UB holds, 9 computed on a dynamic shape, 7 passed an invalid
vector parameter, 4 a dimension that was not a concrete value, one an invalid value — where
at `max` 4 of 15 compiled (the best 1.85× in-run) and at `high` one mutant was measured
before the run was stopped (1.81× in-run). Those runs predate the two changes that remove
their first two causes — the static-shape option (Step 5b, `pypto_static_shapes`) and the
tile legalizer's Cube budgets (`gigaevo/npu/tile_helpers.py`). With both on, one later run
at `low` (24 mutants in 1 h 37 min): 23 reached the device, 8 compiled and ran, 7 of them
valid, the best 270.3 µs against the seed's 1603.8 in-run (5.93×); the compiler rejected
14 — not one for a dynamic shape or a Cube buffer, 10 of them for a vector tile — and one
more was still compiling at the 1800 s stage limit. Measured again by hand, three samples
each, the three best read 266.0, 271.0 and 279.9 µs against the seed's 1594.5 (5.7–6.0×).
So the effort is the operator's call, by kernel, and the two have not met on equal terms
since: `max` reached further on apply_adam; on mla_prolog_v3 its run predates the two
changes. For an engine run whose result matters more than its time the word is `high` or
`max` (`LLM_REASONING_EFFORT=<effort>` in front of the 5b block, or saved once with
`configure_llm.sh`). An older comparison under another protocol agrees that `max` reaches
further: on apply_adam_2 the low-effort lineage read 563–489 µs where the max-effort one
read 438–489 µs. The profile-guided search takes `low` whatever is saved, because at a
high effort it is slow — measured at `max` on one endpoint, its first slot spent 18 min on
the trace inspection (11 tool calls, about 100 s each) and then had two idea requests
(446 s and 150 s) rejected, with no candidate measured after 30 min — and it does not need
more: its own runs at `low` reached 1.88× on apply_adam and 4.84× on mla_prolog_v3.

| Reasoning tier | Effect |
|---|---|
| **`low` — the default of both modes** | about a minute a call: a median 56 s for a whole program (max 126 s), 36 s for a batch of ideas, 78 s for an engine mutation call (about 1.2 K reasoning tokens). Enough for the search — 1.88× and 4.84× on the two kernels above. For the engine it depends on the kernel, and on its compile blockers being removed: on mla_prolog_v3 none of 73 mutants was valid at `low` in three runs before the static-shape option and the legalizer's Cube budgets, and 7 of 23 in one run with them (the best 5.93×); on apply_adam 1.32× against 3.26× at `max` |
| `high` / `max` — the operator's call | more thinking, at about 65 tokens/s: 305–1174 s for one engine mutation call at `max` (19–41 K reasoning tokens on apply_adam, 19–67 K on mla_prolog_v3), 267–834 s for an insights call. What it bought, both runs before the static-shape option and the legalizer's Cube budgets: 3.26× against 1.32× on apply_adam, 4 of 15 mutants compiled against 0 of 42 on mla_prolog_v3 (the best 1.85×, where `low` with the two changes on later reached 5.93×). `max` also walks into the generation cap above (measured on one first-party endpoint: 19–48 K reasoning tokens over eight mutation calls on two kernels, up to 53 K completion tokens; 58.8–63.2 K on three calls of another run, and past 65 K in two more). `high`: one run on mla_prolog_v3, before the two changes, stopped after its first measured mutant (1.81× in-run, its program stage 1144 s) |
| `medium` / `minimal` — not for tuning | not measured; no mode's default. The endpoint does not check the word — `medium`, `minimal` and a meaningless value were all accepted (measured: six one-line requests) — so a wrong word shows only in the launch block's note, not as an error |
| thinking off — not for tuning | syntax-death rate soars (12/20 and 27/40 mutants dead in two runs; multi-edit expression-level mutants essentially never survive) |

`reasoning_effort` is the field that works on OpenAI-protocol endpoints; a
vendor's own "disable thinking" body field is rejected by some gateways. The `llm=api`
preset sends thinking enabled and takes the effort from `llm_reasoning_effort` (`low`, or
what was saved or asked for). Verify the chosen value with the probe's
question 3, not from the model card.

## Step 1 — AST extraction

Walk the input file's AST. For each field, fall back through layers:

| Field | Canonical | Fallback 1 | Fallback 2 | Last resort |
|---|---|---|---|---|
| kernel functions | top-level `def`s decorated with `pypto.frontend.jit` family | — | — | stop + ask |
| factory | top-level `def` returning a `@jit`-decorated inner | absent (kernel is itself top-level) | n/a | n/a |
| op class | inferred from `pypto.<op>(...)` call in kernel body (matmul / attention / conv / layernorm / softmax / gelu) | match against `pypto.set_*_tile_shapes` patterns | n/a | stop + ask for `golden:` |
| canonical shape | module-level constants (`BATCH=...`, `S1_TILE=...`) | argparse defaults | `__main__` block hardcoded args | **N/A — always require in hints** |
| tolerances | module-level `ATOL`, `RTOL` | keyword args to `compare(...)` / `assert_allclose(...)` | defaults `atol=1e-3 rtol=5e-3` (announce) | n/a |
| device id | `DEVICE_ID = ...` | argparse `--device-id` default | `int(os.environ['TILE_FWK_DEVICE_ID'])` | `0` |
| run_mode mechanism | direct kwarg `run_mode=...` | `global_run_mode` module variable | `_peek_run_mode_from_argv()` | n/a |

Hint directives override extraction:
- `shape: B=2 H=8 S=1024 D=128`
- `golden: <python expr>`
- `kernel=<name>` (≡ `selector=<name>`)
- `atol=<float>` / `rtol=<float>`

**Print an "Extracted spec" block** before scaffolding, naming every field and the fallback layer that fired.

## Step 2 — Kernel selection

1. If `kernel=<name>` in hints or `selector=<name>` arg → use it.
2. Else if exactly one `@jit` kernel exists → use it silently.
3. Else if the kernels are **independent variants** of the same op (a demo
   gallery: `matmul_kernel`, `matmul_batch_kernel`, …) → **stop**, print the
   candidate list, exit:
   ```
   Found N kernels in <op.py>:
     - matmul_kernel
     - matmul_batch_kernel
     ...
   Re-invoke with selector=<name>
   ```
4. Else if the kernels **chain into one result** (a fused op — e.g. a GEMM kernel
   feeding a vec epilogue kernel, as in KernelBench L2 ops) → this is a SINGLE
   optimization target. Do NOT pick one; scaffold `call_kernel` to run the whole
   pipeline end-to-end (template 2b in `references/pypto-and-env.md`), preallocate
   every intermediate buffer in `make_inputs`, and synthesize the golden for the
   full chain. The `hints` may name the chain order; otherwise infer it from how
   the file's own `test()`/`benchmark()` calls the kernels in sequence.

Never guess between (3) and (4): if unsure whether kernels are variants or a
chain, look at whether one kernel's output tensor is another's input.

## Step 3 — Golden synthesis

**A user-supplied golden is authoritative — the table below is only a guarded fallback.**
If the input op already ships a golden (a top-level `*_golden(...)` / `build_golden(...)` function,
or an explicit `hints="golden: <expr>"`), use it verbatim and SKIP derivation: the tuning input is
normally a complete validation closure and its golden is ground truth. Only synthesize from the
op→golden table when the input provides no golden at all.

Built-in op→golden table (guarded fallback — no inline guessing beyond this):

| Inferred op (from kernel body) | Golden |
|---|---|
| `pypto.matmul(a, b, ...)` no transpose | `torch.matmul(a, b)` |
| `pypto.matmul(a, b, a_trans=True)` | `torch.matmul(a.transpose(-1, -2), b)` |
| `pypto.matmul(a, b, b_trans=True)` | `torch.matmul(a, b.transpose(-1, -2))` |
| `pypto.matmul(..., extend_params={"bias_tensor": bias})` | `torch.matmul(a, b) + bias` |
| attention `(q, k, v, out)` | `torch.nn.functional.scaled_dot_product_attention(q, k, v)` |
| layernorm / softmax | matching `torch.nn.functional.*` |
| **GELU** | `x * torch.sigmoid(1.702 * x)` — the kernel uses the *sigmoid approximation* (there is no `pypto.gelu`); the golden MUST match it, not `F.gelu`, or correct kernels fail validation |
| fused chain (multi-kernel op) | compose the per-op goldens in pipeline order into one expression; match the kernels' exact math (incl. the approx GELU). See `references/pypto-and-env.md` §2b |
| anything else | **stop**, ask for `hints="golden: <expr>"` |

`hints="golden: <expr>"` always overrides the table. Set the tolerance loosely
enough for fp32 tile-reassociation + the GELU approximation (e.g. `atol=1e-2` for a
fused reduce op) but tight enough to reject wrong answers.

## Step 4 — Scaffold problem dir

Create `problems/pypto_<kernel>_<shape>/` with:

```
problems/<NAME>/
├── task_description.txt       # Objective + Extracted spec + PYPTO GUIDANCE + hints (verbatim)
├── metrics.yaml               # metric block (fitness = 1e6/device_span_us, + spans)
├── golden.py                  # def build_golden(inputs) -> tensor|tuple — the torch reference
├── validate.py                # def validate(payload): return (payload, None)
└── initial_programs/
    └── baseline.py            # the selected kernel WITH its @pypto.frontend.jit decorator line + entrypoint() conforming to contract
```

The device-span measurement machinery is **shared** — it lives upstream in
`gigaevo.npu.pypto_devspan` and is wired in by `pipeline=pypto_tune`. A problem does
**not** ship a `_measure.py`; it supplies only `golden.py` (and, if the op needs a looser
tolerance, `pypto_atol=<float>` on the launch command).

**An existing `problems/<NAME>` is not yours to remove.** It is the problem an earlier
run — maybe one still in flight — was launched from, and that run's records name it. When
a directory of that name is there, neither scaffold over it nor delete it: read it with
bash (`sed -n`, `python -m py_compile`) and compare it with what you would write. When
it does not match, scaffold yours under another name (`<NAME>_v2`, with `problem.name`
to match) or stop and ask. And judge a file by its bytes, not by a harness tool's
rendering of it: in one run through an orchestrator the harness's `read` showed a
correct `baseline.py` as a spliced mess, the agent declared the scaffold corrupted,
removed the directory and scaffolded it again — and saw the same mess in its own fresh
write.

### `baseline.py` contract

`entrypoint()` returns a tuple `(make_inputs, call_kernel)`:

```python
import os
import pypto
import torch
import torch_npu  # noqa: F401  needed for npu device backend

global_run_mode = pypto.RunMode.NPU


@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def matmul_kernel(
    a: pypto.Tensor([], pypto.DT_FP32),
    b: pypto.Tensor([], pypto.DT_FP32),
    out: pypto.Tensor([], pypto.DT_FP32),
):
    pypto.set_cube_tile_shapes([32, 32], [64, 64], [64, 64])
    out[:] = pypto.matmul(a, b, pypto.DT_FP32)


def entrypoint():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    SEED = 0

    def make_inputs():
        gen = torch.Generator(device=device).manual_seed(SEED)
        a = torch.randn(4096, 4096, dtype=torch.float32, device=device, generator=gen)
        b = torch.randn(4096, 4096, dtype=torch.float32, device=device, generator=gen)
        out = torch.empty(4096, 4096, dtype=torch.float32, device=device)
        return {"a": a, "b": b, "out": out}

    def call_kernel(inputs):
        matmul_kernel(inputs["a"], inputs["b"], inputs["out"])
        torch.npu.synchronize()
        return inputs["out"]

    return (make_inputs, call_kernel)
```

The LLM is told (in `task_description.txt`) to **mutate the compute — `call_kernel` and the
`@pypto.frontend.jit` kernels it dispatches** — but never `make_inputs` (allocation is outside
the timed region). The real tuning surface (tile shapes, pass-options, loop structure/unroll,
kernel fusion/splitting) lives inside those `@jit` kernels; "modify `call_kernel`" is shorthand for
"modify the compute path rooted at `call_kernel`", not the wrapper alone.

### `make_inputs` is FROZEN — and the framework now enforces it

`make_inputs` defines the timed workload. The correctness gate computes
`max |out − golden(inputs)|` with the kernel **and** the golden consuming the one dict
`make_inputs` returned, so a mutant that edits that dict stays self-consistent and
passes: `is_valid=1.0`, a plausible-looking span, and a *different problem* measured.
One observed mutant rewrote `"k": k` to `"k": q` — same shapes, same FLOPs, undetectable
from the metrics. Output-shape checks and tighter tolerances do not help, because the
outputs genuinely match.

Saying FROZEN in prose enforced nothing, so the shared measurer now gates it:
`config/pipeline/pypto_tune.yaml` passes `pypto_reference_baseline:
${problem.dir}/initial_programs/baseline.py`, from which the parent takes a sha256 over
the normalised `make_inputs` AST (comments, docstrings, layout and the function's own
name ignored; arg names, literals and structure significant). The fingerprint is
re-checked **before any device work** on every evaluation, and a mismatch — or a
`make_inputs` whose source cannot be read — is rejected rather than timed.

Consequences for scaffolding:
- Keep `make_inputs` a plain `def make_inputs():` closure inside `entrypoint()`, exactly
  one per baseline. The reference is found by parsing the file, so two definitions or a
  dynamically built one will fail the gate.
- A rejected candidate returns the normal metric keys with `is_valid=0.0`; there is no
  extra diagnostic metric, because the worker's fd 1/2 are its response pipe.
- Any run from before this gate existed should be treated as unverified for ranking.

### `golden.py` — the torch reference (the ONLY per-problem measurement input)

Fitness is the **on-device device span** — the PyPTO profiler's swimlane time. Per kernel
that is the window from its first Cube/Vec core start to its last core finish; a
multi-kernel pipeline writes one swimlane per kernel and those windows are **summed**, so
fusing kernels lowers the span. It is **not** host wall-clock. All of that machinery
(enable `runtime_debug_mode=1` before the first compile, redirect fd 1/2, take ONE
profiled call, parse `merged_swimlane.json` with gym parity, sum per-kernel spans,
empty→invalid) is SHARED and lives upstream in `gigaevo.npu.pypto_devspan`. `pipeline=pypto_tune`
instantiates it as the `worker_side_eval` callable, bound to this problem's golden.

**One measurer per run — and which one.** The two cannot work simultaneously: PyPTO's
instrumentation is fixed at a kernel's first compile. So the baseline gate and the whole
run score with exactly one measurer.

- *Default:* the PyPTO swimlane profiler. Every kernel it can trace is measured by it.
- *Fallback, only when that measurer fails on the kernel:* CANN. The failure is the
  baseline gate's to report — the profiler crash (`CACHE_RELOC`) or an empty swimlane —
  and only then do the gate and the run take CANN, and the kernel is tuned with the
  engine (`pypto_profile_guidance=off`), because the profile-guided search needs the
  swimlane. A kernel the swimlane measurer handles is never put on CANN: its numbers are
  not interchangeable with swimlane ones.

Whether the PyPTO measurer handles a kernel, the baseline gate decides, not its
annotations. `pypto.DYNAMIC` axes are the warning sign, not the verdict: on some kernels
that declare them the swimlane capture works (the seed of the apply_adam problem is one —
DYNAMIC axes, loop trip counts derived from them, swimlane measured), and then the default
stands. The gate's profiler crash (`CACHE_RELOC`, Step 4.7) is what calls for the fallback.

**The CANN-only option is that fallback.** One flag on the launch line,
`pypto_measurer_target=gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer`,
replaces the swimlane measurer with `torch_npu.profiler` for every evaluation; the baseline
gate takes the same measurer (`references/pypto-and-env.md` §3). Debug mode is then never
enabled for fitness: the kernel is compiled and run un-instrumented. The device span is
read from a profiler window over every compute kernel of the call, plain torch ops
included, instead of from the swimlane. So CANN produces no swimlane, its numbers are not
interchangeable with swimlane ones, and a rewrite without a PyPTO kernel is not rejected by
the measurement — keep "the op is computed by `@jit` kernels" in the task text.

**Read-only inputs (optional, per problem).** When the problem hands the kernel immutable
tensors next to writable output buffers, name them in `golden.py`:
`READONLY_INPUT_KEYS = ("x", "w", …)`. The measurer clones them before the warm-ups and
compares them after the measured call; a changed one makes the result invalid, and nothing
of it runs inside the window. The profile-guided search reads the list from `golden.py` by
itself. The engine does not: pass it on the launch line as one more argument of the engine
block — `'+dag_blueprint.nodes.CallProgramFunction.worker_side_eval.pypto_readonly_input_keys=[x,w]'`
(the key names, unquoted, comma-separated, no spaces).

**Debug mode.** `runtime_debug_mode=1` is what makes PyPTO write a swimlane, and it is
switched on only where a swimlane is wanted: inside the swimlane measurer and inside the
PyPTO capture worker of the profile-guided search, each in its own process, and off again
when that is done. Under the CANN-only option no fitness worker enables it, so there is
nothing to disable. The two measurers never share a process for the same kernel —
instrumentation is fixed at a kernel's first compile.

**What the measured call counts — and what it does not.** The span is the device work
`call_kernel` launches in one call that starts from a clean cache:

- *Only the kernels.* A swimlane is written only by a PyPTO `@jit` kernel, so what is
  measured is the candidate's own kernels. An eager torch-npu op that a candidate calls
  beside them is invisible to this measurer — which is why a pure-Torch bypass is invalid,
  and why work hoisted out of a `@jit` kernel into an eager op must not be credited as a
  saving. (The CANN-only option counts every compute kernel on the device, eager ops
  included.)
- *No data generation.* `make_inputs()` runs, and the golden is computed, before the
  warm-ups and the measured call. Neither is ever inside the window.
- *No stale write-backs.* The L2 flush runs right before the measured call and outside the
  window. Repeated calls without a consumer leave their outputs dirty in L2; the flush
  evicts them and pays their write-backs itself, so the measured call evicts only clean
  lines. The CANN-only option keeps the same contract: two unprofiled warm-ups, an
  unprofiled L2 flush, then a single profiled call.

So the scaffold writes just a `golden.py`:

```python
"""Torch reference for correctness. Keep `import torch` INSIDE the function so
parent-side config resolution stays light (no torch load to look up the callable)."""


def build_golden(inputs):
    import torch

    # Match the kernel's exact math (incl. the sigmoid-approx GELU — there is no
    # pypto.gelu). Return a tensor, or a tuple/list for a multi-output op.
    return torch.matmul(inputs["a"], inputs["b"])
```

- The shared measurer computes `max |out - build_golden(inputs)|` (robust to
  tuple/list outputs and matching infs) and marks the mutant valid iff it is
  `< pypto_atol` AND the swimlane is non-empty (real on-device work).
- **Tolerance** is `pypto_atol` (default `1e-2`, set in `config/pipeline/pypto_tune.yaml`).
  Loosen it per op on the launch command, e.g. `pypto_atol=2e-2` for a fused reduce op
  with more fp32 tile reassociation — tight enough to still reject wrong answers.
- Never ship a `_measure.py`. If you find yourself copying swimlane-parsing code into a
  problem dir, stop — that logic is upstream; only the golden and the tolerance vary.
- **No module-level side effects in anything the measurement imports** — `golden.py`,
  `validate.py`, the baseline. Everything must sit behind a `def`. A script that runs a
  measurement (or any kernel call) at *import* time pollutes same-process measurements:
  measuring kernel A before kernel B in one process inflated B's reading by ~7%. Same
  symptom as the pooled-worker corruption in hazard 5.1, different cause — and
  `GIGAEVO_RECYCLE_WORKER_PER_TASK=1` does not save you, because the pollution happens
  within a single worker's lifetime.

### `validate.py`

```python
def validate(payload):
    return (payload, None)
```

(One-liner. `payload` is the metrics dict from the shared `gigaevo.npu.pypto_devspan` measurer. The tuple shape satisfies `ParseMetricsStage`'s `(intrinsic, artifact)` contract.)

### `metrics.yaml`

> **Schema (load-bearing — emit it EXACTLY in this shape):**
>
> - Top-level key is **`specs:`** (a *mapping*, keyed by metric name) — **NOT** a list under `metrics:`.
> - **Exactly one** spec must have `is_primary: true` (validated by `MetricsContext._validate_primary_spec`). For PyPTO speed-tuning that is always `fitness`.
> - `description:` and `higher_is_better:` are required on every spec.
> - `lower_bound`/`upper_bound`/`sentinel_value` are optional but should be set explicitly for tuning runs so MAP-Elites bucketing and sentinel detection behave predictably. The validator rejects a `sentinel_value` that falls strictly inside `(lower_bound, upper_bound)`.

```yaml
specs:
  fitness:
    description: "Device-Hz = 1e6 / device_span_us. Higher = less on-device kernel time."
    is_primary: true
    higher_is_better: true
    lower_bound: 1.0e-3
    upper_bound: 1.0e8
    sentinel_value: 0.0
    decimals: 3
    significant_change: 1.0
    include_in_prompts: true
  device_span_us:
    description: "On-device kernel time (us), THE objective: minimise it. Swimlane measurer: first core start -> last core finish, summed over the pipeline's kernels. CANN-only option: the window over every compute kernel of the call. 0 = no on-device work (invalid)."
    is_primary: false
    higher_is_better: false
    lower_bound: 0.0
    upper_bound: 1.0e7
    sentinel_value: 0.0
    decimals: 2
    include_in_prompts: true
  aic_span_us:
    description: "Diagnostic, Cube (AIC) side. Swimlane measurer: the Cube engine active span (us) - the GEMM/conv-class time; 0 for a vector-only kernel. CANN-only option: the profiler's aicore_time over the call, which it reports for vector-only kernels as well (not a Cube time there). 1e7 = none recorded."
    is_primary: false
    higher_is_better: false
    lower_bound: 0.0
    upper_bound: 1.0e7
    sentinel_value: 1.0e7
    decimals: 2
    include_in_prompts: true
  aiv_span_us:
    description: "Diagnostic, Vector (AIV) side. Swimlane measurer: the Vector engine active span (us) - the elementwise/reduce time. CANN-only option: the profiler's aiv_time over the call. 1e7 = none recorded."
    is_primary: false
    higher_is_better: false
    lower_bound: 0.0
    upper_bound: 1.0e7
    sentinel_value: 1.0e7
    decimals: 2
    include_in_prompts: true
  max_abs_error:
    description: "Max absolute element-wise error vs golden on the canonical input batch."
    is_primary: false
    higher_is_better: false
    lower_bound: 0.0
    upper_bound: 1.0e6
    sentinel_value: 1.0e6
    decimals: 6
    include_in_prompts: true
  is_valid:
    description: "1.0 iff output matches golden within tol AND the measurement saw real on-device kernel work: a non-empty swimlane (swimlane measurer - a pure-Torch bypass with no @jit kernel is INVALID) or a non-empty kernel window (CANN-only option, which counts eager torch-npu ops too)."
    is_primary: false
    higher_is_better: true
    lower_bound: 0.0
    upper_bound: 1.0
    sentinel_value: 0.0
    decimals: 0
    significant_change: 1.0
    include_in_prompts: true
```

> **Only device time is measured and reported.** The objective is the device span (the
> AIC/AIV busy times are diagnostics); no wall-clock and no host-overhead is taken, not
> even for the final report.

> Common generation errors to avoid:
> - `1.0e8` and `1.0e7` are numbers to the runtime — every spec passes its `MetricSpec`
>   check, which turns the text into a float — and a YAML 1.1 reader on its own (PyYAML's
>   `safe_load`) calls them strings. That is the reader, not a bad file: leave the bounds
>   as the template writes them, and do not judge the file with such a reader (one agent
>   spent a dozen calls on it).
> - Using `metrics:` (list) instead of `specs:` (mapping). The loader will silently leave `MetricsContext.specs` empty and `_validate_primary_spec` will raise `Exactly one MetricSpec must have is_primary=True, found 0`.
> - Adding a `name:` field inside each spec. The metric name is the *key*; an extra `name:` is ignored at best and confuses downstream tooling.
> - Omitting `is_primary: true` on `fitness`. Validation fails with `found 0`.
> - Marking two specs primary. Validation fails with `found 2`.
> - Putting `sentinel_value` between `lower_bound` and `upper_bound`. Validation fails with `Sentinel value … must be outside bounds`.

### `task_description.txt` template

Follow the in-house heilbron / pypto_attention style: CAPS section headers. Substitute the angle-bracketed slots from Step 1's extracted spec and the user's hints string. The last bullet of the CONSTRAINTS list describes the engine's static-shape option (Step 5b, `pypto_static_shapes`), on by default: keep it, and drop it only for a run launched with `pypto_static_shapes=false`. The BUFFER CAPACITIES block is filled with the output of one command, never typed: `(cd "$GIGAEVO_NPU_ROOT" && "$GIGAEVO_PYTHON" -m gigaevo.npu.tile_helpers --spec)` prints PyPTO's own hardware spec of this device — the spec file PyPTO ships beside its libraries, and the capacities and tile alignment read from it — and the block's heading and note are replaced by that output, as one. The guidance's rules count bytes against the block, and the legalizer sizes every tile by the same file.

**The general PyPTO wisdom is NOT inlined here — it lives in `references/pypto-guidance.md`.** Where the template shows the `## PYPTO GUIDANCE` marker, put the **full, verbatim contents of `references/pypto-guidance.md`** in its place (the file begins with that same heading, so the marker's heading line is replaced, not kept: a heading followed by the file would print `## PYPTO GUIDANCE` twice). Byte-for-byte — do not paraphrase, summarize, or maintain a second copy. That file is the single, iterable source of the verified op API, the known-good `@jit` decorator + the only valid option keys, the STATIC-shape rule, the optimization levers, and the failure modes; editing it propagates to every task you scaffold. The rest of the template below is the op-SPECIFIC framing (definition, objective, contract, hints) that you fill from the extracted spec.

```
TASK DEFINITION – PYPTO <KERNEL_UPPER> KERNEL SPEED TUNING (<SHAPE>, <DTYPE>, ASCEND NPU)

Challenge: Low-level kernel scheduling on a tiled NPU. Mutate a PyPTO <kernel_name>
kernel to minimize the on-device DEVICE SPAN of computing <op_summary> for the canonical
input batch on a single Ascend device, while preserving correctness against a torch
golden. Baseline (single-call kernel, default tiles) sits around <baseline_span_us> us
device span (the on-device time window; Cube and Vector engines run concurrently, so this
is NOT the sum of the AIC and AIV spans). Beating that is the goal.

>> FITNESS = ON-DEVICE TIME, NOT WALL-CLOCK. <<
Performance is the PyPTO profiler's *device span*, as the measurer actually computes it:
per kernel, the window from its first Cube/Vec core start to its last core finish; across
the pipeline's kernels, the **sum** of those windows (one `merged_swimlane.json` per
kernel). It is NOT a per-engine sum — Cube and Vector overlap inside a kernel's window —
and it is NOT one union window spanning idle gaps between kernels: two 10 us kernels
starting at 0 us and 100 us measure 20 us, not 110 us. Fusing kernels therefore lowers it.
**This is the swimlane measurer's definition.** The CANN-only option
(`pypto_devspan_dynamic`) times a whole invocation window instead, so the same two kernels
read 110 us there. The two are not interchangeable as absolute numbers; pick one measurer
per campaign and compare only within it.
It excludes host dispatch overhead. Lower device span = higher fitness. You MUST do the real
compute inside PyPTO `@jit` kernels and OPTIMISE them (tiles, fusion, pass-options,
fewer/cheaper tasks). A path that does NOT launch a PyPTO `@jit` kernel is out of contract.
Under the swimlane measurer it produces an EMPTY swimlane => ZERO device work => is_valid=0
(rejected). Under the CANN-only option it is measured, not rejected: every compute kernel of
the call, eager torch-npu ops included, is inside the window, so such a rewrite breaks no
rule of the measurement — only this one.

OBJECTIVE
Implement `def entrypoint():` returning `(make_inputs, call_kernel)` such that:
1) (Contract) `call_kernel(make_inputs())` returns a `torch.Tensor` of shape
   <out_shape>, dtype <out_dtype>, on `npu:<TILE_FWK_DEVICE_ID>`, holding <op_summary>.
   For a MULTI-OUTPUT op it must return a tuple/list of Tensors matching the golden's
   outputs in order and count (the measurer rejects a mismatched count as invalid).
2) (Correctness) max |out - <golden_expr>| < <atol>.
3) (Synchronization) `call_kernel` calls `torch.npu.synchronize()` before return.
4) (Device work) the op MUST be computed by PyPTO `@jit` kernels (Cube/Vec), so that the
   swimlane measurer records a non-empty swimlane (empty => the mutant is invalid). With the
   CANN-only option there is no swimlane to record; the rule is the same all the same.
5) (Speed) the device span — per kernel, its first-core-start to last-core-finish window,
   summed over the pipeline's kernels — is as SMALL as possible. Cube (AIC) and Vector
   (AIV) execute in parallel, so device span is NOT AIC + AIV; overlapping them and reducing per-kernel
   gaps shrinks it.

Output: function pair `(make_inputs, call_kernel)`  |  Fitness: 1e6 / device_span_us
  |  Goal: maximize fitness, i.e. minimize on-device kernel time (device span).
Recorded per mutant: device_span (the objective) plus AIC (Cube) and AIV (Vec) engine spans
as DIAGNOSTICS (they overlap and do not sum to device span). The biggest lever is usually the
Cube/GEMM device time (tiles, pass-options); fusing a cheap epilogue into a dominant kernel
overlaps Cube+Vec and hides the Vector cost under the Cube span.

CONSTRAINTS
- `make_inputs()` is FROZEN: shapes, dtypes, seeded RNG, device placement, and
  the input dict contract all define the timing harness. Editing it invalidates
  every measurement and is treated as a regression.
- Module-level `global_run_mode = pypto.RunMode.NPU` is captured by the JIT at
  import time. Do not reassign it later — already-decorated kernels won't see it.
- `torch_npu` must be imported at module top level (already done in baseline.py),
  before any tensor is allocated, so the `npu` device backend registers.
- A `@pypto.frontend.jit` kernel CANNOT call another `@pypto.frontend.jit` kernel.
  Recursion or dispatch belongs in `call_kernel` (plain Python), not in the
  compiled function.
- Each new tile-shape / decorator-option combination triggers a fresh JIT compile
  on first call. The first warm-up call compiles every sub-kernel `call_kernel`
  dispatches; the second warm-up and the measured call then run compiled.
- Dynamic axes are declared STATIC for this run: the engine turns every `pypto.DYNAMIC`
  in a mutant's kernel signature into `pypto.STATIC` before it compiles (the workload is
  frozen, so the axis has one size). Computing on a whole tensor is legal — batching the
  loop over that axis is the rewrite that pays — and the tiles of the batched matmul must
  fit the Cube buffers of the BUFFER CAPACITIES block below (route them through `cube_tile`).

## BUFFER CAPACITIES OF THIS DEVICE
<<< REPLACED, as one, by the output of one command, pasted verbatim — nothing in it is typed
by hand. The command prints PyPTO's own hardware spec for this device: the spec file PyPTO
ships beside its libraries, and the Cube (L0A, L0B, L0C, L1) and Vector (UB) capacities and
the tile alignment read from it:

    (cd "$GIGAEVO_NPU_ROOT" && "$GIGAEVO_PYTHON" -m gigaevo.npu.tile_helpers --spec)

If the command fails it names what it looked for. Do not fill the block from memory or from
a document: fix what it names, or stop and say so. >>>

## PYPTO GUIDANCE
<<< This heading line and this note are REPLACED, as one, by the full, verbatim contents of
references/pypto-guidance.md — the file begins with this very heading. It is the
single source of op-agnostic PyPTO wisdom: mutable surface, verified op API, the
known-good @pypto.frontend.jit decorator + the ONLY verified option keys, the tile
legalizer (which sizes every tile by the BUFFER CAPACITIES block above), the rule against
computing on a dynamic axis, the optimization levers (tiles, pass-options, Cube+Vec
fusion, balance/occupancy/task-count), the failure modes, the byte formulas of the hard
limits, and the invariants. Do NOT paraphrase or keep a second copy — copy the file
byte-for-byte so future edits to the guidance propagate to every generated task. >>>

RESEARCHER HINTS
<verbatim user hints string>

OUTPUT FORMAT
Implement `def entrypoint():` returning `(make_inputs, call_kernel)`:
- `make_inputs() -> dict` — FROZEN. Returns the input tensors on
  `npu:<TILE_FWK_DEVICE_ID>`, with shapes/dtypes from the spec, seeded reproducibly.
- `call_kernel(inputs: dict) -> torch.Tensor | tuple[torch.Tensor, ...]` — MUTABLE (return a
  tuple/list for a multi-output op, matching the golden). Computes the op via PyPTO
  `@jit` kernels, calls `torch.npu.synchronize()`, returns the output on the same device.
- `entrypoint` is called once per worker; the measurement protocol is:
  (1) the golden runs on-device (its results stay DIRTY in L2);
  (2) 2 unmeasured WARMUP calls run (the first compiles the kernel);
  (3) an L2 FLUSH runs — a random fp32 buffer sized 2x the device's L2 (min
      384 MB; the L2 is the `l2_size` of the platform description the CANN toolkit
      names for the device, or the operator's answer where none states it — read by
      `scripts/bootstrap_runtime.sh` and recorded in `_runtime/runtime_env.json`;
      never assumed, no host query exists) is
      filled and summed: the fill dirties every L2 line, evicting the golden's
      and the warmups' dirty lines with their write-backs paid HERE (outside
      the timed window);
  (4) ONE MEASURED call is profiled (PyPTO's profiler enabled) to read the
      device span — starting from a defined clean-cache state. No read-commits
      are needed: the flush evicts dirt regardless of what left it.
  Measured effect on the 176 MB-input apply_adam kernel, on the box this was
  measured on: 562-571 us without the flush vs 482-494 us with it, reproducible
  across that box's NPUs. Those absolute numbers are that box's: the same seed
  reads 1.55-1.6 ms on an Ascend 910B4. A box's reference is its own seed,
  measured alone — never a span quoted here (references/pypto-and-env.md §0).
  Device-wide syncs are NOT a substitute (pure ordering, no cache effect); H2D
  copies leave no measurable L2 footprint.
```

## Step 4.5 — Storage (disk backend — nothing to pick)

Storage is `storage=disk` (the framework default in this build). Each run is fully
self-contained under its Hydra output dir (`outputs/<date>/<time>/storage`), so there
is **no database to select, clear, or clobber** and no Redis. Skip straight to the
baseline verify gate.

## Step 4.7 — Verify the baseline on the NPU (HARD GATE)

Before launching, drive the seed `baseline.py` through the **real exec_runner
worker** (the exact path evolution uses) and require `is_valid=1.0`. A baseline
that doesn't compile wastes the entire run. Use the snippet in
`references/pypto-and-env.md` §3. If it fails:
- read the worker stderr, map the error via `references/pypto-and-env.md` §1
  (e.g. `pypto.gelu` absent → sigmoid approx; `IndexError: map::at` → unknown
  pass-option key; tile shape doesn't divide the dim → fix the tile;
  `F21004` … `frontend kernel is not JIT decorated` → the kernel lost its
  `@pypto.frontend.jit(...)` line: a kernel lifted from its `def` line keeps the body
  but not the decorator above it — copy that line too),
- if the worker died with the profiler crash (`CACHE_RELOC`, `references/pypto-and-env.md`
  §5.3), it is not a kernel bug: PyPTO's profiler cannot trace this kernel. Switch — the
  gate and the launch line both take the CANN-only option, and the run is the engine
  (`pypto_profile_guidance=off`) — and re-verify,
- otherwise fix the kernel / golden / tolerance, re-verify.
Do NOT launch until the baseline reports `is_valid: 1.0`, a finite fitness, AND a
non-zero `device_span_us` (with `aic_span_us + aiv_span_us > 0`). A zero device span
means the profiler captured no on-device kernel work — either the swimlane never
materialised (check that `runtime_debug_mode=1` is set before the first call and that
fd 1/2 are redirected) or the baseline accidentally computes in eager Torch. The gate
runs the whole measurement protocol — the compile inside the first call, two instrumented
warm-ups and the measured call (~16 s per instrumented call) — so a kernel with a lot of
compilation work can take minutes to pass it; that is normal.
(This also catches the case where the candidate's annotations are strings and PyPTO
mis-classifies tensor params. `compile(..., dont_inherit=True)` only stops the executor's
own future flags from being inherited — it does **not** cancel a
`from __future__ import annotations` written in the candidate file itself, which still
makes every `pypto.Tensor(...)` annotation a `str` with no `to_tensor` and fails the call
with `Non-tensor parameter 'x' must not be a torch.Tensor` (F00003). So the input op file
and the generated baseline must not carry that import; strip it during AST extraction.)

**Back-fill the baseline number.** The `<baseline_span_us>` slot in the Step-4 task
description must be the device span **measured here on the current NPU/CANN/PyPTO/measurer** —
never a guess or a value carried over from another environment. So this gate runs *before* the
task description is finalized: take the `device_span_us` it reports and write it into
`task_description.txt` (replace the `<baseline_span_us>` placeholder) before Step 5.

## Step 5 — Launch evolution

> **End-to-end runs require the user's OWN LLM account + an Ascend NPU.** The skill
> scaffolds the problem and assembles the launch command; it never bundles anyone
> else's API key. Any OpenAI-compatible endpoint works. NEVER launch
> end-to-end with someone else's key without permission — you will burn their credit.

### 5a. The LLM of the mutations — set once, reused, changed on demand

> **Why this step exists at all**: `run.py` is a HEADLESS process — it connects to the
> LLM endpoint directly over HTTPS and cannot use the credentials of whatever harness
> or IDE is running the skill. Which LLM the mutations run on is therefore a setting of
> this skill, saved once on the operator's machine: asked by the installer when the skill
> is installed, reused by every tuning run, changed only when the user asks.

**Set once.** `plugins-official/pypto-op-orchestrator/init.sh` asks, when this skill is
part of the installation, which LLM the mutations use, and the skill's own script saves
the answer (`<skill>` below is this skill's directory):

```bash
bash <skill>/scripts/configure_llm.sh                                  # asks (a terminal is needed); a saved answer is the default
bash <skill>/scripts/configure_llm.sh --set KEY=VALUE [KEY=VALUE …]   # change settings without asking
bash <skill>/scripts/configure_llm.sh --show                           # what is saved, the key masked
bash <skill>/scripts/configure_llm.sh --path                           # where it is saved
```

The settings file is `<skill>/_runtime/llm.env`, mode 600 (it holds the key): the skill's
own per-machine directory, the one the bootstrap installs the runtime into (`_runtime/` is
ignored by git). The bootstrap records the path in `runtime_env.json` as `llm_env`, which
is how the launch block finds it; `GIGAEVO_LLM_ENV=<file>` points at another file. The
five settings:

| Setting | What it is | How it reaches gigaevo |
|---|---|---|
| `OPENAI_BASE_URL` | The endpoint base URL — the one the key is valid for, as its provider documents it: a vendor's API, a routing service, a subscription endpoint or a local proxy, any of them speaking the OpenAI protocol | The skill writes it, with the key, into the runtime root's `.env` before every launch — the file `run.py` reads |
| `OPENAI_API_KEY` | The key, for the account that will be billed — operator-supplied; NEVER another account's key or the harness credentials | Same |
| `GIGAEVO_MODEL` | The model code the endpoint knows, as its own listing names it (`<model-code>`); it must answer structured requests — to a strict JSON-schema response format, or, on an endpoint that has none, with tool calls (Step 0.5a) | Launch line: `model_name=<model-code>` |
| `GIGAEVO_LLM_REASONING_EFFORT` | The reasoning effort of the mutations: `low` (default), `medium`, `high`, `max` or `minimal`. The engine takes it as saved; the profile-guided search takes `low` whatever is saved here (Step 5b) | Launch line: `llm_reasoning_effort=<effort>` |
| `GIGAEVO_MAX_TOKENS` | The completion budget, thinking + answer (default `65536`). It MUST cover both: one reasoning model at max effort produced 39252 reasoning tokens on one mutation — a 32768 cap truncates mid-thought with zero answer content — and 58.8–63.2 K on three calls of one mla_prolog_v3 run, where the saved 65536, once enforced, cut three calls of four (Step 5b, `max_tokens`) | Launch line: `max_tokens=<n>` — which reaches the endpoint as the library sends it; see Step 5b for the endpoints that do not read that name |

**Reused.** Every tuning run reads the settings and launches with them: nothing about the
LLM is asked again and nothing is guessed. The block in 5b stops — instead of launching —
when the endpoint, the key or the model is not saved.

**Changed on demand.** When the user asks for another model, endpoint, key, reasoning
effort or token budget, change the saved settings first — every later run then reuses the
change — and launch:

```bash
bash <skill>/scripts/configure_llm.sh --set 'GIGAEVO_MODEL=<model-code>'
bash <skill>/scripts/configure_llm.sh --set 'GIGAEVO_LLM_REASONING_EFFORT=high'
# an endpoint goes with the key that is valid for it: change both together
bash <skill>/scripts/configure_llm.sh --set 'OPENAI_BASE_URL=<endpoint base URL>' 'OPENAI_API_KEY=<key>'
```

A new key is best typed by the user into `configure_llm.sh` in their own terminal, where
it is not echoed; one passed in chat goes through `--set`. For **one run only**, without
saving, set the variable in front of the 5b block instead: `MODEL=<model-code>`,
`LLM_REASONING_EFFORT=<effort>`, `MAX_TOKENS=<n>` or `USER_ENDPOINT=<endpoint>` (the
endpoint the user named in this conversation). There is no one-run key.

**If nothing is saved** — the installer had no terminal, or a setting is missing — ask
the user for the five answers above (the default is `low` for the reasoning effort, unless the user says otherwise), save them
with `--set`, or ask the user to run the script in a terminal; only then launch.

**Where NOT to look.** The saved file is the only place the LLM settings come from. Do
not search for credentials anywhere else — not in the harness configuration, not in other
users' files, shell history or agent settings — and never reuse anyone else's key.

**Network and device** — per box; not part of the saved LLM settings:

| Requirement | Why | How to set |
|---|---|---|
| **Region / proxy** (only when the endpoint is region-blocked) | some endpoints refuse some model families from this class of box (403 "not available in your region"); others are reachable directly | export **both** upper- and lower-case proxy vars (an empty lowercase `https_proxy` silently overrides the uppercase one): `export http_proxy=<PROXY_URL> https_proxy=<PROXY_URL> HTTP_PROXY=<PROXY_URL> HTTPS_PROXY=<PROXY_URL> no_proxy=localhost,127.0.0.1,::1 NO_PROXY=localhost,127.0.0.1,::1` |
| **`TILE_FWK_DEVICE_ID=<N>`** | selects which Ascend NPU to bind (0..7 typical) | Already exported by preflight 0a — **reuse that value, do not re-pick one here.** The stock-example check, the baseline verify gate and the launch must all see the same chip, or the baseline and the run are not comparable. |

Verify the saved model code returns 200 through that network before launching:
`bash <skill>/scripts/probe_llm.sh reach` (Step 0.5a; by hand, `references/pypto-and-env.md` §0c,
with the key and the URL read from the saved settings).

### 5b. Say which LLM will run — then launch

**One launcher for both modes.** `run.py` takes the same arguments either way and, with
`pypto_profile_guidance=on` (the default), runs the profile-guided search instead of the engine.
After scaffolding and baseline verification, run the LLM block below (both modes use it),
then follow the launch, resume, and report procedure in
[Profile-guided evolution](references/profile-guidance.md); for `pypto_profile_guidance=off`
(ordinary evolution without captures), continue with the engine launch below.

**Parallel versus sequential.** Without profile guidance, optimization can be parallel: the
engine keeps up to `max_in_flight=8` mutants in flight, each an independent LLM edit of a
parent, and only the NPU measurement is serialized (`max_concurrent_dags=1`). Profile
guidance requires sequential kernel optimization: the next kernel is based on an analysis of
the current kernel's traces — and, maybe, of previous kernels' traces — so no candidate can
start before the previous one is measured. Both modes score with the same measurer, the one
`pipeline=pypto_tune` configures (the swimlane measurer by default: unmeasured warm-ups, an
L2 flush, one measured call), so their device spans are comparable with the baseline gate and
with each other.

**Say it loudly.** Before anything starts, tell the user in chat which LLM this run
will use: the model and its reasoning effort, plus the completion budget, the endpoint
and which key (masked). The block below prints that from the very variables the launch
line is built from — and from the saved settings file — so what you announce is what
runs. Repeat its `LLM FOR THIS RUN` block in chat — the model and the effort must never
be something the user has to dig out of a log.

**The LLM block — run it first in both modes.** It reads the saved settings, puts the key
and the URL where `run.py` reads them, builds `llm_args` and prints the announcement.
Run it and the launch of your mode (the engine block below, or the block of
[Profile-guided evolution](references/profile-guidance.md)) in the same shell call: the
launch uses what it defines.

```bash
# Run from the runtime root the bootstrap installed (prerequisites): run.py and the
# problems/ dir you scaffolded are resolved RELATIVE to it (Hydra: problem.dir =
# ${hydra:runtime.cwd}/problems/${problem.name}). cd there first, or all paths break.
# Resolve the repo root and FAIL LOUDLY if it is unset or wrong. `cd ""` exits 0 and
# leaves you in the current directory, so an unset value does not error — it silently
# runs Hydra from the wrong cwd, which is the breakage the note above describes.
GIGAEVO_NPU_ROOT="${GIGAEVO_NPU_ROOT:?set this to the runtime installed by scripts/bootstrap_runtime.sh (gigaevo_root in its _runtime/runtime_env.json)}"
[ -f "$GIGAEVO_NPU_ROOT/run.py" ] || { echo "FATAL: no run.py under GIGAEVO_NPU_ROOT=$GIGAEVO_NPU_ROOT"; exit 1; }
cd "$GIGAEVO_NPU_ROOT"

# Set these explicitly (do NOT leave them unbound — an empty $NAME/$MAX_MUTANTS
# expands to an empty Hydra override and the run mis-parses):
NAME='<generated-problem-name>'          # the problems/<NAME> you scaffolded
MAX_MUTANTS='<from the max_mutants arg>' # default 20
LOGFILE=run_$(date +%s).log            # THIS run's own log (Step 6 reads it — avoids ls -t races)

# --- the LLM: the settings saved once (Step 5a), in <skill>/_runtime (the bootstrap recorded
# the path as llm_env in its runtime_env.json). Read as data, never with `source`. ---
LLM_ENV="${GIGAEVO_LLM_ENV:-$(sed -n 's/^ *"llm_env": *"\(.*\)",\{0,1\}$/\1/p' "$GIGAEVO_NPU_ROOT/_runtime/runtime_env.json" 2>/dev/null || true)}"
[ -n "$LLM_ENV" ] || { echo "FATAL: $GIGAEVO_NPU_ROOT/_runtime/runtime_env.json does not say where the LLM settings are (no llm_env) — re-run scripts/bootstrap_runtime.sh"; exit 1; }
saved() { { sed -n "s/^$1=//p" "$LLM_ENV" 2>/dev/null || true; } | tail -1 | tr -d "\"'\r"; }
SAVED_KEY="$(saved OPENAI_API_KEY)"
SAVED_URL="$(saved OPENAI_BASE_URL)"
SAVED_MODEL="$(saved GIGAEVO_MODEL)"
SAVED_EFFORT="$(saved GIGAEVO_LLM_REASONING_EFFORT)"
SAVED_TOKENS="$(saved GIGAEVO_MAX_TOKENS)"
if [ -z "$SAVED_KEY" ] || [ -z "$SAVED_URL" ] || [ -z "$SAVED_MODEL" ]; then
    cat <<ADVICE
No usable LLM settings for this skill's mutations: $LLM_ENV
(the endpoint base URL, the API key and the model code must all be saved there).
Ask the user for them (Step 5a) and save them once; every later run reuses them:

    bash <skill>/scripts/configure_llm.sh                     # asks, on a terminal
    bash <skill>/scripts/configure_llm.sh --set OPENAI_BASE_URL=<endpoint> OPENAI_API_KEY=<key> GIGAEVO_MODEL=<model-code>

Do not look for credentials anywhere else and never use another account's key.
ADVICE
    exit 1
fi
# The operator's word in THIS conversation, for this run only (Step 5a); unset = the default.
MODEL="${MODEL:-$SAVED_MODEL}"
MAX_TOKENS="${MAX_TOKENS:-${SAVED_TOKENS:-65536}}"
USER_ENDPOINT="${USER_ENDPOINT:-}"   # only the endpoint the user named in chat. Never pass it empty.
MAX_IN_FLIGHT="${MAX_IN_FLIGHT:-8}"   # engine only: the fan-out on the endpoint: the probe's number (Step 0.5a).
case "$MAX_IN_FLIGHT" in ""|*[!0-9]*|0) echo "FATAL: MAX_IN_FLIGHT must be a positive integer (the fan-out Step 0.5a found the key serves); got '$MAX_IN_FLIGHT'"; exit 1 ;; esac
MODE="engine, pypto_profile_guidance=off"  # profile-guided runs: "profile-guided search (sequential)"
# The default reasoning effort is `low`, in both modes: at a high effort a call takes minutes
# (measured at `max`: 353-1174 s for one mutation call, at about 65 tokens/s) and at `low`
# about one (a median 56 s for a whole program). The profile-guided search takes `low`
# whatever is saved — at a high effort it is slow (measured at `max` on one endpoint: about
# 100 s per inspection tool call, 18 min for a slot's inspection, then two idea requests of
# 446 s and 150 s, both rejected). The engine takes the saved effort (`low` unless another
# was saved).
case "$MODE" in
    profile-guided*) DEFAULT_EFFORT=low ;;
    *) DEFAULT_EFFORT="${SAVED_EFFORT:-low}" ;;
esac
LLM_REASONING_EFFORT="${LLM_REASONING_EFFORT:-$DEFAULT_EFFORT}"
llm_args=(llm=api "model_name=$MODEL" "llm_reasoning_effort=$LLM_REASONING_EFFORT" "max_tokens=$MAX_TOKENS")
[ -n "$USER_ENDPOINT" ] && llm_args+=("llm_base_url=$USER_ENDPOINT")
# How the shape of an answer is asked for. The llm=api preset asks for a strict JSON-schema
# response format, which the endpoint enforces. An endpoint that has none fails the probe's
# section 3 before a launch (Step 0.5a); its word is the forced tool call — which at the low
# effort drops some answers (measured: 7 of 41 lineage, 2 of 42 insights in one run).
ANSWER_FORMAT="${LLM_STRUCTURED_OUTPUT_METHOD:-json_schema}"
case "$ANSWER_FORMAT" in
    json_schema) ;;
    function_calling|json_mode|auto) llm_args+=("llm.structured_output_method=$ANSWER_FORMAT") ;;
    *) echo "FATAL: LLM_STRUCTURED_OUTPUT_METHOD must be json_schema, function_calling, json_mode or auto; got '$ANSWER_FORMAT'"; exit 1 ;;
esac

# run.py reads the key and the URL from this directory's .env (python-dotenv). The saved
# pair is what the file must hold: put it on top, alone of its kind, every other line
# kept, readable by its owner only. A symlinked .env keeps its target: the target is what
# is rewritten. (An exported OPENAI_* variable would win over the file — the launch lines
# remove both.)
ENV_FILE="$(readlink -f .env 2>/dev/null || echo "$PWD/.env")"
[ ! -d "$ENV_FILE" ] || { echo "FATAL: $ENV_FILE is a directory — run.py reads the key and the URL from that file"; exit 1; }
( umask 077
  rm -f "$ENV_FILE.gigaevo-new"
  { printf 'OPENAI_API_KEY=%s\nOPENAI_BASE_URL=%s\n' "$SAVED_KEY" "$SAVED_URL"
    grep -vE '^[[:space:]]*(export[[:space:]]+)?OPENAI_(API_KEY|BASE_URL)[[:space:]]*=' .env 2>/dev/null || true
  } > "$ENV_FILE.gigaevo-new" && mv -f "$ENV_FILE.gigaevo-new" "$ENV_FILE" ) \
    || { echo "FATAL: cannot write $ENV_FILE — run.py reads the key and the URL from it"; exit 1; }

# Loud on purpose. Repeat this block in chat before launching.
[ "${#SAVED_KEY}" -ge 12 ] && KEY_SHOWN="${SAVED_KEY:0:5}…${SAVED_KEY: -3}" || KEY_SHOWN="****"
if [ -n "$USER_ENDPOINT" ]; then ENDPOINT="$USER_ENDPOINT  (named in chat: this run only; saved: $SAVED_URL)"
else ENDPOINT="$SAVED_URL"; fi
cat <<LLM
################################################################################
 LLM FOR THIS RUN
   Model            : $MODEL
   Reasoning effort : $LLM_REASONING_EFFORT   (the default of this mode: $DEFAULT_EFFORT)
   Max tokens       : $MAX_TOKENS
   Answer format    : $ANSWER_FORMAT   (how the shape of an answer is asked for; json_schema = a strict JSON-schema response format, the preset's default)
   Endpoint         : $ENDPOINT
   Key              : $KEY_SHOWN  (masked; the account that will be billed)
   Mode             : $MODE
   Fan-out          : $MAX_IN_FLIGHT   (the engine's mutants in flight: up to $((MAX_IN_FLIGHT + 2)) requests on the endpoint at once — Step 0.5a; the profile-guided search is sequential)
   Saved for later runs : $SAVED_MODEL / ${SAVED_EFFORT:-low} / ${SAVED_TOKENS:-65536}   (the engine's default is the saved effort: low unless another was saved)
   Settings file    : $LLM_ENV
################################################################################
LLM
# Above the default only because it was saved for the engine or the operator asked for it in
# this conversation: a call then takes minutes (Step 0.5a). `low` alone draws no note on the effort.
case "$LLM_REASONING_EFFORT" in
    low) ;;
    *) echo "NOTE: reasoning effort '$LLM_REASONING_EFFORT' is not the default (low) — it is what was saved, or the operator's word for this run. high and max take minutes per call (Step 0.5a); medium and minimal are not tuning tiers" ;;
esac
# The engine at that default: say what it cost, measured (Step 0.5a). The search draws no such line.
case "$MODE:$LLM_REASONING_EFFORT" in
    engine*:low) echo "CAUTION: the engine at its default effort (low). Measured: on apply_adam low reached 1.32x where max reached 3.26x (four mutants each); on mla_prolog_v3 low reached 5.93x with the static-shape option and the legalizer's Cube budgets on (7 of 23 valid), where the max run, made before them, reached 1.85x (4 of 15). The two efforts have not been compared with both changes on. For a run whose result matters more than its time: LLM_REASONING_EFFORT=high or max in front of this block" ;;
esac
```

**The engine launch.** For the default, the profile-guided search, do not run this
block: run the one in [Profile-guided evolution](references/profile-guidance.md) instead.

```bash
[ "${#llm_args[@]}" -gt 0 ] || { echo "run the LLM block of Step 5b first (same shell): it writes .env and defines NAME, MAX_MUTANTS and llm_args"; exit 1; }
# `env -u` removes any OPENAI_API_KEY / OPENAI_BASE_URL exported in this shell: they would
# win over the .env just written, and another account would be billed.
env -u OPENAI_API_KEY -u OPENAI_BASE_URL \
    TILE_FWK_DEVICE_ID="$TILE_FWK_DEVICE_ID" \
    GIGAEVO_RECYCLE_WORKER_PER_TASK=1 \
    "$GIGAEVO_PYTHON" run.py \
    problem.name=$NAME \
    pipeline=pypto_tune \
    pypto_profile_guidance=off \
    memory=none \
    "${llm_args[@]}" \
    pypto_atol='<atol>' pypto_rtol='<rtol>' \
    max_mutants=$MAX_MUTANTS \
    max_in_flight=$MAX_IN_FLIGHT \
    max_concurrent_dags=1 \
    num_parents=1 \
    stage_timeout=1800 request_timeout=1200 \
    > "$LOGFILE" 2>&1 &
RUN_PID=$!
echo "launched run.py  PID=$RUN_PID  LOG=$LOGFILE"
```

The `… > "$LOGFILE" 2>&1 &` backgrounds the run so Step 6 can monitor it; `$RUN_PID` and
`$LOGFILE` carry into Step 6. (Do not run it in the foreground — Step 6's PID/log capture depends
on the background launch.)

> **Running under an agent or any session-based shell? `&` and even `nohup` are not
> enough — use `setsid`.** A backgrounded run stays in the launching shell's session and
> dies with it: `run.py` receives a termination signal the instant the spawning session
> ends, which lands to the second and is easy to misread as a crash. Full session
> detachment is the fix:
>
> ```bash
> setsid env -u OPENAI_API_KEY -u OPENAI_BASE_URL TILE_FWK_DEVICE_ID="$TILE_FWK_DEVICE_ID" \
>     $GIGAEVO_PYTHON run.py problem.name=$NAME pipeline=pypto_tune pypto_profile_guidance=off … \
>     > "$LOGFILE" 2>&1 < /dev/null &
> RUN_PID=$!
> ```
>
> Interactive terminal use does not need this. Orchestrated use always does. The detached
> line is the engine block's own launch line with every argument kept — `setsid` goes in
> front, `< /dev/null` at the end — so nothing the block passes is dropped by the rewrite
> (`GIGAEVO_RECYCLE_WORKER_PER_TASK=1` included). The profile-guided block of
> [Profile-guided evolution](references/profile-guidance.md) is already in this form.

> **One source of truth for every override.** A CLI override beats the YAML file, so
> editing `config/pipeline/pypto_tune.yaml` after launching with the same key on the
> command line changes nothing, and the debugging goes looking for phantom causes.
> Before concluding a config edit "did not work", check the override chain: CLI beats
> `pypto_tune.yaml` beats `custom.yaml`. Echo the resolved value from the run's own
> config dump rather than trusting the file you edited.

- `pipeline=pypto_tune` — engages the shared device-span measurer as `worker_side_eval` (a `gigaevo.npu.pypto_devspan.PyptoDevspanMeasurer` bound to the problem's `golden.build_golden`; see `config/pipeline/pypto_tune.yaml`), layered on the declarative `pipeline=custom` DAG. The compiled-kernel `PyCapsule` is measured inside the exec_runner worker (it cannot cross IPC).
- `pypto_profile_guidance=off` — **required for the engine.** The pipeline's default is `on`, which makes `run.py` run the profile-guided search ([references/profile-guidance.md](references/profile-guidance.md)) instead of this engine; without this override the launch below is that search.
- `memory=none` — **required.** `pypto_tune` extends the declarative `custom` DAG, which does not read external memory cards; the framework default `memory=v2` trips a pipeline/memory compat check and aborts the run.
- `llm_args` (`llm=api model_name=… llm_reasoning_effort=… max_tokens=…`) — the generic OpenAI-protocol preset: any endpoint, with the model and the completion budget taken from the settings saved once at installation (Step 5a), and the reasoning effort each mode takes by default — `low`: the saved one for the engine, and the profile-guided search's whatever is saved — or the operator's word for this run. The key and its URL reach gigaevo through the runtime root's `.env`, which the LLM block writes from the same saved settings. `llm_base_url=<endpoint>` is in `llm_args` only when the user gave the endpoint in the conversation, for this run; otherwise it is left out and the saved URL is used. This skill does not mandate or endorse any particular model.
- `max_tokens=<n>` — **the budget may not reach the endpoint; where it does, it bounds the
  reasoning too.** The runtime's library puts it on the wire as `max_completion_tokens`, and an
  endpoint that reads only `max_tokens` ignores it. Measured on the first-party endpoint through
  that very library: asked for 16 tokens, 112 were made; asked for 400 on a prompt that goes on,
  9,584 were made, in 89 s. Uncapped there, a generation ends where the model ends it: eight
  mutation calls at `max` on two kernels reasoned for 19–48 K tokens and stopped, the largest
  completion 53 K against a saved 65536; launched without the override, the first two calls of a
  third mla_prolog_v3 run reasoned for 47.8 K and 67.3 K and stopped as well (52.9 K and 72.6 K
  tokens in all, the longer in 1174 s). What bounds it then is `request_timeout` — at the 66
  tokens/s measured there, 1200 s is about 79 K tokens; that run took 1800 for headroom. The
  probe says whether this endpoint enforces the budget (Step 0.5a, section 1). To enforce it
  there, one more override carries the same number under the name that endpoint reads —
  measured on that endpoint: 16 asked, 16 made:

  ```bash
  llm_args+=('+llm.models.0.extra_body.max_tokens=<n>')   # <n>: MAX_TOKENS, the same number
  ```

  The cap cuts whatever passes it, reasoning included. On a second mla_prolog_v3 run, launched
  with it at the saved 65536, the mutation calls reasoned for 58.8–63.2 K tokens and past the cap
  in two more: four calls gave one program (58.8 K reasoning, 63.9 K in all) and three cut at
  65,536 — two in mid-reasoning, one after its reasoning, with the answer cut — each after 16–17
  min, each asked again by the engine. So add the override only where a hard bound on the cost is
  wanted, and size the budget for the effort. A cut call reads `Structured output parse failed:
  raw response had no parsable schema` in the log, with `tokens_out` equal to the budget: raise
  the budget, or drop the override. An endpoint of the other kind refuses the older name
  (`Unsupported parameter: 'max_tokens' … Use 'max_completion_tokens' instead`), which would fail
  every call of the run: add the override only where the probe said the budget is ignored.
- `env -u OPENAI_API_KEY -u OPENAI_BASE_URL` — **keeps the announced key the one that runs.** `run.py` loads the `.env` without overriding what is already exported, so a key or a URL exported in this shell (another account's, or the harness's own) would silently win over the saved pair. Keep it on every `run.py` launch line, in both modes.
- `pypto_atol=<atol>` — correctness tolerance for the golden check (default `1e-2`; loosen per op, e.g. `5e-2` for a bf16 fused op).
- `pypto_rtol=<rtol>` — **pass this too when the op declares an rtol.** The paired gate is `|actual − expected| ≤ atol + rtol·|expected|`; `pypto_rtol` defaults to `0.0`, so omitting it silently degrades the check to abs-only and the reported rtol won't match what actually ran.
- `'+dag_blueprint.nodes.CallProgramFunction.worker_side_eval.pypto_warmup_iters=<N>'` (optional) — the unmeasured warm-up calls before the L2 flush and the one measured call, for both measurers. `pypto_warmup_iters` is a single variable: the measurers' own shared argument, default 2 and never below 1 (the first call compiles the kernel), with no second name or second copy of the default (hence the `+`, which adds the key). Leave it at the default unless the operator asks otherwise; record it in the report if changed.
- `'+dag_blueprint.nodes.CallProgramFunction.worker_side_eval.pypto_readonly_input_keys=[x,w]'` (optional) — the engine's form of the problem's read-only inputs (`READONLY_INPUT_KEYS` in `golden.py`, Step 4): the key names, unquoted, comma-separated, no spaces; the `+` adds the key. The profile-guided search reads them from `golden.py` itself and needs no such argument.
- `pypto_measurer_target=gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer` (non-default) — **the CANN-only option**: the measurer becomes `torch_npu.profiler` and debug mode is never enabled. It is the fallback, not a choice: put it on the launch line only when the baseline gate failed on this kernel with the swimlane measurer (Step 4.7: `CACHE_RELOC`, or an empty swimlane) — never for a kernel that gate passed, and never on a profile-guided run, which needs the swimlane. One measurer per run, so its numbers are never compared with swimlane ones, and the baseline gate must be switched to it too (`references/pypto-and-env.md` §3). Record the measurer in the report.
- `stage_timeout=1800 request_timeout=1200` — **bounds evaluation, NOT the mutation-generation loop.** On a persistently failing endpoint the producer will retry the *same* mutant indefinitely — 40+ minutes of zero progress until killed by hand — because no per-mutant attempt cap applies here. Unattended runs must therefore be watched for a flat mutant count (Step 6a) and killed, not merely trusted to time out. The same `stage_timeout` bounds **both** the LLM stages and the NPU compile, so it must cover the slowest of the two. **It bounds a mutant's compile, and a rewrite can multiply that.** Measured on mla_prolog_v3: the seed's first call — compile and run — took 26 s by hand, and the engine's first three mutants, each with the dynamic token dimension pinned static and the loop gone, ran past the 900 s the launch line carried at the time (Step 6a, signal D) — three times running, and after 80 minutes the run had the seed and nothing else. Each of the three, timed by hand on a free device, took 1132–1137 s for that first call — forty-three times the seed's — in one `bisheng` process that grows past a gigabyte. Hence 1800: relaunched at 3600, the first such mutant was measured, its stage taking 1135.6 s, which 1800 covers with about eleven minutes to spare. In a later run at the `low` effort, with the static-shape option on, one mutant's program stage took 1643 s and one more was cut at the 1800 s, still compiling — the margin is thin. It covers the LLM side as well: a call at the default `low` effort takes about a minute (a median 56 s, 126 s at most over 64 calls), and one at `max` measured 305–1174 s on one endpoint — the slowest 26 s inside `request_timeout=1200`, which stays. Size the number for the kernel's mutants, not for its seed: a seed that takes tens of seconds to compile deserves more than 900 for an engine run, and mutants that compile for longer than 1800 s more still (time one by hand, Step 6a). On a fast box with a fast model you may lower it to `stage_timeout=300` (see the next bullet), never with `max` or `high` effort on a reasoning model; pick **one** value — do not mix.
- `GIGAEVO_RECYCLE_WORKER_PER_TASK=1` — **run each mutant in a fresh worker.** A pooled worker that compiles many kernels accumulates corrupt pypto C++ runtime state and marks VALID mutants invalid (~90% false-invalid on FAST-compiling kernels; ~26-35% on slow ones). Costs one worker respawn per mutant — cheap next to an NPU compile. Documented in the repo README "Global environment variables".
- `stage_timeout=300` (fast-box alternative to the 1800 above) — SIGKILL a pathological mutant compile after 5 min instead of letting it hang for the full DAG timeout (default 3600s → 1 h stalls). Only safe when your LLM stage returns well under 300s and the kernel's mutants compile in a fraction of that.
- `max_concurrent_dags=1` — **serial NPU evaluation**: each kernel profiles in isolation so device-span timing is clean. Do NOT raise this for tuning runs.
- `max_in_flight=$MAX_IN_FLIGHT` — up to that many mutants in the (LLM-side) pipeline at once (`8` unless the operator set `MAX_IN_FLIGHT` in front of the LLM block); only one profiles on-device at a time because of `max_concurrent_dags=1`. **What the probe of Step 0.5a measured decides the number.** Against a key that serves fewer requests at once than the fan-out, the run is refused calls (429) or stalls until every call times out; the probe's `MAX_IN_FLIGHT` is what goes there — `1` for a key that serves one or two at a time, where single-flight restores throughput (the engine's three remaining requests then queue: Step 0.5a).
- `llm_max_concurrent` — **not passed, on purpose.** It caps the calls inside the LLM stage, and a caller above the cap waits for a slot inside the stage's `stage_timeout` (1800 s here): at a high reasoning effort that wait alone can time the stage out. Lower `max_in_flight` instead.
- `num_parents=1` — single-parent mutation, no crossover; faster convergence on local performance gradients.
- `structured_output_method` — **not passed**: the `llm=api` preset sets `json_schema`, a strict JSON-schema response format that the endpoint enforces (Step 0.5a, the shape of an answer). The forced tool call of a stock preset (`function_calling`) loses answers at the low effort, and some deployments behind a router refuse it (Step 0.5a, the provider pin). An endpoint that has no JSON-schema response format takes the operator's word instead: `LLM_STRUCTURED_OUTPUT_METHOD=function_calling` in front of the LLM block, which puts `llm.structured_output_method=function_calling` on the launch line. `auto` is not used (Step 0.5a).
- `pypto_static_shapes` — **not passed; on by default.** The engine's mutation operator declares every dynamic axis of a mutant's kernel signature static: in the parameter list of each `@pypto.frontend.jit` kernel of a child, `pypto.DYNAMIC` becomes `pypto.STATIC`, before the child is compiled (`gigaevo/npu/static_shapes.py`). A model at the low effort removes the kernel's loop over a dynamic axis and batches the computation, but leaves the signature alone, and the compiler refuses a compute op on a dynamic axis — measured on one kernel (mla_prolog_v3): 29 such mutants in three engine runs at the low effort and none compiled, while that kernel's profile-guided champion made the same rewrite with the axis static. The seed is never touched. `false` on the launch line gives the compiler the model's code as it wrote it (and the last bullet of the task text's CONSTRAINTS is then dropped: the `task_description.txt` template). Static is necessary, not sufficient: five of those mutants, compiled again with the signature made static, were all rejected — two on the Cube L0B, one on the UB, two on a vector tile whose rank did not match its input — which is what the guidance's byte-counting rule and its Cube L0B budget are for. A kernel made static answers the shapes of this one workload: the report says so (Step 6b, check 3). It is a knob of the engine; the profile-guided search writes each rewrite whole, signature included. Measured with it and the legalizer's Cube budgets on, in one low-effort engine run on that kernel: 23 mutants reached the device, 8 compiled and ran, 7 were valid, the best 270.3 µs against the seed's 1603.8 in-run (5.93×) — against not one valid of 73 mutants in three low-effort runs before.
- Storage is `storage=disk` by default — results land in the run's own `outputs/<date>/<time>/` dir; nothing else to pass.
- `max_mutants=$MAX_MUTANTS` — from the `max_mutants=N` arg (default 20; the reported runs used 50).

**Not usable with this scaffold at the pinned runtime.** `mutation=composite` resolves
`measure_path: ${problem.dir}/_measure.py`, and this skill deliberately ships no
`_measure.py` (the measurement lives in the shared measurer), so the validator raises
`FileNotFoundError` on the first candidate. Treat the paragraph below as unsupported until
`composite.yaml` can take the shared measurer; do not pass it on a launch built by this
skill.

<del>**Optional — hybrid LLM + Optuna knob-search.** Add `mutation=composite` to co-evolve the LLM
code-rewrite operator with a sequential on-device Optuna knob-tuner (`config/mutation/composite.yaml`,
3 LLM : 1 Optuna). Off by default.</del>

## Step 6 — Monitor + report

This step's `run.py` handling applies to `pypto_profile_guidance=off`. A profile-guided run (the
default) is launched by the same `run.py`, but has no engine trajectory to poll: monitor and
report it as described in [Profile-guided evolution](references/profile-guidance.md), then
present its outcome with the 6b report block (run dir = the search's Hydra output dir,
mutants = completed candidate slots, baseline and best spans from the fitness records with
the paired `recheck.json` medians stated separately).

`run.py` was backgrounded in Step 5b, so `$RUN_PID` and `$LOGFILE` are already set. Resolve the
Hydra run dir from **this run's own** log (run.py prints `Output dir: <path>` at startup) — do NOT
use `ls -t`, which can bind to a different concurrent run:

```bash
# wait for run.py to emit its Output dir line into $LOGFILE
for _ in $(seq 1 30); do grep -q 'Output dir:' "$LOGFILE" && break; sleep 1; done
# The line reads "Output dir: <dir> | Log: <log>": cut at " | Log:", or the path is not a directory.
# (The pipe is written as `[|]`: in a basic regex `\|` is GNU sed's alternation, not a literal.)
RUN_DIR=$(grep -m1 -oE 'Output dir: .*' "$LOGFILE" | sed 's/^Output dir: //; s/ *[|] *Log: .*//')
# Fail here rather than polling an empty path for the rest of the run: if the line never
# appeared the run died during startup, and every later `gigaevo -r ""` quietly exits 0.
[ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ] || {
    echo "FATAL: no existing run directory on the 'Output dir:' line of $LOGFILE — run.py failed at startup (or prints the line in another shape). Last log lines:"
    tail -30 "$LOGFILE"; exit 1
}
LOG_FILE=$(ls "$RUN_DIR"/evolution_*.log 2>/dev/null | head -1)   # disk-backend run handle for `gigaevo -r`
[ -n "$LOG_FILE" ] || { echo "FATAL: no evolution_*.log under $RUN_DIR"; exit 1; }
echo "PID=$RUN_PID  RUN_DIR=$RUN_DIR  LOG=$LOG_FILE"
```

### 6a. Periodic polling (until the run exits)

Three cheap signals — combine them — repeat every ~60 s for the lifetime of the
run. **`gigaevo status` needs Redis; on the disk backend use `top` / `trajectory`
(which DO take the run's output DIR via `-r`) plus the log for progress:**

```bash
# A) Best-so-far champion from the disk store (read-only)
gigaevo -r "$RUN_DIR" top -n 3

# B) Latest ETA/progress beacon from the log (one-shot tail, no follow)
tac "$LOG_FILE" | grep -m 1 '\[eta\]'

# C) Is the run still alive?
kill -0 "$RUN_PID" 2>/dev/null && echo ALIVE || echo ENDED   # bound to THIS run, not a name match

# D) Measurements that ran out of the stage's time (engine runs)
grep -c 'TIMED OUT after' "$LOG_FILE"

# E) LLM calls that came back with nothing (engine runs)
grep -c '"ok": false' "$LOG_FILE"
```

Sample of what to expect:

```
$ gigaevo -r outputs/2026-05-27/18-30-11 top -n 1
[ { "Rank": 1, "ID": "1b190a12-1d4", "Gen": 1, "Fitness": 23084.12, "State": "done" } ]
#   fitness = 1e6 / device_span_us  ->  23084.12  ==  43.32 us device span

$ tac "$LOG_FILE" | grep -m 1 '\[eta\]'
[eta] elapsed=0:41:00 | mutants=7/50 (0.2/min) | remaining=43 | ETA=... (bound: MaxMutantsStopper)
```

Healthy run signals:
- `mutants=X/50` climbs each poll (slow on a slow box + reasoning LLM — minutes per mutant).
- An `[eta]` line is absent for a reason, not a stall: the ticker speaks only once its
  ten-minute throughput window has filled, or three mutants were produced inside it. A run
  shorter than that, or one still inside its first ten minutes, has none — judge those by
  `top` and the stage lines of the log.
- top-1 `Fitness` climbs or holds — never sentinel (`0.0`).
- Invalid mutants are normal (compile errors: `RenderedParserError`, bad tiles); a jump to
  ~all-invalid on a FAST kernel usually means you forgot `GIGAEVO_RECYCLE_WORKER_PER_TASK=1`.
- The same PID stays ALIVE; if it disappears the run ended (or the engine restarted).
- **Signal (D) stays at 0.** A mutant whose measurement runs out of the stage's time is measured
  as nothing, and the LLM calls that made it — and then analysed it — are spent all the same.
  Measured on mla_prolog_v3 at the `max` effort: the seed compiled and measured in 47 s, and the
  engine's first three mutants, each with the dynamic token dimension pinned static and the loop
  gone, each ran past the 900 s the launch line carried then — three times running; after 80 minutes the run
  had the seed and nothing else. When every mutant times out, stop the run (`kill -INT $RUN_PID`),
  find how long such a mutant takes: its program is the worker's `user_code_<pid>.py` under the
  exec-runner directory of the box (`/tmp/gigaevo_exec_runner/` here) — run it by hand on a free
  device and time its first call (here: 26 s for the seed, 1132–1137 s for each of the three mutants). Then launch again with a `stage_timeout` that covers it, if the
  op's owner wants a kernel of that kind at all (Step 6b, check 3: those mutants answer one shape
  only). Relaunched at 3600, the first such mutant was measured — the stage took 1135.6 s — and
  read 732.40 µs against the seed's 1600.14.
- **Signal (E) stays near 0, and never sits at the budget.** A call that returns no answer is
  made again for the same mutant; an occasional one is the endpoint's. When each carries
  `tokens_out` equal to the budget in its `[LLM_CALL]` line, the budget is cutting the reasoning
  (Step 5b, `max_tokens`; references/pypto-and-env.md §5.12) — measured on mla_prolog_v3 with
  the budget enforced at 65536: three of the first four mutation calls, 16–17 min each.

Stop polling when signal (C) reports `ENDED` (or `wait $RUN_PID` returns). Do NOT `kill`
the process — a clean natural exit runs the finalize hooks that emit the plots in Step 6b.

### 6b. Final report (run finished)

> **Before reporting ANY speedup, run these two checks — a "best" program is not
> automatically an improvement.**
>
> 1. **Diff the champion against its parent.** Comment-only and whitespace-only mutants
>    carry a zero functional diff yet land in the MAP-Elites archive with a slightly
>    better number, and in two observed runs *every* top program was a comment-only
>    edit. The archive will happily report phantom progress. If the functional diff is
>    empty, the champion is a re-measurement of its parent — report it as such.
> 2. **Establish this run's same-code noise band.** Re-measure the unchanged seed a few
>    times and take the spread (±0.4% is typical here). Any "improvement" inside that
>    band is not signal, no matter what the leaderboard orders. State the band next to
>    the speedup in the report.
>
> Report the functional diff line count alongside the speedup, so a reader can tell a
> real rewrite from a re-measurement.
>
> 3. **Read what the rewrite did to the kernel's contract.** A measured span says nothing
>    about what a mutant gave up for it. In one engine run the first mutant took 65.8% off
>    the span by pinning every `pypto.DYNAMIC` tensor dimension to the benchmark's shape,
>    deleting the tail guards, unrolling the inner loop and enlarging the vector tile:
>    valid, exact, and a kernel that now answers that one shape only. Report the
>    substance of the functional diff with the number — static shapes, dropped guards, a
>    precision change, a changed tile — and leave it to the op's owner to say whether the
>    contract allows it.
>
> 4. **See whether the rewrite reached outside the kernel.** The measured number belongs to
>    the whole program, and a mutant may change more than the kernel's body: the tile sizes
>    it reads from module level, the scalars the op's wrapper computes, the kernel's own
>    signature. In the run above, a later mutant folded the bias correction into three
>    host-side scalars and took the kernel from 19 vector operations to 16 — a different
>    argument list for the kernel. The kernel's text alone does not carry its number:
>    report the functional diff against the seed whole — module level and the host code the
>    seed lifted from the op's wrapper included — not the kernel's part of it only.

```
Extracted spec
  Source file  : <op.py>
  Kernel       : <kernel>     (selector: <explicit|sole|extracted>)
  Op class     : <op_class>
  Shape        : <from hints>
  Golden       : <synthesized or hint>
  Tolerances   : atol=<a> rtol=<r>     (extracted|defaulted)
  Device       : npu:<id>
  run_mode     : pypto.RunMode.NPU
  Hints        : "<verbatim>"

Run
  Problem dir  : problems/<NAME>
  Run dir      : outputs/<DATE>/<TIME>/   (disk backend)
  Mutants      : <N> created, <M> measured   (they differ when the stop dropped mutants still in the pipeline — pypto-and-env.md §5.11; `top` lists the measured ones)
  LLM          : <model-slug> at <endpoint>, reasoning effort <effort>, max_tokens <budget>[, answer format <method> when LLM_STRUCTURED_OUTPUT_METHOD named one other than the preset's json_schema][, provider pin <provider>]
  LLM probe    : <what the probe of Step 0.5a found before the launch: the key served <n> requests at once; <k> of 3 mutation requests
                 returned a program that parses; whether the endpoint enforces the completion budget as the launch line
                 sends it, and the override added when it does not (Step 5b, `max_tokens`)>[; engine: MAX_IN_FLIGHT=<n>]
  Mode         : profile-guided search (sequential) | engine (pypto_profile_guidance=off)
  Measurer     : PyPTO swimlane (default) | CANN torch_npu.profiler   (warmups: <N>)
  Baseline     : <span_us> us device span   (fitness <f>)
  Best evolved : <span_us> us device span   (fitness <f>)
  Speedup      : <X>×   (baseline_span / best_span)
  Same-code band: ±<p>%   (the seed re-measured unchanged)
  Rewrite      : <N> functional diff lines — <what the rewrite did: static shapes, dropped guards, precision, tile, …>   (check 3)
  Static shapes: on (the default) | off (pypto_static_shapes=false)   (engine only; check 3:
                 a champion whose kernel signature differs from the seed's answers the shapes of this workload only)

Champion table (device span is the objective; AIC/AIV are the Cube/Vector busy-time diagnostics):
  Program        device_span(us)  AIC(us)  AIV(us)  max_err
  baseline       <..>             <..>     <..>     <..>
  best evolved   <..>             <..>     <..>     <..>

Artifacts
  Hydra dir    : outputs/<DATE>/<TIME>/
  Trajectory   : outputs/<DATE>/<TIME>/frontier_fitness.png
  Profile      : outputs/<DATE>/<TIME>/profile_live.html
  Log          : outputs/<DATE>/<TIME>/evolution_<TS>.log

Inspect (user runs these manually):
  gigaevo -r outputs/<DATE>/<TIME> top -n 10 --code
  gigaevo -r outputs/<DATE>/<TIME> trajectory
  gigaevo logs --file outputs/<DATE>/<TIME>/evolution_*.log
```

Then paste the top-1 evolved program inline (read it from `gigaevo -r "$RUN_DIR"
top -n 1 --code`): the kernel with everything it needs beside it (check 4).

**A program may import this runtime's tile helper.** The guidance recommends sizing tiles
through `from gigaevo.npu.tile_helpers import vec_tile, cube_tile`, and a program that
does imports a module of the tuning runtime: outside it the import fails. Before such a
kernel is used anywhere else, replace the call with the tuple it returned (literals) or
carry the helper along — it is one file of plain Python, `gigaevo/npu/tile_helpers.py`, and
it reads the capacities from the hardware spec of the device it runs on: on another device
it may return another tile. Say which of the two was done; the measured number belongs to
the program as it ran.

**Leave the run data in place.** All results live under `outputs/<DATE>/<TIME>/` (disk
backend) — the run dir must outlive the skill so the user can inspect, extract more
programs, replay the trajectory, or archive it. The skill never deletes a run dir.

## Examples (for the LLM to read on unfamiliar inputs)

- `examples/attention_canonical.py` — clean factory + golden + module-level constants
- `examples/matmul_demo_gallery.py` — 5 kernels, no factory, hardcoded test tensors, argv-peek run_mode
- `examples/gelu_argparse.py` — shapes in argparse, inline-lambda golden
- **Fused multi-kernel op** (kernels that chain into one result — e.g. a GEMM feeding
  a reduce/elementwise epilogue): scaffold `call_kernel` to run the whole pipeline using
  the structural template 2b in `references/pypto-and-env.md`. Infer the kernels, shapes,
  ops, and golden from THE INPUT FILE — the templates are structure to adapt, never an op
  to copy. (A weak model must not emit a matmul just because the template shows one.)

If the input file resembles none of these, stop and ask the user to clarify.
