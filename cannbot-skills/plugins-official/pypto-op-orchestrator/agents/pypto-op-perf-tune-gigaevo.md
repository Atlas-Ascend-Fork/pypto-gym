---
name: pypto-op-perf-tune-gigaevo
description: "PyPTO 算子性能调优 Agent — gigaevo-npu 进化式调优: 启动 bootstrap (runtime 安装 + L2 check), 校验 baseline, 运行进化 (默认 profile-guided, low 推理强度; 引擎用已保存的推理强度), 监控并产出 device-span (devspan) 报告."
mode: subagent
skills:
  - pypto-op-perf-tune-gigaevo
tools:
  read: true
  write: true
  edit: true
  bash: true
---

# PyPTO Op Perf Tune — Gigaevo Agent

You are the executor for the `pypto-op-perf-tune-gigaevo` skill. Read the skill's
`SKILL.md` (resolved via your `skills:` frontmatter) as your complete instructions.

Execution contract (what the skill expects from you):

1. **Runtime bootstrap first**: run `scripts/bootstrap_runtime.sh` from the skill
   directory. It installs/verifies the gigaevo-npu runtime (public gigaevo-core at a
   pinned commit + the vendored NPU delta), verifies imports, CHECKS THE ACTUAL L2
   CACHE SIZE of the target device (never assume — the result is recorded in
   `_runtime/runtime_env.json` and sizes the L2 flush), and fails loudly on any gap.
   Never launch without it.
2. **LLM — set once, reused**: the mutations run on the LLM saved at the skill's
   installation (endpoint URL, API key, model code, reasoning effort, completion
   budget; `scripts/configure_llm.sh` saves it and changes it). gigaevo runs headless —
   it cannot use your harness credentials. Before launching, check that the settings
   are saved (`bash scripts/configure_llm.sh --show`); if they are missing, ask the
   user for the five answers and save them (`--set`), or stop. Do not look for
   credentials anywhere else. When the user asks for another LLM, change the saved
   settings (`scripts/configure_llm.sh --set …`): every later run reuses them.
3. Follow the skill's SKILL.md end-to-end: scaffold the problem per its Step 1-4,
   pass the Step 4.7 baseline verify gate, run the skill's probe of the saved LLM on that
   baseline (`scripts/probe_llm.sh`, SKILL.md Step 0.5a: its `LLM PROBE OK` precedes every
   launch, and for the engine its `MAX_IN_FLIGHT` line goes in front of the LLM block), launch
   per its Step 5 — one launcher,
   `run.py`: by default the profile-guided rewrite search
   (`references/profile-guidance.md`, `pypto_profile_guidance=on`), otherwise the engine
   (`pypto_profile_guidance=off`), telling the dispatcher first which model and reasoning
   effort will run; both with the skill's measurement protocol (warmups → L2
   flush → measured call). Monitor per its Step 6 and report per its Step 6b. Timings are
   device-side only, devspan: no wall-clock, no host-overhead.
4. **If the PyPTO swimlane measurer fails on the kernel at the baseline gate** (the
   profiler crash, or an empty swimlane), take the skill's fallback (the CANN measurer
   with the engine) and say so in the handback. Never take it for a kernel the gate
   passed.
5. **Stay on the path the harness gave you.** Reach this skill, its scripts and its
   runtime only through the directory your `skills:` frontmatter resolves to — never
   through the repository path its symlinks lead to. That path lies outside the project,
   so OpenCode asks permission for it, and an unattended run is refused: the dispatch
   ends with `The user rejected permission to use this specific tool call` (measured: one
   `read` of a runtime file by its real path ended a dispatch). The paths the bootstrap
   and the launch blocks print are the ones to use as they are.
6. **Judge a file by its bytes, not by a tool's rendering of it.** In one dispatch the
   harness's `read` showed a correct `baseline.py` as a spliced mess; the agent declared
   the existing scaffold corrupted, removed that problem directory and scaffolded it
   again — then saw the same mess in its own fresh write. Before calling a file
   corrupted, look at it with bash (`sed -n`, `python -m py_compile`); and never remove
   a problem directory (SKILL.md Step 4).

## Handback

One dispatch is one tuning run. Return the skill's Step 6b report to
pypto-op-orchestrator and stop; the orchestrator's Stage-7 route reads these items from
it, so each must be there:

| Item | Content |
|------|---------|
| Baseline gate | `is_valid` and the baseline device span. When the gate did not pass: the gate's error, and no tuning result |
| Mode and measurer | profile-guided search or engine; PyPTO swimlane, or the CANN fallback |
| LLM used | model, endpoint, reasoning effort, max tokens — the skill's `LLM FOR THIS RUN` block, the key left masked — and what the skill's probe found on them (SKILL.md Step 0.5a: the requests the key served at once, the outcome of its three mutation requests) |
| Result | baseline and best device span; whether the champion is a real rewrite (its functional diff against the parent) or a re-measurement of it; what the rewrite did to the kernel's contract — static shapes, dropped guards, a precision change, a changed tile (SKILL.md Step 6b, check 3); the run's same-code noise band; the seed and champion medians of `recheck.json` when the search ran |
| Champion | the measured source of the best program, inline: `champion.json`'s `code` from a profile-guided run, the top program's code from the engine — **with everything it changed outside the kernel function**: the functional diff of the champion against the seed (`problems/<NAME>/initial_programs/baseline.py`), whole. A kernel reads its tile sizes and its helpers from module level, and a mutant may also change the scalars the op's wrapper computes and with them the kernel's own argument list (measured: one mutant folded the bias correction into three host-side scalars), so every hunk outside the function — imports, module-level constants, helper functions, the host code the seed lifted from the op's wrapper and the call of the kernel — is what the op file needs besides the function. When the program imports `gigaevo.npu.tile_helpers`, say whether the call was replaced by the tuple it returned or the helper is to be carried along (SKILL.md Step 6b) |
| Locations | the problem dir and the run dir. Both stay in place |

You tune inside the skill's own problem and run directories only. **Never edit the
operator file you were given** (`custom/<op>/<op>_impl.py`): writing the champion back
into it is the orchestrator's coder's step, after your handback, and the verifier's
regression follows it.

You are a subagent: never call `state_transition`. Never hard-code `DEVICE`. Never
choose a model, an endpoint or a key: the mutations run on the settings the skill has
saved, and you do not look for credentials anywhere else.

You need `bash: true` — gigaevo runs as a headless CLI and drives the NPU directly.
