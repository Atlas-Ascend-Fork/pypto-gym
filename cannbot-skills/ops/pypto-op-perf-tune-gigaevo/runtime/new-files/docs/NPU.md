# NPU / PyPTO kernel tuning

This build of GigaEvo evolves faster **PyPTO** kernels for **Ascend NPUs**. Fitness is the
on-device **device span** — the PyPTO profiler's swimlane time, summed over the kernels of one
call (each kernel from its first Cube/Vec core start to its last core finish), *not* host
wall-clock — minimised while the kernel stays correct against a torch golden.

The NPU capability is added as small, composable pieces on top of the base framework. Nothing
below changes default (non-NPU) behavior; it is engaged only when you select the PyPTO pipeline.

**Licences.** The base framework is the public gigaevo-core release archive, under the MIT
licence ([its `LICENSE`](https://github.com/FusionBrainLab/gigaevo-core/blob/v1.0.0/LICENSE) — here as `LICENSE`). The NPU pieces — `npu.patch` and the
files added on top, this document among them — belong to the `pypto-op-perf-tune-gigaevo`
skill of the `cann/pypto-gym` repository and are under its licence, the CANN Open Software License Agreement Version 2.0.

---

## How it fits together (config composition)

Tuning a kernel is a normal GigaEvo run with one extra config layer:

```
pipeline=pypto_tune      # config/pipeline/pypto_tune.yaml
```

`pypto_tune.yaml` extends the declarative `pipeline=custom` DAG and adds one field to the
program-execution stage: a shared measurer bound to the problem's golden.

```yaml
pypto_atol: 1.0e-2          # correctness tolerance (override per op: pypto_atol=2e-2)
pypto_measurer_target: gigaevo.npu.pypto_devspan.PyptoDevspanMeasurer
                            # CANN-only option: ...pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer

dag_blueprint:
  nodes:
    CallProgramFunction:
      worker_side_eval:     # the measurer that scores every candidate
        _target_: ${pypto_measurer_target}
        golden: ${get_object_from_path:golden.build_golden,${problem.dir}}
        atol: ${pypto_atol}
        rtol: ${pypto_rtol}
```

That's the whole wiring. Everything else is the stock evaluation/insight/lineage graph. The
measurement machinery is shared (`gigaevo.npu.pypto_devspan`) — a problem never ships a
`_measure.py`, only a `golden.py`.

A PyPTO problem is a normal problem directory:

```
problems/<name>/
├── task_description.txt   # objective + spec + PYPTO GUIDANCE (from the skill)
├── metrics.yaml           # fitness = 1e6/device_span_us, + device/AIC/AIV spans
├── golden.py              # def build_golden(inputs) -> tensor|tuple — the torch reference
├── validate.py            # def validate(payload): return (payload, None)
└── initial_programs/
    └── baseline.py        # entrypoint() -> (make_inputs, call_kernel)
```

The only PyPTO problem shipped here is
`problems/pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax`, the worked example of the
profile-guided rewrite search below. Every other problem is scaffolded per op by the
`pypto-op-perf-tune-gigaevo` skill (in the `cann/pypto-gym` repository).

---

## The four NPU mechanisms

Each is a small, self-justified addition to the framework.

### 1. `worker_side_eval` — measure the un-pickleable kernel inside the worker
A compiled PyPTO kernel is a `PyCapsule` handle that **cannot be pickled** across the
exec_runner IPC boundary. `CallProgramFunction` accepts a `worker_side_eval` callable that runs
**inside the exec_runner subprocess**, where the kernel was produced, and returns a plain
picklable metrics dict. Here that callable is `gigaevo.npu.pypto_devspan.PyptoDevspanMeasurer`
— shared measurement machinery bound (from config) to the problem's `golden.build_golden` and a
tolerance, so no per-problem `_measure.py` duplication. It is threaded through
`execution.py → wrapper.py → exec_runner.py`, and exposed to every pipeline (declarative
`custom`/`pypto_tune` via the stage field; programmatic builders via a `worker_side_eval`
constructor arg).

### 2. On-disk code file + non-inherited annotations (opt-in stage option)
PyPTO is a *source-introspecting* JIT: it re-reads a kernel's source from its `co_filename` via a
raw `open()`, and it classifies a parameter as a tensor by checking the real annotation object.
When the executor stage option **`materialize_source`** is set (it is, by `pypto_tune`), the
exec_runner:
- materialises the evolved code to a **real on-disk file** (per-PID under
  `$TMPDIR/gigaevo_exec_runner/`) and compiles with that path as `co_filename`; and
- compiles with `dont_inherit=True` so the evolved code does **not** inherit the runner's
  `from __future__ import annotations` (which would stringify annotations and make PyPTO demote
  every tensor param).

`materialize_source` is **off by default** — ordinary (non-NPU) runs keep the original in-memory
compile behavior unchanged. It is a stage option (`CallProgramFunction`), threaded like
`worker_side_eval`, so any pipeline can enable it via config or the builder.

### 3. Fresh worker per candidate — `GIGAEVO_RECYCLE_WORKER_PER_TASK=1`
PyPTO's C++ runtime (`libtile_fwk_runtime.so`) carries **process-global** state that accumulates
across many compile+launch cycles in one long-lived worker and eventually corrupts (spurious
`CACHE_RELOC` / `F00003 "function nested"` errors), marking **valid** kernels invalid — ~90% of
mutants on fast-compiling kernels, ~26–35% on slow ones. The exact same source compiles fine in a
fresh process. Setting `GIGAEVO_RECYCLE_WORKER_PER_TASK=1` makes the worker pool kill the worker
after every task, so each candidate compiles in a clean process. Cost: one worker respawn per
candidate — cheap next to an NPU compile. **Recommended for all PyPTO tuning.**

### 4. `stage_timeout=300` — kill pathological compiles early
A rare mutant can hang the PyPTO compiler indefinitely. Without a guard it blocks for the full DAG
timeout (default 3600 s → 1-hour stalls). Launch with `stage_timeout=300` so such a stage is
SIGKILLed after 5 minutes and the run moves on. What time an honest evaluation takes is the
first call's compile: a kernel with a lot of compilation work can compile for minutes, so on
such kernels keep the larger `stage_timeout=1800` of the skill's launch line.

---

## Measurement invariants (`gigaevo.npu.pypto_devspan`)

- **Enable the profiler BEFORE the first kernel call.** `pypto.set_debug_options(runtime_debug_mode=1)`
  bakes instrumentation into a kernel at its first compile; a debug-off first call yields
  permanently empty swimlanes.
- **Redirect fd 1/2** around the profiled call — debug mode writes C-level `printf` to the
  worker's response pipe; unredirected it corrupts the length-prefixed protocol (`OutputTooLarge`).
- **One measured call only** — an instrumented kernel runs ~16 s/call. The measurer first runs
  `pypto_warmup_iters` unmeasured calls (default 2, never below 1; the first absorbs the JIT compile), flushes L2 — under
  `torch.no_grad()`, with a random fp32 buffer of 2x the device's L2 (minimum 384 MB; the L2 is the
  `l2_size` of the platform description the CANN toolkit names for the device, recorded as `l2_bytes`
  by `bootstrap_runtime.sh` in `<runtime>/_runtime/runtime_env.json`) —
  deletes the warm-up swimlane files, and reads the span from the single call that follows.
- **Gym-parity device span**: exclude `'fake'` placeholder events and `dur<=0` events from the
  swimlane (matches the pypto-gym `SwimlaneAnalyzer`); without it the span reads ~1 µs high.
- **Empty swimlane → invalid**: a kernel that computes in eager Torch (no `@jit` launched) has no
  on-device work to measure.
- **Data generation is never measured**: `make_inputs()` runs, and the golden is computed, before
  the warm-ups and the measured call.
- **Keep kernels STATIC-shaped**: the profiler segfaults (`CACHE_RELOC`) on the dynamic execution
  path (`pypto.DYNAMIC` axes, `loop_unroll`, `infer_controlflow_shape`, `device_sched_mode`). The
  same kernel runs fine unprofiled, but it must be profiled to be scored — so by this measurer a
  dynamic kernel is unmeasurable; the CANN-only option (below) is the fallback.

What a measured call counts: the work `call_kernel` launches on the device, from a clean L2. A
swimlane is written only by a PyPTO `@jit` kernel, so an eager torch-npu op that a candidate
calls beside its `@jit` kernels is invisible here.

One measurer scores a run — the two cannot work simultaneously. The swimlane measurer is
the default; CANN is a fallback, taken only for a kernel the swimlane measurer fails on,
because PyPTO's profiler does not work on it.

The CANN-only option (`gigaevo.npu.pypto_devspan_dynamic`, selected with
`pypto_measurer_target=gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer`) keeps the
same hygiene under `torch_npu.profiler`: inputs and golden first, `pypto_warmup_iters` unprofiled
calls (default 2, never below 1; the first compiles the kernel, the last one's output is
checked), an unprofiled L2 flush, then ONE profiled call. The profiling window is the profiler
context alone, so neither the warm-ups nor the flush is traced; the window over that call's
compute kernels is the device span. It counts every compute kernel on the device, eager
torch-npu ops included, so work moved out of a `@jit` kernel into an eager op still shows up.
It never enables `runtime_debug_mode`: the kernel is compiled and run un-instrumented, so STATIC
and DYNAMIC kernels are timed alike. It produces no swimlane, and its numbers are not
interchangeable with swimlane ones. It is the pipeline's `worker_side_eval`, so the baseline
gate and the engine follow the choice together; the profile-guided search is never launched
on it.

Debug mode is switched on only where a swimlane is wanted — inside the swimlane measurer and
inside the PyPTO capture worker of the profile-guided search — each in its own process, and
off again when that is done. Under the CANN-only option no fitness worker enables it.

The op-agnostic version of these rules (for the mutating LLM) lives in the skill's
`references/pypto-guidance.md`, copied verbatim into every generated `task_description.txt`.

---

## Running a tune

`run.py` is the launcher for both modes. With `pypto_profile_guidance=on`, the pipeline's default, it
runs the profile-guided rewrite search (below) instead of the engine. The engine — parallel
mutants, no captures — is `pypto_profile_guidance=off`:

```bash
# proxy exports only needed for region-blocked models
TILE_FWK_DEVICE_ID=0 \
GIGAEVO_RECYCLE_WORKER_PER_TASK=1 \
python run.py \
    problem.name=pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax \
    pipeline=pypto_tune \
    pypto_profile_guidance=off \
    memory=none \
    llm=api model_name=<model-code> \
    llm_reasoning_effort=low max_tokens=65536 \
    pypto_atol=1e-2 \
    max_mutants=50 max_in_flight=8 max_concurrent_dags=1 num_parents=1 \
    stage_timeout=1800 request_timeout=1200
```

- `pypto_profile_guidance=on` (the default) runs the profile-guided rewrite search instead of this
  engine; see below.
- `memory=none` is **required**: `pypto_tune` extends the declarative `custom` DAG, which does not
  read memory cards, so the default `memory=v2` would trip the pipeline/memory compat check.
- `llm=api` is the generic OpenAI-protocol preset: any endpoint, with the model (`model_name`),
  the reasoning effort (`llm_reasoning_effort`: `low` by default in both modes — the engine
  takes the saved effort, the profile-guided search `low` whatever is saved; at `max` a call
  takes minutes, SKILL.md Step 0.5a) and the completion budget
  (`max_tokens`) chosen on the command line. Answers are asked for with a strict JSON-schema
  response format (`structured_output_method: json_schema`, which the endpoint enforces); an
  endpoint that has none takes `llm.structured_output_method=function_calling` instead
  (SKILL.md Step 0.5a). The endpoint is `OPENAI_BASE_URL` from the repo-root
  `.env`; `llm_base_url=<endpoint>` on the command line overrides it. `load_dotenv` does not
  override what is already exported, so a variable exported in the shell wins over the file.
- The warm-up count is a single variable, `pypto_warmup_iters` (default 2, never below 1), read by
  both measurers: unmeasured calls before the L2 flush and the measured one. Change it on the
  launch line with `'+dag_blueprint.nodes.CallProgramFunction.worker_side_eval.pypto_warmup_iters=N'`.
- `pypto_measurer_target=gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer` is
  the CANN-only option, the fallback for a kernel the swimlane measurer fails on: no debug
  mode, static and dynamic kernels alike, no swimlane. Its numbers are not interchangeable
  with swimlane ones.
- `pypto_static_shapes` (default `true`) is the engine's switch for static shapes: the mutation
  operator is `gigaevo.npu.static_shapes.StaticShapesLLMMutationOperator`, which declares every
  `pypto.DYNAMIC` of a mutant's kernel signature `pypto.STATIC` before the child is compiled. The
  seed is not touched; `false` gives the compiler the model's code as it wrote it. Measured with it
  and the legalizer's Cube budgets on: one low-effort run on one kernel sent 23 mutants to the device,
  8 compiled and ran, 7 were valid, the best at 5.93x the seed's span in that run.
- `stage_timeout` bounds both the LLM and the NPU-compile stages, so it must cover the slowest
  of the two: the 1800 s of the launch line covers a mutant that compiles for 19 min (measured on
  one kernel: 1132–1137 s, all of them lost at 900) and any call at the default `low` effort. The
  margin is thin: in a later low-effort run on that kernel one mutant's program stage took 1643 s,
  and one more was cut at 1800 s, still compiling.
  `request_timeout` bounds one call: 1200 s is about 79 K generated tokens at the 65 tokens/s
  measured on one endpoint.
- `max_concurrent_dags=1` keeps NPU measurement **serial** so device-span timing is clean — do
  not raise it for a timing run.
- Storage is disk-only: results land in `outputs/<date>/<time>/`. Monitor with
  `gigaevo -r outputs/<date>/<time> top -n 3` / `trajectory` (the `status` subcommand is Redis-only), and read champions with `... top -n 1 --code`.
- The API key and the URL it belongs to go in repo-root `.env` (`OPENAI_API_KEY`,
  `OPENAI_BASE_URL`). The tuning skill writes the pair there from the LLM settings it saves
  at its installation, and launches with `env -u OPENAI_API_KEY -u OPENAI_BASE_URL` so that
  the saved pair is the one that runs. Never launch end-to-end with someone else's key
  without permission.

### Not usable with this scaffold: hybrid LLM + Optuna knob-search
`mutation=composite` (`config/mutation/composite.yaml`, 3 LLM : 1 Optuna) resolves `measure_path:
${problem.dir}/_measure.py`, and this scaffold ships no `_measure.py` — the measurement lives in the
shared measurer — so the validator raises `FileNotFoundError` on the first candidate. Do not pass it.

### Profile-guided rewrite search (`pypto_profile_guidance=on`)

A sequential alternative to the MAP-Elites engine, launched by the same `run.py`. When the
pipeline config says `pypto_profile_guidance=on` (its default), `run.py` hands the composed
configuration to `gigaevo.npu.rewrite_search.run_profile_guided` instead of starting the
engine, so the search has no settings of its own. **It does not tune dynamic kernels**: every
selected parent must yield a PyPTO swimlane capture, which is reliable only from a static
kernel. A dynamic kernel goes to the engine, `pypto_profile_guidance=off`, on the CANN measurer. The problem (`problem.dir`), the tolerances
(`pypto_atol`, `pypto_rtol`), the fitness measurer
(`dag_blueprint.nodes.CallProgramFunction.worker_side_eval`: `pypto_measurer_target` and its
arguments), the LLM (`llm=api`, `model_name`, `llm_reasoning_effort`, `max_tokens`,
`llm_base_url`), the budget (`max_mutants`) and the device (`TILE_FWK_DEVICE_ID`) are the
engine's arguments, read from the same configuration. The search's own keys live in
`config/pipeline/pypto_tune.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `pypto_profile_arm` | `profiler` | `profiler`: CANN + PyPTO captures of every selected parent. `control`: the same loop without captures. |
| `pypto_profile_repetition` | `1` | Independent-sampling seed of one repetition. |
| `pypto_profile_skill_dir` | env `PYPTO_PERF_SKILL_DIR` | The installed `pypto-op-perf-tune` directory, whose analyzers read the captures (profiler arm). |

```bash
PYPTO_PERF_SKILL_DIR=<dir of the installed pypto-op-perf-tune skill> \
TILE_FWK_DEVICE_ID=0 python run.py \
    problem.name=pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax \
    pipeline=pypto_tune memory=none \
    llm=api model_name=<model-code> llm_reasoning_effort=low max_tokens=65536 \
    max_mutants=50
```

`llm_reasoning_effort=low` is the default of both modes (the skill's launch block sets it;
this search takes it whatever is saved): it reads traces and writes small structured
answers, and at a high effort it is slow. The command above is the bare form of what the
skill's block launches.

`max_mutants=0` verifies and captures the seed only. The run directory is Hydra's output dir
(`hydra.run.dir`; `outputs/<date>/<time>` by default): records are plain JSON in it
(`protocol.json`, `status.json`, `trajectory.json`, `champion.json`, `recheck.json`).
`protocol.json` records the launch line (`command_overrides`); resuming a run directory whose
protocol differs — another workload, budget, model or environment — is refused, as is a second
launch on a directory a live search holds (`.run.lock`). A failed launch leaves `failure.json`.

On a problem scaffolded the same way, the search evolves full-source rewrites in its own
resumable population loop:

1. select a parent — the best valid source per structural family, softmax over fitness;
2. capture CANN and PyPTO profiles of that exact source (`gigaevo.npu.profile_stage`) and
   interpret them with the analyser scripts of the sibling `pypto-op-perf-tune` skill
   (`pypto_profile_skill_dir`);
3. let the model inspect the capture with read-only tools, propose ideas whose metric
   citations are checked against the capture, and write the full candidate source;
4. gate the candidate — source contract against the baseline (frozen `make_inputs`,
   entrypoint setup, dimensions, host helpers), a correctness preflight with one repair,
   then fitness;
5. review an eligible structural rewrite against its own capture before spending more of
   the budget on its lineage.

Fitness here is the pipeline's own measurer (`PyptoDevspanMeasurer` by default: unmeasured
warm-ups, an L2 flush, one measured call) — the same object the engine would score with, so the
numbers are comparable with `pypto_profile_guidance=off` and with the baseline gate. No host wall time
enters fitness.

The loop is sequential: each rewrite is written from an analysis of the selected parent's
CANN and PyPTO captures (earlier kernels' captures are available too), so no candidate
starts before the previous one is measured. Plain engine evolution has no captures and can
run mutants in parallel (`max_in_flight`).

The search passes `native_output_path=` to `run_exec_runner`, which exports
`GIGAEVO_EXEC_NATIVE_LOG=<file>` to the worker: its native stdout/stderr go to that file from
startup, and protocol responses use a duplicate of the original stdout. Unset (every engine
evaluation), worker behavior is unchanged.

---

## Files added by this build

| File | Purpose |
|---|---|
| `config/pipeline/pypto_tune.yaml` | The PyPTO pipeline (config composition). |
| `gigaevo/npu/pypto_devspan.py` | Shared device-span measurer (`PyptoDevspanMeasurer`) — the `worker_side_eval`. |
| `config/mutation/composite.yaml` | Hybrid LLM + Optuna operator — not usable with this scaffold (it expects a `_measure.py` the scaffold does not ship). |
| `gigaevo/evolution/mutation/optuna_operator.py`, `_pypto_devspan_validator.py` | The Optuna device-span knob-search that operator drives. |
| `gigaevo/config/resolvers.py` | `get_object_from_path` resolver (imports a problem-local module parent-side). |
| `gigaevo/programs/stages/python_executors/{execution,wrapper,exec_runner}.py` | `worker_side_eval` threading; recycle hook; source-introspecting-JIT fixes; opt-in native-output redirection (`GIGAEVO_EXEC_NATIVE_LOG`). |
| `gigaevo/npu/pypto_devspan_dynamic.py` | CANN `torch_npu.profiler` measurer (`PyptoDevspanDynamicMeasurer`) for static and dynamic kernels. |
| `gigaevo/npu/{profile_*,parameter_*,profiled_parameters}.py`, `device_lock.py` | Capture and interpretation of CANN/PyPTO profiles for one source. |
| `gigaevo/npu/{rewrite_contract,rewrite_evaluation,rewrite_population,rewrite_search,measurement_validation}.py` | Profile-guided rewrite search; `run.py` runs `rewrite_search.py` from the pipeline config when `pypto_profile_guidance=on`. |
| `config/llm/api.yaml` | Generic OpenAI-protocol preset (`llm=api`): any endpoint (`OPENAI_BASE_URL`, or `llm_base_url`), with a `llm_reasoning_effort` knob; answers asked for with a strict JSON-schema response format (`structured_output_method: json_schema`). |
| `gigaevo/npu/static_shapes.py` | `StaticShapesLLMMutationOperator`: the engine's mutants get the dynamic axes of their kernel signature declared static (`pypto_static_shapes`, on by default). |
| `gigaevo/npu/tile_helpers.py` | Tile legalizer (`cube_tile`, `vec_tile`) and `find_soc_spec`: a tile is sized against the capacities of PyPTO's own hardware spec for the device (`<pypto package>/lib/configs/*.ini`, `[AICoreSpec]`); `python -m gigaevo.npu.tile_helpers --spec` prints the file and its numbers. |
| `gigaevo/npu/_stdout.py` | The answer of a command (`answer`): lines on stdout through the logging module, with nothing added around them. `--spec` and the profile worker print with it. |
| `problems/pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax/` | Worked example of the profile-guided rewrite search (its tests read it too). |
| `cann/pypto-gym` → `cannbot-skills/ops/pypto-op-perf-tune-gigaevo/` | The scaffolding + tuning skill. Not vendored here, so there is one copy of it. |
