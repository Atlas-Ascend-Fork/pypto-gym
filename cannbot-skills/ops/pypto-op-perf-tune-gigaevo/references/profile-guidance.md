# Profile-guided evolution

This is the default mode (`pypto_profile_guidance=on`; `off` runs the ordinary engine evolution of
SKILL.md Step 5b). It uses the installed sibling skill `pypto-op-perf-tune` for native graph
and swimlane analysis. **It does not tune dynamic kernels.** Every selected parent must
yield a PyPTO swimlane capture as well as a CANN one, and that swimlane is reliable only
from a static kernel (the profiler's instrumentation crashes on some dynamic kernels): a
dynamic kernel goes to the engine (`pypto_profile_guidance=off`) on the CANN measurer.

**Static and dynamic, in PyPTO's terms.** A *static* kernel has every tensor dimension
fixed or marked `pypto.STATIC`: the compiled kernel is built for those sizes, and a
different size makes PyPTO recompile it. A *dynamic* kernel has a `pypto.DYNAMIC`
dimension — its size may change at run time without a recompile, as with a variable batch
or sequence length — or an option that leaves work to run time (`device_sched_mode`,
`loop_unroll`, `infer_controlflow_shape`, a custom `stitch_function_max_num`). PyPTO's
swimlane profiler instruments a kernel when it is compiled, and on some dynamic kernels
that instrumentation crashes (`CACHE_RELOC`): the kernel itself is fine, it just cannot be
swimlane-traced (pypto-and-env.md §5.3). The CANN measurer sits below PyPTO and times both
kinds, but it produces no swimlane to analyse — and this search analyses a swimlane.

**The gate decides, not the annotation.** A kernel that declares `pypto.DYNAMIC` axes is
not by that alone of the second kind: on some such kernels the swimlane capture holds. If
the baseline passes the gate on the swimlane measurer (SKILL.md Step 4.7: a non-empty
swimlane, no crash), its captures will hold too and this search tunes it — the seed of the
apply_adam problem is one (DYNAMIC axes, loop trip counts derived from them). Only the
gate's `CACHE_RELOC` crash makes a kernel one for the engine, on the CANN fallback.

## One launcher, one launch line

`run.py` is the launcher for both modes. It composes the configuration and, when
`pypto_profile_guidance` is `on`, runs the profile-guided search
(`gigaevo.npu.rewrite_search`) instead of the MAP-Elites engine — from that same
configuration. The problem (`problem.dir`), the tolerances (`pypto_atol`, `pypto_rtol`),
the fitness measurer (`pypto_measurer_target` and its arguments, `pypto_warmup_iters`
included), the LLM (`llm=api model_name=… llm_reasoning_effort=… max_tokens=…`, with the
key and its URL in the `.env`, which the skill writes from the settings saved at its
installation), the budget (`max_mutants`) and the device
(`TILE_FWK_DEVICE_ID`) are the engine's own arguments: there is nothing to pass a second
time and no second copy to drift. The search's own keys are `pypto_profile_arm`
(`profiler`, the default: CANN + PyPTO captures; `control`: the same loop without
captures), `pypto_profile_repetition` (independent-sampling seed) and `pypto_profile_skill_dir`
(the installed `pypto-op-perf-tune` directory, or its env `PYPTO_PERF_SKILL_DIR`).
Every Hydra override is accepted as usual, and the launch line is recorded in the run
directory's `protocol.json`.

## Parallel versus sequential

Without profile guidance, optimization can be parallel: the engine keeps up to
`max_in_flight=8` mutants in flight (`MAX_IN_FLIGHT`, lower on a key that serves fewer
requests at once — SKILL.md Step 0.5a), each an independent LLM edit of a parent, and only the
NPU measurement is serialized (`max_concurrent_dags=1`).

Profile guidance requires sequential kernel optimization. The next kernel is based on an
analysis of the current kernel's traces — and, maybe, of previous kernels' traces — so no
candidate can start before the previous one is measured. Each slot does one thing at a
time: select one parent, capture its CANN and PyPTO traces, let the model read them and
propose a rewrite, check and measure that rewrite, review an eligible structural rewrite
against its own traces, and only then select the next parent.

## Fitness and captures are different things

**Fitness is the device span in every mode, from one measurer.** The baseline gate,
`pypto_profile_guidance=off` and this loop all score with the measurer `pipeline=pypto_tune`
configures (the swimlane measurer, `gigaevo.npu.pypto_devspan`, by default): unmeasured
warm-ups (two by default; the first call compiles the kernel), an L2 flush, then one
measured call, read from PyPTO's per-kernel swimlane. No host wall time enters fitness,
and the numbers are comparable across all three. The measured call starts from a clean
cache: the inputs and the golden are built before it, and the flush right before it pays
the write-backs of everything the earlier calls left dirty, outside the window.

**This search always runs on the PyPTO measurer.** One measurer scores a run — the two
cannot work simultaneously — and CANN is a fallback, not a choice: it is taken only for a
kernel the PyPTO measurer fails on, and such a kernel is tuned by the engine, not by this
search, so no launch of this search carries the flag (a rule of this skill: `run.py` does
not refuse it). The engine takes the fallback with
one flag on its launch line,
`pypto_measurer_target=gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer`,
there as in the baseline gate (which must be switched to it too). Debug mode is then
never enabled for fitness: the kernel is compiled and run un-instrumented. The span is
read as the window over every kernel the call launches on the device, not from a
swimlane, so its numbers are not interchangeable with swimlane ones.

**So the engine can run on CANN alone, and this search cannot.** CANN reads the device
span but generates no swimlane, and this search analyses a swimlane for every selected
parent. That swimlane is not the fitness measurement: it is a capture, taken for each
selected parent in a process of its own, with debug mode (below). Fitness needs no
swimlane, so the choice of measurer is independent of the captures.

**It keeps the kernel's shape contract; the engine does not.** The author prompt asks
for the frozen `make_inputs` and the entry-point setup verbatim. Measured on apply_adam,
four candidates each: this search's two champions changed the vector tile and the buffer
depth and folded into host scalars what the host knows (one of them changing the kernel's
scalar arguments for it), and kept every `pypto.DYNAMIC` tensor dimension and every tail
guard (1.98× and 1.88×); the engine's champion pinned the shapes to the benchmark's and
dropped the guards, besides the tile, the unrolling and the same kind of folding (3.33×,
SKILL.md Step 6b, check 3). Whether a kernel's contract allows that is the op owner's
decision, and the two numbers are not alike until it has been made.

**What takes the time.** It is not the number of calls. A kernel with a lot of compilation
work can compile for minutes in its first call, and that compile is what an evaluation's
900 s allowance is for. Two warm-ups, the flush and the measured call are quick next to
it; under the default swimlane measurer those three calls are instrumented ones, at ~16 s
a call (measured) — the price of the swimlane.

**The LLM side, at the default effort.** A slot is a handful of model calls: the
inspection (one call per tool the model uses), the idea requests, the author requests,
and, for a reviewed structural rewrite, up to three review requests. Measured at `low` on
one endpoint: 22-27 s for an idea request and 24-41 s for an author request of 23-37 K
tokens in, 14-19 s for a review; 2-7 min for a slot end to end (the first slot the longest:
its captures and its review), 25 min for a four-candidate run — most of a slot is the
candidate's compile, its measurement and its captures. At `max` the same first slot did
not finish in 30 min (SKILL.md Step 0.5a). Every request and its response are kept under
`candidates/<slot>/model/` (`<label>-<stamp>-request.json` and `-response.json`; the
response's `response_metadata` carries the token usage), so a slow slot can be read back
call by call.

**Rejected ideas and sources.** The runtime checks every idea's citations against the
capture and every proposed source against the rewrite contract. An idea batch with no
valid idea is rejected whole and asked again with the error appended — three attempts,
each a full request (`rejected_ideas_<n>.json`); a source that fails the contract
likewise (`rejected_source_<n>.json`). After the third failure the slot is recorded as
`kind: proposal_rejected` (valid, false) and the search moves on: the budget has paid for
a slot and got no candidate. A run that spends its slots this way is a run whose evidence
the model does not cite correctly — read the rejected files before blaming the endpoint.

**Captures are diagnostic only.** For a selected parent, two separate processes record one
call each — separate because PyPTO's debug instrumentation is fixed at a kernel's first
compile and must not be in the kernel the CANN capture times:

- The CANN capture: `torch_npu.profiler` with the pipe-utilization counters
  (`AiCMetrics.PipeUtilization`), L2-cache statistics and input shapes. Per device kernel
  it gives the start and duration, the Cube and Vector engine time, the block count, the
  Cube utilization and the `aic_*`/`aiv_*` pipe counters.
- The PyPTO capture: the swimlane, i.e. the per-core Cube/Vector tasks, from which kernel
  spans, task durations, core counts, busy-core fractions and task-graph depth are read.

Capture durations are not fitness. The analyzers of the sibling skill and this runtime's
interpretation turn both captures into the metrics the model may cite.

## Launch

Use the scaffolded problem, frozen golden, verified model endpoint, device and
tolerances from the baseline step. Set `PYPTO_PERF_SKILL_DIR` to the actual
`pypto-op-perf-tune` directory, including its `shared`, `perf-analyzer`, and
`tune-swimlane` subdirectories. The LLM is the one saved once at installation (SKILL.md
Step 5a), the same for both modes: the same `run.py` reads the key and the URL from the
runtime's repo-root `.env`, which the LLM block of SKILL.md Step 5b writes from the saved
settings — nothing about the LLM is asked or set a second time here. The reasoning
effort is `low` by default in both modes (SKILL.md Step 0.5a): this search takes it
whatever is saved, the engine as saved. The model must
support tool calls and JSON responses. For an endpoint that rejects the reasoning-effort
field, drop it from the request with the override
`'~llm.models.0.extra_body.reasoning_effort'`.

**Say which LLM will run — the search is no different from the engine here.** Run the LLM
block of SKILL.md Step 5b first, in the same shell call, with
`MODE="profile-guided search (sequential)"`: it stops if the LLM settings are missing,
writes the `.env`, builds `llm_args`, and prints the `LLM FOR THIS RUN` block to repeat in
chat. With that `MODE` the block takes `low` as the reasoning effort — this search's
default, set because at a high effort it is slow (SKILL.md Step 0.5a) — unless the
operator's word for this run says otherwise (`LLM_REASONING_EFFORT=<effort>` in front of
the block). Then, from the runtime root (`problem.dir` is resolved relative to it):

```bash
cd "${GIGAEVO_NPU_ROOT:?}"
[ "${#llm_args[@]}" -gt 0 ] || { echo "run the LLM block of SKILL.md Step 5b first (same shell): it writes .env and defines llm_args"; exit 1; }
args=(problem.name="${NAME:?}" pipeline=pypto_tune memory=none "${llm_args[@]}"
      "pypto_atol=${ATOL:?}" "pypto_rtol=${RTOL:?}"
      "pypto_profile_skill_dir=${PYPTO_PERF_SKILL_DIR:?}")
RUN_DIR=outputs/profile-guided/$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR"

# `env -u` keeps an exported OPENAI_API_KEY / OPENAI_BASE_URL from winning over the .env
# the LLM block just wrote (SKILL.md Step 5b).
# A seed-only probe (budget 0): real correctness, timing, and both diagnostic captures.
env -u OPENAI_API_KEY -u OPENAI_BASE_URL TILE_FWK_DEVICE_ID="${TILE_FWK_DEVICE_ID:?}" \
    "$GIGAEVO_PYTHON" run.py "${args[@]}" \
    max_mutants=0 "hydra.run.dir=$RUN_DIR/seed-probe" > "$RUN_DIR/seed-probe.log" 2>&1
tail -5 "$RUN_DIR/seed-probe.log"   # a failing probe ends in its traceback and failure.json
# Launch only on a probe that completed: its status.json ends in phase "complete" (a failed
# one has no such line and leaves failure.json instead).
grep -q '"phase": "complete"' "$RUN_DIR/seed-probe/status.json" 2>/dev/null \
    || { echo "FATAL: the seed probe did not complete — read $RUN_DIR/seed-probe.log (and failure.json, if written); not launching"; exit 1; }

# The requested mutation budget. Detached: the run outlives this shell session (SKILL.md
# Step 5b).
LOGFILE="$RUN_DIR/guided.log"
setsid env -u OPENAI_API_KEY -u OPENAI_BASE_URL TILE_FWK_DEVICE_ID="${TILE_FWK_DEVICE_ID:?}" \
    "$GIGAEVO_PYTHON" run.py "${args[@]}" "max_mutants=${MAX_MUTANTS:?}" \
    "hydra.run.dir=$RUN_DIR/guided" > "$LOGFILE" 2>&1 < /dev/null &
RUN_PID=$!
echo "launched run.py  PID=$RUN_PID  RUN_DIR=$RUN_DIR/guided  LOG=$LOGFILE"
```

The run directory is Hydra's output dir: the search's records are plain JSON in it
(`status.json`, `trajectory.json`, `champion.json`, `recheck.json`), beside Hydra's own
`.hydra/` and the `evolution_*.log`. Progress is `status.json` (`phase`, `evaluated`,
`budget`); a failed launch leaves `failure.json` with the error and the traceback.

Use the same command and the same `hydra.run.dir` to resume an interrupted run: completed
slots are kept, and a capture whose source still matches is reused. A changed workload,
budget, model, or software environment needs its own directory — the search refuses to
resume one whose recorded `protocol.json` differs, and refuses a directory a live run
holds. If a required capture fails, inspect the per-runner summary and logs under
`captures/<program-id>/` and resolve the error before resuming. A candidate whose worker
dies — killed by a signal, or with the kernel framework's own `segment fault !!!` report and
a native backtrace — is the candidate's failure, not the run's: at the fitness stage it is
recorded invalid; in the preflight it may be repaired once, and only after the seed has
passed again on the same device (a seed that fails there stops the run: the device is the
suspect). Measured on mla_prolog_v3: before this rule, one such candidate in slot 32 failed
the search at 31 of its 40 slots, and its failure line now names the frame it died in. To
stop a running search,
send it `SIGTERM` (`kill -TERM <pid of run.py>`): in one measured case a search in its
model request ignored `SIGINT` for two minutes, where the engine stops on it in seconds.
For a matched control, use
`pypto_profile_arm=control` and a fresh run directory with the same repetition, model, problem,
tolerances, and candidate budget.

The runtime binds each proposed edit to the selected parent's source and
validates its citations against that capture. An eligible, correct structural
rewrite receives a separate review of its own capture after timing. A promising
family can receive three boosted selection opportunities within the ordinary
candidate budget. The measured device span determines the champion. **A failed idea
stays reusable, and says how it failed.** An idea whose candidate did not compile, or
did not pass the correctness checks, can be the best one: measured on mla_prolog_v3 at a
`low` effort, the model rebound one idea that did not compile five more times under new
ids — a different compiler error each time — and the sixth attempt opened the family the
champion came from: the 40-slot run ended at 330.92 µs in-run, 331.38 µs by hand against the
seed's 1602.40 (4.84×, measured while an engine run was active on another device), where the
plateau before that attempt was 1172.98 µs (seed 1585.32 µs in-run). So the catalog the
model may rebind (`reusable_ideas.json` of a capture,
`ideas.json` of the run) keeps such an idea, carrying the slot's `failure` — its last
compiler or preflight error, on one line — as `candidate_failure`, and the history the
model reads carries the same line; the prompts ask that such an idea be tried again only
with a change that answers its failure.

Read `status.json`, `trajectory.json`, and `champion.json` from the run
directory. For an individual decision, inspect `candidates/<slot>/selection.json`,
`idea_batch.json`, and, for a reviewed child, `rewrite_review.json`; for a failed slot,
the `failure` line of its `record.json` and the worker's `executor_stderr.txt` under
`preflight_*`. Report the
seed and champion timing from the fitness records, the paired seed and champion medians from `recheck.json` separately,
and the number of completed slots. Each measurement here is one measured call;
`recheck.json` repeats seed and champion three times, interleaved, and reports medians.

**The champion's source is the `code` of `champion.json`** — the text that was measured,
the same as `candidates/<index>/final_candidate.py`. It is not
`candidates/<index>/candidate.py`: that is the proposal as the model wrote it, before the
slot's binding and compile repairs (measured on one champion: 6,944 characters proposed,
7,513 measured). Paste the `champion.json` code into the report, as Step 6b does for the
engine's top program.
