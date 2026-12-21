# Code map

Python never reads this file. It lists every folder and file of the skill:
what it does, its main names, who calls it, and how data flows through a
`tune` run. [architecture.md](architecture.md) gives the short overview.

## Data flow of one `tune` run

```text
launch_tune.sh ──setsid──> config_search.py tune
  cli.main ─> cli._cmd_tune ─> TuneConfig.from_env            (tune_task/settings)
         └──> run_task                                         (tune_task/task.py)
                ├─ _get_resolved_space: knobs x sites x levels (tune_task/space/resolved.py,
                │                                                search_space, heuristic_tiles, kernel)
                ├─ baseline measurement                         (tune_task/worker)
                ├─ run_optuna                                   (tune_task/search)
                │     for each candidate config `cfg`:
                │       prechecks: feasibility and onchip_memory  (tune_task/space)
                │       materialize + patch_impl_source(src, cfg, spec)       (tune_task/patching)
                │       evaluate_candidate: py_compile -> worker -> perf-analyzer (tune_task/worker)
                │       search_ledger.json entry                  (ledger, tune_task/ledger_io)
                ├─ finalist re-measure + delivery test          (tune_task/search/finalist.py)
                ├─ best_impl.py                                 (tune_task/task.py)
                └─ CONFIG_SEARCH_REPORT.md                      (report.py)
```

Names used for the same concept everywhere: `cfg` (one candidate config
dict), `spec` (`KernelInputs`), `tc` (`TuneConfig`), `resolved` (resolved
search space), `src` (whole kernel source text; `text` for a fragment), `span`
(a DEVICE-SPAN in microseconds), `res` (a measurement or result dict), `hw`
(hardware profile).

## Tree

```text
pypto-op-config-search/
├── SKILL.md                      agent workflow
├── pytest.ini                    CPU test settings (testpaths = tests)
├── references/                   Markdown for humans and agents (this file, options, policy, ...)
├── scripts/
│   ├── config_search.py          entry: puts scripts/ on sys.path, calls cli.main
│   ├── launch_tune.sh            detached `tune` launcher (setsid, tune.pid, launcher.log)
│   └── config_search/
│       ├── cli.py                argparse + subcommands
│       ├── console_out.py        echo(): print-identical output through logging
│       ├── kernel.py             triple loading, patch-site discovery
│       ├── search_space.py       knob grids, option levels, resolved space
│       ├── heuristic_tiles.py    port of the compiler's tile heuristic
│       ├── hw_profile.py         selected NPU capability query
│       ├── guided_search.py      guided coordinate search
│       ├── feasibility.py        pre-compile compiler-rule checks
│       ├── ledger.py             search_ledger.json
│       ├── report.py             CONFIG_SEARCH_REPORT.md
│       ├── validation.py         baseline patch equivalence check
│       ├── budget.py, early_stop.py, promotion.py   search control
│       ├── npu_pool.py           one thread per NPU
│       ├── delivery_test.py      the op's own test on the delivered kernel
│       ├── output_compare.py     candidate vs golden within the declared tolerances
│       ├── source_patterns.py    impl patterns the call-site scanner cannot read
│       ├── perf_analyzer_meas.py DEVICE-SPAN through the sibling perf-analyzer
│       ├── fast_measure.py       opt-in fast end-to-end timing and program.json skip
│       ├── quiet_compile.py      opt-in worker log suppression and dump-free config copy
│       ├── stage_times.py        per-stage attempt wall-time breakdown
│       ├── inrepo_worker.py      worker process (python -m config_search.inrepo_worker)
│       ├── paths.py              skill / repo paths
│       ├── full_row.py           traced Vector and Cube extents
│       ├── onchip_memory/        static UB/L0 memory check (package)
│       └── tune_task/            the search itself (package)
└── tests/                        CPU tests; tests/tune_task/ mirrors the package
```

## `scripts/config_search/` modules

| File | Purpose | Main names | Called by |
|---|---|---|---|
| `__init__.py` | Package marker; re-exports `KernelInputs`, `load_kernel`. | — | importers |
| `cli.py` | Parse arguments of `check`, `inspect-space`, `validate-space`, `tune` and run them. Flag groups are added by helpers in the order of `tune --help`. | `build_parser`, `main`, `run` | `config_search.py` |
| `console_out.py` | `echo(*parts, sep, end, err)` writes what `print` would write, through the `config_search.out` / `config_search.err` loggers; the handler looks up `sys.stdout` at each record (console tee, pytest capture). | `echo`, `CurrentStreamHandler` | all modules that print |
| `kernel.py` | Validate the impl/golden/test triple, find wrapper, golden and `make_inputs`, discover patch sites. Holds the ordered site tuple `PATCH_SITES` that `search_space` reuses. | `KernelInputs`, `load_kernel`, `discover_patch_sites`, `PATCH_SITES` | cli, tune_task |
| `search_space.py` | Default knob grids, option levels, per-callsite expansion, the `ResolvedSearchSpace`, search seeds. | `resolve_space`, `build_search_seeds`, `apply_option_level`, `OPTION_LEVEL_*`, `FULL_SEARCH_SITES`, `ALL_PATCH_SITES` | tune_task/space, cli |
| `heuristic_tiles.py` | Python port of `SetHeuristicTileShapes`: Cube L0 score, Vector UB fill; centers tile knobs and gives a ±1 power-of-two neighbourhood. | `heuristic_tile_config`, `score_cube_tile`, `choose_vec_tiles` | search_space, cli |
| `hw_profile.py` | Query selected NPUs for byte capacities and Cube cores. | `query_devices` | heuristic_tiles, tune_task |
| `guided_search.py` | Guided search: one-knob (and paired) coordinate moves from the incumbent before TPE; coordinate classes are built by `_CoordBuilder`. | `GuidedSearch`, `build_coordinates`, `*Coord` | tune_task/search/guided.py |
| `feasibility.py` | Compiler rules checked before compiling (Cube L0/L1, split-K, unroll budget). | `check_candidate`, `FeasibilityContext` | tune_task/space |
| `ledger.py` | Atomic pending/done ledger, status classification of results. | `SearchLedger`, `classify_attempt`, `load_or_create` | tune_task/ledger_io |
| `report.py` | Markdown report, one writer per report section. | `write_task_report`, `convergence_table` | tune_task/task.py |
| `validation.py` | Compare the original kernel with the patched baseline. | `baseline_patch_is_faithful` | cli, tune_task/task.py |
| `budget.py` | Request / unique / NPU / valid-measurement budget account. | `UniqueBudgetAccount` | search drivers |
| `early_stop.py` | Threshold + patience early stop over valid measurements. | `EarlyStopState` | search drivers |
| `promotion.py` | No-regression gate: pick the delivered config. | `pick_best_config` | tune_task/task.py |
| `npu_pool.py` | One sticky thread per device id; atomic job claims. | `run_npu_pool`, `parse_device_ids` | search drivers |
| `delivery_test.py` | Run the op's test file on the kernel about to be delivered (retries when the device is busy). | `run_test_file_retrying` | tune_task/search/finalist.py |
| `output_compare.py` | Compare a candidate's outputs with the golden's: the test's tolerances for every output, NaN / `+inf` / `-inf` checked separately. Generated worker code imports it as `from config_search import output_compare`: keep its path. | `validate_outputs` | generated `_measure.py` (tune_task/worker/templates.py) |
| `source_patterns.py` | Report impl patterns the call-site scanner cannot read: aliased `pypto` imports (error), a tile setter alone in a conditional branch (warning). | `alias_errors`, `conditional_setter_warnings` | kernel.py |
| `perf_analyzer_meas.py` | Load the sibling `pypto-op-perf-tune/perf-analyzer/scripts/analyze_perf.py` (or `PYPTO_PERF_ANALYZER_SCRIPT`) and parse DEVICE-SPAN. Generated worker code imports it as `from config_search import perf_analyzer_meas`: keep its path. | `parse_device_span`, `measurement_provenance` | tune_task/worker, worker program |
| `fast_measure.py` | Opt-in `--fast-measure` / `--fast-pypto` switches: sets `PYPTO_DUMP_E2E_TIME` and `PYPTO_SKIP_PROGRAM_JSON` on search workers (never on finalists) and parses the framework's `AICore End-to-End Time` line. | `apply_fast_measure`, `apply_fast_e2e`, `uses_fast_measure` | cli, tune_task/worker |
| `quiet_compile.py` | Opt-in `--quiet-compile`: sets `ASCEND_GLOBAL_LOG_LEVEL` and writes a worker-local copy of `tile_fwk_config.json` with compile-stage dumps disabled. | `apply_quiet_compile`, `quiet_compile_enabled` | cli, tune_task/worker/run.py |
| `stage_times.py` | Per-stage attempt durations from `[config-search step]` markers and compiler/profiler artifact mtimes (`stage_times.json`). | `collect_stage_times`, `stage_durations` | tune_task/worker/run.py |
| `inrepo_worker.py` | The candidate process: imports the generated program, writes `metrics.json`. Started as `python -m config_search.inrepo_worker`. | `main` | tune_task/worker/run.py |
| `paths.py` | Skill root (`Path(__file__).parents[2]`: keep the file here), scripts dir, perf-analyzer path. | `skill_root`, `scripts_dir` | perf_analyzer_meas, tune_task |
| `full_row.py` | Extents and trip counts per tile call, traced with an `onchip_memory.interp.interpreter.Interp` subclass (`_RowInterp` overrides `ex_for`). | `vec_site_rows`, `loop_trip_counts`, `cube_site_extents` | tune_task/space, guided search |

### `onchip_memory/` (static UB / L0 check, rule `onchip_memory`)

Entry: `check(impl_source, test_source, hw, golden_source)`; `check_ex` also
returns trace info. Nothing is imported or executed: the impl, test and golden
are walked as ASTs by an abstract interpreter.

| File | Purpose |
|---|---|
| `__init__.py` | Exports `check` and `check_ex`. |
| `__main__.py` | `python -m config_search.onchip_memory impl.py [test.py [golden.py]]`: prints violations + info as JSON, exit 1 on a violation. |
| `values.py` | Abstract values: `Sym`/`UNK`, `Dtype`, `Ten`, `Event`, `Mod`, `Fn`, `BYTES`, `TORCH_DT`, the loop context `CTX` (a list mutated in place: never rebind it). |
| `tables.py` | `UNARY`, `BINARY`, `REDUCE`, `OPNAME` op tables. |
| `shapes.py` | Broadcast and matmul shapes, slice sentinels. |
| `builtins.py` | Python builtins on abstract values (`_bi_*`, `BUILTIN_NAMES`). |
| `interp/core.py` | `InterpCore`: state, environments, `emit`, `ev` / `exec_stmt` dispatch (`ev_<node>` / `ex_<node>`, lower-case; a missing handler yields `UNK` or does nothing). |
| `interp/expr.py` | `ExprMixin`: `ev_*` expression handlers, tensor indexing and arithmetic. |
| `interp/calls.py` | `CallMixin`: user functions, methods, host builtins, numpy, torch and pypto calls, each through a name -> handler table evaluated in the original order. |
| `interp/kernel_ops.py` | `KernelOpMixin`: `k_*` kernel ops that record memory events. |
| `interp/stmt.py` | `StmtMixin`: `ex_*` statement handlers, `pypto.loop` tracing (`ex_for`, overridden by `full_row`). |
| `interp/interpreter.py` | `Interp` = `StmtMixin, KernelOpMixin, CallMixin, ExprMixin, InterpCore`. |
| `driver.py` | Load the modules, take shapes from the test's `make_inputs`, trace the kernel (`trace(..., interp_cls=...)`). |
| `features.py` | Per-event features (tile dims, families). |
| `rules.py` | Lower-bound byte needs: reduce, topk, UB ops, Cube L0, Cube alignment. |
| `check.py` | `check_features`, `utilization`, `check_ex`, `check`. |

### `tune_task/`

| Folder / file | Purpose | Main names |
|---|---|---|
| `__init__.py` | Package entry point for configuration search. | `TuneConfig`, `run_task` |
| `task.py` | One full search: resolve space, measure baseline, run Optuna, re-measure finalists, write the best impl and report. `_run_task` is a sequence of step helpers. | `run_task` |
| `util.py` | JSON-safe dump, optional reads, impl hash. | `_dump_json`, `_json_safe`, `_impl_src_for` |
| `bookkeeping.py` | Budget keys, request caps, attempt timeouts, space provenance. | `_budget_key`, `_optuna_n_trials`, `_space_provenance` |
| `settings/constants.py` | Defaults, level presets and measurement backends. | `LEVEL5_FAILURE_HANDLING`, `FULL_SEARCH_SETTINGS` |
| `settings/tune_config.py` | `TuneConfig` dataclass; `from_env(impl=, golden=, test=, output_dir=, **options)` accepts the keywords in `FROM_ENV_OPTIONS` (CLI value, else environment variable, else default), resolved by per-group helpers in a fixed order. | `TuneConfig`, `FROM_ENV_OPTIONS` |
| `console/tee.py` | Tee stdout/stderr into `<out>/console.log` (`_tee_console`, depth counter `_CONSOLE_TEE_DEPTH`). | `_tee_console`, `_append_console` |
| `console/worker_logs.py` | Worker stream capture, root cause, `[config-search step]` parsing, process-group kill, worker env. | `_worker_root_cause`, `_last_worker_step` |
| `patching/tokens.py` | Regexes and bracket/call-span scanners. | `_call_spans`, `_split_top_level` |
| `patching/regions.py` | Scopes, `@jit` function, tile constants, kernel dimensions, site counts. | `scope_regions`, `count_option_setting_sites` |
| `patching/callsites.py` | Parse/format Cube and Vector tile calls. | `identifier_bound_knobs` |
| `patching/materialize.py` | Make implicit options explicit before patching. | `materialize_implicit_options` |
| `patching/patch_sites.py` | Option-level-4 patches: scope, cache policy, combine axis, Cube pass options, tile constants. | `_patch_*` |
| `patching/callsite_values.py` | Impl values of every site, feasibility context, runtime-options rewrite. | `impl_callsite_values`, `feasibility_context` |
| `patching/patch.py` | Apply one config: one step per patch kind, in a fixed order. | `patch_impl_source` |
| `worker/templates.py` | Generated `program.py` / measure module text. | `_program_text`, `_measure_text` |
| `worker/run.py` | Write a candidate, `py_compile`, run the worker subprocess with timeout. | `materialize_candidate`, `run_worker` |
| `worker/evaluate.py` | Patch -> compile -> measure; result record with provenance. | `evaluate_candidate`, `_measure_via_perf_analyzer` |
| `space/history.py` | History rows and value/string codecs. | `enrich_history`, `enumerate_space` |
| `space/prechecks.py` | Candidate source cache, on-chip memory rule, rejection statistics, candidate config. | `_CandidateSource`, `_PrecheckStats` |
| `space/resolved.py` | Resolve the task's space: call sites, tile grids, identifier and heuristic pins, level grids, provenance. | `_get_resolved_space` |
| `ledger_io/reuse.py` | Reuse trials from earlier result JSON of the same task. | `load_reused_trials`, `ReuseBundle` |
| `ledger_io/ledger.py` | Open/resume/finish ledger entries, best-dict helpers. | `_open_search_ledger`, `_finish_ledger_entry` |
| `search/jobs.py` | Evaluation job record, device helpers, evaluator resolution. | `_EvalJob`, `_resolve_evaluator` |
| `search/trials.py` | Per-trial accounting and the stop/budget fields of the driver. | `record_trial`, `stop_and_budget_fields` |
| `search/optuna/codec.py` | Optuna distributions, parameter codec, joint Cube knobs, reused trials. | `_OptunaCodec`, `cube_joint_knobs` |
| `search/optuna/driver.py` | Ask/tell driver: warmup queue, guided search, refinement, TPE; one `_OptunaRun` object per run, one method per phase. | `run_optuna` |
| `search/guided.py` | Builds the guided search's coordinates for a task. | `_make_guided_search` |
| `search/refine.py` | Refinement proposals from the best valid candidates. | `_Refiner` |
| `search/finalist.py` | Finalist re-measurement, noise rounds, delivery test pick. | `_remeasure_finalists`, `_pick_tested` |

`cli.py` uses `TuneConfig` and `run_task` from `tune_task`. Internal helpers
are imported from their defining modules. `task.py` loads the report writer
and the baseline patch check when it needs them.

## `tests/`

Run from the skill folder: `python3 -m pytest -q` (CPU only).

| Path | Covers |
|---|---|
| `conftest.py` | Puts `scripts/` and `tests/` on `sys.path`. |
| `helpers.py`, `fake_search.py`, `guided_drivers.py`, `impl_sources.py` | Shared builders: kernels, `TuneConfig`s, fake evaluators, guided-search drivers, sample impl sources. |
| `tune_task/settings/` | Environment settings, CLI device lists, atomic worker claims. |
| `tune_task/patching/` | Patch sites, identifier resolution, materialize. |
| `tune_task/worker/` | Worker process and timeout handling. |
| `tune_task/ledger_io/` | Result-JSON reuse, compatibility and remaining budget. |
| `tune_task/search/optuna/` | Driver behaviour, patience, checkpoints. |
| `tune_task/task/` | `run_task` end to end. |
| `test_*.py` (top level) | Kernel validation, search and patching, feasibility, ledger and workload identity, perf-analyzer measurement, delivery, output comparison and launcher. The detached-launch test needs Linux `setsid`. |

## Kept long, and why

No function exceeds 50 code lines, nesting depth 4 or cyclomatic complexity
20. These items stay as they are on purpose:

| Item | Size | Reason |
|---|---|---|
| `search_space.resolve_space` | 13 keyword parameters | The search-space resolver and tests pass these arguments by name. |
| `guided_search.GuidedSearch.__init__` | 12 parameters | The guided search's full configuration, built in one place (`tune_task/search/guided.py`). Unchanged. |
| `sys.exit` / `raise SystemExit` in `config_search.py`, `cli.py`, `inrepo_worker.py`, `onchip_memory/__main__.py` | — | Process entry points under `if __name__ == "__main__":` (allowed by G.ERR.11). |
