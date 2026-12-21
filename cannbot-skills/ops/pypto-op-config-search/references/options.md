# pypto-op-config-search: caller options

Full catalog of `config_search.py tune` options (SKILL.md lists the common ones). `check` takes the triple. The space commands also accept space options and an optional `--device-id`.

Ask the user which of these they will provide. Only `impl`, `golden`, `test`,
and `output-dir` are required for a tune run.

## Required (tune)

| Option | Default | What it is |
|---|---|---|
| `impl` | none | Path to `<NAME>_impl.py` (`@pypto.frontend.jit` kernel; literals are patched) |
| `golden` | none | Path to `<NAME>_golden.py` (torch reference) |
| `test` | none | Path to `test_<NAME>.py` (one frozen shape; `make_inputs(device)` only) |
| `output-dir` | none | Where candidates, `best_impl.py`, and the report go (inside or outside the repo) |

`check` / `inspect-space` / `validate-space` need only the triple (`output-dir`
is unused).

## Search space

| Option | Default | What it is |
|---|---|---|
| `enable-site` | none | Enable a discovered patch site (repeatable); does not create unsupported sites. |
| `disable-site` | none | Drop a site for this run. Repeatable. Same names as `enable-site`. |
| `materialize-vec` | on | Insert `set_vec_tile_shapes` after each `reshape`/`view`/`squeeze`/`unsqueeze`. `--no-materialize-vec` keeps only the impl's own setters and still searches those. |
| `resolve-identifiers` | on | Rewrite `VEC_M = 16` used as `set_vec_tile_shapes(VEC_M, VEC_N)` into patchable literals. Set off (`no-resolve-identifiers`) to pin those axes and still patch integer literals. |
| `heuristic-tiles` | off | Opt in to a Python SetHeuristicTileShapes neighborhood with adjacent power-of-two tiles; off searches the full grid. Hardware data comes from the selected NPU. |

## Run

| Option | Default | What it is |
|---|---|---|
| `device-id` | `4` | Comma-separated NPU ids (`TILE_FWK_DEVICE_ID` or `PYPTO_OP_CONFIG_SEARCH_DEVICE_IDS`). All selected devices must report the same SoC, buffer capacities and Cube count. On space commands, omit this flag for CPU-only inspection or supply it to include device-specific seeds. One **coordinator thread** per id (ask/tell only). Each candidate still starts a **new compile process group** that is killed when that job ends — same isolation as sequential `tune`. Idle coordinators pull warmup first, else `study.ask` / `tell`. |
| `budget` | `200` | Max **unique valid** NPU measurements, including reused JSON. Invalid compile/golden does not debit. |
| `method-timeout-s` | `86400` | Wall clock limit of the search (24 hours by default). Use the detached launcher so shell cleanup cannot stop it. |
| `worker-timeout-s` | `300` | Wall clock for **one** candidate compile+run. That trial becomes `timeout` (its error names the last step reached, e.g. `kernel call (JIT compile + profiled run)`); Optuna continues. |
| `no-precheck` | off | Compile every proposed candidate. By default a candidate that breaks a known compiler rule is **skipped before compiling** (no NPU time, no budget debit, ledger status `skipped`, Optuna told `inf`): Cube `L0 <= L1` and `L1 % L0 == 0` for m/k/n (`ERR_CONFIG_TILE`), `kL0`/`nL0` multiple of 16, `enable_split_k=True` only on FP32/INT32 matmul outputs (`ERR_PARAM_MISMATCH`), and the unroll budget below. The baseline seed is never skipped. Counts are in `optuna_result.json` → `precheck`. |
| `max-unroll-product` | `256` | Unroll budget of the pre-check: product, over all `pypto.loop` calls, of each loop's largest `unroll_list` factor. Above it most candidates ran past `worker-timeout-s`. The kernel's own unrolling is always allowed. `0` = no limit. |
| `oom-precheck` | on | Also skip candidates whose patched source overflows UB / L0A / L0B / L0C or breaks the dtype-aware Cube alignment, computed statically (`config_search/onchip_memory/`, nothing executed; unresolved shapes never reject). |
| `oom-audit-rate` | `0.05` | Share of on-chip-memory rejects compiled anyway; the outcomes are in `optuna_result.json` → `precheck.audits`. |
| `accept-late-metrics` | on | Keep the measurement of a worker killed at the timeout after it wrote a valid `metrics.json`. |
| `kill-after-metrics-s` | `2` | Kill the worker this long after it wrote `metrics.json` instead of waiting for its runtime teardown. |
| `cube-joint-tiles` | off | Sample each Cube axis as one `(L0, L1)` choice over the pairs the compiler accepts instead of two independent knobs. |
| `finalist-top-k` | `3` | After the search, re-measure this many top candidates and the original kernel and deliver the lowest median (`optuna_result.json` → `finalist`). |
| `finalist-remeasures` | `2` | Extra measurements per finalist (plus its search measurement). |
| `finalist-noisy-extra` | `2` | When any finalist's samples, or the original's, vary by 5% or more (coefficient of variation), every finalist gets this many more measurements before the lowest median is delivered (`optuna_result.json` → `finalist` → `noise_cv`, `extra_rounds`). |
| `delivery-test` | on | Before delivering, run the op's own test file (`python test_<op>.py` when it has a main block, else pytest; the torch golden runs first, every test case) on the finalist with the lowest median. A finalist whose test fails is never delivered: the original kernel's test is run once to check the test can judge here, then the next finalist by median is tested. `optuna_result.json` → `finalist` → `delivery_status` records the outcome: `passed` (the delivered finalist passed), `unverified` (the test could not judge: no test file, no tests collected, or the device busy twice; the pick is delivered and flagged), `original` (the original is the fastest, or every faster candidate failed and the original passed), `blocked` (a finalist failed and the original did not pass either: nothing could be verified, the original is kept), `not_tested` (the test is off). A test that fails to attach to its NPU (`MAP_REG_ADDR_FAILED`, device busy) is run once more after 20 s. Results in `finalist` → `delivery_tests`; logs in `<work>/delivery_test_<label>/delivery_test.log` (first busy attempt: `delivery_test_busy.log`). Needs `--finalist-top-k`. |
| `delivery-fallbacks` | `4` | When every finalist fails the delivery test and the original passes, up to this many further candidates are tried, best first: each must be faster than the original, differ from every failed candidate in three or more knobs, keep a lower median than the original after `--finalist-remeasures` re-measurements, and pass the delivery test. The first that does is delivered (`finalist` → `finalists` rows marked `fallback`). `0` turns it off. |
| `guided-search` | on | Run coordinate moves from the best candidate. Keep improvements above 0.5% DEVICE-SPAN. Moves include unroll, buffering, scheduling, tile constants, and grouped Cube and Vector changes. Identical patched sources reuse prior measurements. Results are in `optuna_result.json` under `guided_search`. |
| `guided-noise-repeats` | `2` | Extra measurements of the baseline (and the warmup's best) that estimate the kernel's noise; a guided move faster by less than `max(0.5%, 2 x noise)` on a noisy kernel is measured once more and kept only when its median stays ahead. Repeats do not use budget slots. |
| `refine-start` | `0.85` | From this share of `--budget` (valid measurements) on, and once the guided search has stopped, one- or two-knob changes of the three best candidates replace TPE samples (structural knobs three times as likely; half the draws prefer the least-measured values). The first proposals are the late re-tries (`--late-retry-max`), then each site a Vector group step moved stepped back alone (at most 6). Counts in `optuna_result.json` → `refine`. |
| `late-retry-max` | `6` | At refinement, retry up to this many full-row Vector, paired Vector, whole-axis or joint Cube, and paired tile-constant moves. Eligible moves timed out or missed the incumbent by at most 5%. Timeouts come first and get twice `--worker-timeout-s`. See `optuna_result.json` under `refine.late`. |
| `joint-tile-pairs` | `3` | The guided search also steps pairs of `*_TILE` module constants together, one grid value each: both up, both down, then one up and the other down; a direction that improves keeps going one diagonal step at a time. At most this many pairs, in source order, right after the single tile-constant steps (log lines `guided: tile pair ...`); a rejected near miss or timeout joins the late re-tries. A joint step can improve the measured span even when each single step regresses. Needs `--guided-search`. |
| `guided-max-sweeps` | `1` | Guided sweeps before TPE; the budget share still applies. |
| `guided-share` | `0.8` | The guided search stops at this share of `--budget` (valid measurements); TPE, told every result, spends the rest. |
| `fast-measure` | off | Search candidates are timed from the framework's `AICore End-to-End Time` line (worker env `PYPTO_DUMP_E2E_TIME=1`, `PYPTO_SKIP_PROGRAM_JSON=1`): no `program.json`, profile JSON, swimlane or `bubble_analysis.log` is written. The line equals the perf-analyzer DEVICE-SPAN. Finalist re-measurements (`finalist_*`) and the delivery test keep the perf-analyzer path on the installed PyPTO, so the delivered kernel's time is still a perf-analyzer number. Needs a PyPTO build with the fast end-to-end patch: `--fast-pypto DIR` (env `PYPTO_OP_CONFIG_SEARCH_FAST_PYPTO`) puts it first on the search workers' `PYTHONPATH`. Trials carry `measurement_path: fast_e2e`. |
| `quiet-compile` | off | Worker environment only: `ASCEND_GLOBAL_LOG_LEVEL=4` and `TILEFWK_CONFIG_PATH` set to a copy of `tile_fwk_config.json` with `dump_source_location`, `dump_pass_time_cost` and `draw_function_graph` false (`config_search/quiet_compile.py`; env `PYPTO_OP_CONFIG_SEARCH_QUIET_COMPILE=1`). `runtime_debug_mode=1` stays on. Each attempt's per-stage wall times are in its `stage_times.json` and in the trial's `stage_times_s`, with or without this option. |
| `keep-attempt-output` | off | Keep compiler `output/` and `__pycache__/` under each `optuna_tNNNN` / `baseline_generated` dir. Default: delete those dirs as soon as **that attempt** finishes (impl + metrics stay). |

## Resume

| Option | Default | What it is |
|---|---|---|
| `checkpoint` | `<output-dir>/search_ledger.json` | Interruptible search ledger. Warmup configs are written as `pending` before any measurement. Terminal statuses: `ok` (DEVICE-SPAN readable), `timeout` (compile/worker timeout), `oom` (compile/run out of memory or cache pressure, including on-chip `TENSOR_MEMORY_ALLOCATION ... exceeds MEM_UB/L0x`), `error` (other finished failure; the row's `error` carries the compiler's own message, e.g. `ERR_CONFIG_TILE \| Invalid L1/L0 relation ...`), `skipped` (rejected by the pre-check, never compiled). `pending` is retried on resume. Missing or empty file starts from scratch. A valid file is used **instead of regenerating warmup** (stderr says so). Corrupt or incompatible identity **refuses to start**. Stdout/stderr (including Optuna's logger) is teed to `<output-dir>/console.log`. |
| `reuse` | on | Reuse compatible result JSON when no usable ledger exists. A matching ledger takes precedence; incompatible identities are not mixed. |
| `fresh` | off | Ignore ledger and result JSON (`--no-reuse`). Overwrites the checkpoint. Baseline is always re-measured. |
| `seed-config` | none | A starting config from another run: a JSON `{knob: value}` object, or an `optuna_result.json` (its delivered finalist's config, else its best config). The knobs that this space has, with a value on its grid, are kept; the rest take the impl's own value and are named in `console.log`. The seed is measured as one more warmup candidate (ledger kind `external`), so a search on a new input shape starts from the settings found on another shape and cannot end below them. The file must exist; it is read when a new ledger is created (a resumed search keeps its own warmup) and it is not part of the resume identity. |

## Early stop

| Option | Default | What it is |
|---|---|---|
| `early-stop-pct` | `0` | Opt-in: stop after this % DEVICE-SPAN improvement plus patience. `0` = spend the full budget. |
| `patience-after-threshold` | `3` | Extra candidates after the % threshold is met. |
| `max-consecutive-non-improving` | `0` | Consecutive non-improving valids before stop. `0` = disabled. |
| `no-early-stop` | off | Disable both early-stop triggers; always run the full `budget`. |

## Optuna

| Option | Default | What it is |
|---|---|---|
| `optuna-seed` | `42` | Sampler seed. |
| `optuna-n-startup-trials` | `2` | TPE random startup trials (raised to at least the number of search seeds). |
| `optuna-multivariate` | off | Multivariate TPE when Optuna supports it. |
| (parallelism) | `--device-id` | Optuna ask/tell with `constant_liar` when the Optuna build supports it. A coordinator that finds a non-empty warmup/pending pool pops from it atomically; otherwise it asks Optuna atomically. `valid + in_flight` is capped at `--budget`. Compile/measure is never reused: new process group per attempt, SIGKILL of that group (including CANN grandchildren) when the attempt finishes. |

## Measurement / cost (leave default unless the user objects)

| Option | Default | What it is |
|---|---|---|
| `measurement-backend` | `perf-analyzer` | Only `perf-analyzer` is supported. |
| `measurement-skill` | `perf-analyzer` | Agent must invoke that skill for DEVICE-SPAN. No inline parser. |
| `npu-cost-usd-per-s` | `0` | USD/s for cost accounting only; not used as the promotion metric. |
| `worker-module` | `config_search.inrepo_worker` | Env `PYPTO_OP_CONFIG_SEARCH_WORKER_MODULE` only (not a CLI flag). |
