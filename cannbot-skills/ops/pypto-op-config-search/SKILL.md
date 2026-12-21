---
name: pypto-op-config-search
description: Tune a prepared PyPTO kernel on Atlas A2/A3 NPUs with guided configuration search and Optuna, using perf-analyzer DEVICE-SPAN and correctness checks. Takes an impl/golden/fixed-shape-test triple; does not translate arbitrary Torch code or target Ascend 950.
---

# PyPTO config-search

Search one kernel's configuration on one or more Atlas A2/A3 (Ascend 910)
NPUs. The implementation drives the search; the agent prepares its inputs,
launches it once, and reads the persisted results.

The default search tunes Cube and Vector tiles, loop unroll, buffering,
scheduling and pass options, cache policies, and tile constants. Every candidate
must satisfy the supplied golden comparison with the same shape, dtype and tolerances.

To test a previously transformed kernel, use the saved implementation and its
matching golden and test files from the [32-shape config-search results](https://gitcode.com/dmitriyt/pypto-config-search-results/tree/main/2026_12_09/config_search_32).

## Required inputs

| Argument | File |
|---|---|
| `--impl` | Existing `<NAME>_impl.py` with a PyPTO JIT kernel |
| `--golden` | `<NAME>_golden.py`, the Torch correctness reference |
| `--test` | `test_<NAME>.py`, one frozen shape and `make_inputs(device)` or `_make_inputs(device)` |
| `--output-dir` | Directory for candidates, checkpoints, `best_impl.py` and reports |

Ask for missing required paths. Respect options already supplied by the
caller and use defaults for unspecified options. The test's input factory
must require only `device`; freeze any shape or seed in the test.
Excel, TaskSpecs and case sheets are not inputs to this skill.

## Common options

| Option | Default | Meaning |
|---|---|---|
| `--device-id` | Environment, otherwise `4` | One NPU ID or a comma-separated list; one worker per device |
| `--budget` | `200` | Unique valid measurements; failed/skipped candidates do not consume the budget |
| `--method-timeout-s` | `86400` | Time limit of the search, in seconds |
| `--worker-timeout-s` | `300` | Compile/run limit for one candidate |
| `--heuristic-tiles` | Off | Opt in to a heuristic tile neighborhood instead of the full grid |
| `--seed-config` | None | Start from another run's settings (`optuna_result.json` or a config JSON), e.g. the same kernel tuned on another input shape |

The full catalog is [references/options.md](references/options.md).
The benchmark protocol uses three separate output directories, one attempt
per directory; the skill tunes one triple per invocation.

## Workflow

1. Run `check`, `inspect-space` and `validate-space` on the supplied triple.
   These commands do not run NPU candidates. Use the same space flags for
   inspection and tuning. `baseline_patch_faithful` must be true.

   ```bash
   SKILL=cannbot-skills/ops/pypto-op-config-search
   python3 "$SKILL/scripts/config_search.py" check \
       --impl NAME_impl.py --golden NAME_golden.py --test test_NAME.py
   python3 "$SKILL/scripts/config_search.py" inspect-space \
       --impl NAME_impl.py --golden NAME_golden.py --test test_NAME.py
   python3 "$SKILL/scripts/config_search.py" validate-space \
       --impl NAME_impl.py --golden NAME_golden.py --test test_NAME.py
   ```

2. Read the sibling `pypto-op-perf-tune/perf-analyzer/SKILL.md` when wiring
   measurement. Timing must use that analyzer: `device_span_us` is its
   `max_work_time`. Python wall-clock measures workflow cost only. Do not
   substitute an inline timing parser. Confirm that the selected devices
   are available before starting a run. Read the pinned [npu-arch runtime
   query guide](https://gitcode.com/cann/cannbot-skills/blob/e3f6d21cccf39eacc6393d23d9bc18c1b03a0d0d/ops/npu-arch/references/npu-arch-guide.md#L203)
   for the device limits used by the pre-check and tile scoring. Pass
   `--device-id` to `inspect-space` for an exact warmup preview.

3. Start long tuning with the supplied detached launcher:

   ```bash
   "$SKILL/scripts/launch_tune.sh" \
       --impl NAME_impl.py --golden NAME_golden.py --test test_NAME.py \
       --output-dir /abs/path/tune_out --device-id 4 --budget 200
   ```

   The launcher uses `setsid` and returns immediately. Do not run long
   `tune` in a foreground agent shell or replace the launcher with `nohup`
   alone: shell cleanup can kill its process group. It refuses a second
   search in the same output directory while its recorded PID is live
   (exit 3). Wait for that search instead of launching another one.

4. When asked for progress, read `console.log` and `search_ledger.json`.
   Candidate `timeout`, `error` and `oom` outcomes are expected. Count them,
   but do not investigate individual failed candidate files, worker logs or
   compiler dumps unless the user asks. A missing whole search process
   with pending ledger rows is a launcher problem.

5. On completion, read `CONFIG_SEARCH_REPORT.md`, `optuna_result.json` and
   `best_impl.py`. Finalists and the original are re-measured; noisy
   finalists get extra rounds, and the selected candidate is checked with
   the operator's own test. A candidate that fails that test is never
   delivered. Promote only a correctness-passing candidate whose measured
   DEVICE-SPAN does not regress against the unpatched baseline. Keep the
   original on regression. Read `finalist.delivery_status` and report
   `unverified` (the test could not judge) and `blocked` (the original
   fails the test here too) as such.

Re-running the launcher on a stopped search resumes its ledger. `--budget`
is the total number of valid measurements, including reused results;
raising it extends a run. `--fresh` overwrites the checkpoint, so use it
only for an intentional restart. A winner applies only to its tested
triple and device.

## References

| Need | Read |
|---|---|
| Components, dependencies and CPU tests | [architecture.md](references/architecture.md) |
| Every folder and file of the code, callers and data flow | [code-map.md](references/code-map.md) |
| Every CLI option and default | [options.md](references/options.md) |
| Search moves, supported sites and invalid candidates | [search-policy.md](references/search-policy.md) |
| Hardware scope, discrete grids and per-NPU L2 flush constants | [platform-profiles.md](references/platform-profiles.md) |
| DEVICE-SPAN contract | [measurement-contract.md](references/measurement-contract.md) |
| Prepare a new triple | [onboarding.md](references/onboarding.md) |
| Interpret persisted reports | [report-format.md](references/report-format.md) |
