# Architecture

Python never reads this file.

This skill lives **only** in `cannbot-skills/ops/pypto-op-config-search`
(`SKILL.md`, `scripts/`, `tests/`, `references/`). It does not
ship kernels, TaskSpecs, or YAML case sheets. The caller passes `--impl` /
`--golden` / `--test` / `--output-dir` (any paths). Tuning queries the selected NPUs for their buffer
capacities and Cube core counts. For DEVICE-SPAN,
`perf_analyzer_meas.py` loads the sibling `pypto-op-perf-tune/perf-analyzer`
script (or `PYPTO_PERF_ANALYZER_SCRIPT`).

## CLI

| Subcommand | NPU | Input |
|---|---|---|
| `check` | no | `--impl` `--golden` `--test` |
| `inspect-space` | optional | triple and space flags for the grid, plus `--device-id` for device-specific warmup |
| `validate-space` | optional | same as `inspect-space` |
| `tune` | yes | triple + `--output-dir`. Agents must start it with `scripts/launch_tune.sh` (`setsid`); do not run `tune` in the foreground under an agent Shell. |

There is no `list`, `aggregate`, `pdf`, `xlsx-manifest`, or task-name
positional argument. Search knobs are discovered from the impl, not from YAML.

## Modules

Every folder and file, with callers and data flow: [code-map.md](code-map.md).

| File | Role |
|---|---|
| `cli.py` | Parse args and dispatch (`check`, `tune`, `inspect-space`, `validate-space`) |
| `launch_tune.sh` | Detach `tune` with `setsid` so an agent Shell / `docker exec` timeout cannot kill Optuna. Writes `<output-dir>/tune.pid` and `launcher.log`. Refuses (exit 3, nothing started) while the search in `tune.pid` for the same `<output-dir>` is still running. |
| `kernel.py` | Validate the file triple and discover wrapper / golden / `make_inputs` / patch sites |
| `tune_task/` | The search (package): `settings/` (TuneConfig, defaults), `patching/` (materialize + patch literals), `worker/` (candidate process, measurement), `space/` (resolved space and prechecks), `ledger_io/` (interruptible `search_ledger.json`, JSON resume from `--output-dir`), `search/` (Optuna ask/tell with warmup queue then TPE; guided moves; refinement with late re-tries, Vector group splits and one- or two-knob changes; finalist re-measurement and delivery test), `task.py` (`run_task`) |
| `onchip_memory/` | Static UB / L0 check of a patched candidate (abstract interpreter over the AST; nothing executed) |
| `console_out.py` | `echo()`: console output through `logging`, text identical to `print` |
| `npu_pool.py` | One sticky thread per `--device-id`; atomic claim of warmup vs Optuna ask |
| `ledger.py` | Atomic pending/done search ledger used as the resume source of truth |
| `heuristic_tiles.py` | Python port of compiler `SetHeuristicTileShapes`: Cube L0 score + Vector UB fill. Centers tile knobs and exposes a ±1 power-of-two neighborhood for Optuna. Uses the selected NPU’s buffer sizes and Cube count. |
| `hw_profile.py` | Query each selected logical device and check pool compatibility. |
| `search_space.py` | `DEFAULT_KNOB_GRIDS` × discovered patch sites × per-callsite expansion |
| `perf_analyzer_meas.py` | DEVICE-SPAN via the sibling perf-analyzer skill |
| `inrepo_worker.py` | NPU subprocess used by CLI `tune`. One new process group per candidate; the group is killed when that job ends. |
| `output_compare.py` | Candidate vs golden: the test's tolerances for every output; NaN, `+inf`, `-inf` compared separately. |
| `source_patterns.py` | Comments and string literals are not call sites; aliased `pypto` imports (error) and a tile setter alone in a conditional branch (warning). |
| `report.py` | Per-run JSON / Markdown under `--output-dir` |
| `promotion.py` / `budget.py` / `early_stop.py` | Search control |

Excel, cases YAML, TaskSpec, suite manifests, and aggregate/PDF writers are
not part of this skill.

## Dependencies and CPU tests

Use Python 3.10+ with NumPy. For tuning, install Optuna with
`python3 -m pip install 'optuna>=2.7.0'`. Optuna 2.6.0 introduced
`Study.ask(fixed_distributions)` alongside the existing `Study.tell()`,
but requires NumPy below 1.20, which only supports Python through 3.9.

NPU execution additionally needs
the matching PyPTO, PTO-ISA, CANN toolkit (including its Python TBE platform APIs), Torch and torch-npu environment. The
measurement adapter depends on the sibling perf-analyzer; preserve it when
packaging this skill, or set `PYPTO_PERF_ANALYZER_SCRIPT` explicitly.

Run the CPU suite from this directory with `python3 -m pytest -q`. The
local `pytest.ini` keeps these tests separate from the repository's NPU
integration suite.
