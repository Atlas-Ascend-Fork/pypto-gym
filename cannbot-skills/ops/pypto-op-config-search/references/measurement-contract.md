# Measurement contract

Read this file when wiring NPU timing. Python does not read it.

This skill does **not** own DEVICE-SPAN. It reuses the existing
`pypto-op-perf-tune/perf-analyzer` skill unchanged.

For every candidate (baseline + search):

1. Inside `with torch.no_grad():`, generate inputs on NPU, run the golden on independent copies of the positional and keyword tensors on NPU, flush the NPU L2 cache via `output_compare.flush_l2_cache()` (reduces a random buffer sized above the active SoC's `L2_SIZE` via `.sum()`, matching `cannbench`; see [platform-profiles.md](platform-profiles.md#l2-cache-flush-constants-by-npu-architecture) for per-architecture `_L2_FLUSH_ELEMS` constants), and call `torch.npu.synchronize()` before launching the kernel.
2. Enable `pypto.set_debug_options(runtime_debug_mode=1)`, run the kernel, call `torch.npu.synchronize()`, and reset `runtime_debug_mode=0` in `finally:`.
3. Validate outputs on-device with `output_compare.validate_outputs`.
4. Load `cannbot-skills/ops/pypto-op-perf-tune/perf-analyzer/SKILL.md`.
5. Run `analyze_perf.py` on `output/output_<ts>/`.
6. Record `device_span_us = max_work_time`. On failure, `device_span_us: null`.

`config_search.perf_analyzer_meas` only loads the same
`analyze_perf.py` functions after the skill has produced metrics, and stamp
provenance. Importing that script is **not** a substitute for invoking the skill.

## `perf_analyzer_meas.py`

Measurement helper — the bridge that loads+reuses the perf-analyzer skill's
committed `analyze_perf.py` (via `importlib`) and calls its
`find_bubble_analysis_log` / `parse_bubble_analysis` /
`calculate_performance_metrics`. **This helper does NOT replace invoking the
perf-analyzer skill**: the agent MUST load the perf-analyzer skill (Read
`cannbot-skills/ops/pypto-op-perf-tune/perf-analyzer/SKILL.md`) and follow its
workflow (run `analyze_perf.py` on each candidate's `output/output_<ts>/` dir)
for every candidate's timing. The helper is a convenience for reading the
span value after the skill has produced the metrics, and for stamping
provenance. Config-level search deliberately does NOT re-implement the
DEVICE-SPAN formula inline.

- `MEASUREMENT_SKILL = "perf-analyzer"` (the skill the agent MUST invoke).
- `MEASUREMENT_BACKEND = "pypto-op-perf-tune/perf-analyzer"`,
  `MEASUREMENT_CONTRACT = "DEVICE-SPAN"`, `MEASUREMENT_OBJECTIVE = "device_span_us"`,
  `MEASUREMENT_ENTRYPOINT_FN = "calculate_performance_metrics"`.
- `perf_analyzer_script_path()`: resolves `analyze_perf.py` via
  `PYPTO_PERF_ANALYZER_SCRIPT` first, then
  `<repo>/cannbot-skills/ops/pypto-op-perf-tune/perf-analyzer/scripts/analyze_perf.py`.
  Raises `FileNotFoundError` (no silent fallback to an inline parser).
- `load_perf_analyzer_module()`: loads+cached the script as an importable
  module (`sys.modules["pypto_perf_analyzer"]`).
- `measurement_provenance()`: dict stamped on every trial + result JSON, with
  `measurement_skill` / `measurement_backend` / `measurement_contract` /
  `measurement_objective` / `measurement_entrypoint`.
- `parse_device_span(output_dir)`: parses `bubble_analysis.log` under
  `output_dir` and returns `device_span_us` (= `max_work_time` over all cores,
  the perf-analyzer's "算子实际执行时间"), `aic_span_us`, `aiv_span_us`,
  `bubble_log_path`, `measurement_artifact_path`, `perf_analyzer_metrics`,
  plus provenance. Raises `FileNotFoundError` when the log is missing (no
  inline fallback).

NPU note: producing `bubble_analysis.log` needs the kernel run on NPU with
`runtime_debug_mode=1` (the worker's job, same path as pypto-op-perf-tune step
2). The parsing half is unit-testable with a synthetic log fixture.
