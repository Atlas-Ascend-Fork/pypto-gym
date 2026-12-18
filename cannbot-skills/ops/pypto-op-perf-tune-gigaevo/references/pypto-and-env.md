# PyPTO + environment reference (read this before scaffolding)

This file holds the things a model **cannot infer** about PyPTO and this class of
Ascend box. SKILL.md is the orchestration; this is the ground truth. When in
doubt, prefer copy-pasting from here over inventing API.

---

## 0. Environment preflight (run ONCE, fix before doing anything else)

> **⛔ ONE EVOLUTION PER BOX — two only on the operator's explicit request, on two devices.** Never start a
> second `run.py` evolution on your own initiative, **not even pinned to a different NPU**: concurrent
> runs can corrupt each other's device-span measurements through host-side profiler interference.
> Measured on this box with an identical seed file: isolated run
> `span=264 us, aic=258, aiv=254`; the same seed with a second evolution active on another chip
> `span=514 us, aic=2444, aiv=4035`. Span inflates ~2x and the engine sums ~10x, because CANN's
> `PipeUtilization` counters are device/system-scoped, not per-process.
> **Diagnostic:** if `aic_span_us` is roughly 10x `device_span_us`, a concurrent run is polluting the
> measurement. (`aic > span` on its own is normal: both are time windows, and the Cube window can exceed
> the summed-per-kernel device span. `aic` is NOT a sum of per-core busy time.) Serialise runs; if you must overlap, treat in-run fitness as ranking-only and
> re-measure champions serially (n=5) before reporting any number.
>
> **The operator's request is the one exception, and it was measured once.** Two runs on two devices,
> both on the swimlane measurer, their seed measurements overlapping in time: the seeds read
> 1585 and 1598 µs, against 1605 µs for the same kernel measured alone, with `aic` within
> 2% of `span` in both — no shift of the kind above. Evolutions found running on other devices are
> therefore not a blocker once the operator has asked for the overlap; say in the report that the
> run overlapped another, and re-measure its champion alone before reporting the number. Keep the
> diagnostic in view: a CANN-measured run is never overlapped, and the captures a profile-guided
> run takes read the counters that interfere, so another run active during them makes those
> captures diagnostics only.

**No environment configuration is recorded in this file.** Diagnosing and configuring the
PyPTO / CANN / NPU stack belongs to `pypto-pro-environment-check`, which is the skill to run
when any of the gates below fails; the per-SKU hardware numbers belong to the NPU
specification ([`../../pypto-op-perf-tune/shared/npu-memory-arch.md`](../../pypto-op-perf-tune/shared/npu-memory-arch.md)).
What follows is **not** a setup guide: it is the set of preconditions whose outcome a
device-span measurement silently depends on, each stated as a gate that must fail loudly.
Values such as the interpreter, the device id, the PyPTO checkout and the endpoint are
resolved at run time on the target machine and never written down here.

Verify these five first — they are where the hours go.

### 0a. Python + CANN toolchain
These are HARD gates — each must FAIL LOUDLY (non-zero exit), never be swallowed by a pipe or
`|| echo`. Run with `set -o pipefail` and exit on any failure:
```bash
set -o pipefail
# Real interpreter (gigaevo + pypto + torch_npu importable). No interpreter path and no
# venv location is written here. Set GIGAEVO_PYTHON to try your own interpreter first — a
# virtualenv's interpreter, by its own path; otherwise `python3`, then `python`, on PATH:
GIGAEVO_TRY="${GIGAEVO_PYTHON:-}"; GIGAEVO_PYTHON=""
for c in "$GIGAEVO_TRY" "$(command -v python3)" "$(command -v python)"; do
  [ -n "$c" ] && [ -x "$c" ] && "$c" -c "import gigaevo,pypto,torch_npu" 2>/dev/null && { GIGAEVO_PYTHON="$c"; break; }
done
[ -n "$GIGAEVO_PYTHON" ] || { echo "FATAL: no python with gigaevo+pypto+torch_npu importable; set GIGAEVO_PYTHON to the interpreter that has them"; exit 1; }
echo "GIGAEVO_PYTHON=$GIGAEVO_PYTHON"

# Resolve the target NPU ONCE and export it. Every later step — stock-example check,
# baseline verify gate, launch — must read THIS value. Do not
# re-hardcode a device id at any intermediate entry point: a hardcoded 0 silently
# overrides the user's choice and makes the baseline and the run disagree about the chip.
export TILE_FWK_DEVICE_ID="${TILE_FWK_DEVICE_ID:-0}"   # pick a FREE chip: npu-smi info
echo "TILE_FWK_DEVICE_ID=$TILE_FWK_DEVICE_ID"
# CANN toolchain MUST be sourced before any NPU compile, or kernels fail to build:
source /usr/local/Ascend/ascend-toolkit/set_env.sh || { echo "FATAL: cannot source CANN set_env.sh"; exit 1; }
# Require that SOME Ascend device is visible, and record which — do NOT gate on the model
# string. Matching '910' rejects every other Ascend part before the only test that actually
# decides whether this works: the stock-example compile in 0b. Compiler/runtime
# compatibility is the real gate; the device name is just context for the report.
npu-smi info > /dev/null 2>&1 || { echo "FATAL: npu-smi unavailable — no Ascend runtime on this box"; exit 1; }
NPU_MODEL=$(npu-smi info 2>/dev/null | grep -oE '910[A-Za-z0-9]*|310[A-Za-z0-9]*' | head -1)
echo "Ascend device visible: ${NPU_MODEL:-unknown model}"
[ -n "$NPU_MODEL" ] || echo "  (model string unrecognised — continuing; 0b decides compatibility)"
```

### 0b. PyPTO ↔ CANN version match (HARD blocker if wrong)
PyPTO must be on the git branch matching the box's CANN version, or **every**
kernel compile fails (`COMPILE_CODE_FAILED ret=512`, e.g. `no member named
'TPARTARGMIN'`). Verify a stock example compiles **before** trusting anything.
Set `PYPTO_DIR` to your PyPTO checkout; auto-detect it from the installed package
if unset. The package does not say where its examples are — a source checkout keeps
them beside the package directory (`…/python/pypto` and `…/examples`), so the package's
own directory is one level too low — hence the walk up to the directory that holds the
stock example:
```bash
PYPTO_DIR="${PYPTO_DIR:-$("$GIGAEVO_PYTHON" - <<'PYD'
import os, pypto
d = os.path.dirname(os.path.abspath(pypto.__file__))
while not os.path.isfile(os.path.join(d, "examples", "01_beginner", "basic", "basic_ops.py")):
    nxt = os.path.dirname(d)
    if nxt == d:
        raise SystemExit(1)
    d = nxt
print(d)
PYD
)}"
[ -n "$PYPTO_DIR" ] && [ -f "$PYPTO_DIR/examples/01_beginner/basic/basic_ops.py" ] \
    || { echo "FATAL: no PyPTO examples directory beside the installed package — set PYPTO_DIR to a PyPTO source checkout"; exit 1; }
# Keep BOTH signals: the example's own exit status AND the success phrase. Capturing into
# $out discards the status, and `echo "$out" | grep -q` can be killed by SIGPIPE
# (PIPESTATUS 141) under `pipefail`, which turns a PASS into a FATAL.
set +o pipefail
out=$("$GIGAEVO_PYTHON" "$PYPTO_DIR/examples/01_beginner/basic/basic_ops.py" \
    matmul::test_matmul --run_mode=npu 2>&1); rc=$?
set -o pipefail
printf '%s\n' "$out" | tail -3
[ "$rc" -eq 0 ] || { echo "FATAL: stock PyPTO example exited $rc"; exit 1; }
case "$out" in
    *"completed successfully"*) ;;
    *) echo "FATAL: stock PyPTO example did not report success"; exit 1 ;;
esac
```
If it fails with missing `pto::` symbols: the installed pypto is too new for the
box's CANN. Fix = checkout the PyPTO branch or tag that matches the box's CANN
release and reinstall:
```bash
git -C "$PYPTO_DIR" checkout -B compat "origin/<CANN-matching branch or tag>" \
    || { echo "FATAL: could not check out the CANN-matching pypto branch"; exit 1; }
source /usr/local/Ascend/ascend-toolkit/set_env.sh \
    || { echo "FATAL: could not source the CANN toolchain"; exit 1; }
"$GIGAEVO_PYTHON" -m pip install --force-reinstall --no-deps --no-cache-dir "$PYPTO_DIR" \
    || { echo "FATAL: pypto reinstall failed"; exit 1; }
```
`master` is typically AHEAD of every CANN release and will not compile here.

### 0c. LLM endpoint + region + proxy (set correctly or every mutation 403s)
Some boxes sit in a region where the LLM endpoint **blocks certain model families
(403 "not available in your region")** unless routed through an HTTP proxy. Whether
the proxy is needed depends on the endpoint and on local policy.
- The key and the URL it belongs to are the ones saved at installation (SKILL.md
  Step 5a; `bash <skill>/scripts/configure_llm.sh --show` prints them, the key masked).
  If nothing is saved, do not look anywhere else: ask the user, save the answers
  (SKILL.md Step 5a) and stop.
- **Proxy gotcha (critical):** the base env often has an *empty* lowercase
  `https_proxy=` that OVERRIDES the uppercase one and silently disables proxying
  (symptom: startup "model verified" passes the catalog check, but every
  completion 403s). Set **all four**, each to the literal URL (do NOT use
  `$var` self-reference in one `export` — it expands to the old empty value):
  ```bash
  PROXY="http://user:pass@host:port"
  export http_proxy="$PROXY" https_proxy="$PROXY" HTTP_PROXY="$PROXY" HTTPS_PROXY="$PROXY"
  export NO_PROXY="localhost,127.0.0.1,::1" no_proxy="localhost,127.0.0.1,::1"  # keep loopback direct
  ```
- Verify the exact model slug works through the proxy before launching —
  `bash <skill>/scripts/probe_llm.sh reach` (SKILL.md Step 0.5a) asks it through the
  engine's own transport; the block below is the by-hand form, and the one that names the
  proxy explicitly:
  ```bash
  # the saved settings, read as data (never `source`d); shell variables for this probe only.
  # Where they are: the bootstrap recorded it (llm_env) — the same lines as SKILL.md Step 5b.
  LLM_ENV="${GIGAEVO_LLM_ENV:-$(sed -n 's/^ *"llm_env": *"\(.*\)",\{0,1\}$/\1/p' "$GIGAEVO_NPU_ROOT/_runtime/runtime_env.json" 2>/dev/null || true)}"
  [ -n "$LLM_ENV" ] || { echo "FATAL: $GIGAEVO_NPU_ROOT/_runtime/runtime_env.json does not say where the LLM settings are (no llm_env) — re-run scripts/bootstrap_runtime.sh"; exit 1; }
  saved() { { sed -n "s/^$1=//p" "$LLM_ENV" 2>/dev/null || true; } | tail -1 | tr -d "\"'\r"; }
  API_KEY="$(saved OPENAI_API_KEY)"
  ENDPOINT_URL="$(saved OPENAI_BASE_URL)"
  curl -sS --fail-with-body --proxy "$PROXY" "$ENDPOINT_URL/chat/completions" \
    -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
    -d '{"model":"<slug>","messages":[{"role":"user","content":"reply OK"}],"max_tokens":800}'
  ```
  Reasoning models need a real `max_tokens` (>=~500) or they 400.

### 0d. Storage (disk-only)
This build uses `storage=disk` (the default) — no Redis. Each run is self-contained
under its Hydra output dir `outputs/<date>/<time>/`; there is no DB to pick, clear, or
flush. Inspect a finished/running run with `gigaevo -r outputs/<date>/<time> top -n 3` / `trajectory` (`status` is Redis-only).

---

### 0e. Dependency guard — the triple is what the bootstrap recorded
The framework's pins can conflict with the host NPU stack and break the box: `numpy>=2.0`
against the `1.26.x` that `torch_npu` requires is the observed case. A broken `torch_npu`
costs more than the entire tuning run, and the failure arrives later, far from the install.
Only Step 0's `scripts/bootstrap_runtime.sh` installs the runtime: editable and without
dependencies, then `runtime/requirements-npu.txt` one entry at a time, refusing any
resolution that would move numpy, pandas or torch. Do not `pip install -e .` by hand: with
its dependencies it resolves the framework's pins against the NPU stack. Use the
interpreter resolved in 0a — `"$GIGAEVO_PYTHON"`. Do not substitute another `python`: a
different environment answers a different question than the one that will run GigaEvo.
```bash
# 1. The triple must import, and this check must FAIL LOUDLY if it does not:
"$GIGAEVO_PYTHON" -c "import torch, torch_npu, numpy; print(torch.__version__, numpy.__version__)" \
    || { echo "FATAL: torch/torch_npu/numpy do not import — re-run scripts/bootstrap_runtime.sh (SKILL.md Step 0)"; exit 1; }

# 2. …and be what the bootstrap recorded (deps in _runtime/runtime_env.json): something
#    that moved one of them since is a failed preflight, whatever else it fixed.
"$GIGAEVO_PYTHON" - "$GIGAEVO_NPU_ROOT/_runtime/runtime_env.json" <<'PY' || exit 1
import json, sys
from importlib.metadata import version

try:
    recorded = json.load(open(sys.argv[1]))["deps"]
except (OSError, ValueError, KeyError):
    sys.exit(f"FATAL: {sys.argv[1]} records no dependencies — re-run scripts/bootstrap_runtime.sh (SKILL.md Step 0)")
moved = [
    f"{name}: recorded {recorded[name]}, now {version(name)}"
    for name in ("numpy", "torch", "torch_npu")
    if recorded.get(name) and version(name) != recorded[name]
]
sys.exit("FATAL: the NPU-critical triple changed since the bootstrap — something moved it:\n  " + "\n  ".join(moved) if moved else 0)
PY
```
Treat any change to the `numpy` / `torch` / `torch_npu` triple as a failed preflight.

## 1. PyPTO op API — look it up, do not reproduce it here

**The PyPTO framework manual is the authority for every operator signature, and this
document deliberately does not mirror it.** A copy here would drift against the installed
build and start contradicting it. Resolve the API at scaffold time instead:

- `pypto-docs-search` — the per-API doc index
  ([`../../pypto-docs-search/references/api-index.md`](../../pypto-docs-search/references/api-index.md)),
  resolving to `$PYPTO_DEVKIT_DIR/docs/api/tensor_api/<class>/<name>.md` when the devkit
  is present and to the online `_sources` tree when it is not.
- `pypto-api-explore` — for "does this operator exist on this build, and with which
  signature", which is the question that matters before writing a kernel.

Only the facts that are NOT in the manual are kept here, because they are properties of
*this* scaffold rather than of PyPTO:

- **Tile legalizer (ships with the gigaevo-npu runtime, not with PyPTO):**
  `from gigaevo.npu.tile_helpers import cube_tile, vec_tile` →
  `set_vec_tile_shapes(*vec_tile(1, D, dims=out.shape))`. It snaps a desired tile to a
  legal one for the device: the alignment and K-divides rules, the Cube buffers (L0A, L0B,
  L0C) for a Cube tile, and the UB for the live tensors of a vector tile. Its numbers are
  read from PyPTO's own hardware spec — the INI PyPTO ships in `<pypto package>/lib/configs/`,
  one per SoC family, chosen for the device by `find_soc_spec` in that module; none of them
  is a constant. `python -m gigaevo.npu.tile_helpers --spec` prints the file and its
  numbers, and the `task_description.txt` template carries that output (SKILL.md). Checked on the
  compiler of one device: a Cube tile above L0A, L0B or L0C is rejected (`exceeds MEM_L0A size [...]`,
  and the same for L0B and L0C) at exactly the numbers of the spec file, and every tile the legalizer
  returned for those asks compiled and ran. What it does not bound: a tensor the compiler keeps whole,
  and the Cube L1.
- **Verify existence before use.** An operator the manual does not list for the installed
  build must not be invented; derive it instead (for example an activation from the
  primitives the build does provide). A kernel referencing a non-existent operator fails
  at trace time and the mutant is scored invalid, which wastes a device slot.
- **A `@jit` kernel cannot call another `@jit` kernel** — dispatch in plain Python.
- **Non-tensor parameters (floats) must come AFTER every `pypto.Tensor` parameter** and be
  passed as keyword arguments from `call_kernel`.
- **Never set `debug_options` on the jit decorator.** `runtime_debug_mode` writes C `printf`
  output into the worker pipe and the evaluation dies with `OutputTooLarge`. This is a
  constraint of the measurement harness, not of PyPTO. An unknown `pass_options` /
  `runtime_options` key surfaces as `IndexError: map::at` from C++ at the first call, so
  check the key against the manual rather than guessing.

---

## 2. Kernel templates

### 2a. Single kernel (e.g. matmul). `entrypoint()` returns `(make_inputs, call_kernel)`.
```python
import os
import pypto, torch
import torch_npu  # noqa: F401  registers the npu backend; MUST be at module top

global_run_mode = pypto.RunMode.NPU

@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
def matmul_kernel(a: pypto.Tensor([], pypto.DT_FP32), b: pypto.Tensor([], pypto.DT_FP32),
                  out: pypto.Tensor([], pypto.DT_FP32)):
    pypto.set_cube_tile_shapes([32, 32], [64, 64], [64, 64])
    out[:] = pypto.matmul(a, b, pypto.DT_FP32)

def entrypoint():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
    torch.npu.set_device(device_id); device = f"npu:{device_id}"
    def make_inputs():                       # FROZEN — never mutate
        g = torch.Generator(device=device).manual_seed(0)
        a = torch.randn(4096, 4096, dtype=torch.float32, device=device, generator=g)
        b = torch.randn(4096, 4096, dtype=torch.float32, device=device, generator=g)
        out = torch.empty(4096, 4096, dtype=torch.float32, device=device)
        return {"a": a, "b": b, "out": out}
    def call_kernel(inputs):                 # MUTABLE — what evolution optimizes
        matmul_kernel(inputs["a"], inputs["b"], inputs["out"])
        torch.npu.synchronize()
        return inputs["out"]
    return (make_inputs, call_kernel)
```

### 2b. Fused / multi-kernel op — `call_kernel` runs the WHOLE pipeline.
Use this shape whenever the INPUT file defines >1 `@jit` kernel that chain into one
result (one kernel's output tensor is the next kernel's input). Do NOT pick one kernel
— run them in order. **Take the kernels, shapes, ops, and chain order from the input op
file; this is a structural template, not an op to copy.**
```python
import os
import pypto, torch
import torch_npu  # noqa: F401   registers npu backend; MUST be at module top

global_run_mode = pypto.RunMode.NPU

# ---- one @pypto.frontend.jit kernel per stage, lifted from the INPUT op file ----
# @pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
# def stage1(...): ...     # e.g. a GEMM (Cube)        -> writes an intermediate
# @pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})
# def stage2(...): ...     # e.g. a reduce/elementwise epilogue (Vec) -> writes out

def entrypoint():
    device_id = int(os.environ.get("TILE_FWK_DEVICE_ID", "0"))
    torch.npu.set_device(device_id); device = f"npu:{device_id}"
    def make_inputs():                          # FROZEN
        g = torch.Generator(device=device).manual_seed(0)
        # real inputs at the op's shape, PLUS one preallocated scratch buffer per
        # stage hand-off, PLUS the final output buffer:
        # ... = torch.randn(..., dtype=torch.float32, device=device, generator=g)
        # scratch = torch.empty(...); out = torch.empty(...)
        return {"...": ..., "scratch": ..., "out": ...}
    def call_kernel(inputs):                    # MUTABLE — evolution optimizes this
        stage1(inputs["..."], inputs["scratch"])
        stage2(inputs["scratch"], inputs["out"])
        torch.npu.synchronize()
        return inputs["out"]
    return (make_inputs, call_kernel)
```
Rules: preallocate EVERY intermediate in make_inputs (allocating inside call_kernel
pollutes timing); the `golden.py` `build_golden` composes the per-stage math in pipeline order
and must match the kernels EXACTLY (including any approximation the kernels use — e.g. a
sigmoid-GELU, not erf-GELU). Optimization may tune any stage's tiles AND fuse stages; the
dominant cost (often a GEMM) is the biggest lever.

### 2c. DEVICE-SPAN worker contract — use the SHARED measurer (do NOT write a per-problem `_measure.py`)
The problem dir ships only `golden.py` (`build_golden(inputs)`); it does **not** contain a
`_measure.py`. Measurement is the shared, general measurer
`gigaevo.npu.pypto_devspan.PyptoDevspanMeasurer` (or `...pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer`
— the CANN-only option, below), which `pipeline=pypto_tune` wires as the `worker_side_eval`, bound to this
problem's `build_golden` + tolerance (`config/pipeline/pypto_tune.yaml`). The engine calls
`entrypoint()` itself and passes the measurer its RETURN VALUE, so **`payload` IS the
`(make_inputs, call_kernel)` tuple** — the measurer imports/execs nothing. You only author
`golden.py`; never re-implement or scaffold a `_measure.py`. The profile-guided search
(`pypto_profile_guidance=on`) scores its candidates through the same worker path with the same
measurer object, so `payload` means the same thing there.

Fitness is the **on-device device span** (PyPTO profiler swimlane), not host wall-clock.
The shared measurer implements six load-bearing details (do not try to re-create them):
  1. `pypto.set_debug_options(runtime_debug_mode=1)` is set BEFORE the first kernel call
     (instrumentation is baked at first compile; a debug-off first call → empty swimlanes).
  2. fd 1/2 are `os.dup2`-redirected to a temp file around the call (C-printf would else
     corrupt the worker's response pipe → `OutputTooLarge`).
  3. exactly ONE MEASURED profiled call, preceded by (a) the on-device golden,
     (b) `pypto_warmup_iters` unmeasured warm-up calls (default 2, never below 1 — the
     measurers' one warm-up variable; the first absorbs the JIT compile; the
     instrumented binary is ~16 s/call), (c) an L2 flush (random fp32 buffer of 2x the
     device's L2 — fill + sum + del; see detail 7 for sizing and the
     MUST-CHECK rule), and (d) deletion of all swimlane files produced by
     (a)-(c). NO read-commits of golden/warmup outputs — the flush evicts dirt
     regardless of what left it. Each profiled exec writes its own
     `output_<ts>/` dir and REWRITES its merged_swimlane.json; the
     seen-snapshot makes the parse read only what the MEASURED call writes.
  4. `TILE_FWK_OUTPUT_DIR` points at a fresh temp dir; parse every `merged_swimlane.json`.
  5. device_span = sum of per-kernel spans; AIC = Cube engine span, AIV = Vec engine span.
  6. empty swimlane (no AIC/AIV tasks) → `is_valid=0` (a pure-Torch bypass is invalid).
  7. cache-state protocol — L2 FLUSH, not read-commits: on this L2 the measured
     call's span depends on how many DIRTY victim lines it evicts (each dirty
     eviction = an HBM write-back inside the window). The measurer therefore runs
     an L2 flush before the measured call: allocate a random fp32 buffer sized
     2x the device's L2, never below 384 MB (the measurer reads the L2 from the
     `l2_bytes` that bootstrap_runtime.sh records in
     `<runtime>/_runtime/runtime_env.json`, and without a record from the platform
     description the CANN toolkit names for the device itself, `[SoCInfo] l2_size` —
     there is no host query),
     `.sum()` it under `torch.no_grad()` (`sum` is an autograd op; the flush must
     not build a graph), then `del` — the fill dirties every line (evicting all prior
     dirt, write-backs paid by the flush), the sum re-reads it, and the timed
     call then evicts only clean victims. Measured, on the box this was measured
     on: 562-571 us without flush vs 482-494 us with flush (apply_adam,
     reproducible across that box's NPUs; the same seed reads 1.55-1.6 ms on an
     Ascend 910B4 — a box's reference is its own seed, measured alone, never a
     span quoted here, §0). Device-wide
     syncs do NOT flush (pure ordering); H2D copies leave no measurable L2
     footprint. No L2 size is looked up by SKU name or typed from a document:
     bootstrap_runtime.sh reads it from the platform description the CANN toolkit
     names for the device (`platform_config/<device>.ini`, `[SoCInfo] l2_size`),
     records `l2_bytes` and that file in runtime_env.json, and where no description
     states it stops on a question: ask the user for the size and where it comes
     from, and re-run with `GIGAEVO_L2_BYTES` and `GIGAEVO_L2_SOURCE`. PyPTO's spec
     files are not asked for the L2: they are one per family, and the chips of a
     family do not all share one L2.

What the measured call counts, in the engine and in the profile-guided search alike:

- **Only the candidate's `@jit` kernels.** A swimlane is written only by a PyPTO `@jit`
  kernel, and that is all the swimlane measurer sees. An eager torch-npu op called beside
  them is invisible to it (detail 6 rejects the pure-Torch bypass; work hoisted out of a
  `@jit` kernel into an eager op is simply not measured — never credit it as a saving).
- **No data generation.** `make_inputs()` runs, and the golden is computed, before the
  warm-ups and the measured call. Neither is ever inside the window.
- **No stale write-backs.** The flush (detail 7) runs right before the measured call and
  outside the window: repeated calls with no consumer leave their outputs dirty in L2, the
  flush evicts them and pays their write-backs, and the measured call evicts only clean
  lines.

**One measurer per run.** The two cannot work simultaneously (debug mode is fixed at a
kernel's first compile), so the baseline gate and the whole run score with exactly one:
the swimlane measurer, the default. CANN is the fallback, taken only when that measurer
fails on the kernel — PyPTO's profiler does not work on it (§5.3) — and then the kernel is
tuned with the engine (`pypto_profile_guidance=off`).

**The CANN-only option** — `pypto_measurer_target=gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer`
on the launch line — replaces the swimlane measurer with `PyptoDevspanDynamicMeasurer` for
every evaluation. It keeps the same hygiene under `torch_npu.profiler`: inputs and golden
first; `pypto_warmup_iters` unprofiled calls (default 2, never below 1: the first compiles the
kernel; the last one's output is checked); an unprofiled L2 flush; then ONE profiled call,
the profiling window being the profiler context alone. The window over that call's compute
kernels is the device span. It counts every compute kernel on the device, eager torch-npu
ops included, so work moved out of a `@jit` kernel into an eager op still shows up — and a
rewrite with no PyPTO kernel is not rejected by it. It never enables `runtime_debug_mode`:
the kernel is compiled and run un-instrumented, so STATIC and DYNAMIC kernels are timed
alike, and it produces no swimlane. It is the pipeline's `worker_side_eval`, so the baseline
gate and the engine follow the choice together — the profile-guided search is never
launched on it; the two measurers' numbers are
not interchangeable, and the baseline gate must use the same one (§3).

**Debug mode.** `runtime_debug_mode=1` is what makes PyPTO write swimlanes, and it is
switched on only where a swimlane is wanted: inside the swimlane measurer and inside the
PyPTO capture worker of the profile-guided search, each in its own process, and off again
when that is done. Under the CANN-only option no fitness worker enables it — there is
nothing to disable. The two measurers never share a process for the same kernel, because
instrumentation is fixed at the kernel's first compile: compiled instrumented, a call is
the slow instrumented one; compiled clean, the kernel never yields a swimlane.

Return dict: `is_valid`, `fitness = 1e6/device_span_us`, `device_span_us`, `aic_span_us`,
`aiv_span_us`, `max_abs_error`. Nothing else is measured: no wall-clock, no host-overhead.
`validate.py` is the one-liner `def validate(payload): return (payload, None)`.
`metrics.yaml` needs exactly one `is_primary: true` spec (`fitness`); see SKILL.md Step 4.

---

## 3. Hard verify gate — run the baseline through the worker BEFORE launching

A scaffold that doesn't compile wastes the whole run. After writing the problem dir,
drive the seed program through the REAL exec_runner worker (same path evolution uses)
and require `is_valid=1.0`:
```bash
"$GIGAEVO_PYTHON" - <<'PY'
import asyncio, importlib.util, math, os, sys
from pathlib import Path
PROB = Path("problems/<NAME>").resolve(); sys.path.insert(0, str(PROB.parent.parent))
# The problem ships golden.py (build_golden), NOT a per-problem _measure.py: the SAME shared
# device-span measurer that pipeline=pypto_tune wires as worker_side_eval is used here, bound to
# this problem's golden — so the gate exercises the exact scoring path evolution will use.
gs = importlib.util.spec_from_file_location("golden", PROB/"golden.py")
g = importlib.util.module_from_spec(gs); gs.loader.exec_module(g)
from gigaevo.npu.pypto_devspan import PyptoDevspanMeasurer   # CANN-only option: pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer
from gigaevo.programs.stages.python_executors.wrapper import run_exec_runner, ExecRunnerError, default_exec_runner_pool
# pypto_reference_baseline is REQUIRED here to match pipeline=pypto_tune, which passes it (see
# config/pipeline/pypto_tune.yaml). Omitting it leaves the make_inputs fingerprint gate
# INACTIVE, so this would not be the same scoring path after all — and a baseline whose
# make_inputs cannot be fingerprinted would pass here and only fail later at run start.
measurer = PyptoDevspanMeasurer(
    golden=g.build_golden, atol=<atol>, rtol=<rtol>,
    pypto_reference_baseline=str(PROB/"initial_programs"/"baseline.py"))
code = (PROB/"initial_programs"/"baseline.py").read_text()


def _device_id():
    """Preflight 0a exports this. Fail with an instruction, not a bare KeyError, if the
    gate is run in a shell that did not inherit it."""
    dev = os.environ.get("TILE_FWK_DEVICE_ID")
    if dev is None:
        print("FATAL: TILE_FWK_DEVICE_ID is unset — run preflight 0a first, or export it")
        sys.exit(1)
    return dev


def _failures(v):
    """A worker that RETURNS is not a baseline that PASSED: is_valid=0 raises nothing."""
    bad = []
    if v.get("is_valid") != 1.0:
        bad.append(f"is_valid={v.get('is_valid')!r}, need 1.0")
    fit = v.get("fitness")
    if not (isinstance(fit, (int, float)) and math.isfinite(fit) and fit > 0):
        bad.append(f"fitness={fit!r}, need finite and > 0")
    span = v.get("device_span_us")
    # math.isfinite matters: `inf > 0` is True and `nan + 0 <= 0` is False, so a bare
    # comparison accepts both an infinite span and a NaN engine span.
    if not (isinstance(span, (int, float)) and math.isfinite(span) and span > 0):
        bad.append(f"device_span_us={span!r}, need finite and > 0")
    engines = [v.get("aic_span_us"), v.get("aiv_span_us")]
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in engines):
        bad.append(f"aic/aiv spans must be finite and >= 0, got {engines!r}")
    elif sum(engines) <= 0:
        bad.append("aic_span_us + aiv_span_us == 0, so no real on-device work ran")
    return bad


async def main():
    try:
        v, _, _ = await run_exec_runner(code=code, function_name="entrypoint",
            worker_side_eval=measurer, python_path=[PROB],
            # materialize_source=True is REQUIRED and matches what pipeline=pypto_tune sets:
            # it writes the real user_code.py and keeps annotations as objects, so PyPTO can
            # read the function source and classify Tensor params via the annotation's
            # `to_tensor`. Without it you get source_exists=False / annotation_type=str and
            # the gate is NOT the same path evolution uses (it can fail on that alone).
            materialize_source=True,
            # Pass the RESOLVED device through. env_updates overrides the inherited
            # environment, so a literal "0" here sends the baseline to chip 0 while the
            # real run uses the user's chip — the two stop being comparable.
            env_updates={"TILE_FWK_DEVICE_ID": _device_id()},
            # The first call compiles the kernel; a kernel with a lot of compilation work
            # can compile for minutes. This is the fitness budget the run itself allows.
            timeout=900, cwd=Path.cwd())
    except ExecRunnerError as e:
        print("BASELINE FAILED (worker error):\n", e.stderr[-2000:])
        return 1
    finally:
        # The pooled worker outlives the measurement. End it while the loop still runs:
        # finalized after asyncio.run() has closed the loop, its transport prints a
        # harmless "Event loop is closed" traceback that reads like a failure of the gate.
        await default_exec_runner_pool().shutdown()
    bad = _failures(v)
    if bad:
        print("BASELINE FAILED:", v)
        for b in bad:
            print("  -", b)
        return 1
    print("BASELINE OK:", v)
    return 0


sys.exit(asyncio.run(main()))
PY
```
Expect `is_valid: 1.0`, a finite fitness, AND `device_span_us > 0` (with
`aic_span_us + aiv_span_us > 0`). The gate runs the whole measurement protocol — the compile
inside the first call, two instrumented warm-ups and the measured call (~16 s per
instrumented call) — so a kernel with a lot of compilation work can take minutes to pass
it; that is normal, not a hang. A zero device span means the swimlane was empty: check
that `runtime_debug_mode=1` is enabled before the first call, that fd 1/2 are redirected,
and that the baseline does real `@jit` work (not an eager-Torch path). If the baseline
fails to compile, fix the kernel/ops/tolerance (consult §1) before launching.

With the CANN-only option the gate must use the same measurer as the launch line: take
the import and the class the comment above names, so the baseline is scored the way the
run scores every candidate. This gate is also where a switch is decided: a worker that
died with the profiler crash (`CACHE_RELOC`, §5.3) says PyPTO's profiler cannot trace this
kernel. Do not debug the profiler — switch the gate and the run to CANN.

---

## 4. Launch

The mutation LLM is the one saved once at installation (SKILL.md Step 5a) and supplied by
the operator, not by this skill: an OpenAI-protocol endpoint your deployment approves,
with the model passed as `model_name=<slug>`. The key and its URL are in the repo-root
`.env` (`OPENAI_API_KEY`, `OPENAI_BASE_URL`) — written there by the skill's LLM block,
from the saved settings. Some endpoints are region-blocked on this class of box and need
the HTTP proxy below — verify the slug returns 200 before launching rather than assuming.
This skill neither mandates nor endorses any particular model or vendor.

`run.py` is the launcher for both modes and takes the same arguments either way. The engine
block is SKILL.md Step 5b's; its `pypto_profile_guidance=off` is **required**, because the
pipeline's default `on` makes `run.py` run the profile-guided search instead
(`profile-guidance.md`). Run the LLM block of SKILL.md Step 5b before it, in the same shell
call: it writes the saved key and URL into the `.env`, builds `llm_args` and prints the LLM
of this run. There is no second engine command here — one block, in SKILL.md, so the two
cannot drift.

What this section adds is the one thing the environment may need in front of that block,
and only when preflight 0c found the endpoint region-blocked:

```bash
# ONLY on a box where the endpoint is region-blocked (0c). All four variables, each to the
# literal URL — not `$PROXY` self-references in one export, and never an empty one, which
# silently disables proxying. On a box with direct access export NONE of them: a proxy that
# does not exist fails every request.
PROXY="http://user:pass@host:port"
export http_proxy="$PROXY" https_proxy="$PROXY" HTTP_PROXY="$PROXY" HTTPS_PROXY="$PROXY"
export NO_PROXY="localhost,127.0.0.1,::1" no_proxy="localhost,127.0.0.1,::1"
# … then the engine block of SKILL.md Step 5b, in this same shell (it checks `llm_args` itself).
```
- `llm=api` is the generic OpenAI-protocol preset — any endpoint — and sets
  `structured_output_method=json_schema`: a strict JSON-schema response format, which the
  endpoint enforces (SKILL.md Step 0.5a, the shape of an answer; an endpoint that has none
  takes `LLM_STRUCTURED_OUTPUT_METHOD=function_calling` in front of the LLM block). The
  model (`model_name`), the reasoning effort
  (`llm_reasoning_effort`: `low` by default in both modes — the engine takes the saved
  effort, the profile-guided search `low` whatever is saved) and the completion budget (`max_tokens`) are
  launch-line knobs, filled from the settings saved at installation (SKILL.md Step 5a).
  The endpoint is `OPENAI_BASE_URL` from the repo-root `.env`; `llm_base_url=<endpoint
  base URL>` joins `llm_args` only when the user gave the endpoint in the conversation,
  for that run, and is left out otherwise.
- `pypto_static_shapes` — **not passed; on by default.** The engine declares every dynamic axis
  of a mutant's kernel signature static before the child compiles (`gigaevo.npu.static_shapes`,
  SKILL.md Step 5b); `pypto_static_shapes=false` gives the compiler the model's code as it wrote it
  (with it on, and the legalizer's Cube budgets: one low-effort run on one kernel sent 23 mutants to
  the device, 8 compiled and ran, 7 were valid, the best 5.93×; not one valid of 73 before).
- `GIGAEVO_RECYCLE_WORKER_PER_TASK=1` — **required for PyPTO tuning.** Runs each
  mutant compile+measure in a FRESH exec_runner worker process instead of a pooled,
  long-lived one. Without it the pypto C++ runtime accumulates process-global state
  and marks VALID mutants invalid (see §5, hazard 1). Non-negotiable for this pipeline.
- `stage_timeout=1800 request_timeout=1200` — bounds an evaluation stage. The bound must
  sit above an honest evaluation, whose cost is the first call's compile: a kernel with a
  lot of compilation work can compile for minutes (see §5, hazard 2) — on one kernel the
  engine's mutants compiled for 1132–1137 s, and every one of them was lost at 900; in a later
  low-effort run on that kernel one mutant's program stage took 1643 s, and one more was cut at
  1800 s, still compiling.
  `stage_timeout=300` is the fast-box alternative only (SKILL.md Step 5b).
- `max_concurrent_dags=1` keeps NPU measurement **serial** = clean, comparable
  timing (do NOT raise it for a timing run).
- `max_in_flight=8` (the block's `MAX_IN_FLIGHT`) + leaving `llm_max_concurrent` UNSET
  lets the endpoint generate mutations in parallel (full throttle). A key that serves
  fewer requests at once than the fan-out takes a lower `MAX_IN_FLIGHT` in front of the
  LLM block (SKILL.md Step 0.5a, the probe) — `1` for one that serves a single request.
  `llm_max_concurrent` is not the setting for that: its cap sits inside the call, the
  wait for a slot counts against `stage_timeout`, and a slow call plus a wait outlives it.
- Monitor (disk backend — `-r` takes the run output DIR): `gigaevo -r outputs/<date>/<time> top -n 3` (`status` is Redis-only)
  and `tac <log> | grep -Fm1 '[eta]'` (`-F`: the brackets are literal, an unescaped
  `'[eta'` is an invalid regex and grep exits 2). Healthy = mutants climbing, `invalid_rate` < ~0.6,
  best_fitness above sentinel(0).

---

## 5. Known runtime hazards (fold into every run)

These are reproducible platform behaviours, not scaffold bugs. The two launch flags
in §4 exist because of hazards 1 and 2; hazards 3 and 4 are invariants the scaffold
must uphold. Each was observed on an Ascend 910-series part; which part and which CANN
build a given run used belongs in that run's own report, not in this file, so re-confirm
a hazard on your target rather than assuming it transfers.

### 5.1 Persistent-worker C++ runtime corruption → FALSE invalids (require `GIGAEVO_RECYCLE_WORKER_PER_TASK=1`)
The exec_runner uses a POOL of persistent worker subprocesses. A single worker that
compiles+profiles many DISTINCT kernels in one process accumulates corrupt pypto C++
runtime state (`libtile_fwk_runtime.so` `DeviceExecuteContext` relocation cache) —
surfacing as `CACHE_RELOC` errors or a spurious `F00003 "function nested is not
allowed"` on kernels that contain NO nested functions. These are FALSE failures: the
SAME kernel source in a FRESH process compiles, validates, and measures correctly.
Impact: a fast-compiling kernel recorded **~90% of mutants invalid** (48/53), almost
all spurious; slower kernels showed a milder ~26–35% (state accumulates more slowly).
There is no exposed pypto API to clear this state (`reset_options()` resets config
only). **Fix: run each mutant in a fresh worker via env `GIGAEVO_RECYCLE_WORKER_PER_TASK=1`**
(a launch-time env var — put it in the global-env of the launch command). This
eliminates the corruption. A high `invalid_rate` that survives despite valid-looking
generated code is the signature of this hazard — check the flag is set.

### 5.2 Compile hang → 1 h stalls (guard with `stage_timeout`)
A pathological mutant compile can block for the FULL `stage_timeout` (default 3600 s),
stalling the DAG for an hour on one bad mutant, so bound it on the launch line. What an
honest evaluation costs is its first call's compile: for a kernel with a lot of
compilation work that can be minutes — sometimes past the bound, which then shows up as a
timeout — while the warm-ups, the flush and the measured call are quick next to it. The
number of calls is not what takes the time. So the bound must sit above the honest compile
time of the kernels being tuned: the launch line uses `stage_timeout=1800`, and
`stage_timeout=300` is only for a box and kernels known to compile fast. (Under the
swimlane measurer, the three instrumented calls add ~16 s each.)

### 5.3 Profiler × dynamic-shape SEGFAULT (observed on SOME kernels) → prefer STATIC, else use the CANN-only option
On **some** kernels/configs, enabling the PyPTO swimlane profiler (`runtime_debug_mode=1`) on a
DYNAMIC execution path crashes the process with a `CACHE_RELOC` segfault. Observed triggers:
`pypto.DYNAMIC` tensor axes, `pypto.loop_unroll(...)`, `infer_controlflow_shape=...`,
`device_sched_mode=...`, or a custom `stitch_function_max_num`. This is a profiler ×
dynamic-execution-cache interaction, not a kernel bug (the SAME kernel runs correctly UNPROFILED).
**It is NOT a universal limitation** — PyPTO ships dynamic kernels that profile fine under
`runtime_debug_mode=1` — but this skill does not rely on it. This concerns the swimlane
only, and the rule is one measurer per run: when the swimlane measurer fails on a kernel,
CANN is the fallback, taken with no diagnosis. The CANN `torch_npu.profiler` device-span measurer
(`pypto_measurer_target=gigaevo.npu.pypto_devspan_dynamic.PyptoDevspanDynamicMeasurer`) sits
below PyPTO, never enables debug mode and sidesteps the crash. What a dynamic kernel cannot
count on is the swimlane, from the swimlane measurer or from the PyPTO capture alike, so
the profile-guided search does not tune it: use the engine (`pypto_profile_guidance=off`).
Static route:
**fixed dims, and the minimal decorator
`@pypto.frontend.jit(runtime_options={"run_mode": global_run_mode})` plus the verified
`pass_options` tuning keys (check each against the framework manual, see §1).** Tell the
mutator (in the task description) never to introduce dynamic axes or control-flow
inference. One caveat worth flagging: `stitch_function_max_num: 129` behaves as a
known-good `runtime_options` key, yet a *custom* `stitch_function_max_num` appears among
the profiler-crash triggers — prefer omitting it for profiled tuning runs until
re-verified on your build.

### 5.4 Swimlane parser MUST match gym SwimlaneAnalyzer (exclude `'fake'` + `dur<=0`)
The swimlane measurer's parser computes device span as
`min(ts) → max(ts+dur)` over AIC/AIV tasks, and excludes `'fake'` placeholder events
and events with `dur <= 0` — this matches the gym `SwimlaneAnalyzer`
(`_calculate_total_time_from_data`) ground truth. Omitting the exclusion reads the device
span ~1 µs high. The swimlane measurer already implements this invariant (you never touch the
parser — you only author `golden.py`). (Every profiled exec REWRITES its own
merged_swimlane.json, so without more the warm-up calls that precede the measured call
would be indistinguishable from it in that file. The measurer deletes their swimlane
files first and the parse then reads exactly the one measured call — which starts from
the measurer's L2 flush (random fp32 sweep); see §2c detail 7.)

### 5.5 `make_inputs` tampering defeats the correctness gate (now gated — `pypto_reference_baseline`)
The gate computes `max |out − golden(inputs)|` with the kernel **and** the golden consuming
the one dict `make_inputs` returned. Tampering with that dict is therefore invisible *by
design of the comparison*, not by a bug in it: an observed mutant rewrote `"k": k` to
`"k": q`, kept the same shapes and FLOPs, and scored `is_valid=1.0` with a plausible span
measured on a different problem. Output-shape checks and tighter tolerances do not help —
the outputs genuinely match — and hardening the golden is pointless, since the golden is
correct.
**Fix (shipped):** the shared measurer takes `pypto_reference_baseline:
${problem.dir}/initial_programs/baseline.py`, fingerprints the baseline `make_inputs` AST
on the parent (sha256 of the normalised FunctionDef — comments, docstrings, layout and the
function name ignored), and re-checks it **before any device work** on every evaluation.
Mismatch, or unreadable source, is rejected rather than timed. Keep exactly one plain
`def make_inputs():` closure inside `entrypoint()` or the gate cannot find the reference.
Runs predating this gate are unverified for ranking.

### 5.6 Measurement scripts with module-level side effects pollute same-process timing
If anything the measurement imports (`golden.py`, `validate.py`, the baseline) performs a
measurement or a kernel call at *import* time, measuring kernel A before kernel B in one
process inflates B's reading — ~7% observed. Same symptom class as 5.1 but a different
cause, and `GIGAEVO_RECYCLE_WORKER_PER_TASK=1` does **not** protect you, because the
pollution occurs inside one worker's lifetime. Everything behind a `def`; no work at
import.

### 5.7 Mutation generation has no retry bound (`stage_timeout` does not cover it)
`stage_timeout` bounds evaluation, not the generation loop. Against a persistently failing
LLM endpoint the producer retries the *same* mutant indefinitely — 40+ minutes of zero
progress until killed by hand. An unattended run must be watched for a flat mutant count
and killed; do not assume a timeout will rescue it.

### 5.8 A backgrounded run dies with its shell session — use `setsid`
`nohup … &` is not sufficient under an agent-orchestrated or otherwise session-based
shell: `run.py` takes a termination signal the instant the spawning session ends, landing
to the second and easily misread as a crash. Observed twice. Launch with
`setsid env … run.py … > "$LOG" 2>&1 < /dev/null &` for full session detachment.
Interactive use does not need it; automation always does.

### 5.9 CLI overrides silently beat YAML
A launcher-level override shadows any later edit to the same key in
`config/pipeline/pypto_tune.yaml`, so config changes appear to do nothing and debugging
chases phantom causes. Precedence: CLI → `pypto_tune.yaml` → `custom.yaml`. Confirm the
*resolved* value from the run's own config dump, not from the file you edited.

### 5.10 Zero-diff mutants pollute the archive
Comment-only and whitespace-only mutants carry no functional change but land in the
MAP-Elites archive with a marginally better number; in two runs every top program was a
comment-only edit, all inside the ±0.4% same-code re-measurement band. Before claiming
a speedup: diff the champion against its parent, and establish the band by re-measuring
the unchanged seed. A delta inside the band is not signal regardless of leaderboard order.

### 5.11 A budget of created mutants is not a budget of measured ones
`max_mutants` bounds the mutants the engine creates. When the count is reached the run
stops, and whatever is still in the pipeline — a mutant whose DAG has not started, one
waiting behind `max_concurrent_dags=1` for a slower DAG's LLM stages — is never measured.
In a long run that costs a slot or two; in a short one it can cost half the budget:
measured on a 4-mutant run, two of the four mutants (both from calls that reasoned) were
dropped unevaluated and the two measured ones decided the run. Single-flight does not
remove it: at `max_in_flight=1` the last mutant is created at the very moment the count
reaches the budget, and it is dropped the same way (measured on another 4-mutant run:
4 created, 3 measured, the fourth's mutation call the longest of the run — 685 s — paid
for nothing). So launch with headroom whatever the fan-out: one mutant at
`max_in_flight=1`, up to `max_in_flight` mutants otherwise, which are the produced ones
waiting for the device; and read the measured set from `top`, not from the budget.

### 5.12 An LLM-call failure names its cause in its error
The engine's LLM code is the upstream one but for one addition of this skill's delta (the
second item); what else the skill adds is the preset and the launch line — so a failing
`[LLM_CALL]` line is read by its error:
- `JSONDecodeError: Expecting value: line N column 1 (char M)` — the endpoint answered
  HTTP 200 with a body that is not JSON. The traceback ends in the OpenAI client's
  `response.json()`, before any prompt, schema or tool-call code runs. Measured on a
  router, four calls in one run, each after 67-304 s of waiting: the upstream failed and
  the time was paid. A mutation call is then made again for the same mutant (in that run
  three mutation calls failed this way and four answered; in another, six failed for two
  that answered).
- `Structured output parse failed: raw response had no parsable schema. content_excerpt=…`
  — the answer arrived, and the runtime could not read it to its agent's schema. For a
  lineage or an insights call nothing asks again: the program goes on — it kept its
  measurement and its place in the archive (rank 1, in the run that was followed) — without
  the analysis the next mutations would have read. `InsightsStage` / `LineageStage … FAILED`
  in the log is this. The excerpt says which case it is; both were measured under the forced
  tool call (`llm.structured_output_method=function_calling`), which is why the `llm=api`
  preset asks for the JSON-schema response format instead (SKILL.md Step 0.5a):
  - **Empty** — a tool call whose arguments failed the schema. At the `low` effort, on one
    endpoint: a list whose items were all written into one object, the keys repeating; JSON
    keeps the last pair of a repeated key, so the list arrives with one item and misses the
    schema's minimum length — 7 of 41 lineage answers and 2 of 42 insights answers of one
    engine run, the mutation operator's 42 answers never.
  - **A JSON object or array** — a model that follows the prompt over the wire format: the
    lineage and the insights prompts end by asking for "a single JSON object" and for "a
    single JSON array of objects", no prose. Measured in one run, on one endpoint with one
    thinking model at its highest effort: of eleven calls four came back that way — the
    lineage agent twice in three, the insights agent twice in four, the mutation operator
    never in four — and each text validated against its agent's own schema. The runtime
    reads such an answer (`gigaevo/llm/models.py`, the one change the NPU delta makes to the
    LLM code; `tests/npu/test_llm_text_answer.py`); on a runtime installed before it, these
    were lost too.
- `finish_reason=length` — the completion budget, or a server-side cap, cut the answer.
  **A budget that bounds the reasoning cuts it the same way, and the line then reads like
  the cases above** — `Structured output parse failed: raw response had no parsable
  schema`. The `[LLM_CALL]` line tells them apart: a cut call carries `tokens_out` equal to
  the budget (measured: 65,536 of 65,536, after 16–17 min, three calls of four on one run),
  an unread answer fewer. The engine asks again for the same mutant either way; when every
  such line carries the budget, raise it or drop the override (§5.13).

### 5.13 The completion budget has two names

The launch line's `max_tokens=<n>` is put on the wire by the runtime's library as
`max_completion_tokens`. An endpoint that reads only the older name, `max_tokens`, ignores
it. Measured through that library against one first-party endpoint: 16 tokens asked, 112
made; 400 asked on a prompt that goes on, 9,584 made in 89 s; with `max_tokens` added to
the body, 16 asked and 16 made. Nothing in the answer says the budget was dropped — the
generation simply ends where the model ends it, and `request_timeout` is what bounds it. The
probe's section 1 asks the endpoint directly (SKILL.md Step 0.5a), and SKILL.md Step 5b has the
override that puts the budget under the name such an endpoint reads. That override is not free:
the cap bounds the reasoning too. Measured on one mla_prolog_v3 engine run launched with it at
the saved 65536: the mutation calls at `max` reasoned for 58.8–63.2 K tokens and past the cap in
two more; four calls gave one program (63.9 K tokens in all) and three were cut at 65,536 — two
in mid-reasoning, one after its reasoning, with the answer cut — after 16–17 min each, and the
engine asked again after each. Uncapped, eight calls of two earlier runs reasoned for 19–48 K
tokens and stopped by themselves; the first two calls of a third run, launched without the
override, reasoned for 47.8 K and 67.3 K and stopped as well — the longer in 1174 s, 26 s
inside the launch line's `request_timeout=1200`.
