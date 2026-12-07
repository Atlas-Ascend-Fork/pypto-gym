---
name: pypto-model-opt
description: >-
  Improve model-level inference performance on Ascend NPU through PyPTO operators
  via a measured-evidence campaign: verified baseline, real profiling, agent-proposed
  fusion/rewrite candidates, deterministic correctness with execution-proof validation,
  fresh-process A/Bs, promotion only on proven gain, and a final original-vs-final
  A/B with automatic classification. Use when the user wants to speed up an existing
  model through PyPTO, asks where to fuse or why the NPU is slow, or how to validate
  a model-level gain. Not for new-model onboarding (model/hf-npu-e2e-workflow),
  fused-op integration (model/pypto-fused-op-integration), kernel development
  (ops/pypto-op-*), or non-PyPTO runtime optimizations (diagnostic research only).
---

# PyPTO model optimization (model-level)

## Core principle: agent thinks; tooling verifies

The LLM agent decides the bottleneck, the candidate, the class, how to implement a simple rewrite, when specialist operator skills are needed, what to try after a negative result, and when to stop. Deterministic Python only collects facts and enforces result validity — no candidate generator, planner, ranker, ROI engine or recipe registry; agent conclusions are hypotheses until verified by measurements.

## The pipeline

```text
BASELINE PREPARATION + ANALYZE
        ↓
AGENT CHOOSES ONE CANDIDATE
        ↓
IMPLEMENT
        ↓
VALIDATE + MODEL-LEVEL A/B
        ↓
REJECT or PROMOTE
        ↓
RE-ANALYZE after PROMOTE
        ↓
repeat / STOP
        ↓
FINAL ORIGINAL-vs-FINAL A/B + REPORT
```

The public CLI is exactly `run.py analyze | measure | promote | close | finalize`; everything under `scripts/_lib/` and the hidden `run.py _cell` are internal. Details: `python scripts/run.py --help` (and per subcommand).

```bash
WORK=work/<model>
python scripts/run.py analyze  --work-dir $WORK --adapter scripts/adapters/hf_causal_lm.py \
    -- <adapter args>
python scripts/run.py measure  --work-dir $WORK --class EXTEND_REGION --target decode/G0 --enable <enable.py>
python scripts/run.py promote  --work-dir $WORK --id c1
python scripts/run.py close    --work-dir $WORK --id c1 --reason "<why the direction is abandoned>"
python scripts/run.py finalize --work-dir $WORK
```

`finalize` writes `final/final.json` — the source of truth (classification, `headline_gain_pct`, path, compact final A/B, promoted list, per-candidate summary) — and `final/report.md`, a short summary fully derived from it.

Consult the reference for the stage you are entering — BEFORE acting, not after:

- **Baseline preparation** (first `analyze`) → `references/experiment-protocol.md` §1 — verified baseline, repository operator discovery (`ops/pypto_tensor` tree), freezing/pinning, special paths, re-analysis.
- **Hypothesis formation** → `references/hypotheses.md` — suspicious patterns and cross-model mechanisms; sweep the discovery sources in `references/optimization-workflow.md` §6 before proposing.
- **Direction and class choice** → `references/optimization-workflow.md` — scope (§1–§2), the operational loop (§6–§7), the five classes, relations, derivation, choosing rules (§3–§5).
- **Operator work** → `references/specialist-routing.md` — delegate to the existing specialist skills; real activations for numerically sensitive candidates; on failure escalate per `references/optimization-workflow.md` §7 before deferring.
- **Validation and measurement** → `references/experiment-protocol.md` — path semantics, scopes, timers, execution proof, correctness/state gates, A/B policy.
- **Promotion and finalization** → `references/experiment-protocol.md` §9–§11 — final A/B, headline, classification, implementation freeze, re-analysis.

## Baseline semantics (details: references/experiment-protocol.md)

- **Baseline preparation is mandatory** on the first `analyze`: determine which implementation actually executes, discover repository PyPTO optimizations and verify each in an ISOLATED FRESH PROCESS — runtime verification is authoritative. Candidate selection starts only after preparation completes.
- `original_baseline` is the frozen runnable setup; `current_baseline` = original + active promoted enables, advancing ONLY on PROMOTE (a superseding promote retires what it replaces). Each candidate is measured `CURRENT_BASELINE` vs `CURRENT_BASELINE + CANDIDATE` — or, with a declared replacement set, `CURRENT_BASELINE − RETIRED + CANDIDATE` (exactly what promote installs). The final result is always direct `ORIGINAL_BASELINE` vs `FINAL_CONFIGURATION`; candidate gains are never chained.
- Measurement settings, tolerance and A/B policy are frozen at campaign creation — `measure` takes no measurement flags and always runs the frozen configuration. Observed facts complete the pin at the first `measure` (which also freezes the path validity); later drift is refused. A mode/cache transition (eager→graph, DynamicCache→StaticCache) is a capability change, not a gain — start a NEW campaign under it. Pre-existing repository optimizations are baseline preparation; changing one is new work through the candidate flow.

## Candidates (details: references/optimization-workflow.md)

Exactly five reasoning classes: `NEW_REGION`, `EXTEND_REGION`, `MERGE_REGIONS`, `REWRITE_REGION`, `NON_FUSION_REWRITE`. Statuses: `OPEN`, `REJECTED`, `PROMOTED`, `SUPERSEDED` (replaced by a later promote — history kept, no longer applied or proven), `CLOSED` (abandoned with a recorded reason — never re-measured or promoted). Verdicts are separate: `PROVEN` / `NOT_PROVEN` / `INCONCLUSIVE` / `INVALID`.

A candidate is wired through a tiny **enable file** (the wiring contract):

```python
from . import kernel_impl              # candidate-local imports are relative
def enable(model): ...                 # wire the candidate into the model
enable.__call_counter__ = get_count   # or module-level proof()/get_call_count()
```

The counter is the candidate-generic execution proof (experiment-protocol.md §7). `measure` freezes the FULL implementation snapshot (enable.py + every candidate-owned file) before benchmarking and verifies it afterwards — at promotion, before every later command and on re-measure (§10); `promote` accepts only the exact measured implementation, verified against the manifest hash recorded with the measurement. Dependencies and replacement are explicit: `measure --depends-on <id>`; a replacement is DECLARED at measure time (`measure --supersedes <id>` — the A/B benchmarks exactly the configuration promote installs) and `promote --id <new> --supersedes <old>` accepts only the declared set (the promote gate protects active dependencies). Re-running a measure command resumes its own unfinished OPEN candidate.

## Hard validity rules (mechanically enforced; details: references/experiment-protocol.md)

1. **Analysis is factual only** — no candidate generation, ranking or hypothesis scanning; the agent forms hypotheses itself (signal catalogue: references/hypotheses.md; discovery sources: references/optimization-workflow.md §6). A real checkpoint is required. A measured device profile is attached by default; an unavailable/failed one is recorded as a fact, never device-bottleneck evidence.
2. **VALIDATE before timing** (always a fresh process): `VALID = output_correct AND state_correct AND execution_proven`; correctness compares actual logits/outputs and state must be explicitly ok; outputs matching without execution is INVALID and the A/B is skipped entirely.
3. **A/B** (fresh process per cell): interleaved runs under the pinned configuration and frozen policy on the pinned stage's metric (`ms_per_token` / `ms_per_prefill` / `ms_per_request`) — warmup, model load, setup, graph capture and all correctness validation stay outside every timed region; the execution fingerprint (stage included) must be present and matching, `state_ok` true. PROVEN = gain beyond the frozen noise multiplier AND the frozen positive-pair fraction AND proof within the timed region; NOT_PROVEN and INCONCLUSIVE reject the candidate (terminal — retrying needs a new candidate).
4. **Re-analysis gate**: every PROMOTE sets `needs_reanalysis=true`; the next `measure` is refused until a fresh `analyze` (on the frozen campaign configuration).
5. **Headline**: only from the ONE fresh final direct A/B by `finalize` (which first re-validates ORIGINAL vs FINAL for outputs/state/proof); `headline_gain_pct` exists only for GENERAL or PATH-SPECIFIC — an invalid path never produces a headline.
6. **Path validity**: a special measured path must reproduce the default path's outputs and state (full correctness, checked at pin time), else its timings are research evidence only.
7. Analysis, validation and measurement use the same adapter; the default path is adapter-defined.

## PyPTO optimization contract (details: references/optimization-workflow.md §1–§2)

A successful result is a validated model-level improvement produced by an in-scope PyPTO-based optimization: reusing or adapting a repository operator, developing a new operator through the specialist skills, fusing a framework/vendor sequence into a region, rewriting a region's internals, or integration/data preparation that directly improves PyPTO operator execution. For a significant measured opportunity, investigate feasible PyPTO solutions before concluding none exists (loop: `references/optimization-workflow.md` §6) — a direction closes only on demonstrated infeasibility, and a proven `NON_FUSION_REWRITE` gain does NOT close the operator directions on the same bottleneck. A measured-better native mechanism is legitimate when honestly labeled and its PyPTO alternative investigated (the `NON_FUSION_REWRITE` labeling rule, §3). NOT accepted: capability transitions as a substitute for optimization work; capture-replay without optimization work; host-side changes no measured execution consumes; mechanisms not investigated or mislabeled. Out-of-scope experiments are diagnostic research only — never manufacture a positive result.

## Specialist delegation (details: references/specialist-routing.md)

Operator design, development, verification, precision debugging and tuning are delegated to the existing specialist skills. Delegation is EXECUTING the specialist's workflow in the same agent session and returning with its deliverables — reading a SKILL.md is not delegation, and specialists are never invented. The model skill ALWAYS owns: identifying and measuring the bottleneck; the operator specification and real model activations where needed; invoking the specialist workflow; integrating the returned implementation through `enable()`; model-level correctness validation and A/B measurement; and promotion through the normal candidate pipeline. A delegated result enters the campaign ONLY through the candidate flow.

## Stop condition

Stop when no remaining evidence-supported candidate has a plausible measurable effect, the bottleneck is out of scope, or the user/project budget says to stop. Rejected candidates and closed directions stay closed — reopen only on NEW measured evidence (terminal verdicts cannot be retried; a new attempt is a new candidate). An OPEN candidate that will not be re-measured is closed explicitly (`run.py close --work-dir <wd> --id <id> --reason "<why>"`) — terminal, evidence kept, cited in the final report.

## Final result semantics (automatic classification by `finalize`)

Final classification is one of `GENERAL MODEL-LEVEL IMPROVEMENT`, `PATH-SPECIFIC MODEL-LEVEL IMPROVEMENT`, `NO PROVEN MODEL-LEVEL IMPROVEMENT`, or `INCONCLUSIVE`. Only a PROVEN direct original-vs-final A/B on a semantically valid path produces `headline_gain_pct`. A valid completed campaign may honestly have no positive headline gain.
