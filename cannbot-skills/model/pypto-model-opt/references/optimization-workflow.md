# Optimization workflow (contract)

This file owns what counts as a PyPTO-based optimization, the five candidate classes and the choice between them, candidate discovery, evidence assessment and prioritization, and the operational loop: opportunity assessment → reuse/tune-vs-new choice → delegation → failure escalation → acceptance. Measurement validity: `experiment-protocol.md`; signal/mechanism hypotheses: `hypotheses.md`; delegation routes: `specialist-routing.md`.

## 1. The PyPTO optimization contract and scope

A validated result must be a model-level improvement produced by an in-scope PyPTO-based optimization:

1. **Reuse or adapt** an existing repository PyPTO operator (`ops/pypto_tensor` tree, neighboring architectures included).
2. **Develop a new PyPTO operator** through the specialist skills.
3. **Fuse** a framework/vendor sequence into a PyPTO region (`NEW_REGION` / `EXTEND_REGION` / `MERGE_REGIONS`).
4. **Rewrite the internals of an existing PyPTO region** (`REWRITE_REGION`): algorithm, tiling, layout, memory movement, casts, loop structure (tuning mechanics stay in the operator skills).
5. **Optimize model integration and data preparation** when it directly improves PyPTO operator execution: operator-feeding layouts/dtypes, weight pre-storage such as NZ (conditions and responsibilities: `hypotheses.md` H-WEIGHTPREP), integration or launch-path work a PyPTO operator requires.

NOT accepted or promoted: eager→graph or cache transitions as a substitute for optimization work (a capability change — `experiment-protocol.md` §4); standalone NPUGraph/ACLGraph capture-replay of a region that contains no optimization work; runtime-only or host-side changes no measured execution consumes; mechanisms whose PyPTO route was not investigated/recorded, or mislabeled — native work presented as operator work. A measured-better native mechanism is legitimate only when honestly labeled and its PyPTO alternative investigated and recorded (the `NON_FUSION_REWRITE` labeling rule, §3). Model-level data preparation and weight-layout preprocessing a PyPTO operator consumes are in scope. Out-of-scope experiments may be measured and recorded as diagnostic research — never promoted, never in the headline. Out-of-scope directions (they change precision or workload, not execution): quantization, batching, speculative decode. If no feasible PyPTO solution exists, report the investigated directions and evidence honestly — never manufacture a positive result from an unrelated execution-path change.

## 2. Evidence discipline (opening and closing a direction)

- For a SIGNIFICANT measured opportunity (the measured ceiling of the work that can be eliminated well beyond the campaign noise), investigate feasible PyPTO solutions before concluding that none exists.
- Route choice is justified by measured evidence (device-profile ceiling, source structure) and implementation risk — NEVER by anticipated complexity, unfamiliarity with a PyPTO API, or the mere need for specialist work.
- A direction closes only on demonstrated infeasibility — a measured or specialist-verified negative; anything else is DEFERRED and recorded with its evidence. An abandoned OPEN candidate (unrecoverable wiring, or a stop the budget dictates) is closed explicitly (`run.py close --id <id> --reason "<why>"`) — terminal for that candidate, evidence kept; the direction reopens only through a NEW candidate on NEW measured evidence.

## 3. Candidate classes — the transformation vocabulary

The agent proposes candidates in exactly these five classes, chosen from measured evidence (the latest `analysis.json` + `device_profile.json`) and the model source (`hypotheses.md`). A candidate whose mechanism does not address the observed bottleneck is rejected before implementation. The bottleneck may be described as host/synchronization, launch, memory/data-movement, or compute/weight dominated — interpretations of evidence, not script-generated labels. KV-cache writes and other state mutations are part of the hot region: when state/cache traffic dominates the measured cost, an arithmetic-only fusion must include it or justify excluding it.

Every meaningful candidate is justified in its enable-file notes (and, where useful, the measure target description) with: target region; the profiling/source evidence; the mechanism; an estimated model-level impact WHERE DEFENSIBLE (from the measured ceiling, always labeled an estimate); feasibility and risks; extra memory requirements; dependencies or overlap; the specialist routing when delegated. Estimates prioritize — only the model-level A/B proves a gain, and estimates never enter the ledger as results.

Prioritization uses the local upper bound — the measured cost of everything the candidate would eliminate (launches, boundaries, intermediate materialization: per-op raw device time, `host_module_facts` for host-dominated regions) — against the A/B noise threshold (`experiment-protocol.md` §6): it defers expensive implementation, but a cheap, evidence-backed candidate is measured rather than rejected on the estimate alone.

Existing verified repository optimizations belong to the baseline; matched operators without a wireable `enable()` are reusable implementation references (reported by `analyze`) — never baseline entries.

### NEW_REGION

Replace a hot region currently executed as ordinary framework/vendor ops with one new PyPTO region — when eliminating launches, intermediates, host-driven loops or inefficient execution across that boundary plausibly reduces the bottleneck. Route kernel design/development to the specialist skills.

### EXTEND_REGION

Expand an existing PyPTO region to absorb neighboring work — when the boundary itself causes meaningful launches, materialization, casts or data movement, and the added internal work does not erase the removed boundary cost. Implementation normally routes to the specialist operator skills.

### MERGE_REGIONS

Merge sequentially executed optimized/vendor regions with a costly boundary between them — when removing launches or intermediate materialization plausibly addresses the measured bottleneck.

### REWRITE_REGION

Change an existing region's internals without materially changing its functional boundary: algorithm, tiling, data movement, layout, casts, loop structure — when the region itself is measured hot and further fusion is not the issue. Algorithmic/layout rewrites may change numerics and must pass the common correctness gate. This is an operator-INTERNAL optimization subtask: the model skill selects the hot region, initiates the work, integrates the result and owns the end-to-end evaluation under identical pinned execution conditions; mechanism and benefit are reported separately — a region that got 25% faster and contributed 5% end-to-end is worth 5% of model time, not a "25% model speedup". Route by need: `ops/pypto-op-perf-tune` for internals (loops, TileShape, Stitch, data movement); `ops/pypto-op-design` / `ops/pypto-op-develop` for redesign or re-implementation. Region-internal tuning knowledge stays in the operator skills.

### NON_FUSION_REWRITE

Change model/runtime execution WITHOUT introducing a new kernel. Two valid mechanisms:

1. **PyPTO-enabling work** — operator-feeding data preparation (the layouts/dtypes/weight pre-storage a PyPTO operator consumes — e.g. the NZ pre-storage in `hypotheses.md` H-WEIGHTPREP), integration or launch-path work an in-scope region requires (buffer/address stability, capture-compatible plumbing for a region that CONTAINS the operator work), or state/cache restructuring a promoted or in-flight candidate depends on.
2. **Measured-better native rewrites** — a native mechanism (vendor-op lowering swap, data/state restructuring) that measured BETTER than the investigated PyPTO alternative for the same bottleneck. Conditions: the PyPTO route investigated first with the evidence recorded (§6–§7), and the enable-notes LABEL the mechanism explicitly as native.

Implement directly in this skill when simple; the same execution proof, correctness validation and model-level A/B apply. The NOT-accepted cases are owned by §1.

All four kernel classes (NEW_REGION, EXTEND_REGION, MERGE_REGIONS, REWRITE_REGION) go through the specialist operator/golden/precision skills (`specialist-routing.md`) for implementation AND correctness BEFORE model-level measurement — a short local numerical probe is not enough; small differences accumulate over the decode trajectory. If model-level correctness then fails, isolate the first divergent stage before abandoning the direction.

## 4. Candidate relations, overlap and derivation

- **Independent candidates** (different regions, no shared wiring): one at a time against the current baseline — one candidate per measurement keeps the A/B attribution unique.
- **Overlapping candidates** (same region): measuring both separately is allowed, but they rarely add up — expect the second measured against a baseline that already contains the first. If both would touch the SAME code path so only one can exist, propose the better-justified one first.
- **Mutually exclusive implementations** of the same mechanism: pick one per round. A later candidate REPLACING a promoted implementation of the same path declares the replacement at measure time (`measure --supersedes <id>`; `promote --supersedes <id>`) — the only sanctioned form: the A/B benchmarks exactly the configuration promote installs, promote accepts only the declared set, and retires the old wiring (history stays in the ledger, dependencies protected by the promote gate).
- **Compatible/stackable**: apply together once both are promoted; the final ORIGINAL-vs-FINAL A/B and the post-promote re-analysis verify the combination — stacking is never assumed from two separate gains.
- **Dependencies**: `measure --depends-on <id>` when the wiring requires a promoted candidate (its buffers, state layout or patch wiring). The promote gate refuses superseding a dependency someone still needs.
- **Derivation from a failed experiment** is a NEW candidate informed by the old one's evidence (a smaller incision, a different implementation of the same mechanism, a variant parameterization) — reference the source candidate in the enable-notes and target description; there is no schema field. Derivation is NOT replacement: the failed candidate's verdict stays terminal while the direction stays open (rule 4, §5).
- **Re-evaluation after a baseline change** follows the re-analysis gate (`experiment-protocol.md` §11): a candidate measured on the older baseline must be re-measured before promotion, and open hypotheses are re-read against the FRESH analysis.

## 5. Choosing between classes

1. Start from measured evidence of the configuration being optimized (a pinned campaign: its mode/cache), not op count or class preference.
2. Choose the smallest transformation whose mechanism directly addresses the bottleneck.
3. When small rewrites do not meaningfully improve the measured bottleneck, stop proposing more of them: re-analyze (latest analysis + device profile, read with the negative results) and consider region-level fusion when the remaining cost sits at boundaries or inside hot regions.
4. A failed candidate rules out only what it actually tested: if the dominant measured cost remained outside the candidate boundary, the broader optimization direction stays open — neither moving on nor stopping requires exhausting every implementation.
5. After promotion, re-analyze the new current configuration before choosing another candidate.
6. NONE of these alone justifies abandoning an evidence-supported hypothesis: anticipated implementation complexity; the need for specialist operator development; numerical differences not yet investigated; unfamiliarity with a PyPTO API; an arbitrary time/effort limit not set by the user or project; the failure of a DIFFERENT implementation or arithmetic fusion. Distinguish DEMONSTRATED INFEASIBILITY (a measured or specialist-verified negative with recorded evidence — closes the direction) from DEFERRED (recorded with its evidence; a later round or campaign may pick it up). A proven non-fusion gain does not close the operator directions on the same bottleneck. The only legitimate stop: no evidence-supported candidate with a plausible measurable effect is left.

## 6. The operational loop

### Opportunity assessment (per significant measured bottleneck)

- Significant = the measured ceiling of the work that can be eliminated well beyond the A/B noise (`experiment-protocol.md` §6); a ceiling at the noise level is never a candidate.
- Enumerate the applicable mechanisms: fusion (`NEW_REGION` / `EXTEND_REGION` / `MERGE_REGIONS`), internal rewrite (`REWRITE_REGION`), integration/data preparation (`NON_FUSION_REWRITE`).
- Compare against the native path as part of the assessment — PyPTO is pursued on measured justification, never by default.

### Candidate discovery (sweep BEFORE proposing any candidate)

The sources are the facts your hypotheses must link to (`hypotheses.md` holds the signal catalogue); none proposes candidates for you:

1. **Measured evidence of the CURRENT configuration** — the latest `analysis.json` + `device_profile.json`: per-op raw device time, `host_module_facts` (host dispatch per module group), wall/device gap. A profile `available: false` is structural evidence only — never device-bottleneck evidence.
2. **Model architecture and source** — the executed implementation (`analysis.json`), its computational/data dependencies (regions.json: dataflow regions, hard boundaries, repeated structure, weight-only preparation); connect profiling facts to source lines yourself.
3. **Repository operators** — `repository_optimizations` (wired) and `operator_references` (matched but not wired: reusable implementation references), including NEIGHBORING architectures — a sibling model's package can be the reference for your candidate.
4. **PyPTO knowledge and specialist skills** — `pypto-op-knowledge` and `pypto-docs-search` for known operator behavior/perf notes, `pypto-api-explore` for API-level options, the `pypto-op-perf-tune` catalog for mechanism entries matching the bottleneck type (e.g. the NZ entry referenced under H-WEIGHTPREP).
5. **This campaign's ledger** — negative results included: which mechanisms already failed, where, and why. A failed implementation rules out only what it tested — do not re-propose the same wiring, but do derive from its evidence.
6. **Previous campaigns on the same model/workload** — their closed-directions & lessons sections: scoped verdicts, not universal laws.
7. **External CannBot knowledge sources where available** (e.g. an Infer-Wiki mount): skip silently when not mounted; never block on them.

### Reuse / tune-vs-new ladder

- Exact semantic + shape/dtype match, measured hot region internals → adapt the operator / `REWRITE_REGION` + `ops/pypto-op-perf-tune`.
- Near match (boundary work, adjacent ops, partial coverage) → `EXTEND_REGION` / `MERGE_REGIONS` with the operator as the core.
- No match → `NEW_REGION` through design/develop.
- Feasibility check BEFORE implementation: `ops/pypto-api-explore` (API support, dtype/shape constraints, tiling needs, capture compatibility). An infeasibility found here is cheap evidence — record it.

### Delegation (routes: `specialist-routing.md`)

Spec + real model activations → `pypto-op-plan` / `pypto-op-design` → `pypto-golden-generate` → `pypto-op-develop` → `pypto-op-verify`; the model skill integrates through `enable()`, then validates and measures (`experiment-protocol.md`). Record what was passed and what came back in the enable-notes (delegation hygiene).

## 7. Failure and escalation ladder

An implementation or compilation failure is an escalation trigger, NOT a closing negative; a direction closes only on a measured or specialist-verified negative (§2).

1. Wrong API/spec usage → `ops/pypto-api-explore` re-check.
2. Structure/impl defects → `ops/pypto-op-review` (op-call extraction, structure findings).
3. Opaque kernel failures (tile-shape/L0/L1/alignment) → `ops/pypto-general-debug`.
4. Numerical divergence → `ops/pypto-precision-compare` / `ops/pypto-precision-debug` on REAL captured activations.
5. A working operator slower than the native path → `ops/pypto-op-perf-tune`. Naive first tiles are NOT a verdict: a bit-exact, expressible kernel that underperforms goes to tuning BEFORE the direction is deferred.
6. Tuning exhausted or the design is wrong → `ops/pypto-op-design` redesign.

Record every escalation step and its outcome in the enable-notes. Deferring is legitimate when the next ladder step exceeds the remaining budget — the record must NAME the pending step (e.g. "perf-tune pending") so a later round or campaign resumes exactly there; an effort estimate alone never closes a direction.

## 8. Acceptance and honest outcomes

- Acceptance: compile + execute + specialist verification (`pypto-op-verify`, real activations included), then the model-level gates — validity, proof, full-trajectory correctness, fresh-process A/B (`experiment-protocol.md`). Profile evidence never substitutes for the A/B, and specialist-level success never replaces model-level acceptance.
- Native-alternative rule: a measured, objectively better native path is a legitimate outcome — never force PyPTO. Record the comparison evidence and close the PyPTO direction honestly (a measured better native alternative IS a measured negative for that direction). Native rewrites enter the campaign only per the `NON_FUSION_REWRITE` labeling rule (§3): explicit labeling + the recorded PyPTO investigation.
- Where findings live: model-specific findings go into the candidate enable-notes and the campaign's closed-directions & lessons — NEVER into skill references mid-campaign. References gain only genuinely reusable, architecture-independent knowledge, as a separate maintenance step.
