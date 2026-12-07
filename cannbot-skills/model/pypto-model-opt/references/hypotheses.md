# Hypothesis catalogue (agent reference)

Profiling-signal and mechanism hypotheses the AGENT forms itself from the model source and the structural evidence (`run.py analyze`: trace.json / regions.json / device_profile.json) — there is NO scanner. A hypothesis is NOT proof of a bottleneck or of a gain: confirm it with runtime/profile evidence before implementing a candidate. Discovery sources and the operational loop: `optimization-workflow.md`. Repetition (the same region signature from different source lines) suggests investigating batching/fusion, and is not itself a bottleneck.

## Reusable cross-model mechanisms (patterns, never recipes)

Mechanisms that WON model-level campaigns on other architectures. Each is a HYPOTHESIS to check against the CURRENT model's measured profile and semantics — architecture, shapes, layouts, dtype, cache semantics, graph compatibility decide applicability; a mechanism without a measured bottleneck to address is not a candidate. Sources: campaigns' final reports and closed-direction lessons (`optimization-workflow.md` discovery sources 5–6).

- **Native indexed KV-cache writes** — `scatter_update_`/index-copy-style (or row-indexed 2D) writes for the decode append instead of whole-cache concatenation/reshaping. Check: the cache-write cost in the decode profile (H-STATE), the cache class's layout, static-shape/graph constraints.
- **Fused/compacted KV-cache storage** — one contiguous per-layer KV buffer written per step instead of per-step re-materialization. Check: per-step cache moves/copies (H-MATERIALIZE, H-STATE).
- **Joint QK RoPE** — one fused rotation over the concatenated Q/K head axis instead of two. Check: the rope cost share in the profile, head layout.
- **Native grouped-query attention** — the platform GQA operator instead of manual repeat_kv + attention. Check: attention-backend facts in `analysis.json`, head-group structure.
- **Efficient expert weight gathering** — batched/indexed gathering of MoE expert weights instead of per-expert copies. Check: the routing structure, gather cost in the profile.

## H-SYNC — host/device synchronization

Suspicious: `.item()`, `.cpu()`, `.tolist()`, tensor-dependent Python branching; trace sync boundaries — may serialize execution or prevent capture. Confirm with an NPU trace (a CPU trace cannot see device→host copies). Fix: keep dynamic state on device, hoist only truly invariant work.

## H-DATADEP — data-dependent dynamic shape/control

Suspicious: `nonzero`, `masked_select`, `unique`, `bincount`, shape-dependent branching — data-dependent shapes may prevent capture or force dynamic-shape/recompilation overhead. Confirm: trace kind `data_dependent`; capture attempt failure. Fix: fixed capacity + mask or a static-shape formulation, preserving real semantics.

## H-PYLOOP — Python-driven repeated tensor work

Suspicious: a python loop around tensor ops; one large stateful region with a repeated op sequence — N launches per iteration, several torch ops are often slower than one kernel. Confirm: repeated trace structure + measured device/profile cost. Fix: move the loop into a PyPTO kernel or vectorize, preserving real routing/execution semantics.

## H-FALLBACK — optimized path may not actually execute

Suspicious: try/except fallback, device-specific branch, shape guard — you may believe optimized code ran when it never did. Confirm: candidate execution proof (mandatory) + profiler/runtime evidence. Fix: decide the path once at load; make fallbacks visible.

## H-STATE — growing/copying/rebuilding decode state

Suspicious: `torch.cat` on a cache, per-step `state.clone()`, reallocation, cache shape growth; in graph decode the static-cache write lowering itself (`index_copy_`/`index_put_`/scatter, layout transposes) — prevents capture, allocator churn, whole-state copies. Confirm: trace + capture attempt + measured profile cost. Fix: preallocated cache with a semantically correct in-place update.

## H-WEIGHTPREP — repeated invariant/weight preparation

Suspicious: `weight.float()`, `exp(A_log)`, weight reshape/copy/concat or layout conversion inside repeated execution. Confirm: repeated execution in the trace + meaningful profile cost. Fix: precompute and cache invariant weights at load time when semantics permit. NZ pre-storage only when supported and beneficial for the selected target: every consumer on the measured path accepts NZ (an operator-side property — confirm with the operator skills, never assume), the resident copy's extra device memory is acceptable, and profiling shows the repeated conversion is a measurable bottleneck. Do NOT assume a universal bandwidth advantage. Cost model over N uses, removing only the repeated conversion (C = seconds per conversion, T_other = the total unchanged work in seconds): T_before = T_other + N*C, T_after = T_other + C, speedup = T_before / T_after — an amortized estimate including the one-time preparation; report setup time separately from steady-state inference (§5, `experiment-protocol.md`); validate any transfer benefit against the selected target's supported layouts and effective bandwidth (target-specific evidence: `ops/pypto-op-perf-tune` catalog F-12, `tune-frontend` SKILL.md 局部§1). Promotion follows the normal gate — a model-level A/B under pinned conditions; profile evidence alone never promotes a layout change. The model skill owns preparation timing, storage and lifecycle (invalidate on any weight change); operator skills own NZ input support and implementation.

## H-MATERIALIZE — avoidable per-step casts/copies/constants

Suspicious: dtype casts, `contiguous()`/`clone()`/copies, constants (`arange`/`eye`/`tril`/`zeros`) rebuilt every call, intermediate materialization — extra launches and copies, but a consumer may REQUIRE the layout/dtype. Confirm: measured cost + the consumer's layout/dtype requirements. Fix: remove when not required; let the consumer take the native dtype/layout.

## H-AICPU — op may run on AI_CPU

AI_CPU placement is a runtime hypothesis, never inferred from the aten name (sort/scatter/indexing-style ops, for example); it may add scheduling, host interaction or synchronization overhead. Confirm: msprof op statistics (core type `AI_CPU`) + actual cost in the device profile. Fix: a vendor fused op or a static-shape formulation; otherwise treat it as a synchronization risk to measure, not a fact.
