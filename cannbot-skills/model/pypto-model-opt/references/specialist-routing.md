# Specialist routing — operator work leaves this skill

The model skill identifies, measures and integrates; specialist skills design, develop, verify, debug and tune operators. Every route names a skill that EXISTS in this repository (`cannbot-skills/ops/`, `cannbot-skills/model/`) — specialists are never invented, and a delegated result enters the campaign ONLY through the normal candidate flow (freeze, proof, correctness, A/B): the model skill owns the measured evidence, the `enable()` wiring and model-level acceptance. Delegation is EXECUTING the specialist's workflow in the same agent session — reading a SKILL.md is not delegation (full contract: `SKILL.md`).

SCOPE: the PyPTO-classic skills under `cannbot-skills/ops/` plus the two model-level routes in the table (`pypto-pro-*` serves different hardware — never a campaign route). TIMING — when a route fires — is owned by `optimization-workflow.md` (§6 ladder/delegation, §7 escalation); this table is the WHO/WHAT, that file the WHEN.

## Setup and discovery

Route names are repository source paths under the `cannbot-skills/` root of a pypto-gym checkout — NOT paths relative to this skill's installed directory. No plugin quickstart installs `pypto-model-opt`, and no single installer covers the whole table: `pypto-op-orchestrator` installs the full PyPTO-classic ops set (incl. `pypto-op-review`, `pypto-op-verify`, `pypto-docs-search`, `pypto-op-knowledge`, `pypto-op-plan`, `pypto-general-debug`), `pypto-kernel-validator` installs `pypto-kernel-validate`, and `pypto-model-tools` installs the three model skills plus only eight fused-op support skills (`pypto-op-review`, `pypto-op-verify`, `pypto-kernel-validate` are NOT among them). The installers each own the project `AGENTS.md` and refuse to stack — a standalone setup links the skills directly (OpenCode: `.opencode/skills/` project level, `~/.config/opencode/skills/` global; other tools use their own skills directory, e.g. `.claude/skills/`):

```bash
REPO=/path/to/pypto-gym
mkdir -p .opencode/skills
ln -sfn "$REPO/cannbot-skills/model/pypto-model-opt" .opencode/skills/
for s in pypto-api-explore pypto-docs-search pypto-op-knowledge \
         pypto-op-plan pypto-golden-generate pypto-op-design \
         pypto-op-develop pypto-op-review pypto-op-verify \
         pypto-kernel-validate pypto-precision-compare \
         pypto-precision-debug pypto-general-debug pypto-op-perf-tune; do
    ln -sfn "$REPO/cannbot-skills/ops/$s" .opencode/skills/$s
done
ln -sfn "$REPO/cannbot-skills/model/pypto-fused-op-integration" .opencode/skills/
ln -sfn "$REPO/cannbot-skills/model/hf-npu-e2e-workflow" .opencode/skills/
```

If a routed specialist is not discoverable in the environment, make it discoverable BEFORE delegating — the model skill never reimplements a specialist inline.

## Routing table

| route | skill(s) | you PASS | you REQUIRE back |
|---|---|---|---|
| API / feasibility lookup | `ops/pypto-api-explore`, `ops/pypto-docs-search`, `ops/pypto-op-knowledge` | the operation, shapes/dtypes, constraints | confirmed API support with references |
| requirement planning (new operator) | `ops/pypto-op-plan` | op SPEC + measured bottleneck facts; request similar reference implementations | requirement plan + similar-example set |
| golden reference | `ops/pypto-golden-generate` | op SPEC + real-activation samples + the CAMPAIGN tolerance | `{op}_golden.py` (torch + torch_npu) |
| operator design | `ops/pypto-op-design` | SPEC, golden, the region's measured device facts (the ceiling) | `DESIGN.md` + `module_interfaces.yaml` |
| operator implementation | `ops/pypto-op-develop` | DESIGN.md | impl modules |
| implementation review / op-call extraction | `ops/pypto-op-review` | the impl under review | per-op PyPTO call listing / structure findings |
| operator verification | `ops/pypto-op-verify` | impl + golden | verification report (runner: `scripts/run_kernel_test.py`) |
| operator artifact validation | `ops/pypto-kernel-validate` | the finished operator artifact + its claims | unified JSON validation report (anti-cheat + precision + performance) |
| numerical debugging | `ops/pypto-precision-compare`, `ops/pypto-precision-debug` | the FAIL case: validation.json diagnostics, saved logits, CAPTURED REAL ACTIVATIONS | root cause + fix notes ON the real activations |
| opaque kernel failures (tile-shape/L0/L1/alignment) | `ops/pypto-general-debug` | the stuck kernel, the failure signature | routed debug reference / root cause |
| performance tuning | `ops/pypto-op-perf-tune` | the hot region impl + measured device facts | tuned impl / mechanism notes |
| complex fused-op integration | `model/pypto-fused-op-integration` | the finished operator | the integrated, model-verified result |
| new model onboarding | `model/hf-npu-e2e-workflow` | — | (not part of a campaign) |

Not directly routed: `pypto-op-perf-panko-manual` is read only by the `pypto-op-orchestrator` plugin's `pypto-op-auto-tuner-panko` agent (an alternative tuning path — NOT reachable through `ops/pypto-op-perf-tune`); `pypto-op-monitor` profiles operator-generation runs (meta-tooling, not a campaign route). Neither belongs in the setup list above.

## Real activations for numerically sensitive candidates

Synthetic operator tests are necessary but NOT sufficient for numerical-sensitive candidates: capture representative REAL model activations (a dev-time forward-hook dump of the target module's inputs/outputs on the campaign workload, prefill and decode shapes included, dtype/strides/layout preserved) and require the specialist's comparison to run on them. Model-level validation remains the only acceptance gate.

## Delegation hygiene

- Invoke the specialist workflow AT THE POINT the campaign needs it; continue the model-level campaign only after its deliverables return.
- Record which skill was executed, what was passed and what came back in the candidate's enable-file notes — "we read the docs" is not a delegation record.
- If a needed capability has no specialist skill, do not invent one: perform the work inside the candidate flow where the skill's own contract permits (simple rewrites, integration wiring), and report the gap.
