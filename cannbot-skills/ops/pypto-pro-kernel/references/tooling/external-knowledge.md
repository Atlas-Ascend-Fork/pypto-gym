# External CANN knowledge (optional)

An optional `cannbot-knowledge` checkout, provisioned by the `pypto-pro-op-orchestrator` plugin installer, can be queried through its `knowledge-query` CLI. It is a separate knowledge source with its own governance, platform filters and index; it is not part of this skill. The skill remains complete and usable when the checkout is absent, and it is used only after the user explicitly asks for external knowledge.

The CLI returns candidate cards, their `local_path` and `card_sha256`. It does not return a verdict for the current kernel, and it does not replace numerical acceptance or paired timing.

## Consent and precedence

Do not download, provision or query an external knowledge base until the user explicitly asks to use external knowledge. A checkout that happens to exist is not consent. Explicit requests include asking to `使用外挂知识库调优` or `使用外挂知识库查询 <问题>`; treat those as consent to query, not to install.

After that request, consult local material first: this skill's references and examples, the optional card library, project documentation, and the installed or source-checked framework. Use the external source only for a gap the local material does not answer. When they conflict, local statements, installed declarations and measured behavior take precedence.

## Provisioning and absence

`cannbot-knowledge` is a declared dependency of the `pypto-pro-op-orchestrator` plugin, not of this skill. The plugin installer clones it under `<project>/.cannbot/dependencies/pypto-pro-op-orchestrator/cannbot-knowledge`, runs the knowledge repository's own `install.sh consumer`, and prepares `.cannbot/knowledge.env` plus the retrieval index. This skill never clones, installs dependencies or rebuilds the index; the installed checkout is read-only during a task.

This helper only resolves and verifies that installation. Resolution order: `--root`, `CANNBOT_KNOWLEDGE_ROOT`, the nearest `.cannbot/knowledge.env`, `<project>/.cannbot/dependencies/*/cannbot-knowledge`, then legacy `.opencode/cannbot-knowledge` or `cannbot-knowledge` checkouts. It writes nothing and performs no network access.

Run it from the project root: `python3 .opencode/skills/pypto-pro-kernel/scripts/setup_external_knowledge.py --check` (use each tool's own Skill install path; from inside the Skill directory the same script is `scripts/setup_external_knowledge.py`). Every run is read-only and `--check` is accepted for compatibility. `--root` selects an existing checkout, `--source` selects the knowledge base (default `cannbot-knowledge`) and `--list-sources` lists the registered ones. `--strict` makes an unavailable installation exit non-zero; the default exits zero so a missing source does not block a kernel task.

When the checkout or its index is absent, report external knowledge as unavailable and continue. Do not download it, do not rebuild the index, do not block the task, and record a knowledge gap only when the user explicitly relies on external knowledge. Repair is an install-time action: re-run the plugin installer, or point `CANNBOT_KNOWLEDGE_ROOT` at an existing checkout.

## When to query

After the user has requested external knowledge, use the external source only to close a
specific gap that remains after local consultation — for example an unresolved API semantic, a
platform-specific behavior or a failure mode with no local coverage — and not for broad
mechanism surveys. If the local material above can answer the question, do not query the
external source.

Do not make it a default reading path, and do not repeat the same query in every tuning round.

Retrieval and card reading consume context and time, which can slow tuning, so use the source only when tuning has actually stalled at a bottleneck, not as a routine step in every round. External cards can help, but only sometimes: a documented mechanism remains a conditional candidate for the current kernel.

## Query

Run the CLI from the checkout. `--knowledge-root` is the checkout root; the rest are query arguments.

```bash
python3 <root>/.agents/skills/knowledge-query/scripts/knowledge_query.py \
  --knowledge-root <root> discover

python3 <root>/.agents/skills/knowledge-query/scripts/knowledge_query.py \
  --knowledge-root <root> search \
  --query "<entity + one constraint>" --platform <target> --status stable \
  --type optimizations -k 5 --json
```

| Need | Query |
| --- | --- |
| Exact API, type, macro or error code | add `--match literal` and pass the whole symbol, not a multi-word conjunction |
| Mechanism, symptom or design question | default text match; write `entity + one constraint` |
| Filters | target `platform`, `status=stable`, and a profile such as `optimizations`, `runbooks` or `concepts`; add `--domain ops` first, then `tools` or `runtime` only when the question moves there |
| Candidate count | start with `-k 5`; widen only after a genuine miss. `count` is the returned page, not the corpus total |
| Human-readable output | `--text` instead of `--json`; formal evidence uses `--json` |

The CLI exposes `discover` and `search` only; it has no separate read command.

## Read and apply

- Open the returned `local_path` and read the complete card. A title or description alone does not establish a mechanism.
- Check the card's platforms, status, version boundary, sources and failure conditions against the current workload and toolchain.
- Turn the card into a testable hypothesis: record `observation`, `change`, `prediction` and `reject_if` in the existing experiment selection. A documented optimization is conditional, not a measured gain.
- An `unverified` trust tier and a mechanism explanation do not establish runtime support or speed. Paired native timing still decides whether the kernel is faster, and numerical checks still decide correctness.
- Cite the returned `path` and `card_sha256` in the evidence report, and distinguish documented facts, local source observations and engineering inference.

## Zero hits and errors

- Exit code `2` means an argument, index or input error: report it as a blocker instead of retrying blindly.
- Exit code `0` with no results is a valid miss. Record the knowledge gap; a miss does not prove the capability is absent and does not justify substituting another DSL's semantics.
- A missing or stale index is a blocker owned by the knowledge repository maintainers. Do not rebuild it during a kernel task and do not silently fall back to an older result.
- Record the index provenance returned by `discover` when the result informs a reported decision. This is a commit identifier bound to the evidence, not an audit receipt.

## Boundaries

- The source is read-only: do not write cards, receipts or artifacts through this workflow, and do not copy card bodies into this skill.
- It is not a coverage source. Method enumeration and closure remain owned by the optional card library described in [optimization tools](optimization.md#optional-performance-card-source).
- Its conclusions do not override local source, installed declarations or measured behavior. When they conflict, follow [the evidence rules](../verification/evidence.md) and report the conflict.
