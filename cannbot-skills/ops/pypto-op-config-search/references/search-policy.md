# Search policy

The skill searches a finite grid of discovered kernel settings. Each run uses
one prepared fixed-shape triple and checks every valid candidate against its
golden reference.

## Default search

1. Measure the unpatched implementation and warmup seeds anchored to it.
2. Run a guided sweep from the incumbent, with single-coordinate moves
   and paired moves for interacting knobs. These include joint Cube K/N,
   whole-axis Cube tiles, full Vector rows with a second axis, and up to
   three pairs of tile constants.
3. Let Optuna TPE spend the remaining budget. Guided search stops at 80%
   of valid measurements. Small gains on noisy kernels are confirmed
   with repeats; repeats do not consume unique-valid slots.
4. At 85% of the budget, once guided search stops, refine the three best
   candidates. First retry up to six tile moves that timed out or narrowly missed
   the incumbent, then split Vector group moves site by site, then
   propose one- or two-knob changes. Timed-out late retries get twice the
   normal worker timeout, bounded by the search deadline.
5. Re-measure the three best candidates and the original. Add two rounds
   when any finalist's coefficient of variation is at least 5%. Test the
   median winner with the operator's own test before delivery. A busy
   device gets one retry after 20 seconds; persistent busy status is
   recorded as unable to judge, rather than a correctness pass.

The search has one method: guided moves, Optuna TPE and refinement share
one budget and one ledger. Optuna supports parallel coordinators over
authorized devices, with the valid/in-flight total capped by the budget.

## Supported configuration families

| Family | What can change |
|---|---|
| Cube | Per-callsite M/K/N L0/L1 tiles, split-K, L1 reuse and buffer options |
| Vector | Per-callsite tiles, full last-axis rows, transpose tiles and buffer count |
| Loops | Per-loop unroll lists |
| Scheduling | Stitch, device schedule, scope regions, combine-axis and valid-shape options |
| Storage | Per-tensor cache policy and module tile constants |

Repeated setters are independent knobs (`cube_kL1@0`, `cube_kL1@1`, ...).
The baseline value is the literal at each callsite. `impl` means leave it
as written, including leaving an inserted setter absent. Materialization
adds missing setters before matmuls or after views/reshapes and preserves
call arity. `--no-materialize-vec` keeps existing Vector setters.
`--disable-site` can narrow the discovered configuration sites. `inspect-space` reports the resolved grid. Add `--device-id` to preview its device-specific seeds.

Separate A/B K tiles, additional workspace/launch controls, unsupported
buffer-map forms and product-specific scheduling APIs are preserved when
present, rather than guessed. A failed search means no better point was
found in this grid for this triple, not that the kernel is globally optimal.

## Invalid candidates and resume

Prechecks cover Cube L0/L1 relationships and alignment, split-K output
dtype, unroll-product limits, and static on-chip-memory bounds.
Unresolved static shapes do not justify rejection. A 5% audit
share measures memory-rejected candidates to check the rule.

Skipped and failed candidates do not consume the unique-valid budget.
Optuna records invalid outcomes as infinity and continues. Late metrics
can be accepted if the timed-out worker already wrote valid metrics;
worker process groups are cleaned up after completion. Individual invalid
candidate forensics require a user request.

Resume uses a compatible ledger first, otherwise compatible result JSON.
Kernel/test/golden identity and measurement provenance must match; an
incompatible ledger refuses to start. `--fresh` is an intentional
checkpoint overwrite. Final promotion compares against a freshly measured
unpatched baseline and retains the original on regression.
