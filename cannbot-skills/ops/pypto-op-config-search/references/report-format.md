# Persisted results

Each `tune` writes one output directory. `CONFIG_SEARCH_REPORT.md` includes
the triple, device, measurement provenance, baseline and optimizer results,
resolved search space, per-trial outcomes and convergence. The objective is
perf-analyzer DEVICE-SPAN in microseconds; workflow duration is separate.

`optuna_result.json` contains measured candidates,
best configuration, skipped/invalid counts, reuse provenance, guided moves,
refinement, finalist samples and delivery-test outcomes. `best_impl.py` is
the delivered implementation. Distinguish its re-measured median from the
lowest individual search sample.

`finalist.delivery_status` says what the operator's own test established
for the delivered file: `passed` (the delivered candidate passed it),
`unverified` (the test could not judge: not runnable, or the device stayed
busy; the pick is delivered and must be reported as not verified),
`original` (the original is delivered: it is the fastest, or every faster
candidate failed its test), `blocked` (a candidate failed and the original
did not pass either, so nothing could be verified and the original is
kept), `not_tested` (the delivery test is off). A candidate whose test
failed is never delivered.

`search_ledger.json` checkpoints warmup and search. Pending entries are
retried on resume. A compatible ledger takes precedence over compatible
result JSON; reused rows retain their labels and source provenance. The
budget is the total of unique valid measurements, including reused rows.
Reuse requires matching `impl_sha256`, `test_sha256`, `golden_sha256` and
`helper_sha256` fields. `helper_sha256` maps the filenames copied beside
the candidate to their SHA-256 digests and is empty when there are no
helpers. A ledger with missing or mismatched hashes refuses to resume.
Result JSON with missing or mismatched hashes can still supply settings
via `--seed-config`, which measures the seed again.

Candidate timeout/error/OOM results are expected. Report counts without
opening individual failed logs unless the user asks. For comparisons,
keep the original baseline, correctness gates and timing path identical;
report the repeats, same-session reference, selection rule, and whether
every delivered file passed its operator test. Best-of-several attempts is
a selected result, not the expected result of one fresh search.
