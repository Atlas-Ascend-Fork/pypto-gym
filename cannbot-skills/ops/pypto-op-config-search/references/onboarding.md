# Prepare a kernel triple

Supply an existing PyPTO implementation, its Torch golden, and a test for
one fixed shape. Keep dtype, inputs, tolerances and semantics unchanged.
The test must expose `make_inputs(device)` or `_make_inputs(device)` without
other required arguments.

Run `check`, `inspect-space` and `validate-space` with the same triple and
space options intended for tuning. By default these checks run on CPU. Pass `--device-id` to either space command to include the tile centers and warmup seeds for that NPU. Inspect discovered
and searched sites, the resolved grid, and `baseline_patch_faithful: True`:
patching the baseline must reproduce the implementation's configuration.
`impl` means keep the call as written, or keep an inserted setter absent
so the compiler chooses its default.

## Source patterns the scanner reads

Sites are found by their spelling, `pypto.<name>(`, in source order
(`pypto.set_cube_tile_shapes`, `pypto.set_vec_tile_shapes`, `pypto.matmul`,
`pypto.batch_matmul`, `pypto.loop`, `pypto.reshape`, ...). Site ids
(`cube_kL1@1`, `unroll_list@0`) count executable calls only.

| Pattern in the impl | Handling |
|---|---|
| `import pypto` and calls written `pypto.<name>(...)` | Supported. |
| The same call text in a comment, a docstring or another string literal | Ignored: not a site. This covers setters, loops, `matmul`, `reshape` / `view`, `transpose` and the `@pypto.frontend.jit` decorator; scope markers (`sg_set_scope`) and module tile constants are still read as text. |
| `import pypto as p`, `from pypto import matmul` | Not supported: `check` fails and names the line. Write `import pypto`. |
| A tile setter alone in an `if` / `try` / `match` branch, with the operation after the branch | `check` prints a warning. The setter is taken as the next operation's own setter, so no dedicated setter is inserted; when the branch is skipped the operation keeps the compiler default. Move the setter next to the operation, or set the tiles on both paths (an `if` / `else` that ends with a setter in each branch is not reported). |
| A setter and its operation in the same branch, or in a `pypto.loop` body | Supported. |

Repeated setters are independent knobs (`cube_kL1@0`, `cube_kL1@1`, ...).
Identifier-bound tile constants are resolved by default;
`--no-resolve-identifiers` pins those axes. `--no-materialize-vec` keeps the
implementation's existing Vector setters instead of adding setters after
each view or reshape.

Before an authorized NPU run, load the normal CANN/PyPTO environment,
confirm the requested device is available, and read the sibling
perf-analyzer skill. The implementation measures the original unpatched
kernel before searching. Use `scripts/launch_tune.sh` for long runs.

Use one output directory per independent attempt. Reusing a directory
resumes its ledger when the workload matches. The ledger and result JSON
record SHA-256 digests of the impl, test, golden and local helpers copied
next to each candidate. Reuse requires matching hashes, SoC, UB/L0 buffer capacities and Cube core count.
An incompatible ledger refuses to start. Use a new output directory to
re-measure, or `--fresh` to overwrite its checkpoint. To keep a
configuration from an older run, pass its result JSON or a config JSON
to `--seed-config`. Increasing
`--budget` continues toward the new total, including compatible reused
measurements. The baseline is measured again for the current session.

See [options.md](options.md) for overrides and
[measurement-contract.md](measurement-contract.md) for timing provenance.
