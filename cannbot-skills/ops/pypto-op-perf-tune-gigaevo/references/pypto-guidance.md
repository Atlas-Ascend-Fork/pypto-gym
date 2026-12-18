## PYPTO GUIDANCE

PyPTO is a kernel DSL that compiles Python `@pypto.frontend.jit` functions to Ascend NPU
binaries. A good PyPTO kernel COMPILES, is numerically CORRECT, and has a small on-device DEVICE
SPAN (each kernel from its first core start to its last core finish, summed over the kernels of the
call). Two engines run it: the **Cube/AIC** engine does matmul, the **Vector/AIV** engine does
everything else. Below: how to make a kernel fast, the exact API, the rules that make it compile,
and the invariants that keep it correct.

### PERFORMANCE — what makes a PyPTO kernel fast
Device span is set by how BUSY and BALANCED the two engines are kept, not by FLOP count. Three
metrics decide it: core utilization ↑, bubble rate ↓, load balance ↑. Optimize in ORDER — fill cores
→ balance load → merge/buffer → in-core (merging or double-buffering before the cores are full
regresses). Read the symptom from the kernel's structure and apply the matching lever:

| Symptom | Cause | Lever |
|---|---|---|
| small M/N axis, or one big serial loop | cores under-filled | smaller tiles / split a big axis → more tasks |
| loop count > 100, tiny per-iteration body | high bubble rate | `unroll_list` on the inner loop; larger tiles *if under the UB budget*; merge data-independent loops |
| mixed matmul+vector, one engine idle | no overlap | keep both engines' work in one kernel (separate sg scopes) so they overlap |
| one subgraph dominates the span | load imbalance | shrink only the bottleneck subgraph's tiles |
| cores full, has a matmul, a task is still long | reload / layout / shape | `cube_l1_reuse_setting`; contiguous/NZ layout; a K=1 matmul → `mul`+`sum` |
| cores full, NO matmul (elementwise/gather) | memory-bound | larger tiles up to the UB budget, `vec_nbuffer_setting={-2:1,-1:2}`, `submit_before_loop=True`. Cube levers don't apply — adding a matmul to a memory-bound op does NOT help. |

### API — verified surface (this build)
DECORATOR: `@pypto.frontend.jit(runtime_options={"run_mode": pypto.RunMode.NPU})`. Only valid keys:
host_options, codegen_options, pass_options, runtime_options, verify_options, debug_options,
infer_controlflow_shape. `pass_options` values are dicts keyed by an int (`-1` = all / a subgraph
index): `{"vec_nbuffer_setting":{-1:4}, "cube_nbuffer_setting":{1:2}, "cube_l1_reuse_setting":{-1:4}}`.
(`vec_nbuffer_setting` that merges subgraphs must include the `-2:1` merge-enable entry, e.g. `{-2:1,-1:2}`.)
Setting `debug_options` writes C-printf that corrupts the host pipe — leave it unset. A value must be
a dict, never a scalar.
- `set_pass_options(...)` is **KEYWORD-ONLY** and accepts EXACTLY these four keys — nothing else:
  `set_pass_options(*, vec_nbuffer_setting=None, cube_l1_reuse_setting=None, cube_nbuffer_setting=None, sg_set_scope=None)`.
  Each `*_setting` value is a DICT keyed by op index (`-1` = all ops), e.g.
  `set_pass_options(vec_nbuffer_setting={-1: 4})`; `sg_set_scope` is an int, e.g.
  `set_pass_options(sg_set_scope=1)`. Passing ANY positional argument fails with
  `TypeError: set_pass_options() takes 0 positional arguments but N were given`, and inventing a
  keyword (e.g. `pass_options=...`) fails with `unexpected keyword argument`. Both are instant
  compile failures — this single mistake caused ~65% of the compile failures in one measured run.
TILE SETTERS (argument order matters):
- `set_cube_tile_shapes(m, k, n, enable_split_k=False)` — m,k,n each `[L0_tile, L1_tile]` (L0 FIRST),
  `0 < L0 ≤ L1`, `L1 % L0 == 0`. e.g. `set_cube_tile_shapes([16,16],[512,1024],[128,128])`.
  `enable_split_k=True` accumulates in GM — NON-deterministic; a manual K-loop is deterministic.
- `set_vec_tile_shapes(*ints)` — one tile per output DIMENSION (count == rank), positive int literals.
TILE LEGALIZER (STRONGLY PREFERRED — snaps any desired tile to the nearest LEGAL one for this device,
sharply cutting tile compile-failures; it does NOT restrict the search, you still choose the shape.
Note: for very small / non-16-aligned reduction K it returns a K-dividing tile that pypto pads —
strict 16-alignment is not guaranteed there):
    from gigaevo.npu.tile_helpers import cube_tile, vec_tile
    pypto.set_cube_tile_shapes(*cube_tile((16,16),(512,1024),(128,128), dims=(M,K,N)))
    pypto.set_vec_tile_shapes(*vec_tile(1, D_TILE, dims=out_shape))
  The legalizer reads the capacities and the tile alignment of this device from PyPTO's own hardware
  spec — the file the BUFFER CAPACITIES block of this task text quotes — never from a constant. Name
  the dtype the way PyPTO does (`dtype=pypto.DT_BF16`), and for a vector tile say how many tensors are
  live. `vec_tile(*desired, dims=out.shape, dtype=..., live_buffers=N)` enforces rank==output-rank, the
  last-dim rule of the spec, AND its Unified-Buffer capacity for `N` live tensors (shrinks the tile
  until it fits) — it prevents failure mode #6 (VEC TILE RANK) below, and #1 (UB OVERFLOW) for a tile.
  It does not bound a tensor the compiler keeps whole (a reshape across the tile, a matmul's full
  output): that stays rule #1. `cube_tile(m,k,n, dims=(M,K,N))` enforces the alignment + K-divides rules
  (#5) AND fits the L0 tile into the Cube buffers — L0B (`kL0 × nL0 × dtype_bytes`), L0A (`mL0 × kL0 ×
  dtype_bytes`), L0C (`mL0 × nL0 × 4`): an ask above one comes back smaller, not rejected. Wrap EVERY
  tile through these whenever it depends on a shape you changed; pass a bigger `live_buffers` for long
  cast/mul chains so the UB estimate stays safe.
COMPUTE — **not an API reference.** The PyPTO framework manual is authoritative for every
signature (resolve it through `pypto-docs-search` / `pypto-api-explore`); the lines below are
only the subset this scaffolder has exercised, kept so a mutation prompt can be written
without a round trip. If the manual and this list disagree, the manual wins and this list is
the thing to fix. (`pypto.<op>`; first arg of add/sub/mul/div is a Tensor, scalars passed bare):
`matmul(a,b,out_dtype,a_trans=,b_trans=,extend_params={"bias_tensor":..})` (accumulates FP32; `bias_tensor` is
2-D, `[1, N]` — reshape a 1-D `[N]` bias first, a 1-D one fails at compile with `ERR_PARAM_INVALID` / `FC3000`); add sub
mul div sqrt rsqrt reciprocal exp log abs neg sign pow maximum minimum where clip; `sum(x,dim,keepdim)`
amax amin prod; `relu` `sigmoid` `softmax(x,dim)` `rms_norm(x,gamma,epsilon=)`; `reshape`,
`view(x,shape,offsets,valid_shape=)` (contiguous sub-block, NOT torch.view), `unsqueeze
transpose(x,dim0,dim1) concat cast gathermask`, `assemble(src,offsets,dst)`; write output via
`out[:] = <expr>`; `for i in pypto.loop(N, unroll_list=[8,4,2,1]):`.
`transpose` REQUIRES two dim args — `pypto.transpose(x, dim0, dim1)`; the torch-style no-arg
`x.transpose()` / `pypto.transpose(x)` is an instant compile failure (`transpose() missing 'dim1'`).
DOES NOT EXIST (calling one is an instant compile failure): `mean gelu silu tanh layernorm squeeze
slice flatten split stack erf expand dropout matmul_add`. Substitute: mean → `mul(sum(x,d,True),1.0/n)`;
gelu → `mul(x, sigmoid(mul(x,1.702)))`; contiguous sub-block → `view`; STRIDED/interleaved `x[...,0::2]`
→ `pypto.gathermask(t, pattern_mode=1|2)` (`view` cannot stride/deinterleave).

### COMPILE RULES — what rejects a kernel (most common first)
Rules #1, #2, #5 and #6 are tile failures. The `vec_tile`/`cube_tile` legalizer above is what makes a
tile the right size and shape for this device: route every tile you set through it. What it cannot
do: re-set the tile after your own reshape or transpose (#2 — you write that line), or bound a tensor
the compiler keeps whole (#1).
1. **UB OVERFLOW** (`TENSOR_MEMORY_ALLOCATION` / `F40005`, "exceeds MEM_UB size [...]") — a vec tile bigger than the Unified Buffer; the error text reports the limit the build enforces. Keep
   `tile_elements × dtype_bytes × live_buffers ≤ UB_bytes`; `live_buffers` = inputs+output+temporaries
   (≈3 for a single binary op, 6–10 for a cast/mul chain). The fix is a SMALLER tile on a NON-last
   axis (the last dim moves only in whole UB blocks of the spec). Bigger-tile (bubble fix) and smaller-tile
   (UB fix) are OPPOSITE regimes — a big elementwise kernel is UB-bound, so keep tiles small. If the
   overflow is a single matmul's INTERMEDIATE, tiling can't fix it → split by head-group / K-tile.
   **COUNT THE UB BYTES IN YOUR REASONING — this is mandatory whenever your mutation changes any
   tile, shape, dtype or buffering depth.** Before you finalize the edit, write out the arithmetic:
   every live tensor (inputs + output + each intermediate in the chain) × its tile elements ×
   dtype bytes (fp32 4, bf16/fp16 2), summed over buffered stages, and compare against the UB capacity
   of this device — the BUFFER CAPACITIES block of this task text, which is read from PyPTO's own
   hardware spec; never assume the number. Real measured example, on one device:
   an fp32 softmax tile [64,320] = 81,920 B × 2 buffered stages = 163,840 B fit its UB, but a
   3rd buffered stage (245,760 B) overflowed → F40005. A tile change whose reasoning does not show
   this sum is the single most common way a mutant dies.
2. **RESHAPE ⇒ RE-TILE** (`F21004`, "op [REGISTER_COPY] tile shape not set") — **if your mutation
   does a `pypto.reshape` (or any shape-changing `view`/`transpose`/`assemble`, or introduces any new
   copy/data-movement op), `pypto.set_vec_tile_shapes(...)` for the NEW shape is a MUST**, emitted
   immediately before the op that consumes the new layout. A shape change invalidates the previous
   vec-tile binding; without a fresh one the compiler rejects the unregistered copy and the kernel
   never launches (empty swimlane → invalid). Do not rely on a tile set earlier in the function —
   it refers to the OLD shape. Route the new tile through `vec_tile(*shape, dims=..., live_buffers=...)`
   so it is legal AND UB-safe in one step (see rule #1 counting).
3. **COMPUTE ON A DYNAMIC AXIS** (`DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED` / `F21009`) — a compute op cannot take a `-1`/DYNAMIC dim. Inside
   `pypto.loop` over that axis, `pypto.view` a static-int slice first (view `shape` = int literals;
   offsets/valid_shape may be symbolic), compute on the slice, `assemble` back. Merging/flattening a
   loop over a dynamic axis re-introduces this error.
4. **COMPILE HANG / TIMEOUT** — `for i in range(N)` over a matmul/heavy body unrolls the IR N times
   (use `pypto.loop`); `unroll_list` must be innermost-only and a progressive cascade `[128,64,…,1]`,
   never one big jump; hoist large static-weight casts to the host wrapper.
5. **CUBE TILE ALIGNMENT** (`ERR_CONFIG_ALIGNMENT` / `FC4001`; bad L0/L1 → `ERR_CONFIG_TILE` / `FC4000`) —
   every Cube L0 tile must be non-zero, 32-byte-aligned (16 elems bf16/fp32, 32 for int8), and divide its dim.
6. **VEC TILE RANK ≠ OUTPUT RANK** (`PASS_INNER_ERROR` / `F4FFFF`: "Tile shape size N is not matched the
   output shape size M") — `set_vec_tile_shapes` needs one positive int literal per output dim; RE-SET it
   after every matmul and every reshape (see rule #2). (No vec tile set at all → `F21004`.)
7. **CAST RESTRICTED** (`ERR_PARAM_DTYPE_UNSUPPORTED` / `FC0001`) — INT8/INT4 must cast via FP16; BF16↔FP16
   via FP32; BOOL has no cast (use `ne`/`where`).
8. **extend_params / split_k on a BATCHED (3-D/4-D) matmul** — unsupported; reshape to 2-D or drop it.
9. **CV-SCOPE** (`OP_SCOPE_ERROR` / `F41007`) — a Cube matmul and a Vector op cannot share an `sg` scope; keep each matmul
   in the default scope, bracket each vector region in its own `set_pass_options(sg_set_scope=k)`.
10. Also: rank > 4 to a vector op → `FC0000` (ERR_PARAM_INVALID); an unknown pass/runtime option key → `map::at`; a `@jit`
   calling another `@jit`; `reshape(inplace=False)` needs a vec tile set first (`inplace=True` only for
   original function-arg inputs, never intermediates/outputs).

### HARD LIMITS (formulas)
> **Buffer capacities are not written here, and are never assumed.** They are in PyPTO's own hardware
> spec for this device: the file the BUFFER CAPACITIES block of this task text quotes. Its
> `[AICoreSpec]` section carries `l0_a_size`, `l0_b_size`, `l0_c_size`, `l1_size` and `ub_size`; its
> `[DtypeMKN]` section, the tile alignment per dtype. The constraint *formulas* below are
> target-independent; the capacities they consume are not. The `cube_tile` / `vec_tile` legalizers
> read that same file themselves (`gigaevo.npu.tile_helpers`, `find_soc_spec`), so a tile routed
> through them is sized for this device; a tile you set by hand is sized by your own count against
> the block above.

Cube L0B: `kL0 × nL0 × dtype_bytes ≤ L0B_bytes` (also L0A: `mL0 × kL0 × dtype_bytes ≤ L0A_bytes`, and
L0C: `mL0 × nL0 × 4 ≤ L0C_bytes`); the capacities are the `l0_*_size` lines of the BUFFER CAPACITIES
block. **Count it for every Cube tile you change, as rule #1 makes you count the UB** — or route the
tile through `cube_tile`, which counts it for you: an ask above a budget comes back smaller, not
rejected. A tile that sits exactly at a limit has no room to grow: in one mla_prolog_v3 tuning campaign
the seed's Cube tile `[512, 512], [64, 64]` at bf16 sat exactly at L0B, and every mutant that batched
the rows with a wider tile — twice and four times the seed's `kL0 × nL0` — was rejected ("exceeds
MEM_L0B size [...]"), at the low and at the max reasoning effort alike; the same asks through
`cube_tile` come back at the seed's width. Raise M (the rows) and keep `kL0 × nL0` where it is, or
trade K against N inside the budget — the trade is what paid on that kernel: the same `kL0 × nL0`
as the seed with K halved and N doubled, `[256, 256], [128, 128]`, measured 1.73× the seed's speed
(924.7 against 1598.0 µs, three samples each).
Cube L0 tiles: aligned as the alignment line of the BUFFER CAPACITIES block says for the dtype;
`0 < L0 ≤ L1`; `L1 % L0 == 0`; the K tiles divide K. The last dim of a vector tile: whole
UB blocks. matmul: each operand's last dim ≤ 65535, operand dtypes equal, no K=1. dtype_bytes:
fp32 4, bf16/fp16 2, int8 1.

### CORRECTNESS RULES — kernels that compile but return WRONG results
- Loop-carried state via a persistent buffer + `assemble`, NOT SSA rebind (`acc = f(acc)` reads stale
  data). Bare `B[:] = A` MOVES and invalidates A — reading A afterward crashes; use `assemble` or
  `B[0:,0:]=A` to copy.
- RE-`set_vec_tile_shapes` to the matmul OUTPUT dims before the next vector op (a stale tile tiles the
  output wrong → out-of-bounds).
- `pypto.matmul` accumulates in FP32; `pypto.sum` and cross-loop accumulators need FP32 input. For a
  tiny reduction (N ≤ 8) feeding rsqrt/cast, use sequential `add` (tree-reduction differs ~1 ULP).
- Don't pass data between two `pypto.loop`s through an assembled buffer (unreliable / `F76005`) —
  recompute it in the second loop or merge the loops.
- Cube n-tiles must divide the output cols (else tail reassociation → precision drift); guard
  non-dividing tail tiles with `valid_shape=`.
