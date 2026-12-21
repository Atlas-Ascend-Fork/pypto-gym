# Platform and grids

The skill targets Atlas A2/A3 (Ascend 910); Ascend 950 is outside its scope.
Tuning selects each logical device in a fresh process. The host reads the
SoC name and Cube count with `torch_npu.npu.get_device_properties(device)`,
sets CANN's compile target to that SoC, and queries `UB_SIZE`, `L0A_SIZE`,
`L0B_SIZE` and `L0C_SIZE` in bytes. These readings feed the on-chip pre-check
and tile heuristics. A pool shares a search space and measurements, so its
devices must report identical capabilities. A missing reading stops tuning
before measurement.

Read the pinned [npu-arch hardware parameters](https://gitcode.com/cann/cannbot-skills/blob/e3f6d21cccf39eacc6393d23d9bc18c1b03a0d0d/ops/npu-arch/references/npu-hardware-params.md#L103)
and [runtime query guide](https://gitcode.com/cann/cannbot-skills/blob/e3f6d21cccf39eacc6393d23d9bc18c1b03a0d0d/ops/npu-arch/references/npu-arch-guide.md#L203).
The Python host uses CANN's [SoC capability interface](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/others/tbeaicpudevg/atlasplatform_07_0005.html).

Python builds grids in `search_space.extended_knob_grids` and then adds
each callsite's implementation value. The original configuration remains
a point in the space. Values are finite search candidates, not official
recommendations or a promise that every combination compiles.

| Knob | Default grid before callsite values |
|---|---|
| Cube L0/L1 axes | 16, 32, 64, 128, 256, 512, plus aligned dimensions and their halves up to 1024 |
| Vector batch/M | 1, 4, 8, 16, 32, 64, 128, plus dimensions/halves up to 1024 |
| Vector N | 32, 64, 128, 256, 512, 1024, plus aligned dimensions and halves |
| Unroll | None, [2], [2,1], [4,2,1], [8,4,2,1], [16,4,1], [32,8,2,1], [64,16,4,1] |
| Stitch | None, 128, 256, 512 |
| Device schedule | None, 0, 1, 2, 3 |
| Vector buffers | None, 1, 2, 3, 4, 8 |
| Tile constants | Implementation value, half, twice, quarter, four times, where positive/integral |

`--heuristic-tiles` opts in to a neighborhood around the Python port of
`SetHeuristicTileShapes`. It is off by default. The guided search also
traces full Vector rows and whole Cube axes; inspect the resolved space
for actual per-site values.

Compile-invalid settings and worker timeouts do not consume the
unique-valid budget. Static alignment and on-chip memory checks reject
known invalid candidates before measurement. The golden comparison
still decides correctness.

## L2 cache flush constants by NPU architecture

`torch.npu.synchronize()` waits on the host stream but does not evict or
flush the NPU L2 cache. Before every timed kernel launch (after
`make_inputs`, `golden`, and any warmup calls), reduce a throwaway NPU
random buffer larger than the SoC's shared L2 cache (`buf.sum()`) so dirty
cache lines are written back to HBM and `inputs` do not stay warm in L2
(matching `cannbench`'s `L2_SIZE + 4 MiB` reduce flush).

The skill's `output_compare.flush_l2_cache()` queries CANN's
`tbe.common.platform.get_soc_spec("L2_SIZE")` at runtime (falling back to
the table below by SoC name, then to `256 MiB`) and allocates
`L2_SIZE + 4 MiB`. For standalone `test_<op>.py` scripts that define a
static `float32` element constant (`_L2_FLUSH_ELEMS`, 4 bytes/element),
choose the constant for your target NPU architecture (sourced from CANN
`platform_config/*.ini`):

| NPU architecture / SKU family | CANN SoC names | CANN `L2_SIZE` | Minimum flush (`L2 + 4 MiB`) | Recommended `_L2_FLUSH_ELEMS` (`float32`) |
|---|---|---:|---:|---|
| **Atlas A2** (`910B1 / B2 / B2C / B3`) | `Ascend910B1`, `Ascend910B2`, `Ascend910B2C`, `Ascend910B3` | 192 MiB | 196 MiB (`49 * 1024 * 1024`) | `64 * 1024 * 1024` (256 MiB) |
| **Atlas A2** (`910B4-1`) | `Ascend910B4-1` | 168 MiB | 172 MiB (`43 * 1024 * 1024`) | `48 * 1024 * 1024` (192 MiB) or `64 * 1024 * 1024` (256 MiB) |
| **Atlas A2** (`910B4`) | `Ascend910B4` | 96 MiB | 100 MiB (`25 * 1024 * 1024`) | `32 * 1024 * 1024` (128 MiB) or `64 * 1024 * 1024` (256 MiB) |
| **Atlas A3** (`910_9372–9392`) | `Ascend910_9372`, `9381`, `9382`, `9391`, `9392` | 192 MiB | 196 MiB (`49 * 1024 * 1024`) | `64 * 1024 * 1024` (256 MiB) |
| **Atlas A3** (`910_9362`) | `Ascend910_9362` | 168 MiB | 172 MiB (`43 * 1024 * 1024`) | `48 * 1024 * 1024` (192 MiB) or `64 * 1024 * 1024` (256 MiB) |
| **Atlas A5** (`950DT / 950PR`) *(reference only; outside skill scope)* | `Ascend950DT_9571..95A2`, `Ascend950PR_9579..9599` | 96–128 MiB *(128 MiB Server, 112 MiB PCIe, 96 MiB 957d)* | 132 MiB (`33 * 1024 * 1024`) | `40 * 1024 * 1024` (160 MiB) |
| **Ascend 910A** (`910A / Pro / Premium`) | `Ascend910A`, `Ascend910ProA/B`, `Ascend910PremiumA` | 32 MiB | 36 MiB (`9 * 1024 * 1024`) | `16 * 1024 * 1024` (64 MiB) |
| **Ascend 310P** (`310P1 / P3 / P5 / P7`) | `Ascend310P1`, `Ascend310P3`, `Ascend310P5`, `Ascend310P7` | 16 MiB | 20 MiB (`5 * 1024 * 1024`) | `8 * 1024 * 1024` (32 MiB) |
| **Ascend 310B** (`310B1–B4`) | `Ascend310B1`..`Ascend310B4` | 4 MiB | 8 MiB (`2 * 1024 * 1024`) | `2 * 1024 * 1024` (8 MiB) |

- **Portable Atlas A2/A3 constant:** `_L2_FLUSH_ELEMS = 64 * 1024 * 1024`
  (256 MiB FP32) safely exceeds the 192 MiB maximum L2 across all Atlas A2
  and A3 SKUs. Flush and synchronize before the timed kernel call.
- **Standalone test helper pattern:**

  ```python
  _L2_FLUSH_ELEMS = 64 * 1024 * 1024  # 256 MiB FP32 (> 192 MiB max Atlas A2/A3 L2)

  def _flush_l2_cache():
      buf = torch.randn(_L2_FLUSH_ELEMS, dtype=torch.float32, device="npu")
      _ = buf.sum()
      del buf
  ```
