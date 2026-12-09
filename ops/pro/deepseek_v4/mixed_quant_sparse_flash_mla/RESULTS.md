# mixed_quant_sparse_flash_mla 结果说明

本文给出 `mixed_quant_sparse_flash_mla` 的精度与性能结果：用哪些用例检验、按什么标准判定、实测数据是多少。
所有数值均为本机实测。设计与取舍见 [DESIGN.md](DESIGN.md)。

## 1 用例

**精度用例**：`tests/test_mixed_quant_sparse_flash_mla.py`，共 6 项。

| 用例 | 覆盖点 |
| :--- | :--- |
| `test_swa_pa_bbnd_sliding_window` | SWA：滑动窗口、多 batch、PA_BBND 布局 |
| `test_csa_pa_bbnd_c4_causal_and_residual` | CSA：`cmp_ratio=4`、`cmp_residual_kv`、稀疏索引含 `-1` 哨兵 |
| `test_hca_pa_bbnd_continuous_cmp` | HCA：连续 cmp_kv 跨两个 tile |
| `test_full_sparse_csa_with_topk_lengths_and_empty_row` | 两侧 topk_length、空行（输出严格为 0，LSE 等于 sinks） |
| `test_bsnd_layout_and_head_counts[16]`、`[128]` | BSND 布局、非 64 的 head 数、不返回 LSE |

**性能用例**：`tests/bench_msprof.py` 内置 6 个用例（Decode / Prefill × CSA / HCA / SWA），另可用 `--xlsx` 与 `--excel-id`
运行表格中的用例。本文另测了表格里的 20 个用例。

## 2 精度标准

`tests/assets/mixed_quant_sparse_flash_mla_precision.py` 的 `assert_mqsmla_close` 以独立的 CPU FP32 参考实现
（`tests/assets/mixed_quant_sparse_flash_mla_golden_cpu.py`）为基准：

- `out`（BF16）：`atol = 2e-2`，`rtol = 2e-2`；
- `lse`（FP32）：`atol = 1e-3`；
- `out` 与参考的余弦相似度不低于 `0.9995`；
- 空行单独检查：`out` 必须严格为 0，`lse` 必须等于 `sinks`。

**结果**：2026-12-08 在本机运行，6 项全部通过。

## 3 性能结果

**测试环境**

| 项目 | 取值 |
| :--- | :--- |
| 硬件平台 | Ascend 950PR（`npu-smi` 显示 8 卡，使用 device 0），cube 核数 28，大形状的 `block_dim = 28`、`Mix Block Dim = 56` |
| 软件环境 | CANN 9.3.0、pypto 0.3.0、Python 3.12.16、torch 2.14.0+cpu、torch_npu 2.14.0 |
| 计时工具 | 应用态 `msprof --ai-core=on --aic-metrics=PipeUtilization --task-time=on --ascendcl=on`，取 `op_summary` 中 kernel 的 `Task Duration(us)`；预热 20 次后取 30 次启动的中位数 |
| 对照 | CANN 9.3.0 内置的 AscendC 实现 `cann_ops_transformer.mixed_quant_sparse_flash_mla`，同一脚本 `--impl ascendc` |

`msprof op` 的回放计时与应用态计时不一致（例如 Case5 的 PyPTO 回放为 536.6 µs，应用态为 534 µs；AscendC 回放轨迹跨度
526.7 µs，应用态 434 µs），本文一律采用应用态数据。

### 3.1 内置 6 个用例

| 用例 | T | B | S2 | 本实现 (µs) | AscendC (µs) | 本实现 / AscendC |
| :--- | --- | --- | --- | --- | --- | --- |
| Case1 Decode CSA | 42 | 7 | 8192 | 30.2 | 33.0 | 0.92 |
| Case2 Decode HCA | 42 | 7 | 8192 | 15.0 | 17.7 | 0.84 |
| Case3 Decode SWA | 42 | 7 | 8192 | 12.1 | 15.9 | 0.76 |
| Case4 Prefill CSA | 3584 | 1 | 3584 | 1288.1 | 1332.7 | 0.97 |
| Case5 Prefill HCA | 3584 | 1 | 3584 | 452.1 | 434.1 | 1.04 |
| Case6 Prefill SWA | 3584 | 1 | 3584 | 384.6 | 373.8 | 1.03 |

### 3.2 表格中的 20 个用例

选法：Decode 全部 3 个；Prefill 在 T = 1、2390、3259、3584、4095、4479 上取 CSA、HCA、SWA，其中 T = 4095 只取 CSA 和 HCA。

| 编号 | 阶段 / 模板 | T | S2 | 本实现 (µs) | AscendC (µs) | 本实现 / AscendC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Decode CSA | 42 | 8192 | 30.2 | 33.0 | 0.92 |
| 2 | Decode HCA | 42 | 8192 | 15.0 | 17.7 | 0.84 |
| 3 | Decode SWA | 42 | 8192 | 12.1 | 15.9 | 0.76 |
| 81 | Prefill CSA | 1 | 128 | 7.5 | 14.9 | 0.51 |
| 122 | Prefill HCA | 1 | 128 | 7.9 | 13.7 | 0.58 |
| 200 | Prefill SWA | 1 | 128 | 6.7 | 13.0 | 0.52 |
| 39 | Prefill CSA | 2390 | 2432 | 781.1 | 822.9 | 0.95 |
| 60 | Prefill HCA | 2390 | 2432 | 300.7 | 297.4 | 1.01 |
| 179 | Prefill SWA | 2390 | 2432 | 253.4 | 247.0 | 1.03 |
| 82 | Prefill CSA | 3259 | 3328 | 1162.1 | 1207.9 | 0.96 |
| 123 | Prefill HCA | 3259 | 3328 | 419.5 | 396.4 | 1.06 |
| 201 | Prefill SWA | 3259 | 3328 | 348.9 | 338.6 | 1.03 |
| 4 | Prefill CSA | 3584 | 3584 | 1288.1 | 1332.7 | 0.97 |
| 5 | Prefill HCA | 3584 | 3584 | 452.1 | 434.1 | 1.04 |
| 6 | Prefill SWA | 3584 | 3584 | 384.6 | 373.8 | 1.03 |
| 120 | Prefill CSA | 4095 | 4096 | 1526.9 | 1534.3 | 1.00 |
| 163 | Prefill HCA | 4095 | 4096 | 529.4 | 518.5 | 1.02 |
| 121 | Prefill CSA | 4479 | 4480 | 1701.6 | 1679.3 | 1.01 |
| 164 | Prefill HCA | 4479 | 4480 | 590.8 | 575.2 | 1.03 |
| 240 | Prefill SWA | 4479 | 4480 | 477.1 | 455.2 | 1.05 |

按分组汇总（比值的几何平均）：Decode 0.84，Prefill T = 1 为 0.53，Prefill CSA 0.98，Prefill HCA 1.03，Prefill SWA 1.03。
每个用例只测了一轮，1% 到 2% 以内的差异不足以说明快慢。

### 3.3 每行代价与剩余优化空间

构造所有行模式相同的输入，用 kernel 时间除以行数，得到每种行的代价（3584 行、28 个 block）：

| 行模式 | 每行耗时 (µs) |
| :--- | --- |
| 只有 1 个 1-token 的 tile | 2.86 |
| 1 个小 tile（平均 64 行） | 2.82 |
| 1 个满 tile（128 行） | 3.03 |
| 满 tile 加 cmp tile | 3.59 |
| 2 个满 tile | 4.90 |

- 每行有约 2.8 µs 的延迟下限，此时 cube 的矩阵乘和 vector 都大部分时间在等待。窗口只有一两个 tile 的 prefill 行，
  大部分时间花在这个下限上。HCA 和 SWA 的 Prefill 比 AscendC 慢 3% 到 5%，差距主要在这里。
- [DESIGN.md](DESIGN.md) 第 2 节代价模型的常数就是由这组数据拟合的：行代价取 `2.8` 与 `1.16 + 各 tile 代价之和` 中的较大值，
  每个 tile 的代价为 `0.12 + 1.75 × (行数 / 128)`。Case5 按模型计算的总代价除以 28 约为 449 µs，实测 452 µs，
  说明这个用例的 block 间负载已经基本均衡。
