# mixed_quant_sparse_flash_mla 设计说明

本文说明 `mixed_quant_sparse_flash_mla` 的 PyPTO-Pro 实现：计算如何划分、核间与核内如何切分、
选用哪些接口、流水如何组织，以及当前已知的限制。实现位于
[op_kernel/mixed_quant_sparse_flash_mla.py](op_kernel/mixed_quant_sparse_flash_mla.py)，单个 `@pl.jit(auto_mutex=True)`
的 1:2 MIX Cube+Vector kernel，加一组 `@pl.vector_function`。接口与语义对齐华为 AscendC 算子
`cann_ops_transformer.mixed_quant_sparse_flash_mla`（`quant_mode=1`），运行于 Ascend 950PR（`dav3510`）。
精度与性能数据见 [RESULTS.md](RESULTS.md)。

## 1 计算阶段划分

整个算子分两部分：host 侧的 metadata 规划，和 device 侧的一个 MIX kernel。

| 部分 | 内容 | 代码位置 |
| :--- | :--- | :--- |
| metadata 规划 | 按每行代价把 query 行切成连续区间分给各 block，写入 1024 个 int32 | `mixed_quant_sparse_flash_mla_metadata`、`_estimate_row_weights` |
| cube 段（`pl.section_cube`） | 对每个 KV tile 依次做 QK^T 与 P·V，并把 S、O 从 L0C 搬到 UB | kernel 的 `for clk in pl.range(0, total_steps + 2, 1)` 循环 |
| vector 段（`pl.section_vector`） | 反量化 KV、在线 softmax、累加 O，并在行末写出 O 与 LSE | kernel 的 `for clk in pl.range(0, total_steps + 3, 1)` 循环 |

每个 block 有 1 个 cube 核和 2 个 vector 核。一行（一个 query token 的 64 个 head）的全部 KV tile 按顺序经过
"反量化 → QK^T → softmax → P·V → 累加"这条链，相邻 tile 之间靠多槽缓冲重叠。

## 2 核间切分策略

- **按行分配**：一个 block 处理一段连续的 query 行。metadata 每个 block 占 9 个 int32，依次为
  `enable, bn2s, m_s, 0, bn2e, m_e, 0, 0, 0`，行范围由 `cu_seqlens_q` 与 `m_s`、`m_e` 确定。
- **按代价切分**：`_estimate_row_weights` 给每行一个代价（单位 µs）。一行有约 2.8 µs 的延迟下限；超出后每个
  tile 的代价约为 `0.12 + 1.75 × (tile 行数 / 128)`。host 对代价做前缀和，按 `total_w × (blk + 1) // used_blocks`
  二分找每个 block 的行边界。
- **块数**：`used_blocks = min(cube 核数, 总行数)`。本机 cube 核数为 28，所以大形状的 `block_dim` 为 28。
- **不拆行**：一行的 KV 范围不会被拆到多个 block。行数少于核数或单行很长时，其余核会空闲。

代价模型的常数是在本机对当前这版 kernel 实测得到的（见 RESULTS.md 第 3.3 节），更换硬件或改动流水后需要重新标定。

## 3 核内切分策略

### 3.1 基本块的选择

| 项目 | 取值 | 说明 |
| :--- | :--- | :--- |
| cube tile | 128 个 KV 行 | `TILE_K = 128`；行数不足时走 `vn <= 16 / 32 / 64` 分支 |
| matmul 的 M | 64 | 一个 token 的全部 head 放在一个 Q tile 里（`HEAD_GROUP = 64`） |
| QK^T 的 K | 512，分 4 次 128 | 每次 `pl.move` 一个 `[64,128]` 的 Q 块和一个 `[128,128]` 的 K^T 块 |
| P·V 的 N | 512，分 4 次 128 | K 等于 tile 的行数 |
| 反量化粒度 | 16 行 | 每个 vector 核每个 tile 处理 4 组，两个 vector 核合起来填满 128 行 |

每行的两个 vector 核各负责 32 个 head：S 与 O 从 L0C 搬到 UB 时用 `DualModeSplitM` 按 M 维拆给两个 vector 核。

### 3.2 核内 Buffer 划分

| 存储层 | 缓冲 | 大小 | 槽数 |
| :--- | :--- | :--- | :--- |
| vector 核 UB | `ub_res0..3` 累加器 | 4 × 16 KB | 各 1 |
| | `ub_s0/1` 分数 S | 2 × 16 KB | 2 |
| | `ub_o0..3` P·V 输出 | 4 × 16 KB | 各 1 |
| | `ub_raw0/1` 原始 KV 记录 | 2 × 9.7 KB | 2 |
| | `ub_knz0/1` 反量化结果 | 2 × 16 KB | 2 |
| | `ub_pnz` softmax 输出 P | 8 KB | 1 |
| cube 核 L1 | `l1q` Q | 64 KB | 1 |
| | `l1k0/1/2` 反量化后的 K/V | 3 × 128 KB | 3 |
| | `l1p0/1` P | 2 × 16 KB | 2 |
| cube 核 L0C | `l0c_s0/1` | 2 × 32 KB | 2 |
| | `l0c_o0..3` | 4 × 32 KB | 各 1 |

UB 峰值约 244 KB（上限 248 KB），L1 共 491.5 KB（上限 512 KB），L0C 共 192 KB（上限 256 KB）。地址与 mutex 编号
见 kernel 文件开头的常量区注释。因为 UB 和 L0C 都已接近满载，O 通路目前只能单缓冲。

## 4 接口选择

| 数据流 | 接口 | 执行部件 |
| :--- | :--- | :--- |
| Q：GM → L1 | `pl.load(l1q, q, ...)`，每行一次 | MTE2 |
| 原始 KV：GM → UB | `pl.load(ub_raw, ...)`，每次 16 行 × 608 B | MTE2 |
| 反量化 | `dequant_dsv4_qm1_vf`：FP8 → FP32 → BF16，再乘 BF16 scale | Vector |
| K/V、P：UB → L1 | `pl.insert(l1k, ub_knz, ...)`、`pl.insert(l1p, ub_pnz, ...)` | MTE3 |
| Q、K^T、P、V：L1 → L0A/L0B | `pl.move(l0a, l1q, ...)` 等 | MTE1（`LOAD_L1_TO_L0A/B`） |
| QK^T | `pl.matmul` 加 3 次 `pl.matmul_acc` | Cube |
| P·V | 4 次 `pl.matmul(..., phase=Final)` | Cube |
| S、O：L0C → UB | `pl.move(ub_s, l0c_s, acc_to_vec_mode=DualModeSplitM)` | Fixpipe |
| softmax、累加 | `softmax_vf`、`accum_vf` 等 `@pl.vector_function` | Vector |
| O、LSE：UB → GM | `pl.store(out, ...)`、`pl.store(lse, ...)`，每行一次 | MTE3 |

反量化后的 K/V 直接从 vector 核的 UB 写进 cube 核的 L1，不经过 GM。V 与 K 共用同一块 L1 tile。

## 5 流水设计

### 5.1 cube 侧先 QK 后 PV

cube 段每次循环先处理 `s1 = clk - 1` 的 QK^T，再处理 `s2 = clk - 2` 的 P·V。QK^T 只依赖已反量化的 K，P·V 则要等
vector 核算出 P。把 P·V 放在后面，等 P 的时间就被 QK^T 的工作盖住。反过来先做 P·V 时，cube 每次循环一开始就要停下来等 P。

### 5.2 vector 侧反量化领先两个 tile

vector 段每次循环的顺序是：反量化 `clk`、累加 `clk - 3`、softmax `clk - 1`。反量化放在最前，使 cube 在第 `clk + 1` 次
循环用到 K 时，反量化已经领先了约两次循环。累加从 `clk - 2` 推迟到 `clk - 3` 并放在 softmax 之前，是因为累加要等 cube 的 O，
如果它排在前面，会连带推迟后面的 softmax。推迟后必须放在 softmax 之前，否则 softmax 会覆盖 `clk - 3` 还要用的 alpha 缓冲。

### 5.3 跨核事件

| 事件号 | 生产者 | 消费者 | 含义 |
| :--- | :--- | :--- | :--- |
| 0 / 1 / 2 | vector（MTE3） | cube（MTE1） | K 槽已写入 |
| 3 / 4 / 5 | cube（MTE1） | vector（MTE3） | K 槽已用完 |
| 6 / 7 | cube（FIX） | vector（V） | S 已写入 UB |
| 8 / 9 | vector（MTE3） | cube（MTE1） | P 已写入 L1 |
| 11 | cube（FIX） | vector（V） | O 已写入 UB |
| 12 | vector（V） | cube（FIX） | `ub_o` 已读完 |
| 13 / 14 | vector（V） | cube（FIX） | S 槽已读完 |

K 用 3 个槽，因为一个 tile 的 K 从 QK^T 到 P·V 要占用两次循环。其余 tile 级缓冲的同步由 `auto_mutex=True` 按依赖生成。

### 5.4 与 AscendC 实现的差异

同为 1:2 MIX、128 行 tile、M=64、K=512 的切分，两者的矩阵乘工作量相同。主要差异有两处：

- 反量化后的 K/V：本实现用 `pl.insert` 直接写 L1；AscendC 实现先写到 GM 上的 workspace，再由 cube 核用 MTE2 读入 L1。
- 流水深度：AscendC 的 L0C 是 2 深的环形缓冲，KV 的 workspace 和 L1 各有 3 个槽；本实现的 O 通路是单缓冲。

## 6 已知限制

- **每行约 2.8 µs 的延迟下限**：一个只有 1 个 token 的行也要约 2.8 µs，与 64 行的 tile 相当。窗口只有一两个 tile 的
  prefill 行，大部分时间花在这个下限上，而不是矩阵乘。
- **只按整行分配**：没有把一行的 KV 范围拆到多个核再归约的机制。
- **代价模型的常数与机器和 kernel 版本绑定**：改动流水后需要重新标定，否则 block 间的负载会偏离均衡。
