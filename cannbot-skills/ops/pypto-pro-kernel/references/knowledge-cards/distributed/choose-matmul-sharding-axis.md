---
type: "PyPTO Performance Optimization Card"
title: "切分轴选型：M/N/K 三轴与 B 侧布局"
description: "集合+matmul 融合时切错轴、或 B 侧既按 N 切又要求全量导致内存与通信互相打架时，把“随手按某一轴切”改成“按输出分布需求选 M/N/K，并按实际输入输出归属决定 B 的持有方式”。"
status: "draft"
tags: ["pypto-pro", "communication", "distributed", "sharding", "matmul", "layout"]
item_id: "choose-matmul-sharding-axis"
bound_hint: "MAC、MTE2、MTE3、FIX"
applicability: "把集合通信与 matmul 融合在一个 kernel 内，需要确定 A/B 的分布、输出分布以及通信 tile 尺寸。"
target_api_gate: "依赖远端视图分段收发、Cube Left/Right/Acc 矩阵乘和 Cube/AIV 跨核信号；偏移按实际通信 dtype 的字节数计算。"
---

# 切分轴与操作数分布

## 何时用

矩阵乘与通信结合时，先明确每个 rank 拥有什么输入、最终需要分片输出还是完整输出，再选切分轴。

| 轴 | 本地输入 | 本地产物 | 何时需要通信 |
| --- | --- | --- | --- |
| M | A 的行块、全量 B | C 的行块 | 需要完整 C 时聚合行块，或先聚合 A 再计算完整 C |
| N | 全量 A、B 的列块 | C 的列块 | 需要完整 C 时拼接列块 |
| K | A 的列块、B 对应行块 | C 的部分和 | 需要跨来源求和，按输出目标选择 AR/RS 等协议 |

M/N 切分本身不意味着必须做 AllGather，K 切分本身也不意味着必须做 AllToAll。
PUT/GET 是搬运方向，不能仅由 M/N/K 轴名称决定。

### B 侧布局

先按各 rank 的计算任务确定 B 的持有方式：

| 计算任务 | 每 rank 所需 B | 本地产物 |
| --- | --- | --- |
| M 轴，计算全部 N 列 | 全量 `B[K × N]` | 本地 A 行对应的 C 行，或者在聚合 A 后计算完整 C |
| N 轴，计算本地 N 列 | `B_i[K × N_local]` | C 的本地列块 |
| K 轴，计算本地 K 段 | `B_i[K_local × N]` | 待归约的 C 部分和 |

B 的搬运由起始布局和消费位置决定，PUT/GET 决定由哪一端发起搬运。K 分片也可以将各来源的部分和
用 `PUT + AtomicAdd` 写入预置初值的归约输出槽，适用条件见[归约契约](../../../../pypto-pro-mc2-op/references/communication.md)。

注意区分两个“切分轴”：rank 级切分轴（按输出归属选 N 或 K，决定**交换哪部分字节**）与 `CommTilingData.splitAxis*`（沿本地 **M** 递进，决定**多少块、多少核**）。填 tiling 时混用这两个概念是常见错误。

## 原理

本次 M 轴脚本先聚合 A 的行块，再在每个 rank 的 Cube 上计算完整 C。
K 轴脚本由各 rank 的 Cube 计算部分和，落到 FP32 staging；AIV 交换 FP32 部分和后归约。
矩阵乘统一使用 Mat → Left/Right → Acc 路径，不在 Vec tile 上调用 `matmul`。

## 怎么改（before / after）

before：把 UB tile 当作矩阵乘输出，或者用 BF16 槽步长存 FP32 部分和。

after 结构示意源自外部历史样例 `comm12_split_axis.py`，完整实现与收益证据待按当前版本验收。原片段使用 `auto_mutex=True`、混合核、单 block 和多 rank 窗口。
`PART_SLOT = BM * BN * 4` 为 FP32 部分和的字节步长。注册区 `data` 的原始类型为 `DT_UINT8`，所以对该基址的 `addptr` 可以直接使用字节步长。窗口视图与完成条件见 [MC2 通信契约](../../../../pypto-pro-mc2-op/references/communication.md#window-layout)。
`BN` 是输出 tile 的列宽：K 切分交换的是 `C` 的部分和 `[BM, BN]`，不是 `[BM, K]`；仅当 `BN == K` 时两者数值相同。

M 轴：AIV 完成行块交换和全 rank 屏障后，两侧 AIV 发信号，Cube 等待后读取本地聚合区并计算。
代码等级：嵌入片段（设备内发布信号；此前的 `pld.barrier(win)` 不能省略）。

```python
pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=7, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
```

Cube 侧等待位置与后续真实矩阵乘见脚本 `m_axis_kernel`；等待管线为 MTE2，因为下一步从 GM 加载聚合输入。

K 轴：Cube 已把 FP32 部分和写到本地 `stage`，并用 FIX 发出跨核信号。
`part/tmp/acc` 为 FP32 Vec TileGroup；只有 subblock 0 发数据和归约，所有 AIV 均执行 rank 屏障。
代码等级：嵌入片段（AIV 接收 Cube 结果并交换部分和）。Vector tile 声明与本核同步省略。启用并核对每个 tile 的依赖，手写路径须建立 MTE2→MTE3 的发送依赖、MTE2→V 的归约依赖，以及 V→MTE2 的临时槽复用和 V→MTE3 的结果发布依赖。

```python
pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=7, sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)
if pl.get_subblock_idx() == 0:
    pl.load(part, stage, [0, 0])
    for r in pl.range(nr):
        dst = pl.make_tensor(pl.addptr(pld.remote_ptr(win, data, r), me * PART_SLOT), [BM, BN], dtype=pl.DT_FP32)
        pl.store(dst, part, [0, 0])
pld.barrier(win)
if pl.get_subblock_idx() == 0:
    mine = pld.remote_ptr(win, data, me)
    pl.load(acc, pl.make_tensor(mine, [BM, BN], dtype=pl.DT_FP32), [0, 0])
    for r in pl.range(1, nr):
        pl.load(tmp, pl.make_tensor(pl.addptr(mine, r * PART_SLOT), [BM, BN], dtype=pl.DT_FP32), [0, 0])
        pl.add(acc, acc, tmp)
    pl.store(out, acc, [0, 0])
```

## 通用模型（公式预估）

符号定义（与装置、实现无关）：

| 符号 | 含义 |
| --- | --- |
| `M`、`N`、`K` | 全局矩阵乘维度（A 为 `M×K`，B 为 `K×N`，C 为 `M×N`） |
| `S` | 参与集合通信的 rank 数（`rankSize`） |
| `e` | 示例中 A/B 的输入 dtype 字节数 |
| `e_C` | 拼接 C 时实际传输的 dtype 字节数 |
| `e_acc` | 部分和 dtype 字节数（FP32 累加时为 4） |
| `BW` | 端到端有效搬运带宽（网络/窗口），B/s |
| `BW_gm` | 片外↔片上有效读写带宽，B/s |
| `P` | Cube 有效算力（MAC 吞吐，flops/s） |
| `N_core` | 参与计算的核数 |

基本式：通信按字节计时、计算按 flops 计时，按实际依赖关系决定重叠率：

```text
T_comm = bytes / BW，T_comp = flops / P
T ≈ T_comm + T_comp − α·min(T_comm, T_comp) + T_fix，α∈[0,1]
```

本卡展示的 M 路径先聚合完整 A、屏障后才计算，K 路径先产出部分和再交换，
整段阶段存在依赖，取 `α=0`。只有另行实现分块流水、证明存在独立工作与资源并行时，
才能取 `α>0`；`α=1` 的 `max` 是完全重叠模型，不代表上述示例已实现重叠。

`T_fix` 为屏障、跨核信号与尾部收口等固定项。以下按每 rank 的单向远端 payload 计，
对称路径任选发送或接收一侧计量，排除本地槽和回环。三轴各自的通信与计算项：

```text
T_M,comm = ((S−1)/S) · M · K · e / BW，T_M,comp = 2 · M · N · K / P
T_N,comm = (B_redistribution_bytes + C_gather_bytes) / BW，T_N,comp = 2 · M · (N/S) · K / P
T_K,comm = (S−1) · M · N · e_acc / BW，T_K,comp = 2 · M · N · (K/S) / P
T_axis ≈ T_axis,comm + T_axis,comp − α_axis·min(T_axis,comm, T_axis,comp) + T_fix,axis
```

- M 轴：每 rank 先聚合全部 A 行、再计算**完整 C**，`flops = 2 · M · N · K`；
  `bytes = ((S−1)/S) · M · K · e`（A 行块聚合）。
- N 轴：每 rank 已有全量 A 与本地 B 列块时，`B_redistribution_bytes = 0`。输出保留本地 C 列块时，
  `C_gather_bytes = 0`；每 rank 都需要完整 C 且列块等宽时，`C_gather_bytes = ((S−1)/S) · M · N · e_C`。
  若 B 从其他布局开始，先写明原始所有权及目标列块，再按实际重分发协议另计远端字节。
  例如 B 按 K 行均分、需转成 N 列均分时，每 rank 向其余 `S−1` 个 rank 各发一个
  `[K/S, N/S]` 子块，远端发送量为 `(S−1) · (K/S) · (N/S) · e`。
  若 B 重分发与 C 拼接的有效带宽不同，按各阶段的带宽分别计时。
- K 轴：每 rank 计算部分和 `flops = 2 · M · N · (K/S)`；示例向每个 peer 发送**整份** `[M, N]` 部分和，
  远端出向 `bytes = (S−1) · M · N · e_acc`。采用环形 ReduceScatter 时，每 rank 发送 `S−1` 个
  大小为 `M · N · e_acc / S` 的分片。若再做环形 AllGather 恢复完整 C，则用该阶段实际 dtype
  按 `((S−1)/S) · M · N · e_C` 计费。

轴选型判据——通信强度比：

```text
R_axis = T_axis,comm / T_axis,comp
```

- `R_axis > 1`：通信项较大；只有完全重叠时主体才可近似为通信项。
- `R_axis < 1`：计算项较大；只有完全重叠时，未超过计算项的通信变化才可被隐藏。
- 串行路径两项相加，不能因某项较小就将其删除。部分重叠按各轴 `α_axis` 计算。
- `R_axis ≈ 1`：两项同量级，重叠率、容量、尾块与 tiling 余数都可能翻转排序，必须逐形状代入。

**换轴代价必须比较两条完整路径的耗时**。`max` 不是线性运算，
`max(Δbytes/BW, Δflops/P)` 不等于 `max(bytes_B/BW, flops_B/P) − max(bytes_A/BW, flops_A/P)`：

```text
T_A = bytes_A/BW + flops_A/P − α_A·min(bytes_A/BW, flops_A/P) + T_fix_A
T_B = bytes_B/BW + flops_B/P − α_B·min(bytes_B/BW, flops_B/P) + T_fix_B
ΔT(A→B) = T_B − T_A
```

先固定输入初始布局和输出目标，分别代入两轴完整的 `bytes` 与 `flops`（含实际输入重分发、输出拼接或归约），
再计入各自的 `T_fix` 和额外 GM 访问。只有调度确实覆盖了新增阶段的耗时，新增字节或 flops 才能被隐藏。

两轴字节近似相同并不能确定耗时差的原因：还需比较 flops、重叠率、有效吞吐与固定项。
中间面板容量、尾块与 tiling 余数是需要单独验证的候选因素，不能仅由字节相近判定容量台阶。

**片上容量与额外 GM 流量**。先按 [计算容量预算](../../../../pypto-pro-mc2-op/references/compute.md#memory-budget)
为每条候选路径分别核算 `Mat`、`Left`、`Right`、`Acc` 和 `Vec`。每个空间按实际 tile 的物理布局、
dtype、对齐和同时占用的槽数求峰值，再与目标架构该空间的容量比较。手工排址还要核对各空间的地址上界。
例如一个 FP32 Acc 槽的逻辑大小是 `M_b · N_b · 4`，两槽同时分配时按两份物理大小计入 Acc。

查不到有效上限时记为 `CapacityUnknown`，用目标声明校验或探针补证据。某个空间超限时，重新选 tile、
缓冲深度或实现。如果选定实现确实新增 GM 暂存，按该实现多出的写入和回读分别计费。相同有效带宽且串行时，
`T_extra_gm = (extra_write_bytes + extra_read_bytes) / BW_gm`。例如仅新增一次部分和写出与回读，
就按该部分和的实际 dtype、shape 和次数计费。若缩小 tile 或减少槽后无需新增 GM 搬运，则此项为零。
已有的 GM 访问随原路径计时，已包含在有效吞吐中的访问按同一口径避免重复计费。

**多核 tiling（相关层，本卡不主张收益）**：块均匀铺到 `N_core` 个核上，每核承担
`U_k = ceil(tiles_k / N_core)` 块，时延由最长链决定：

```text
T_tiles ≈ max_k U_k · t_tile     判据：选择使 max_k U_k 最小的 tiling
```

块数多于核数本身不产生收益；杠杆是**不让某个核的链变长**（`t_tile` 与每核步数）。
核覆盖率判据 `ceil(hs/baseM) · nBlockCnt ≥ utilThreshold · N_core` 只在确实缩短最长链时才有效，
否则它衡量的是块数与核数之比，而不是关键路径。

适用假设：`S` 整除 `M`/`N`/`K`。非整除时用实际各 rank 的分片和传输次数重算；`BW`/`BW_gm`/`P` 取有效值
（已含协议与流水损失）；按单向带宽计，不建模对称拥塞。

## 正确性与限制

- 验证判据为 `maxdiff ≤ thr`，`thr` 由预期输出量级推导。但**只比对 `maxdiff` 会漏判**：
  输入按 `1/√K` 缩放时预期幅值 `max|exp| ∝ 1/√K`，`K` 足够大时 `max|exp|` 会落到 `thr` 之下，
  全零输出同样“通过”。故“已验证”必须同时满足非零检查 `max|got| ≥ 0.5 · max|exp|`。
- 本卡公式假设整除且全 rank 参与；非整除尾块、部分 rank 参与、以及大 `S` 下的 N/K 轴配平
  都要单独代入，不能把固定小形状的结论外推到这些场景。
- 改 dtype 时必须同步修改按字节计的槽步长（`PART_SLOT` 一类）；槽宽跟随输出列宽 `BN`，不要沿用 K。
- 改 `S` 时按各 rank 实际持有的输入、输出和槽位重算窗口容量与索引范围；全量复制的张量每 rank 字节数固定，总副本字节数随 `S` 增加。
- 确定性要求取决于归约协议和顺序；原子方案的适用条件见[归约契约](../../../../pypto-pro-mc2-op/references/communication.md)。

## 参考资料

- 语法引用：`pld.remote_ptr`、`pl.store/load`、`pl.matmul`、`pl.system.set_cross_core/wait_cross_core`、`pld.barrier`。
