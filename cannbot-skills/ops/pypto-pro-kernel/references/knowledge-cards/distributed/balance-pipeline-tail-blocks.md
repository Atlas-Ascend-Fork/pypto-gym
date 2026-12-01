---
type: "PyPTO Performance Optimization Card"
title: "流水配平：长短块切分、短块位置与 R 值分档搜索"
description: "评估长短块位置、分块粒度和用核对通算流水首尾耗时的影响。"
status: "draft"
tags: ["pypto-pro", "communication", "pipeline", "tiling", "balance", "matmul"]
item_id: "balance-pipeline-tail-blocks"
bound_hint: "PIPELINE、MAC、MTE3"
applicability: "MC2 / 通算融合型 kernel 已沿 M 轴分块、通信与计算可交错推进，块数已铺满核、稳态段重叠已到位，剩余缺口只在首尾两段与零头分配。"
target_api_gate: "检查 TileType、有效区、实际 launch 核数与生成的流水事件。"
---

# 长短块配平

## 适用条件

计算和通信已经进入稳态重叠，首尾空跑仍占可观时间，切分轴和有效块长可以调整。若发起次数主导，先试[批量发布或逐块放行](overlap-communication-and-compute.md)。若任务未铺到可用核，先检查[通信分核](partition-communication-work.md)。

## 候选与估算

保留等分基线。对两种可执行顺序，可分别试短块在头或尾。下表是 AscendC 的候选顺序，最后按真实依赖和测量择优。

| 执行顺序 | 计算较慢 | 通信较慢 |
|---|---|---|
| 先通信后计算 | 先试尾部短块，检查本地前置计算能否盖住首块通信 | 先试尾部短块，保持通信链连续 |
| 先计算后通信 | 先试尾部短块，缩短最后一次通信 | 先试头部短块，尽早触发首次通信 |

用[隔离采集](../../../../pypto-pro-mc2-op/references/profiling-and-tuning.md)得到同形状族的每行通信成本 `α` 和每行计算成本 `β`。当 `β > 0` 时定义 `R = α / β`，`R` 接近 1 时优先测等分基线。任一阶段耗时低于测量分辨率时，直接比较逐块时间线。主导段已满核时可试较少等长块，未满时优先试能铺开独立任务的块长。源侧配平比例、核数、行对齐、剪枝值用作候选线索。

长块共 n 块，带一个尾块时满足 n×M_long + M_short=M。用实际每块耗时排时间线。最简单的两段串行引擎模型按块推进：

```text
finish_first[i] = finish_first[i-1] + duration_first[i]
finish_second[i] = max(finish_first[i], finish_second[i-1]) + duration_second[i]
```

初始完成时间为 0。实际存在回压、提交开销或争用时，把它们加入依赖图或直接从 trace 观察。同一个固定比例无法覆盖不同块序和不同瓶颈。

## 实施与验收

保留物理块号、地址和事件对应关系，仅改变发射顺序。若需减少短块的 MMAD 工作量，检查独立 TileType 能否生成更少的计算，并核算两组 tile 同时存活的 L1/L0/UB 容量。按目标对齐枚举候选，先剔除资源超限与依赖不成立的方案，再在预算内同等测量。对比组设备时间、首尾耗时、任务覆盖和数值，保留等分更快或容量抵消收益的反例。本轮未测策略收益。

源出处为 AscendC 流水配平与短块搜索指南。
