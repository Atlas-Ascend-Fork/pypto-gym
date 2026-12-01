---
type: "PyPTO Performance Optimization Card"
title: "通算重叠：四段式通信与非阻塞提交、逐 tile 门控"
description: "比较整轮等待、批量发布和逐 tile 放行，找到可离开关键路径的等待。"
status: "draft"
tags: ["pypto-pro", "communication", "distributed", "overlap", "pipeline", "channel"]
item_id: "overlap-communication-and-compute"
bound_hint: "PIPELINE、MTE3"
applicability: "kernel 内既有计算段又有通信段，两者数据依赖只落在 tile/分片粒度上，可交错推进。"
target_api_gate: "核对目标版 Channel 和跨核事件的发布、完成与消费条件。"
---

# 通算重叠

## 适用条件

生产、消费可按分片交接，当前耗时中有整轮等待，提交与完成之间存在可安排的独立计算。

## 实验方案

保留串行或粗粒度基线。先试批量发布，再试按 tile 放行，每轮只改变一种粒度。记录提交、完成、消费与可复用事件。发起过碎时，比较连续合并、显式批量和逐条提交。只有消费者可在其余分片完成前推进，细门控才可能缩短关键路径。

完成、信号和缓冲释放使用[通信契约](../../../../pypto-pro-mc2-op/references/communication.md#channel-completion)和[核间交接](../../../../pypto-pro-mc2-op/references/fusion.md#fusion-handoff)。在途分片受容量限制时进入[窗口预算](budget-window-capacity.md)，稳态重叠已经成立时进入[尾块配平](balance-pipeline-tail-blocks.md)。

## 成本与验收

记录提交次数、提交固定成本、引擎执行、等待和首尾空跑。串行依赖相加，可并行区间按较长时间估界，已计入通信段的提交成本只算一次。Host 建链按实际复用次数摊销，单列首轮与稳态。

核对消费者换序、尾块和跨轮复用，精度通过后比较全 rank 设备时间。粗粒度方案已掩盖通信时，更细的发布可能只增加门铃、事件与在途区开销。基础通信探针未测该策略收益。

源出处为 AscendC APACE 通信四段式与融合编排。
