---
type: "PyPTO Performance Optimization Card"
title: "通信分核与并行度：job 网格、每核工作量与用核平衡"
description: "用实际发起成本、每核工作量和共享带宽选择通信并行度。"
status: "draft"
tags: ["pypto-pro", "communication", "partition", "parallelism", "block", "multicore"]
item_id: "partition-communication-work"
bound_hint: "MTE3、PIPELINE、SCALAR"
applicability: "kernel 内通信段的工作项可拆成 (对端 rank, 分片/段) 两维的独立 job，且 job 之间没有跨 job 的严格次序依赖，同步与计数可按 job 数或核数配对。"
target_api_gate: "需要目标运行时的 block/subblock 索引和可独立分配的工作。"
---

# 通信分核

## 适用条件

描述符发起或本地搬运成为串行瓶颈，独立工作可以分给多个 AIV。链路带宽是共享的。

## 实验方案

按[工作所有权](../../../../pypto-pro-mc2-op/references/fusion.md#work-ownership)生成 job 表。固定消息量、peer、提交策略和发布计数，比较原执行者数与几档运行时可用核数。等待和回搬需共用区间时选连续段，有长短混合且独立的任务可试网格步进。

在 job 成本近似时，用最慢核的 job 数乘单 job 成本估计发起端关键路径，同时计算总传输字节除以实测共享带宽的下界。链路饱和后再加发射者可能只增加争用。若 peer 内仍有串行分片，再单独改变分片粒度。

## 验收

比较全 rank 设备时间、尾核 job 数、实际提交次数、链路吞吐和回搬连续性。job 少于核数、工作量不能整除及单 peer 偏热时，都要逐槽证明覆盖与无重复。本轮未测分核收益。

源出处为 AscendC 分核与 MoE 阶段划分。
