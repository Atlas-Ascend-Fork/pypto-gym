---
type: "PyPTO Performance Optimization Card"
title: "MC2 性能抖动诊断：时间 / 空间两维、CV 分级与误判边界"
description: "用按轮对齐的逐 rank 样本和 AB/BA 配对，区分慢卡、时间抖动和真实收益。"
status: "draft"
tags: ["pypto-pro", "communication", "diagnostics", "jitter", "profiling"]
item_id: "diagnose-performance-jitter"
bound_hint: "PIPELINE、SCALAR、MTE2"
applicability: "MC2 通算融合算子需要判定性能结论是否成立：同一实现多次执行之间（时间维度）或同轮不同 rank / 不同核之间（空间维度）的离散已接近或超过待比较的方案差。"
target_api_gate: "需要可对齐到 rank、轮次和候选的 msprof 设备任务记录。"
---

# 性能抖动诊断

## 适用条件

同一实现的重复执行波动接近方案差，或少数 rank 在同轮持续偏慢。先按[采集规程](../../../../pypto-pro-mc2-op/references/profiling-and-tuning.md)固定缓存、预热、设备、版本和计时窗口。

## 对齐样本与定位

- 同一设备跨轮衡量时间波动。同轮跨设备衡量负载不均。优先用显式执行轮次对齐，确认各 rank 完整同序后才可用采集顺序推导轮次。
- 对均值大于零的指标计算 CV=标准差/均值，同时报告分位数和峰值。AscendC 使用过 2%、5% 分档，当前判断基于本批次噪声和预期收益。
- 预先规定预热及异常样本规则，保留包含首轮和仅稳态两份统计。源侧以首次耗时大于后续均值 3 倍标记待排查首轮，本目标未校准该判据。
- 同一输入和设备组交错跑基线、候选，例如 AB/BA，按轮比较组时间和配对差。收益接近噪声时增加配对样本，保留双峰并检查不同运行条件。
- 持续慢的 rank 核对映射、负载、等待、频率和共享资源。区分整次 kernel 的 pipe 忙时占比与活跃窗口内的占比。等待归因见[隔离采集](../../../../pypto-pro-mc2-op/references/profiling-and-tuning.md)。

## 验收

保留按 rank 和轮次标识的原始采样、组时长、配对差值、样本规则及离群原因。本轮未测该策略的目标环境对照结果。

源出处为 AscendC MC2 抖动诊断和 profiling 指南。
