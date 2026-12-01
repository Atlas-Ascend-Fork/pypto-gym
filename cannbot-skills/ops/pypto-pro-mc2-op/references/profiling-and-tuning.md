# PyPTO-Pro 通算性能采集与配平

> 量化一律标「公式预估」；实测值以当次 `op_summary_*.csv` 为准，不跨 shape / dtype / rank 数外推。
> API 依据为 PyPTO 的 language 和 runtime 接口。Ascend C 性能经验见 [MC2 参考资料](https://gitcode.com/cann/cannbot-skills/tree/master/ops/ascendc-mc2-best-practice/references)。历史样例用于解释方法，目标策略收益须按实际环境测量。

## 1. 性能指标口径

| 指标 | 公式 | 读法 |
|:---|:---|:---|
| 掩盖率 | `(T_serial − T_fused) / min(T_compute, T_comm)` | 在理想串行可加、无其他改动假设下上限1；超出时检查口径和其他收益 |
| 加速比 | `T_serial / T_fused` | 与掩盖率不同源，不可互换 |

`T_serial` = 融合前（M 不切分、`preload=0`）总耗时；`T_compute` / `T_comm` = 同一串行基线下只留计算 / 只留通信测得（见第 4 节）。

掩盖率估计通信与计算的重叠。同一 shape、dtype 和 rank 数下，三项耗时统一用 msprof 的 `Task Duration (us)`。异步 kernel 调用外包一层 `time.time()` 只能观察 host 提交开销，可能让掩盖率越界。分母用 `min`，`T_serial` 用真实串行基线。

## 2. 缓存状态与测量合同

冷缓存或热缓存必须与目标工作负载和比较合同一致。若研究冷缓存通信/计算成本，可在主kernel前用独立扫描排除前轮驻留；扫描缓冲大小按实际硬件L2与实测驱逐效果选择。源侧256MB、2×L2或固定轮数仅是源经验，不能作为PyPTO通用规格。

本迁移尚无已验收的L2驱逐kernel，不能把伪代码称为可执行实现。warm-up用于排除编译、首次启动和爬频，与是否采用冷缓存是不同问题；不能一律禁止warm-up或把较高L2命中率判为无效。比较两臂必须固定缓存政策、预热、同步、采样与过滤规则，并分别报告编译/设备/端到端时间。

## 3. 采集命令与数据提取

```bash
msprof --ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization \
       --task-time=on --output="${PROJ}/docs/perf/round_001" \
       --application="python3 ${PROJ}/run_mc2.py 2048 8192 4 perf"
```

使用 task 粒度记录 kernel。按隔离测量需要打开 PipeUtilization，预热与缓存条件按第 2 节固定。

采集时按受测实现的 [stream 与 block 配置](operator-anatomy.md#launch-configuration)启动。采集前用 `pld.dump_topology(group, layer=-1)` 核对 rank 与设备的映射，并核对全部 rank 的设备任务是否进入同一采样轮。

```python
# rank_durations 为已用相同轮次 ID 对齐的逐 rank 稳态设备时间。
assert len(rank_durations) == expected_ranks
assert all(len(samples) == expected_rounds for samples in rank_durations)
round_max = [max(times) for times in zip(*rank_durations)]
mean_round_time = sum(round_max) / expected_rounds
```

按预先固定的采样窗口核对每个 rank 的有效轮数。先在同一个执行轮次取参与 rank 的最大耗时，再汇总各轮。保留各 rank 原始样本，便于定位慢卡与首轮开销。

## 4. 分离通信、计算与等待

用同一形状、dtype、rank 与部署条件跑三条路径，分别采集完整融合、只有计算及只有通信。按需保留原有数据布局、任务并行度和等价工作量，记下哪些依赖或搬运已经为了隔离而移除。给变体可区分的 kernel 名称，保存源码、特化参数与生成物标识，采集时按名称分组。不同实现上的实际耗时由结果确认。

同形状族内，可用每行通信耗时 α 和每行计算耗时 β 比较两段的量级。只有斜率近似线性且指标可归因时，才用它们为候选排优先级。具体的长短块和搜索策略见 [流水尾块配平](../../pypto-pro-kernel/references/knowledge-cards/distributed/balance-pipeline-tail-blocks.md)。

AIC 的 MTE2 时间可能包含跨核等待。比较融合臂和纯计算臂的 MTE2 指标，再用 trace 确认差异来自等待还是搬运。源侧以占比差超过 10 个百分点或纯计算与融合占比之比低于 0.8 作为排查线索，阈值需在当前设备上校准。

## 5. 膨胀分析

**是什么**：切分付两份钱——计算侧「流水断流 / 用核不满 / 核利用率低」，通信侧「每轮头开销 / 单次带宽下降」。**为什么只压一侧**：被掩盖方的膨胀影响小，故计算 bound 压计算膨胀（保每核链长、接受通信变碎），通信 bound 保单次字节（接受计算变碎），完美平衡才两侧同压。

**PyPTO 怎么写**：`pl.get_block_num()` 与实际参与 block 数之差看用核不满；「每核步数 × 每步字节」看链长；`pl.pipeline` 每 stage 的填充 / 排空看断流，且**只能同源两臂、只差一个维度**归因。**后果**：同时改块数与单次字节则测到两类膨胀之和、无法归因；把空转核当主因则力气放错——空转核净收益远小于「每核链长」（见 [矩阵乘切分轴](../../pypto-pro-kernel/references/knowledge-cards/distributed/choose-matmul-sharding-axis.md)）。**注意**：duty 与活跃窗口占用率是比值，不能相加。

## 6. 根据观察选择实验

下表链接的是待验收草稿，用于设计对照实验。策略收益需在目标工作负载上测量。

| 观察 | 先查哪种方案 |
|---|---|
| 方案差接近同一实现的波动，或少数 rank 拖慢整组 | [性能抖动诊断](../../pypto-pro-kernel/references/knowledge-cards/distributed/diagnose-performance-jitter.md) |
| 稳态重叠不足，发起与等待相邻 | [通算重叠](../../pypto-pro-kernel/references/knowledge-cards/distributed/overlap-communication-and-compute.md) |
| 稳态已重叠，首尾暴露时间仍高 | [流水尾块配平](../../pypto-pro-kernel/references/knowledge-cards/distributed/balance-pipeline-tail-blocks.md) |
| 发射串行、核负载不均或通信 job 重复 | [通信工作分核](../../pypto-pro-kernel/references/knowledge-cards/distributed/partition-communication-work.md) |
| 部分和的写回、读回和累加占用关键路径 | [L0C 部分和累加](../../pypto-pro-kernel/references/knowledge-cards/distributed/accumulate-partial-results-in-l0c.md) |
| 切分引入了额外流量或过多核内小循环 | [矩阵乘切分轴](../../pypto-pro-kernel/references/knowledge-cards/distributed/choose-matmul-sharding-axis.md) |
| 注册区限制了在途分片数或合并写长度 | [窗口容量预算](../../pypto-pro-kernel/references/knowledge-cards/distributed/budget-window-capacity.md) |
