---
name: pypto-pro-mc2-op
description: 通算融合（MC2）算子族的生成与优化：先从算子语义推导编排形态（预取型 / 后置型 / 交错型），再落到窗口、通道、信号槽与 MIX kernel，最后按 roofline 与逐项 A/B 验证。触发语义包括“通算融合”“MC2”“AllGather+MatMul”“AGMM”“ReduceScatter+MatMul”“RS+MM”“AllReduce+MatMul”“AlltoAll+MatMul”“通信计算融合”“把通信藏进计算”“生成一个 MC2 算子”“为什么通信没重叠”“MTE2 打满”“通信和计算串行”“切分轴怎么选”“信号槽怎么开”“窗口要多大”。边界：先正确后性能；通用 Pro kernel 开发、检查与调优见 pypto-pro-kernel，本 skill 只补 MC2 特有的编排与约束。
---

# 通算融合（MC2）算子：生成与优化

## 0. 边界与前提

- **数值正确之前不谈性能**。正确的 kernel 慢可以优化；错误的 kernel 快只会掩盖错误。
- 本 skill 覆盖一条完整链路：**算子语义 → 依赖图 → 编排 → 切分 → 窗口/信号 → MIX kernel → 验证闸门 → roofline → 优化 → 文档**。
- 面向 MC2 算子族，不是某一个算子。算子名只作实例，编排按语义推导，不按名字套模板。
- 不在范围：通用 kernel 开发与调优（`pypto-pro-kernel`）；纯 API 查询（官方文档与 `dir(pypto_pro.language.distribute)`）。
- API 以**目标安装版本**为准。
- 平台参数（带宽 `BW`、算力 `P`、片上容量、核数）一律按目标安装版本的标定值代入，不在知识卡里固化某一平台的规格。

## 1. 一页流程

| 步 | 产出 | 闸门 |
| :--- | :--- | :--- |
| 1. 语义 | 九项事实 + 推导出的编排形态 | 能画出时间线 |
| 2. 切分 | tile 几何、核分工、每 peer 通道数、轮次公式 | 每个等待能说出“谁 set、几次、谁 wait” |
| 3. Host | 窗口、data/aux/signals 布局、契约校验 | 参与 rank 集合建窗并验证复用 |
| 4. Kernel | 一个 MIX kernel：AIV 控通信、AIC 算 | 小形状单卡 / 2 卡先跑通 |
| 5. 正确性 | 独立 golden、2 卡、4 卡、重复调用 | 逐元素容差 + **非零检查** |
| 6. 屋顶 | 计算 / 取数 / HBM / 通信 四本账 | 知道理论上限与当前 bound |
| 7. Profiler | MTE2 / MAC / MTE1 / FIX 占用 | bound 落到具体 pipe，不靠猜 |
| 8. 优化 | 每次只改一个变量，独立 A/B | 有数字，有负结果记录 |
| 9. 文档 | README / DESIGN / RESULTS | 验证结果 vs 理论、bound、负结果齐 |

## 2. 先推导编排，再写代码

从算子描述里先抽九项事实（计算、跨 rank 操作数、生产者/消费者、完成条件、独立工作单元、输出归属、归约语义、布局/量化、拓扑约束），由事实推导编排形态：

| 形态 | 典型语义 | 关键路径 | 放行对象 |
| :--- | :--- | :--- | :--- |
| 预取型 | 计算前需要别的 rank 的激活/权重/token | 传输 → 计算 | 数据到达 |
| 后置型 | 计算产生部分和，需要跨 rank 归约 | 计算 → 归约 | 归约完成 / 缓冲释放 |
| 交错型 | dispatch/combine 夹本地专家计算 | 传输 ↔ 计算 ↔ 逐块 | dispatch/combine 完成 |

AllGather + MatMul 是预取型，MatMul + ReduceScatter 或 MatMul + AllReduce 是后置型，分块 dispatch、专家计算与 combine 可构成交错型。按实际数据依赖分类，核对权重归属、输出分段、scale 路径和整除约束。

记录通信对象与槽位、输出归属、核分工、窗口拓扑与 Jetty 所有权、重叠单位和 host 侧约束。同一执行者向同一 peer 发多段时复用一个 Channel，具体规则见 [通道契约](references/communication.md#channel-ownership)。

详见 [references/index.md](references/index.md)（Reference 总目录与阅读顺序）。

## 3. 实现与正确性

读取[通信机制](references/communication.md)和[融合编排](references/fusion.md)，用该执行路径所需的[计算、算子结构或 MoE 专题](references/index.md)补齐合同。按[开发与验收](references/development-guide.md)核对环境、输出与缓冲复用。

## 4. 性能

通过正确性验收后，按[性能采集与决策](references/profiling-and-tuning.md)定位瓶颈，再开展对应主题的单变量对照。

## 5. 交付物

README（怎么跑）、DESIGN（九项事实与编排推导）、RESULTS（验证结果表 + bound + **负结果**）。负结果必须写：它决定下一个优化方向，不写就会被重复尝试。

## 6. 知识入口

按[主题导航](references/index.md)查机制和验收。通用优化策略可从 [pypto-pro-kernel 有效卡片](../pypto-pro-kernel/references/knowledge-cards/index.md#active-items)检索。MC2 策略的实验设计见[草稿索引](../pypto-pro-kernel/references/knowledge-cards/index.md#draft-items)，待逐卡验收。
