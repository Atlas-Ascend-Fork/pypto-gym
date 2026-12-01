# 通算融合架构

MC2 在同一个算子内安排通信和计算。AIV 承担通信与向量工作，AIC 承担 Cube 计算。设计从生产者和消费者出发，先理清工作和依赖，再选公共原语和切分。

## 数据流形态

| 依赖 | 示例 | 要先确定的条件 |
|---|---|---|
| 取得数据后计算 | AllGather + MatMul | 哪些本地块能先算，哪份远端数据放行下一 tile |
| 计算后传输或归约 | MatMul + ReduceScatter | 部分和的归约方式及每段输出归属 |
| 通信与计算交错 | MoE Dispatch + 专家计算 + Combine | token 到达、输出回传和缓冲释放的边界 |

示例描述常见形态。同名算子的输入归属、量化布局和输出合同变化时，重新画依赖图。对先通信与先计算的具体依赖，查看[融合编排](fusion.md)。对端由谁主动搬运按[通信依赖图](communication.md#synchronization)选择。

## AscendC 结构如何落到 PyPTO-Pro

AscendC APACE 将资源、block 实现和 kernel 编排分层。PyPTO-Pro 把 Host 注册与启动、设备 tile 操作和算子编排表达为显式接口。APACE 的组合模式可移植为有 Cube 和 Vector 段的 kernel。源侧 GemmUniversal/CommPolicy 类的委托入口没有直接等价物，调用方在实际消费点建立依赖。

| 设计项 | 唯一维护位置 |
|---|---|
| 窗口、阶段发布及同步范围 | [通信机制](communication.md) |
| Tile 存储、矩阵乘、phase 与转换 | [计算机制](compute.md) |
| Host 和 kernel 的参数边界、切分尾块与变体 | [算子结构](operator-anatomy.md) |
| 工作分配、核间交接与集合编排 | [融合编排](fusion.md) |
| 路由、状态和回传布局 | [MoE Dispatch/Combine](moe-dispatch-combine.md) |
| 开发、验证、性能分析 | [开发与验收](development-guide.md)、[性能采集](profiling-and-tuning.md) |

Ascend C 来源见 [APACE 原理文档](https://gitcode.com/cann/cannbot-skills/tree/master/ops/ascendc-mc2-best-practice/references/foundations/apace/fundamentals)。目标通信接口和已验证样例见通信机制。
