# MC2 知识导航

按当前问题加载所需主题。先确认算子的生产、消费和输出归属。比较开销时，从对应性能策略发起实验。

| 要解决的问题 | 阅读入口 |
|---|---|
| 判断算子的数据流形态和 AscendC 对应结构 | [通算融合架构](architecture.md) |
| 查窗口、地址平面、通道、完成、信号与屏障 | [通信机制](communication.md) |
| 查 Tile、Cube、分段累加、布局和 phase | [计算机制](compute.md) |
| 落实 AIC/AIV 交接、工作所有权和缓冲生命周期 | [融合编排](fusion.md) |
| 定义入口、形参、切分和工具链边界 | [算子结构](operator-anatomy.md) |
| 对齐 dispatch/combine 路由、状态、计数或量化合同 | [MoE 专题](moe-dispatch-combine.md) |
| 验证基础通信与算子正确性 | [开发与验收](development-guide.md) |
| 设计 profiling 和对照方案 | [性能采集与决策](profiling-and-tuning.md)、[MC2 策略草稿](../../pypto-pro-kernel/references/knowledge-cards/index.md#draft-items) |

窗口与同步契约只在通信机制维护，算子特有的工作所有权和交接在融合篇，MoE 篇维护协议和布局的专属要求。每种优化实验在一张主题卡维护，Reference 保留执行顺序和路由。新增知识先查对应主题，优先更新原有落点，并附来源版本、适用条件和证据。
