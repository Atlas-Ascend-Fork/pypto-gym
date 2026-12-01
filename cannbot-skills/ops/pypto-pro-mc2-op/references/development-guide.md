# 通算算子开发与验收

## 1. 起点

按[架构](architecture.md)确认实际输入输出归属与数据流形态。先画最小依赖图，写清谁发布、谁消费、哪一轮可复用，以及如何收口。Host、kernel 和独立 golden 按[算子结构](operator-anatomy.md)组织。新环境先验证基本安装和窗口建链。窗口生命周期见[通信契约](communication.md)。

## 2. 从最小路径到目标合同

1. 先用小 shape、单轮和尽可能简单的正确编排验证。只验证本地计算时可先单卡，跨 rank 语义须至少两卡。
2. 用独立 golden 验证每个输入输出合同。纯搬运在 dtype 不变时可做逐元素精确比较；归约和量化的容差从合同与累加精度推导。
3. 切换非对称 rank 输入、末尾分片、不同 dtype 和拓扑。每轮改变数据并按各轮 golden 检查输出与保护区。高容差可能使全零伪通过，检查有效值域或使用可区分的非零输入。
4. 增加多核或多在途轮次后，检查任务覆盖和无重复、等待次数、未消费区复用，以及中间状态的清零时机。按实际需求扩到更多 rank。
5. 记录工具链、源码和构建产物、rank/设备、shape/dtype、各测试退出码及异常数据。完成精度后进入[性能采集](profiling-and-tuning.md)。

## 3. 变更后需要重验的合同

| 改动 | 重验 |
|---|---|
| dtype、形状或量化 | 槽跨度、段对齐、scale、尾块和独立 golden |
| rank 数、工作量和核分配 | peer 范围、实际发布次数、工作所有权及各同步参与集合 |
| 增加在途区或更换路径 | 本地/远端地址平面、就绪与消费确认、上一轮数据哨兵 |
| 新注册对象或复用现有区域 | 跨 rank 一致性、生命周期及注册区边界 |

## 4. 工程与交付

用已核实的 CANN/PyPTO 环境进行编译和运行。AscendC 的 CMake 模板、上下文注入和目录约定仅作源侧结构参考。目标检查入口见 [PyPTO-Pro kernel 开发](../../pypto-pro-kernel/SKILL.md)。若工具链支持，先静态检查，再用真实编译物做数值校验。

结果写入 README、DESIGN、RESULTS。失败记录至少说明出错阶段、条件和证据。不同 shape、拓扑或角色分配分别验证。性能采集与数值验收使用可对照的实现和输入合同。

Ascend C 来源见 [APACE 开发与集成资料](https://gitcode.com/cann/cannbot-skills/tree/master/ops/ascendc-mc2-best-practice/references/foundations/apace)。
