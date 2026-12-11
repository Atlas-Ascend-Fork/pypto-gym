# MoonEP 规划与通信设计

本卡 Count 只依赖本卡 topk，因此可与 AIV 0 的交换并行。Greedy 需要全组需求矩阵；Tables 和 Prefix 消费规划结果，Assign 为本卡每一项路由生成虚拟专家编号。

## Window 与轮次

多卡路径使用 PyPTO Pro 的 `create_window(group, name=..., memories=...)` 注册两个连续的 NPU 张量，协议为 `Protocol.UB_MEM`。对应的框架源码版本是 [26063ff](https://gitcode.com/cann/pypto/blob/26063ff24fafb989efdacc2ef4398d3ab63e0ee4/python/pypto_pro/language/distribute.py)。每个进程组内，各 rank 须以相同顺序构造 Window 并传入相同的注册区规格。

- **需求行。** 每个 rank 拥有一行 `tpe`。行宽补齐至 8 个 int32 的倍数。发送方把自己的行写入本地和各接收方同一行号的位置。公开入口按 `MAX_E` 预留注册容量，改变规格时重新建立工作区和逻辑行视图，复用注册区。
- **到达信号。** 每个接收方为每个来源预留一个独立槽，槽距为 64 个 int64。AIV 0 等待 MTE3 完成数据写入，再为远端写入本轮 epoch。收方读齐其他 rank 的 epoch 后，用 MTE2 将已注册的需求行读入 UB。若 E 需要补齐，按行只取前 E 个计数。每轮入口的集体屏障防止快 rank 提前覆盖上一轮的行。
- **失败与重试。** PyPTO Window 的 epoch 在 kernel 成功提交后递增。公开入口另按 Buffer 契约推进 context 的 barrier epoch。首次编译在提交前失败时，该 rank 可用原 epoch 重试。若某个 rank 的发射结果不明，或已发射但输出拼接在记录流事件前失败，各 rank 应停止沿用该 context 并共同恢复。单个 rank 在其他 rank 已经进入通信时不能独自开启下一轮。

## 从 PyTorch 入口读到设备 kernel

| 调用顺序 | 文件与入口 | 职责 |
| --- | --- | --- |
| 1 | [moonep_plan.py](op_kernel/moonep_plan.py) · `moonep_plan` | 上游 Buffer 的 PyTorch 入口。检查输入、生成安全 topk、推进 context 的轮次，调用 `launch_plan`，登记本轮的延迟校验并返回具名五元组。 |
| 2 | [moonep_plan_runtime.py](op_kernel/moonep_plan_runtime.py) · `launch_plan` | 找到当前 context 的执行状态。管理多卡 Window、跨流依赖和换规格时的工作区，调用 `LatestDistributedPlan._launch`。 |
| 3 | [moonep_plan_distributed.py](op_kernel/moonep_plan_distributed.py) · `LatestDistributedPlan` | 准备工作区、输出和发射参数。多 rank 发射本文件的 `moonep_latest_kernel`，单 rank 发射 [moonep_local_latest_kernel](op_kernel/moonep_plan_single_rank.py)。 |
| 4 | [moonep_plan_flow.py](op_kernel/moonep_plan_flow.py) · `run_dist_plan`、`run_local_plan` | 编排交换、Greedy、同步与路由映射；通过 [moonep_plan_layout.py](op_kernel/moonep_plan_layout.py) 定位各阶段的工作区。 |
| 5 | [moonep_plan_stages.py](op_kernel/moonep_plan_stages.py)、[moonep_plan_assign_simd.py](op_kernel/moonep_plan_assign_simd.py) | 设备侧的 Count、Greedy、Tables、Prefix 和 Assign 实现。分布式 trusted 路径提前 Count；多 AIV 时 AIV 0 执行 Exchange 和 Greedy，其他 AIV 统计本卡路由。 |

同一 context 的同规格调用复用运行状态；每次调用都根据本轮输入计算新的路由结果。直接使用低层接口的调用方从 `moonep_plan_distributed` 导入 `LatestDistributedPlan`。
