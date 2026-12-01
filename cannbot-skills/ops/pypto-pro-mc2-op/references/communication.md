# PyPTO-Pro 通信机制与正确性

> 已验证的范围见 [通信验证](#communication-validation)。Ascend C 来源见 [APACE 通信](https://gitcode.com/cann/cannbot-skills/blob/master/ops/ascendc-mc2-best-practice/references/foundations/apace/fundamentals/communication.md) 和 [APACE 通算融合](https://gitcode.com/cann/cannbot-skills/blob/master/ops/ascendc-mc2-best-practice/references/foundations/apace/fundamentals/fusion.md)。

<a id="window-layout"></a>
## 1. 窗口、访问平面和分段布局

`pypto_pro.language.distribute`（简称 `pld`）基于 HCCL 通信域建立窗口。窗口不替用户分配 payload；将已有 contiguous NPU tensor 以 `memories=[(tensor, protocol), ...]` 交给 `create_window` 原地注册。所有 rank 的名称、区域顺序、大小和协议必须一致。当前底层注册要求每区字节数为正且是32的倍数；例如2个INT64仅16字节，必须补齐注册容量，不能只按逻辑信号数分配。区域按位置命名，不能继续使用旧的独立注册接口。

| 平面 | 远端地址 | 操作与限制 |
|:--|:--|:--|
| UB_MEM | `pld.remote_ptr(win, tensor, peer)` / `pld.remote_tensor(win, tensor, peer)` | `pl.load/store` 及标量原子操作；需明确生产与消费顺序 |
| URMA | `ch.remote_ptr(tensor)` | Channel 的 write、read、write_reduce、atomic_fetch_add、atomic_cas、write_notify；不能将此地址交给 load/store |

`remote_ptr` 可以解析注册区内的指针，保留其区域内偏移。`pl.addptr` 按元素缩放：BF16 偏移 1 是 2 字节；字节段表必须用 UINT8 指针或换算为元素偏移。

由 Host 生成唯一段表，供发送端和接收端使用。每段列出对象、元素类型、槽数、槽容量、对齐和存活的轮次数。按下列关系算起止位置：

- 槽跨度为有效载荷加上该段所需的补齐。段容量为槽跨度 × 每轮槽数 × 同时存活的轮次数。
- 段起点为前段末端向上取整到本段要求的对齐。总容量至少覆盖最后一段末端并满足注册区对齐。不写入框架 barrier 区，通道暂存另算 UB。
- 以 data 和 scale 为例，先按来源 rank 数乘 data 槽跨度得到 data 段末端，再对齐 scale 起点。两个段的指针偏移分别按自己的 dtype 换算，不能复用一套元素跨度。
- dtype、shape、最大 rank 或轮转区数量变化时，重生成段表。用不同段、不同 rank 的哨兵校验段起止、尾块。 使用固定容量时，实际槽数必须落在预留范围内。

AscendC 的固定窗口大小和状态区偏移仅用于理解源实现。

## 2. Host 生命周期

1. 每 rank 初始化 HCCL process group，分配并初始化本 rank 的 payload、信号和输出。
2. **所有 rank 集合调用** `pld.create_window(group, name=..., memories=[...], layer=-1)`；函数返回时已完成注册和建链。不再单独调用 register/connect。
3. Host 用 `win.is_shared()` 选择 kernel 变体；所有参与 rank 启动兼容的 SPMD kernel。
4. 等待 kernel 及通信完成，核对输出与保护区；最后 `win.close()`，再销毁 process group。

窗口持有注册 tensor 引用直到 close，但用户仍不能重分配、resize 或改变其底层注册地址。close 释放通信资源，不能替代完成等待。跨 launch 信号保留；初始化/复位必须发生在所有旧消费者完成之后。

建链失败要保存当前 CANN/HCCL/hcomm 路径、拓扑、设备、错误栈及独立进程日志。历史 ret 4/6/9/11 不能证明当前环境不可用，也不能仅凭错误号认定是抖动。

<a id="channel-completion"></a>
<a id="channel-ownership"></a>
## 3. Channel 的发布与完成

| 操作 | 保证 | 不保证 |
|:--|:--|:--|
| `ch.write(..., submit=False)` | 组装 WQE；队列压力可触发内部发布 | 消费者可以读取 |
| `ch.submit()` | 发布暂存 WQE，敲门铃 | 引擎完成 |
| `ch.drain(timeout=...)` | 等待此通道作用域内已发布操作完成 | 发布尚未提交的 WQE、对端已经消费、其他通道完成 |
| `pld.barrier(win, ...)` | 每个 rank 的 leader AIV 参与跨 rank 交换。默认还要求本 rank 全部 AIV 到达 | 排空 URMA 引擎 |

带窗口屏障的推送流程为 `write → submit（若需要）→ drain → barrier → 消费`。在同一 Channel 上提交的多段可以统一 drain，独立 Jetty 分别等待完成。源缓冲复用、窗口关闭和退出前也须满足完成要求。

通道必须是控制流外简单赋值的右值，UB scratch 至少 `CHANNEL_UB_BYTES == 256` 字节、64 字节对齐，且与 tile、其他通道和批量缓冲互不重叠。

| 窗口 | 通道打开 | 并发所有权 |
|:--|:--|:--|
| `win.is_shared() == True` | `ch = pld.channel(win, UB_ADDR)`，省略 peer | 当前 AIV 私有 jetty；lock/unlock 为空操作 |
| False | `ch = pld.channel(win, UB_ADDR, peer=peer)` | per-peer jetty 可被多个 AIV 共享；完整 post/submit/drain 序列用 lock/unlock 保护 |

`ch.is_shared()` 与窗口同义。shared 窗口省略 peer，目的端由窗口拓扑与 AIV 索引决定。per-endpoint 窗口要求 peer 在 rank 范围内且为其他 rank。传入 self 属于未定义行为，self 分片安排在本地路径。Host 按窗口形态选择 kernel，设备侧在控制流外构造通道。

Ascend C APACE 的 data 和 scale 共用同一 peer channel，统一等待完成。PyPTO 中，同一执行者给同一 peer 写多个对象时，复用一个 Channel，直到整批完成。同一个 Jetty 的多个句柄各自缓存发送队头，独立提交可能覆盖同一队列槽。多个 AIV 共用 Jetty 时，用 [Channel.lock](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/Communication-API/Channel-lock.md) 获取所有权并刷新队头，持锁覆盖完整的暂存、提交和 drain，再 unlock。

## 4. BufferChannel 与资源限制

`bch = pld.buffer_channel(ch, BUF_ADDR, BUF_BYTES)` 绑定现有 Channel；它不是另一物理平面。缓冲至少 128 字节、64 字节对齐且大小为 64 倍数。普通 WQE 占一个 64 字节槽，notify/原子 WQE 占两个；满缓冲触发 trap，**不会自动 flush**。

`bch.write/read/write_reduce/write_notify/atomic_*` 只追加 UB 请求，不接受普通 Channel 的 submit/timeout 参数。`bch.submit(timeout=...)` 一次发布整批，由末 WQEBB 的 fence/cqe 退休整批；每批一个 CQE。未 submit 就 drain 会 trap。暂存期间不能交错调用底层 ch 的 posting 方法。

普通 Channel 的 submit=False 仍逐条组装 WQE；BufferChannel 才把 UB 暂存、SQ 预留与 bulk DMA 聚合。请求暂存开销不能当成网络端到端延迟。

<a id="payload-before-ready"></a>
## 5. 数据先于信号

最新接口用 `pl.atomic_add/store/load` 和 `pld.remote_tensor` 表达普通信号；不再提供旧 notify/wait 枚举接口。

UB_MEM 的 MTE3 store 后发布标量信号，必须先建立 MTE3→S 依赖：

```python
pl.system.sync_src(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.S, event_id=0)
pl.system.sync_dst(set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.S, event_id=0)
pl.atomic_add(pld.remote_tensor(win, sig, peer), me, 1)
while pl.atomic_load(sig, prev) < epoch:
    pl.system.nop(200)
```

这是 kernel 内片段；信号从 0 初始化、每 sender 每轮恰好加一，epoch 从 1 递增。标量 atomic_load 绕过 DCache；while 已由当前官方指南与 parser 支持，循环必须退避。此循环本身没有内置超时，实际验证须有 host 作业超时。事件 0 不得与其他在途事件冲突。

URMA 可用 `write → drain → 原子信号`；或在同一 Channel 的适用写写顺序范围内，以 `ODR_STRONG | FENCE | CQE` 的最终信号写发布前序写。此排序不跨通道，不能泛化为通用内存屏障。`write_notify` 只把**本条 payload**与通知关联，不替前序独立消息建立批量完成关系；源复用和退出仍需 drain。

计数器阈值按发布次数计算，不能拿 rank 数或核数代替 job 数。递增 epoch 可避免旧 ready 误满足，但**不能防覆盖**：单缓冲需要消费 ack；双缓冲/环形区仍需确认被复用槽已消费。清零必须由有所有权的参与者在全体旧使用者退出后完成。

<a id="synchronization"></a>
## 6. 同步参与范围与依赖图

| 机制 | 参与范围 | 迁移时须核实 |
|:--|:--|:--|
| `pld.barrier` | 每个 rank 的 leader AIV 参与跨 rank 交换，默认加入本 rank 全体 AIV 同步 | 保证所需参与者到达，URMA 先 drain |
| `pl.system.sync_all(core_type=...)` | 本设备 MIX 或 AIV_ONLY | AIV_ONLY 不证明 AIC 参与，不能代替跨 rank 屏障 |
| set/wait_cross_core | 指定 pipe 与 event 的跨核交接 | 生产/消费 pipe、次数与事件资源配对 |
| sync_src/sync_dst | 本核 pipe 间依赖 | MTE3→S 发布次序、event 生命周期 |

<a id="cross-core-event-ids"></a>
跨核事件 ID 的字面量范围为 `0..15`。动态 ID 在 `INTER_BLOCK`、`INTER_SUBBLOCK`、`INTRA_BLOCK` 中也取 `0..15`。`UNICAST_BLOCK` 的动态 ID 在 AIV 侧取 `0..15`，AIC 侧取 `0..31`。逻辑事件 `e` 在 AIV0 和 AIC 之间都用 `e`，在 AIV1 和 AIC 之间分别用 `e` 和 `16 + e`，两个通信方向都遵循这个配对。按实际参与侧生成合法 ID 并保证其生命周期。详见 [set_cross_core](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/SIMD-API/synchronization/set_cross_core.md) 和 [wait_cross_core](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/SIMD-API/synchronization/wait_cross_core.md)。

仅由 leader AIV 拥有通信任务时，可让它调用 `barrier(sync_local=False)`。其他 AIV 所需的发布和等待须单独编排。默认 `flush_store=True` 只刷新调用者自己的 MTE3 写，并使用 MTE3→V 事件 0。timeout 以设备周期计，范围为 `[0, 2^31-1]`，None 表示无限等待，0 表示不等待。参见 [窗口屏障契约](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/Communication-API/barrier.md)。

PUT 的依赖是生产→远端写完成→消费者 ready→读；GET 是生产侧本地数据完成→消费者 ready→远端读→本地使用。URMA read 后必须 drain 才能读本地结果，不能沿用“所有 GET 都同步完成”的旧判断。具体通信/计算先后由算子数据流决定，GET/PUT 本身不等于计算前/后通信。

## 7. 归约、重复累加与量化边界

`Channel.write_reduce(..., op=pld.ReduceOp.SUM/MAX/MIN)` 支持的 dtype、单次传输上限和排序约束以目标接口为准。并发浮点归约须按数值契约验证顺序，并单独建立与其他引擎的依赖。Tensor 形式的 read/write 要求连续 ND 且传输字节数为 32 的倍数，标量 write 按其允许的目标 dtype 检查。Host 须检查边界和单次限额，超限时切分。

self 分片若已经本地累加，不得再由远端路径累加一次。golden 必须区分 local、remote 和最终输出；用非对称 rank 输入捕获双算。MoE 则同时校验路由目标、局部专家、每 token topK 次数、combine 权重及量化 scale 布局；协议 API 存在不代表整个算子已验证。

## 8. 核内搬运依赖与验证边界

本次远程最小验证发现：TLOAD后紧接TSTORE若没有MTE2→MTE3依赖，远端payload虽已正确落地，读回输出仍可能使用旧UB值。显式配对 `pl.system.sync_src/sync_dst(set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.MTE3, event_id=1)` 后两路径三轮精确比较通过。auto_mutex不应被理解为自动补全所有pipe依赖；检查生成CCE，事件1须由调用者协调。

## 9. 证据与后续阅读

目标源码包括 `python/pypto_pro/language/distribute.py`、`_api.py`、`_system_api.py` 及 `framework/src/machine/runtime/distributed/window_context.cpp`。通信 API 的完整说明见 [官方通信开发指南](https://gitcode.com/cann/pypto/blob/master/docs/zh/guide/programming_guide/pro/communication_development/index.md)。

<a id="communication-validation"></a>
## 通信验证

归档的通信迁移验证记录包含 51 项 parser 测试和 1 项 CCE 生成测试通过。[Parser 测试源码](https://gitcode.com/cann/pypto/blob/master/python/tests/ut/pypto_pro/language/parser/test_dist_op_dispatch.py) · [CCE 测试源码](https://gitcode.com/cann/pypto/blob/master/python/tests/ut/pypto_pro/codegen/test_cce_dist_ops.py)

Ascend950PR 双 rank 的设备检查覆盖 UBMem 写、URMA 写、BufferChannel 写、读、归约及数据先于就绪信号，共 36 条。曾遇到一次 HCCL `507000` 初始化失败，同样的源码在新进程复测通过。验证摘要见 [迁移 PR](https://gitcode.com/cann/pypto-gym/pull/1133)。该设备记录的覆盖范围限于这组基础通信路径。

性能实验按[采集与决策](profiling-and-tuning.md)路由。当前机制依据固定版 PyPTO 源码及基础样例，设备性能须按具体方案测量。




## 10. 集合语义、远端流量与完整路径成本

以N个rank、每rank本地输入A个元素、元素宽b计。下面是直接fan-out配方的单rank远端出向V_net，不是所有集合算法的下界，也不包含self本地访问。

| 配方 | 每rank结果元素数 | V_net | 正确性边界 |
|---|---:|---:|---|
| AllGather | N·A | (N−1)·A·b | self分片只复制一次；每来源槽独占 |
| AllReduce（直接向所有目标累加） | A | (N−1)·A·b | 所有目标先初始化，之后才允许远端原子累加；self恰好一次 |
| ReduceScatter（等分） | A/N | (N−1)·A·b/N | 发送给目标的是它负责的输出段，目标预清零，包含本地贡献一次 |
| AllToAll（等分） | A | (N−1)·A·b/N | 每目标段有独立来源槽；非等长时按真实send-count求和 |

原子RMW会增加目标端访存成本，但不能因此把网络字节统一乘2。地址解析、请求数量、拓扑路径和热点会改变时长，不在V_net定义里；每rank带宽与全组汇总带宽也不能混用。由输入分片、输出归属和拓扑选择路线，不能仅以“PUT”要求全量B或每sender独立payload。

比较单边、集合库、共享内存路径或专用加速时，比较完整依赖图：初始化摊销、launch、pack、地址解析、post、网络传输、完成等待、local reduce/unpack、同步和退出。串行依赖相加，只有实际重叠的阶段才用max；不能把最小网络字节或某条指令的耗时当完整方案收益。通道创建在kernel内，窗口建链在host初始化，不应都塞进每次kernel的固定项。
