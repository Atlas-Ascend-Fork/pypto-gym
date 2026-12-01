# PyPTO-Pro MoE Dispatch/Combine 专题

> MoE dispatch/combine 的接口契约、双向数据流、状态区协议、窗口布局、分核公式、四区双缓冲与同步可见性的 PyPTO-Pro（`pld`/`pl`）写法。完整 MoE 路径须单独验收，性能见文末卡片。

## 1. 成对语义与接口契约

dispatch 与 combine 必须成对读：中间量只有"谁生成 → 谁消费"闭环才算定义完。最小集合 `expandIdx`/`epRecvCounts`/`epSendCounts`/`A`/`expandX`/`expertTokenNums`，量化路径加 `expandScales`/`expertScales`。

| 对象 | 契约 | 违反后果 |
|:--|:--|:--|
| `expandIdx` | 每有效条目**固定** `[srcEpRankId, srcTokenIdx, srcTopKIdx]`，按接收顺序连续写 | 顺序/字段错位 → 回传到邻槽，"到了但错位" |
| `epRecvCounts` | dispatch 从各源 rank **实收** token 数 | 当等待期真值用 → 提前发布状态 |
| `epSendCounts` | combine 回传各目标 rank 的 token 数，与 `epRecvCounts` **完全同构** | 只改一侧 → 回传量错 |
| `A` | **容量上界**，非有效长度；`expandX`/`expandIdx`/`expandScales` 均按 `A` 预留 | 按 `A` 遍历 → 读未写槽、越界 |
| `expandX` | 只承载特征载荷，宽 `H_expand`（`fp4x2` 为 `ceil(H/2)`），不含三元组 | 载荷与三元组混写 → combine 无法定位来源 |
| `expertTokenNums` | 状态矩阵聚合结果；`type=1` 数量、`type=0` 前缀和 | 多核下写局部统计 → 输出偏小且不报错 |
| `quantMode` 闭环 | 量化路径下 `scales`/`dynamicScales`/`expandScales` 必须同一 `quantMode` 闭环，`expandScales` 且要随有效 routed item 顺序同步 | 断链或错配 → 数值全错且不报错 |
| `expandScales`/`expertScales` | 前者随 routed item 顺序对齐，后者是 combine 聚合权重 | 混用 → 量化路径数值全错 |

**为什么**：容量、有效长度、定位协议三者互替即产生静默错值——不复现、不报错，只在多 rank 非等长时暴露。

```python
# 回搬输出的三段视图，偏移和注册长度由 host 段表计算。
# BF16 expandX 每元素 2 B，INT32 expandIdx 每行 3 × 4 B。
A, EP = MAX_RECV_TOKENS, EP_WORLD
DATA_OFF = 0
IDX_OFF = ((A * H * 2 + 3) // 4) * 4
CNT_OFF = IDX_OFF + A * 3 * 4
base = pl.make_ptr(ws, pl.DT_UINT8)
expand = pl.make_tensor(pl.addptr(base, DATA_OFF), [A, H], dtype=pl.DT_BF16)
idx    = pl.make_tensor(pl.addptr(base, IDX_OFF), [A, 3], dtype=pl.DT_INT32)
recv   = pl.make_tensor(pl.addptr(base, CNT_OFF), [1, EP], dtype=pl.DT_INT32)
```

Host 至少为这三个视图预留 `CNT_OFF + EP * 4` 字节，并满足使用路径的注册和搬运对齐。传输窗口的 token 排布见 §6。按 `DT_UINT8` 基址加字节偏移，再用 `dtype=` 构造目标类型视图，`pl.make_tensor` 的第三位置参数是 `stride`。[PyPTO Tile 与指针 API](https://gitcode.com/cann/pypto/blob/master/python/pypto_pro/language/_api.py)

## 2. 通信窗口上下文：winContext 与其对应物

Ascend C 的 `winContext` 不是通用 API：host 用 `HcclAllocComResourceByTiling` 拿到 device 侧 `mc2Context`，kernel 按平台解释成 `HcclOpParam`（A3=`HcclA3OpResParam`，A5=`HcclA5OpResParam`）再推导基址。**A5 数据区 = `windowsIn[rankId] + 1MB`**（前 1MB 为状态区）；A3 远端要走 `remoteRes[rankId].nextDevicePtr` 读 `HcclRankRelationResV2`。这是与 HCCL 的 ABI 约定，不可改写。

| Ascend C | PyPTO |
|:--|:--|
| `rankId`/`rankDim` | `win.rank()` / `win.nrank()` |
| `GetBaseWindAddrByRankId(ctx, dst, cur)` | `pld.remote_ptr(win, ws, dst)`（offset 可后置 `pl.addptr`） |
| `GetStatusDataSpaceGm(ctx)` | `pld.remote_ptr(win, sig, win.rank())`（本地同址视图） |
| `GetDispatchDataAddr`/`GetDispatchStateAddr` | 无 helper，按 §6 自己拼 |
| `HcclAllocComResourceByTiling`/`mc2Context` 入参 | `create_window(..., memories=[...])` 集合注册与建链；kernel 形参 `win: pld.Window` |
| A3 远端链表、A5 `+1MB` 前置状态区 | **N/A**：各区独立注册，不存在共用基址 |

载荷和状态各按段表取远端视图。地址平面和偏移单位见[窗口布局](communication.md#window-layout)。

## 3. Dispatch 数据流

阶段：初始化（基址/视图/分核）→ token 发送（`expertId → dstRank/localExpert`，算 `dstSlot`）→ 状态写入（`dstRank×localExpert` 计数 → 远端 `localExpert×sourceRank` 槽）→ 接收等待（本地状态区聚合出 `expertRecvCounts`/`epRecvCounts`/`expertTokenNums`）→ 本地回搬（本地 window → `expandX`/`expandIdx`）。

**通信 token** = `Align(payload, 32B) + [srcEpRankId, srcTokenIdx, srcTopKIdx]`。window 里传的不是 `expandX` 行，回搬才拆成两者，且按**完全相同顺序**连续写 `[0..R_actual)`，一一对应。

**`dstSlot`**：固定全局序 `index = tokenIdx*K + topkIdx`，按核切连续区间，前缀区间做常量向量比较+归约得 `curOtherExpertCnt`，`curExpertCnt = index - curOtherExpertCnt`。

**`expertId` → 目标 rank / 局部专家号**（`//` 与 `%` 的顺序不可对调）：

| 量 | 公式 | 说明 |
|:--|:--|:--|
| MoE 专家目标 rank | `dstRank = expertId // localExpertNum + sharedExpertRankNum` | 共享专家占前 `sharedExpertRankNum` 张卡，必须整体偏移 |
| 该 rank 上的局部专家号 | `localExpert = expertId % localExpertNum` | 与上式同源，取模不得取反 |
| 共享专家目标 rank | `dstRank = srcEpRankId % rankNumPerSharedExpert + toSharedExpertIndex × rankNumPerSharedExpert` | 按 `toSharedExpertIndex` 分块，不是取模直接得 rank |

**后果**：漏加 `sharedExpertRankNum`、或把整除与取模写反，token 会发到错误 rank 并写进错误槽位——接收端计数正常、数值错，属于最难定位的一类静默错。

目的槽的发布条件覆盖该槽的数据、计数与元数据。按[数据与信号契约](communication.md#payload-before-ready)选择发布原语。

## 4. Combine 数据流

阶段：回传发送（按 `expandIdx` 恢复来源，写回程 window + 远端状态）→ 接收等待（按 token 判"所需槽全到"）→ 本地聚合（读 window、按 `expertScales` 加权 → `XOut`）。无全卡同步。

**布局语义**：数据区按 `token → slot`，每 token 固定 `K + sharedExpertNum` 槽（前 `K` 为 MoE 按 topK 序，其后 shared）。等待**按 token 粒度**，不是整块 barrier；就绪后先消费并完成所有读取，再清该 token 状态槽或发布ack；未确认消费完成不得允许发送者复用。

**特殊路径**（勿固化成单路乘权求和）：`zero`（只影响等待目标）、`copy`（读 `oriX`×scale）、`const`（`constExpertAlpha1/2`+`constExpertV`）、`shared`（读 shared 槽，`hasSharedExpertX_` 时再加 `sharedExpertX`）、`token/expert mask`（改变有效集与目标就绪数）、`performanceInfo`（等待统计，按源 rank atomic max）。`residualX`/`gamma` 只标"接口已预留/路径可选"。

**后果**：zero/mask 生效但仍按 `K+sharedExpertNum` 等 → 挂死或提前聚合错值。**注意**：先 `pl.cast` 到 float 再累加；量化时发送端先量化写窗、消费端反量化后聚合，须与 dispatch 布局配套。

## 5. 状态区协议

Ascend C 状态槽 **32B = 8×int32**：`slot[0]=flag(0/1)`、`slot[1]=tokenCount`、`slot[2..7]` 填充。三句铁律：**先写数据再发布 ready；等待成功后先消费再清状态；谁消费谁清，发送方不回头改。**

[Ascend C dispatch 状态实现](https://gitcode.com/cann/cannbot-skills/blob/master/ops/ascendc-mc2-best-practice/references/foundations/ascendc-api/moe-dispatch-combine/samples/moe_dispatch_direct_invoke_sample/kernel/mte_dispatch_comm.h) 把各来源的状态写入目标 rank 的窗口，接收端按本地专家和来源枚举状态槽。迁移时保留槽的所有权：发送方在对端的目标专家下写自己的来源槽，接收方在本地专家下读当前等待的来源槽。可使用混合状态槽或独立的 ready、count 区。原子访问、轮询、超时和可见性见[通信协议](communication.md#payload-before-ready)。

```python
# Dispatch 协议片段：当前 rank 先发布出向数据，再等待一个入向来源。
# sig 为展平的 INT64 Tensor，偏移以元素计。
me = win.rank()
send_slot = dst_local_expert * EP + me
recv_slot = recv_local_expert * EP + expected_src_rank
pl.atomic_store(pld.remote_tensor(win, sig, dst_rank), send_slot, epoch)
while pl.atomic_load(sig, recv_slot) < epoch:
    pl.system.nop(200)
# 此处先消费并完成payload读取；发布ack后才允许发送方复用。
```

发布前先满足该槽的数据完成条件。每个 `(目标 rank, 目标局部专家, 来源 rank)` 状态槽由指定写者每轮发布一次。一份工作可能给多个专家发布状态。计数协议采用原子累加时，以参与该计数的实际发布次数为阈值。

host首次初始化用户状态区；create_window只初始化框架控制区。跨launch信号持续存在，复位必须在旧生产者/消费者都退出后执行。轮次递增可避免旧ready误满足，但不能防止覆盖；需要ack或证明所有旧消费者已完成。状态区与数据区应有清楚的所有权、偏移、容量和对齐，而非凭分区本身证明顺序。

<a id="moe-window-layout"></a>
## 6. 窗口内存布局

```python
# 结构示意（非可运行代码）
# dispatch：payload = AlignUp(H*sizeof(dtype), 32)；comm_token = payload + 12
#   expert_region = CAP_PER_SRC_EXPERT * comm_token
#   src_region = localExpertNum * expert_region
#   dst_data   = base(dst_rank) + src_rank*src_region + local_expert*expert_region + dst_slot*comm_token
#   dst_state  = state_base(dst_rank) + (local_expert*rankDim + src_rank) * 32
# combine：slot_count = K + sharedExpertNum；slot_bytes = AlignUp(H_expand*sizeof(T), winAlignBytes)
#   data = base(dst) + srcTokenIdx*(slot_count*slot_bytes) + srcSlotIdx*slot_bytes
#   state= state_base(dst) + srcTokenIdx*(slot_count*32) + srcSlotIdx*32
```

排布维度是硬约束：dispatch 数据区 `sourceRank → localExpert → tokenSlot`（发送方视角）；dispatch 状态区 `localExpert → sourceRank → stateSlot`（接收方视角）；combine 两者均 `srcTokenIdx → slotIdx`。两个视角的槽号最易写反——两侧必须同源（同一组常量、同一函数）。

采用源侧 32 B 状态槽布局时，本地全量状态为 localExpertNum × rankDim × 32 B。划分连续状态段后，每核仅读其负责的范围。

`CAP_PER_SRC_EXPERT` 覆盖单来源给单专家的最大路由条数。Ascend C 样例用 `BS` 预留每段。复用该容量须证明每个 token 对同一专家至多贡献一次；允许重复路由时，按实际路由上界增加容量或明确拒绝超限输入。发送和接收使用同一段表，并核对 `0 <= dst_slot < CAP_PER_SRC_EXPERT`。

**后果**：段间共用偏移、元素/字节偏移混用 → 写到邻槽、越界，通常只在大 shape 暴露。

## 7. 按阶段分核

通用分配公式见[工作所有权](fusion.md#work-ownership)。下表列出各阶段的任务域和约束。

| 阶段 | `total` | 约束 |
|:--|:--|:--|
| Dispatch 发送 | `BS*K`（MoE）/ `BS*sharedExpertNum`（shared） | 混合路径两段独立分核；`linearIndex = tokenIdx*K+topkIdx` 单调唯一 |
| 状态发布 | `epWorldSize * moeExpertNumPerRank`（共享卡 `epWorldSize*1`） | 每槽**唯一**一核写，禁多核同槽 |
| 接收等待 | 同上 | 每核只轮询自己的连续状态段 |
| 回搬输出 | 复用等待段边界，**不另分核** | 状态段顺序 → 段内 slot 顺序 |
| Combine 回传 | `sum(epSendCounts)`（前缀和取末元素） | 先由 counts 推总任务数再切核 |
| Combine 等待+聚合 | `BS` | 目标就绪数 `K+sharedExpertNum`（mask/zero 时减少） |

Ascend C 样例的 `InitBlockRange` 只给参与分工的 block 派活，多出的任务依次分给前几个 block，未参与者拿空区间。迁移时分母和执行者编号须使用同一个参与集合。以下片段用于所有 AIV 都参与的 Vector 段：

```python
workers = pl.get_block_num() * pl.get_subblock_num()
worker = pl.get_block_idx()
base, remain = total // workers, total % workers
start = worker * base + pl.min(worker, remain)
end = (worker + 1) * base + pl.min(worker + 1, remain)
```

MIX 每组只派一个 AIV 时，显式用 `pl.get_subblock_idx() == 0` 筛选执行者，在该分支内用 `pl.get_block_idx() // pl.get_subblock_num()` 作为组号、`pl.get_block_num()` 作为分母。要求全体 AIV 到达的同步点放在分工守卫外。索引语义见 [PyPTO 核索引 API](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/SIMD-API/system_variables/get_block_idx.md)。

**为什么分阶段**：各阶段量纲不同（token / 槽 / token），共用一套全局 `blockStart_/blockEnd_` 必有一侧空转或越界。**后果**：把某核顺手得到的局部累计值当"本卡发给该 expert 的总量"发布 → 计数偏小、对端回搬截断；等待与回搬各用一套边界 → 输出整体错位一段。**注意**：三不变量（不重不漏、无竞争、顺序可验证）；落地顺序固定为发送 → 状态 → 等待+回搬联动 → 共享计数与前缀和 → 最终统计，禁止一次全改；`workspaceGM` 在 PyPTO 无专用形参，用额外注册张量，每核固定读写自己槽。

## 8. 双缓冲四区轮转

```text
┌──────────┬──────────┬──────────┬──────────┬────────────────┐
│dispatch-0│combine-0 │dispatch-1│combine-1 │bufChosen(D / C)│
└──────────┴──────────┴──────────┴──────────┴────────────────┘
```

**为什么**：dispatch 有全卡同步、各 rank 进度趋同；combine 无全卡同步，快卡可能在慢卡 dispatch₁ 未结束时进 dispatch₂——不隔离则覆盖在用缓冲，表现为数据竞争与死锁。规则：`bufferChosen==0 → X-0`、`==1 → X-1`，本轮末 `^= 1`；dispatch 与 combine 各自独立标志位，周期 2 轮，第N+2轮仅在区X的旧消费者全部完成后才可复用，不能仅按轮号推断安全。

```python
# 结构示意（非可运行代码）：标志位落注册信号区，翻转须写 GM 而非只改本地 tile
pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)   # 对应 SyncAll<true>()，仅 AIV
# 派定单核读 flag → 写回翻转值（atomic_store 到明确的对端/本地槽）
```

派定翻转者和复用确认范围，按各阶段参与集合证明到达和消费已完成。

## 9. 共享统计汇总

状态打点与实收 token 计数用途不同。等待阶段只生成本核负责的已到达统计，随后按专家或来源 rank 聚合成完整 counts，再生成回搬或 combine 的有效区间。确保参与核写完再读共享统计。发布顺序、pipe 与屏障见[同步契约](communication.md#synchronization)。

## 10. 读现有 MoE kernel 的方法

**先分类（按真实主入口，不按文件名）**：只覆盖分发 → dispatch；只覆盖聚合 → combine；一个主实现同时承担分发/FFN/聚合，或输出已是 combine 最终输出 → 按融合读；**名为 dispatch 但状态区/workspace/协议跨两端职责 → 仍按融合读**（最大误判源）。

**再按八步读**：接口边界 → 真实主阶段顺序 → 职责边界 → 通信与存储介质（window/状态区/workspace/双 buffer/偏移公式在哪绑定）→ 关键内存布局（协议区 vs 中转缓存）→ 并行与分核 → 同步与汇总（哪些量只在本核有效、哪些进共享区、哪些单核收口）→ **回到接口验证输出闭环**。

同步按参与范围迁移。Ascend C dispatch 在 `DataCopyPad` 后用 `HardEvent::MTE2_V` 约束同一 AIV 的搬入和向量计算，在 PyPTO 中用 `sync_src/sync_dst` 配对，生产流水为 MTE2，消费流水为 V。Ascend C `CrossCoreSetFlag/CrossCoreWaitFlag` 对应 `set_cross_core/wait_cross_core`，需核对生产、消费核和事件配对。跨 rank 的 ready 和释放沿用窗口状态协议。参见 [Ascend C dispatch 样例](https://gitcode.com/cann/cannbot-skills/blob/master/ops/ascendc-mc2-best-practice/references/foundations/ascendc-api/moe-dispatch-combine/samples/moe_dispatch_direct_invoke_sample/kernel/moe_dispatch.h)。

`Process()` 对应 `@pl.jit` 入口与 `pl.range` 主链，按计算和通信阶段使用 `section_vector()`/`section_cube()`。将 `winContext` 的偏移推导改为按窗口平面选择远端视图，再用段表计算偏移。复用双缓冲前须确认上一轮消费者已释放该槽。

**交付件**：阅读文档 + Mermaid 总图（跨卡多核时序/核内流水/内存排布；稳态接力看不出就写"暂不能坐实"）+ 五问（最大串行瓶颈、可重叠阶段、哪些同步是正确性必需、哪些输出约束阻止并行、改动顺序与风险）+ 六字段（结论状态/证据/位置/是否建议改/改法/是否需 profiling，另列负载均衡、控制流、冗余对象、生命周期）。结论必须落到具体 pipe、同步点或内存区，否则记为未验证。

## 11. 迁移边界与性能延伸

**迁移边界**：源mc2Context的A3/A5字段、+1MB偏移和C++ ABI不照抄；区域由memories登记。while与原子状态槽当前已有支持，不列N/A。AIV_ONLY仅本设备AIV同步；任意部分核跨rank屏障契约当前未公开，属于真实GAP。DataCopyPad的具体pad语义要按fillpad/set_validshape逐例验证；DCCI与set/wait_cross_core均须核实范围和数据可见性，不能只按名称认定等价。

吸收的正确性结论（已并入本篇，不另设卡片）：`A` 是容量不是长度、数据区与状态区必须分区、先数据后状态且消费方清理、发送槽与接收槽编号两侧同源、combine 是 dispatch 逆协议须两侧同改、不等长与 0-token 专家边界单独覆盖、预置哨兵逐 token 比对防跨轮残留。上述结论的正文已并入本文件 §1～§9，不再另设卡片。

调优入口见[性能采集与决策](profiling-and-tuning.md)。

诊断 MoE 时，以实际 routed item、回传槽和读写字节计量，并对照热点专家和 rank。容量上界 A 用于预留，topK、有效路由和聚合语义由算子合同决定。


来源见 [Ascend C MoE Dispatch/Combine](https://gitcode.com/cann/cannbot-skills/tree/master/ops/ascendc-mc2-best-practice/references/foundations/ascendc-api/moe-dispatch-combine) 与 [PyPTO 通信开发指南](https://gitcode.com/cann/pypto/blob/master/docs/zh/guide/programming_guide/pro/communication_development/index.md)。路由公式适用于专家连续分块、共享专家前置且满足整除约束的布局。expertId/topK、容量、零 token、热点、重复路由和量化布局须分别验收。
