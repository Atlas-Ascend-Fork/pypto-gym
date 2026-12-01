# PyPTO-Pro 通算融合组合模式

> 覆盖重叠原理、GET/PUT 选型、Flag 编排、localMatmul、多对象复用与扩展语义。前置 [communication.md](communication.md)、[compute.md](compute.md)；收益**待实测**，量化均标「公式预估」。

## 1. 通算依赖

AIV 负责搬运和协议，AIC 负责矩阵乘。为每个 tile 明确生产者、消费者和可复用区，再把依赖挂到实际执行动作的 pipe。通信行为见[通信 Reference](communication.md)，发布粒度实验见[通算重叠草稿](../../pypto-pro-kernel/references/knowledge-cards/distributed/overlap-communication-and-compute.md)。

## 2. 选择 PUT 或 GET

从算子数据流决定由生产者主动送达或由消费者按需取数。记录 self 是否走本地、各远端分片怎样寻址、哪一端证明数据 ready。推拉方向与完成行为见[同步依赖图](communication.md#synchronization)，矩阵乘输入和输出归属见[切分轴草稿](../../pypto-pro-kernel/references/knowledge-cards/distributed/choose-matmul-sharding-axis.md)。

<a id="fusion-handoff"></a>
## 3. 核间交接与槽位释放

通信先行时，AIV 完成 tile 的通信或收到 ready 后，在生产 pipe 上发跨核事件，AIC 在实际读取数据的 pipe 上等同一事件。计算先行时交换生产、消费角色。用 sync_mode 核对参与核集合，给每个未消费的事件分配独立槽和生命周期。

按同步模式与执行侧分配 [跨核事件 ID](communication.md#cross-core-event-ids)，每次 set/wait 须配对。配置 MIX 设备内同步时，Cube 和 Vector 的对应参与者须同序到达，AIV_ONLY 的参与者为 AIV。屏障保留事件见 [同步契约](communication.md#synchronization)。

环状缓冲的第 tid 块使用 tid % bufCnt。槽仍有旧读者时，生产者先等释放。消费者读完后发确认。ready 和释放是两个独立条件，PUT 和 GET 共用该生命周期。

<a id="work-ownership"></a>
## 4. 工作所有权与覆盖

把通信表示为 (peer, segment) 的 job。对端段数不等时按段数建前缀和或显式 job 表。self 走本地时，从远端 job 表中显式去掉。每个有效 job 由一个执行者提交，状态槽由约定的生产者更新。

| 分配 | 工作区间 | 适用 |
|---|---|---|
| 网格步进 | 第 i 核处理 i、i+P、i+2P，P 为参与执行者数 | job 独立，可交错分散慢 job |
| 连续区间 | 每核基数为 J // P，前 J % P 核各多一个，起点为 i * (J // P) + min(i, J % P) | 等待、回搬或聚合需要共用区间 |

从目标 launch 与运行时查询 P、核索引、MIX 组内 AIV 编号。将向量侧执行者和 Cube 组号映射到同一逻辑分片，核对索引的单位。工作量守卫只包提交，跨核与跨 rank 同步遵循各自参与条件。校验每核计数之和等于 J，无漏项及重复，并用实际发布次数推导阈值。

AIC 的依赖 tile 可由该块末行反推并限制在最后一个有效 tile。只有能证明两次等待同一依赖时才合并。源 waitedMask/CommPolicy 由调用方用显式依赖和去重逻辑替代。

## 5. localMatmul 模式（0/1/2）

`localMatmul` 是源侧 host tiling 的 `uint32_t` 开关；PyPTO 无同名参数，三种语义都能手写：

| 模式 | 语义 | PyPTO 写法 | 部分和落在 |
|:---:|:---|:---|:---|
| **0** | REMOTE-only（融合基线） | 每份各 `pl.store` 到 GM，向量端 `pl.load` 回来 `pl.add` | GM，每份一份 |
| **1** | LOCAL 前置 + 原子累加 | 本 rank 先普通 `pl.store` 写 C（首写无旧值），远端各份 `pl.store(…, atomic=pl.AtomicType.AtomicAdd)` | GM，读-改-写 |
| **2** | DEFERRED_SYNC | 首份 `pl.matmul`，其余 `pl.matmul_acc`，全部累加后搬出一次。默认两侧省略 `phase`，启用 unit flag 时按 [配对规则](compute.md#acc-phase-pairing) 配置 | L0C（Acc） |

**mode 2 只在 UDMA 路径成立**。源侧 hcomm（CCU）impl 对任何 `localMatmul != 0` 都做「LOCAL 前置 + 恒 REMOTE」（`splitKNum = rankDim − 1`、不开 AtomicAdd），而 REMOTE 分支只有 `localMatmul == 1` 才跳过 self —— 于是 hcomm 下选 mode 2，self 的部分和会被 LOCAL 前置与 REMOTE **各算一次**，mmad 计数与 `splitKNum` 对不上，**静默错值、无任何报错**。PyPTO 侧没有 impl 之分，等价约束是：同一 rank 的部分和只能累加进 Acc 一次，若既在本地 `pl.matmul_acc` 出现又被远端 `pl.matmul_acc` 累加，就是这里的双算；写完先核对每份部分和的累加次数等于 `splitKNum`。

**L0C 容量**。FP32 单块占 `baseM × baseN × 4B`，与 `rankSize` 无关，双缓冲需要两块。PyPTO 侧声明 `pl.TileType(shape=[M,N], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Acc)`。mode 1 的原子加在写 GM 时发生。手写阶段配对见 [PyPTO的 Cube 示例](https://gitcode.com/cann/pypto/blob/master/docs/zh/guide/programming_guide/pro/development/advanced_programming/cube_computation_advanced_usage.md)。

部分和写回与本地前置的取舍见 [L0C 部分和累加草稿](../../pypto-pro-kernel/references/knowledge-cards/distributed/accumulate-partial-results-in-l0c.md)。

**后果与精度**。① mode 1 的原子目标**必须先清零或预置初值**，否则首份累加到旧值且不报错；② 原子顺序不定，需确定性结果时不能替代有序 reduce；③ mode 2 启用 `AccPhase` 后末次 L0C 写必须 `Final`、搬出必须 `STPhase.Final`，漏掉卡死；④ 本地段 fixpipe 未排空就进远端原子累加会触发 MTE 超时/trap（源侧 `aclError:507015`）——用成对跨核事件或 `@pl.pipeline.stage` 边界表达，**不要**用 `sync_all` 当局部屏障；⑤ mode 1 多一次截断（先落通信 dtype 再原子加），不达标先补同步再回退 mode 2，差值**待实测**。

## 6. 多对象组合与 ReduceScatter

对 data、scale 等对象分别列出生产、发布和消费顺序。若消费要求两者都就绪，放行门必须覆盖两个对象的实际完成。段表和暂存条件见[通信窗口](communication.md#window-layout)。

以 K 分片实现 ReduceScatter 时，各 rank 计算对应部分和，按输出归属向目标发分段。包含 self 的初值写入要先完成，每个来源的贡献只计一次。输出要求固定顺序时采用可验证的有序归约。网络字节口径与路径比较见[通信 Reference](communication.md)。

## 7. 与 Ascend C 的差异与当前能力缺口

| 维度 | Ascend C（源侧） | PyPTO-Pro |
|:---|:---|:---|
| 跨核同步 | CrossCore flag `<MODE, PIPE, flagId>` | 事件对 `<pipe, event_id>` + `sync_mode`，按模式和执行侧配对 |
| 通信四段 | 钩子 `PostInit/DoCommit/DoWait/DoFinalize` | 无钩子，手写 建链 → `submit` → `drain` → `barrier` |
| 原子累加 / 首块覆盖 | `SetAtomicAdd` 成对开关；运行时控 mmad reset 位 | 逐次 `pl.store(..., atomic=AtomicType.AtomicAdd)`；`pl.matmul` 与 `matmul_acc` 拆开 |

**验证边界**：当前已有UB_MEM远端load和URMA read、write_reduce等API，不再将它们列为缺失。旧窗口建链失败仅历史诊断；须在当前固定环境重新探测。任意部分核跨rank屏障无当前公开等价接口，需重组SPMD或另证点对点协议。重叠、归约精度和端到端收益均须实测，不能由源码或单测推定。


来源见 [Ascend C APACE 通算融合](https://gitcode.com/cann/cannbot-skills/blob/master/ops/ascendc-mc2-best-practice/references/foundations/apace/fundamentals/fusion.md) 与 [PyPTO 通信开发指南](https://gitcode.com/cann/pypto/blob/master/docs/zh/guide/programming_guide/pro/communication_development/index.md)。
