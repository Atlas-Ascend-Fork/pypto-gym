# PyPTO-Pro 算子解剖（kernel 与 host）

> 本页讨论算子文件、tiling、实现契约和入口变体。
>
> 历史片段用于说明数据流。支持范围按实际目标工具链核对，片段须独立编译和运行验收。

## 1. 已实现算子的共性模式

**是什么**：四个样例共用一条 kernel 脊柱——模块级常量 → `@pl.jit` 函数（首参 `pld.Window`）→ `with pl.section_vector()` → tile 声明 → rank 算术 → 窗口视图 → 同步。

**为什么必须这样**：源侧「一通信对象持一 channel + 一 winOffset」收敛为「一窗口 + 偏移视图」：`pld.remote_ptr(win, tensor, peer)` 只给注册区**远端基址**，段内偏移由 `pl.addptr` 自加（`comm01` L40：region 按字节注册）。偏移算错即写进别 rank 的槽。

| 源侧共性（apace PUT） | PyPTO 对应物 | 锚点 |
|:---|:---|:---|
| 成员 `CollectiveComm<AllToAll, PUT, …>` | 无成员：`remote_ptr` 取视图 + `store`/`load` | `comm01` L41-L47 |
| 成员 `teamBarrier_` | `pld.barrier(win)` | `comm01` L44 |
| `udmaCtx_`/`CommContext` 注入 | kernel 首参 `win: pld.Window` | `comm01` L30 |
| 成员 `tilingData_`（`const *`） | 模块级常量，trace 期折叠 | `comm01` L21-L26 |

**结构片段（需当前版本编译与运行验收）**（`_ref/comm01_window_remote_view.py` L37-L51 摘录，historical-reuse）：

```python
me, nr = win.rank(), win.nrank()
peer, prev = (me + 1) % nr, (me + nr - 1) % nr
peer_slot = pl.make_tensor(pl.addptr(pld.remote_ptr(win, data, peer), me * SLOT_BYTES),
                           [R, C], dtype=DT)
pl.store(peer_slot, t, [0, 0])          # unilateral push: no peer participation
pld.barrier(win)                        # every rank pushed before anybody pulls
filled = pl.make_tensor(pl.addptr(pld.remote_ptr(win, data, me), prev * SLOT_BYTES),
                        [R, C], dtype=DT)
```

**后果**：偏移错 → 读自己的槽（恰为自身值，假通过）；漏 `barrier` → 读未落盘槽，静默精度错。

## 2. 算子文件骨架

源侧四类文件（tiling_data.h / qbmm kernel 头 / impl.h / `__global__` 入口）+ 四层依赖；PyPTO 压成**单文件四段** + 三层依赖（`torch.distributed` → `pld` → `pl` → 算子文件）。

| 段 | 职责 | `comm01` | `comm08` |
|:---|:---|:---|:---|
| ① 常量头 | 形状 / dtype / 槽字节 / 协议 | L19-L26 | L22-L26 |
| ② kernel | `@pl.jit` 体：视图、搬运、同步 | L29-L51 | L29-L77 |
| ③ host worker | dist 初始化 → 集合创建窗口并登记 memories → launch → 校验 | L54-L82 | L80-L108 |
| ④ spawn 入口 | 多进程拉起 | L85-L91 | L111-L116 |

两例分别展示 `comm01` 的多个注册区和直写屏障，以及 `comm08` 的单区划段和段间哨兵。多段写同一 peer 的方式见 §4.2。**硬约束**：体内禁 `assert`/`import`/`class`/`try`/`raise`（`F00001`），`comm01` L76-L78 的 `assert` 因此在 `worker`。

## 3. Tiling 结构与 host 填充

### 3.1 没有 tiling_data 结构体：三个参数通道

源侧三层 tiling 换成三条通道，契约从「字段顺序」变为「形参顺序 + shape/dtype 与注解一致」：

| 源侧层级 | PyPTO 载体 | 实例 | 生效期 |
|:---|:---|:---|:---|
| `CommTilingData`（5 字段） | 模块级 int 常量 | `R,C,SLOT_BYTES,DATA_BYTES`（`comm01` L21-L24） | trace 期折叠 |
| `QuantMatmulTilingData` | 张量 shape + `TileType(shape=)` | `[R,C]`、`[1,64]`（`comm08` L36-L41） | trace 期 |
| 算子级聚合体 | kernel 形参表顺序 | `(win,data,src,sc,mt,out_*)`（`comm08` L30-L34） | 调用期绑定 |
| dtype 变体 | `pl.jit(tiling_key=/datatype=)` + 启动键字典 | pyi L907；[constraints.md](../../pypto-pro-kernel/references/api/constraints.md) | 编译期特化 |

注解 `[R,C]` 传 `[R,2C]` 直接失败。

### 3.2 切分不变量与容量（公式预估，无实测数字）

| 不变量 | 公式 | 校验点 |
|:---|:---|:---|
| 槽字节 | `SLOT_BYTES = R × C × sizeof(dtype)` | `comm01` L23 = `R*C*2`（BF16） |
| 区域下界 | `DATA_BYTES ≥ nrank × SLOT_BYTES` | `comm01`：`1<<20 ≥ 2 × 2048` |
| 段偏移不重叠 | `off[k+1] ≥ off[k] + nrank × slot[k]` | `comm08` L23-L25：`0<4096<4608<8192` |
| 完整块与尾块 | `TileCnt = axisLen // TileSize`，`TailSize = axisLen % TileSize` | `TileSize > 0`，切分覆盖完整轴 |
| 尾块数 | `TailCnt = 1` 当 `TailSize > 0`，否则为 `0` | `axisLen = TileSize × TileCnt + TailSize × TailCnt` |
| 流水轮数 | `commTurn = TileCnt + TailCnt` | `pl.range(commTurn)` 逐块推进，rank 循环单独按拓扑定义 |
| 单 tile 字节 | `tileBytes = TileSize × nonSplitAxisSize × sizeof(dtype)` | 容量估算起点，不是整轴 |

Channel 的 UB scratch 按 [通道契约](communication.md#channel-ownership) 独立预留。窗口段重叠会写坏相邻对象，可用段前后哨兵检查（`comm08` L94-L106）。

**轴长怎么落到 PyPTO**：没有 `CommTilingData` 这类结构体，轴长就是 kernel 收到的张量形状（`pl.make_tensor(..., [axisLen, nonSplitAxisSize])`），`TileSize`/`TileCnt` 决定 `pl.range(commTurn)` 的切分，尾块靠 `set_validshape` 表达而**不额外传** `TailSize`/`TailCnt`。规模算错时的表现是：末轮读到未写槽或漏算尾部，静默不报错。

### 3.3 Host 实参与张量注解

入口由 Host 绑定窗口和已登记的缓冲。如果算法需要把同一注册段切成不同 dtype 的视图，由同一段表产生偏移与张量形状。注册、建链及关闭顺序见[通信机制](communication.md)。

## 4. Impl 契约

### 4.1 没有 Impl 类：契约三分

源侧 Impl 四件套换位：模板参数 → `pl.jit(datatype=/tiling_key=)`；`Init()` 8 步 → host `setup()`（准备同序memories → 集合create_window）；`Run()`/`Process()` → 体内 section 顺序；UB 线性分配（PUT 1056 B）→ `make_tile(addr=)` 与 scratch 手排。`UdmaCommWaitPolicy` 无对应物，原子信号协议/`wait_cross_core` 须手写并配对 drain。

**结构示意（非可运行代码）**：

```
with pl.section_vector():                # AIV 通信段
  TileType + make_tile(addr=0/0x1000/0x2000)     ← 地址线性、不回退
  ch = pld.channel(win, UB_X, peer=…)            ← AIV 通信段，控制流外简单赋值
  me/nr/peer/prev → 发布 store/write → drain/barrier → 消费 load
```

### 4.2 签名与体契约

- 首参固定 `win: pld.Window`，其后按 host 实参顺序排列、输出可写；注解即类型契约——字节区用 `pl.DT_UINT8` 声明并按字节切片（`comm01` L30 → L41）。
- 「实例化+Init+Run」搬到 host，体内只剩「取视图 → 搬运 → 同步」，**不得**建窗、注册、打印、断言。
- `pld.channel` 的 scratch、窗口形态、peer 和并发所有权见 [通道契约](communication.md#channel-ownership)。per-endpoint 的 peer 须为其他 rank，self 数据走本地路径。独立发布信号前须依照 [数据先于信号](communication.md#payload-before-ready) 证明写入顺序。

**结构片段**。按 Ascend C 同一 peer channel 搬运多个对象的语义组织。一个 AIV 独占该 peer 的 Jetty，`ws` 是 URMA 注册的连续 UINT8 区，两个字节偏移由段表给出，`src_a` 和 `src_b` 分别承载对应段的内容。

```python
ch = pld.channel(win, CHANNEL_UB, peer=peer)
remote_ws = ch.remote_ptr(ws)
ch.write(pl.addptr(remote_ws, OFF_A), src_a, submit=False)
ch.write(pl.addptr(remote_ws, OFF_B), src_b, submit=True)
ch.drain()
```

多个 AIV 共享该 Jetty 时，在写入前 lock，提交并 drain 后 unlock。两段都须完成后才能复用发送缓冲或发布后续 ready。

**验收**：cube 段算、vector 段收发不交叉；地址单调不重叠；校验只在 worker；发布 → `drain`/`barrier` → 消费不可换序。

## 5. 入口规则

### 5.1 同步路径的调度模式

涉及 AIC/AIV 互等或全核屏障时，须保证所有依赖的参与者可以得到调度。PyPTO 示例省略 `schedmode`，使用 `None` 的自动选择：JIT 检出 `sync_all()` 时使用 batch 调度（`1`），其余使用普通调度（`0`）。显式 `0` 会覆盖自动选择，在多流并发时可能死锁。按 PyPTO 的调度契约核对参与者与可用核预算。参见 [PyPTO JIT 调度](https://gitcode.com/cann/pypto/blob/master/docs/zh/guide/programming_guide/pro/development/compilation_and_execution/JIT_compilation.md)。

<a id="launch-configuration"></a>
### 5.2 启动括号的语义

形式为 `kernel[stream, block_dim, tilingkey]`（见 [启动约束](../../pypto-pro-kernel/references/api/constraints.md)）。
最小样例用 `[None, 1]` 在当前流显式启动 **1 个 block**。直接调用 `kernel(...)` 时，由运行时按
当前 Stream 的资源上限选择自动预算。显式与自动启动的观测见 [SIMT 启动探针](../../pypto-pro-kernel/references/api/simt.md#3-two-launch-brackets-omitting-the-second-does-not-default-it-to-1)。

**单 block 的适用范围**。最小探针为每 rank 的写入、信号和屏障安排了单一执行者。直接增加 block 数会重复发布并扰乱屏障计数。生产实现先核对 [实际执行流的 block 预算](../../pypto-pro-kernel/references/api/support.md#5-get_subblock_num-depends-on-whether-the-kernel-has-a-cube-section)，再按 job、窗口槽和 Channel 所有权分配工作。多 block 实现须验证所有 job 恰好提交一次，且同步的实际参与者与协议一致。

### 5.3 入口变体与签名

源侧 PUT 4 个 dtype 入口（体全同）、AG 1 个；PyPTO 用 `tiling_key`（启动第三下标给键字典）或 `datatype=` 特化，键须给全。签名固定「`win` → payload（`pl.Tensor`/`pl.Ptr`）→ 输出」；`comm08` 9 参（L30-L34、L90）对上源侧 7 参（`CommContext*` + 5×`GM_ADDR` + 按值 tiling）。

**验收汇总**。混合核互等路径保持默认 `schedmode`，按 §5.2 检查启动参数。首参使用 host 创建的 `pld.Window`，kernel 体使用设备侧 API。发布、跨核事件和消费者等待须对应，按传输协议处理完成和 drain。

## 6. AllGather 变体与 CCU 变体

### 6.1 AllGather：无 FragmentTensor 的等价写法

源侧 `FragmentTensor<…>` 把离散 GM 段拼成虚拟 Tensor，`ResolveTileCtx` 把 tile 映射到
`dependTileIdx`。PyPTO 可以按底层布局直接构造视图。本例在同一缓冲区中按 rank 顺序存放紧密行块，
`SLOT = BM * K * sizeof(dtype)`，来源 `r` 的字节偏移为 `r * SLOT`。所有槽均就绪后，
可用单个 `[nr * BM, K]` 连续视图按 tile 读取，也可用下面的逐槽循环。
槽间含 padding、穿插其他对象或各段位于独立缓冲区时，使用每段实际基址和形状构造视图。

**结构片段（需当前版本编译与运行验收）**（`_ref/comm12_split_axis.py` L46-L52 摘录，M 轴行块聚合，historical-reuse）：

```python
for r in pl.range(nr):                              # 行块聚合：一次写各 rank 的 me 槽
    base_r = pld.remote_ptr(win, data, r)
    pl.store(pl.make_tensor(pl.addptr(base_r, me * SLOT), [BM, K], dtype=DT), tr, [0, 0])
pld.barrier(win)
mine = pld.remote_ptr(win, data, me)
for r in pl.range(nr):
    pl.load(tr, pl.make_tensor(pl.addptr(mine, r * SLOT), [BM, K], dtype=DT), [0, 0])
```

无论使用连续视图还是逐段视图，读取前先确认对应生产者已发布数据，复用槽地址前等待旧访问完成。
离散写逐段调用 `Channel.write`。需要成批发布时，用 `BufferChannel.write` 逐段追加，按缓冲容量分批 `submit`，按协议完成 `drain`。每段都要核对请求所有权和完成顺序。跨核依赖用 `set_cross_core`/`wait_cross_core`，按 [事件配对规则](communication.md#cross-core-event-ids) 分配 ID。跨 rank 的原子信号、`write_notify` 和批量完成见 [通信与同步](communication.md#synchronization)。

### 6.2 CCU 变体：当前不可表达

源侧 `Hccl<HCCL_SERVER_TYPE_CCU>` 变体用 `InitV2(GetHcclContext<0>(), mc2InitTiling)` 取框架注入上下文，无 `__global__` 入口、不支持直调，与 UDMA 复用同一个 `QuantMatmulMxKernel` 只换 `CommPolicy`。PyPTO 无 `Hccl<>`/`GetHcclContext`/`mc2CcTiling`，也无框架注入入口形态。

## 7. 与 Ascend C 的差异与 Checklist

差异三处。文件与 tiling 组织映射到 host、kernel、校验与编译期参数。构造期绑定 winOffset 的 `CollectiveComm<…>`/`TeamBarrier` 对应窗口视图和显式同步。Ascend C 的 `__global__` 和 `CreateDeviceContext` 对应 PyPTO kernel 启动及 host 的窗口生命周期。

**集成检查**。检查 `pld.Window`、block 预算与所有权、窗口偏移及槽边界、发布与完成顺序。host 侧 worker 校验结果。使用跨引擎 `sync_all` 时核对两侧参与。

窗口与信号见 [通信契约](communication.md)，计算见 [计算接口](compute.md)，host 流程见 [开发指南](development-guide.md)。实验设计见 [MC2 策略草稿](../../pypto-pro-kernel/references/knowledge-cards/index.md#draft-items)。
