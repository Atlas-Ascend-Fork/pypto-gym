# PyPTO-Pro 计算原理与接口

> Cube MMAD、Tile 布局、分段累加、量化与出口阶段。API 依据为 [PyPTO 的 `language/_api.py`](https://gitcode.com/cann/pypto/blob/master/python/pypto_pro/language/_api.py)。下文的历史片段用于解释数据流，其编译和设备运行状态单独标注。

## 1. 计算原理：Cube 核 MMAD 流水

**是什么**：四段流水 —— GM → L1(`Mat`) → L0A(`Left`)/L0B(`Right`) → L0C(`Acc`) → 出口。`load` 落 `Mat`、`move` 落 `Left`/`Right`、`matmul(_acc)` 出 `Acc`；出口或 `store` 直写 GM（fixpipe 转换），或 `move(acc_to_vec_mode=)` 交 `Vec` 加工。

**为什么**：三个 L0 区是 MAC 专用输入/输出，FP32 累加态只有 L0C 能保持；一次 MMAD 只吃一块 K，多段 K 须在 L0C 累加后一次搬出。

**写法与后果**：手写四段，或用语法糖 `pl.gemm(acc, l1a, l1b, l0a=, l0b=, splitk=, init=, bias=)`。L0 归属由入参声明，`splitk` 是 K 步长（`SK=64`、`K=256` 时共 4 段），`init=False` 续累加。当前 `pl.gemm` 展开不设置 `AccPhase`，对应的 `store` 或 `move` 也省略 `phase`。单边配置 `STPhase` 会等待生产端未设置的 unit flag。手写 unit flag 的配对规则见 §4。多段全用 `matmul` 会覆写，`Vec` 当矩阵乘输出会报 **F00007**。

历史结构片段（当前提交待编译运行；`_ref/ex_gemm_multicore.py` `cube_band`，资源声明略）：

```python
a_tile, acc = a_g.next(), acc_g.next()
pl.load(a_tile, a, [row_base, 0])
pl.gemm(acc, a_tile, b_g.current(), l0a=l0a, l0b=l0b, splitk=SK, bias=bias_g.current())
pl.move(shared_v.next(), acc, acc_to_vec_mode=pl.AccToVecMode.DualModeSplitM)
```

## 2. 计算接口清单与 Tile 空间

| 区 | MemorySpace | 单槽逻辑字节（按实际 tile 形状） |
|:---|:---|:---|
| L1 | `Mat` | A/B 各按自身在 Mat 中的形状乘元素字节数，合计同时分配的操作数和其他 tile |
| L0A | `Left` | `M_b·K_b·sizeof(A)` |
| L0B | `Right` | `K_b·N_b·sizeof(B)` |
| L0C | `Acc` | `M_b·N_b·sizeof(acc_dtype)` |
| UB | `Vec` | 每个 Vector tile 按其形状乘元素字节数，并计入 scratch |

| 接口（`pl.`，签名取自当前_api.py） | 语义 | 关键约束 |
|:---|:---|:---|
| `matmul(dst, lhs, rhs, bias=None, /, *, phase)` | 覆盖写 C 块（等价累加序号 0） | `dst`∈`Acc`、`lhs`∈`Left`、`rhs`∈`Right` |
| `matmul_acc(dst, acc, lhs, rhs, /, *, phase)`；`matmul_mx(_acc)` | 在 `acc` 上续累加；MX 版多 `scale_a=`/`scale_b=` | `dst`/`acc` 同址 |
| `gemm(acc, l1a, l1b, /, *, l0a, l0b, splitk, init, bias)` | 四段流水语法糖 | 无 `phase`；收窄 tile 需 `compact`/`set_validshape` |
| `load`/`store`/`move`；`make_tile_group`/`make_tensor`/`addptr`；`cast`/`add`；`sync_all`/`wait_cross_core` | 搬运、出口、视图、VF 算术、跨核同步 | `store` 带 `atomic`/`phase`，`move` 带 `acc_to_vec_mode=`；组取槽 `.next()`；归约只在 `Vec` |

**硬规则（写死）**：`pl.matmul(dst, lhs, rhs)` 的 `dst` 必须在 `Acc`、`lhs` 在 `Left`、`rhs` 在 `Right`；任一越区前端直接报 **F00007**，不进入 codegen。kernel 体内也不能写 `assert`/`import`/`class`/`try`/`raise`（**F00001**）：校验放 host——`comm11` 的 `assert` 在 `worker`。

> `comm11`/`comm12` 的 tile 全声明在 `Vec`，`matmul` 照抄会被 **F00007** 拒绝，须改 `Mat`→`Left`/`Right`→`Acc`。

## 3. Kernel 组织模式：计算 kernel 骨架

源的 `QuantMatmulMxKernel` 是组合模式：kernel 类持有 `BlockMmad` + `BlockScheduler` + `CommPolicy`，逐 tile `WaitTile`；PyPTO 无模板策略注入，对应物是 `@pl.jit` kernel 内的「声明资源 → 段循环 → 出口」。

| 源概念（apace/Blaze） | PyPTO 对应物 |
|:---|:---|
| `BlockMmad`（GM→L1→L0A/L0B→L0C） | `Mat`/`Left`/`Right` 的 `make_tile_group` + `load`/`move`/`gemm` |
| `BlockScheduler` 逐 tile；`splitKNum`；`l1Params` | `pl.range` + `pl.get_block_idx()` 切核；调用侧段数（不校验）；`make_tile_group(depth=, mutex_ids="auto")` |

在 `section_cube` 内取 `a_l1/b_l1`、`l0a/l0b` 的槽，经 `load`/`move` 搬入 Cube 操作数。首段用 `matmul`，其余用 `matmul_acc`，完成后搬出结果。双缓冲按 `depth`/`mutex_ids` 管理槽位，启用 unit flag 时逐个 Acc 槽核对 §4 的配对规则。手写示例见 [PyPTO的 Cube 计算进阶](https://gitcode.com/cann/pypto/blob/master/docs/zh/guide/programming_guide/pro/development/advanced_programming/cube_computation_advanced_usage.md)。

<a id="acc-phase-pairing"></a>
## 4. 分段累加与等待编排（对应 MatmulMode）

**是什么**：源用 `MatmulMode`（REMOTE/LOCAL/DEFERRED_SYNC）+ mmad 第 8 参累加序号 + `splitKNum`；PyPTO 拆成两件互不相干的事：**累加语义**由 `matmul`（首段重写）/`matmul_acc`（续累加）决定，**流水阶段**由 `AccPhase`/`STPhase` 决定（硬件 unit-flag，不改变算什么）。

**映射**：LOCAL 前置 = 先算本卡段再等 flag 续远端段；DEFERRED_SYNC = per-tile 本卡驻留 L0C → wait → 远端累加 → 单次 fixpipe。wait 必须夹在 self 段之后、远端段之前：提前丢掩盖收益，漏则读脏数据。段数与来源数不匹配 → C 不输出或静默错；phase 只配一侧 → 挂死；wait/set 不配对 → 死锁，末尾须补 drain（位掩码去重需手写）。

**Unit flag 配对**。同一 Acc 槽使用手写 phase 时，中间计算设 `AccPhase.Partial`，末次写入设 `AccPhase.Final`。一次搬出直接用 `STPhase.Final`，多次搬出则中间用 `STPhase.Partial`、末次用 `STPhase.Final`。只有一个 K 段时，首个 `matmul` 就用 `AccPhase.Final`。复用槽前要完成末次搬出。用 `pl.gemm` 或无 phase 的手写计算时，两侧均省略 `phase`。

**规格**：跨核事件按同步模式和执行侧使用 [事件配对规则](communication.md#cross-core-event-ids)。用 `pl.system.sync_all` 做 MIX 设备内同步时，Cube 与 Vector 的对应参与者须同序到达。

历史结构片段（当前提交待编译运行；`_ref/comm11_compute_first.py`：计算先行 + FP32 增量归约）：

```python
for r in pl.range(nr):                      # 自己的段直发每个 peer，无重排
    base_r = pld.remote_ptr(win, data, r)
    pl.store(pl.make_tensor(pl.addptr(base_r, me * SLOT), [M, K], dtype=DT), tc, [0, 0])
pld.barrier(win)                            # 跨 rank 就绪再读
mine = pld.remote_ptr(win, data, me)
pl.load(t_r, pl.make_tensor(pl.addptr(mine, 0), [M, K], dtype=DT), [0, 0])
pl.cast(acc, t_r)                           # 首段作初值，不另清零
for r in pl.range(1, nr):
    pl.load(t_r, pl.make_tensor(pl.addptr(mine, r * SLOT), [M, K], dtype=DT), [0, 0])
    pl.cast(t_f, t_r); pl.add(acc, acc, t_f)
pl.store(out, acc, [0, 0])
```

## 5. Layout / Scale / L2 Cache 约定

| 对象 | 布局/空间 | 说明 |
|:---|:---|:---|
| A / B | `Mat` → NZ `Left` / ZN `Right` | `Mat` 的源布局与转置按实际 `move` 或 `gemm` 路径选择 |
| C | NZ `Acc` → ND 的 `Vec` 或 GM | 这是 NZ→ND 写出路径，其他可用出口组合按目标接口核对 |
| Bias | `Mat` → ND `Bias` | 用 `pl.move` 搬入，bias dtype 需与 Acc 一致 |

Cube 操作数和结果布局见 [PyPTO matmul 契约](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/SIMD-API/cube_computation/matmul.md)。

- **MX Scale**。A/B 沿 K 每连续 32 个元素共享一个 FP8 E8M0 系数，`ScaleLeft`/`ScaleRight` 的逻辑 shape 分别为 `[M, K/32]` 和 `[K/32, N]`。按官方 MX 布局，操作数 K 须为 64 的倍数。若输入按 K 补齐，取 `G = CeilDiv(K,64)`，对齐后 K 为 `64*G`，GM 系数按 `[M, G, 2]` 和 `[G, N, 2]` 包装。ScaleA、ScaleB 分别随对应操作数的实际 K 片段和布局分发，只有使用完整 B 的路径才按完整 B 分配 ScaleB。正确性检查应让同一 64 元素区间内的两个系数不同。[PyPTO MX 接口与示例](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/SIMD-API/cube_computation/matmul_mx.md)
- **L2**。通过 `load`/`store` 的 `l2_cache_mode` 指定缓存提示。按目标的缓存行粒度、数据布局和原子写契约检查对齐与缓存策略。
- **出口及数值契约**。按目标版本的 [store 接口](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/SIMD-API/memory_data_movement/store.md) 和 [move 接口](https://gitcode.com/cann/pypto/blob/master/docs/zh/api/pro_api/SIMD-API/memory_data_movement/move.md) 核对源和目标空间、布局、dtype、量化参数及 `acc_to_vec_mode` 的组合。用能区分转换、舍入和漏乘的输入，在原精度要求下逐元素验证。目标相关的 scale 精度和写出路径记录见 [Fixpipe 实测](../../pypto-pro-kernel/references/api/fixpipe.md)，按记录的环境和探针范围引用。

<a id="memory-budget"></a>
## 6. 片上容量预算

按内存空间分别核算。每个 TileGroup 的占用按物理单槽字节乘已分配槽数估算，纳入 padding、
对齐和实际 dtype。在每个空间对同时驻留的 TileGroup、独立 tile 和 scratch 求和，取各阶段峰值。
手工排址还要检查对齐空洞、重叠和最高地址。

用 JIT 解析的目标架构调用 `pypto_pro.runtime.platform.get_memory_limit(arch, space)` 做规划，
再用目标工具链的 tile 声明校验确认可用上限，含 SIMT 时另核对启动预留。查不到有效上限时记
`CapacityUnknown`，用生成声明或目标探针补证据。查询值与声明校验值的区别、版本及历史探针见
[Tile 容量验证记录](../../pypto-pro-kernel/references/api/memory-limits.md)。

## 7. FragmentTensor（AllGather 场景）

**源侧是什么**：`FragmentTensor<Dims, MaxCnt, LayoutFactory, T>` 沿 split 轴把离散 GM 段拼成虚拟 Tensor，`Slice` 零搬运返回子视图，`FragmentSliceCopy<isScatter>` 逐段 gather/scatter；配 `HEAD/MAIN/TAIL` 与 `ResolveTileCtx` 把 tile 映射到 `dependTileIdx`。

**PyPTO 布局选择**。发布时，用 `pld.remote_ptr(win, data, r)` 取目标 rank 的窗口基址，再用
`pl.make_tensor(pl.addptr(base_r, me * SLOT), [BM, K], dtype=DT)` 写入本 rank 的槽。
此处基址类型为 `DT_UINT8`，`SLOT = BM * K * sizeof(dtype)` 是字节步长。

- **紧密布局**。同一缓冲区内，各来源的等形状紧密行块按 rank 顺序落在 `r * SLOT`。所有槽均就绪后，
  一个 `[nr * BM, K]` 连续视图即可表示按 rank 拼接的 A。实际 `load` 可基于该视图按片上 tile 容量切分。
- **离散布局**。槽间有 padding、穿插其他对象，或各段来自独立缓冲区时，按每段的真实基址和形状构造视图，
  分段搬运。复用或更新槽地址前，先等前一轮访问完成。

**后果与缺口**：无 fragment 容器、无批量遍历 API 与 `MAX_FRAGMENT_COUNT`，段数与地址表手写。当前窗口路径须用固定版本探针验证，不能沿用旧connect失败结论。

**历史结构示意**。以下片段取自 `_ref/comm12_split_axis.py` 的 M 轴行块聚合，用于说明按 rank 寻址和逐段搬运。字节步长对应 `DT_UINT8` 基址。原文把 `tr`/`tb`/`tc` 声明在 `Vec`，其中的 `pl.matmul` 会被 **F00007** 拒绝。实现时按 §1 的内存空间约束组织矩阵乘，并按 [窗口布局](communication.md#window-layout) 核对远端视图和发布顺序。

```python
for r in pl.range(nr):                      # 一次写各 rank 窗口里的 me 槽
    pl.store(pl.make_tensor(pl.addptr(pld.remote_ptr(win, data, r), me * SLOT),
                            [BM, K], dtype=DT), tr, [0, 0])
pld.barrier(win)
mine = pld.remote_ptr(win, data, me)        # 读侧按 r*SLOT 逐段取回
for r in pl.range(nr):
    pl.load(tr, pl.make_tensor(pl.addptr(mine, r * SLOT), [BM, K], dtype=DT), [0, 0])
    pl.matmul(tc, tr, tb)                   # 原文写法：tr/tb/tc 在 Vec → F00007，须换 Left/Right/Acc
    pl.cast(tf, tc); pl.store(out, tf, [r * BM, 0])
```

## 8. 排错速查

| 症状 | 可能原因 | 检查方法 |
|:---|:---|:---|
| `F00007` | `matmul` 操作数越区 | `dst`∈`Acc`、`lhs`∈`Left`、`rhs`∈`Right`（§2）；`Vec` 不能当输出 |
| `F00001` | kernel 体内有 `assert`/`import`/`class`/`try`/`raise` | 移到 host 侧 `worker` |
| `F00008` | 跨核事件 ID 字面量越界 | 字面量取 `0..15`，动态 ID 按 [模式和执行侧](communication.md#cross-core-event-ids) 生成 |
| 挂死 | `AccPhase`/`STPhase` 只配一侧；`sync_all` 只调一侧 | 末次写 `Final` 配末次搬出 `Final`；两侧各一次 |
| C 只有末段对 / 全 0 / 量化结果偏差 | 分段误用 `matmul` 覆写，或 MX 系数缺失、错组、错片 | 首段 `matmul`、余 `matmul_acc`；分别按 A、B 的实际 K 片段检查 32 元素分组及 GM 包装 |
| 偶发精度错 | 换址前缺 wait、跨 rank 缺 `pld.barrier` | 先 wait 再消费；`barrier` 的 `flush_store` 占 event id 0 |
| 尾块错 | 未 `set_validshape`，收窄 tile 未声明 `compact=1` | 补 `compact=1` 并重放 validshape |

## 9. 与 Ascend C 的差异、能力缺口与 Checklist

| 维度 | Ascend C（apace/Blaze） | PyPTO-Pro |
|:---|:---|:---|
| K 累加段数 / fixpipe 时机 | tiling `splitKNum` + kernel 内校验；`BlockMmad` 内部触发 | 调用侧段数（不校验）；显式 `store`/`move`，手写启用 unit flag 时按 §4 配对 |
| 通信等待注入 | `CommPolicy::WaitTile(tileIdx)` 编译期绑定 | `wait_cross_core` / atomic_load + while/nop 信号协议手写门控 |
| 尾块 / 离散段 / 核配比 | `UpdateTailTile`；`FragmentTensor`；`KERNEL_TYPE_MIX_AIC_1_1`（禁 `__schedmode__`） | `set_validshape`+`compact=1`；逐段视图（§7）；`section_cube`/`section_vector` |

**当前能力缺口**。无策略注入与 fragment 容器，需显式管理 wait/set、完成条件和 drain。按目标 PyPTO/CANN 版本、设备拓扑及项目调度规则验证窗口路径，记录实际初始化错误和同条件复测结果。已有双 rank 检查的范围见 [通信验证](communication.md#communication-validation)。

**集成检查**。操作数在 `Left`/`Right`，输出在 `Acc`。手写时按首段覆盖、其余段累加的顺序组织，启用 unit flag 时核对配对。Cube 侧计算并执行 `store` 或 `move`，经 `move` 交接的结果由 Vector 侧消费。使用跨引擎 `sync_all` 时核对两侧参与。窗口字节步长对应 `DT_UINT8` 基址，启动参数见 [算子入口](operator-anatomy.md#launch-configuration)。

计算链的性能实验入口见[性能采集](profiling-and-tuning.md)，算子依赖见[融合编排](fusion.md)。


搬运正确性：手写load/store时必须检查生成代码的MTE2→MTE3依赖；auto_mutex不能据名字推定已插入全部pipe依赖。本次最小通信示例在补显式sync_src/sync_dst后精确比较通过。矩阵乘和量化布局仍按具体dtype、shape、phase独立验收，通信测试不证明计算路径已通过。
