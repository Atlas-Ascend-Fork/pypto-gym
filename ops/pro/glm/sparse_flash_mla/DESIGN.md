# sparse_flash_mla 设计说明

> 算子本体：`op_kernel/sparse_flash_mla.py`；参考实现与精度判据：`tests/assets/`。
> 运行平台：Ascend 950DT（`Ascend950DT_9572`，`NpuArch=3510`），cube 28 核 / vector 56 核。

## 1 计算阶段划分

一个工作项处理一条 Query 的 64 个 head，沿稀疏 Key 轴逐块累加：

| 阶段 | 内容 | 位置 |
| :--- | :--- | :--- |
| 索引与 KV 搬运 | 读取索引，按相邻两项的安全地址升序发 pair-DMA | Scalar / MTE2 → UB raw |
| KV 转排与提交 | 16 行片段转 NZ；同一块同时服务 K 和 V | Vector → UB staging → MTE3 → L1 |
| QK | `[64,512] × [512,128]`，FP32 Score | MTE1 → L0A/L0B → Cube → FIXP → UB |
| mask 与 exp | 有效前缀、索引合法性 mask；累计 FP32 分母，生成 BF16 P | Vector → MTE3 → L1 P |
| PV | `[64,128] × [128,512]`；8 条输出列累计 FP32 结果 | MTE1 → Cube / L0C |
| 写回 | 最后一块后归一化，生成 BF16 out 与 FP32 LSE | FIXP → UB → MTE3 → GM |

相邻索引排序后，mask 使用同一物理顺序；重复索引仍是两个有效位置。K 与 V 共用同一份
L1 KV，避免 QK 与 PV 分别 gather。

## 2 核间切分策略

- 工作项为一条 Query，Cube 核按 `block_idx, block_idx+block_num, ...` 轮转分配。
- 一组 Cube 对应两个 AIV：gather 时各处理 64 个 Key，Score/softmax 时各处理 32 个 head。
- `DualModeSplitM` 将 Cube 的行维结果交给两个 AIV；这与 gather 沿 Key 的拆分是不同的轴。
- 每条 Query 独立写 out/LSE，无跨 Query 归约。跨 Query 预取只服务同一核后续负责的工作项。

## 3 核内切分策略

### 3.1 基本块的选择

Key 块固定为 128，TopK=2051 对应 16 个满块和 3 项尾部。QK 沿 512 维归约拆成 8 段
K64，PV 沿 512 维输出列拆成 8 条 D64。P 进入 L0A 一次，供 8 条 PV 输出列复用。

尾部只 gather 3 行；`_pack_key_value_tail` 用 3 行数据与 13 行补零构成 16 行片段，Cube
有效 Key 尺寸取 16，逻辑 mask 仍只保留 3 项。极短有效长度使用保留的 FP32 路径。

### 3.2 核内 Buffer 划分

TopK=2051、Key 块 128 时：

| Buffer / 区域 | 大小 | 说明 |
| :--- | ---: | :--- |
| L1 `shared_input` | 3 × 128 KiB | KV 三槽，QK/PV 共用物理地址 |
| L1 `query_local` | 64 KiB | 当前 Query，跨全部 Key 块复用 |
| L1 `shared_p` | 2 × 16 KiB | BF16 概率双槽 |
| L0A / L0B | 各 64 KiB | 各 4 槽，QK/PV 分时使用 |
| L0C QK | 32 KiB | `[64,128]` FP32 Score |
| L0C PV | 8 × 16 KiB | 8 个 `[64,64]` FP32 累加器 |
| UB / 每 AIV | 地址高水位 258624 B | Score 双槽、结果、输出、raw/staging、索引与预取区 |

L1 合计 480 KiB；L0C 合计 160 KiB。上述值由显式地址与形状计算，不含编译器临时区。
UB 区域按 64 字节对齐。额外 raw 在块内预取与跨 Query 预取之间按生命周期复用。

### 3.3 寄存器布局

VF 按 64 个 FP32 lane 处理 Score，按 128 个 BF16 lane 搬运 KV 行片段。
`_gather_key_value_rows` 保留 16 次索引读取和 8 次 pair-DMA 的静态顺序，避免收成串行
标量循环。`_accumulate_value_stripe` 按固定列偏移调用 8 次，分别持有 `acc20..acc27`；
这些累加器跨 Key 块存活，最后一块才通过 FIXP 写出。

KV 转排和概率打包的 `post_update` 写入保留在所属 VF 行循环中。VF 子函数按值接收 Tile
指针，在子函数内递增不会更新调用者的指针；这类带地址状态的写入不能直接抽成公共 VF。
普通无此副作用的阶段函数仍可复用。

当前 CANN 9.3 的 SIMD VF helper 只支持空返回，且 VF 内不允许普通 Python inline
helper。短查询的四路权重、softmax 的掩码及其消费者保留在同一 VF，避免为拆分增加
UB 暂存与同步。主 kernel 则保留静态 Buffer 声明和完整跨核事件顺序，便于检查所有权；
长参数调用按数据用途分组排版，参数顺序及设备操作保持一致。

## 4 接口选择

- 一个文件提供公开 `sparse_flash_mla` wrapper、Vector 函数构建与 Cube/Vector kernel 构建。
- kernel 构建按 T1/T2、索引宽度和缓存策略特化；形状在 Python 闭包中成为编译期常量。
- host wrapper 将索引行补齐到 128 的倍数，额外位置填 −1；有效长度保持在设备侧。
- 缓存键包含原始索引宽度，区分补齐后同形状但尾块不同的输入，如 2051 与 2052。
- 默认 worker 数由 `get_platform_info().core_num` 获取；out/LSE 可由调用方提供复用。
- 元数据检查只读取 Host 可见的 shape/dtype/device/stride，不读取索引或长度的设备数值；错误在启动前显式抛出。
- 设备阶段函数保留 Tile/TileGroup 位置参数；静态缓冲声明与跨核事件在 JIT 主函数中显式组织，按设备程序 的依赖关系审阅。

## 5 流水设计

### 5.1 启动与稳定迭代

启动先准备 KV0 并执行 QK0。稳定迭代 b 时，Vector 准备后续 KV 并处理 Score(b)，
Cube 先执行 QK(b+1)，再等待 P(b) 并执行 PV(b)。Score/P 双槽让两类计算单元处理不同块。
`_commit_key_value_half` 统一当前块与预取块的 UB→NZ→L1 提交。

### 5.2 同 Query 预取

对 KV 长度 64K、128K、256K、512K，先将未来块的 part0 收集到额外 raw，待目标 L1
槽释放后再转排提交。这样可将稀疏读取与当前块的计算重叠，同时避免提前覆盖 PV 所需的 KV。

### 5.3 跨 Query 预取

六档均使用跨 Query 预取：在 block14 发起下一 Query 首块 part0 的 raw 收集，block15
等待旧 PV14 释放对应 L1 槽后提交；其余部分依原流水补齐。下一 Query 仍由同一 Cube 核负责。

### 5.4 同步

ready 事件保护数据已到达，free 事件保护旧消费者已结束。KV 槽到 PV 最后一次 L1 读取
结束才可复用；Score 槽到 softmax 读完才释放；P 槽到 PV 装载后释放。跨核事件分别保护
KV、Score、P 和最终结果，tile group 的 `auto_mutex` 保护对应片上搬运。局部 VF 在布局
转换与读写交接处保留内存屏障。
