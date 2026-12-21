# MLA Prolog V3 设计说明

算子面向 Ling 3.1 Flash 的非量化 BF16 MLA 前处理。Host 包装负责输入校验、形状展平、分配输出与工作区，以及设置 launch 参数，随后调用一个混合 Cube/Vector 的 JIT kernel。gamma 和 sin/cos 在 kernel 内转成 FP32 参与计算。 [算子实现](op_kernel/mla_prolog_v3_impl.py#L797) · [调用契约](README.md)

## 1 计算阶段划分

固定 128 个 head，CQ 特征宽 1536，KV 特征宽 512，每个 head 的 QC 和 QR 分别宽 128 和 64。矩阵乘使用 FP32 累加。

| 阶段 | 单元 | 计算与交接 |
| --- | --- | --- |
| CQ 下投影 | Cube | `[T,He] × [He,1536]` 写 FP32 `cq_raw` |
| KV/KR 下投影 | Cube | `[T,He] × [He,576]` 写 FP32 `dkv_raw` |
| CQ RMSNorm | Vector | 对 1536 列归一化并乘缩放，写 BF16 `c_q` 给上投影 |
| KV/KR 后处理 | Vector | 前 512 列做 RMSNorm 并乘缩放，后 64 列做 RoPE，按 cache 槽位原地写回 |
| CQ 上投影 | Cube | `[T,1536] × [1536,24576]`，每个 head 得到 QC128 与 QR64 |
| Query RoPE | Vector | 读取 FP32 QR，旋转后写 BF16 `query_rope` |
| UK | Cube | 每个 head 用 BF16 QC 做 `[T,128] × [128,512]`，写 BF16 `query` |

默认入口把上投影的 BF16 与 FP32 结果分别写入 GM。UK 读取 BF16 的 QC 列，Vector 从 FP32 结果只读取 QR 列。显式 QR 融合入口用 FIX 把包含 QR 的 FP32 块直传同核组 UB。 [上投影写回与直传](op_kernel/mla_prolog_v3_impl.py#L478) · [UK](op_kernel/mla_prolog_v3_impl.py#L595)

## 2 核间切分策略

### 2.1 分轮和任务分配

Host 按可用 AIC/AIV 配额选择混合核组数，每组为 1 AIC 和 2 AIV。T<1024 执行单轮；T≥1024 每轮最多 2560 行。每轮内部使用 `m_blocks = ceil(rows_in_round / MRows)` 个 M 块，满轮包含 20 个 M128 块。输入、公开输出和 cache 索引用全局 token 行号，临时结果用轮内行号。公开返回归一化 CQ 时，上投影直接读 CQ 的全局行。 [核组配额](op_kernel/mla_prolog_v3_impl.py#L68) · [轮内调度](op_kernel/mla_prolog_v3_impl.py#L925)

- 下投影把 `(N 块或合组, M 块)` 线性编号，由 Cube 按核号跨步领取。单块宽 64 列。CQ 共 24 个 N64 块，KV/KR 共 9 个。默认从 3 个 M 块起使用 CQ 1×3 和 KV/KR 1×2，在 T≥8192 时 KV/KR 满轮改用 1×3。1×2 路径最后的 KR 用单独 N64，默认短尾轮回到单块。
- 默认上投影在 T≤64 用单块，65≤T<1024 用 1×2，T≥1024 用 1×3。小 T 一次发布全部 head，大 T 每次发布 16 个 head。大 T 的合组任务在每批内先推进 N，再推进 M。
- CQ 和 KV/KR 后处理按 token 跨 AIV 分配。默认 Query RoPE 的工作项为一个 token 的 16 个 head。UK 的工作项为一个 head 和一组 M 块，小 T 每组 1 块，大 T 每组最多 4 块并共用权重。

### 2.2 显式上投影入口

`mla_prolog_v3_split_m` 在每轮给各核组分配连续行区间，再以 16 或 32 行为一个局部 tile 计算所有 head，交给组内两个 AIV，UK 仍在本轮上投影完成后运行。`mla_prolog_v3_up_macro` 可显式选 1×2/1×3 与 K64/K128 子步，受大小 T 路径约束。`mla_prolog_v3_cv_qr` 使用大 T 的 1×3、K128 路径，在同一核组内发布两个 head 的 QR。 [按头调度](op_kernel/mla_prolog_v3_impl.py#L623) · [Split-M](op_kernel/mla_prolog_v3_impl.py#L748) · [公开入口](README.md)

## 3 核内切分策略

### 3.1 基本块的选择

| 路径 | GM 到 L1 | L0 子步和写回 |
| --- | --- | --- |
| 下投影单块 | A/B 按 K512 预取到双槽 | N64、K128，尾窗以有效 K 数计算 |
| 下投影 N 合组 | A/B 按 K256 双缓冲 | 一份 L0A 喂 2 或 3 个 N64，分别累加 |
| 普通 CQ 上投影 | B 按 K256 读入，M≤32 时 CQ 整个 K1536 常驻 L1，其他情况 A 按 K256 | M≤64 时 N256/K64，M128 时 N128/K128；M≥64 预取下一窗 B |
| 合组 CQ 上投影 | A 按 K256，B 按 K256 双缓冲，B 宽为 256 或 384 | L0A 共用，分别累加 2 或 3 个 N128 |
| UK | 载入一个 head 的 `[128,512]` 权重供组内 M 块复用 | K128，依次写出四块 N128 |

`MRows` 取 16、32、64 或 128，覆盖实际行数。尾块按实际有效 M 写回。L0C 使用 `compact=0` 保留物理 Tile 行距，避免短尾写回时跨列块读错位置。 [单块与合组下投影](op_kernel/mla_prolog_v3_impl.py#L336) · [上投影](op_kernel/mla_prolog_v3_impl.py#L425)

### 3.2 核内 Buffer 划分

| 存储 | 主要缓冲与生命周期 |
| --- | --- |
| L1 | 下投影的 A 双槽地址为 0/393216，B 双槽为 131072/262144。合组上投影的 B 宽槽和下投影地址重叠，切换前排空 Cube 流水 |
| L0A/L0B | 左右操作数分别使用 Tile Group 槽位轮转，由 mutex 约束读写。合组上投影的 K64 实现使用四个 L0B 槽 |
| L0C | 合组任务的三个累加器起址 0/65536/131072，M128×N128 的 FP32 有效数据每块 64 KiB |
| UB | CQ/KV 的 BF16 整行打包区与默认 Query RoPE 输出区共用地址 81920、mutex 12。默认 Query RoPE 的 FP32 QR 源数据与 BF16 sin/cos 各用双槽 |
| QR 直传 UB | 每个 AIV 接收两块 `[64,128]` FP32，起址 98304/131072。BF16 sin/cos 按半块搬运，输出按两个 head 打包 |

GM 临时 Tensor 在 Host 端按轮上限分配一次。关闭 `query_norm_flag` 时，满轮的 `cq_raw`、`dkv_raw`、`c_q`、`qcqr`、`qcqr_f32` 合计 **388.125 MiB**。QR 直传时，末项缩为 96 KiB 的参数占位，合计约 **148.22 MiB**。这些数字只计上述临时 Tensor。 [片上分配](op_kernel/mla_prolog_v3_impl.py#L828) · [GM 分配](op_kernel/mla_prolog_v3_impl.py#L1236)

### 3.3 寄存器与向量数据

CQ RMSNorm 将 1536 维分成两个 12×64 片段做平方和，再归约为每行 RMS。KV RMSNorm 处理 8×64。两路 gamma 和 sin/cos 以 BF16 从 GM 搬到 UB，VF 用 `UNPK_B16` 读取并转成 FP32。归一化、逐列权重乘法、缩放和 RoPE 保持 FP32 运算，写回前打包成 BF16。RoPE 从相邻偶数、奇数列取值，输出按两个半区排列。默认 Query RoPE 一次打包 16 个 head，片上路径按有效半块行数打包两个 head。 [Vector 函数](op_kernel/mla_prolog_v3_impl.py#L121)

## 4 接口选择

实现使用一个模块级 `@pl.jit`。TilingKey 决定大小 T 路径、物理 M、Split-M 行块、上投影 N 合组/K 子步、两路下投影合组、短尾回退及 QR 融合。T、He、轮内有效行数和偏移在运行时参与计算。DQ、DKV/KR 和 UQ/QR 以 FRACTAL_NZ 分窗读入，UK 权重以 ND 读入。Cube 用 `pl.matmul` 和 `pl.matmul_acc`，归一化与 RoPE 用 `@pl.vector_function`。 [TilingKey](op_kernel/mla_prolog_v3_impl.py#L88) · [Host 入口](op_kernel/mla_prolog_v3_impl.py#L1143)

## 5 流水设计

| 事件或屏障 | 保护的数据依赖 |
| --- | --- |
| 4，FIX→MTE2 | CQ 下投影就绪后开始 CQ RMSNorm，Cube 可继续算 KV/KR |
| 5，MTE3→MTE2 | CQ RMSNorm 输出就绪后启动上投影，Vector 可继续做 KV/KR 后处理 |
| 7，FIX→MTE2 | KV/KR 下投影就绪后允许 Vector 读与写回 cache |
| 6 / 8 | GM 路径发布上投影结果并确认事件已消费。按头路径以一批 head 为单位，Split-M 以组内行块为单位 |
| 9 / 10 | QR 片上路径发布接收块并归还槽位。两个 AIV 即使有空半块仍完成归还 |
| AIC_ONLY | 保证本轮 BF16 QC 已写回，UK 可以跨核读取 |
| MIX | 有下一轮时，等本轮 UK 和 RoPE 排空后复用 GM 工作区 |

QR 直传的 1×3 任务覆盖两个 head，三个 N128 块依次是 `QC0`、`QR0 | QC1前半`、`QC1后半 | QR1`。FIX 将后两个块按 M 轴拆给两条 AIV，每条最多消费 64 行。Cube 等事件 10 后才覆盖接收区，Vector 等事件 9 后读入，完成后通过事件 10 归还。尾块仍按物理 M128 搬运，Vector 用有效行数约束读写。 [默认与融合调度](op_kernel/mla_prolog_v3_impl.py#L623) · [轮末同步](op_kernel/mla_prolog_v3_impl.py#L1051)
