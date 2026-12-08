# Step-5-Preview 稀疏解码注意力设计

## 调用与分核

`sparse_decode_attention` 检查输入和准备连续布局，`_launch` 读取当前 stream 配额并派发工作项。
一个混合工作单元由一份 Cube 和两份 Vector 组成。
优先把一个 query/group 行交给同一工作单元。行数不足时沿 region 切分，同一行的各片独立计算。

## 搬运与计算

每 tile 有 16 个 region，共 128 个 token。把 INT64 索引与页表转换成物理地址和有效长度，
供搬运与 softmax 共用。页表适合放在 UB 时进行批量查页，跨页 region 按页内连续段发 DMA。
其他页表按选中 region 逐个查页。因果尾部和 padding 由同一份有效长度处理。

页内可完整读取的分片在解析地址后，每满 512 个 region 按物理地址重排一次。
重排限定在单个 query/group 的分片内，保留重复项和每个 region 的有效长度。
排序复用地址解析结束后的 UB，KV 的 DMA 粒度和 Cube 的分块保持一致。

L1 有四个 `[128,384]` 的 KV 槽，Q 可在处理各 KV tile 时留在 L1。
稳态时 MTE2 预取 tile `i+2`，Vector 将 `i+1` 转成 NZ 并写入 L1，Cube 交错计算
`QK(i)` 和 `PV(i−1)`。QK 沿约简维 192 切成三段，PV 沿输出维 192 切成三段。
KV 槽在 PV 读取结束后循环复用。

两侧 Vector 共用同一套 UB 布局和代码，各搬 64 个 KV token，并将 Softmax 概率直接写成 NZ。
KV 的 UB NZ 缓冲在每个分形后留一行间隔，让 Vector 写入分布在不同 UB bank。
MTE3 按带间隔的源步长搬运，L1 接收紧凑的 NZ 数据。
AIV0 负责前 ⌈H/2⌉ 个 head，AIV1 负责后 ⌊H/2⌋ 个 head，各自完成在线归约与写回。
QK 和 PV 都按真实 H 计算。Fixpipe 的 SplitM 搬运会把行数对齐到偶数，两侧只处理各自的有效 head。
H=1 时 AIV1 负责它的 64 行 KV 搬运和流水同步，AIV0 处理唯一的 head。
整行由一个工作单元处理且缓冲可复用时，下一行的首块 KV 可在当前行的尾部预取。
完整行在倒数第二次 softmax 后发起预取，带 mask 或跨页的行在最后一次 softmax 后发起。
Cube 在 MTE1 等待 K 和 P，AIV 在 Vector 管道等待 QK 和 PV 结果。

## 输出和合并

每个 head 保存 FP32 最大值、指数和与 PV 累加。单片在同一次 Vector 操作中归一化并转换到输出 dtype，随后写回。
分片数为 2–64 时，所有 AIV 完成 MTE3 写回和核间同步，再在混合 kernel 内合并。
超过 64 片时，启动独立 Vector kernel 合并。

## 文件布局

| 部分 | 职责 |
| --- | --- |
| `_make_address_stages` | 查页并计算有效长度 |
| `_kv_worker_buffers`、`_make_kv_stages` | 分配每侧 Vector 的 UB 缓冲，从 GM 预取 KV，重排成 NZ 写入 L1 |
| `_make_cube_stages` | 等待依赖、执行 QK 或 PV、通知 Vector |
| `_make_attention_vectors` | 计算 softmax、更新 FP32 在线状态及归一化 |
| `sparse_decode_attention_kernel` | 分配片上缓冲并按拍调用上述阶段 |
| `_make_merge_stage` | 混合 kernel 内和独立 Vector kernel 共用的分片合并 |
| `_validate_inputs`、`_launch` | 校验输入和启动设备 kernel |

整 tile 和带 mask 的 tile 共用 Softmax 实现，编译时由常量决定是否生成 mask 操作。
两种合并方式共用分片累加和写回。混合 kernel 批量从 UB 读取统计量，独立 Vector kernel 按 warp 从 GM 读取统计量。
