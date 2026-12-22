# flash_mla_fullquant 设计说明

> 算子本体位于 `op_kernel/flash_mla_fullquant.py`，参考实现和精度判据位于
> `tests/assets/gen_golden.py`。运行平台为 Ascend 950PR，32 个 Cube 核和 64 个
> Vector 核。每次公开调用只下发一个融合 kernel，分块计算和切片归并都在这次启动内完成。

## 1 计算阶段

工作单位是一个 64 行的 Query 行块与一个 KV 切片。单 token、96 个头、KV 长度
16,384 时，96 条有效 Query 行补齐为两个 64 行块。KV 方向有 64 个 256 位置的基本块。
默认切成 16 个切片，每片处理 4 个基本块。

| 阶段 | 形状 | 内容 |
| :--- | :--- | :--- |
| QK | `[64,576] @ [576,256] -> [64,256]` | Cube 计算当前 Query 行块与当前 KV 块的分数 |
| softmax | `[32,256]` | Vector 做缩放、mask、在线 max/exp/sum，并把指数转换为 FP8 或 HIF8 |
| PV | `[64,256] @ [256,512] -> [64,512]` | Cube 用量化后的 P 和 V 得到未归一化的分子 |
| 切片状态 | `[slices, rows, 512]`、`[slices, rows / 32, 64, 8]` | 写出 `acc`、最大值和指数和 |
| 归并 | 每行读取所有切片 | Vector 统一最大值基准，归并分子和分母，除以分母并写 BF16 |

QK 使用缓存记录的全部 576 个数。PV 使用该记录的前 512 个数，因此每个 Query
头最终输出 512 个数。

## 2 在线 softmax

对一个 Query 头和一个 KV 切片，代码按 256 个位置的块更新三项状态。

```text
m_new      = max(m_old, max(score))
alpha      = exp(m_old - m_new)
e[j]       = exp(score[j] - m_new)
l_new      = alpha * l_old + sum(e[j])
acc_new[d] = alpha * acc_old[d] + sum(cast8(e[j]) * V[j,d])
```

`m` 是当前最大分数，`l` 是以该最大值为基准的 FP32 指数和，`acc` 是尚未除以
`l` 的 512 维分子。`e` 用 FP32 求分母，同时转换成所选 8 位格式参与 PV。

设第 `s` 个切片写出 `m_s`、`l_s`、`acc_s`，归并阶段计算：

```text
M      = max_s(m_s)
w_s    = exp(m_s - M)
l      = sum_s(w_s * l_s)
acc[d] = sum_s(w_s * acc_s[d])
out[d] = BF16(acc[d] * k_descale / l)
LSE    = M + log(l)
```

完全屏蔽的行输出为 0，LSE 为正无穷。超过 `seqused_q` 的行由归并阶段清零输出。

## 3 设备侧存储与复用

| 区域 | 形状 | 用途 |
| :--- | :--- | :--- |
| Q Mat | `[64,576]` | 当前任务的 Q 行块 |
| KV Mat 三槽 | `[256,576]` | 两页组成一个 KV 块，三槽轮转 |
| K 视图 | `[576,256]` | QK 的右矩阵 |
| V 视图 | `[256,512]` | PV 的右矩阵，复用同一 KV 槽 |
| P Mat | `[64,256]` | Vector 写入的 8 位概率矩阵 |
| QK Acc | `[64,256]` FP32 | 当前 QK 结果 |
| PV Acc | `[64,512]` FP32 | 当前 PV 结果 |
| Vector score | `[32,256]` FP32 | 两个 Vector 子块各处理 32 行 |
| Vector PV / running | `[32,512]` FP32 | 当前 PV 和切片内运行分子 |
| 统计槽 | `[32,8]` FP32 | max、sum、alpha，每组双槽 |

`pl.reinterpret` 在 QK 和 PV 之间复用物理分配，只改变 tile 的形状或布局。
QK 读取完整 576 维，PV 读取同一 KV tile 的 512 维前缀。

## 4 流水和同步

普通辅助函数组织一个唯一的 `@pl.jit` 入口 `flash_mla_fullquant_kernel`。
Cube 与 Vector 通过显式跨核事件交接：

| 事件 | 发布方 → 等待方 | 作用 |
| :--- | :--- | :--- |
| 0 | Cube → Vector | QK score 已准备好 |
| 1 | Vector → Cube | score 交接缓冲可复用 |
| 2 | Vector → Cube | P 已转换并写入 Mat |
| 3 | Cube → Vector | P 已消费 |
| 4 | Cube → Vector | PV 结果已准备好 |
| 5 | Vector → Cube | PV 交接缓冲可复用 |

KV 三槽由 `signal_k`、`wait_k`、`signal_k_ready` 和 `wait_k_ready` 管理。`auto_mutex`
只负责同一核内 tile 槽的访问顺序，跨核数据可用性由 `set_cross_core` 和
`wait_cross_core` 负责。

## 5 任务分配

主机根据张量形状为切片数预留上限。设备从长度向量计算实际的 Query 行块数、
最长 KV 所需的块数和每个 batch 的有效切片，归并只使用有数据的切片。

```text
logical_tiles = sum(ceil(q_len[b] * heads / 64))
count         = min(max_blocks, ceil(32 / max(1, logical_tiles)))
blocks        = max(1, ceil(kv_len[b] / 256))
span          = ceil(blocks / count)
slices        = ceil(blocks / span)
```

例如单 token、96 头、KV 长度 16,384 时：

| 项目 | 数值 |
| :--- | ---: |
| Query 行块 | 2 |
| KV 基本块 | 64 |
| 切片数 | 16 |
| 每切片 KV 基本块 | 4 |
| 任务数 | 32 |

`FLA_FULLQUANT_FD_MAX_SLICES` 可以进一步限制切片数量。每个任务完成后把
分子写入 `numerator`，把最大值和指数和写入 `stats`。MIX 屏障结束后，Vector 归并阶段读取
这些工作区并写最终输出。

## 6 主机入口与设备准备

主机根据形状、步长和 Python 参数选择 tiling key、分配工作区并启动一次
`flash_mla_fullquant_kernel`。FP8 和 HIF8 共用入口。Q 和比例通过原存储的视图传入，
页表、长度向量和 K 比例保留在设备上。主机不扫描或重建页表。

内核接收八个输入地址、一个临时工作区和一个结果缓冲区。主机按 Q 与比例的步长、
输出布局、可选的 CPU 截断长度和 softmax 缩放系数缓存最近 32 组入口配置。
首次使用新配置可能触发编译。张量地址、实际 KV 长度和设备上的 Query 长度每次调用时传入。

临时工作区按顺序存放补齐的 Q、尾页、展开后的比例、切片分子与归并统计量。
前两段按字节寻址，后三段按 FP32 元素寻址。每个切片的统计量按 32 行分组，
每组各用 32 行记录最大值和指数和，每行占 8 个 FP32 元素。
结果缓冲区单独分配，返回的张量不持有临时工作区。

通用路径中，Vector 在同一次 MIX 中按输入步长打包 Q、补齐 64 行块、展开逐行比例并准备尾页。
屏障之后 Cube 通过原页表直接读取完整物理页。每个 batch 最多暂存一个不完整尾页，
所有 batch 共用一个零页。分页工作区为 `(batch + 1) × 128 × 576` 字节，与物理页池
容量无关。归并阶段按输出布局计算地址并直接写出注意力结果和 LSE。主机只恢复视图。

单 batch、单 token、无掩码、Q 和比例连续且头数至少为 64 时，直接按 64 行从原始 Q
读取，两个 Vector 子块各加载对应的 32 个比例。96 头的两个读取范围为 0～63 和 32～95。
归并时只取第二块的后 32 行，因此每个头只写回一次，也不会越过原始 Q 的存储边界。

有效 KV 长度为正且可被 256 整除时，直读路径跳过准备阶段的跨核屏障。每个完整 KV 块
以两个页号寻址，跳过无效位置的掩码计算。尾块仍按设备端长度补齐并屏蔽无效位置。
页表的宽度只决定可预留的切片数，实际工作量由有效 KV 长度决定。

## 7 边界处理

- 不满 128 token 的尾页复制到补零页，避免无效缓存字节进入 Cube。
- `cache_seqlens` 控制每行真正可见的 KV 前缀。
- `mask_mode=3` 使用右下对齐 causal 范围。
- `seqused_q` 只影响输出清零范围，不改变输入 Query 的打包形状。
- 完全屏蔽行的输出为零，LSE 为正无穷。
- TND 通过 `cu_seqlens_q` 支持变长多 batch，最终按 `layout_out` 恢复布局。
