# mega_reindex（PyPTO-Pro）

## 产品支持情况

在 Ascend 950PR 上验证，使用 CANN 9.3.0、PyPTO-Pro（`pypto` 0.3.0）、PyTorch 2.8.0+cpu 和 torch_npu 2.8.0.post4。每个 MIX block 由一个 Cube 核（AIC）和两个 Vector 子核（AIV）组成。常规用例覆盖 2、8、28、32 个 MIX block 的流配额及 NPU Graph 重放。六查询快照路径支持 28 AIC / 56 AIV 和 32 AIC / 64 AIV。

`B` 为请求数，`S` 为每个请求的查询容量，`T=B×S` 为总查询行数。下文的 `KV` 表示每个请求的逻辑键容量，`seqused_k[b]` 表示请求 `b` 的有效键长度。输入使用 BF16 激活、MXFP8 投影权重和 MXFP4 键，输出为 INT32 索引。

| 键布局 | 适用范围 | 已验证的代表配置 |
| --- | --- | --- |
| `TND` | 连续存放键和独立的 scale，`KV<=16384` | 单请求 8 行查询和 256 个请求各 2 行查询 |
| `PA_BBND`，普通容量 | 按页读取键和内嵌 scale，`KV<=16384` | 页大小为 16、64、128、1024 个 token，含非连续物理页和非对齐行尾 |
| `PA_BBND`，长序列 | `16384<KV<=1048704`，按候选块压紧 | 页大小为 128，覆盖乱序候选、缓存失效和跨层复用 |

`B=16, S=6, T=96` 的四层调用中，按每条链的单层平均耗时取中位数，28 核为 **99.994 µs**，32 核为 **96.330 µs**。输入分布、缓存条件和逐层数据见 [性能结果](RESULTS.md#性能结果)。

## 功能说明

`mega_reindex` 从给定的候选块中，为每行查询选择得分最高的 `topk` 个可见键。返回的是**请求内的逻辑 token 位置**，按位置升序排列。一次调用对应一层，启动一个 MIX 任务。

1. 沿隐藏维每 32 个元素量化 `x[t,:]`。MXFP8 E4M3FN 的组 scale 为 `2**ceil(log2(max(max_abs, 1e-4)/448))`，以 E8M0 存储。组内元素除以 scale 后按最邻近、平局取偶转换。记 `D` 为按组解码，`RN` 为舍入到 BF16。先算 `A = RN(D(x_mx8) @ D(wqa))`，再沿每行 1280 维算 `R = RN(A * sqrt(1/(mean(A**2)+norm_eps)) * norm_weight)`，平方、归约和缩放用 FP32。头权重独立计算为 `W = RN((float32(x) @ float32(ww).T) * softmax_scale)`。
2. 将 `R` 按相同规则量化为 MXFP8，再计算 `RN(D(R_mx8) @ D(wqb).T)` 并重排为 `[T,32,128]`。对每头最后 64 维的相邻元素对 `(a,b)`，使用同一查询行中对应维度对的 `(c,s)` 计算 `(a*c-b*s, a*s+b*c)`，以 FP32 运算后舍入到 BF16。每 32 维用 `2**ceil(log2(max(max_abs, 6*2**-126)/6))` 作为 E8M0 scale，除以 scale 后按最邻近、平局取偶编码为 MXFP4 E2M1。偶数维放低四位，奇数维放高四位。
3. 记 `b=t//S`、`i=t%S`。若 `i<seqused_q[b]`，有效前缀长度为 `max(0, seqused_k[b]-seqused_q[b]+i+1)`，其余查询行的可见长度为 0。候选块号 `j` 覆盖请求内位置 `8*j ... 8*j+7`。TND 直接按 `b*KV+位置` 读取。PA_BBND 用 `block_table[b, j//(page_size//8)]` 找物理页，用 `j%(page_size//8)` 定位页内记录。大容量 PA 把候选块压紧存储，对每个块记录 `min(8, max(0, 有效前缀长度 - 8*j))` 个可见 token。压紧路径的 `visible_lengths` 表示分数行的容量，实际因果边界由逐块计数表达。
4. 对每个可见的候选位置计算 `d_h = RN(D(Q_h) · D(K))`。分数从 BF16 零开始，按头号 `h=0..31` 顺序执行 `score = RN(fma(max(d_h, 0), W[t,h], score))`。其余位置掩为 BF16 负无穷。按分数降序选取，同分优先较小位置。选出的位置升序写回，空位填 `-1`。

长序列分页场景中，`PA128` 表示每页有 128 个 token。六查询路径将同一请求的候选块去重，仍按各行的候选和因果边界打分。首次调用（FIRST）生成紧凑 K、scale 和映射快照。后续调用完整命中时（REUSE）直接读取快照。每层重新计算 Q、头权重、点积、BF16 分数和稳定 TopK。

## 函数原型

公开入口定义在 [op_kernel.mega_reindex](op_kernel/mega_reindex.py)。

```python
def mega_reindex(
    x,
    wqa,
    descale_wqa,
    ww,
    norm_weight,
    wqb,
    descale_wqb,
    rope,
    key=None,
    descale_key=None,
    *,
    front_workspace=None,
    tail_workspace=None,
    norm_eps=1e-20,
    softmax_scale=1 / 64,
    topk=512,
    candidate_block_indices,
    candidate_block_length,
    cu_seqlens_q,
    cu_seqlens_k=None,
    seqused_q,
    seqused_k,
    candidate_block_size=8,
    mask_mode=3,
    cmp_ratio=1,
    layout_k="TND",
    block_table=None,
    k=None,
    descale_k=None,
    pa_cache_revision=None,
    prior_pa_workspace=None,
):
    ...
```

### 参数说明

张量与工作区位于同一 NPU。候选块号、页号和输出位置均从 0 开始。除 NZ 权重和允许物理页间距的 PA 键外，以下张量使用连续 ND。stride 以元素计，连续 ND 的末轴步长为 1，其余各轴步长为其后各维长度之积。NZ 指 NPU format 29。`prepare_wqa_nz`、`prepare_wqb_nz` 和 `prepare_weight_nz` 用于预先整理权重，调用示例给出了转换前的形状。FP8 权重可用 E4M3FN 或同值的 INT8、UINT8 字节视图。E8M0 scale 可用原生 dtype 或 UINT8 字节表示，尾轴把两个相邻 32 元素组配成一对。

| 参数 | dtype、形状与含义 |
| --- | --- |
| `x` | BF16 `[T,5120]`，查询输入 |
| `wqa` | FP8 NZ，逻辑形状 `[5120,1280]`，第一投影权重 |
| `descale_wqa` | E8M0 `[80,1280,2]`，轴为 K 组对、输出通道、组对成员 |
| `ww` | BF16 NZ，逻辑形状 `[32,5120]`，未乘 `softmax_scale` 的头权重矩阵 |
| `norm_weight` | BF16 `[1280]`，RMSNorm 通道权重 |
| `wqb` | FP8 NZ，逻辑形状 `[4096,1280]`，第二投影权重 |
| `descale_wqb` | E8M0 `[4096,20,2]`，轴为输出通道、K 组对、组对成员 |
| `rope` | FP32 `[T,32,2]`，每个相邻维度对的 `(cos,sin)` |
| `key`、`k` | 同一参数的两种名称，默认 `None`。TND 用 UINT8 `[B*KV,1,64]`，stride 为 `(64,64,1)`，每字节两个 FP4 值。PA 用 UINT8 `[P,page_size/8,544]`，stride 为 `(page_stride,544,1)` 字节，`P` 为物理页数 |
| `descale_key`、`descale_k` | 同一参数的两种名称，默认 `None`。TND 用 E8M0 `[B*KV,1,2,2]`，stride 为 `(4,4,2,1)`。PA 传 `None`，每条记录的前 512 字节为 8 个键，末 32 字节为对应 scale |
| `candidate_block_indices` | INT32 `[T,1,2048]`，每行有效前缀为 请求内互不重复的候选块号，按 8 个 token 为一块编号。严格升序可使用请求并集路径，乱序由通用路径处理 |
| `candidate_block_length` | INT32 `[T,1]`，每行有效前缀长度，范围 `[0,2048]`，单位为块 |
| `cu_seqlens_q` | INT32 `[B+1]`，元素 `b*S`，单位为查询 token |
| `cu_seqlens_k` | 默认 `None`。TND 传 INT32 `[B+1]`，元素 `b*KV`，单位为键 token。PA 传 `None` |
| `seqused_q`、`seqused_k` | INT32 `[B]`，每个请求的有效 Q、K 长度，分别在 `[0,S]`、`[0,KV]` 内，单位为 token |
| `block_table` | 默认 `None`。PA 传 INT32 `[B,逻辑页数]`，连续行距为逻辑页数。有效页项在 `[0,P)`，多个逻辑页可以指向同一物理页。TND 传 `None` |
| `front_workspace`、`tail_workspace` | 默认各为 `None`，由入口分配。可传入 `FrontWorkspace(T, device)` 和 `MegaReindexTailWorkspace(T, kv_s, device, topk=topk)`。TND 使用 `kv_s=KV`。PA 可用 `kv_s=KV` 或 `kv_s=L`，实际存储长度为 `L=min(KV,16384)`。尾部工作区须匹配 `T`、`topk`、设备及对齐后的分数行宽。调用会写入工作区的临时量和输出 |
| `pa_cache_revision` | Python `int` 或 `None`，默认 `None`。仅限 `PA_BBND`，传入整数时必须显式提供 `tail_workspace`，否则抛出 `ValueError`。通过设备写入或 inference tensor 更新源 K、页表、候选或缓存工作区后，变更该版本以标识新数据 |
| `prior_pa_workspace` | 默认 `None`。可传入同流的另一个 `MegaReindexTailWorkspace`。候选改变且源 K 与页表仍有效时，只读旧工作区，在当前工作区生成新缓存。适用于长 PA128、`B=16, S=6`，流配额为 28 Cube / 56 Vector 或 32 Cube / 64 Vector，且满足对齐及地址范围检查 |
| `norm_eps`、`softmax_scale` | 有限浮点数，默认 `1e-20` 和 `1/64`，`norm_eps>0` |
| `topk`、`candidate_block_size` | 整数，默认分别为 512 个位置和 8 个 token，块大小固定为 8 |
| `mask_mode`、`cmp_ratio` | 整数，取且默认分别为 3 和 1 |
| `layout_k` | 字符串，默认 `"TND"`。分页传 `"PA_BBND"` |

### 返回值说明

返回一个连续 INT32 张量，形状为 `[T,topk]`，stride 为 `(topk,1)`。每行先写入升序的请求内逻辑位置，再用 `-1` 补满。无效查询行和空候选行全部为 `-1`。同分时优先选择较小的逻辑位置。

传入 `tail_workspace` 时，返回对象就是 `tail_workspace.indices`。下一次调用会覆盖整个输出。如果要保留多层结果，应在每次调用后复制索引。并发调用需使用独立工作区。

## 约束说明

- 各请求的 Q 容量相同，K 容量也相同。`B>=1`，`T=B*S`，`S` 为正偶数。满足 `64<=topk<=min(KV,16384)`，且 `topk%64==0`。TND 的 `KV<=16384`。
- PA 的 `page_size` 为 `[16,1024]` 内 16 的倍数，`KV=逻辑页数*page_size<=1048704`。物理页间距至少覆盖一页。`KV>16384` 时还须按 8 字节对齐。两组键参数别名各自至多传一个。
- 设备分数区的行宽为 `width=ceil(L/256)*256`。普通容量在 `L==width` 时按行对融合点积与聚合，在 `L<width` 时按单行写出点积中间量并补齐分数尾部。`KV<=16384` 且 `T<=8` 时使用 `ShortKV` 特化。长 PA 按候选压紧，选中位置须映射回 请求内逻辑索引。
- Host 校验形状、布局、stride、工作区与标量属性，校验失败时抛出 `ValueError` 或 `TypeError`。流配额小于 2 Cube 或 4 Vector 时抛出 `RuntimeError`。候选项、页号和长度元数据在设备端读取，调用方负责满足值域和分段约定。

**跨层调用。** 对同一批请求，L24、L28、L32、L36 依次调用同一个公开入口，每次传入本层的前端参数。以下约定适用于长 PA128 的跨层快照。

| 场景 | 调用和缓存行为 |
| --- | --- |
| 首次生成 | 指定 `layout_k="PA_BBND"`、调用方持有的 `tail_workspace` 和整数 `pa_cache_revision`。新一批输入可以通过递增版本强制重建。 |
| 完整复用 | 保持同一 NPU 流、尾部工作区、版本和同一组 K、页表、候选、候选长度、查询分段及有效 Q/K 长度张量。张量对象与可用的 PyTorch 版本计数须一致。保留原工作区中的 K、scale、映射、掩码及可见长度。每层返回同一索引缓冲，需要同时保存多层结果时应在下一次调用前复制。 |
| 失效重建 | 更换上述张量、改变可跟踪的内容、切换流或版本会使完整复用失效。设备原地写、inference tensor 等绕过 PyTorch 版本计数的更新须由调用方变更 `pa_cache_revision`。六查询路径的快照同时保存 28 核和 32 核的分核计划，在两种配额之间切换时可继续命中。若切换到不兼容的布局，则重建快照。 |
| 候选部分变化 | 当前工作区与 `prior_pa_workspace` 分开。保持源 K、页表、流和版本一致，允许本层传入新的候选张量。有效命中从旧缓存读取，缺失记录按页表补齐。本层只写自己的工作区。旧快照不满足检查时，算子按当前输入准备 K。此模式用于兼容候选变化，正常的四层完整复用无需传入 `prior_pa_workspace`。 |
| 禁用复用或捕获计算图 | `pa_cache_revision=None` 时每次执行候选准备。捕获 NPU Graph 时记录候选准备和本层计算，重放读取当时的输入。 |

**六查询路径。** 支持 28 或 32 个 MIX block，要求 `B=16, S=6, T=96`、PA128、`topk=512`、`page_stride=8704` 字节。键存储起点按 8 字节对齐，物理页数乘页间距小于 `2**31` 字节。页表形状为 `[16,8192]`，逻辑容量为 1048576，每个请求的有效 K 长度为 131072。页表的物理行距是 8192 项，寻址只读取每行前 1024 个页项。尾部工作区的 K 和 scale 须保留同一快照的原始视图。

每个请求的 6 行查询均有效，每行有 2048 个严格升序的候选块号，取值在 `[0,16384)`。设备检查所有请求的页号和分段。每个请求的并集分桶后按 64 条记录补齐，各桶补齐长度之和须为 2112 至 4608。该条件取决于六行全部候选的分布，未要求固定的相邻查询重合率。若进入六查询分支后设备检查未通过，整批使用通用布局。未启用请求级快照但满足行对并集条件时，可使用两查询路径。各分支遵循相同的因果、舍入及同分规则。分派和内存布局见 [DESIGN.md](DESIGN.md)。

## 调用示例

加载 CANN、PyPTO-Pro 和 torch_npu 后，在算子目录中运行。示例使用当前 NPU，以 TND 布局传入一个请求的两行查询。每行只选第一个候选块，前 8 项为位置 0 到 7，其余 56 项为 `-1`。分页和跨层复用的完整调用见 [test_cross_layer_pa_cache](tests/test_mega_reindex.py)。

```python
import torch
import torch_npu

from op_kernel.mega_reindex import (
    MegaReindexTailWorkspace,
    mega_reindex,
    prepare_weight_nz,
    prepare_wqa_nz,
    prepare_wqb_nz,
)

device = torch.device("npu", torch.npu.current_device())
t, kv, topk = 2, 64, 64

def npu_i32(values):
    return torch.tensor(values, dtype=torch.int32, device=device)

def fp8_zeros(shape):
    return torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e4m3fn).to(device)

def unit_scale(shape):
    return torch.full(shape, 127, dtype=torch.uint8, device=device)

x = torch.zeros((t, 5120), dtype=torch.bfloat16, device=device)
gamma = torch.ones(1280, dtype=torch.bfloat16, device=device)
wqa, sa = prepare_wqa_nz(fp8_zeros((1280, 5120)), unit_scale((1280, 80, 2)))
wqb, sb = prepare_wqb_nz(fp8_zeros((4096, 1280)), unit_scale((4096, 20, 2)))
ww = prepare_weight_nz(torch.zeros((32, 5120), dtype=torch.bfloat16, device=device))
rope = torch.zeros((t, 32, 2), dtype=torch.float32, device=device)
rope[..., 0] = 1
key = torch.zeros((kv, 1, 64), dtype=torch.uint8, device=device)
sk = unit_scale((kv, 1, 2, 2))
blocks = torch.full((t, 1, 2048), -1, dtype=torch.int32, device=device)
blocks[..., 0] = 0
tail = MegaReindexTailWorkspace(t, kv, device, topk=topk)

indices = mega_reindex(
    x, wqa, sa, ww, gamma, wqb, sb, rope, key, sk,
    tail_workspace=tail, topk=topk,
    candidate_block_indices=blocks, candidate_block_length=npu_i32([[1], [1]]),
    cu_seqlens_q=npu_i32([0, t]), cu_seqlens_k=npu_i32([0, kv]),
    seqused_q=npu_i32([t]), seqused_k=npu_i32([kv]),
)
expected = torch.full((t, topk), -1, dtype=torch.int32)
expected[:, :8] = torch.arange(8, dtype=torch.int32)
assert indices is tail.indices
assert indices.dtype == torch.int32 and indices.stride() == (topk, 1)
torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)
```
