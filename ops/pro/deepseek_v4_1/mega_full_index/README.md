# mega_full_index

## 产品支持情况

| 项目 | 取值 |
| --- | --- |
| 设备 | Ascend 950，架构 3510 |
| 实现 | PyPTO-Pro JIT，模块级单 MIX kernel |
| Cache 存储 | mode1 合并，mode0 分离 |

## 功能说明

DeepSeek V4.1 第 20 层 Indexer 融合算子（PyPTO-Pro，`@pl.jit`，单 MIX kernel）。
对应 CANNBot DSL 样例 `samples/attention/mega_full_index`。同一个 MIX kernel 完成以下计算。

- Query / Weight 投影（MXFP8 Q 投影 + BF16 W 投影，FP32 累加）
- Q 尾部 64 维 interleave RoPE 与 MXFP4 量化打包
- K 投影（BF16）、RMSNorm、尾部 RoPE、MXFP4 量化与分页 cache 更新
- combined cache 解包（`storage_mode=1`）
- Quant Lightning Indexer：MXFP4 QK、逐 head BF16 归约、因果可见性、
  按位置升序的 Top-512 输出、候选 8-token 块输出

### 计算过程

- Q 的 E2M1 查表量化在中点向远离零的方向取整，K 在中点取偶数编码。Q/K 保留负零，E8M0 scale 向上取二次幂。
- K 路径三处 BF16 发布边界：投影输出、RMSNorm 输出、RoPE 输出。
- Q 的 RoPE 在 FP32 中计算；Q/K 尾部邻偶奇配对 RoPE。
- QLI：`dot = BF16(dequant(Q) @ dequant(K)^T)`；每 head 先 `BF16(ReLU(dot) * BF16(W))`，
  再按 head 0..31 顺序 `BF16(score + product)` 累加。
- 可见性 `visible(i)=clamp(L-Qv+i+1,0,L)`；不可见位置为 `-inf`。
- 候选块始终包含最新可见块（`visible>0` 时把最后一个可见块视为 `+inf`），
  可见块数 `>2048` 时取 Top-2048。

## 函数原型

```python
def mega_full_index(
    x,
    qr,
    wqb,
    ww,
    descale_qr,
    descale_wqb,
    q_rope_sin,
    q_rope_cos,
    latent,
    wk,
    norm_weight,
    k_rope_sin,
    k_rope_cos,
    k_cache,
    k_scale_cache,
    cache_index,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    *,
    softmax_scale=1.0 / 64.0,
    norm_eps=1e-20,
    storage_mode=1,
    topk=512,
    quant_mode=1,
    max_seqlen_q=-1,
    mask_mode=3,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="PA_BBND",
    return_value=False,
    candidate_topk_blocks=2048,
    candidate_block_size=8,
    q=None,
    descale_q=None,
    w=None,
): ...
```

`prepare_mega_full_index()` 采用相同的参数顺序，`softmax_scale` 和 `norm_eps` 为必填关键字参数。
它返回持有输入、输出、工作区与调度参数的对象。`run()` 返回同样的 8 项输出，支持重复调用与 NPU Graph 捕获。
AI Core 每次执行时读取当前的 `seqused_q` 和 `seqused_k`。
调度核数仅取当前 stream 的限制，MIX 分组数为 `min(cube_core_num, vector_core_num // 2)`；重复 `run()` 时若限制改变，会重建对应的 plan 和工作区。
NPU Graph 捕获前应在相同核数限制下完成准备或执行一次，捕获期间不重建调度缓冲区。
公开参数通过具名输入与选项记录分组，保持上述参数顺序、默认值和调用方式。
准备对象持有 list-tensor 描述符、权重张量和 tiling 缓冲区，确保设备地址在重复调用和 Graph 回放期间有效。

### 参数说明

| 参数 | shape / dtype | 说明 |
| --- | --- | --- |
| `x` | `[T,5120]` BF16 ND | W 投影输入；行数可大于 `T` |
| `qr` | `[T,1280]` FP8 E4M3FN 或 UINT8 ND | Q LoRA 输入 |
| `wqb` | `[4096,1280]` FP8/UINT8 FRACTAL_NZ | Q 投影权重 |
| `ww` | `[32,5120]` BF16 FRACTAL_NZ | W 投影权重 |
| `descale_qr` | `[T,20,2]` UINT8 ND | `qr` 的 block-32 E8M0 scale |
| `descale_wqb` | `[4096,20,2]` UINT8 ND | `wqb` 的 block-32 scale |
| `q_rope_sin/cos` | `[T,64]` FP32 ND | Q 尾部 RoPE 系数 |
| `latent` | `[T,512]` BF16 ND | K latent |
| `wk` | `[128,512]` BF16 FRACTAL_NZ | K 投影权重 |
| `norm_weight` | `[128]` FP32 ND | K RMSNorm 权重 |
| `k_rope_sin/cos` | `[T,64]` FP32 ND | K 尾部 RoPE 系数 |
| `k_cache` | mode1 `[P,16,544]`；mode0 `[P,128,1,64]` UINT8 | 原地更新的分页 cache，允许页间 padding（axis-0 stride） |
| `k_scale_cache` | mode0 `[P,128,1,4]` UINT8 | mode0 必填；mode1 必须为 `None` |
| `cache_index` | `[T]` INT64 | 物理 token slot，`-1` 跳过；重复 slot 以输入顺序最后一行为准 |
| `cu_seqlens_q` | `[B+1]` INT32 | 必须提供，`[0,S,2S,...,B*S]` |
| `cu_seqlens_k` | — | 当前传 `None` |
| `seqused_q` / `seqused_k` | `[B]` INT32 | 有效 query / KV 长度 |
| `cmp_residual_k` | — | 必须为 `None`（`cmp_ratio=1`） |
| `block_table` | `[B,max_pages]` INT32 | 逻辑页到物理页映射 |
| `output_idx_offset` | `[T,1]` INT32 或 `None` | 有效 TopK 索引偏移；不改变候选块号 |
| `metadata` | `[1024]` INT32 或 `None` | 占位槽位，仅校验元信息，不读取内容 |

固定参数为 `softmax_scale=1/64`、`norm_eps=1e-20`、`topk=512`、`quant_mode=1`、`mask_mode=3`、
`cmp_ratio=1`、`layout_q="TND"`、`layout_k="PA_BBND"`、`candidate_topk_blocks=2048` 和 `candidate_block_size=8`。
可通过 `q`、`descale_q`、`w` 提供连续输出缓冲区，形状和数据类型与对应返回值一致。

### 返回值说明

```text
(q, descale_q, w, k_cache, indices, values, candidate_indices, candidate_length)
```

| 输出 | shape | dtype | 说明 |
|---|---|---|---|
| `q` | `[T,32,64]` | UINT8 | packed E2M1 |
| `descale_q` | `[T,32,2,2]` | UINT8 | E8M0 scale |
| `w` | `[T,32]` | FP32 | 已乘 `1/64` 的 head 权重 |
| `k_cache` | 与输入相同 | UINT8 | 原对象别名，原地更新 |
| `indices` | `[T,1,512]` | INT32 | 按 token 位置升序的 TopK；不足/无效填 `-1` |
| `values` | `[T,1,512]` 或 `[0]` | BF16 | `return_value=True` 时返回分数，无效位 `-inf` |
| `candidate_indices` | `[T,1,2048]` | INT32 | 逻辑 8-token 块号，有效前缀外 `-1`，不保证排序 |
| `candidate_length` | `[T,1]` | INT32 | 每行有效候选数 |

`q`/`descale_q`/`w` 可预分配传入，返回值保留对象别名。mode 0 的 `k_scale_cache` 原地更新。

## 约束说明

- 支持 `B ∈ {1,2,3,4}`，每序列物理行数 `S ∈ {6,8,16}`，`T = B×S ≤ 64`，页大小为 128。
  性能用例覆盖到 1,048,576 个 KV token。
- 所有输入位于同一 NPU；权重 `wqb`/`ww`/`wk` 必须由调用方在加载时转为 `FRACTAL_NZ`，算子不做隐式转换。
- 除分页 cache 外，参与计算的输入要求连续存储；算子会在准备阶段校验，不做隐式拷贝。
  分页 cache 保留页间 padding 支持；mode0 的 data/scale 页跨度须分别是 64/4 字节的整数倍。
- `x` 行数可大于 `T`（多余行忽略）；`qr` 第 0 维即 `T`。
- `metadata` 仅占位校验，不读取内容；`cu_seqlens_k`/`cmp_residual_k` 不解引用。
- `k_cache` 越界属于调用方契约；接入时可调用 `check_page_bounds(k_cache, block_table, cache_index)` 做一次性校验（会触发 D2H 同步，勿放入热路径）。
- 本算子仅提供 PyPTO-Pro JIT 入口（不提供 ACLNN/预编译二进制）。

## 调用示例

```python
from mega_full_index import mega_full_index  # op_kernel 已在 Python 搜索路径中

out = mega_full_index(
    x, qr, wqb, ww, descale_qr, descale_wqb, q_rope_sin, q_rope_cos,
    latent, wk, norm_weight, k_rope_sin, k_rope_cos,
    k_cache, k_scale_cache, cache_index,
    cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, seqused_k=seqused_k,
    block_table=block_table, storage_mode=1,
)
q, descale_q, w, k_cache, indices, values, candidates, length = out
```

### 目录结构

```text
mega_full_index/
├── __init__.py
├── README.md / DESIGN.md / RESULTS.md
├── op_kernel/
│   ├── mega_full_index.py   # 公开 wrapper、单 @pl.jit kernel、plan/tiling 组装
│   ├── mega_qw.py           # Q/W 投影调度（内联）
│   ├── mega_qw_vector.py    # RoPE、MXFP4 量化、W 分片归约
│   ├── mega_qw_config.py    # Q/W 编译期几何参数
│   ├── mega_k.py            # K 投影 + RMSNorm/RoPE/MXFP4/cache 写入 phase（内联）
│   ├── mega_qli.py          # QLI 视图构造与阶段调度（内联）
│   ├── mega_qli_score.py    # QK 打分、可见性、head 归约
│   ├── mega_qli_selection.py # TopK、候选块、并行直方图归并
│   ├── mega_qli_vector.py   # 分数排序与选择的向量原语
│   ├── mega_qli_config.py   # QLI 编译期几何参数
│   ├── mega_tiles.py        # 保留布局、地址和同步归属的 Tile 声明
│   └── mega_aux.py          # combined cache 解包 phase（内联）
└── tests/
    ├── test_mega_full_index.py
    ├── perf_cases.py
    ├── bench_all_cases.py
    ├── bench_compare_cases.py
    └── assets/mega_full_index_golden.py
```

设计细节见 [DESIGN.md](DESIGN.md)，测试、精度和复现命令见 [RESULTS.md](RESULTS.md)。
