# mega_mla

## 产品支持情况

| 项目 | 说明 |
| :--- | :--- |
| 硬件 | Ascend 950PR 9599，NPU 架构 3510，32 个 Cube 核和 64 个 Vector 核 |
| 运行环境 | CANN 9.3.0，PyPTO-Pro JIT |
| 业务范围 | DeepSeek V4.1 多请求 decode，1 ≤ T ≤ 128，H ∈ {8, 16, 64} |
| 输入 | BF16 隐藏状态，MXFP8 投影权重，FP8 window cache 和 FP4 compressed cache |
| 输出 | BF16 `[T,H,512]`，原地更新 window cache，compressed cache 只读 |

## 功能说明

`mega_mla` 在一个 MIX kernel 中完成投影、归一化、RoPE、缓存写回与稀疏注意力。
T 为本次调用中所有请求展开后的 query 行数，H 为每行的 query head 数。每行的 H 个 head 共用两路索引。
算子接收调用方提供的索引和写入槽位，支持物理索引、独立页表、等长请求和 packed query。

### 计算过程

1. 将隐藏状态按每 32 个元素一组量化为 MXFP8，执行 QA 和 KV 投影。FP32 部分和合并后先舍入 BF16，再以 FP32 计算 RMSNorm，`eps=1e-20`。
2. QA 归一化后重新量化并进行 QB 投影。KV 归一化和 QB 投影的结果分别在末尾 64 维执行交错 RoPE。Q 按 `1/√512` 缩放，KV 分组量化为 FP8 并写入 window cache。
3. 从更新后的 window 和只读 compressed 两路缓存取数，用同一份 KV 计算 QK 和 PV。重复索引按出现次数计权，`attn_sink` 只参与 Softmax 归一化。没有有效键时输出为零。

核间分工、片上存储及预取顺序见 [DESIGN.md](DESIGN.md)。

## 函数原型

```python
def mega_mla(
    hidden_states,
    query_norm_weight,
    kv_norm_weight,
    query_down_proj_weight,
    kv_proj_weight,
    query_up_proj_weight,
    query_down_proj_scale,
    kv_proj_scale,
    query_up_proj_scale,
    k_cache,
    extra_k_cache,
    indices_in_kvcache,
    extra_indices_in_kvcache,
    attn_sink,
    rope_cos,
    rope_sin,
    window_cache_slots,
    *,
    out=None,
    topk_length=None,
    extra_topk_length=None,
    block_table=None,
    extra_block_table=None,
    cu_seqlens_qo=None,
    seqused_q=None,
    cache_seqlens=None,
    extra_cache_seqlens=None,
    sequence_metadata=None,
    return_sequence_metadata=False,
    grid=None,
    cmp_decode_strategy="auto",
): ...
```

### 参数说明

B 为请求数。Nw、Nc 为两路缓存的物理页数，Pw、Pc 为每页行数，Kw、Kc 为每行的索引列数。

| 参数 | dtype | shape |
|---|---|---|
| hidden_states | BF16 | [T,5120] |
| query_norm_weight / kv_norm_weight | FP32 | [1,1280] / [1,512] |
| query_down_proj_weight / kv_proj_weight / query_up_proj_weight | E4M3FN NZ | [1280,5120] / [512,5120] / [H×512,1280] |
| query_down_proj_scale / kv_proj_scale / query_up_proj_scale | E8M0FNU | [1280,80,2] / [512,80,2] / [H×512,20,2] |
| k_cache / extra_k_cache | UINT8 | [Nw,Pw,1,544] / [Nc,Pc,1,320] |
| indices_in_kvcache / extra_indices_in_kvcache | INT32 | [≥T,Kw] / [≥T,Kc] |
| attn_sink | FP32 | [1,H] |
| rope_cos / rope_sin | FP32 | [≥T,32] |
| window_cache_slots | INT32 | [≥T] |

| 参数 | 含义 |
|---|---|
| out | 可选连续 BF16 [T,H,512]，提供时返回该对象 |
| topk_length / extra_topk_length | INT32 有效索引列前缀长度，缺省全宽，按请求或按行提供，支持 [B] 或 [T] |
| block_table / extra_block_table | INT32 [B,Lw] 和 [B,Lc]，必须成对提供，独立请求内逻辑页映射 |
| cu_seqlens_qo | INT32 [B+1] packed query 边界，允许空请求，缺省按等长展平 |
| seqused_q | INT32 [B]，每个请求有效 query 前缀 |
| cache_seqlens / extra_cache_seqlens | INT32 [B]，两路有效逻辑 KV 长度，需页表 |
| sequence_metadata | 其他层导出的 query metadata，替代 cu_seqlens_qo / seqused_q |
| return_sequence_metadata | 为真时返回 (out, metadata) |
| grid | 固定 32（默认），需要 32 个 AIC 和 64 个 AIV |
| cmp_decode_strategy | auto / indexed / predecode |

### 返回值说明

默认返回 BF16 `out`，形状为 `[T,H,512]`。传入 `out` 时原地填充并返回该张量。
设置 `return_sequence_metadata=True` 时返回 `(out, metadata)`，其中 `metadata` 保存每行的请求编号、有效标记及请求总数。
使用 `sequence_metadata` 时不能同时传入 `cu_seqlens_qo` 或 `seqused_q`。

## 约束说明

所有张量位于同一 NPU。调用方提前将三路投影权重转换为 FRACTAL_NZ，传入存储偏移为零的根张量。
scale 为连续 ND。输入形状、数据类型和启动参数均在下发前校验。

Kw 和 Kc 均为正数，Kw 同时为 64 和 Pw 的倍数。K=Kw+Kc 为 128 的倍数，且 K≤16384。
[设备验收用例](RESULTS.md)使用 Kw=128、Kc=512。

两路 cache 页内紧密排列，stride 为 `[S,record,record,1]`，S 不小于 `P × record`。允许页间填充与非零存储偏移。
压缩页大小 Pc 支持 64 或 128。window FP8 每条记录为 512 B E4M3 payload + 16 个 BF16 scale，
compressed FP4 每条为 256 B packed E2M1 payload + 32 个 BF16 scale。每组分别 32 / 16 个值，
FP4 低/高 nibble 对应偶/奇位置。不会重打包输入 cache。

负索引、有效前缀以外的列和无效页均屏蔽。未提供页表时，索引为各路物理行号。
`window_cache_slots` 始终使用物理行号，只有 `Pw ≤ slot < Nw × Pw` 才写入。
同次调用的有效写入槽位必须互不冲突。无效 query 输出为零且不更新 window cache。算子不生成额外因果掩码。

不同流的调用方负责建立数据依赖。销毁引用只读 tiling 的计算图后，可调用 `mega_mla.clear_caches()` 释放缓存。

## 调用示例

在仓库根目录执行。示例用随算子提供的输入生成函数创建 T=32、H=8 的一组物理索引，`to_device` 同时转换三路权重格式。

```python
import torch
from ops.pro.deepseek_v4_1.mega_mla import mega_mla
from ops.pro.deepseek_v4_1.mega_mla.tests.assets.gen_golden import (
    make_inputs,
    to_device,
)

inputs = to_device(make_inputs(32, 8))
out = mega_mla(*inputs)
torch.npu.synchronize()
print(out.shape, out.dtype)  # torch.Size([32, 8, 512]) torch.bfloat16
```

```text
mega_mla/
├── README.md
├── DESIGN.md
├── RESULTS.md
├── __init__.py
├── op_kernel/
│   ├── __init__.py
│   └── mega_mla.py
└── tests/
    ├── test_mega_mla.py
    └── assets/
        └── gen_golden.py
```

[设备测试](tests/test_mega_mla.py)和 [CPU / NPU 参考自检](tests/assets/gen_golden.py)可以独立运行。

```bash
TILE_FWK_DEVICE_ID=0 python3 -m pytest -q ops/pro/deepseek_v4_1/mega_mla/tests --mode jit
TILE_FWK_DEVICE_ID=0 python3 ops/pro/deepseek_v4_1/mega_mla/tests/assets/gen_golden.py
```

精度标准、逐规格设备时间、MFU、MBU 和性能复现命令见 [RESULTS.md](RESULTS.md)。
