# sparse_decode_attention

## 产品支持情况

| 项目 | 说明 |
| :--- | :--- |
| 已验证平台 | Ascend 950PR（`Ascend950PR_9599`） |
| 计算单元 | Cube 与 Vector 协同，按 stream 配额分配任务 |
| 软件环境 | CANN 9.3.0、PyPTO-Pro 0.3.0、Torch / Torch-NPU 2.14.0 |

## 功能说明

按每个 query 已选中的 region 读取分页 KV，在 Ascend 950 上用 Cube 和 Vector 计算 GQA 注意力。

## 输入与输出

设 `B` 为请求数，`G` 为 KV group 数，`H` 为每组 Q head 数。
`rows = B × query_len × G`，输入和输出按 `请求、query、KV group` 展平。

| 参数 | 形状 | 含义 |
| --- | --- | --- |
| `query` | `[rows, H, 192]` | FP16 或 BF16，`1 ≤ H ≤ 16` |
| `kv_cache` | `[pages, G, page_size, 384]` | FP16 或 BF16，与 Q 同 dtype。前 192 列 K，后 192 列 V |
| `regions` | `[rows, R]` | INT64，`-1` 可用于填充 |
| `positions` | `[rows]` | INT64，最后一个可见 token 的绝对位置 |
| `block_table` | `[表行数, 逻辑页数上限]` | INT32，表行数至少为 `B` |
| `active` | `[rows]` | BOOL 或 INT32，非零表示有效 |
| `out` | `[rows, H, 192]` | 可选输出缓冲，与 Q 同 dtype |

每个 region 包含 8 个 token。按位置过滤填充和因果尾部，支持跨页、乱序和重复 region。
所有张量在同一张 NPU。
`query_len` 为每个请求的 query 数。`scale` 为有限浮点值，默认 `192 ** -0.5`。
实际分核读取当前 stream 的 Cube 和 Vector 配额。

## 调用

从仓库根目录导入算子入口。

```python
from ops.pro.step5_preview.sparse_decode_attention import sparse_decode_attention

output = sparse_decode_attention(
    query, kv_cache, regions, block_table, positions, active,
    query_len=16, sync=False,
)
```

`out` 可省略，入口会分配并返回结果。`sync=False` 时在当前 NPU stream 上异步执行。

## 验证

本算子通过 PyPTO JIT 编译，测试使用 `--mode jit`，并标记为 `jit_only`。

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh
TILE_FWK_DEVICE_ID=0 python3 -m pytest ops/pro/step5_preview/sparse_decode_attention/tests --mode jit -q
```

## 文件结构

```text
sparse_decode_attention/
├── README.md
├── DESIGN.md
├── RESULTS.md
├── __init__.py
├── op_kernel/
│   ├── __init__.py
│   └── sparse_decode_attention.py
└── tests/
    ├── test_sparse_decode_attention.py
    └── assets/
        └── gen_golden.py
```

测试文件提供 12 档 pytest 精度回归与 `bench` 性能采集命令。

[流水设计](DESIGN.md) · [性能与复现](RESULTS.md)
