# index_score_topk（PyPTO-Pro）

[实现设计](DESIGN.md) · [精度与性能结果](RESULTS.md) · [算子源码](op_kernel/index_score_topk.py)

## 产品支持情况

| 项目 | 说明 |
| --- | --- |
| 已验证平台 | Ascend 950DT |
| 执行方式 | PyPTO-Pro JIT，Cube 与 Vector 协同，支持仅用 Vector 生成块号 |
| 环境依赖 | CANN、PyPTO-Pro、NumPy、PyTorch、torch_npu，测试另需 pytest |
| 验收环境 | PyTorch 2.10.0、torch_npu 2.10.0.post4 |

本算子通过 Python 入口即时编译。强制块占满 128 个名额时直接生成块号。打分时，若边界缓冲区未溢出且窗口内仅有一个候选块，可跳过复算与重选。

## 功能说明

MiniMax M4 稀疏注意力的索引选块算子。对每个 query，在同一文档内选出最多 128 个可见逻辑块，供后续稀疏注意力读取 KV。输出是文档内块号和有效块数，调用方负责将块号映射到实际 KV 存储位置。

每个候选块取 16 个索引头与 4 个中心之间 64 个点积的最大值，除以 $\sqrt{128}$ 得到块分数。开头块与最近块强制保留，其余名额按分数分配。可见块数不超过 128 时返回所有可见块。

## 函数原型

```python
def index_score_topk(
    index_q, index_k, positions, query_docs, doc_lengths, cu_centers,
    *, init_blocks=1, local_blocks=9, use_fp16_score=False,
):
    ...
```

### 参数说明

设 `D` 为文档数，`Tq` 为全部 query 行数，`Tw` 为各文档压缩中心数之和。每 4 个原始 token 形成一个中心，每 16 个 token 构成一个逻辑块。文档末尾不足 4 个 token 仍保留一个中心。

| 参数 | 形状 / 默认值 | 类型与约束 |
| --- | --- | --- |
| `index_q` | `[Tq, 16, 128]` | BF16，同一 NPU 上的连续张量，每行 16 个索引头 |
| `index_k` | `[Tw, 1, 128]` | BF16，与 Q 同设备且连续，按文档紧密拼接 |
| `positions` | `[Tq]` | 文档内从 0 起算的原始 token 位置，−1 表示无效行 |
| `query_docs` | `[Tq]` | 有效行的文档号在 `[0, D)`，允许不同文档交错 |
| `doc_lengths` | `[D]` | 每篇文档的原始 token 数，范围为 0 至 1,048,576 |
| `cu_centers` | `[D+1]` | 从 0 开始，相邻差为对应文档长度除以 4 向上取整，末项为 `Tw` |
| `init_blocks` | `1` | 关键字参数，非负整数，强制保留的开头块数 |
| `local_blocks` | `9` | 关键字参数，正整数，含当前块在内的最近块数，两项之和不超过 128 |
| `use_fp16_score` | `False` | 仅接受 Python `bool`。默认按 FP32 分数排名，`True` 时先舍入至 FP16 再排名 |

### 返回值说明

| 返回值 | 形状 | 含义 |
| --- | --- | --- |
| `block_ids` | `[Tq, 128]` | NPU INT32，前缀为选中的逻辑块号，剩余位置填 −1 |
| `valid_block_counts` | `[Tq]` | NPU INT32，各行有效块数，无效行返回 0 |

两项输出在 Q 所在设备上独立分配，可写且不与输入共享存储。调用不会修改输入。

## 约束说明

六个输入必须位于同一张 NPU，物理存储格式仅支持 ND、NCHW 和 NCDHW。即使逻辑连续，FRACTAL_NZ 等非线性格式也会在发射前被拒绝。Q、K 必须是连续的 BF16 张量。四个元数据张量必须为一维，支持 INT64、INT32、INT16、INT8 和 UINT8，允许非连续步长。连续 INT64 可直接复用，其余在同一张 NPU 上规整为连续 INT64。

Vector 内核校验元数据。入口同步回读一次校验状态，根据结果报告错误或选择执行路径。即使 Tq=0 也会校验，校验通过后才返回空输出。

算子在 Q 所在设备的上下文中获取当前流，调用一次 `torch.npu.get_stream_limit` 查询限额，并将该流传给所有内核。正常返回或发生异常时恢复调用方设备。纯 Vector 路径只需可用的 Vector 核，协同路径至少需要 1 个 Cube 核和 2 个 Vector 核。查询失败、所需限额缺失或可用核数不足时直接报错。

有效位置必须小于所在文档长度。每个 query 只看当前位置所在块和更早的块。同分时小块号优先，最终按块号升序输出。验收范围为 FP32 点积、范数及误差界计算保持有限的输入，包含最终舍入至 FP16 时溢出的情况。

## 调用示例

在仓库根目录运行。第一行用全零分数展示同分选择，第二行为无效行。

```python
import os

import torch
import torch_npu

from ops.pro.minimax_m4.index_score_topk import index_score_topk

device = f"npu:{int(os.getenv('TILE_FWK_DEVICE_ID', '0'))}"
torch.npu.set_device(device)
q = torch.zeros((2, 16, 128), device=device, dtype=torch.bfloat16)
k = torch.zeros((513, 1, 128), device=device, dtype=torch.bfloat16)
positions = torch.tensor([2048, -1], dtype=torch.int64, device=device)
query_docs = torch.tensor([0, -1], dtype=torch.int64, device=device)
doc_lengths = torch.tensor([2049], dtype=torch.int64, device=device)
cu_centers = torch.tensor([0, 513], dtype=torch.int64, device=device)
ids, counts = index_score_topk(
    q, k, positions, query_docs, doc_lengths, cu_centers,
    init_blocks=1, local_blocks=9, use_fp16_score=False,
)
assert counts.tolist() == [128, 0]
assert ids[0].tolist() == [*range(119), *range(120, 129)]
assert ids[1].tolist() == [-1] * 128
```

第一行有 129 个可见块。块 0 和块 120 至 128 必选。块 1 至 119 竞争 118 个名额，分数相同，故排除块 119。

## 验证与复现

在仓库根目录执行。设备编号使用进程可见的逻辑编号。先检查参考实现和测试计划，再选择已配置的 NPU 执行精度和性能测试。

```bash
OP=ops/pro/minimax_m4/index_score_topk

# 离线校验参考实现并预览性能用例
python3 "$OP/tests/assets/gen_golden.py"
python3 "$OP/tests/bench_index_score_topk.py" --dry-run

# 在已配置的 NPU 上验证基础用例与泛化用例
export TILE_FWK_DEVICE_ID=0
python3 "$OP/tests/test_index_score_topk.py"
python3 "$OP/tests/test_index_score_topk_general.py" all

# 默认运行全部 14 组（7 形状 × FP32/FP16）
python3 "$OP/tests/bench_index_score_topk.py"

# 筛选特定形状或精度
python3 "$OP/tests/bench_index_score_topk.py" --shapes 1,5 --rounds 5
python3 "$OP/tests/bench_index_score_topk.py" --shapes 7 --modes fp16
```

也可通过仓库入口 `python3 -m pytest "$OP/tests" --mode jit -q` 执行测试。性能脚本在计时前逐元素核对算子与 [Torch 参考实现](tests/assets/index_score_topk_torch_golden.py)的块号和有效块数。用例选择、计时方法与适用范围见 [RESULTS.md](RESULTS.md)。

## 验收摘要

2026-12-19 在 Ascend 950DT 上完成验收，416 项检查全部通过。380 次数值检查中，两个 INT32 输出均与 NumPy 参考实现逐元素一致。同卡一次完整测量覆盖 14 组，算子端到端等权均值为 910.86 μs，Torch 小算子为 10,923.86 μs。算子相对 Torch 加速 11.99 倍，实测耗时为融合核心理论耗时的 3.69 倍。详见 [RESULTS.md](RESULTS.md)。
