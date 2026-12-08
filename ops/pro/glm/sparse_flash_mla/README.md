# sparse_flash_mla

## 产品支持情况

| 项目 | 说明 |
| :--- | :--- |
| 硬件平台 | Ascend 950DT（`Ascend950DT_9572`，`NpuArch=3510`）；cube 28 核 / vector 56 核 |
| 使用的计算单元 | AI Cube（AIC）与 AI Vector（AIV）协同 |
| 软件环境 | CANN 9.3.0、PyPTO-Pro（pypto 0.3.0）、torch 2.13.0、torch_npu 2.13.0 |
| 设备侧 kernel 名 | `sparse_flash_mla_kernel`；JIT 名包含 Query 数、KV 长度与补齐后的索引宽度 |
| 输入数据类型 | Q、KV 为 BF16；稀疏索引、有效长度为 INT32；sink 为 FP32 |
| 输出数据类型 | `out` 为 BF16，`lse` 为 FP32 |
| 支持的形状 | H=64、D=512、KV head=1；六档 TopK=2051 测试形状见 `RESULTS.md` |

## 功能说明

`sparse_flash_mla` 根据每条 Query 的稀疏索引，从共享 KV 池收集候选向量，完成稀疏
Attention 前向。64 个 Query head 共用一份索引，KV 同时作为 K 和 V；输入只读。
重复索引保留其每次出现的权重。投影、位置编码和 TopK 选择由调用方完成。

### 计算过程

对 Query `t`、head `h`，有效位置集合为：

$$
J_t=\{j\mid j<\mathrm{topk\_length}[t],\ 0\le\mathrm{index}[t,j]<T2\}.
$$

$$
s_{t,h,j}=\mathrm{softmax\_scale}\,q_{t,h}^{\top}kv_{\mathrm{index}[t,j]},\qquad
Z_{t,h}=\exp(\mathrm{sink}_h)+\sum_{j\in J_t}\exp(s_{t,h,j}),
$$

$$
out_{t,h}=\frac{\sum_{j\in J_t}\exp(s_{t,h,j})kv_{\mathrm{index}[t,j]}}{Z_{t,h}},
\qquad lse_{t,h}=\log Z_{t,h}.
$$

sink 只进入分母，不对应额外 Value。实现以 BF16 中间权重参与 PV，分母与 PV 累加使用
FP32，最后写 BF16 out 和 FP32 LSE。切分与流水细节见 `DESIGN.md`。

## 函数原型

```python
# 把 op_kernel 目录加入 sys.path 后：
from sparse_flash_mla import sparse_flash_mla

sparse_flash_mla(
    q, ori_kv, ori_sparse_indices, ori_topk_length, sinks, softmax_scale,
    out=None, lse=None, block_dim=None, key_block=None,
    store_l2_hint=None, l2_hint=None, q_l2_hint=None,
) -> tuple[torch.Tensor, torch.Tensor]
```

### 参数说明

| 参数 | 形状 | 类型 | 必选/默认 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `q` | `[T1,64,512]` | BF16 | 必选 | Query |
| `ori_kv` | `[T2,1,512]` | BF16 | 必选 | 共享 KV 池，同时作为 K、V |
| `ori_sparse_indices` | `[T1,1,K]` | INT32 | 必选 | 稀疏索引；非法索引被 mask |
| `ori_topk_length` | `[T1,1]` | INT32 | 必选 | 每条 Query 的有效前缀长度 |
| `sinks` | `[64]` | FP32 | 必选 | 每个 head 的额外 logit |
| `softmax_scale` | — | float | 必选 | QK 缩放；六档为 `1/sqrt(512)` |
| `out` | `[T1,64,512]` | BF16 | `None` | 可选输出复用；默认分配 |
| `lse` | `[1,T1,64]` | FP32 | `None` | 可选输出复用；默认分配 |
| `block_dim` | — | int | `None` | 默认设备 Cube 核数 |
| `key_block` | — | int | `None` | 等价于 128；当前入口仅接受 128 |
| `store_l2_hint` | — | `pl.TStoreL2Hint` | `None` | 默认 `NotAllocClean` |
| `l2_hint` | — | `pl.TLoadL2Hint` | `None` | KV 读取缓存策略；默认平台策略 |
| `q_l2_hint` | — | `pl.TLoadL2Hint` | `None` | Q 读取缓存策略；默认平台策略 |

### 返回值说明

返回 `(out, lse)`，形状分别为 `[T1,64,512]` 和 `[1,T1,64]`。
传入输出缓冲时，结果写入该缓冲。有效集合为空且 sink 为负无穷时，out 为零、LSE 为负无穷。

## 约束说明

- H=64、D=512、KV head=1；T1、T2、K 为正数。
- 输入和可选输出必须连续、位于同一 NPU，并满足参数表的 dtype 与 shape。
- Host 对 dtype、形状、连续性、设备一致性及启动参数显式校验；非法输入抛出 `TypeError` 或 `ValueError`，校验在 `python -O` 下仍有效。
- 有效前缀长度应位于 `[0,K]`；长度与索引合法性在 kernel 中处理，不拷回 host 校验。
- 索引物理行按 128 补齐，额外位置填 −1；逻辑 K 和有效长度保留。TopK=2051 包含全部 2051 项。
- exp 采用直接累计方式；已验证的随机输入范围为 `[-1,1]`，详见 `RESULTS.md`。
- wrapper 负责索引补齐、输出分配、JIT 缓存和启动；这些辅助任务与主 kernel 的计时范围见 `RESULTS.md`。

## 调用示例

```python
import math
import torch
import torch_npu

from sparse_flash_mla import sparse_flash_mla

T1, T2, H, D, K = 8, 4096, 64, 512, 2051
q = (torch.rand(T1, H, D) * 2 - 1).bfloat16().npu()
kv = (torch.rand(T2, 1, D) * 2 - 1).bfloat16().npu()
indices = torch.randint(0, T2, (T1, 1, K), dtype=torch.int32).npu()
lengths = torch.full((T1, 1), K, dtype=torch.int32).npu()
sinks = torch.full((H,), -float("inf"), dtype=torch.float32).npu()

out, lse = sparse_flash_mla(q, kv, indices, lengths, sinks, 1 / math.sqrt(D))
torch.npu.synchronize()
```

示例依赖的文件分布在算子目录下：

```text
sparse_flash_mla/
├── README.md                         # 本文件：接口与用法
├── DESIGN.md                         # 设计说明：阶段划分、切分与流水
├── RESULTS.md                        # 结果说明：用例、精度与性能
├── __init__.py
├── op_kernel/
│   ├── __init__.py
│   └── sparse_flash_mla.py           # 算子本体（kernel + 公开 wrapper）
└── tests/
    ├── test_sparse_flash_mla.py       # 测试入口（pytest 与命令行）
    └── assets/
        └── gen_golden.py             # CPU/NPU 参考实现与精度判据
```

测试与参考实现自检可在仓库根目录运行：

```bash
# conftest.py 统一注入 tests/、tests/assets/、op_kernel/ 路径
TILE_FWK_DEVICE_ID=0 pytest ops/pro/glm/sparse_flash_mla/tests --mode jit -q

# 参考实现自检（NPU 模式与 CPU 模式交叉校验）
python ops/pro/glm/sparse_flash_mla/tests/assets/gen_golden.py
```

默认按固定种子生成输入；`SMLA_INPUT_DIR` 可选指定包含 `s{T1}_kv{T2}/inputs.pt` 的目录。
用例清单、精度标准与性能采集命令见 `RESULTS.md`。
