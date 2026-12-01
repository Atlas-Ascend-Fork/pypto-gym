# fused_recurrent_kda — 递归 KDA decode

`fused_recurrent_kda` 的 PyPTO-Pro 实现：逐 token 的 gated delta-rule 递归 decode kernel（单 Vector section），面向 decode / MTP 短序列场景，与 cannbot-dsl 参考实现 bit-level 对齐。

## 产品支持情况

- Ascend 950PR / 950DT：支持。

## 功能说明

对每个 `(batch, value head)` 逐 token 执行（全部 fp32 计算）：

1. **L2 归一化 Q/K**（div 形式，eps=1e-6 在 sqrt 内）：`q_scaled = q/sqrt(Σq²+1e-6)·scale`；k 归一化但不乘 scale；
2. **门控激活**：`decay = lower_bound·sigmoid(exp(A_log)·(g+dt_bias))`（per-D，128 维）；`beta_act = sigmoid(beta)`（标量）；
3. **状态递推**（状态 `[Dv,Dk]` fp32，跨 token 常驻 UB）：

$$
sk = \textstyle\sum_j S_{t-1}[dv,j]\cdot d[j]\cdot \bar k[j],\quad
\delta = \beta\,(v - sk),\quad
S_t = S_{t-1}\odot d + \delta\,\bar k^{\top},\quad
o_t = S_t\,\bar q
$$

4. **输出** bf16 写 GM；状态 fp32 in-place 快照写回状态池。

## 接口

```python
fused_recurrent_kda_wrapper(query, key, value, state, beta, g,
                            scale, A_log, dt_bias, lower_bound,
                            layout_qkv,
                            *, ssm_state_indices=None,
                            num_accepted_tokens=None,
                            cu_seqlens=None)
    -> (state, output)
```

| 参数 | 类型 | shape | 说明 |
|---|---|---|---|
| `query` | bf16 | `[B,S,Nk,D]`（BSND）或 `[B,Nk,S,D]`（BNSD） | 原始 query（核内归一化 + scale） |
| `key` | bf16 | 同 query 布局 | 原始 key（核内归一化，不乘 scale） |
| `value` | bf16 | `[B,S,Nv,D]` / `[B,Nv,S,D]` | value |
| `state` | fp32 | `[pool, Nv, 128, 128]` | 循环状态池，**in-place 更新** |
| `beta` | bf16 | `[B,S,Nv]` / `[B,Nv,S]` | beta logit（核内 sigmoid） |
| `g` | bf16 | `[B,S,Nv,D]` / `[B,Nv,S,D]` | 原始门控输入（核内激活） |
| `scale` | float | — | query 缩放（一般 `D**-0.5`） |
| `A_log` | fp32 | `[Nv]` | 门控系数（核内取 exp） |
| `dt_bias` | fp32 | `[Nv,D]` | 门控偏置 |
| `lower_bound` | float | `[-5, 0]` | 门控下界 |
| `layout_qkv` | str | — | `"BSND"` / `"BNSD"` |
| `ssm_state_indices` | int64，可选 | `[B·S]` | 状态池槽号；缺省时按 `b·S+t` 算术槽寻址 |
| `num_accepted_tokens` | int64，可选 | `[B]` | 每 batch 已接受 token 数；缺省按 1 |
| `cu_seqlens` | int32/int64，可选 | `[N+1]` | TND varlen 累计序列长度（`cu[0]==0`、`cu[-1]==T`） |

返回：`(state, output)` —— `state` 为更新后的状态池（与入参同一张量），`output` 为 bf16，布局与输入一致。

### 状态池槽位语义（dense）

- 初态槽：`ssm[b·S + na[b] − 1]`（最后接受 token 的快照）；
- 快照槽：token t 写 `ssm[b·S + t]`；
- `ssm` / `na` 均缺省时：`ssm[b·S+t] = b·S+t`（即 pool 需 ≥ `B·S` 个槽，等价逐 batch 顺序排布）。

### varlen（`cu_seqlens`）

- packed batch size 为 1：`query [1,T,Nk,D]`（BSND）或 `[1,Nk,T,D]`（BNSD）；
- 单次 launch 覆盖所有 segment，序列间状态不跨越；
- `state` 为 `[T, Nv, D, D]`：序列 i 从槽 `cu[i]` 读初态、原地快照更新 `[cu[i], cu[i+1])`，终态位于槽 `cu[i+1]−1`；
- `ssm_state_indices` / `num_accepted_tokens` 不适用于 varlen 路径。

## 使用示例

```python
import torch, torch_npu
from ops.pypto_pro.ling_3_1_flash.fused_recurrent_kda.fused_recurrent_kda_impl import (
    fused_recurrent_kda_wrapper)

B, S, Nk, Nv, D = 2, 1, 4, 4, 128        # decode：每 batch 1 个 token
dev = "npu:0"
pool = 8
state = torch.zeros(pool, Nv, D, D, dtype=torch.float32, device=dev)
args = dict(
    query=torch.randn(B, S, Nk, D, dtype=torch.bfloat16, device=dev),
    key=torch.randn(B, S, Nk, D, dtype=torch.bfloat16, device=dev),
    value=torch.randn(B, S, Nv, D, dtype=torch.bfloat16, device=dev),
    beta=torch.randn(B, S, Nv, dtype=torch.bfloat16, device=dev),
    g=torch.randn(B, S, Nv, D, dtype=torch.bfloat16, device=dev),
    scale=D ** -0.5,
    A_log=torch.randn(Nv, dtype=torch.float32, device=dev),
    dt_bias=torch.randn(Nv, D, dtype=torch.float32, device=dev),
    lower_bound=-5.0,
    layout_qkv="BSND",
)
state, output = fused_recurrent_kda_wrapper(state=state, **args)
```

## 约束与限制

- `Dk = Dv = D = 128`，固定；GQA：`Nv % Nk == 0`；
- `state` 必须为 fp32，in-place 更新；其余输入 bf16、输出 bf16；
- `lower_bound ∈ [-5, 0]`；
- 自定义槽路径（P1）：`ssm_state_indices` / `num_accepted_tokens` 必须为 int64 且连续；
- varlen 路径要求 packed batch size 为 1，且不支持 ssm/na 自定义槽；
- 所有张量须在同一 NPU 上且连续；
- `row_block` 由 wrapper 自动选择（`B·Nv ≤ 16 → 32`，否则 64），无需配置。

## 文件列表

| 文件 | 作用 |
|---|---|
| `fused_recurrent_kda_impl.py` | kernel 实现：常量、UB 布局表、vector function、`@pl.jit` kernel 与 wrapper |
