# FusedRecurrentKda 二进制算子（packed TND decode）

`FusedRecurrentKda`（ACLNN 入口 `aclnnFusedRecurrentKda`）是 Kimi Delta
Attention（KDA）**decode 前向**的预编译单 kernel 交付件。与
`flash_kda` 的 chunk 内 KKT/Neumann 求逆不同，本算子按 token 顺序递推
delta-rule 状态，适用于每段只有少量 token 的 decode/varlen 场景。

当前交付只支持 **packed TND（物理布局 BSND）**：`B=1`，token 段由
`cu_seqlens` 划分。

## 算法

记 `C` 为无（本算子不分 chunk），头维 `D=128`，`GQA=Nv/Nk`。

1. **L2 归一化**

   - `qn = q / sqrt(sum(q²) + 1e-6)`，再乘 `scale`；
   - `kn = k / sqrt(sum(k²) + 1e-6)`，**不乘** `scale`；
   - 除法形式，fp32 累积。
2. **门控**

   - `gate = sigmoid(exp(a_log) · (g + dt_bias))`
   - `decay = lower_bound · gate`，取值 `[lower_bound, 0]`
   - `d = exp(decay)`（逐 K 维 128 向量）
   - `beta_act = sigmoid(beta)`（逐 token、逐 head 的标量）
3. **逐 token 状态递推**，状态 `S` 为 `[Dv, Dk]`、fp32：

   ```text
   sk[dv]       = Σ_j S[dv,j] · d[j] · kn[j]
   delta[dv]    = (v[dv] - sk[dv]) · beta_act
   S_new[dv,j]  = S[dv,j] · d[j] + delta[dv] · kn[j]
   out[dv]      = Σ_j S_new[dv,j] · qn_scaled[j]
   ```

   每个 token 递推后把 `S_new` 写回状态池；segments 之间状态完全独立。
4. **输出**：`out` 从 fp32 转 bf16；`state` 保持 fp32。

**TND 语义**：段 `i` 的输入状态从状态池槽 `cu[i]` 读取，随后每个 token
的 `S_new` 依次写入 `state[cu[i] + t]`。因此：

- 初始状态放在 `state[cu[i]]`；
- 段 `i` 的最终状态在 `state[cu[i+1] - 1]`；
- `state` 是输入兼输出池，`pool` 必须至少为 `T`。

## 实现

- **单 kernel、纯 Vector**：一个 `@pl.jit` kernel 内完成
  L2 normalize、gate/beta 激活、delta-rule 状态更新和输出归约；
  不使用 Cube/矩阵乘。
- **work item 划分**：`(segment, value_head, row_block)` 三维划分。
  `row_block` 可取 16/32/64/128；host 根据 `R·Nv` 与 AIV 核数自动选择
  32/64/128，也支持用 `KDA_ROW_BLOCK` 强制指定。
- **状态 UB 双缓冲**：`KDA_STATE_DEPTH` 默认 2，状态 tile 在 UB 中轮转，
  下一个 work item 的状态 DMA 可与当前计算重叠；设为 1 可退回单缓冲。
- **GQA**：value head `hv` 共享 key head `kv_h = hv // (Nv/Nk)`；
  `Nv % Nk == 0`。
- **workspace**：仅 `1024` B routing workspace；主要数据在输入/输出
  GM 和 UB 中流转。
- **无 layout 分支**：host tiling 只接受 `layout="BSND"`、`tnd=1`；
  Python 前端的 `layout="TND"` 只是把 3-D 输入打包成同一套 packed BSND ABI。

## 接口契约

| 名称        | 输入/输出 | 形状                  | dtype | 说明                                                |
| ----------- | --------- | --------------------- | ----- | --------------------------------------------------- |
| query / key | 输入      | `[1,T,Nk,128]`      | bf16  | packed BSND；TND 3-D 由前端打包                     |
| value / g   | 输入      | `[1,T,Nv,128]`      | bf16  |                                                     |
| beta        | 输入      | `[1,T,Nv,1]`        | bf16  |                                                     |
| state       | 输入/输出 | `[pool,Nv,128,128]` | fp32  | 每 token 状态快照池；`pool>=T`                    |
| a_log       | 输入      | `[Nv]`              | fp32  |                                                     |
| dt_bias     | 输入      | `[Nv,128]`          | fp32  |                                                     |
| ssm         | 内部输入  | `[1]`               | int64 | ABI 占位，torch dispatcher 内部注入，调用方无需提供 |
| na          | 内部输入  | `[1]`               | int64 | ABI 占位，torch dispatcher 内部注入，调用方无需提供 |
| cu_seqlens  | 输入      | `[R+1]`             | int64 | 首 0、末 T、非递减                                  |
| output      | 输出      | `[1,T,Nv,128]`      | bf16  |                                                     |
| state       | 输出      | 同输入                | fp32  | 原地更新，返回 per-token 快照池                     |

属性：

- `layout`：仅 `"BSND"`；
- `scale`：默认 `128**-0.5`；
- `lower_bound`：默认 `-5.0`；
- `use_p1`：仅 `0`；
- `tnd`：仅 `1`。

约束：

- `B=1`，`D=128`；
- `T>=1`，`R>=1`，`Nv % Nk == 0`；
- `pool >= T`；
- `cu_seqlens[0]=0`、`cu_seqlens[-1]=T`、非递减；不支持空段。

## 调用方式 A：Python 前端（推荐）

```python
import torch
import torch_npu
import pypto_gym

pypto_gym.load()
dev = "npu:0"

# segs = [3, 5, 8] -> R=3, T=16
T, R, NK, NV, D = 16, 3, 1, 4, 128
q = torch.randn(1, T, NK, D, dtype=torch.bfloat16, device=dev)
k = torch.randn(1, T, NK, D, dtype=torch.bfloat16, device=dev)
v = torch.randn(1, T, NV, D, dtype=torch.bfloat16, device=dev)
g = torch.randn(1, T, NV, D, dtype=torch.bfloat16, device=dev)
beta = torch.randn(1, T, NV, 1, dtype=torch.bfloat16, device=dev)

# state 是 per-token 快照池：初始状态放在 state[cu[i]]
state = torch.zeros(T, NV, D, D, dtype=torch.float32, device=dev)
cu = torch.tensor([0, 3, 8, 16], dtype=torch.int64, device=dev)
a_log = torch.randn(NV, dtype=torch.float32, device=dev) * 0.5
dt_bias = torch.randn(NV, D, dtype=torch.float32, device=dev) * 0.5
scale, lower_bound = D ** -0.5, -5.0

state_out, out = pypto_gym.fused_recurrent_kda(
    q, k, v, state, beta, g, scale, a_log, dt_bias, lower_bound,
    "BSND", cu_seqlens=cu)
# out:       [1,16,4,128] bf16
# state_out: [16,4,128,128] fp32
# 每段 final state: state_out[[2, 7, 15]]
```

### TND 3-D 输入

Python 前端接受 3-D TND 输入，自动打包为 kernel 的 4-D packed BSND ABI，
并把输出恢复为 3-D：

```python
state_out, out3 = pypto_gym.fused_recurrent_kda(
    q[0], k[0], v[0], state, beta[0].squeeze(-1), g[0],
    scale, a_log, dt_bias, lower_bound,
    "TND", cu_seqlens=cu)
# out3: [16,4,128]
```

`beta` 3-D 形式还支持 `[T,Nv,1]`。

## 调用方式 B：`torch.ops` 直调

原始 dispatcher 入口不做 host 归一化，只接受 `layout="BSND"` 和 4-D
输入；`state` 必须按 4-D ABI 提供，`ssm`/`na` 由 dispatcher 内部注入。

```python
state_out, out = torch.ops.pypto_gym.fused_recurrent_kda(
    q, k, v, state, beta, g, scale, a_log, dt_bias, lower_bound,
    "BSND", cu_seqlens=cu)
```

返回值为 `(state, output)`，其中 `state` 与输入状态池同一 tensor，已被
原地更新。

## 构建与安装

```bash
python3 build_ci.py --pkg-type run --ops fused_recurrent_kda --soc ascend950
```

将 run 包安装到指定 opp 目录后加载环境：

```bash
mkdir -p /tmp/opp_fused
bash build_out/run/ascend950/cann-950-pypto_gym_*.run \
  --quiet --install --install-path=/tmp/opp_fused

source /tmp/opp_fused/vendors/pypto_gym/bin/set_env.bash
export TILE_FWK_DEVICE_ID=1
```

## 测试

```bash
pytest ops/pro/ling_3_1_flash/fused_recurrent_kda/tests/test_fused_recurrent_kda.py \
  --mode torch -q
```

当前测试通过 `tests/common/op_caller.py` 选择入口，看护两个 TND 典型用例：

- `test_tnd_precision`：packed BSND + `cu_seqlens`，对 CPU golden；
- `test_tnd_3d_frontend`：3-D TND frontend，输出 shape 和数值对 CPU golden。

该二进制交付没有 JIT 公开入口，默认 `--mode jit` 会 skip；请使用
`--mode torch`（安装 run 包）或 `--mode aclnn`（编译 bridge）。
