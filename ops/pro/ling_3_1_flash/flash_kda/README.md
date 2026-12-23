# FlashKda 二进制算子（fused TND varlen）

`FlashKda`（ACLNN 入口 `aclnnFlashKda`）是 Kimi Delta Attention（KDA）前向的
**预编译单 kernel 交付件**：一个 MIX kernel 内完成 gate/cumsum、KKT 求逆、
状态链与输出合成（stage1 + `bar_all/sync_all(MIX)` + stage2），对齐 dev JIT
实现 `flash_kda_wrapper` 的语义（varlen 各序列 FP32 状态独立、尾块 pad 行
gate 置零）。公开 ABI 只暴露 `out` 与 `final_state`，其余中间量在算子
workspace 内部流转。

## 算法

记 chunk 大小 `C=64`、头维 `D=128`；`cs` 为 chunk 内逐行累计的 log 衰减
（每 64 行清零），`cs_last` 为该 chunk 末行累计值。以下为单个 chunk 的数学
步骤（与 golden 逐步对应）：

1. **门控**：`gate = lower_bound · sigmoid(exp(a_log) · (g + dt_bias))`，
   取值 `[lower_bound, 0]`；`cs = cumsum(gate)`（chunk 局部）。
2. **L2 归一化**：`qn = q/(‖q‖+ε)`、`kn = k/(‖k‖+ε)`（`ε=1e-6`，除法形式，
   fp32 累积、bf16 存储）；GQA 时 value 头 `hv` 共享 key 头 `hk = hv // (Nv/Nk)`。
3. **衰减操作数**（bf16）：
   `Qd = qn · exp(cs) · scale`、`Kr = kn · exp(cs_last − cs)`、
   `gam = exp(cs_last)`（按 K 维，fp32）。
4. **KKT / Mqk**（下三角，块相对参考行防溢出——每 16 行块用块首行 `ref`
   拆出 `kn·exp(cs−ref)` 与 `kn·exp(ref−cs)` 两个 ≤|kn| 的操作数再相乘）：
   `KKT[i,j] = kn_i·kn_j·exp(cs_i−cs_j)`（严格下三角）、
   `Mqk[i,j] = scale·qn_i·kn_j·exp(cs_i−cs_j)`（causal 含对角）。
5. **三角求逆**：`Tβ = tril_strict(KKT)·β_s`（`β_s = sigmoid(beta)`），
   `Inv = (I + Tβ)⁻¹` 以 **64 项 Neumann 级数** `Σ(−Tβ)^k` 实现。
6. **W / Upre**：`W = Inv·(−β_s)·kn·exp(cs)`（K 侧，bf16）；
   `Upre = Inv·(β_s·v)`（V 侧）。v 先做成 β 加权的 **v_beta hi/lo 双 bf16**
   操作数，M6 两次乘加合成，`Upre` 以 fp32 落 GM（状态链精度关键）。
7. **逐 (序列, 头) 状态链**（fp32 状态，chunk 间顺序递推）：

   ```text
   U_c  = Upre_c + W_c @ S_{c-1}
   O_c  = Qd_c @ S_{c-1} + Mqk_c @ U_c
   S_c  = gam_c ⊙ S_{c-1} + Kr_cᵀ @ U_c
   ```

   `final_state` 为每序列最后 chunk 的 `S`；`out` 由各 `O_c` 按 BSND 拼装。

**varlen/TND**：段边界由 `cu_seqlens` 给出，每段独立 pad 到 64 的倍数；
pad 行的 gate 被显式置零（cumsum 平坦、`gam` 不衰减），pad 行输出恰好为
零并被切除；各序列 FP32 状态完全独立。状态矩阵存储遵循 SPEC `[Dv,Dk]`
方向（golden 为 `[K,V]`，对拍时转置比较）。

## 实现

**单 kernel 两阶段**：一个 MIX kernel 内以两侧成对的
`bar_all + sync_all(MIX)` 作为 stage1→stage2 边界（裸 `sync_all` 会漏排
AIV 侧 MTE3 store，实测数据错——借鉴 attn_epilogue 范式）。stage1 为
跨 work 软水线（每核带一个 work 的 lookahead，cube/vector 段跨单元重叠）：

| 模块 | 单元 | 职责 |
|---|---|---|
| M1 | AIV | gate 激活 + 尾块 gate 清零 + qn/kn L2 归一化 → GM + UB 双缓冲副本（gate slot 乒乓） |
| M2 | AIC | chunk 内 cumsum → `cs`（L1 双缓冲） |
| M3 | AIV | 由 UB 副本算 Qd/Kr/gam 落 GM；从 GM 载 qn/kn 构建 M4 的 L1 NZ 操作数（lk/lq/rW，4×16 行块） |
| M4 | AIC | KKT/Mqk 块矩阵乘（块相对参考行）落 GM |
| M5 | AIV | β 加权 v_beta(hi/lo) 操作数、Mqk 完成块 |
| M6 | AIC | 64 项 Neumann 求逆 + W/Upre 乘加 → GM |
| M7 | AIC+AIV | stage2：逐 (序列, 头) 的状态链与输出合成，按 DV 切片并行 |

跨核依赖全部用显式 event 握手（M1→M3 store 完成、M2→M5 cumsum 发布、
M4→M5 块就绪、M5→M6 v_beta 就绪等，事件号常量集中在文件头）。

**workspace**：单框架缓冲静态切分（qn/kn/v_beta/qd/kr/w/upre/gam/mqk）。
`Nk == Nv` 时 v_beta 对复用 qn/kn 死区（生命周期依据：区域仅被所属 work
的 M1 写/M3 读触碰，M5 的别名写晚同核整整一个 work 迭代，WAR 天然闭合，
无新增同步）；GQA（Nv>Nk）自动关闭复用。T=128K 规格峰值约 8.2 GB
（别名前 10.4 GB）。

**tiling**：host 按 `R×Nv` 与 AIC 核数选 stage2 DV 切片宽度（tiling key
16/64/128 三档编译变体）；`blockDim = min(works, AIC 数)`，
`works = max(Nv·总chunk数, R·Nv·(128/DV))`；对调用方透明。

**数值边界**：cube 侧 L0C 全程 fp32 累积，操作数 bf16（NZ 组包进 L1）；
v_beta hi/lo 拆分保 Upre 的 fp32 精度；`upre` 是唯一的 fp32 大中间量
（2×bf16 头区体积），是 final_state 精度预算的关键。

## 接口契约

| 名称 | 输入/输出 | 形状 | dtype | 说明 |
|---|---|---|---|---|
| q / k | 输入 | `[1, T, Nk, 128]` | bf16 | packed BSND；TND 3-D 由前端自动打包 |
| v / g | 输入 | `[1, T, Nv, 128]` | bf16 | g 为 raw gate 输入 |
| beta | 输入 | `[1, T, Nv]` | bf16 | delta 系数 logits |
| initial_state | 输入 | `[R, Nv, 128, 128]` | fp32 | 每序列独立种子；遵循 SPEC `[Dv,Dk]` 语义 |
| a_log | 输入 | `[Nv]` | fp32 | 门控增益 log |
| dt_bias | 输入 | `[Nv, 128]` | fp32 | 门控偏置 |
| cu_seqlens | 输入 | `[R+1]` | int64 | 变长边界（首 0、末 T、非递减） |
| out | 输出 | `[1, T, Nv, 128]` | bf16 | 注意力输出，BSND |
| final_state | 输出 | `[R, Nv, 128, 128]` | fp32 | 每序列末状态 |

属性：`scale`（默认 `128**-0.5`）、`lower_bound`（默认 `-5.0`）。

约束：`B=1`（TND 打包）；`Nv % Nk == 0`（GQA 整除）；`cu_seqlens` 必须为
int64（前端会自动转换）；`layout_qkv` 仅支持 `"BSND"`。

## 调用方式 A：Python 前端（推荐）

`pypto_gym.flash_kda` 的位置参数与 dev `flash_kda_wrapper` 一一对应（少一个
`layout_qkv`），并复刻三项 host 便利语义：

* `cu_seqlens` 自动转到算子设备并统一 int64（int32 输入就地转换）；
* `initial_state=None` 自动零初始化；
* TND 3-D 形态（rank-3 输入）自动打包为 `[1,T,H,D]`。

```python
import torch, torch_npu
import pypto_gym

pypto_gym.load()
torch.npu.set_device("npu:0")

T, R, NK, NV, D = 172, 3, 2, 4, 128          # segs = [100, 65, 7]
q   = torch.randn(1, T, NK, D, dtype=torch.bfloat16, device="npu:0") * 0.1
k   = torch.randn(1, T, NK, D, dtype=torch.bfloat16, device="npu:0") * 0.1
v   = torch.randn(1, T, NV, D, dtype=torch.bfloat16, device="npu:0") * 0.1
g   = torch.randn(1, T, NV, D, dtype=torch.bfloat16, device="npu:0")
beta = torch.randn(1, T, NV, dtype=torch.bfloat16, device="npu:0") * 0.5
cu  = torch.tensor([0, 100, 165, 172], dtype=torch.int64, device="npu:0")
a_log    = torch.randn(NV, dtype=torch.float32, device="npu:0") * 0.5
dt_bias  = torch.randn(NV, D, dtype=torch.float32, device="npu:0") * 0.1
scale, lower_bound = D ** -0.5, -5.0

out, final_state = pypto_gym.flash_kda(
    q, k, v, g, beta, scale, None, a_log, dt_bias, lower_bound,
    cu_seqlens=cu)                            # initial_state=None → 零种子
# out: [1, 172, 4, 128] bf16；final_state: [3, 4, 128, 128] fp32
```

TND 3-D 形态（与 packed BSND + cu 位等价）：

```python
q3, k3 = q[0], k[0]                           # [T, NK, D]
v3, g3, beta3 = v[0], g[0], beta[0]           # [T, NV, D] / [T, NV]
out, final_state = pypto_gym.flash_kda(
    q3, k3, v3, g3, beta3, scale, None, a_log, dt_bias, lower_bound,
    cu_seqlens=cu)
```

## 调用方式 B：`torch.ops` 直调（aclnn 两段式契约）

原始 dispatcher 入口遵循 aclnn 契约：**张量在前、浮点属性在后**，因此
`scale/lower_bound` 必须用关键字传递；不做任何 host 归一化（形状/dtype/cu
设备与类型需自行满足契约）。

```python
# initial_state 为 REQUIRED 输入：零种子语义需自行构造零张量
init0 = torch.zeros(cu.numel() - 1, NV, D, D, dtype=torch.float32, device="npu:0")
out, final_state = torch.ops.pypto_gym.flash_kda(
    q, k, v, g, beta,
    initial_state=init0,
    a_log=a_log, dt_bias=dt_bias, cu_seqlens=cu,
    scale=scale, lower_bound=lower_bound)
```

两个入口走同一个编译 kernel，结果逐位一致。

## 运行前提

```bash
# custom 包安装到 CANN 的 opp 后，新终端只需加载 CANN 环境：
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export TILE_FWK_DEVICE_ID=0     # 卡号，默认 0
```

## 测试

```bash
pytest ops/pro/ling_3_1_flash/flash_kda/tests/test_flash_kda.py --mode torch -q
# 泛化 / 精度（CPU FP32 参考值）/ 确定性 / 拒绝，含 T=128K 大规格
```

该二进制交付没有 JIT 公开入口，默认 `--mode jit` 会 skip；请使用
`--mode torch`（安装 run 包）或 `--mode aclnn`（编译 bridge）。
