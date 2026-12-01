# flash_kda — Flash Kimi Delta Attention（融合两阶段 prefill）

`flash_kda` 的 PyPTO-Pro 融合实现：Kimi Delta Attention prefill 融合为**单个** AICore kernel（stage1 段 + `sync_all(MIX)` 全局屏障 + stage2 段），由单入口 `flash_kda_wrapper` 启动（dense 与 TND 各一次 launch，无第二次 kernel 下发）。

## 产品支持情况

- Ascend 950PR / 950DT：支持。

## 功能说明

**stage1 段**（flat `(chunk, head)` 软件流水）完成块内预计算：门控激活与 Q/K L2 归一化 → 块内累积门控 `cs`（chunk 内 cumsum，跨 chunk 清零）→ 衰减 Query/Key 与块末衰减 → KKT / Mqk（块相对逐行归一化形式，避免 exp 上溢）→ Neumann 求逆 `(I+T)⁻¹` 与融合 `W`/`Upre`。中间量写入 GM 工作区。

两段之间由一条顶层 `pl.system.sync_all(core_type=pl.SyncCoreType.MIX)` 全局屏障衔接（替代原先两次 launch 的 kernel 边界）：stage1 的全部 GM 中间结果（qd/kr/gam/mqk/w/upre）对 stage2 段的 MTE2/UB 读可见；stage1 的手写核间事件在屏障前 set==wait 全部清空（kn/cs-done 两条通道各余 1 个 token，stage2 不复用 7/14），其余通道可跨段复用。

块内常量（合并掩码 `sl_mask`、累积门控下三角 `L_tril`、Neumann 种子单位阵 `eye64`）全部在 kernel 内部由 INT32 lane 索引构造（`ltril_rows_vf` / `eye_rows_vf` 等），不经 GM 传入：dense 与 TND（varlen）每调用均仅 1 次 AICore kernel launch，无任何 host 侧小算子；`lower_bound`/`scale` 以 kernel 标量参数（launch host args）下发，无 per-call H2D。

**stage2 段**（每个 `(batch, value head)` 按 $D_v$ 切成 `128/DV` 个 dv 切片；`DV` 由编译期 tiling key `Stage2VRows` 选择——dense ∈ {16,64,128}、TND ∈ {16,64}（仅当段数×V head 数 ≥ 2×核数的大网格时用 128），见 `_stage2_v_rows`）完成跨块递推与输出合成，状态 S 常驻 UB 不落 GM：

$$
\Delta_c = U_{pre,c} + W_c S_{c-1}^{\top},\qquad
O_c = Q_{d,c} S_{c-1}^{\top} + M_{qk,c}\,\Delta_c,\qquad
S_c = S_{c-1}\operatorname{diag}(\mathrm{gam}_c) + \Delta_c^{\top} K^{r}_c
$$

## 接口

```python
flash_kda_wrapper(q, k, v, g, beta, scale, initial_state,
                  a_log, dt_bias, lower_bound,
                  layout_qkv="BSND", cu_seqlens=None)
    -> (out, final_state)
```

### dense 模式（`cu_seqlens=None`，BSND / BNSD）

> **⚠️ 长度对齐要求**：dense 路径要求 `S` 为 **64 的整倍数**（`S >= 64`）。
> **非 64 对齐或变长场景必须走下方 varlen 模式**——
> 且无需任何预 padding：单条不对齐序列只要传 `cu_seqlens=[0, S]`（或直接用 TND 3-D 形态），
> 补零在 kernel 片上完成，无 GM padding 拷贝，额外开销为零。

| 参数 | 类型 | shape | 说明 |
|---|---|---|---|
| `q` / `k` | bf16 | `[B,S,Nk,D]`（BSND）或 `[B,Nk,S,D]`（BNSD） | 原始 query/key（核内做 L2 归一化与 scale） |
| `v` | bf16 | `[B,S,Nv,D]` / `[B,Nv,S,D]` | value |
| `g` | bf16 | `[B,S,Nv,D]` / `[B,Nv,S,D]` | 原始门控输入（核内激活） |
| `beta` | bf16 | `[B,S,Nv]` / `[B,Nv,S]` | beta logit（核内 sigmoid） |
| `scale` | float | — | query 缩放系数（一般传 `D**-0.5`） |
| `initial_state` | fp32 | `[B,Nv,Dv,Dk]` | 初始循环状态（无初态传全零张量） |
| `a_log` | fp32 | `[Nv]` | 门控系数（核内取 exp） |
| `dt_bias` | fp32 | `[Nv,D]` | 门控偏置 |
| `lower_bound` | float | `[-5, 0]` | 门控下界 |
| `layout_qkv` | str | — | `"BSND"` / `"BNSD"` |

返回：`(out [B,S,Nv,D] bf16, final_state [B,Nv,Dv,Dk] fp32)`。

### varlen 模式（`cu_seqlens` 给定或 `layout_qkv="TND"`）

> **适用：一切非 64 对齐 / 变长 / 多段场景。** 段边界（`cu_seqlens` 取值）不需要 64 对齐，
> 单条不对齐序列传 `cu_seqlens=[0, S]` 即可；TND 与 packed BSND+cu 是同一 kernel，
> 结果 bit 一致、性能相同。

- packed token-major 输入：4-D `[1,T,H,D]`（packed BSND）或 3-D `[T,Nk,D]`（TND）；
- `cu_seqlens`：int32/int64 `[N+1]`，device 上，`cu[0]==0`、`cu[-1]==T`，各段非空（段长任意，含单 token）；
- 序列按 64-token chunk 核内补零（无 GM padding 拷贝），各序列状态独立，无论序列数均只 1 次 kernel launch；
- 任务网格只分派真实 chunk 数（$\sum_i \lceil len_i/64 \rceil \times N_{v}$，按 chunk-major 序遍历）：
  长度为 64 整数倍的段不再产生空 chunk 的流水槽位；同一核相邻任务的 chunk 序号单调递增，
  段边界由增量游标推进（`tnd_advance_chunk`），替代逐任务全量重扫 `cu_seqlens`；
- 返回：`(out [1,T,Nv,D] bf16, final_state [N,Nv,Dv,Dk] fp32)`。

## 使用示例

```python
import torch, torch_npu
from ops.pypto_pro.ling_3_1_flash.flash_kda.flash_kda import flash_kda_wrapper

B, S, Nk, Nv, D = 1, 4096, 4, 4, 128
dev = "npu:0"
q   = torch.randn(B, S, Nk, D, dtype=torch.bfloat16, device=dev)
k   = torch.randn(B, S, Nk, D, dtype=torch.bfloat16, device=dev)
v   = torch.randn(B, S, Nv, D, dtype=torch.bfloat16, device=dev)
g   = torch.randn(B, S, Nv, D, dtype=torch.bfloat16, device=dev)
beta = torch.randn(B, S, Nv, dtype=torch.bfloat16, device=dev)
a_log    = torch.randn(Nv, dtype=torch.float32, device=dev)
dt_bias  = torch.randn(Nv, D, dtype=torch.float32, device=dev)
init_s   = torch.zeros(B, Nv, D, D, dtype=torch.float32, device=dev)

out, final_state = flash_kda_wrapper(
    q, k, v, g, beta, scale=D ** -0.5, initial_state=init_s,
    a_log=a_log, dt_bias=dt_bias, lower_bound=-5.0, layout_qkv="BSND")
```

varlen（两条序列打包，T=200=128+72）：

```python
T = 200
cu = torch.tensor([0, 128, 200], dtype=torch.int32, device=dev)
out, final_state = flash_kda_wrapper(
    q.view(1, T, Nk, D), k.view(1, T, Nk, D), v.view(1, T, Nv, D),
    g.view(1, T, Nv, D), beta.view(1, T, Nv), scale=D ** -0.5,
    initial_state=torch.zeros(2, Nv, D, D, dtype=torch.float32, device=dev),
    a_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
    layout_qkv="BSND", cu_seqlens=cu)
```

TND（3-D token-major，无 batch 轴；与 packed BSND 走同一 TND kernel，结果逐位一致）：

```python
T = 200
cu = torch.tensor([0, 128, 200], dtype=torch.int32, device=dev)
out, final_state = flash_kda_wrapper(
    q[0], k[0], v[0], g[0], beta[0],          # [T,Nk,D]×2 / [T,Nv,D] / [T,Nv]
    scale=D ** -0.5,
    initial_state=torch.zeros(2, Nv, D, D, dtype=torch.float32, device=dev),
    a_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
    layout_qkv="TND", cu_seqlens=cu)
```

注意：TND 形态要求 q/k/g 为 3-D `[T,Nk(Dv),D]`、beta 为 2-D `[T,Nv]`；返回值仍带 batch 轴（`out [1,T,Nv,D]`、`final_state [N,Nv,D,D]`）。

**非 64 对齐单序列**（最常见误区：以为必须补齐到 64 才能用）——传 `cu_seqlens=[0, S]` 即可，不要自行补零：

```python
S = 100                                   # 非 64 对齐
cu = torch.tensor([0, S], dtype=torch.int32, device=dev)
out, final_state = flash_kda_wrapper(
    q.view(1, S, Nk, D), k.view(1, S, Nk, D), v.view(1, S, Nv, D),
    g.view(1, S, Nv, D), beta.view(1, S, Nv), scale=D ** -0.5,
    initial_state=torch.zeros(1, Nv, D, D, dtype=torch.float32, device=dev),
    a_log=a_log, dt_bias=dt_bias, lower_bound=-5.0,
    layout_qkv="BSND", cu_seqlens=cu)     # 补零在核内完成，开销为零
```

## 约束与限制

- `Dk = Dv = D = 128`，固定；
- dense 模式 `S` 必须为 64 的正整数倍；**非对齐 / 变长请改用 varlen 模式**（传 `cu_seqlens` 或 `layout_qkv="TND"`，单条不对齐序列传 `cu_seqlens=[0, S]`，切勿自行预 padding）；
- GQA：`Nv % Nk == 0`；
- 规格上限（冻结 SPEC 验收边界）：`B <= 64`（varlen 即段数 `R <= 64`）、`Nk <= 64`、`Nv <= 96`；
- `lower_bound ∈ [-5, 0]`；
- varlen 要求 packed batch size 为 1，且仅支持 packed BSND 语义；
- 状态方向为 `[Dv, Dk]`（与 cannbot-dsl 参考一致；与 fla naive 的 `[K,V]` 方向互为转置）；
- 输入 bf16、状态 fp32、输出 bf16；所有张量须在同一 NPU 上且连续。

## 文件列表

| 文件 | 作用 |
|---|---|
| `flash_kda_impl.py` | kernel 实现：融合主 kernel `flash_kda_kernel`（stage1 段 + sync_all + stage2 段）与 TND 变体 `flash_kda_tnd_kernel` + 公开入口 `flash_kda_wrapper` |
| `README.md` | 本文件：接口、约束与使用说明 |
