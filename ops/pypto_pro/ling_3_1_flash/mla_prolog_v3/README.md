# MlaPrologV3（PyPTO-Pro）

为百灵 Ling 3.1 Flash 储备的 MLA 前处理融合算子，位于 `ops/pypto_pro/ling_3_1_flash/mla_prolog_v3/`。现有验证覆盖独立算子调用，百灵模型的端到端集成待验证。

## 产品支持情况

- Ascend 950PR / 950DT，非量化 BF16，实板验证使用 CANN 9.2.0。

## 功能说明

实现 MLA 的输入下投影、CQ/KV RMSNorm、query 上投影、逐头 UK 投影和 RoPE，并原地更新 KV/KR cache。算子发射一个混合 Cube/Vector `@pl.jit`。两路 gamma 和 sin/cos 以 BF16 传入 kernel，由 RMSNorm 和 RoPE 的 VF 转成 FP32 后计算。连续输入无需发射独立 Cast，非连续输入仍可能发生连续化拷贝。

```text
CQ = qc_qr_scale × RMSNorm(x @ W_DQ, gamma_cq)
QCQR = CQ @ W_UQQR，重排为 [T,128,192]
query[t,h] = QCQR[t,h,:128] @ W_UK[h]
query_rope[t,h] = RoPE(QCQR[t,h,128:])
KV = kc_scale × RMSNorm((x @ W_DKVKR)[:,:512], gamma_ckv)
KR = RoPE((x @ W_DKVKR)[:,512:])
```

## 函数原型

```python
mla_prolog_v3(
    token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
    rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
    kv_cache, kr_cache, cache_index=None, *,
    cache_mode="PA_BSND", query_norm_flag=False,
    rmsnorm_epsilon_cq=1e-5, rmsnorm_epsilon_ckv=1e-5,
    qc_qr_scale=1.0, kc_scale=1.0,
)
```

### 参数说明

T 为 token 总数，三维输入时 T=B×S。固定 N=128、Hcq=1536、Hckv=512、D=128、Dr=64。

| 参数 | shape / 类型与含义 |
| --- | --- |
| token_x | `[T,He]` 或 `[B,S,He]`，BF16 |
| weight_dq | 逻辑 `[He,1536]`，BF16 FRACTAL_NZ 物理数据 |
| weight_uq_qr | 逻辑 `[1536,24576]`，BF16 FRACTAL_NZ |
| weight_dkv_kr | 逻辑 `[He,576]`，BF16 FRACTAL_NZ |
| weight_uk | `[128,128,512]`，BF16 ND |
| rmsnorm_gamma_cq / ckv | `[1536]` / `[512]`，BF16 |
| rope_sin / rope_cos | `[T,64]` 或 `[B,S,64]`，BF16。每行由 32 个系数按 `[v,v]` 拼接，前后各 32 列相同 |
| kv_cache / kr_cache | BF16，支持二维 `[capacity,width]`，或最后两维为 `[1,width]` 的三维或四维张量。KV 的 `width=512`，KR 的 `width=64`，传入的缓存原地更新 |
| cache_index | PA_BSND 必填，`[T]` 或 `[B,S]`，INT64。元素 `cache_index[t]` 指向展平缓存中第 `t` 个 token 的写入行 |
| cache_mode | PA_BSND / BSND / TND；后两者按 token 行号写 cache |
| query_norm_flag | bool，是否返回 CQ 归一化结果，默认 False |
| rmsnorm_epsilon_cq / ckv | float，两路 RMSNorm 的 epsilon，默认 1e-5 |
| qc_qr_scale / kc_scale | float，两路归一化后的乘数，默认 1.0 |

### 返回值说明

返回 `(query, query_rope, query_norm, None, None)`。输出保留 `token_x` 的前导维度，即二维输入保留 `[T]`，三维输入保留 `[B,S]`。`query` 为 `[...,128,512]`，`query_rope` 为 `[...,128,64]`，均为 BF16。开启 `query_norm_flag` 时，`query_norm` 返回完整的 BF16 CQ 归一化结果 `[...,1536]`，默认返回 `None`。KV/KR cache 通过输入张量原地更新。

## 约束说明

- `He` 须为 256 的倍数。历史用例覆盖 `He=6144/7168/7680`。
- 单次 JIT 在设备端按最多 2560 个 token 分轮。关闭 `query_norm` 时，临时工作区容量不超过 388.125 MiB。

- `T=0` 返回空输出，且保持缓存原值。
- 各张量放在同一设备上。多维缓存展平后须与输入共享存储。PA_BSND 中，负索引或超出任一缓存容量的索引会跳过该 token 的 KV 和 KR 写回，Query 仍正常返回。一次调用内有效槽位须唯一。BSND/TND 的两份缓存均须容纳所有 token，kernel 直接用全局 token 行号写回。
- 当前实现支持非量化 BF16 和 PA_BSND、BSND、TND 三种缓存模式，RoPE 维度固定为 64。
- 运行需要支持三路 FRACTAL_NZ 权重分窗直读的 PyPTO-Pro。当前测试使用已具备该能力的 CANN 9.2.0 安装。

完整算子实现位于 `mla_prolog_v3_impl.py`，包含公开入口、JIT kernel 和 VF 辅助函数。

### 大小 T 调度

Host 用输入形状计算 `T=B×S`，再通过 `Schedule` TilingKey 选择实现。T<1024 走单轮调度，128 个头一起交给 Query RoPE，UK 每组处理一个 M 块。T≥1024 走分轮调度，每轮最多 2560 行，上投影每完成 16 个头就交给 Query RoPE，UK 每组最多处理四个 M 块。

大小 T 共用 `_query_by_heads`，由 `Schedule` 决定每批发布的头数。T 是运行时有效长度，同一次大 T 调用的短尾轮保留大 T 的交接协议，并继续按本轮行数选择下投影任务。显式 SplitM 入口使用自己的局部行交接。 [调度实现](mla_prolog_v3_impl.py#L618)

### SplitM 上投影入口

公开入口 `mla_prolog_v3_split_m` 接收与 `mla_prolog_v3` 相同的输入，额外接受关键字 `up_m_rows=16` 或 `32`。每轮将 token 行按实际 Cube 核数均分成连续区间。每个 Cube 逐小块完成自己区间的全部 128 个头，再把就绪行交给本组 Vector 做 Query RoPE。

### 上投影 A 复用入口

默认入口 `mla_prolog_v3` 在 65≤T<1024 时使用 `1×2` 上投影，在 T≥1024 时使用 `1×3`。两者的基础块均为 M128/N128/K128，相邻 N128 块共用 CQ 输入搬运。小 T 完成所有头后统一通知 Query RoPE，大 T 按 16 个头分批通知。

`mla_prolog_v3_up_macro` 接收相同的算子输入，额外接受 `up_n_group=2` 或 `3` 和 `up_k_step=64` 或 `128`。默认参数为 `1×3` 和 K 子步 128。T≥1024 时两个合组均可用，仍按 16 个头向 Query RoPE 交接。65≤T<1024 时可显式选择 `1×2`，小 T 的其余组合走 `1×1`。

### CQ 上投影与 Query RoPE 片上融合入口

`mla_prolog_v3_cv_qr` 接收与默认入口相同的输入，适用于 T≥1024 的 1×3、K 子步 128 路径。包含 QR 的两个 N128 累加块由 FIX 直接传给同组两个 AIV。每个 AIV 处理最多 64 行、两个头，整块读取 sin/cos 并写回 Query RoPE。UK 继续读取 BF16 的上投影工作区。

### 下投影 A 复用

公开入口默认按当前轮的 M 块数选择下投影任务。只有一至两个 M 块的轮次使用独立 N64 任务，包括大 T 的短尾轮。三块起使用 CQ `1×3`，CKV/KR 通常用 `1×2`，总 T 达到 8192 时用 `1×3`。对 `MRows=128` 的轮次，切换点在 256 和 257 行之间。两路依然分别通知 Vector 消费。

`mla_prolog_v3_up_macro` 和 `mla_prolog_v3_split_m` 可用 `cq_down_n_group` 和 `kv_down_n_group` 独立覆盖默认策略。显式传 `1` 使用原下投影，传 `2` 或 `3` 将对应的固定分组应用到每一轮。CKV/KR 选择 `2` 时，最后 64 列 KR 使用独立 N64 任务。

## 文件列表

| 文件 | 作用 |
| --- | --- |
| [mla_prolog_v3_impl.py](mla_prolog_v3_impl.py) | 公开入口、TilingKey、混合 JIT kernel 和 VF |
| [test_mla_prolog_v3.py](../../../../tests/ops/pypto_pro/ling_3_1_flash/mla_prolog_v3/test_mla_prolog_v3.py) | pytest 用例与精度判定 |
| [mla_prolog_v3_golden.py](../../../../tests/ops/pypto_pro/ling_3_1_flash/mla_prolog_v3/mla_prolog_v3_golden.py) | 确定性输入与独立的 CPU FP32 参考 |

## 调用示例

在配置好的 NPU 环境中，从仓库根目录运行以下单 token 示例。DQ、DKV/KR、UQ/QR 三路权重转成 FRACTAL_NZ，`weight_uk` 保持 ND。

```python
import torch
import torch_npu

from ops.pypto_pro.ling_3_1_flash.mla_prolog_v3.mla_prolog_v3_impl import mla_prolog_v3

device = "npu:0"
he = 7168

def bf16_zeros(*shape):
    return torch.zeros(shape, dtype=torch.bfloat16, device=device)

def nz_weight(rows, cols):
    return torch_npu.npu_format_cast(bf16_zeros(rows, cols), 29)

token_x = bf16_zeros(1, 1, he)
weight_dq = nz_weight(he, 1536)
weight_uq_qr = nz_weight(1536, 24576)
weight_uk = bf16_zeros(128, 128, 512)
weight_dkv_kr = nz_weight(he, 576)
gamma_cq = torch.ones(1536, dtype=torch.bfloat16, device=device)
gamma_ckv = torch.ones(512, dtype=torch.bfloat16, device=device)
rope_sin = bf16_zeros(1, 1, 64)
rope_cos = torch.ones_like(rope_sin)
kv_cache = bf16_zeros(1, 16, 1, 512)
kr_cache = bf16_zeros(1, 16, 1, 64)
cache_index = torch.zeros((1, 1), dtype=torch.int64, device=device)

query, query_rope, query_norm, _, _ = mla_prolog_v3(
    token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
    gamma_cq, gamma_ckv, rope_sin, rope_cos,
    kv_cache, kr_cache, cache_index, cache_mode="PA_BSND",
    query_norm_flag=True,
)
torch.npu.synchronize()
assert query.shape == (1, 1, 128, 512)
assert query_rope.shape == (1, 1, 128, 64)
assert query_norm.shape == (1, 1, 1536)
```

切块、缓冲区与流水见 [DESIGN.md](DESIGN.md)。测试覆盖、精度标准和主核耗时见 [RESULTS.md](RESULTS.md)。

在同一已配置的 NPU 环境下，从仓库根目录运行测试。设备编号通过 `TILE_FWK_DEVICE_ID` 指定，默认使用可见设备 0。

```bash
python -m pytest tests/ops/pypto_pro/ling_3_1_flash/mla_prolog_v3 --mode jit -q
python tests/ops/pypto_pro/ling_3_1_flash/mla_prolog_v3/test_mla_prolog_v3.py
```

pytest 默认运行 PA_BSND 尾块用例（T=112、113）。其他缓存布局、跨轮写回和显式上投影用例仍可按需单独验证。直接运行脚本会执行六个代表性用例。
