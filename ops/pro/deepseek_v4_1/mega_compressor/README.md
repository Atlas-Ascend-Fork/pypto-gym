# mega_compressor

## 产品支持情况

| 项目 | 取值 |
| --- | --- |
| 设备 | Ascend 950，架构 3510 |
| 实现 | PyPTO-Pro，模块级单 `@pl.jit`，Cube 与 Vector 混合执行 |
| 输入 | BF16，BSH 或打包 TH，H=5120 |
| 投影 | 两路 BF16 权重，各为 [512,5120]，FP32 累加 |
| 返回及状态 | BF16 输出，原地更新 FP32 环形缓存 |

## 功能说明

按序列分别投影 KV 和 gate，按绝对位置形成长度为 `cmp_ratio` 的压缩组，逐通道加权池化。
提供 `norm_weight` 时再做 RMSNorm。每个请求保存最近的原始 KV 和 gate，供下一次调用补组。

### 计算过程

设 `r` 为压缩率，`p` 为请求起始位置，`U` 为有效 token 数，`D=512`。
对每个完整组的通道 `d` 计算

```text
K = X @ Wkv.T
G = X @ Wgate.T
P[d] = BF16(sum_i softmax_i(G[i,d]) * K[i,d])
Y[d] = BF16(FP32(P[d]) * rsqrt(mean_d(FP32(P[d])²) + norm_eps) * gamma[d])
```

没有 gamma 时直接返回 P。r=1 时单个元素的池化权重为 1。r=2 且 p 为奇数时，
首组由旧缓存中 p−1 的记录和第一条新记录组成。未完成组的尾 token 仍写入缓存。
该请求产生 `((p % r) + U) // r` 行有效输出。

## 函数原型

```python
def mega_compressor(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight=None,
    *,
    cmp_ratio=2,
    state_block_table=None,
    start_pos=None,
    norm_eps=1e-6,
    seqused=None,
    cu_seqlens=None,
): ...
```

### 参数说明

| 参数 | 类型与形状 | 含义 |
| --- | --- | --- |
| x | BF16 [B,S,5120] 或 [T,5120] | 非空的连续输入，BSH 的 T=B×S |
| wkv、wgate | BF16 [512,5120] | 两路投影权重 |
| state_cache | FP32 [blocks,L,1024] | 原地更新。前 512 列为 K，后 512 列为 G，L 为正数 |
| norm_weight | BF16 [512] 或 None | 归一化权重。None 关闭 RMSNorm |
| cmp_ratio | int | 1 或 2，默认 2 |
| state_block_table | INT32 [B] | 必传，各请求的缓存块索引必须在范围内且互异 |
| start_pos | INT32 [B] 或 None | 非负绝对位置。缺省为 0 |
| norm_eps | float | 正的 FP32 正规数，默认 1e-6 |
| seqused | INT32 [B] 或 None | 每段有效前缀长度，介于 0 和该段容量之间。缺省使用整段 |
| cu_seqlens | INT32 [B+1] 或 None | 仅 TH 必传，物理分段前缀和，自 0 单调不减至 T，允许空段 |

### 返回值说明

- BSH 返回 `[B, ceil(S/r), 512]`，每个请求末尾未使用的行置零。
- TH 返回 `[min(T, T//r+B), 512]`，有效行按请求次序紧密排列，最后剩余的行置零。
- 缓存写入 `state_cache[table[b], (p+t) % L, :] = concat(K[t], G[t])`。
  只写有效前缀最后 `min(U,L)` 条记录。U=0 时保留整个块。

## 约束说明

所有张量须位于同一 NPU 且连续。调用前由上层准备好布局，接口不会隐式转换或拷贝非连续输入。
Host 校验形状、类型及INT32 元数据的值，读取设备元数据会同步。状态缓存由调用方管理，
奇数起点补组前须有正确的历史记录。不同流同时修改同一缓存时，调用方需保证先后顺序。
内核按当前流核数上限启动，最多 32 个 Cube、64 个 Vector。

## 调用示例

```python
import torch
import torch_npu
from mega_compressor import mega_compressor  # op_kernel 已在 Python 搜索路径中

device = "npu:0"
x = torch.randn((4, 8, 5120), dtype=torch.bfloat16, device=device)
wk = torch.randn((512, 5120), dtype=x.dtype, device=device)
wg = torch.randn_like(wk)
state = torch.zeros((4, 8, 1024), dtype=torch.float32, device=device)
gamma = torch.ones(512, dtype=x.dtype, device=device)
table = torch.arange(4, dtype=torch.int32, device=device)
out = mega_compressor(x, wk, wg, state, gamma, cmp_ratio=2, state_block_table=table)
# out.shape == (4, 4, 512)
```

设计细节见 [DESIGN.md](DESIGN.md)，测试、精度和复现命令见 [RESULTS.md](RESULTS.md)。
