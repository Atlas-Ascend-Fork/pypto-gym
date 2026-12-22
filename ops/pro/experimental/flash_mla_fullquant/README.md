# flash_mla_fullquant

## 产品支持情况

| 项目 | 说明 |
| :--- | :--- |
| 硬件平台 | Ascend 950PR，`DAV_3510`，32 个 Cube 核 / 64 个 Vector 核 |
| 软件环境 | CANN 9.3.0、PyPTO-Pro、PyTorch、torch_npu |
| 输入数据类型 | FP8 E4M3FN（`quant_mode=1`）或 HIF8（`quant_mode=0`） |
| 输出数据类型 | BF16 attention，LSE 为可选 FP32 |
| QK / V 维度 | Q/K 为 576，V 为 KV 向量的前 512 个数 |
| KV cache | 单 KV head 的分页缓存，每页 128 个 token |
| Query 布局 | BSND、BNSD、TND、TND_NTD |
| KV 布局 | PA_BBND、PA_BNBD |
| 输出布局 | BSND、BNSD、TND、NTD |
| 设备侧实现 | 一次调用只启动一个融合 kernel，完成 QK、在线 softmax、PV、切片归并和输出 |

算子入口位于 `op_kernel/flash_mla_fullquant.py`。独立参考实现和精度判据位于
`tests/assets/gen_golden.py`，测试入口位于 `tests/test_flash_mla_fullquant.py`。
实现细节见 [DESIGN.md](DESIGN.md)，实际验证数据见 [RESULTS.md](RESULTS.md)。

## 功能说明

每个 Query token 的每个 Query head 使用自己的 576 维 Q，读取同一份分页 KV cache。
Q 与完整的 576 维 K 做点积，得到每个有效 KV 位置的分数。分数经过 Q/K 反量化比例
和 softmax scale 缩放后，按 256 个 KV 位置一块进行在线 softmax。指数先保留为 FP32
用于最大值和分母，再转换为所选的 8 位格式参与 PV 矩阵乘。

```text
score[j] = dot(Q8[h], K8[j]) * q_descale[h] * k_descale * softmax_scale
P8[j]    = cast8(exp(score[j] - running_max))
acc[d]   = sum_j P8[j] * V8[j, d]       d = 0 ... 511
out[d]   = acc[d] * k_descale / exp_sum
```

KV cache 的每条记录同时提供完整 K 和前 512 维 V，所以 QK 使用 576 维，PV 使用
`[KV, 512]` 的 V，输出保持 512 维。长 KV 会按切片分别维护最大值、指数和与 512 维
局部分子，再在同一次 kernel 启动内完成切片归并。

## 函数原型

```python
def flash_mla_fullquant(
    q, k_cache, q_descale, k_descale, block_table, cache_seqlens, quant_mode, *,
    cu_seqlens_q=None, seqused_q=None, attn_mask=None,
    head_dim_v=512, softmax_scale=None, mask_mode=0,
    max_seqlen_q=-1, max_seqlen_kv=-1,
    layout_q="BSND", layout_kv="PA_BNBD", layout_out="BSND",
    return_softmax_lse=False,
) -> tuple[torch.Tensor, torch.Tensor]
```

### 参数说明

| 参数 | 类型 / 形状 | 说明 |
| :--- | :--- | :--- |
| `q` | FP8 / HIF8，最后一维 576 | Query，支持 BSND、BNSD、TND、TND_NTD |
| `k_cache` | 与 Q 同一 8 位格式，最后一维 576 | `[pages, 128, 1, 576]` 或 `[pages, 1, 128, 576]` |
| `q_descale` | FP32，形状等于 Q 的前置维度 | 每个 Query token/head 一个比例 |
| `k_descale` | FP32 `[1]` | K 和 V 共用一个比例 |
| `block_table` | INT32 `[batch, max_pages]` | 逻辑页到物理页的映射 |
| `cache_seqlens` | INT32 `[batch]` | 每个 batch 的有效 KV 长度 |
| `quant_mode` | Python int，0 或 1 | 0 为 HIF8，1 为 FP8 E4M3FN |
| `cu_seqlens_q` | INT32 `[batch + 1]` | TND 变长 Query 的累计长度 |
| `seqused_q` | INT32 `[batch]` | 输出中保留的 Query 长度，省略时使用实际长度 |
| `mask_mode` | Python int，0 或 3 | 0 为全注意力，3 为右下对齐 causal |
| `attn_mask` | INT8 `[2048, 2048]` | `mask_mode=3` 时必须提供，设备按长度生成有效范围 |
| `head_dim_v` | Python int | 固定为 512 |
| `softmax_scale` | Python float 或 None | 默认 `1 / sqrt(512)` |
| `return_softmax_lse` | bool | 是否返回 FP32 LSE |

返回 `(out, lse)`。`out` 为 BF16，通道维为 512。BSND/BNSD 输出的 LSE 形状为
`[B, N, S]`，TND/NTD 输出的 LSE 形状为 `[N, T]`。关闭 LSE 时返回空 FP32 张量。
开启 LSE 时，两个输出分别占用同一块结果缓冲区中互不重叠的连续区间，均不与输入共享存储。

## 约束说明

- Query head 数支持 `1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128`。
- Q/K 特征维必须为 576，V 特征维固定为 512。
- `block_table` 必须覆盖所有有效页，活动页号必须在 `k_cache` 范围内。
- BSND/BNSD 要求各 batch 的 Query 长度一致，TND 变长场景需要 `cu_seqlens_q`。
- `PA_NZ` 不在此实现支持范围内。
- 无可见 KV 的行输出为 0，开启 LSE 时该行返回正无穷。
- Q 的最后一维必须连续，KV cache、页表和长度向量须连续。Q、KV、反量化比例、
  页表和长度向量须位于同一 NPU。单 batch 也接受 CPU 上的 `seqused_q` 单元素向量。
- `cu_seqlens_q` 必须从 0 开始、单调不减，末项等于 Query token 总数。
  `cache_seqlens` 和 `seqused_q` 非负，且有效 KV 长度不得超过页表容量。
- 反量化比例与 `softmax_scale` 必须是正有限值。K 缩放因子及其与逐行 Q 比例的
  乘积在 FP32 下也必须保持正且有限。

公开入口检查形状、类型、布局和 Python 标量。页号、长度和反量化比例由融合 kernel
直接读取，调用方负责满足上述数值约束。入口不会回读 NPU 数据来同步抛出数值错误。
如需提前排查比例溢出或下溢，可在上传前用同一模块的
`validate_scales(q_descale_cpu, k_descale_cpu, softmax_scale)` 校验 CPU 输入。

## 调用示例

```python
from ops.pro.experimental.flash_mla_fullquant.op_kernel.flash_mla_fullquant import (
    flash_mla_fullquant_fp8,
)

out, lse = flash_mla_fullquant_fp8(
    q,
    k_cache,
    q_descale,
    k_descale,
    block_table,
    cache_seqlens,
    quant_mode=1,
    layout_q="TND",
    layout_kv="PA_BBND",
    layout_out="TND",
    return_softmax_lse=True,
)
```

## 目录结构

```text
flash_mla_fullquant/
├── README.md
├── DESIGN.md
├── RESULTS.md
├── __init__.py
├── op_kernel/
│   ├── __init__.py
│   └── flash_mla_fullquant.py
└── tests/
    ├── test_flash_mla_fullquant.py
    └── assets/
        └── gen_golden.py
```

## 测试命令

在仓库根目录运行完整测试：

```bash
TILE_FWK_DEVICE_ID=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
pytest ops/pro/experimental/flash_mla_fullquant/tests/test_flash_mla_fullquant.py \
  --mode jit -q
```

性能采集使用同一个测试文件的 `--benchmark` 入口，并用 `msprof --task-time=on`
读取 `flash_mla_fullquant_fused` 的设备任务耗时：

```bash
profile_dir=/tmp/flash_mla_fullquant-profile
mkdir -p "$profile_dir/kv-16384"
msprof --application="python -m ops.pro.experimental.flash_mla_fullquant.tests.test_flash_mla_fullquant --benchmark 16384" \
  --output="$profile_dir/kv-16384" --task-time=on --ascendcl=on
```
