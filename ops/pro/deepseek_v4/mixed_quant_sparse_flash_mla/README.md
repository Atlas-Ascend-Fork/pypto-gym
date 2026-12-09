# DeepSeek-V4 `mixed_quant_sparse_flash_mla`（PyPTO-Pro）

使用原生 `pypto_pro.language`（单个 `@pl.jit(auto_mutex=True)` 1:2 MIX Cube+Vector kernel + `@pl.vector_function`）复刻华为 AscendC 算子 `cann_ops_transformer.mixed_quant_sparse_flash_mla`（`quant_mode=1`，Ascend 950PR / `dav3510`）。

## 规格与功能覆盖

| 项目 | 说明 |
| :--- | :--- |
| 硬件平台 | Ascend 950PR（`dav3510`，1:2 MIX Cube + 2×AIV，UB 248 KiB / L1 512 KiB） |
| 量化模式 | `quant_mode=1`：Q 为 BF16；`ori_kv` / `cmp_kv` 为 608B/token（`[0:128)` 64×BF16 RoPE + `[128:576)` 448×FP8 E4M3FN NoPE group64 + `[576:590)` 7×BF16 scale + `[590:608)` 18B pad），反量化后逻辑排布 `[0:448) NoPE | [448:512) RoPE` |
| 注意力模式 | **SWA**（`ori_kv` 滑动窗口/因果/稀疏）、**CSA**（`ori_kv` + `cmp_kv` + `cmp_sparse_indices` + `cmp_ratio`/`cmp_residual_kv`）、**HCA**（`ori_kv` + 连续 `cmp_kv`） |
| Layout | `layout_q` 支持 `TND` / `BSND`；`layout_kv` 支持 `PA_BBND`（含 0 轴非连续 stride0）/ `TND` / `BSND` |
| 维度支持 | `head_dim = 512`（`nope = 448, rope = 64`），`num_heads_kv = 1`，`0 < num_heads_q <= 128`（按 64-head 分片） |
| 边界语义 | 支持 `ori_topk_length` / `cmp_topk_length`、`-1` 哨兵、`sinks`（FP32）、空行（输出严格为 `0`，`lse == sinks`）、`return_softmax_lse=True/False` |

## 目录结构

```text
ops/pro/deepseek_v4/mixed_quant_sparse_flash_mla/
├── __init__.py
├── README.md
├── DESIGN.md                                       # 切分、接口与流水设计
├── RESULTS.md                                      # 精度与性能结果
├── op_kernel/
│   ├── __init__.py
│   └── mixed_quant_sparse_flash_mla.py           # 原生 PyPTO-Pro MIX kernel + metadata 规划 + AscendC 兼容接口
└── tests/
    ├── assets/
    │   ├── __init__.py
    │   ├── mixed_quant_sparse_flash_mla_golden_cpu.py
    │   └── mixed_quant_sparse_flash_mla_precision.py
    ├── bench_msprof.py                           # 性能测试脚本（PyPTO 与 AscendC 两种实现）
    └── test_mixed_quant_sparse_flash_mla.py      # Ascend 950PR 端到端精度测试
```

## 运行测试

在 pypto-gym 根目录下执行，路径由根目录的 `conftest.py` 注入：

```bash
source /usr/local/Ascend/cann/set_env.sh
python -m pytest ops/pro/deepseek_v4/mixed_quant_sparse_flash_mla/tests/test_mixed_quant_sparse_flash_mla.py -v
```

## 性能测试

```bash
# PyPTO 实现；--impl ascendc 测 CANN 内置的 AscendC 实现；--xlsx 与 --excel-id 可运行表格中的用例
msprof --ai-core=on --aic-metrics=PipeUtilization --task-time=on --ascendcl=on \
    python ops/pro/deepseek_v4/mixed_quant_sparse_flash_mla/tests/bench_msprof.py --case 5 --impl pypto
```
