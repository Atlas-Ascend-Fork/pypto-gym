# mega_full_index 结果说明

| 项目     | 取值                                                    |
| -------- | ------------------------------------------------------- |
| 设备     | Ascend 950PR，架构 3510，单卡                           |
| 计算单元 | 32 个 Cube 核、64 个 Vector 核                          |
| 软件     | CANN 9.3.0、PyPTO-Pro JIT、PyTorch 2.12、torch-npu 2.12 |

## 1 用例

精度验证由 [测试入口](tests/test_mega_full_index.py) 执行。以下测试覆盖两种 Cache 存储方式、
分页与边界场景，以及 Graph 捕获和回放。32 项 JIT 真机回归全部通过。

| 用例                                                | 场景                                                |
| --------------------------------------------------- | --------------------------------------------------- |
| `test_s8_kv8192_mode1_index_only`                 | B=1,S=8,KV=8192,mode1,`return_value=False`        |
| `test_s8_kv8192_mode1_values`                     | 同上，`return_value=True`（校验 values 逐元素）   |
| `test_s8_kv8192_mode0_negative_duplicate`         | mode0 分离 cache、负权重、重复/跳过 `cache_index` |
| `test_s6_kv16384_mode1_padded_permute`            | S=6、KV=16384、页表置换、cache 页间 padding         |
| `test_s8_kv8191_mode1_active3`                    | 有效长度小于物理容量、`active_q=3` 尾部无效行     |
| `test_s8_kv8192_mode1_empty_kv`                   | 运行时 KV 长度为 0（全空输出）                      |
| `test_s16_kv8192_mode1_offset_graph`              | offset + NPU Graph 捕获/重放 2 次                   |
| `test_s8_kv131073_mode1_long_candidates`          | 长 KV `SELECT_WIDTH=0` 流式 TopK + Top-2048 候选块 |
| `test_long_kv_graph_replay_reads_current_lengths` | 长 KV Graph 回放中原地修改有效长度                  |

输入契约和受限流场景共 23 项：

| 用例 | 场景 |
| --- | --- |
| `test_reject_noncontiguous_input`（13 项） | 拒绝非连续的 ND 输入 |
| `test_reject_unaligned_separate_page_stride`（2 项） | mode0 data/scale 页跨度整除校验 |
| `test_aligned_separate_page_padding` | 合法 mode0 页间 padding 的精度 |
| `test_current_stream_core_limit`（3 项） | 当前流 Cube/Vector 配额与 Vector 瓶颈 |
| `test_prepared_run_tracks_stream_limit_changes`（2 项） | 短/长 KV 在配额变化后重建调度 |
| `test_limited_stream_graph_replay` | 受限流上的 Graph 捕获与回放 |
| `test_max_selection_width_empty_outputs` | 最大选择宽度下的全空输出 |

[性能用例](tests/perf_cases.py) 包含 9 个单 batch 用例和 24 个多 batch 用例。

## 2 精度标准

[独立 CPU 参考](tests/assets/mega_full_index_golden.py) 核对量化后的 Q、head 权重、Cache、
QLI 分数、索引和候选块。

- Q 前向：`q`/`descale_q` 与 CPU golden 解码后按 `rtol=atol=0.02` 校验。
- head 权重 `w`：与 CPU FP32 投影参考按 `rtol=atol=0.02` 校验。
- K cache：单 batch 用例与 CPU `key_cache_reference` **逐字节 `torch.equal`**（含 mode0/1、
  负权重、重复/跳过 index、页间 padding 和长 KV）；批量组合另按 2.1 节与 DSL 核对。
- QLI 分数：workspace 中可见区 BF16 分数与 CPU golden **逐元素相等**。
- `indices`：按位置升序、无效位 `-1`，与 CPU golden 精确相等（含 offset）。
- `values`：`return_value=True` 时与 CPU golden 逐元素相等，无效位 `-inf`。
- `candidate_indices` / `candidate_length`：集合语义校验（阈值/最新块/唯一性/边界/长度）全部通过。
- 重复执行逐字节一致；Graph 捕获重放 2 次逐字节一致。

### 2.1 结果

已将 `tests/perf_cases.py` 的 **33/33** 条用例逐条独立构造相同输入，分别执行 Pro 与 CANNBotDSL 并核对：

- `q`/`descale_q`/`k_cache`/`indices`/`values`/`lengths` 按字节或精确数值比较通过；mode0 额外核对 scale cache。
- 浮点 `w` 使用 `rtol=atol=0.02`，本轮最大绝对差为 0。
- 候选块按集合语义检查有效前缀、唯一性、padding 和长度，全部通过；本轮 33/33 项连输出顺序也一致。
- 负权重重复调用用例逐轮核对通过；独立 CPU 参考、运行时长度更新及 Graph 回放由上述 32 项回归验证。

## 3 性能结果

2026-12-22 在同一张 Ascend 950PR 上对比 Pro JIT 入口与 CANNBot DSL 0.8.5 普通入口，
覆盖 [9 个主用例和 24 个 batch 用例](tests/perf_cases.py)。每个用例共享输入，
分别调用两侧的普通 `run()`。KV 物理容量为页表列数乘以 128。

| 项目         | NPU kernel                                                      | 端到端                                                               |
| ------------ | --------------------------------------------------------------- | -------------------------------------------------------------------- |
| 采集方法     | 独立运行 `msprof --ascendcl=off --task-time=on`               | 使用主机时钟 `perf_counter_ns()`                                   |
| 计时边界     | `op_summary_*.csv` 中对应融合 kernel 的 `Task Duration(us)` | 从调用普通 `run()` 前开始，到 `torch.npu.synchronize()` 返回结束 |
| 包含的工作   | 融合 kernel 在设备上的任务执行                                  | 每轮主机参数检查、绑定或打包、任务提交、设备执行与完成同步           |
| 采样前准备   | 输入构造、`prepare`、首次 JIT、预热和清 L2                    | 输入构造、`prepare`、首次 JIT、预热和清 L2                         |
| 预热与样本数 | 每个实现预热 1 次，采集 9 次                                    | 每个实现预热 2 次，采集 21 次                                        |
| 执行顺序     | 同一用例逐次执行 Pro、DSL                                       | 交替执行 Pro、DSL，每轮交换先后顺序                                  |
| 统计值       | 每个实现的样本中位数 p50                                        | 每个实现的样本中位数 p50                                             |

两项采集分别运行。每次采样前对同一 stream 上的 128 MiB 缓冲区执行 `zero_()` 以驱逐 L2。
端到端计时前另行同步，确保清 L2 和此前排队的工作已完成。
正式采样窗口同步监控当前卡的 AICore 频率，本轮采样读数均为 1650 MHz；流配额保持不变。

耗时降幅为 `(DSL - Pro) / DSL`，正值表示 Pro 更快。

| 指标 | Pro 更快 | 降幅中位数 | 降幅范围 |
| --- | ---: | ---: | ---: |
| NPU kernel | 33/33 | 58.13% | 4.48% 至 75.78% |
| 端到端 | 33/33 | 89.66% | 44.30% 至 89.79% |

**端到端耗时差异**

端到端的较大降幅主要来自两种实现的主机提交路径差异。以
`s8-kv8192-m1-values` 为例，Pro 和 DSL 的 kernel p50 分别为 23.940 µs 和 30.510 µs，
相差 6.570 µs。对应端到端分别为 152.225 µs 和 1462.014 µs，相差 1309.789 µs。
设备执行时间的差异只能解释其中一小部分，主机侧提交和同步相关开销占据了主要差距。

DSL 普通 `run()` 每轮读取当前流的核数配置、更新启动参数，再进入通用 Provider 路径完成
参数解析、契约校验、绑定和提交。Pro 普通 `run()` 同样读取当前流的核数限制；配额改变时重建
plan、工作区和启动参数，配额稳定时复用 prepare 已生成的描述符与 tiling，通过 JIT 缓存查询
已编译的特化版本，由启动器校验参数、提取设备地址并打包后提交。
本轮端到端计时包含每次流配额查询和普通提交路径，不包含 prepare、首次 JIT 或预热。

随着设备计算时间增加，主机提交开销在总耗时中的占比降低。
`b4-s16-kv1048576-m1` 的 Pro kernel 为 2836.716 µs，端到端相对 DSL 的降幅为 44.30%，
而 KV 8192 主用例的端到端降幅为 89.59%。

Kernel 和端到端在独立批次采集，两者的差值只用于观察耗时规模。
本轮未逐函数拆测主机开销，具体参数解析、校验、绑定、提交和同步各自的占比尚未量化。

### 3.1 绝对性能结果

耗时为 p50，单位为 µs。

| 用例                                        | KV 物理容量 | Pro kernel | DSL kernel | Kernel 降幅 |  Pro 端到端 |  DSL 端到端 |  端到端降幅 |
| ----------------------------------------- | ------: | ---------: | ---------: | --------: | -------: | -------: | -----: |
| `s8-kv8192-m1-values`                     |    8192 |     23.940 |     30.510 |    21.53% |  152.225 | 1462.014 | 89.59% |
| `s8-kv8192-m0-index-only-repeat-negative` |    8192 |     21.847 |     26.217 |    16.67% |  153.201 | 1464.967 | 89.54% |
| `s6-kv16384-m1-paged-guard`               |   16384 |     28.578 |     36.263 |    21.19% |  153.997 | 1467.784 | 89.51% |
| `s8-kv8191-m1-active3-tail`               |    8192 |     23.110 |     30.350 |    23.86% |  153.738 | 1457.239 | 89.45% |
| `s8-kv8192-m1-zero-inputs`                |    8192 |     25.317 |     31.274 |    19.05% |  152.964 | 1454.077 | 89.48% |
| `s8-kv8192-m1-empty-kv`                   |    8192 |     16.741 |     24.322 |    31.17% |  153.548 | 1455.024 | 89.45% |
| `s16-kv8192-m1-graph-offset`              |    8192 |     25.490 |     38.644 |    34.04% |  154.057 | 1457.717 | 89.43% |
| `s8-kv131073-m1-candidate`                |  131200 |    101.284 |    108.205 |     6.40% |  219.077 | 1476.909 | 85.17% |
| `s8-kv1048576-m1-candidate-1m`            | 1048576 |    549.852 |    575.620 |     4.48% |  668.340 | 1971.236 | 66.09% |
| `b2-s6-kv129-m0`                          |     256 |     17.856 |     40.757 |    56.19% |  153.732 | 1492.390 | 89.70% |
| `b2-s6-kv129-m1`                          |     256 |     19.358 |     46.676 |    58.53% |  153.653 | 1489.269 | 89.68% |
| `b2-s8-kv129-m0`                          |     256 |     17.853 |     42.398 |    57.89% |  153.522 | 1491.787 | 89.71% |
| `b2-s8-kv129-m1`                          |     256 |     19.909 |     47.550 |    58.13% |  152.840 | 1484.374 | 89.70% |
| `b2-s16-kv129-m0`                         |     256 |     21.428 |     48.730 |    56.03% |  152.612 | 1492.764 | 89.78% |
| `b2-s16-kv129-m1`                         |     256 |     21.968 |     52.750 |    58.35% |  153.896 | 1488.986 | 89.66% |
| `b3-s6-kv129-m0`                          |     256 |     18.817 |     59.597 |    68.43% |  152.956 | 1490.183 | 89.74% |
| `b3-s6-kv129-m1`                          |     256 |     20.124 |     70.802 |    71.58% |  153.303 | 1488.059 | 89.70% |
| `b3-s8-kv129-m0`                          |     256 |     19.618 |     59.043 |    66.77% |  153.987 | 1486.567 | 89.64% |
| `b3-s8-kv129-m1`                          |     256 |     21.162 |     69.973 |    69.76% |  152.423 | 1484.072 | 89.73% |
| `b3-s16-kv129-m0`                         |     256 |     23.753 |     72.137 |    67.07% |  154.503 | 1485.996 | 89.60% |
| `b3-s16-kv129-m1`                         |     256 |     23.795 |     80.977 |    70.61% |  152.595 | 1486.687 | 89.74% |
| `b4-s6-kv129-m0`                          |     256 |     20.780 |     78.067 |    73.38% |  153.394 | 1491.165 | 89.71% |
| `b4-s6-kv129-m1`                          |     256 |     21.964 |     90.692 |    75.78% |  154.713 | 1494.034 | 89.64% |
| `b4-s8-kv129-m0`                          |     256 |     21.164 |     75.906 |    72.12% |  153.221 | 1486.303 | 89.69% |
| `b4-s8-kv129-m1`                          |     256 |     23.303 |     89.545 |    73.98% |  153.930 | 1485.580 | 89.64% |
| `b4-s16-kv129-m0`                         |     256 |     26.162 |     94.662 |    72.36% |  153.903 | 1498.631 | 89.73% |
| `b4-s16-kv129-m1`                         |     256 |     26.506 |    105.985 |    74.99% |  154.092 | 1508.569 | 89.79% |
| `b2-s8-kv8192-m0`                         |    8192 |     23.405 |     46.523 |    49.69% |  152.694 | 1488.634 | 89.74% |
| `b3-s8-kv8192-m1`                         |    8192 |     30.683 |     78.456 |    60.89% |  153.503 | 1492.574 | 89.72% |
| `b4-s8-kv8192-m0`                         |    8192 |     27.701 |     86.315 |    67.91% |  153.024 | 1487.329 | 89.71% |
| `b2-s6-kv16385-m1`                        |   16512 |     54.036 |     73.328 |    26.31% |  173.828 | 1490.937 | 88.34% |
| `b3-s8-kv131073-m0`                       |  131200 |    160.016 |    241.447 |    33.73% |  274.535 | 1644.445 | 83.31% |
| `b4-s16-kv1048576-m1`                     | 1048576 |   2836.716 |   3797.488 |    25.30% | 2954.367 | 5304.280 | 44.30% |

### 3.2 复现方法

准备已安装 PyPTO-Pro、torch-npu、pytest 和 CANNBot DSL 0.8.5 的 Python 环境，
使用 CANN 9.3.0 和测试设备对应的工具链。在 pypto-gym-cann 仓库根目录执行，
路径按实际安装位置填写，设备编号按实际测试卡选择。

本次采集设置 `OMP_NUM_THREADS=1` 和 `MKL_NUM_THREADS=1`。两项性能采集在同一卡上依次运行，
并复用相同的用例构造器。DSL 编译缓存使用可写目录，首次编译在预热阶段完成。
输出保存到每次运行新建的临时目录，首次 JIT 和预热完成后才开始正式采样。

```bash
set -e
source /path/to/Ascend/ascend-toolkit/set_env.sh
export PTO_TILE_LIB_CODE_PATH=/path/to/pto-isa
export PYTHONPATH="/path/to/cannbot-dsl${PYTHONPATH:+:$PYTHONPATH}"
export CANNBOTDSL_CACHE_DIR=/path/to/writable/dsl-cache
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TILE_FWK_DEVICE_ID=0

command -v msprof
python -c 'import torch_npu, pypto_pro, pytest; from importlib.metadata import version; print("CANNBot DSL", version("cannbot-dsl"))'

op_dir=ops/pro/deepseek_v4_1/mega_full_index
run_dir=$(mktemp -d /tmp/mega_full_index_reproduce.XXXXXX)
echo "$run_dir"

# 精度、重复调用与 Graph 回归
python -m pytest "$op_dir/tests/test_mega_full_index.py" -q --mode jit

# 33 项 kernel 时长
msprof --output="$run_dir/profile" --ascendcl=off --task-time=on python \
  "$op_dir/tests/bench_compare_cases.py" --measure kernel --warmup 1 --samples 9 --l2-mb 128 \
  --manifest "$run_dir/kernel-manifest.json"

# 33 项端到端时长
python "$op_dir/tests/bench_compare_cases.py" --measure e2e --warmup 2 --samples 21 --l2-mb 128 \
  --output-csv "$run_dir/e2e.csv" --manifest "$run_dir/e2e-manifest.json"
```

端到端 CSV 中的 `pro_e2e_us` 和 `dsl_e2e_us` 为各实现 21 次采样的中位数。
`run()` 和完成同步均位于主机计时区间内。

在同一终端继续执行以下统计命令。它按名称筛选两个融合 kernel，按启动时间排序，
核对任务总数和两侧交替顺序，排除全部预热任务，再按 kernel manifest 中的用例顺序
对每组 9 对任务分别取中位数。端到端 CSV 的用例顺序也会核对。
最后生成的 `comparison.csv` 包含 33 项的两种时长和 Pro 相对 DSL 的耗时降幅。

```bash
python - "$run_dir/profile" "$run_dir/kernel-manifest.json" "$run_dir/e2e.csv" "$run_dir/comparison.csv" <<'PY'
import csv
import json
import sys
from pathlib import Path
from statistics import median

profile_dir, manifest_path, e2e_path, output_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
cases = manifest["cases"]
samples = manifest["samples"]
warmup = manifest["warmup"]
names = ("mega_full_index_kernel", "mega_full_index")
profile_files = list(profile_dir.rglob("op_summary_*.csv"))
assert len(profile_files) == 1, profile_files
with profile_files[0].open(newline="", encoding="utf-8-sig") as source:
    tasks = sorted(
        (row for row in csv.DictReader(source) if row["Op Name"] in names),
        key=lambda row: float(row["Task Start Time(us)"]),
    )
assert len(cases) == len(set(cases)) == 33
assert manifest["measure"] == "kernel"
assert len(tasks) == 2 * len(cases) * (warmup + samples), "Incomplete kernel samples"
assert all(row["Op Name"] == names[i % 2] for i, row in enumerate(tasks)), "Unexpected task order"
assert all(float(row["Task Duration(us)"]) > 0 for row in tasks)
tasks = tasks[2 * len(cases) * warmup:]
with e2e_path.open(newline="") as source:
    e2e_rows = list(csv.DictReader(source))
assert [row["case"] for row in e2e_rows] == cases, "End-to-end cases do not match"

with output_path.open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow((
        "case", "kv_capacity", "pro_kernel_us", "dsl_kernel_us", "kernel_reduction_pct",
        "pro_e2e_us", "dsl_e2e_us", "e2e_reduction_pct",
    ))
    for index, (name, wall) in enumerate(zip(cases, e2e_rows)):
        chunk = tasks[2 * samples * index:2 * samples * (index + 1)]
        pro, dsl = (
            median(float(row["Task Duration(us)"]) for row in chunk[implementation::2])
            for implementation in (0, 1)
        )
        pro_e2e, dsl_e2e = float(wall["pro_e2e_us"]), float(wall["dsl_e2e_us"])
        assert min(pro_e2e, dsl_e2e) > 0
        values = (pro, dsl, 100 * (1 - pro / dsl), pro_e2e, dsl_e2e, 100 * (1 - pro_e2e / dsl_e2e))
        writer.writerow((name, wall["kv_capacity"], *(f"{value:.3f}" for value in values)))
print("Validated 33 cases. Comparison saved to", output_path)
PY
```
