# mega_compressor 结果说明

下列六组用例的精度和性能均于 2026-12-23 在同一张卡上实测。Golden NPU 采用独立 Torch 小算子。

| 项目 | 取值 |
| :--- | :--- |
| 设备 | Ascend 950PR（`Ascend950PR_9599`，架构 3510），单卡 |
| 计算单元 | 32 个 Cube 核、64 个 Vector 核 |
| 软件 | CANN 9.3.0、PyPTO 0.3.0、torch 2.14.0+cpu、torch_npu 2.14.0 |

## 1 用例

[测试入口](tests/test_mega_compressor.py) 按 Decode、Prefill 和压缩率 r 组织。六个测试函数统一使用
BSH 布局、H=5120、D=512、8 个环形槽。序列全部有效，启用 RMSNorm，`norm_eps=1e-6`。

| 测试函数 | 场景 | B | S | r | 起始位置 | 输出形状 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `test_decode_r1` | Decode | 4 | 8 | 1 | 8192 | [4, 8, 512] |
| `test_decode_r2` | Decode | 4 | 8 | 2 | 8192 | [4, 4, 512] |
| `test_decode_r2_odd` | Decode | 4 | 8 | 2 | 8193 | [4, 4, 512] |
| `test_prefill_r1` | Prefill | 1 | 8192 | 1 | 0 | [1, 8192, 512] |
| `test_prefill_r2` | Prefill | 1 | 8192 | 2 | 0 | [1, 4096, 512] |
| `test_prefill_r2_odd` | Prefill | 1 | 8192 | 2 | 1 | [1, 4096, 512] |

同一场景的 r=2 对照只改变 `start_pos`。偶数起点直接将当前输入两两成组。奇数起点先读取
`(start_pos - 1) % 8` 槽的历史 KV 和 gate，与当前第一个 token 合成首组。最后一个 token
写回同一环形槽，留给下次调用。本次输出组数不变。

六组均使用随机种子 106。激活、权重、gamma、输出为 BF16，投影累加与缓存为 FP32。
每组从同一初始状态调用三次，逐位核对输出及完整缓存。

## 2 精度标准

[独立 Torch 参考和精度判据](tests/assets/gen_golden.py) 在 CPU 上分别计算两路 FP32
投影、按组池化和环形缓存更新。池化结果先舍入 BF16，再转换到 FP32 执行 RMSNorm。

- 输出必须全部有限。每个请求的有效元素按 `atol=1e-4`、`rtol=0.0078125` 比较，匹配率至少 99.5%。
- r=2 奇数起点时，每个请求的首组还须单独达到 99.5% 匹配率，避免长序列掩盖历史读取错误。
- 两路缓存按 `atol=2e-5`、`rtol=2e-4` 全量比较。未写槽与调用前的实际缓存逐位一致。
- 未使用的输出行须为零。最大绝对差为观测值，验收采用以上判据。

### 2.1 结果

| 用例 | 最低请求匹配率 | 输出最大绝对差 | 缓存最大绝对差 | 三次逐位一致 | 结论 |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `decode_r1` | 100.000000% | 0.0078125 | 1.90735e-6 | 是 | PASS |
| `decode_r2` | 100.000000% | 0.0009765625 | 1.90735e-6 | 是 | PASS |
| `decode_r2_odd` | 100.000000% | 0.0001220703125 | 1.90735e-6 | 是 | PASS |
| `prefill_r1` | 99.999356% | 0.015625 | 2.62260e-6 | 是 | PASS |
| `prefill_r2` | 99.999046% | 0.03125 | 2.62260e-6 | 是 | PASS |
| `prefill_r2_odd` | 99.998999% | 0.015625 | 2.62260e-6 | 是 | PASS |

## 3 性能结果

本实现与 Golden NPU 共用输入和权重，各自对照独立 CPU 参考校验输出及缓存。
Golden NPU 使用 Torch 小算子完成两路投影、历史拼接、环形写回、池化及 RMSNorm。

| 项目 | 方法 |
| :--- | :--- |
| 采集 | `torch_npu.profiler` 生成 `kernel_details.csv`，按启动时间排序，核对每次调用的任务序列 |
| 本实现 | 每次调用恰好一个 `PYPTO_mega_compressor_kernel`，检查 32 个 Cube 和 64 个 Vector |
| Golden NPU | 累加一次调用内全部设备任务的 `Duration(us)`，任务数见 3.1 |
| 输入 | 轮换 32 对独立权重，共 320 MiB。每次调用使用提前拷贝的相同初始缓存，避免上一轮写回影响首组 |
| 统计 | 两侧各预热 32 次、采集 64 次。只统计设备任务耗时，排除编译、Host 派发和任务间隙 |
| 中位数达成比 | Golden NPU 中位数 / 本实现中位数 |

### 3.1 绝对性能结果

耗时单位为 µs。Golden NPU 任务数按每次调用统计。

| 用例 | 本实现最小值 | 本实现中位数 | Golden NPU 最小值 | Golden NPU 中位数 | Golden NPU 任务数 | 中位数达成比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode_r1` | 8.405 | 10.8745 | 34.049 | 35.8095 | 14 | 3.293× |
| `decode_r2` | 9.262 | 11.4395 | 40.411 | 41.9300 | 17 | 3.665× |
| `decode_r2_odd` | 9.655 | 11.6535 | 65.154 | 66.9650 | 29 | 5.746× |
| `prefill_r1` | 124.232 | 127.1585 | 290.897 | 295.0630 | 14 | 2.320× |
| `prefill_r2` | 223.319 | 226.0845 | 310.940 | 316.1560 | 17 | 1.398× |
| `prefill_r2_odd` | 222.873 | 224.7495 | 346.157 | 348.8105 | 19 | 1.552× |

### 3.2 理论评估对比

MFU 按有效投影行数估算，每次乘加计 2 FLOPs。G 表示 gate 投影的有效行数。
按[投影分块](DESIGN.md)计算，`prefill_r1` 只需末尾 8 行的 gate，G=8。
M16 尾块中的填充行不计入有效计算量。其余五组 G=T。MBU 按输入、两路权重、gamma、
输出、状态读写和两份 INT32 元数据的逻辑字节数估算。`P = start_pos % r` 表示每个请求
补读的历史记录数。一条记录含两路 D 维 FP32 数据，奇数起点的 r=2 每个请求增加 4096 字节读取。
投影工作区和重复访存不计入逻辑数据量。

本卡 32 核 BF16 峰值按 `2 × 16³ × 32 × 1.8e9` 计算，带宽取 1.6 TB/s。
t 为本实现设备任务中位数，单位为秒。

```text
T = B × S
P = start_pos % r
C = B × floor((S + P) / r)
投影 FLOPs = 2 × (T + G) × H × D
逻辑字节数 = 2×T×H + 4×H×D + 2×D + 2×C×D + 8×D×B×(min(S,8) + P) + 8×B
MFU = 投影 FLOPs / t / 471.8592e12
MBU = 逻辑字节数 / t / 1.6e12
```

| 用例 | 投影 TFLOPS | 逻辑数据量（MB） | MFU（471.8592 TFLOPS） | MBU（逻辑模型，1.6 TB/s） |
| :--- | ---: | ---: | ---: | ---: |
| `decode_r1` | 30.856 | 10.978 | 6.54% | 63.10% |
| `decode_r2` | 29.332 | 10.962 | 6.22% | 59.89% |
| `decode_r2_odd` | 28.793 | 10.978 | 6.10% | 58.88% |
| `prefill_r1` | 338.095 | 102.794 | 71.65% | 50.52% |
| `prefill_r2` | 379.944 | 98.600 | 80.52% | 27.26% |
| `prefill_r2_odd` | 382.200 | 98.604 | 81.00% | 27.42% |

### 3.3 复现方法

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh
TILE_FWK_DEVICE_ID=0 pytest ops/pro/deepseek_v4_1/mega_compressor/tests --mode jit -q

cd ops/pro/deepseek_v4_1/mega_compressor
python tests/test_mega_compressor.py bench --warmup 32 --repeats 64 --output-dir /tmp/mega_compressor_bench
```

在仓库根目录开始执行。`bench` 自动采集并将逐次耗时、任务名和统计值写入输出目录的 `results.json`。
只复现某组精度可在算子目录执行 `python tests/test_mega_compressor.py accuracy --case decode_r2_odd`。
