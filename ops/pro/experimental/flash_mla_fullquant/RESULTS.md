# flash_mla_fullquant 结果记录（PyPTO-Pro）

对应实现为 `op_kernel/flash_mla_fullquant.py`，独立参考实现为
`tests/assets/gen_golden.py`，设备测试入口为 `tests/test_flash_mla_fullquant.py`。
本报告中的精度和性能数据绑定到当前源码版本。

## 1 交付验证

完整回归共收集 68 个 pytest 用例，在当前实测环境下全部通过，实测环境如下：

| 项目         | 实测取值                                  |
| :----------- | :---------------------------------------- |
| 设备         | Ascend 950PR，DAV_3510                    |
| 设备计算单元 | 32 AI Core，其中 32 个 Cube、64 个 Vector |
| 设备频率     | AIC 1650 MHz，AIV 1650 MHz                |
| Python       | 3.10.21                                   |
| PyTorch      | 2.8.0+cpu                                 |
| torch_npu    | 2.8.0.post4                               |
| PyPTO        | 0.3.0                                     |
| CANN         | 9.3.0                                     |

## 2 用例与覆盖

参数化展开后共 68 个 pytest 用例。CPU golden 只负责生成独立参考值和执行比较，不导入 Pro kernel。

| 测试组                                                                                                      | 实际用例数 | 形状或参数                                               | 覆盖内容                         |
| :---------------------------------------------------------------------------------------------------------- | ---------: | :------------------------------------------------------- | :------------------------------- |
| `test_p0_fp8_decode_256`、`test_p0_fp8_decode_1024`                                                     |          2 | token=1，heads=96，KV=256/1024                           | FP8 基线 decode                  |
| `test_large_kv_fd_split`                                                                                  |          2 | KV=4096/16384，LSE 开启                                  | 长 KV 的 16 路切片和核内归并     |
| `test_p0_block_reorder`、`test_p0_sequential_pages`                                                     |          2 | KV=512，随机页表 / 顺序页表                              | PA 页映射和顺序访问              |
| `test_page_tails`                                                                                         |          4 | KV=127/128/129/384，heads=8                              | 页边界、页尾和跨页访问           |
| `test_q_heads`                                                                                            |          4 | heads=1/8/96/128                                         | Query head 数边界                |
| `test_q_s`                                                                                                |          3 | token=1/2/16，KV=512                                     | Query 多 token                   |
| `test_p0_lse`、`test_p0_lse_off_empty`、`test_p0_causal`                                              |          3 | LSE 开关、右下 causal                                    | LSE 输出、mask 和 causal 对齐    |
| `test_layouts_bsnd`、`test_layouts_bnsd_to_ntd`、`test_layouts_tnd_ntd_out`、`test_layouts_pa_bnbd` |          4 | BSND、BNSD、TND、NTD、PA_BNBD                            | Q、KV 和输出布局                 |
| `test_multi_batch`、`test_multi_batch_varlen`、`test_multi_batch_varlen_kv`                           |          3 | batch=2，Q 长度及 KV 长度可不同                          | 多 batch、TND 变长和独立 KV 长度 |
| `test_validation_errors`                                                                                  |          4 | quant_mode、mask、Q 布局、输出布局非法                   | 公开参数拒绝                     |
| `test_causal_requires_mask`、`test_scale_contract_rejects_invalid`                                      |          2 | 缺少 mask、零/负/非有限 scale                            | 输入契约和数值安全               |
| `test_scale_contract_accepts_positive`、`test_qk_scale_gt_one`                                          |          2 | 正 scale、QK scale 大于 1                                | 合法 scale 和放大路径            |
| `test_tight_assertion_*`                                                                                  |          3 | NaN 输出、NaN LSE、匹配无穷 LSE                          | 比较器本身的拒绝和允许规则       |
| `test_fp8_offline_check_rejects_fp32_row_factor_*`                                                                      |          2 | FP32 行因子上溢和下溢                                    | FP8 缩放范围检查                 |
| `test_hif8_*`                                                                                             |         13 | KV=256/1024、重排页、页尾、causal、LSE、非法模式和 scale | HIF8 计算和边界行为              |
| `test_paged_fp8_decode_sizes`                                                                             |          5 | KV=1024/16384/16640/32768/65536                          | 大 KV、跨切片边界和非整页长度    |
| `test_causal_fully_masked_and_seqused`                                                                    |          1 | Q=4、KV=2、`seqused_q=3`                               | 全屏蔽行和有效 Query 长度        |
| `test_hif8_causal_and_page_tail`                                                                          |          1 | Q=4、KV=1025                                             | HIF8 causal 和长 KV 页尾         |
| `test_one_launch_for_ragged_batch`                                                                        |          1 | Q 长度为 [1,3]，KV=513                                   | 变长 batch 单次启动及输入地址复用 |
| `test_device_metadata_and_poisoned_tail` | 1 | KV=127/513，变长 Q，NTD 输出 | 非活动页号、含 NaN 的页尾、设备长度及缓存不变 |
| `test_empty_kv_skips_page_table` | 1 | KV=0，页号无效 | 输出清零及正无穷 LSE |
| `test_contiguous_bnsd_multi_batch` | 1 | batch=2，Q=3，KV=257 | 连续 BNSD 的输入、输出及 LSE |
| `test_decode_overallocated_odd_pages` | 3 | 单 token，64/96/128 头，KV=513 | 直读、无效页号、非有限页尾和 LSE |
| `test_decode_aligned_short_cache` | 1 | 单 token，96 头，KV=512 | 页表容量大于有效长度，整块直读 |

### 2.1 形状和布局矩阵

| 维度           | 实测覆盖                                                             |
| :------------- | :------------------------------------------------------------------- |
| Q 特征维       | 576                                                                  |
| V 特征维       | 512                                                                  |
| Query heads    | 1、8、64、96、128                                                        |
| Query token 数 | 1、2、4、16                                                          |
| KV 有效长度    | 0、2、127、128、129、256、257、384、512、513、1024、1025、4096、16384、16640、32768、65536 |
| KV 页大小      | 128 token                                                            |
| KV 布局        | PA_BBND、PA_BNBD                                                     |
| Q 布局         | TND，并通过 BSND、BNSD 适配路径                                      |
| 输出布局       | TND、NTD、BSND、BNSD                                                 |
| mask           | 无 mask、右下 causal、全屏蔽行                                       |
| LSE            | 关闭、开启                                                           |
| 量化           | FP8 E4M3FN、HIF8                                                     |
| batch          | 单 batch、双 batch                                                   |
| Query 长度     | 等长和由 `cu_seqlens_q` 描述的变长                                 |
| 页表           | 顺序、随机重排、每 batch 独立页池                                    |

## 3 精度标准与结果

### 3.1 独立参考计算

参考实现位于 `tests/assets/gen_golden.py`，不调用
`op_kernel/flash_mla_fullquant.py`。它把 Q 和分页 KV cache 还原到 CPU 参考路径，
用 FP32 计算 QK 分数、按 KV 分块执行在线 softmax，再完成 PV 和输出布局恢复。

FP8 参考路径在每个 256 个 KV 位置的分块内模拟概率的 FP8 E4M3FN 转换。HIF8 参考路径
使用 `torch_npu` 的 HIF8 编码转换 API 生成和还原 HIF8 位编码，注意力的分块归约仍由
独立参考代码完成。这样可以检查量化、页表、在线 softmax、切片归并和布局恢复的组合结果。

参考计算的主要表达式如下。

```text
score[h, j] = dot(Q[h, :576], K[j, :576])
              * q_descale[h] * k_descale * softmax_scale

P[j] = exp(score[h, j] - running_max[h])
P8[j] = cast_to_selected_8bit(P[j])

acc[h, d] = sum_j P8[j] * V[j, d]       d = 0 ... 511
out[h, d] = acc[h, d] * k_descale / exp_sum[h]
```

长 KV 输入按切片产生局部的 running max、指数和及 512 维累加值，然后在同一个融合
kernel 内完成最大值重标定、归并和最终归一化。全屏蔽行按接口约定返回零输出，LSE 返回正无穷。

### 3.2 数值判据

FP8 的 attention 输出采用逐元素相对绝对误差判据。

```text
abs(actual - expected) <= 0.02 + 0.01 * abs(expected)
```

FP8 输出中超过阈值的元素比例不得超过 0.5%。输出和参考值都必须是有限值。

HIF8 用例同时覆盖宽松判据。宽松判据为 `atol=0.08`、`rtol=0.15`，超差元素比例
不得超过 0.1%。HIF8 的紧判用例仍使用上面的 FP8 统一判据，用来检查当前输入下的
实际误差没有超出紧判范围。

开启 LSE 时，有限值的最大绝对误差不得超过 0.05。参考值和设备值同时为相同符号的
无穷值时按匹配无穷处理，其他非有限值均判失败。

以下比例数值检查在 CPU 上通过独立的 `validate_scales` 执行。公开入口只检查张量元数据和 Python 标量，不回读设备张量。

| 检查项         | 判定                                                         |
| :------------- | :----------------------------------------------------------- |
| Q descale      | 正数、有限、FP32 计算中不产生零或上溢                        |
| K descale      | 正数、有限、FP32 计算中不产生零或上溢                        |
| softmax scale  | 正数、有限                                                   |
| `quant_mode` | 0 或 1                                                       |
| causal mask    | `mask_mode=3` 时必须提供 mask                              |
| LSE            | 关闭时返回空 FP32 张量，开启时返回有限值或契约允许的匹配无穷 |

### 3.3 精度结果

| 检查项                          | 结果                 |
| :------------------------------ | :------------------- |
| FP8、HIF8 及输入契约回归            | **68/68 PASS** |
| FP8 decode、页表、布局和 mask   | 全部通过             |
| HIF8 decode、causal、LSE 和页尾 | 全部通过             |
| 多 batch 及变长 Query           | 全部通过             |
| 全屏蔽行和 `seqused_q`        | 全部通过             |
| 非法参数和 CPU 离线比例检查           | 全部通过             |
| 单次 kernel 下发检查            | 通过                 |

现有回归日志记录了通过数和失败数，没有为每个用例保存逐元素最大误差摘要。因此本报告
只报告已实际取得的通过结果，不补写未经采集的最大误差或平均误差数字。

## 4 性能结果

### 4.1 采集协议

性能基准固定为单 batch、单 Query token、96 个 Query head、FP8 E4M3FN、
TND Q、PA_BBND KV、TND 输出、无 mask、关闭 LSE。每个有效 KV 长度单独启动一次
性能采集进程。每档先用独立 CPU golden 校验输出，再用相同输入预热及采样，不额外驱逐 L2。

| 项目                       | 取值                                                 |
| :------------------------- | :--------------------------------------------------- |
| kernel                     | `flash_mla_fullquant_fused`                        |
| 任务类型                   | `MIX_AIC`                                          |
| 预热                       | 3 次                                                 |
| 正式采样                   | 20 次                                                |
| 计时工具                   | `msprof --task-time=on --ascendcl=on`              |
| 计时字段                   | `op_summary*.csv` 的 `Task Duration(us)`         |
| 采样筛选                   | 按 `Task Start Time(us)` 排序，去除 1 条精度检查和 3 条预热任务 |
| 每档任务数                 | 24 条，其中 1 条精度检查、3 条预热、20 条正式采样                  |
| 是否包含编译               | 不包含                                               |
| 是否包含主机准备和派发间隙 | 不包含                                               |
| 统计量                     | 最小值、中位数、P95、最大值、变异系数（样本标准差除以均值）    |

### 4.2 绝对性能结果

下表来自各档的 `op_summary*.csv`，单位为微秒。P95 取 20 个样本升序排列后的第 19 项。

| 有效 KV 长度 | 最小值 |           中位数 |    P95 | 最大值 | 变异系数 |
| -----------: | -----: | ---------------: | -----: | -----: | -------: |
| 1,024 | 8.710 | **9.8695** | 10.783 | 11.531 | 7.24% |
| 16,384 | 16.096 | **16.7890** | 17.546 | 25.577 | 11.63% |
| 32,768 | 22.171 | **22.6335** | 23.022 | 25.512 | 3.04% |
| 65,536 | 34.578 | **35.1050** | 35.537 | 40.578 | 3.67% |

四档均为连续单 token 输入，有效 KV 长度为 256 的整数倍。融合任务直接读取 Q 和比例，
包含页表寻址、注意力计算、切片归并和最终写回。变长批次和部分尾页走设备补齐路径。

### 4.3 逻辑计算量与有效算术吞吐

为了便于复算，下表只统计 QK 和 PV 两个主要收缩的逻辑乘加量。每个有效 KV 位置
需要一个 576 维 QK 点积和一个 512 维 PV 累加，按一次乘法加一次加法计为 2 FLOP。

```text
logical_flops = 96 * KV * (2 * 576 + 2 * 512)
              = 96 * KV * 2176
```

这是由算子契约推导出的有效工作量，不包含在线 softmax、页表取址、量化转换、归并、
LSE 和输出写回。对应设备任务中位数的有效算术吞吐如下。

| 有效 KV 长度 | QK+PV 逻辑工作量 |     中位数 |   有效算术吞吐 |
| -----------: | ---------------: | ---------: | -------------: |
| 1,024 | 0.214 GFLOP | 9.8695 µs | 21.67 TFLOP/s |
| 16,384 | 3.423 GFLOP | 16.7890 µs | 203.86 TFLOP/s |
| 32,768 | 6.845 GFLOP | 22.6335 µs | 302.43 TFLOP/s |
| 65,536 | 13.690 GFLOP | 35.1050 µs | 389.98 TFLOP/s |

上述数值是有效工作量除以设备任务时间得到的折算指标，不能直接当作芯片理论峰值
利用率，不代表物理 HBM 带宽。

### 4.4 变长入口检查

单独采集 FP8 输入，Q 长度为 [1, 3]，KV 长度为 [127, 513]，8 个头，NTD 输出，开启 LSE。
在设备上提供长度、页表和比例，预热 3 次后连续调用 20 次。采样区间内共记录 20 个
`flash_mla_fullquant_fused` MIX 任务，没有额外的计算任务。PyTorch 调度记录中只有
工作区分配和视图操作，没有张量拷贝或设备标量回读。

另用相同的 FP8 输入对比 `bb5fe68a` 和当前公开入口。每组预热 5 次，逐次调用后执行
`torch.npu.synchronize()`，记录 60 次主机计时的中位数。此处包含主机调度和等待，
受运行时环境影响，不能与上表的纯设备时间直接相减。三组输出及返回的 LSE 均逐字节一致。

| 输入 | 原入口 (µs) | 当前入口 (µs) |
| :--- | ---: | ---: |
| 单 token，96 头，KV=1024 | 23629.408 | 573.608 |
| 单 token，96 头，KV=65536 | 21420.060 | 583.875 |
| 变长双 batch，8 头，KV=[127, 513] | 47779.386 | 505.359 |

## 5 结果范围

本报告的精度结果覆盖 FP8 和 HIF8 的功能矩阵。性能表采用 FP8 单 token、96 heads
的 decode 形状，指标是融合 kernel 的设备任务时间。HIF8 的性能没有混入 FP8 性能表，
避免把不同量化格式的任务时间放在同一列中。

结果文档未记录逐个精度用例的最大误差明细，也未在本次采集之外推导硬件峰值或物理内存
带宽。任何新的源码、PyPTO、CANN、设备或采样协议变更，都应按 README 中的命令重新采样。
