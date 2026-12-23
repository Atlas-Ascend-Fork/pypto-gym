---
name: pypto-conv-pro-high-perf
description: 用 PyPTO-Pro 编写高性能 conv2d kernel 的方法与配置推导：按规格（fmap/weight NCHW、stride/padding/dilation、dtype、groups）正向推导 tile_shape 与分核配置，并用 CANN profiler 验证各流水占比。触发：编写 conv pypto-pro 高性能 kernel、推导 conv 算子 tile/分核配置、conv 性能调优与 profiler 验证时使用。
---

# Conv2D 高性能 PyPTO-Pro 实现

## 输入与输出

输入为 conv 规格列表（NCHW fmap/weight shape、stride、padding、dilation、dtype、groups）。输出为每规格的分核数与 `tile_shape=[BM, BK, BN]` 及旋钮配置（`c_out_chunk`/`l1_shape`/`l0_k`）、kernel 实现与 profiler 验证数据。

参考实现位于 gym 仓 `ops/pro/experimental/conv/`：`op_kernel/conv2d.py`（多核 kernel，含全部旋钮）、`ops/pro/experimental/conv/tests/test_conv2d.py`（规格集与逐规格实测选优配置）。接口语义以 pto 仓 `python/pypto_pro/language/_api.py`（`img2col`/`Img2ColConfig`/`make_tile_group`/`get_block_idx`）为准。

## 实现骨架

padding 运行时化（`Img2ColConfig.padding` 接受运行时整型标量）使一个通用循环覆盖全部输出位置，不需要按窗口贴边做静态特化；kernel/stride/dilation/pad_value 仍为编译期常量，同一 tiling key 只编译一次：

```text
core_id = get_block_idx()
chunk_idx = core_id // group_size; co_base = chunk_idx * chunk      # N 维分片
预载：本分片 c_in_tiles×chunk 个权重槽进 L1（每核仅一次）
for work in pl.range(row_begin, row_end):                            # 私有连续行区间
    b, o = work // out_h, work % out_h
    for w0 in pl.range(0, out_w, BM * L1_M)
        运行时 clamp 加载起点 + 四向 pad（min-window） → pos_m
        for cg(L1_K 分组) → load(fmap_l1) → for gi → for ks(l0_k 切分):
            img2col(pos_m, pos_k) → move(weight_l0, offset=[ks·k_l0, 0])
            首步 pl.matmul / 后续 pl.matmul_acc（l0c 累加）→ store(FixPipe 直出 NCHW)
```

所有 tile group `depth=2`（乒乓双缓冲、互异地址、`mutex_ids='auto'`），GM→L1 加载与 img2col/matmul 流水重叠。地址表与容量断言见交付目录 `DESIGN.md`。

## 分核与展平原则（含实测教训）

1. **K 方向不可分**：store 在 K 累加完成后才发生，因此 K（c_in）必须逻辑上一次全载——weight 按分片驻留时每分片仍是全 K 深度，fmap 按 l1_k 分组时每组只读一次；对 K 做分块会引发 fmap/l0c 部分和的重复搬运，属无效优化（`l0_k` 的 K 切分是 L0 步长切分、不改变 K 逻辑全载，不在此列）。
2. **M/N 是 L1 倍数有意义 bang 的方向**：l1_m（fmap 窗口覆盖 l1_m 个 BM 输出块）与 chunk（N 方向 c_out tile 驻留）才是有效的 L1 复用；收益前提是 L1 预算允许——若全 K 驻留迫使 M/N 缩小到 cube 利用率下降，反而劣化（大 C_in×C_out 规格：大 BN 全 K 驻留的结构 A 胜过小 BN 分 chunk 的结构 B）。
3. **展平维度的 div/mod 代价**：设备侧整数除/取模约几百 ns 一次。展平 (batch, row) 每核仅需 ~2 次除法（分母为编译期常量，摊薄后可忽略）；再展平 w0 超级块会把每核除法次数放大数倍，实测全局慢 ~3×——**展平维度数量受每核单元数约束**：单元数/核应保持在几十以内。
4. **满核与拖尾**：并行单元 = B×out_h（2D 展平）。out_h < 核数时 batch 维展平消除整批空转（宽输出规格实测 +15~22%）；剩余拖尾来自单元数对核数取模——N 维分核结构（已验证手段第 5 条）通过 c_out 维补满网格消除该尾差，行数不足时优先扩 chunk/c_out 分片数而非细分单元。

## K/N 放大的调优策略

1. **K 放大（BK > 16）**：仅当 `C_in % 16 == 0` 时可行（尾块补零限单 C0 帧）。BK 放大使 c_in 迭代减少、GM 载入突发加倍；**代价是 L0A 挤压 BM（`BM·K_L0 ≤ 16384`，k3 时 BK=32 → BM≤56、BK=64 → BM≤28）且裸 BK>16 触发设备 507015 崩溃**——两者都由下述 `l0_k` 解耦解决（已验证手段第 4 条），生成器应把 (BK 放大 + l0_k) 作为组合候选。1×1 卷积 K_L0=BK 不挤压 M/N：BK 16→64/128 实测 −32~70%（受控对比，M/N 不变），BK=256 收益饱和。
2. **N 放大（BN > 64）**：BN=128 受 L0B 双缓冲容量限制（`K_L0·BN·4 ≤ 64KiB`）——需要 weight_l0 单缓冲（depth=1，牺牲搬运流水）或更大 L0B 才可行，策略上保留候选、实现待扩展。
3. **L1_K（fmap 通道分组）**：`l1_k ≤ c_in_tiles`，fmap MTE2 流量 ÷ l1_k，实测 −10~35%；l1_m 空间复用在宽输入上 −40%。注意 l1_m≥2 与 l1_k≥2 联用触发 LOAD3D errcode 155、与 min-window 联用有精度问题（见边界）。

## 已验证的有效优化手段（按收益排序）

1. **权重全载驻留（weight residency，整体 2.7×）**：per c_out tile 把全部 c_in 权重槽一次性预载进 L1（权重与 batch 无关，batch 循环移到预载之内），主循环只做 L1→L0B 搬运（MTE1），权重不再触 GM。实现要点：权重 tile group `depth=c_in_tiles`，预载循环与主循环的 `.next()` cursor 每 (o, w0) tile 恰好各走满一圈、自动对齐，无需运行时索引。
2. **fmap 提载 + c_out 内循环（fmap-hoisted chunked residency，可驻立时 +23~48%）**：fmap 窗口每个 (b, o, w0, c_in) 只读一次、被 chunk 内所有 c_out tile 复用（消除 c_out_tiles 倍重复读）；权重槽布局 [c_in][c_out-in-chunk]，cursor 按 (c_in 外、c_out 内) 顺序消耗；l0c `depth=chunk`（每 c_out 一个 FP32 累加器），最后一个 c_in 步用槽自身 handle 就地 store。尾块用运行时 `if` 守卫：**cursor 无条件推进保持对齐，仅 compute/store/preload 被守卫跳过**。
3. **min-window（BM 越过输入宽放大，单规格 −12~35%）**：当理想窗口 `W_win > W_in` 时，把 L1 加载 clamp 到整行输入（`W_win_eff = min(W_win, W_in)`，每行每 (b,o,c_in) 只载一次），右侧缺口折进运行时 `pad_right`（编译期常量 `short = max(0, W_win - W_in)`，`pad_right = d_w_bot + short`），`wo_gen` 改用 `W_win_eff` 计算。这样 BM 不再被 `W_win ≤ W_in` 锁死，`BM ≥ out_w` 时每输出行只剩一次 tile 迭代。要点：`W_win ≤ W_in` 时 `short=0`、公式与原实现完全一致（对其他规格无操作）。
4. **K_L0 解耦（l0_k）**：K_L1（GM→L1 粒度 = `BK·KH·KW`）与 K_L0（L0A/L0B 步长）解耦——aclnn Conv2DV2 即此策略（实测 tiling：`kAL1=288, kL0=48`）。L0 级按 `k_slices = BK·KH·KW / l0_k` 次迭代：`img2col(pos_k=组基址+ks·l0_k)` 前进 + `move(offset=[ks·l0_k, 0])` 切出权重 K 条带。收益：BM 摆脱 LOAD3D dst 限制、`c_in_tiles` 减半（GM 载入次数减半、突发加倍）、**绕开裸 BK>16 的设备 507015 崩溃**（大型 C_in 规格 BK64+l0k=288 实测 −59%）。实现要点：① weight L1 槽按索引访问 `weight_l1_buffer[ci·chunk+co]`（线性游标在 ks>0 会错指 co>0 槽导致全局精度错；索引访问同时解锁 chunk>1 联用，中大型 C_in 规格 BK32+l0k=144+chunk=2 再降 16~32%）；② auto_mutex 对 offset move 按 `[槽基址+off, 槽基址+整槽大小)` 查跨界，槽 stride 必须加 padding `(k_slices−1)·k_l0·bn·2`；③ L0B 约束 `k_l0·bn·2·db ≤ 64KiB`（l0k=288 → bn ≤ 42）；④ l0_k 为 `kw·16` 的倍数时权重 K 条带与 GM NCHW 块对齐。
5. **全行宽 tile（BM ≥ out_w，W 整行不切分）**：torch mDim 结构的对应做法——W 方向不做多 tile 切分，BM 直接取 ≥ out_w 的 16 倍数（LOAD3D dst 用 l0_k 压小，如 k3/BK16 取 l0k=48 切 3 片）。收益机制是 w0 迭代次数归一（每 tile 的 img2col/cursor/发射开销消除），实测 fmap 流量近似不变——MTE2-bound 且 out_w 大（≥160）的规格优先尝试，单规格最高 −29%。适用约束：W 较小的规格已被 min-window 覆盖、无增量。
6. **N 维分核 + 每核单次预载（多规格再降 20~48%）**：核心网格从 (b,o) 行单元改为「每核固定一个 c_out 分片 + 私有连续行区间」：`group_size = num_cores // c_out_chunks`，`chunk_idx = core_id // group_size`（co_base 运行时标量），行区间 `[slot×rows_per_core, …)` 连续分配；该分片的 `c_in_tiles×chunk` 个权重槽在核启动时预载**一次**，行循环内游标按 (ci, co) 消费、每行恰好对齐。收益：① 权重 MTE2 流量 ÷ c_out_chunks（原结构每 chunk 重预载、每核只摊数行）；② 尾差消除（c_out_chunks×group_size 恰好整除核数）；③ 行数少的规格核利用率提升；④ 同分片各核读相同 fmap 窗口，L2 命中更好。实现要点：`pl.range(start, stop)` 支持运行时空区间（空闲核零迭代自然落空）；load/store 的 co 偏移运行时化即可。
7. **结构选型（A/B 实测选优）**：权重驻立可行性由 `c_in_tiles × chunk × K_L1·BN·2 ≤ L1 预算` 决定——C_in×C_out 乘积大（权重总量超预算）时只能走小 chunk 结构，可驻立时大 chunk 更优。两结构的 mutex/cursor 开销与 cube 利用率差异难以精确建模，按规格实测选优（逐规格 A/B 实测脚本，本地工具不入库）。
8. **tile 推导仍是第一层**：BK/BM/BN 推到容量与迭代次数边界——这些决定迭代次数下限，驻立优化建立在其之上。

## 配置推导（正向分析）

优化主轴从工作分解与流量模型推出：并行单元 = `B × ceil(C_out/BN) × Ho`，每单元 `ceil(Wo/BM)` 次 tile 迭代，每次迭代加载一次权重（`K_L1·BN·2` 字节）与一次 fmap 窗口（`DKH·W_win_eff·BK·L1_K·2` 字节）。profiling 显示 MTE2（GM→L1）是常见瓶颈通路，因此主轴是**在容量约束内把 BM、BN、迭代次数推到边界**：

1. `BK`：k1 规格 64/128（L0 不挤压 M/N）；k3 规格 16 起步，放大须组合 `l0_k`。前提 `C_in % 16 == 0`。
2. `BM`：min-window 使 BM 不再受 `W_win ≤ W_in` 约束，按 `BM·k_l0 ≤ 16384`（LOAD3D 单指令 dst 上限）取能覆盖 `out_w` 的最小 16 倍数——`BM ≥ out_w`（全行宽）后每行一次 tile 迭代即为最优（继续增大 BM 只浪费 L0A，实测曲线平坦）。
3. `BN`：能整除 C_out 且满足 L0B 容量的最大值。BN 大使 c_out_tiles 与写出次数减少。
4. `l0_k`：BK>16 或需要大 BM 时启用；`l0_k` 为 `kw·16` 的倍数保证权重条带与 GM NCHW 块对齐。
5. 分核：N 维网格（已验证手段第 6 条），`c_out_chunks × group_size` 整除核数、零尾差。
6. 断言边界：`BM·k_l0·2·db ≤ 64KiB`（L0A）、`k_l0·BN·2·db ≤ 64KiB`（L0B）、`BM·BN·4·chunk·L1_M ≤ 256KiB`（L0C）、L1 总量 512KiB（含权重槽 stride padding）。

## profiler 验证

用 CANN `torch_npu.profiler`（msprof 后端）验证，**只看 kernel 设备耗时**（wall 口径含 ~百微秒级 host 启动开销，不可用于小 shape 对比）：

```python
exp = _ExperimentalConfig(profiler_level=ProfilerLevel.Level1, aic_metrics=AiCMetrics.PipeUtilization)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU], experimental_config=exp) as prof:
    kernel[cores](x, w, y); torch.npu.synchronize()
prof.export_chrome_trace(path)   # 触发解析 → mindstudio_profiler_output/op_summary*.csv
```

读 `op_summary*.csv` 的 `Task Duration`（kernel 设备耗时）与 `aic_mte1/mte2/mte3/mac/scalar/fixpipe_time(us)`、`aic_*_ratio`、`cube_utilization(%)`（各流水耗时与占比）；chrome trace 里按 kernel 名聚合（排除 `Computing` 与 `HostToDevice`）。对照组用同规格同设备同口径的 torch conv2d（aclnn）。

判读：MTE2 占比高 → 加载 bound（检查重复加载与 tile 配置）；MAC 占比高且 MTE2 低 → cube 饱和，转向指令形状/发射效率；FixPipe/Scalar 偏高 → 写出/标量开销，考虑加大 BN。设备测时抖动可达 10×：同配置多轮采样，取无干扰最小值或中位数，单次结果不可信。

## 边界与已知约束

- `groups != 1` 断言拒绝；bias/relu 融合未实现。
- `C_out % BN != 0` 尾通道会被 `c_out_tiles` 整除丢弃（BN 必须整除 C_out）。
- C_in 尾块补零限单 C0 帧：`BK == 16` 或 `C_in % 16 == 0`。
- `DKH >= H` 断言拒绝；`W_win > W_in` 已由 min-window 覆盖（不再拒绝）。
- `l1_m ≥ 2` 与 min-window 联用会精度错（窗口 clamp 后超块 pos_m 偏移失配）；`l1_m ≥ 2` 与 `l1_k ≥ 2` 联用触发 LOAD3D errcode 155——l1_m 放大前先确认这两条。
- 裸 BK>16（无 l0_k 切分）触发设备 507015；调试时必须逐规格隔离进程运行（设备崩溃会污染同进程后续用例，且崩溃后同进程的后续「失败」多为连锁污染而非真实问题）。
- 性能测量的设备抖动可达 10×：同配置多轮采样，取无干扰最小值或中位数，单次结果不可信。
