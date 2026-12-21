# Conv2D（PyPTO-Pro）高性能指导

`conv2d` 使用原生 PyPTO-Pro 实现 NCHW 卷积：NCHW 输入与权重经 `pl.load` 直送 L1（fmap `NC1HWC0`、权重 `FRACTAL_Z`），`pl.img2col` 把 L1 特征窗口展开到 L0A，`pl.matmul` / `pl.matmul_acc` 在 Cube 上完成乘累加，`pl.store` 以 FixPipe 直出 NCHW。**padding 是运行时值**（`Img2ColConfig.padding` 接受运行时整型标量），kernel/stride/dilation/pad_value 仍是编译期常量；一个通用双层循环即可服务全部输出位置，同一 tiling key 只编译一次。算子的目的形态是「按规格正向推导配置的高性能实现」，推导规则、验证方法与全量数据见本文与 [RESULTS.md](RESULTS.md)。

## 产品支持情况

| 项 | 取值 |
| :--- | :--- |
| 芯片 | Ascend 950PR / 950DT（`pl.jit` Cube 通路） |
| 能力依赖 | `pl.jit` / `pl.Tensor` / `pl.TileType` / `pl.make_tile_group`、`MemorySpace.Mat/Left/Right/Acc`、布局 `NC1HWC0` / `FRACTAL_Z` / `NZ` / `ZN`、`pl.load` / `pl.move` / `pl.img2col`（`pl.Img2ColConfig`，padding 支持运行时整型标量）、`pl.matmul` / `pl.matmul_acc`、`pl.set_validshape`、`pl.min` / `pl.max` / `pl.range`、`pl.section_cube`、`pl.get_block_idx` / `pl.get_block_num` |
| 分核数 | N 维网格：每核固定一个 c_out 分片（`chunk_idx = core_id // group_size`）+ 私有连续行区间；权重每核只预载 1 次；`c_out_chunks × group_size` 整除核数，零尾差 |
| 实测环境 | Ascend950PR（davinci0 单卡），CANN 9.3.0 weekly、pypto 0.3.0（cann-pypto run 包随 CANN 伞目录安装）、PyTorch 2.x + torch_npu、Python 3.12 |
| 测试标注 | pytest 用例（`tests/ops/experimental/conv/test_conv2d.py`，纳入全量收集）；规格集取自性能场景集（ResNet-50 式 19 规格，编号 001-019），golden 用同设备 `torch.nn.functional.conv2d`，`atol/rtol = 0.01`；性能一律用 CANN profiler 的 kernel 设备耗时口径 |
| 依赖 | pypto / pypto_pro、torch、torch_npu |

## 功能说明

输入 `input_tensor` 为 `[B, C_in, H, W]`，权重 `weights` 为 `[C_out, C_in, KH, KW]`，输出 `output_tensor` 为 `[B, C_out, Ho, Wo]`，全部 NCHW 逻辑布局：

```text
out[b, co, ho, wo] = sum_(ci, kh, kw) input[b, ci, sh*ho - ph + dh*kh, sw*wo - pw + dw*kw]
                     * weight[co, ci, kh, kw]        （越界补 pad_value = 0）
```

**支持域**：`groups == 1`；`C_out % BN == 0`（BN 由推导给出）；`C_in` 任意（尾通道由 TLOAD 单帧补零，见约束表）；`H/W` 任意（W 尾块由 `set_validshape` 收窄 + 运行时 padding 覆盖）；`stride >= 1`、`dilation >= 1`、对称 padding；bf16 / fp16。

**数值契约**：FP32 累加器沿 `C_in/BK` 步乘加，最后一次 `matmul_acc` 收尾后经 FixPipe 一次舍入写出；与 torch conv2d 在 `atol/rtol=0.01` 门限内全元素通过。

## 函数原型

```python
def make_conv2d_kernel(conv_params: ConvParams, *, double_buffer: bool = True,
                       c_out_chunk: int | None = None,        # c_out 分片大小（None=全部分片）
                       weight_l0_resident: bool = False,      # L0B 权重驻留（实测无收益，保留开关）
                       l1_shape: int[2] | None = None,        # [L1_M, L1_K] L1 级复用
                       l0_k: int | None = None,               # K_L0 步长（默认=BK*KH*KW）
                       l1_h: int = 1,                       # 每个 L1 窗口覆盖的输出行数
                       weight_resident_steps: int | None = None)  # 驻留 L1 的前导 c_in 步数（None=全部）
conv2d_pypto_pro[core_num](input_tensor, weights, output_tensor)
```

`ConvParams` 字段：`batch_size / input_shape[2] / in_channels / out_channels / kernel_size[2] / stride[2] / padding[2] / dilation[2] / groups / dtype("bfloat16"|"float16") / tile_shape[3]=[BM,BK,BN] / core_num`。`double_buffer=False` 退化为单缓冲（对照基线）。各旋钮的语义与实现见 [DESIGN.md](DESIGN.md)。

## 约束说明

| 约束 | 来源 |
| :--- | :--- |
| `groups == 1` | kernel 断言，分组卷积未实现 |
| `BM % 16 == 0`、`BK % 16 == 0`、`BN % 16 == 0` | fractal 几何（C0=16） |
| L0/L1 双缓冲容量（见 DESIGN.md 地址表） | kernel 断言：L0A/L0B 各 `<= 64KiB`（双槽）、L0C `<= 256KiB`（双槽）、L1 总量 `<= 512KiB` |
| `DKH + (l1_h-1)·SH < H` | H 窗口必须能 clamp 出合法加载起点；`W_win > W` 已由 min-window 覆盖（不再拒绝） |
| `l1_h == 1` 或 `BM·L1_M ≥ out_w` | 多行 L1 窗口只在全行宽 tile 下有效（M 块按 `l1_h·out_w` 展平） |
| `weight_resident_steps == None` 或 `c_out_chunk == 1` 且未开 `weight_l0_resident` | 流式权重槽按 step 乒乓，要求 chunk=1（kernel 断言） |

## 高性能指导

**优化主轴从工作分解与流量模型推出**。并行单元 = `B × ceil(C_out/BN) × Ho`，每单元 `ceil(Wo/BM)` 次 tile 迭代；每次迭代加载一次权重（`K_L0·BN·2` 字节）与一次 fmap 窗口（`DKH·W_win·BK·2` 字节）。权重总流量 `= C_out · Ho · w_blocks · K_L0 · 2`，**与 BN 无关、正比于 w_blocks**——各流水 profiling 显示 MTE2（GM→L1）是瓶颈通路，所以主轴是：**在容量约束内把 BM、BN 推到边界，用最少迭代次数覆盖输出**。

按规格推导（最终配置逐规格实测选优，见 RESULTS 全量结果表；推导要素如下）：

1. **`BK`：k1 规格 64/128、k3 规格 16 或 32**（1×1 卷积 K_L0=BK 不挤压 L0，可安全放大，实测 −32~70%；k3 放大须配合 `l0_k` 切分绕开 dst 限制与设备崩溃，`C_in % 16 == 0` 前提）。
2. **`BM`：≥ out_w 的最小 16 倍数（全行宽 tile）**。W 不切分使 w0 迭代归一（消除每 tile 的 img2col/cursor/发射开销，大 out_w 规格实测最高 −29%）；`BM > W_in` 由 min-window 自动覆盖（窗口 clamp 到输入行宽）。BM 上限由 `BM·k_l0 ≤ 16384`（LOAD3D dst）与 L0A 容量约束。
3. **`BN`：{64, 128, 32} 中能整除 C_out 且满足 L0B/L1 容量的最大值**（双缓冲 `k_l0·BN·4 ≤ 64KiB`；权重驻留 `C_in·KH·KW·BN·chunk·2 ≤ 512KiB`）。BN≤32 时 cube 有效算力实测下降约 1.7 倍；L1 放不下 BN=64 的完整权重时，用 `weight_resident_steps` 让前导若干步驻留、其余按行组流式重载（case_018：BN 32→64，−30%）。
4. **`l0_k`：BK>16 时启用**，把 K_L0 与 BK 解耦（如 BK64+l0k=288、BK32+l0k=144），解锁 BM 并绕开设备崩溃；`l0_k` 须整除 `BK·KH·KW`。
5. **`l1_shape=[L1_M, L1_K]`**：L1_K 分组使 fmap MTE2 流量 ÷L1_K（实测最高 −35%）；L1_M 空间复用受 `l1_m×l1_k` 联用限制（见 RESULTS）。
6. **`c_out_chunk`：L1 预算内尽量大**（权重驻立 `C_in×chunk×K_L1·BN·2 ≤ 512KiB`），分片越大每核权重预载次数越少；N 维网格下分片数与核数整除配平。
7. **`l1_h`：多行 L1 窗口**（全行宽 tile 下）。一次 GM→L1 载入覆盖 `l1_h` 个输出行，相邻行共享重叠的输入行（k3s1 下 fmap MTE2 流量 ÷ `1+2/l1_h`）；M 块在 `l1_h·out_w` 上展平，不再按输出行补齐到 16 行。取使 `l1_h·out_w % BM == 0` 且 `l1_h·out_w·BN·chunk·4 ≤ 128KiB`（L0C 累加器）的最大值；1×1 规格收益最大（实测 −13%~−45%）。
8. **核数 `min(32, c_out_chunks × group_size)`**：N 维网格自动满载，零尾差。
9. **验证一律用 CANN profiler 的 kernel 设备耗时**（`torch_npu.profiler` Level1 + `PipeUtilization`，读 `op_summary*.csv` 的 `Task Duration` 与 `aic_*` 列）；wall 口径含百微秒级 host 启动开销，不可用于小 shape 对比。设备测时抖动可达 10×，须取多轮中位/最小值。
10. **残差与边界**：19 规格性能比例（torch/本算子，torch 取 12-11 三次采集中位、case_001/004 含 12-14 复测取五次中位）0.84~1.84，17 个规格 ≥ 1.0；未达标的 2 个：case_012 的 cube 占比已达 0.79，case_016 为 1×1 小规格（MTE2/FixPipe 主导），详见 RESULTS。

接口语义细节（`Img2ColConfig` 的编译期/运行时字段划分、`pos_m/pos_k` 语义）以 pto 仓 `python/pypto_pro/language/_api.py` 与 `python/pypto_pro/ir/op/block_ops.py` 的注释为准。

## 目录说明

```
conv/
├── README.md            # 本文：功能、约束、高性能指导
├── DESIGN.md            # tile 几何、地址表、双层循环边界推导
├── RESULTS.md           # 19 个性能规格的功能与全量性能结果
├── op_kernel/
│   └── conv2d.py        # N 维分核多核 kernel（l1/l0 旋钮）+ host 工具
```

用法：

```bash
source ~/pypto/env_setup.sh
pytest tests/ops/experimental/conv/test_conv2d.py -v    # 19 个性能规格（正确性，纳入全量测试收集）
```
