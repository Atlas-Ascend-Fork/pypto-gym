---
type: "PyPTO Performance Optimization Card"
title: "compute-first：各 rank 部分和累加进同一 L0C，末份单次 fixpipe"
description: "把通信内容从 FP32 结果面板换成 BF16 算子切片后，各 rank 的 chunk 沿 splitK 链在 Cube 侧累加进同一块 L0C，每个输出 tile 只 fixpipe 一次。"
status: "draft"
tags: ["pypto-pro", "communication", "distributed", "compute-first", "reduce", "split-k"]
item_id: "accumulate-partial-results-in-l0c"
bound_hint: "MAC、MTE2、MTE3、FIX"
applicability: "各来源持有同一输出 tile 的不同 K 段操作数，输出持有者可收齐这些切片并在同一 Acc 中累加。"
target_api_gate: "matmul 必须使用 Left/Right/Acc tile 并在 Cube 侧执行；累加必须落在同一块 Acc tile 上（首块 matmul 覆盖写，其余 matmul_acc 累加）。"
---

# compute-first 与部分和累加

## 何时用

- 各 rank 可独立计算自己的贡献，随后交换贡献并求和。
- 需要明确区分本地 Cube 计算完成、设备内交接和跨 rank 到达三个阶段。

## 何时不适用

- 本地计算依赖尚未收到的输入时，应先设计输入交换。
- 需要严格固定顺序时，来源遍历顺序也必须固定；不能以原子加替代确定性协议。
- 相比逐份写 GM 的对照，同 Acc 累加可减少 `splitKNum−1` 次 fixpipe、`splitKNum` 次 GM 面板读回及
  `splitKNum−1` 次向量加法。若可向量端直接交接，需按实际路径减少对照中的读回和固定开销。效应小于测量分辨率时记为未分辨。

## 原理

`matmul` 的输入为 L0A/Left 与 L0B/Right，输出为 L0C/Acc，不能把 UB/Vec tile 当矩阵乘输出。

同一个输出 tile 沿 splitK 链累加时，首块用 `pl.matmul` 覆盖写建初值、其余块用 `pl.matmul_acc` 累加，**所有部分和共用同一块 L0C**。mmad 次数与逐份写出完全相同，差别只在部分和出门几次：

| 口径 | 每 tile fixpipe | 向量端额外工作 |
| --- | --- | --- |
| 逐份写出 | `splitKNum` 次 | 读回 `splitKNum` 份面板 + `splitKNum − 1` 次求和 |
| 同 Acc 累加（本卡） | **1 次** | **无** |

跨 rank 交接仍要过窗口：每个 rank 把自己那份算子切片 `a|b` 写进全部 peer 的窗口槽位，屏障之后每个窗口都持有全部 `splitKNum` 个槽位，Cube 逐个槽位做乘积累加。

## 通用模型（公式预估）

符号定义（与装置、实现无关）：

| 符号 | 含义 |
| --- | --- |
| `splitKNum` | 该 tile 实际累加的 K 段数。示例每个来源提供一段 |
| `M`、`N` | 单个输出 tile 的行/列规模 |
| `e` | 本简化对照中，部分和写出与最终写出使用的共同元素宽度 |
| `b` | 单份部分和面板字节数，`b = M · N · e` |
| `BW_fix` | fixpipe 的有效搬运带宽（L0C→GM），B/s |
| `BW_gm` | 片外到 UB 的读回带宽，B/s |
| `T_FIX(b)` | 单次 fixpipe 时长，`T_FIX(b) ≈ b / BW_fix + T_fix0`，`T_fix0` 为指令固定开销 |
| `T_load` | 单份面板读回 UB 时长，`T_load ≈ b / BW_gm` |
| `T_add` | 单次向量求和（`pl.add`）时长 |
| `T_comp` | 本 tile 全套 mmad 的 Cube 时长（与部分和出门几次无关） |
| `T_RS` | 对照组共同的操作数交换项，含发布和完成等待。部分和的 GM 写回与读回单独计入 |
| `T_fix_card` | 本卡引入的额外固定开销（跨核事件对、屏障顺序约束） |

主式（同一块 L0C 内累加，末份只出门一次）：

```text
T ≈ T_comp + T_FIX(b) + T_RS + T_fix_card
```

以下对照采用逐份写出到 GM 再由向量端读回求和。向量端需装载全部 `splitKNum` 份面板，
其中第一份建立初值，其余 `splitKNum−1` 份参与加法；因此读回次数与加法次数不同。
本模型比较同一操作数交换与计算，仅改变部分和写出/归约位置；两边的 `T_RS` 才可视为相同。
若通信内容从结果面板改为操作数切片，或两条路径写出的 dtype 不同，分别按实际网络传输、写回和读回计费，再比较完整路径。

```text
T_parts ≈ T_comp + splitKNum · T_FIX(b) + splitKNum · T_load + (splitKNum − 1) · T_add + T_RS
```

收益：

```text
S = T_parts / T
  ≈ 1 + [(splitKNum − 1) · (T_FIX(b) + T_add) + splitKNum · T_load − T_fix_card]
        / (T_comp + T_FIX(b) + T_RS + T_fix_card)
```

直接判据是完整路径比较：`T_parts > T`，展开即

```text
(splitKNum − 1) · (T_FIX(b) + T_add) + splitKNum · T_load > T_fix_card
```

这是唯一的必要条件；下面两条只是从它派生的读法，不是额外门槛：

1. **可省项大于引入项**：上式成立时才有收益；不成立时本卡不应使用。
2. **`splitKNum` 足够大以摊薄固定开销**：`splitKNum > (T_fix_card + T_FIX(b) + T_add) / (T_FIX(b) + T_load + T_add)`
   是条件 1 的等价变形。面板尺寸只通过 `T_FIX(b)` 进入比较，没有独立的 `b` 门槛：
   小面板也可能因避免重复 fixed 写而收益，直接代入完整式判断即可。

`T_RS` 与 `T_FIX` 的相对大小只影响 `S` 的分母，不改变“是否值得”的符号；判断始终看 `T_parts > T`。

适用假设：通信内容必须是 **Cube 能继续参与的算子切片**（`a|b` 形式，可参与下一次 mmad）；
跨 rank 交换与归约的字节数不因本卡而改变；`splitKNum` 份贡献的到达时间可比（屏障后统一消费）。

**口径限制（重要）**：通信内容已是算好的 FP32 部分和时，可按原精度契约用向量归约。若尝试用单位阵乘法把已有面板加入 Acc，先验证输入 dtype、布局和精度。每经矩阵乘法转入一份面板，就计一次该路径的搬入和计算，按实际转入份数计费，再比较完整路径。
AIV 向量指令不能直接以 L0C tile 为操作数。Cube 可经 FIX 用 `pl.move(vec, acc, acc_to_vec_mode=…)` 将结果直接交给 Vec (UB)。对照应按实际支持的模式、精度、缓冲和同步条件计入 FIX 交接及向量累加成本。上面的 GM 模型只适用于实际写回和读回的路径。Acc→Vec 合约见 [PyPTO的 move 接口](https://gitcode.com/cann/pypto/blob/master/python/pypto_pro/language/_api.py)；板端检查覆盖 `SingleModeVec0`。收到的 FP32 面板能否进入 L0C 是另一项约束，须另外验证实现和成本。

## 怎么改（before / after）

before：每算完一个 rank 的 chunk 就把部分和 fixpipe 到 GM（`pl.store(parts, cc, [r * M + mi, ni])`），再由向量端把 `splitKNum` 份面板读回 UB、做 `splitKNum − 1` 次 `pl.add` 求和。每 tile `splitKNum` 次 fixpipe。

after：同一块 L0C 沿 splitK 链累加，末份只写一次。
代码等级：结构示意（Cube 段为 `single` 分支的完整形态；向量段的 `ta/tb` 已装载且在 MTE3 上可用，窗口基址的元素类型为 `DT`，`SLOT`/`AB` 均以该类型的元素计，`CC` = `pl.CrossCoreSyncMode.INTRA_BLOCK`）。

```python
# 向量端：本 rank 的 a|b 切片写进每一个 peer 的窗口（含自己），然后屏障并放行 Cube
if pl.get_subblock_idx() == 0:
    for r in pl.range(nr):
        dst = pld.remote_ptr(win, data, r)
        pl.store(pl.make_tensor(pl.addptr(dst, me * SLOT), [M, K], dtype=DT), ta, [0, 0])
        pl.store(pl.make_tensor(pl.addptr(dst, me * SLOT + AB), [K, N], dtype=DT), tb, [0, 0])
pld.barrier(win)
pl.system.set_cross_core(pipe=pl.PipeType.MTE3, event_id=7, sync_mode=CC)

# Cube 端：同一块 Acc 沿 splitK 链累加，每 tile 只 fixpipe 一次
pl.system.wait_cross_core(pipe=pl.PipeType.MTE2, event_id=7, sync_mode=CC)
for mi in pl.range(0, M, BM):
    for ni in pl.range(0, N, BN):
        for r in pl.range(nr):
            base = pl.addptr(own, r * SLOT)
            pl.load(la, pl.make_tensor(base, [M, K], dtype=DT), [mi, 0])
            pl.load(lb, pl.make_tensor(pl.addptr(base, AB), [K, N], dtype=DT), [0, ni])
            pl.move(xa, la)
            pl.move(xb, lb)
            if r == 0:
                pl.matmul(cc, xa, xb)
            else:
                pl.matmul_acc(cc, cc, xa, xb)
        pl.store(out, cc, [mi, ni])          # 全 tile 唯一一次 fixpipe
```

## 正确性与限制

- 正确性用两套判据：小规模固定形状做语义验收（逐元素比对），大规模做收益对照（两序合并，避免缓存与调度偏置）。
- 参考实现的 BF16 约定是**输入量化**：`A`、`B` 先按 BF16 舍入，进入 mmad 后由 `matmul_acc` 在 L0C 内按 FP32 累加，
  不在每份部分和处再做一次 BF16 舍入。若目标算子要求“每份贡献先 BF16 舍入再求和”，那是另一条数值路径，
  必须保留原舍入点单独实现和标定，不能拿本卡的 L0C 累加结果直接当 golden。
- 跨核事件 ID 与手工同步资源要统一分配；改变启动核数时，需重新核对信号和屏障的参与范围。
  注意 `pld.barrier` 的 `flush_store` 使用**硬编码 event id 0**，调用期间不得让 MTE3→V event 0 在途。
- 累加器、窗口槽位和输出缓冲的生命周期不同；复用前必须确认读者已完成。
- 收益只在 `T_parts > T` 时出现；条件 1 是这条比较的展开，条件 2 是它的等价变形。
  小 `splitKNum` 或小面板下不要仅凭单项大小下结论，直接比较两条完整路径。

## 参考资料

- 语法引用：`pl.matmul`、`pl.matmul_acc`、`pl.move`、`pl.store/load`、`pl.system.set_cross_core/wait_cross_core`、`pld.remote_ptr`、`pld.barrier`、`pl.add`。
