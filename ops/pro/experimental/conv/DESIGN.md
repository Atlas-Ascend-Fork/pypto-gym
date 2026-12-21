# Conv2D（PyPTO-Pro）设计说明

对应实现：[op_kernel/conv2d.py](op_kernel/conv2d.py)。接口、约束与高性能指导见 [README.md](README.md)，已验证情况见 [RESULTS.md](RESULTS.md)。

## 1. 编译期 / 运行时划分

`make_conv2d_kernel(conv_params, *, double_buffer, c_out_chunk, weight_l0_resident, l1_shape, l0_k, l1_h, weight_resident_steps)` 把全部几何闭包进 kernel 体，形成编译期常量：

| 编译期常量 | 用途 |
| :--- | :--- |
| `BM/BK/BN`（`tile_shape`） | tile 几何；`BM*L1_M ≥ out_w` 时为全行宽 tile（W 不切分） |
| `K_L1_full = BK*KH*KW`、`k_l0`（默认 `= K_L1_full`）、`k_slices = K_L1_full / k_l0` | K_L1（GM→L1 粒度）与 K_L0（L0A/L0B 步长）解耦 |
| `L1_M/L1_K`（`l1_shape`） | L1 级复用：M 超块覆盖 `L1_M` 个 BM 块、K 分组一次载 `L1_K` 个通道组 |
| `L1_H`（`l1_h`）、`win_rows = DKH + (L1_H-1)*SH`、`n_blk = ceil(L1_H*out_w/BM)` | 每个 L1 fmap 窗口覆盖 `L1_H` 个输出行（仅全行宽 tile）；M 块在窗口的 `L1_H*out_w` 个位置上展平为 `n_blk` 块 |
| `res_steps`（`weight_resident_steps`，默认 `= c_in_tiles`）、`streaming = res_steps < c_in_tiles` | 驻留 L1 的前导 c_in step 数；其余 step 的权重经 `db` 个尾随槽按行组流式重载（见 §5.2） |
| `DKH/DKW = (K-1)*D + 1`、`W_win = (L1_M*BM-1)*SW + DKW`、`W_win_eff = min(W_win, W_in)` | L1 fmap 窗口几何（min-window：窗口 clamp 到输入行宽） |
| `short_win = max(0, W_win - W_win_eff)`（全行宽 tile：`max(0, (out_w-1)*SW + DKW - W_win_eff - PW)`） | min-window 右缺口，运行时折入 `pad_right`；全行宽 tile 恰好生成 `out_w` 列 |
| `h_clamp_max = H-win_rows`、`w_clamp_max = W-W_win_eff` | clamp 上限 |
| `C_in_tiles = ceil(C_in/BK)`、`C_out_tiles = C_out/BN`、`chunk`、`c_out_chunks` | 循环次数 |
| `group_size = max(1, 核数/c_out_chunks)`、`groups_per_b = ceil(Ho/L1_H)`、`groups_per_core` | N 维分核几何（编译期计算，避免运行时除法） |
| `weight_l1_stride = weight_l1_size + (k_slices-1)*k_l0*BN*2` | 权重槽跨距（见 §4） |
| L1/L0 地址表与容量断言 | 资源计划 |

运行时值只有三类：四向 `padding`、随 pad 推导的 `pos_m`/`wo_gen`、尾块有效形状 `mc`/`mc_flat`。因此 shape 边界情况不进 tiling key，同一 key 只编译一次。

## 2. Tile 类型与地址表

| Tile | 类型 | 形状 | 地址 |
| :--- | :--- | :--- | :--- |
| fmap L1 | `Mat / NC1HWC0` | `[1, BK·L1_K/16, win_rows, W_win_eff, 16]` | `0x00000` 起，双槽 |
| weight L1 | `Mat / FRACTAL_Z` | `[K_L1_full/16, BN/16, 16, 16]`，槽距 `weight_l1_stride` | fmap 区之后，`res_steps*chunk` 个驻留槽（流式时再接 `db` 个尾随槽） |
| fmap L0A | `Left / NZ` | `[BM, k_l0]` | `0x0000`，双槽 |
| weight L0B | `Right / ZN` | `[k_l0, BN]` | `0x0000`，双槽 |
| l0c | `Acc / NZ / FP32` | `[BM, BN]`，`chunk*n_blk` 槽 | `0x0000` |

权重槽跨距 padding 的由来：`auto_mutex` 对带 offset 的 move 按 `[槽基址+off, 槽基址+整槽大小)` 检查跨槽越界，最大 offset（`(k_slices-1)*k_l0`）的切片访问必须落在本槽跨距内，故槽距追加 `(k_slices-1)*k_l0*BN*2`。`k_slices == 1`（默认 `l0_k=None`）时跨距等于槽大小，与旧布局一致。

容量断言在 kernel 构造期执行：

```text
fmap_l1_size*db                                            <= weight_l1_base - fmap_l1_base
weight_l1_base + weight_l1_stride*(weight_slots-1) + size  <= 524288        # L1 总量
BM*k_l0*2*db      <= 65536        # L0A（k_l0 解耦后 BM 不再被 K_L0 挤压）
k_l0*BN*2*db      <= 65536        # L0B（l0k=288 时 BN ≤ 42）
BM*BN*4*chunk*n_blk <= 262144       # L0C（n_blk 个累加器，每步消耗恰好一轮，游标逐步对齐）
BM*K_L1_full <= 16384 仅在 l0_k=None 时隐含于上式；l0_k 显式给出时以 BM*k_l0 计
```

所有 tile group `depth=2` 乒乓（`double_buffer=False` 退化为 `depth=1`）、`mutex_ids='auto'`。

## 3. N 维分核网格（每核一个 c_out 分片 + 私有行区间）

核心网格从「行单元 grid-stride」改为「c_out 分片 × 私有行组区间」（行组 = 同一 batch 内 `L1_H` 个输出行，`L1_H=1` 时即单行）：

```text
group_size       = 核数 // c_out_chunks                    # 同一分片的核心数（编译期）
groups_per_b     = ceil(Ho / L1_H)                          # 每个 batch 的行组数
chunk_idx        = core_id // group_size                   # 本核负责的 c_out chunk
co_base          = chunk_idx * chunk                       # 运行时标量（load/store 偏移用）
g_begin          = (core_id % group_size) * groups_per_core  # 私有行组区间 [g_begin, g_end)
g_end            = min(g_begin + groups_per_core, B*groups_per_b)
b_idx, o         = g // groups_per_b, (g % groups_per_b) * L1_H   # 行组的 batch 与首输出行
```

- **权重每核只预载 1 次**：`for ci in c_in_tiles → for co in chunk` 把本分片的全部权重槽载入 L1，行循环内游标按 `(ci, co)` 消费、每行恰好对齐（消费量 = `c_in_tiles*chunk`）。权重 MTE2 流量从「每 chunk 重预载、每核仅摊 ~4 行」降为每核 1 次。
- **零尾差**：`c_out_chunks * group_size` 恰好整除核数（对照旧行网格 132 单元/32 核 ~21% 尾差）；行数少于分片数的规格核利用率同时提升。
- 同分片的各核读相同 fmap 窗口，L2 命中更好。
- 游标语义：预载用 `.next()` 消费满一圈回到槽 0；主循环按**索引访问** `weight_l1_buffer[step*chunk + c_out_idx]`（线性游标在 K 切分的 `ks>0` 轮会错指 co>0 槽，索引访问消除该错位）。
- 尾 chunk 的 OOB 槽仍遵循「游标无条件推进、load/store 条件守卫」。
- `weight_resident_steps < c_in_tiles` 时只预载前 `res_steps` 个 step，其余权重按行组流式重载（§5.2）。

## 4. K_L0 解耦（l0_k）与 K 切分内循环

`BK*KH*KW` 保持为 GM→L1 的载入粒度（K_L1），L0 级按 `k_slices` 步切分：

```text
for cg in c_in_groups:                      # L1_K 分组
    load(fmap_l1, [b, cg*L1_K*BK, h_load, w_load])        # 一次 MTE2 载 L1_K 组
    for gi in L1_K:
        group_k_base = gi * K_L1_full
        for ks in k_slices:
            pos_k = group_k_base + ks * k_l0
            img2col(fmap_l0, fmap_l1, pos_m, pos_k)       # L0A [BM, k_l0]
            for co in chunk:
                w_l1 = weight_l1_buffer[step*chunk + co]  # 索引访问
                move(weight_l0, w_l1, offset=[ks*k_l0, 0])# L0B [k_l0, BN] K 条带
                step==0 && ks==0 ? matmul : matmul_acc    # l0c 累加
                最后 (step, ks) ? store                    # FixPipe 直出 NCHW
```

收益：BM 摆脱 LOAD3D 单指令 dst 限制（`BM*k_l0 ≤ 16384`，k3/BK16 的 BM 上限由 113 保持、BK32/64 可用大 BM）；`c_in_tiles` 减半（GM 载入次数减半、突发加倍）；绕开 BK>16 的设备 507015 崩溃。约束：`l0_k` 须整除 `BK*KH*KW` 且为 `16` 倍数（NZ/ZN 帧对齐）；L0B 双缓冲 `k_l0*BN*4 ≤ 64KiB`。

## 5. min-window（W 窗口 clamp 到输入行宽）

理想窗口 `W_win > W_in` 时（`BM*L1_M ≥ out_w` 的全行宽 tile 必然触发）：L1 加载 clamp 到整行输入（`W_win_eff = min(W_win, W_in)`，每个行组每 (b, o, c_in) 只载一次），右侧缺口 `short_win`（编译期常量）折入运行时 `pad_right = d_w_bot + short_win`，`wo_gen` 改用 `W_win_eff` 计算。全行宽 tile 的缺口取 `short_win = max(0, (out_w-1)*SW + DKW - W_win_eff - PW)`，使 img2col 恰好生成 `out_w` 列（`PW` 已由 `pad_left` 提供）；`W_win ≤ W_in` 时 `short_win = 0`，公式退化为原始推导，对其他规格无操作。

## 5.1 多行 L1 窗口（l1_h）与 M 展平

全行宽 tile 下，L1 fmap 窗口沿 H 覆盖 `win_rows = DKH + (L1_H-1)*SH` 行输入（即 `L1_H` 个输出行）：相邻输出行共享重叠的输入行，k3s1 时每个行组只载 `L1_H+2` 行而不是 `3*L1_H` 行。H 方向的 clamp / pad 推导与单行相同，只是把 `DKH` 换成 `win_rows`：窗口被顶部 clamp 时多生成的底部行无人读取；被底部 clamp 时 `pos_row = d_h_bot` 给出首输出行在生成行中的偏移。

img2col 生成的 M 空间是 `(ho_gen × out_w)` 行优先展平，行组的 `L1_H` 个输出行占据 `L1_H*out_w` 个连续位置，按 `BM` 切成 `n_blk` 块（`pos_m = pos_row*out_w + blk*BM`），块可以跨输出行边界；L0C→GM 的 NCHW 直出按展平的 (H, W) 落盘，起点为 `(o + blk*BM // out_w, blk*BM % out_w)`，有效行数 `mc = min(BM, m_len - blk*BM)`。块的个数固定为 `n_blk`（行组末尾不足 `L1_H` 行时尾块 `mc ≤ 0`，只推进游标不做计算），保证 l0c 游标每步恰好消费 `chunk*n_blk` 个槽。`L1_H=1` 时 M 空间就是单行的 `out_w` 个位置，与旧流程一致。

## 5.2 权重部分驻留与流式重载（weight_resident_steps）

BN=64 的权重集 `C_in·KH·KW·BN·2` 超过 L1（如 case_018 为 576KiB）时，`weight_resident_steps`（下称 `res_steps`）让前 `res_steps` 个 c_in step 的权重槽照常预载并全程驻留，其余 step 的权重按行组经 `db` 个尾随乒乓槽重新 GM→L1 载入：

```text
weight_slots = res_steps*chunk + db            # [驻留槽 res_steps*chunk][流式槽 db]，须 chunk=1
预载：for ci in res_steps → load(weight_l1[ci], weights, [(co_base)*BN, ci*BK, 0, 0])
每个 step：w_l1 = weight_l1[step < res_steps ? step : res_steps + (step-res_steps) % db]
          若 step+1 是流式 step：load(weight_l1[res_steps + (step+1-res_steps) % db], weights, [..., (step+1)*BK, ...])
```

流式重载必须**提前一个 step 发起**。950 的缓冲区令牌（`get_buf`/`rls_buf`，互斥语义）只保证同一槽位不被并发访问，不保证后续搬运排在在途 load 之后；若在使用该权重的 step 内才发起 load，首个流式 step 的 L1→L0B 搬运会读到尚未落地的数据（实测该 step 贡献缺失、精度失败）。提前一步后流式权重与双缓冲 fmap 具有同样的一个周期提前量。驻留槽数与流式槽一并受 L1 容量断言约束（`weight_l1_base + weight_l1_stride*(weight_slots-1) + weight_l1_size ≤ 512KiB`）；`res_steps` 越小预载越少，case_018 实测 `res_steps=3` 最优。

## 6. 运行时边界推导（每组 / 每输出块）

以 H 方向为例（W 方向对称，含 min-window 修正）：

```text
hs       = o*sh - ph                    # 窗口起始行，可为负
h_load   = clamp(hs, 0, h_clamp_max)    # 物理加载起点
d_h      = hs - h_load                  # <0 上溢出 / >0 下溢出 / =0 正常
pad_top  = max(-d_h, 0) + align_h
pad_bottom = max(d_h, 0)
pos_row  = (d_h_bot + align_h) // sh
# W 方向（min-window 版）
pad_right = d_w_bot + short_win
wo_gen    = (W_win_eff + pad_left + pad_right - DKW) // sw + 1
pos_m     = pos_row*wo_gen + pos_col    # (Ho, Wo) 行优先展平
```

四个 pad 作为运行时标量传入 `Img2ColConfig.padding=[top, bottom, left, right]`；`mc = min(BM, out_w - w0)`（全行宽 tile 下为展平后的 `min(BM, m_len - blk*BM)`）用 `pl.set_validshape` 收窄尾块。

## 7. 主循环流水（多核 + 双缓冲）

```text
core_id = get_block_idx(); num_cores = get_block_num()
chunk_idx = core_id // group_size; co_base = chunk_idx * chunk
预载：for ci in c_in_tiles → for co in chunk: load(weight_l1[slot], weights, [(co_base+co)*BN, ci*BK, 0, 0])
for g in pl.range(g_begin, g_end):                           # 私有行组区间
    b_idx, o = g // groups_per_b, (g % groups_per_b) * L1_H
    m_len = min(L1_H, Ho - o) * Wo                            # 本行组的展平 M 长度
    for w0 in pl.range(0, out_w, BM * L1_M):                 # W 超块（全行宽 tile 下为 1 次迭代）
        for cg in c_in_groups:
            load(fmap_l1, ...)                               # L1_K 组一次载入（覆盖 win_rows 行）
            [流式 step：提前一步 load 下一步的权重槽]            # 见 §5.2
            for gi → for ks → for blk in n_blk → for co in chunk:  # 见 §4、§5.1
                img2col / move(offset) / matmul(_acc) / store
```

全部 tile group `depth=2` 乒乓（`mutex_ids='auto'`）：step N+1 的 GM→L1 加载与 step N 的 img2col/matmul 重叠；行组循环内权重不再触 GM（L1→L0B 由 move 完成），fmap 窗口由 `L1_H/L1_M/L1_K/min-window` 复用压到每个行组每组一次。

## 8. 已知局限

用户可见的约束以 [README.md](README.md) 的约束表为准；框架级限制与调优过程知识（l1_m 联用、K 切分游标语义、M 跨行展平可行性等）不在交付文档中展开。
