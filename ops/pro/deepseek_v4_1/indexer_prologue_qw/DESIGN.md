# indexer_prologue_qw 设计说明

单文件 kernel（`op_kernel/indexer_prologue_qw.py`，1625 行）每次调用只启动 **一个**
`@pl.jit(auto_mutex=True)` MIX kernel；公开 wrapper 仅做校验、分配与一次启动，不含 host 计算。

> 本算子同时提供 JIT 直调、Torch 绑定与 ACLNN 交付三种入口，三者共用同一份调优 kernel：
> `K0=256`、`KW=256` 的 5 槽 `wqb` L1 环（`DeepWqb`）、`rows_q` 16 取整、
> `w_acc compact=0`；host 按 `n_tiles<=1` 选择 tiling key
> （`WqbL2Bypass|DeepWqb<<1`，即 0 或 3）。

## 计算阶段划分

kernel 内以 `with pl.section_cube()` / `with pl.section_vector()` 划分 CV 边界：

| 阶段 | 执行域 | 内容 |
|---|---|---|
| **Cube：Q 路径** | Cube | `qr @ wqb^T`，MXFP8（E4M3 字节 + 每 32 个 K 一个 E8M0）→ FP32 累加，L0 K 步 `K0=256`（`NK=5` 步，每步 8 个 scale 组；`wqb` L1 窗口 `KW=256`） |
| **Cube：W 路径** | Cube | `x @ ww^T`，BF16，K=`dim=5120`（`WK0=128`，`NWK=40` 步）→ FP32 累加 |
| **CV 握手** | Cube↔Vector | 累加器经 L0C → UB 交接，向量阶段接手做收尾 |
| **Vector 收尾** | Vector | 只对末尾 `Dr=64` 列做 interleave RoPE（相邻 `(2i, 2i+1)` 通道成对；`pair_idx=lane^1` 取伙伴，`group_idx=(lane+VL/2)&(VL-1)` 做 amax 高低半交换）→ 每 32 列一组求 `amax`/E8M0 → E2M1 打包（偶列低 4 bit）→ 写回 GM
|
| **Vector：W 归约** | Vector | 仅 split-K 且 `n_tiles ≤ 12` 时：在 grid barrier 之后对各 K 分片做确定性求和 |

数据流：`GM → L1 → L0A/L0B → L0C → UB → GM`。Q 在 UB 内完成 RoPE 与 MXFP4 打包后写回 GM；
W 要么直接写结果，要么先把分片写入 workspace 待归约。

## 核间切分策略

- **T 维切块**：沿 `T` 轴按 `BASE_M=128` 行切成 `n_tiles = ceil(T/128)` 个 tile。
- **split-T（`n_tiles ≥ SPLIT_T_TILES=32`）**：一个核独占一个 `T` tile 的**全部 32 个 head**，
  即该核负责 `[128, 4096]` 的 Q 输出 tile；W 路径的 K 归约（`NWK=40` 片）**交错进 Q head 循环**
  完成，避免额外的 kernel/归约阶段。
- **split-K（否则）**：head 轴切成 `HB_K=16` 个 **2-head block**（`HPB_K=2`），提高并行度；
  当 `n_tiles ≤ SPLIT_W_TILES=12` 时，W 的 K 轴也按同一 head block 划分（`WSW=320` 的 L1 K 窗口），
  各 block 把 K 分片写入 workspace，向量单元在 **grid barrier 之后求和**（确定性，非原子加）。
- **启动几何**：按 `_cube_cores()` 选择（32 Cube / 少数核布局）。
- **Vector 核内分工**：一个 Cube 配 2 个 Vector，`ROWS_VEC=64`——即 128 行的 tile 按 **AIV 半边**
  分工；尾块时按有效行夹紧 store。

## 核内切分策略

### 基本块选择

| 常量 | 值 | 含义 |
|---|---|---|
| `BASE_M` | 128 | `T` 轴 tile 高度（GEMM M） |
| `K0` / `NK` | 256 / 5 | Q 路径 L0 K 步与步数（`q_lora=1280`） |
| `KW` / `NWIN` / `STEP_K` | 256 / 5 / 1 | `wqb` L1 K 窗口宽度 / 每 head 窗口数 / 每窗口 L0 步数 |
| `SK0` / `SQ_ALL` | 8 / 40 | 每个 Q L0 步的 scale 组数 / 整行 scale 组数（`MX_GROUP=32`） |
| `WK0` / `NWK` | 128 / 40 | W 路径 L0 K 步与步数（`dim=5120`） |
| `WSW` / `WSUB` | 320 / 80 | split-K W 的 L1 K 切片窗口 / L0 子块（受 64 KB L0A 预算约束） |
| `ROWS_RED` | 2 | split-K W 归约的带宽高度（每次归约行数） |
| `VL` / `MX_GROUP` / `GROUPS` | 64 / 32 / 4 | 每寄存器 fp32 lane 数 / MX 组宽 / 每行组数 |
| `ENC_REGS` / `AMAX_LEN` | 4 / 256 | 每 AIV 半边的量化寄存器数 / `amax` 缓冲长度 |
| `LUT_LEN` / `LUT_REGS` / `LUT_SHIFT` | 1088 / 17 / 20 | 片内 E2M1 桶表长度 / 寄存器数 / 索引位移 |

选择依据：Q 路径的 `K0=256` 使每个 L0 步覆盖 8 个 MX scale 组（`SK0=8`），scale 平面与
数据平面按 `addr(scale) = addr(data) >> 4` 对齐；`KW=256` 让 5 个窗口正好覆盖 `q_lora=1280`，
使 `n_tiles==1` 时可按 head 批量前置全部 5 条 TLOAD。W 路径按 `WK0=128` 切成 40 片，使 split-T
与 split-K 两种调度共享同一 K 步长。`WSW=320` / `WSUB=80` 由 L1 切片与 64 KB L0A 预算反推。

### 核内 Buffer 划分

- **L1**：Q/W 两条路径各自的 A/B 操作数 tile（`wqb`/`ww` 以 FRACTAL_NZ 行连续搬入）+ block scale
  平面（`SQ_ALL=40` 组）；split-K 下另有 `WSW=320` 宽的 W K 切片窗口。`wqb` 环有两种编译期形态：
  `DeepWqb=1` 为 5 槽（`0x28000/0x30000/0x38000/0x40000/0x48000`，每槽 32 KB）并把 `x/ww/wwk/xk`
  整体后移；`DeepWqb=0` 为 3 槽 + dist=2 交错。两套地址图都落在 512 KB L1 内（510 KB 上限）。
- **L0A/L0B**：按 L0 步长切环（Q 路径 `K0=256`、W 路径 `WK0=128`，子块 `WSUB=80`）；
  Q 每槽 32 KB，slot 1 与 W 路径的 `l0a_w/l0b_w` 别名（split-T 用 mutual token 18/19，split-K
  用 `l0a_q_ns/l0b_q_ns` 免锁句柄 + 显式 MTE1↔M flag 6/7）；`set_validshape` 把 L1 载入夹到
  有效行，避免尾块越界读。
- **L0C**：两条路径各自的 FP32 累加器——Q 为 `[BASE_M, D]`（保持**全物理窗口**，不做运行期收缩，
  以免 L0C mis-layout），W 为 `[BASE_M, N=32]` 且显式 `compact=0`（满物理 extent，尾块时 N 的
  两个 16 列分形都要落盘）。
- **UB**：向量收尾工作集——RoPE 的 `Dr=64`（相邻通道成对）在寄存器内完成，`pair_idx` 与
  `group_idx` 分开；量化侧每 AIV 半边 `ROWS_VEC=64` 行 × `GROUPS=4` 组，占 `ENC_REGS=4` 个
  寄存器，`amax` 用 `AMAX_LEN=256` 缓冲；`LUT_LEN=1088` 的 E2M1 桶表占 `LUT_REGS=17` 个寄存器，
  由 `ipqw_build_lut_vf` 在片内生成。尾块的有效 M 为
  `rows_q = max(ceil16(rows_full), min(32, n_tiles*16))`（两处同步）。
- **GM workspace**：仅 split-K 的 W K 分片需要，由 wrapper 一次性分配、随 kernel 生命周期复用。

## 接口选择

- **对外 API**：ACLNN `aclnnIndexerPrologueQwGetWorkspaceSize` / `aclnnIndexerPrologueQw`
  （8 个输入、3 个输出、`softmax_scale` 标量）；正式 Torch 入口
  `pypto_gym.indexer_prologue_qw` / `torch.ops.pypto_gym.indexer_prologue_qw`；开发期 JIT 入口
  `indexer_prologue_qw(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, softmax_scale=...)`
  保留。
- **kernel 入口**：唯一 `indexer_prologue_qw_kernel`，`T` 与地址运行期传入；冻结几何以模块常量
  表达（`DIM/QLORA/N_HEADS/D/DR/BASE_M/…`），编译产物不随 `T` 变化。交付形参为
  `Ptr + workspace + Tiling`，顺序与 `op_host/indexer_prologue_qw_def.cpp` 一致。
- **数据类型选择**：Q 路径输入与权重为 FP8E4M3FN（也接受 uint8 视图），块 scale 为 E8M0 成对
  布局（`[..., 20, 2]`）；W 路径输入/权重为 BF16、输出 FP32（缩放由 kernel 乘入）；Q 输出为打包
  E2M1（uint8）+ E8M0（uint8），避免 host 侧再做打包。
- **片内生成量化表**：不接收任何 host 私有输入，`ipqw_build_lut_vf` 按 `LUT_SHIFT=20` 构造
  幅值桶表，使收尾可用截断索引得到精确最近邻（含 `.5` 处远离零）。
- **JIT 入口边界**：只做 `_validate_metadata`（shape/dtype/格式）、`torch.empty` 分配
  （`q`/`descale_q`/`w`/workspace）、按 `_cube_cores()` 启动一次 kernel；host 调用链无循环、
  无计算、无 reshape。
- **ACLNN 入口边界**：host tiling 只做参数/形状校验与 workspace 计算；测试桥只构造 aclTensor、
  调用 `aclnnIndexerPrologueQwGetWorkspaceSize` / `aclnnIndexerPrologueQw`，不做 host 计算。
- **Torch 绑定边界**：`torch_extension/` 中的 C++ 绑定只做契约校验、`torch.empty` 分配与
  一次 ACLNN 下发；`qr`/`wqb` 接受 E4M3FN 或 UINT8、`descale_*` 接受 E8M0 或 UINT8，
  host 侧用零拷贝视图统一到 FP8 typed 配置；`descale_q` 分配后显式置为 ND，匹配 ACLNN
  support list。Python 前端额外校验 `softmax_scale` 为有限标量。`Meta` 实现由 `qr` 的符号
  维推导三个输出形状。

## ACLNN 交付 ABI

- kernel 形参：8 个输入 `pl.Ptr`、3 个输出 `pl.Ptr`、1 个 workspace `pl.Ptr`、1 个 Tiling
  结构体；`wqb`/`ww` 仍以静态 `pl.Tensor[..., pl.NZ]` 传入，动态 `T` 的张量在 kernel 内用
  `pl.make_tensor` 建视图。
- `IndexerPrologueQwTiling { t: int, softmax_scale: float }`，布局由
  `cmake/scripts/tiling_layout_check.py` 校验；tiling key 为两位 `QwKey`：
  `WqbL2Bypass`(bit0) | `DeepWqb`(bit1)，host 在 `n_tiles<=1` 时置 3，否则置 0。
- host tiling 校验 `T∈[1,262144]`、`x.rows>=T`、固定几何、Q/W 权重与 scale 形状；
  `blockDim = min(AIC, AIV/2)`。
- workspace 只服务 split-K W 归约：`ceil(T/128) <= 12` 时为 `16*T*N_HEADS*4` 字节，否则
  `N_HEADS*4` 字节。
- dtype A/B：OpDef 同时接受 `qr`/`wqb` 的 FP8E4M3FN/UINT8 与 `descale_*` 的 FP8E8M0/UINT8；
  kernel 以字节视图读入，数值路径不变。

## 测试设计

- golden 与比较器在 JIT/ACLNN/Torch 三种模式下共用（interleave RoPE），
  同一套用例通过 `--mode jit` / `--mode aclnn` / `--mode torch` 选择入口；Torch 模式另加
  两个正式入口逐位一致、`softmax_scale` 拒绝与 `Meta` 形状推断专项。
- 精度矩阵覆盖 21 个 SPEC P0 `T`（`T=1` … `262144`，含尾块），CPU golden 按行分块逐位比较；
  另含 `T=512/1024`、默认 scale、extra x rows、dtype B 和 5 个非法输入（含非 NZ `wqb`）。
- 尾块专项：`T=33/36/129/144/272/288` 在 aclnn 模式重复执行并逐次比 golden，用于锁定短尾
  场景的稳定性（`rows_q` 下限与 `w_acc compact=0` 共同保证）。

## 流水设计

- **CV 握手**：Cube 阶段把累加器经 L0C→UB 交给向量阶段，向量收尾（RoPE/量化/打包）与下一 tile 的
  GEMM 推进重叠，而不是阶段串行。
- **split-T 的 K 归约内联**：W 路径的 40 片 K 归约交错进 Q head 循环，靠同一核内的 L0 环与
  累加器交替推进，省掉独立归约阶段与额外同步。
- **split-K 的确定性归约**：K 分片写 workspace，grid barrier 之后由向量单元求和（非原子），
  避免浮点原子加的次序不确定。
- **尾块流水**：Q 累加器保持全物理窗口、L1 载入 `set_validshape` 夹有效行、store 端按 AIV 半边
  夹紧；W 累加器按运行期有效 `M` 裁剪 store——尾块因此不需要 host 侧补齐或额外 kernel。
- **量化收尾的查表化**：E2M1 收尾以一次查表（截断索引）替代 7 次中点比较，缩短向量关键路径。
- **单 launch、图友好**：一次 kernel 启动、静态分配、无 host 侧计算，因此可以直接放进 NPU-graph
  重放（`RESULTS.md` 的冻结计时口径即基于此）。
