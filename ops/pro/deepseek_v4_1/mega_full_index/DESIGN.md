# mega_full_index 设计说明

## 1 计算阶段划分

单个 `@pl.jit(arch="3510", auto_mutex=True, tiling_key=MegaKey)` MIX kernel，`blocks = min(cube_core_num, vector_core_num // 2)` 启动。
核内按阶段串行并复用同一片上内存，通过显式 MIX 全局同步衔接。

| 阶段 | 执行单元 | 工作 |
|---|---|---|
| QW | Cube + Vector | MXFP8 Q 投影 `qr @ wqb^T`、BF16 W 投影 `x @ ww^T * 1/64`、尾部 RoPE、MXFP4 量化 |
| K | Cube + Vector | K 投影 `latent @ wk^T`、RMSNorm、尾部 RoPE、MXFP4 量化、按 `cache_index` 写 cache（mode1 combined / mode0 分离） |
| Unpack | Vector (mode1) | 将 combined cache `[P,16,544]` 解包为逻辑/物理页分离视图（QLI 输入） |
| QLI | Cube + Vector | MXFP4 QK、逐 head 两段 BF16 舍入归约、mask、TopK 排序输出、候选块归约/选择 |

准备阶段按输入形状生成静态任务计划 `plan`。每次启动后，AI Core 直接读取
`seqused_q` 和 `seqused_k`，据此计算因果可见范围，在同一个 MIX kernel 内完成打分和筛选。

## 2 核间切分策略

- **K postprocess 直接按 AIV 行分配**。`row = aiv, aiv+num_aiv, ...` 取代原先所有 AIV 遍历全部行的
  标量扫描，并把重复目标 slot 的“输入顺序最后一行生效”改为跳过所有非最后出现的行（并行写入互不冲突，
  结果与顺序语义逐字节一致）。
- **key 分片自适应**。host 按 `workers // (B × ceil(S/8))` 选择 `split`（上限 32），
  使 32 个 worker 均匀承担 2 个 128-key tile/核，避免 6+2 行分组的负载不均。

## 3 核内切分策略

### 3.1 基本块

- **8-row query group**。generic QLI 路径由 6 行/组改为 8 行/组（`GENERIC_MQ=8, MM=256, HALF=128`），
  对 S=8 目标场景把 query group 数从 2 降为 1，QLI tile 数减半。

mode1 Cache 解包以每页 16 组数据为单位，分别搬运 512 字节量化数据和 32 字节 scale。

### 3.2 缓冲区

空序列输出初始化按固定 TopK=512、候选容量=2048 分配 2048 项缓冲区。
在最大 `SELECT_WIDTH=16384` 时，最后一个 UB 缓冲区的末端为 215456 字节（210.40625 KiB）。
当前 PyPTO 3510 MIX+SIMT 的用户 UB 预算上限为 216 KiB：256 KiB 物理容量扣除 8 KiB 保留区和至少 32 KiB SIMT Data Cache。
因此应与 216 KiB 用户预算比较，不能仅用物理容量判断安全。

- phase 内各自使用已有优化布局的显式 L1/L0/UB 地址；阶段间通过 `section_cube`/`section_vector`
  与 MIX barrier 隔离，允许地址和 mutex 复用。
- K cache/scale 视图使用静态大形状扁平张量 + 运行期 byte offset，规避 SIMT 静态形状要求并支持 padding。
- `qli_ws` 为长 KV 预留 BF16 分数、候选块最大值和分片直方图空间。AI Core 在
  该工作区完成 Top-512、Top-2048 候选块选择和索引偏移处理。

- **页面 stride 支持**。K cache/scale 以扁平 1D 静态视图写入，page stride 通过运行期标量参与
  byte offset 计算；unpack 使用 3D strided 视图，支持 `k_cache` 页间 padding。

### 3.3 寄存器归约

- **K 量化中点舍入修正为 nearest-even**。E2M1 阈值 `0.75/1.75/3.5` 由 `<=` 改为 `<`，
  与 CANNBotDSL 中点取偶数编码一致（修复前有 3 个字节边界偏差）。
- **QLI head 归约两段 BF16 舍入**。`vf.mul` 后 `vf.add` 复现 `BF16(score + BF16(relu(dot)*BF16(w)))`，
  与 CANNBotDSL 分数逐元素一致（单条 `vmula` 少一次乘积舍入，数值会偏移约 0.5%）。

- **位置升序 TopK**。短 KV 用 UB 位图扫描按位置输出。长 KV 分别归并高字节和低字节直方图，
  用每个分片的阈值计数计算输出偏移。阈值同分时优先选较小位置，并在 AI Core 上按位置写出。
- **候选块最新可见块强制 `+inf`**。`partial = (visible-1)//8`（visible>0），
  与 CANNBotDSL 候选参考一致，避免满 8 对齐时最新块落选。

## 4 接口与参数检查

- `MegaKey` 有三个编译期字段。`STORAGE_MODE` 选择缓存格式，`SELECT_WIDTH` 取能够覆盖
  短 KV 容量的最小档位（长 KV 为 0），`RETURN_VALUES` 控制是否写出分数。
- 公开 wrapper 使用 `FullIndexInputs` / `FullIndexOptions` 分组相关参数，保持原有调用接口。
- kernel 接收一个标准 list-tensor 描述符、四个带类型的权重张量和一个 `MegaTiling` 缓冲区，
  共六个参数。准备阶段组装描述符与 tiling，并由准备对象持有相关张量；普通 `run()` 仍经过 JIT 参数转换与提交。
- `B/S/T`、页数和 cache stride 通过 tiling 缓冲区传入。短 KV 和长 KV 都支持
  `torch.npu.graph` 捕获与回放。
- 单个 kernel 内联四个 phase 的 Python 源码（`mega_qw.py` / `mega_k.py` / `mega_aux.py` / `mega_qli.py`），
  及其按评分、选择和向量原语拆分的辅助模块，在 trace 阶段展开为一份 device 代码，
  避免多 kernel 启动与中间 GM 往返（除显式 workspace 外）。
- 共享 Tile 工厂保留各处原有的 shape、dtype、物理地址、布局和 mutex；具名阶段记录只参与 trace，
  不引入主机端 TopK、AICPU 调度或额外 NPU kernel。

输入形状、布局、有效长度张量和页表要求见 [README.md](README.md)。QLI 在 AI Core 内读取有效长度，准备阶段根据物理形状建立任务计划。

## 5 同步与缓存写入

QW 与 K 阶段无数据依赖，K 内部使用 MIX 屏障。K→Unpack、Unpack→QLI 和 MIX 收尾
分别执行必要同步。

K 写入前检查 `cache_index`，同一 slot 由输入顺序最后一行写入，-1 跳过。
K 写回后执行 MIX 同步，mode1 解包结束后再次同步，QLI 随后读取更新后的 Cache。
