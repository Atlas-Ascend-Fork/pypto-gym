# mega_reindex 结果说明

## 用例

通过 [公开入口 `mega_reindex`](op_kernel/mega_reindex.py) 验证单层计算，另用连续四次调用验证跨层复用。精度测试、参考计算和索引比较分别见 [test_mega_reindex.py](tests/test_mega_reindex.py)、[gen_golden.py](tests/assets/gen_golden.py) 和 [mega_reindex_precision.py](tests/assets/mega_reindex_precision.py)。

验证环境为 Ascend 950PR、CANN 9.3.0、Python 3.10、PyPTO-Pro（`pypto` 0.3.0）、PyTorch 2.8.0+cpu 和 torch_npu 2.8.0.post4。

加载 CANN 环境并安装上述依赖及 pytest 后，在算子目录执行以下命令。测试使用当前 NPU，流配额测试需要支持 32 个 AIC 和 64 个 AIV。

```bash
python tests/test_mega_reindex.py
python -m pytest -v tests/test_mega_reindex.py
```

基础配置为 `B=1, S=8, KV=8192, topk=512`，其中 `KV` 为每个请求的逻辑容量。各用例均使用 BF16 激活和头投影权重、MXFP8 投影权重、MXFP4 键、E8M0 scale、FP32 旋转参数和 INT32 索引。每个候选块含 8 个 token，`mask_mode=3`，`cmp_ratio=1`。

`front_inputs` 使用种子 2026 生成 8 行激活，多行输入按行号模 8 取样。两次投影每个输出通道保留系数 1 和 −0.5，部分 scale 取 126 或 128，其余取 127。RoPE 交替使用恒等和直角旋转。`make_keys` 用种子 2027 生成打包的键字节和取值为 126 至 128 的 scale。下表未列出的形状沿用基础配置。

| 测试 ID | 输入及覆盖范围 | 结果 |
| --- | --- | --- |
| `test_public_indices` | TND，每行候选块数依次为 1024、0、1024。复用前后端工作区，检查索引别名和前端写入边界 | 通过 |
| `test_tnd_smoke` | 基础 TND 和 `B=256, S=2, KV=512`。覆盖 UINT8 和原生 E8M0 scale、流配额与 NPU Graph | 通过 |
| `test_paged_layouts` | PA16、64、128、1024，页表种子为 `900+page_size`。页间插入一条记录，有效 Q/K 长度为 6/8189，含逆序、稀疏、空候选和无效行 | 通过 |
| `test_paged_batch` | PA128，`B=2, S=6`，页表种子 2026。两请求的有效 Q 长度为 6、4，K 长度为 8192、8001，覆盖流配额与 NPU Graph | 通过 |
| `test_long_pa` | 检查容量 8192、11999、16384、1048576、1048704 的工作区。后两种容量执行 PA128，逐行候选数为 128、128、64、64、0、1、80、80，含乱序和最后一个逻辑块 | 通过 |
| `test_paged_score_tail` | `B=2, S=2, topk=64`，PA128 的 `KV=8320` 和 PA64 的 `KV=8256`。按行循环移位候选块，首个请求的有效 K 缩短 3 个 token | 通过 |
| `test_cross_layer_pa_cache` | PA128，`B=16, S=6, KV=32768, topk=64`。从 80 个候选块开始，完整命中后替换 16 个，检查其余 64 个的复用和版本更新 | 通过 |
| `test_independent_cache_invalidation` | PA128，`B=16, S=6, KV=32768`。种子 781，每行独立抽取 2048 块。复用后原地修改页表，核对结果重建 | 通过 |
| `test_single_launch` | 基础 TND，使用 torch_npu profiler 核对一次调用只产生一个算子任务，再核对输出 | 通过 |

流配额测试依次使用 2、8、28、32 个 MIX block，在 28 个 MIX block 下捕获并重放 NPU Graph。表中 9 项均为功能和精度测试，未对它们逐项采集稳定耗时。下文的计时用例另行构造。

## 精度标准

参考计算独立使用 CPU PyTorch。`golden_front` 按 [功能说明](README.md#功能说明) 的分组、舍入和旋转顺序构造查询和头权重。`golden_tail` 先按逻辑位置排列候选，再按头号顺序以 BF16 累加。对可见位置按分数稳定降序选取前 `topk` 个，再将逻辑位置升序排列。无效查询及未填满的输出位置写 `-1`。

- 索引必须满足 `torch.equal(actual.cpu(), expected)`，同时检查 INT32 类型、形状、stride、返回对象和工作区索引的存储地址。
- 对查询、scale、分数、块掩码、可见长度和用例指定的前端中间量，逐元素执行 `torch.testing.assert_close(..., rtol=0, atol=0)`。有限值要求绝对误差为 0，负无穷的符号和位置须一致，NaN 不视为相等。
- 长 PA 检查有效块映射及无效尾部的 INT32 最大值。非对齐分数区检查补齐位置的负无穷。前端另检查 `w_raw` 末尾 512 个哨兵未被覆盖。

pytest 结果为 **9/9 通过**，无跳过。直接运行相同 9 个测试退出码为 0。指定比较项均未出现不匹配。

另用公开入口在 28 和 32 核下逐层核对四组不同激活和权重。连续共享、独立离散、乱序、混合共享、短候选、空候选、部分复用和完整复用共 8 组均通过。相邻查询重叠用例还核对了候选、页表、源 K 及版本变化后的重建和再次复用。双向切核检查覆盖两份分核计划、1072 个面板的完整覆盖及复用前后的快照字节。全同分时选中最小的 512 个可见逻辑位置。这些是补充验证，不计入 9 个 pytest 用例。

## 性能结果

测量对象为 `mega_reindex` 启动的 `mega_reindex_kernel`。每层一条 MIX 任务，计时包含输入量化、投影、RMSNorm、RoPE、查询打包、候选处理、点积、打分、稳定 TopK 和写回。首次调用还包含并集构造、离散读取和快照生成。计时不含输入生成、权重格式预处理、首次编译、工作区分配、主机调度或 L2 驱逐。

| 用例 ID | 候选分布 | L2 处理 | 每种核数的有效链数 |
| --- | --- | --- | ---: |
| `T96` | 请求内相邻查询按 `overlap=0.8` 生成 | 每条四层链开始前驱逐 | 1200 |
| `T96-LayerCold` | 同 `T96` | 每层调用前驱逐 | 40 |
| `T96-Independent` | 每行独立无放回抽取候选，排序后使用 | 每条四层链开始前驱逐 | 40 |

三种用例均为 `B=16, S=6, T=96`，每个请求的有效键长度为 131072。PA128 页表每行 8192 项，逻辑容量为 1048576，仅前 1024 项有效。物理页池有 74235 页，每页 16 条记录，物理页间距 8704 B。每行有 2048 个候选块，每块 8 个 token，`topk=512`。数据类型和标量属性同正式测试。

主测用种子 1312 生成激活、权重、键和页表。候选使用独立的种子 131072。请求首行从可见块中无放回抽取 2048 块，此后每行保留前一行的 1638 块，再从可见范围随机补齐。补入项可能包含前一行未保留的块，80 对相邻查询实测平均重合率为 80.546%。这个比例只描述请求内相邻查询。四次调用共享全部候选和源 K，逐层使用各自的激活和投影权重。

**采集方法。** 固定输入、流和工作区，每个周期按 28、32、32、28 个 AIC 的顺序执行四组，AIV 配额为 AIC 的两倍。每组运行 25 条链，前 5 条预热，后 20 条计时。每条链改变 `pa_cache_revision`，L24 执行 FIRST，L28、L32、L36 执行 REUSE。驱逐操作对 128 MiB 的 FP32 缓冲区做一次原地加法。主测共 3 批，每批 10 个周期。两个补充用例各采集一个周期。

<details>
<summary>复现 T96 主测的输入和执行顺序</summary>

在算子目录将以下代码保存为 `bench_t96.py`。示例使用当前设备和当前流，要求可设置两种核数配额。每次执行采集 10 个周期。重复采集时使用独立的输出目录。

```python
import random

import torch
import torch_npu
from op_kernel import mega_reindex as api


ROWS, CAPACITY, TOPK = 96, 1048576, 512
LAYERS = 4


def overlapping_candidates():
    # Draws may include blocks that were not retained.
    rng = random.Random(131072)
    previous = []
    result = []
    for row in range(ROWS):
        offset = row % 6
        visible = 131072 - 6 + 1 + offset
        block_end = (visible + 7) // 8
        if offset == 0:
            blocks = rng.sample(range(block_end), 2048)
        else:
            previous = [block for block in previous if block < block_end]
            retained = rng.sample(previous, min(round(2048 * 0.8), len(previous)))
            retained_set = set(retained)
            replacements = set()
            while len(retained) + len(replacements) < 2048:
                block = rng.randrange(block_end)
                if block not in retained_set:
                    replacements.add(block)
            blocks = retained + list(replacements)
        previous = sorted(blocks)
        result.append(previous)
    return torch.tensor(result, dtype=torch.int32).unsqueeze(1)


def make_inputs():
    torch.manual_seed(1312)
    angle = torch.rand((ROWS, 32)) * 6.28
    rope = torch.stack((angle.cos(), angle.sin()), dim=-1).npu()
    x = [torch.randn((ROWS, 5120), dtype=torch.bfloat16).npu() for _ in range(LAYERS)]
    prefix = []
    for item in x:
        weights = [
            (torch.randn(1280, 5120) * 0.02).to(torch.float8_e4m3fn).npu(),
            torch.full((1280, 80, 2), 127, dtype=torch.uint8, device="npu"),
            (torch.randn(4096, 1280) * 0.02).to(torch.float8_e4m3fn).npu(),
            torch.full((4096, 20, 2), 127, dtype=torch.uint8, device="npu"),
            (torch.randn(32, 5120) * 0.02).to(torch.bfloat16).npu(),
            (torch.rand(1280) * 0.3 + 0.85).to(torch.bfloat16).npu(),
        ]
        wa, sa = api.prepare_wqa_nz(*weights[:2])
        wb, sb = api.prepare_wqb_nz(*weights[2:4])
        ww = api.prepare_weight_nz(weights[4])
        prefix.append((item, wa, sa, ww, weights[5], wb, sb, rope))
    packed = torch.empty((74235, 16, 544), dtype=torch.uint8, device="npu")
    for page in range(0, 74235, 2048):
        count = min(2048, 74235 - page)
        payload = torch.randint(256, (count, 16, 512), dtype=torch.uint8)
        scales = torch.randint(124, 129, (count, 16, 32), dtype=torch.uint8)
        packed[page:page+count].copy_(torch.cat((payload, scales), dim=-1))
    table = torch.full((16, 8192), -1, dtype=torch.int32)
    table[:, :1024] = torch.randperm(74235)[:16384].view(16, 1024)
    inputs = dict(
        k=packed, block_table=table.npu(), layout_k="PA_BBND",
        candidate_block_indices=overlapping_candidates().npu(),
        candidate_block_length=torch.full((ROWS, 1), 2048, dtype=torch.int32).npu(),
        cu_seqlens_q=torch.arange(0, ROWS + 1, 6, dtype=torch.int32).npu(),
        seqused_q=torch.full((16,), 6, dtype=torch.int32).npu(),
        seqused_k=torch.full((16,), 131072, dtype=torch.int32).npu(),
        topk=TOPK,
    )
    return prefix, inputs


torch.set_num_threads(4)
stream = torch.npu.current_stream()
layers, inputs = make_inputs()
device = layers[0][0].device
front = api.FrontWorkspace(ROWS, device)
tail = api.MegaReindexTailWorkspace(ROWS, CAPACITY, device, topk=TOPK)
scrub = torch.zeros(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
for cycle in range(10):
    for cores in (28, 32, 32, 28):
        torch.npu.synchronize()
        torch.npu.set_stream_limit(stream, cube_num=cores, vector_num=2 * cores)
        limits = torch.npu.get_stream_limit(stream)
        assert limits["cube_core_num"] == cores
        assert limits["vector_core_num"] == 2 * cores
        for revision in range(25):
            scrub.add_(1.0)
            for args in layers:
                out = api.mega_reindex(
                    *args, **inputs, front_workspace=front,
                    tail_workspace=tail, pa_cache_revision=revision,
                )
                assert out is tail.indices
            torch.npu.synchronize()
        print(cycle, cores, flush=True)
```

```bash
msprof --aic-metrics=PipeUtilization --application="python -u bench_t96.py" --output=profile
```

</details>

从 msprof 输出目录中的 `op_summary_*.csv` 提取 `Op Name=mega_reindex_kernel` 且 `Task Type=MIX_AIC` 的记录。按任务开始时间排列，核对 `Block Num` 和 `Mix Block Num` 分别为 28/56 或 32/64。每组应有 100 条记录，去掉前 20 条后，依次每 4 条还原为一条链。对每条链计算 `(L24 + L28 + L32 + L36) / 4`，然后对各层和该平均值分别统计。性能表中的耗时来自 `Task Duration(us)`，单位均为 µs。

### 绝对性能结果

**T96 主测。** 每种核数合并 60 组共 1200 条有效链。表中给出中位数和方括号内的 P10、P90。分位数在排好序的样本中按 `(n-1)×p` 线性插值，保留全部有效样本。

| 配额 | L24 FIRST | L28 REUSE | L32 REUSE | L36 REUSE | 四层均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 28 AIC / 56 AIV | 161.808 [157.469, 164.680] | 80.740 [79.545, 81.966] | 78.755 [77.944, 79.833] | 78.653 [77.721, 79.797] | **99.994** [98.807, 100.896] |
| 32 AIC / 64 AIV | 155.231 [148.658, 158.767] | 79.155 [76.711, 81.393] | 75.492 [74.051, 77.164] | 75.398 [74.027, 76.858] | **96.330** [93.860, 98.009] |

每组分别取 20 条链的中位数，120 组均满足 FIRST ≤ 170 µs、三次 REUSE 各 ≤ 85 µs、四层均值 ≤ 106.25 µs。28 核有 6 条单链的四层均值超过 106.25 µs，最高为 293.363 µs。32 核最高为 99.210 µs。组中位数不能作为单次调用的耗时上限。

将每个交错周期内相同配额的两组样本合并比较，30 个周期中有 28 个周期的 32 核五项耗时均不高于 28 核。另外两个周期只有 L28 分别高出 0.124 µs 和 0.096 µs。

**补充用例。** 每行给出 40 条有效链的中位数，四层均值附 P10、P90。下表独立统计，未并入主测。

| 用例 ID | AIC / AIV | L24 FIRST | L28 REUSE | L32 REUSE | L36 REUSE | 四层均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `T96-LayerCold` | 28 / 56 | 163.922 | 85.790 | 86.582 | 86.964 | 105.946 [105.200, 106.491] |
| `T96-LayerCold` | 32 / 64 | 159.489 | 83.834 | 84.336 | 84.370 | 102.990 [102.316, 103.761] |
| `T96-Independent` | 28 / 56 | 284.154 | 95.674 | 90.074 | 90.427 | 140.101 [139.558, 140.907] |
| `T96-Independent` | 32 / 64 | 277.919 | 97.103 | 92.299 | 92.518 | 139.920 [139.289, 140.513] |

逐层驱逐时，28 核三次 REUSE 的中位数均超过 85 µs。独立候选在同一请求内共享较少，未满足六查询并集布局条件，使用通用布局。两组结果表明，比较性能时须同时固定候选分布和缓存处理方式。

**示例复跑。** 独立执行上面的 T96 示例，共采集 4000 条 MIX 任务，扣除预热后每种配额各 400 条链。28 核的四层均值中位数为 99.607 µs，32 核为 96.134 µs。此次运行用于核对文档示例，未并入主测。

### 理论评估对比

以下按 T96 主测的实际候选统计字节数，使用十进制 MB。各模型计量的传输位置不同，不能相加作为总访存量。

**键和 scale 的有效载荷。** 每条记录包含 8 个键，每个键有 128 个 FP4 元素和 4 个 E8M0 scale，一条记录占 `8×(128/2+4)=544 B`。逐行独立读取需要 `96×2048=196608` 条记录，合计 106.955 MB。按请求去重后，16 个请求共有 62945 条唯一记录，有效载荷为 34.242 MB。各桶按 64 条记录补齐后共 1072 个面板，连续快照的 K 与 scale 载荷为 `1072×64×544=37322752 B`，约 37.323 MB。这里未计入元数据、查询、写回或缓存行重复访问。

**点积结果的片上传输。** 每份 32 头结果含 512 个键的 BF16 点积，两个 AIV 共接收 `32×512×2=32768 B`。主测有 444 个跨组面板、319 个半组面板和 309 个私有面板。按[分桶与配对方式](DESIGN.md#核间切分策略)，每层传输 `(444×6+319×3+309)×32768=128778240 B`。若单行也传满 64 头，则为 `(444×6+319×4+309×2)×32768=149356544 B`。按有效形状计，片上传输量减少 13.78%。该比例只描述 Cube 到 AIV 的载荷，不能直接换算为整层耗时降幅。

**流水线计数。** 下表取主测中具有完整计数器的同一批次，每种核数各 400 条链。数值是 msprof `PipeUtilization` 各流水线忙时的中位数，单位为 µs。未采到有效计数的批次只用于任务时长统计。

| AIC / AIV | 层 | AIC MTE2 | AIC MAC | AIC FixPipe | AIV MTE3 | AIV Vector |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 28 / 56 | L24 | 38.043 | 21.130 | 32.347 | 29.210 | 44.887 |
| 28 / 56 | L32 | 41.871 | 23.463 | 32.673 | 17.591 | 25.973 |
| 32 / 64 | L24 | 35.521 | 18.562 | 28.007 | 25.208 | 41.458 |
| 32 / 64 | L32 | 38.374 | 20.537 | 28.631 | 14.906 | 23.307 |

L24 需要检查候选、建立并集和写快照，AIV Vector 与 MTE3 忙时都高于 L32。L32 的 AIC MTE2 忙时仍高于 MAC 忙时，与逐层驱逐后 REUSE 耗时上升的现象一致。由此推测数据读取和缓存驻留仍会影响复用性能。各流水线可以重叠，单项忙时不能解释全部端到端差异。
