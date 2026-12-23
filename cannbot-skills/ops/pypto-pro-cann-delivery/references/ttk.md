# TTK 交付与验收

当用户要求“交付件可直接用 TTK 测试”或“用 TTK 验收”时，在算子包安装完成后加载本文件。TTK 指 CANN `ops-test-kit`，测试对象必须是本轮安装后的算子包，不能是 build/staging 目录或源码树。

## 生成顺序

先打开本轮 `$TTK_REPO/AGENTS.md`，按索引读取同一版本的用例、插件、执行和排障指南。下表列出当前的入口。
若版本有变化，按该版本的索引、`docs/`、`examples/case_store/` 和实际解析器核对。

| 任务 | `ops-test-kit/.claude/skills/` 下的指南 |
| --- | --- |
| CSV、TensorList、动态形状 | `ttk-how-write-case/SKILL.md` |
| TestSpec 注册与回调 | `ttk-how-write-plugin/SKILL.md` |
| 环境、执行与结果字段 | `ttk-how-run-test/SKILL.md` |
| 编译、精度和运行错误 | `ttk-how-diagnose/SKILL.md` |

本流程只验收已安装的 PyPTO-Pro 算子。按所选通路执行 ACLNN 和 GEIR 离线二进制测试。非法输入另按主流程逐例隔离验证。

1. 读完整的测试文件和调用链，按循环、参数表、条件分支展开每次有效调用。原命令未排除的正确性测试都在范围内，包括另一个函数定义的边界参数表。先写出每行对应的输入、输出槽、形状变换和**最终执行的断言**。注释可能与代码不同。尤其检查循环拼接的背景样本、预期差异数和只检查部分输出的分支，不能用同一个默认判据覆盖。
2. 读取本次安装头和图原型。新套件按下文初始化，若输入含分核计划则先查询目标设备。按公开接口填写 CSV，将同一份用例参数表用于两路插件。优先在 golden 返回之前，把参考输出按原 wrapper 的逆变换映射到 CSV 公开形状。CPU 独立参考仍按原测试生成。
3. 从模板原样装配入口、结果检查器和 CPU 检查框架。只修改 CPU 检查器的适配区，保留默认钩子。逐个走查模块与函数、字典生产与取值、可选槽、纯输出占位。加载模块后调用其具体函数，例如 `asset.reference(...)`。用同一处计算形状信息，优先从形状取维度，避免在另一份字典中重复维护宽度等派生字段。
4. 在首次交付前，按每种布局、精度分支及特殊断言各选一行，**实际执行**下面的快速检查。只复制套件，检查插件和 CPU 检查器能否脱离算子源码运行。
   原测试从 kernel 或 wrapper 读取常量时，在生成阶段提取所需参数并记录来源。运行时只从套件读取，不能回到父目录找源码。
   修正生成代码后重新复制，最后由标准入口跑全量。保留失败日志和修复记录。禁止执行时只交静态产物，不能标为已验收。

`SKILL_DIR` 指向本 Skill 根目录，`SUITE` 指向本轮生成的 `ttk/`。新套件先执行以下命令。`API_NAME` 取安装头中去掉 `GetWorkspaceSize` 后的接口名，`OP_NAME` 取 GEIR 对应的 `op_name`。只交付一路时只传对应名称，检查时关闭另一通路。

```bash
python3 "$SKILL_DIR/scripts/init_ttk.py" "$SUITE" --api-name "$API_NAME" --op-name "$OP_NAME"
```

初始化只写入所选通路的 CSV 表头、带注册字典的插件、CPU 检查模板和空的 `assets/`。
参见[表头与数据行示例](../templates/ttk/README.md#csv-示例)。已有套件保留原始用例和适配实现，将检查框架对齐本版模板。

`TTK_REPO` 和可选的 `TTK_DEPS` 使用绝对路径。环境中仅保留运行所需的依赖路径，移除业务源码路径。

```bash
(
    set -e
    check_dir="$(mktemp -d)"
    cp -R "$SUITE" "$check_dir/ttk"
    cd "$check_dir/ttk"
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$TTK_REPO${TTK_DEPS:+:$TTK_DEPS}${PYTHONPATH:+:$PYTHONPATH}" \
    python3 check_golden_equivalence.py --case "$CASE_NAME"
)
```

用完整的 `CASE_NAME` 分别覆盖各类低精度输入、Ref 和特殊断言。单例先用原始类型，再按当前 TTK 的 Promote 逻辑复验。
此检查不调用 NPU。

## 交付布局

在算子目录（如 `ops/<...>/<op>/`）生成自包含的 `ttk/` 套件；源码目录只保留源码、原始测试和 `ttk/`。`.run` 包、安装树、证据、MANIFEST 和归档放仓库级 `build_out/<op>/`（或当前构建链等价输出目录），不混入源码树，也不另建顶层 `deliveries/`。

按[套件文件清单](../templates/ttk/README.md#文件)核对源码与资产。
每轮在独立 `OUT` 保存环境、命令、通路日志、结果 CSV 和 `check.log`。
默认目录为 `ttk/results/<timestamp>_<pid>/`，归档证据时与套件源码分开。

只修改 `check_golden_equivalence.py` 的 `OPERATOR ADAPTER` 区域。
装配和 CPU 检查都使用当前 TTK 的 `SpecLoader`，按每一行的 `api_name` 或 `op_name` 加载对应类。
可用初始化生成的字典或官方类名约定。修改注册后重新装配。插件加载时只依赖随包资产和 CPU 环境。

导出 `TTK_REPO`、`CUSTOM_OPP` 和可选的 `TTK_DEPS`。先在副本上做单例自检，再在交付目录装配。
装配时用本次安装头核对 ACLNN 形参，无安装包时须注明尚未完成的检查。

```bash
export TTK_REPO CUSTOM_OPP
bash "$SKILL_DIR/scripts/assemble_ttk.sh" "$SUITE"
```

## 从安装头和图原型映射用例

通用 CSV 语法、列定义和默认值按前述用例指南的 `references/aclnn-case.md`、
`references/geir-case.md` 和 GEIR 继承的 `references/kernel-case.md` 核对。
下列要求用于将原 JIT 调用映射到本次安装包，重新生成工程后须重新核对。

### ACLNN

- 从安装头的 `aclnnXxxGetWorkspaceSize` 去掉末尾的 workspaceSize 和 executor。
  按剩余形参顺序对照 `customize_inputs`、`golden` 和 `aclnn_args`，保留纯输出位置。
  张量索引跳过属性和标量。普通 C 数值按形参原名填入 `attributes`，标量槽只计入
  `aclScalar` 和 `aclScalarList` 指针。
- 显式填写 `output_tensor_indexes`。TensorList 整组占一个形参，验收时按成员展开。
  原地 `*Ref` 张量只列一次，同一索引还须填入 `output_inplace_indexes`，参考函数返回更新值。
- GEIR 整型张量若在 ACLNN 中变为 `aclIntArray`，将原始列表按安装头形参名写入 CSV 属性。
  在 `aclnn_expected_inputs` 中逐值核对，再从张量槽移除。两路属性名不同时分别映射到同一原测值。
- 可选空槽保留 `None`。非连续输入按原视图还原存储、步长和偏移。
  门禁先加载手动输入再调用可选的输入钩子。文件初始化纯输出时，适配区还须返回全部展平张量引用。
  手动参考按输出形参索引对应，未指定的输出沿用插件参考。

### GEIR

- 以本轮图原型核对 `op_name` 和属性，值依赖输入按原测固定。
  两路公开输出有别时，在 `make_test_case` 中构造全部原测参考，由 `expected_for` 分路选择并排序。
- 分块格式在 `input_shapes` 填存储形状，`input_ori_shapes` 填逻辑形状。
  输入数组须与 CSV 的声明类型一致。BF16 使用 `ml_dtypes.bfloat16`，避免按错误类型解释字节。
  FP8 参考若为打包字节，先核对编码、形状和字节数，再用对应的 NumPy `view` 恢复。
- 手动文件放入 `assets/` 并登记哈希。门禁按 CSV 调用 TTK 加载器核对实际文件。
  数据相关输出按 `output_shape_unknown_indexes` 声明。
  离线模式无法覆盖的分支须保留 C++ GEIR 用例并报告缺口，在线编译结果仅供诊断。

## 从原测试还原布局与分核

从原测试跟到 wrapper 的最后一次变形，逐槽记录逻辑形状、调用形状和存储顺序。若接口要求将连续的多维输入展成二维，在两路 `customize_inputs` 返回前完成同一变换，并用逆变换逐位核对原始输入。CPU 参考仍用原逻辑形状。转置、分块或 NZ 排布需要按原映射搬运数据，不能只改 CSV 或直接 reshape。

同一逻辑输入在 ACLNN 中可能保留带填充的视图，在 GEIR 中可能转成连续张量。若步长也作为输入传给算子，两路分别从实际传入的张量计算步长，并按各自布局与原参考核对。保留原测的非连续用例，不能直接复用另一通路的步长。

对原测试里的切片、保护区或跨块留白，实际执行输入构造，记录传入 wrapper 的 `shape`、`stride()`、`storage_offset()` 和底层存储大小。逐行核对 ACLNN 的四组对应字段及相关属性，确保间距没有混入逻辑宽度。每个张量的步长维数必须与视图维数一致，布局或维数切换时重新从原视图读取步长。GEIR 若只支持连续布局，使用相同的逻辑形状及有效数据，重算连续步长和字节数，并说明保护区断言由哪条原测覆盖。

保留 Python 测试中按逻辑 ND 顺序组织的原始数据，显式转换为 NZ 物理布局，并逐位核对反向转换后的数据。ACLNN 需提供逻辑视图、物理存储形状和实际字节。GEIR 需提供物理存储形状和实际字节，并声明原始逻辑形状与格式。核对已安装的工具版本，并分别检查两条通路中适配器的实际输出。

若输入包含预生成的调度计划或分核元数据，在验收机加载 CANN 后执行以下命令。其他算子无需这两个文件。

```bash
install -m 755 "$SKILL_DIR/scripts/ttk_device_cores.py" "$SUITE/device_cores.py"
python3 "$SUITE/device_cores.py" "$DEVICES" > "$SUITE/device_cores.json"
```

用 JSON 中的 `cube_cores` 和 `vector_cores` 调用原计划生成逻辑，逐项核对内容、长度及两路 CSV。若只能离线生成，用验收机提供的实测值保存同样的 JSON；拿不到时明确缺少的信息，不能由芯片系列名、默认配置或示例猜核数。入口会在真机核对，换机后核数不符须一起重建计划和两路 CSV，不得只改 JSON。业务形状、数据、种子和断言保持原样。

若 host 将调度参数打包后交给下游生成计划，按下游实际解码值计算任务区间。逐分支核对首末任务的起点、长度和总覆盖范围。核数、计划长度相同也可能因快速分支改写分块宽度而产生不同的任务内容。

## 独立核对输入和参考值

- 从原始正确性测试沿 wrapper 跟到实际 JIT 调用，按参数化、循环、分支和随机种子展开用例。每次有效调用都有独立用例名，重复调用保留序号。记录跳过条件和需在原测试验证的状态断言。性能预热和计时循环不计入精度用例，预期拒绝的输入单独验证。
- 若测试文件在导入时初始化 NPU，随包保存原文件并核对哈希。仅提取输入构造、CPU 参考和判据所需的纯函数、常量及依赖，保留原有缩放、类型转换和掩码逻辑。多个函数共用的依赖（如 `torch`）在模块级导入。用原测试实际输入和参考输出核对提取结果，CPU 门禁不得导入设备模块或执行 JIT。
- 复用 Python 测试实际调用的 CPU reference 和精度判据。若输入生成、golden 和 precision 分散在多个文件，按原调用链写薄适配；为独立分发复制资产时，在生成阶段核对源文件和副本的 SHA-256，将每个原文件的哈希写入 `ttk/asset_sha256.json`。键为相对于 `ttk/assets/` 的路径，值为原文件哈希。收包后按该清单核验副本。清单须覆盖 `assets/` 下的全部文件。
- TTK 输入必须复用测试的 `make_inputs`（同 seed、同 accepted/属性分布），或按通路使用固定输入文件（ACLNN 的 `manual_tensor_binaries`、GEIR 的 `manual_input_binaries`）。固定输出参考用 `manual_golden_binaries`。不要让 TTK 独立随机生成后声称与 Python 结果一致；`input_data_ranges` 只用于补充/边界用例。
- 若原测试用 `importlib` 按别名加载资产，沿用同一模块名和加载顺序，在执行依赖模块前按原测试注册到 `sys.modules`。在没有原仓路径的独立进程导入插件，检查精度函数能否找到随包参考。

非手动输入会用全零和全一两组独立缓冲区分别调用 `customize_inputs`。每轮都按形状、类型和精确值核对原测试输入，避免漏写部分元素。
ACLNN 适配区返回引用以保留原地回写，GEIR 返回完整输入序列。手动数据按 CSV 实际路径加载，避免预填破坏文件内容。

TTK 会按形状分组广播 dtype。检查器复用其字段解析、类型别名和广播规则，保留输入与输出槽的分组。

TTK 可能按判据自动启用 `Promote`。FP8、BF16 可能提升为 FP32，FP32 可能提升为 FP64，纯输出槽不参与输入提升。回调收到的 `tensor_dtypes`、`input_dtypes` 也可能已提升。原始类型应从按用例名索引的原始参数表或 CSV 取得。若参考依赖类型、舍入或原始字节，先按原始逐槽类型做数值转换，再取字节视图或调用原参考。保留参考内部的高精度计算。对于带步长的视图，同时保留原始存储几何信息。

- 原测试使用逐元素容差时直接设定模板的 `ATOL` 和 `RTOL`。使用均值误差、通过比例或逐位比较等判据时，在适配区的 `compare_outputs` 中调用原精度函数并返回差异说明。
- 适配区优先复用模板的 `_as_numpy_tensor` 和 `_as_cpu_tensor` 在 Torch 与 NumPy 之间逐槽转换。Torch 张量用 `value.dtype == torch.bfloat16` 判断，不能读取 `value.dtype.name` 或对 BF16 直接调用 `.numpy()`。FP8 逐位判定先核对形状和类型，再比较 `uint8` 视图，避免依赖未实现的 FP8 CPU 比较算子。
- `absolute_precision` 的空单元格和 `()` 含义不同。需要逐输出设置时按实际输出槽填写。使用插件判据且当前 TTK 支持缺省时保留空单元格。空元组会让 TTK 按零个值拆分，在执行自定义比较前报 `flatten_by_distribution` 错误。
- 原测试明确给出逐元素公式时，优先在两路 `TestSpec.compare` 中按原计算类型实现，同时保留原有非有限值检查。若使用内置 `isclose`，按输出填写 `absolute_precision` 和 `precision_tolerances`，再核对结果 CSV。留空时 TTK 可能补入默认绝对容差，优先级高于 `TestSpec.tolerance` 的 `atol`。仅在插件字典写阈值不足以证明真机应用了原判据。

## 验证自定义比较器

按原测试的最终断言分别验证两路 `TestSpec.compare`。`compare_outputs` 只比较 CPU 参考值。
每个自定义输出都须既接受正确样本，又拒绝按原判据构造的反例。

- 原参考用 `empty` 留下未写区域时，按输出分别处理。若原测试要求设备补零，只初始化参考中的对应区域，先在未改写的设备输出上检查补零，再比较有效区。原测试明确忽略的槽才可跳过。分别注入有效区错误和尾部非零，验证两路比较器都保留原判据。
- 自定义 `compare` 先接收全部实际输出，再接收全部参考输出。双输出用 `compare(out0, out1, ref0, ref1, *, compare_context=None, **kwargs)`，分别比较 `out0/ref0` 和 `out1/ref1`。可变参数从中点拆分，禁止用 `args[::2]` 和 `args[1::2]` 配对。按用例分派时显式声明 `compare_context`，读取 `compare_context.testcase_name`。按输出顺序返回带 `pass` 和 `precision` 的字典。BF16 张量做 FP32 数值比较时先转 `float()` 再转 NumPy，输入传输仍保留 BF16。
- GEIR 比较前可能已释放输入。若判据依赖输入或第二份参考结果，按 `compare_context.testcase_name` 从原种子、模式或随包固定数据重建。不得依赖 `compare_context.input_tensors` 一定存在，缺少必需数据应报错，禁止改用默认容差。
- CPU 检查按 ACLNN 的 `tensor_view_shapes` 和 `output_tensor_indexes`、GEIR 的 `output_shapes` 模拟设备视图。仅展平且顺序未变时才能按契约重排。若含转置、填充或打包，须在插件中显式转换，不能仅按元素总数重排。对特殊判据，还要在 `input_tensors=None` 时逐槽验证正确与错误样本。
- 若原断言为**差异字节数恰等于 N**，在插件 `compare` 中按用例读取原始 N，对设备和参考按原顺序逐字节统计并判断 `diff == N`。不得改成全等或上限。CPU 适配区 `expected_byte_differences(row)` 独立按原参数表返回 `{输出序号: N}`，包括要求零差异的行。门禁对副本构造 N 个差异和相邻反例测试比较器。其他行返回 `{}`。此规则只作用于设备比较，CPU 同源仍须核对真实参考值，不得改 golden 制造差异。

对其余自定义输出，在适配区实现 `set_rejected_output(row, index, device)`。
按展平后的输出序号，只在独立设备副本的有效区域原地制造越界值，保留形状和类型。其余输出保持正确。
门禁逐项经过同一 `pre_compare` 和 `compare`，该项必须失败，其他项必须通过。无法构造时报告“未验证”并停止，不把缺失反例当作通过。

例如原判据要求单元素 int64 精确相等，将 `[7]` 改成 `[8]`。有容差时选择刚超出原阈值且可由设备类型表示的值。
允许最多 K 个元素不匹配时构造 K+1 个有效错误，不能统一翻转最低位。

## 执行和验收

确认安装包内存在 ACLNN 头/库：`<vendor>/op_api/include/aclnnop/*.h`、`<vendor>/op_api/lib/libcust_opapi.so`；GEIR 还需确认本轮 OPP 根内能找到 OpDef/原型。缺失时报告安装或打包缺口，不能用 `TTK_OP_API_HEADER_PATH`/`TTK_OP_API_SO_PATH` 指向 build 或源码目录补漏。

入口在加载环境后清除这两个覆盖变量。每轮使用空的 `OUT`，将当前 TTK 源码、编译目录和 GEIR 缓存隔离在本轮工作目录。
CPU 检查和真机共用 `assets/`。

```bash
bash "$SUITE/run_ttk.sh"
```

GEIR 固定使用 `-b`，动态分支按图原型填写 `dyn_input_shapes`。
入口禁止 `--no-prof`、`--manual-data-dirs` 及其缩写。手动数据由 CSV 指定。

| `GEIR_ARGS` | 实际执行 | 验收文件 |
| --- | --- | --- |
| 留空 | 静态 | `geir_result.csv` |
| `-c=false -d` | 动态 | `geir_result.csv` |
| `-d` | 静态和动态分别执行 | `geir_result.csv` 和 `geir_dynamic_result.csv` |

GEIR 双模式的汇总 PASS 只证明至少一路通过。可在套件目录复查本轮三份结果。

```bash
python3 check_ttk_results.py \
  --check cases_aclnn.csv "$OUT/aclnn_result.csv" \
  --geir cst cases_geir.csv "$OUT/geir_result.csv" \
  --geir dyn cases_geir.csv "$OUT/geir_dynamic_result.csv"
```

- 各模式分别核对启用用例、入口名和结果行，拒绝漏跑、重名或多余行。逐行要求 `precision_status=PASS`，逐输出检查精度。
  空值、`NO_PROF`、`MANUAL_DATA_PREPARED`、`100%,SUPPRESSED` 等均不通过。
- 生成的用例须显式列出 ACLNN 输出索引和 GEIR 输出形状。每个展平输出对应一项精度，
  单项内不使用逗号。GEIR 的数据相关形状另计一个形状元数据输出。
  复查缺少显式声明的旧 CSV 时，检查器只能核对已有精度项，不能证明数量完整。
- 保留 Python 原测试与 TTK 用例映射、资产哈希、CPU 检查日志和各模式真机结果。
  按可达 TilingKey、编译分支、边界形状和契约 dtype、布局列出覆盖缺口。
- 结果 CSV、TTK 日志和 `ttk info` 必须与本次命令、本次安装前缀对应；运行前后的安装前缀文件清单/SHA-256 必须不变。
- 离线证据：`ASCEND_CUSTOM_OPP_PATH` 只指向本轮安装；`LD_LIBRARY_PATH` 不含 build、staging 或旧算子目录；TTK 日志和 Host 侧进程日志中均不得出现 unknown op、缺失 proto、在线编译或回退到其他实现。文件存在和 SHA-256 本身不等于执行证据，需结合本次调用日志或 profiling 事件。
- 在独立临时副本中逐项注入缺失行、多余行、空或 FAIL 状态，以及缺失或多余的精度项。
  使用同一结果检查器，确认非零退出且报错与注入项匹配。保留原始证据。

## 排障与复验

按本轮 TTK 的排障指南定位失败。出现 `AF_UNIX path too long` 时为本次运行设置较短的可写 `TMPDIR`。
安装、注册或 OpDef 有变动时，重查新安装头和图原型，在空的 `OUT` 重跑全量。精度异常先核对原测试映射、布局、插件和判据。
保留失败证据，不能删用例或放宽容差。
