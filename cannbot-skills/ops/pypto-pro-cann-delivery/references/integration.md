# PyPTO-Pro 接入与验收细节

在主流程步骤 3 生成交付件前读取。以下补充 PyPTO-Pro 与 CANN 的连接要求，不替代官方模板或精度 Skill；接口名称、签名和布局须与当前版本源码及真实生成结果核对。GEIR 专属要求仅在选择 GEIR 时执行。

## 参数与注册

### CPU 与 kernel 的连接

- 将 wrapper 中仅依赖公开输入、属性和芯片信息的切分计算迁到 host，保持 kernel 数学计算不变。host 同时设置启动核数（blockDim）和临时内存（workspace）。
- 多个可选输入可以分别缺省。host 按原型中的输入序号查询可选槽，使用当前版本的 `GetOptionalInputDesc`、`GetOptionalInputShape` 或等价接口，判空后再读取类型和形状。若原型允许，分别验证全部传入、缺省中间槽但保留后续输入、缺省尾部三种组合。仅部分 GEIR 用例失败时，检查是否把原型序号当成实际输入张量的连续序号。
- 缺省可选槽之后仍有必选输入时，也按原型槽位使用 `GetRequiredInputShape` 和 `GetRequiredInputDesc` 或等价接口。仅把可选槽改成 `GetOptionalInput*` 仍可能读错后面的必选张量。
- 运行时值放入 Python `@dataclass` TilingData。host 对 `context->GetTilingData<生成类型>()` 判空后按生成布局填写，字段、类型和定长数组与 kernel 一致。
- host 另定义仅供注册和元数据使用的 TilingData 类，其字段、类型和定长数组须与生成布局一致；以准确 OpType 执行 `REGISTER_TILING_DATA_CLASS`，不得把该注册类当普通 buffer 写入。
- `GetTilingData` 返回空指针时，核对模板参数是否误用了注册类，并检查生成类型大小与缓冲区容量。若编译命令已用 `-include` 引入生成头，直接使用该类型，避免复制头文件造成重复定义。
- 定义并注册当前 host 接口要求的 CompileInfo 和 TilingParse；无编译期内容时也提供返回成功的空解析，不仅注册 `.Tiling(...)`。
- 若 ACLNN 通过而离线 GEIR 在 `ParseAutoTilingRun` 报 `compile info not contain [_pattern]`，先核对实际安装的 tiling 库和该算子的解析注册。在隔离工程中只补缺失的注册，重新编包安装，原样复跑两路 TTK，保留前后日志。单凭报错不能判定为缓存问题。
- 多入口工程按每个 OpType 核对图推导注册。遇到 `Cannot find Node ... custom infer_datatype` 时检查对应的 `InferShape` 和 `InferDataType` 是否编译进本次安装库，尤其要覆盖分阶段调用的每个入口。
- 用 `@pl.jit(tiling_key=...)` 绑定 TilingKey，改造后的 JIT 测试按官方语法显式传入合法 key。host 按字段声明顺序，将合法候选的实际值传给生成的 `GET_TPL_TILING_KEY(...)`，再 `context->SetTilingKey(...)`，不手工编码。
- 原 kernel 无 TilingData/TilingKey 时，仅在公开范围内无编译期分支且 kernel 不依赖 host 派生值的情况下，使用含保留字段的最小 TilingData 和单候选 key；否则按实际运行数据和分支建模。
- 即使 kernel 不使用 workspace，也保留 workspace 参数并由 host 申请非零 workspace，避免 PyPTO infer 路由失败。
- kernel 下发参数按 `inputs -> outputs -> workspace -> tiling` 排列；输入输出共用地址也保留各自参数槽。**原地 `*Ref` 输出必须保留独立的输出指针槽**（即使与输入同址）：OpDef 的同名 input/output 对应 1 个输入槽 + 1 个输出槽，ACLNN 只生成一个 `xRef` 形参，runtime 会映射到两个槽。kernel 只写一个 state 指针会让 workspace/tiling 整体错位，常见表现为 vector core exception。若动态 `pl.Tensor` 额外展开了下发端没有的 shape/stride 参数，改用 `pl.Ptr`，将形状/步长写入 TilingData，再用 `pl.make_tensor` 重建。
- 改成指针并用 `pl.make_tensor` 重建视图时，核对原 kernel 的显式布局标注。若存储指令根据目标布局选择转换路径，仅设置相同步长不一定能恢复原行为。按实际生成的代码验证 NCHW 等布局。

### 纯 JIT 接入预检

以下示例对应 gym 的单入口 AI Core 构建链。先在独立工程副本内运行原始测试，保留原 wrapper 对外名称和参数。新建接入文件时按下列顺序操作。

1. 按原 wrapper 整理运行时标量，写成非空 dataclass，作为唯一且最后一个 tiling 参数。当前 PyPTO-Pro 用 Python 的 `int`、`float`、`bool` 或支持的定长数组识别字段。把 `pl.DT_INT64` 或 `pl.DT_FP32` 写在字段上可能使整个类失去识别，报 `found 0`。kernel 的张量、指针和向量函数注解仍按 DSL 语法填写。

   ```python
   from dataclasses import dataclass

   @dataclass
   class ExampleTiling:
       tokens: int
       score_eps: float
       norm_eps: float
   ```

2. 先用下方命令生成头。变量 `GYM` 指向本轮工程根，`OP_DIR` 指向含 `op_kernel/` 的算子目录，`SOC` 与正式构建一致，`OUT` 是本轮独立证据目录。均使用绝对路径，先加载 CANN 环境。在本版中，示例的 `*_tiling.h` 按顺序给出 `int64_t`、`float`、`float`，独立布局程序报告 16 字节。换版本或字段必须重新生成，不能沿用这个大小。

   ```bash
   (
       set -e
       op="$(basename "$OP_DIR")"
       mkdir -p "$OUT"
       cd "$(mktemp -d "$OUT/codegen.XXXXXXXX")"
       python3 "$GYM/cmake/scripts/pypto_codegen.py" \
           --soc "$SOC" --op-file "$op" \
           --py-file "$OP_DIR/op_kernel/$op.py" --out-dir "$PWD/headers"
       cat headers/*_tiling.h
   )
   ```

3. 按生成头写 `op_host/tiling_registration.h`。示例里的 `Example` 替换为真实 OpType，注册类名与生成类名分开。字段宏后不要加分号，解析器会把分号当作额外语句。字段顺序、名称、类型和数组长度必须与生成头一致。

   ```cpp
   #pragma once
   #include "register/tilingdata_base.h"

   namespace optiling {
   BEGIN_TILING_DATA_DEF(ExampleTilingData)
   TILING_DATA_FIELD_DEF(int64_t, tokens)
   TILING_DATA_FIELD_DEF(float, score_eps)
   TILING_DATA_FIELD_DEF(float, norm_eps)
   END_TILING_DATA_DEF
   REGISTER_TILING_DATA_CLASS(Example, ExampleTilingData)
   }  // namespace optiling
   ```

4. `op_host/<op>_tiling.cpp` 包含注册头，负责输入检查、分核、workspace 和选 key，用 `context->GetTilingData<ExampleTiling>()` 获取生成类型。注册头不能依赖 Host 实现或它的强制包含参数。gym 把定义字段的文件直接包含进独立检查程序，若它是实现文件，生成类型和 `GET_TPL_TILING_KEY` 等符号可能不可见。
5. `op_host/CMakeLists.txt` 按当前构建入口接入 OpDef、推导和 tiling 源。先调用 `enable_pypto_kernel(<op_file>)`，再调用 `add_tiling_modules()`，按实际可达分支登记编码后的 key。单入口目录名与 op_file 一致。多入口、AICPU 和其他版本按其实际构建规则核对，不套用下面的单入口脚本。

`SKILL_DIR` 为本 Skill 根目录。先将 `OP_INTERFACE` 设为预期的 `opInterface.value`。第一次检查直接调用官方 codegen 与布局脚本，独立检查入口和注册，失败时一起看各项诊断。用后文正式构建的参数执行一次干净配置，再把 `BUILD_DIR` 设为该次主配置目录。第二次检查从实际生成的适配器读取入口，核对生成头，单独编译运行 gym 的布局目标。两次都在新目录生成头，保留各自日志和退出码。

```bash
set -e
preflight=(python3 "$SKILL_DIR/scripts/preflight_jit.py" --gym "$GYM"
           --op-dir "$OP_DIR" --soc "$SOC" --out "$OUT")
"${preflight[@]}" --interface "$OP_INTERFACE"
# 在这里执行项目实际的 clean configure，产生本次 BUILD_DIR
"${preflight[@]}" --build-dir "$BUILD_DIR"
```

对于直接注册 `IMPL_OP_OPTILING(...).Tiling(...);` 的写法，脚本会提示核对 GEIR 解析注册。检查其他文件和宏展开后再判断是否缺失。检查通过后沿同一配置继续编译 Host、离线编译和打包。改入口名、注册或字段后从受影响的最早阶段重验，旧头和旧适配器不能作证。

### 名称与工程接入

- 分开核对源文件和入口。当前 gym 用 `opFile.value` 选择 `op_kernel/<op_file>.py`，与 `enable_pypto_kernel(<op_file>)` 对齐。适配器 `cmake/scripts/util/ascendc_impl_build.py` 用 `opInterface.value` 设置 `origin_func_name`。未显式配置时，核对本次生成的 ops-info 和 `impl/dynamic/<op_file>.py`，不能从 OpType 猜测缩写的大小写。
- 适配器先找接口同名的 JIT 对象，再找接口名加 `_kernel` 的 JIT 对象。例：接口 `example` 可保留普通 Python wrapper `def example(...)`，将唯一的 `@pl.jit` 入口定义为 `def example_kernel(...)`。当前 PyPTO-Pro 还比较所选名称和对象的 `__name__`。只改装饰器 `name=` 或加别名可能仍失败。改真实函数定义时同步更新调用处。
- 本仓库的 `cmake/func.cmake` 在 `add_bin_compile_target` 中用 `BINARY_OP_INFO` 的目录末级名称查找 `op_file`，找不到会跳过编译。单入口工程在交付副本中对齐目录名和 `op_file`。逐个检查安装树中 `binary_info_config.json` 的目标 OpType、对应 `.o` 及其哈希。仅生成头文件或成功安装 `.run` 不能证明 kernel 已入包。AICPU 按注册清单和实际库文件核对。
- 按已读取的真实签名，在 `op_host/CMakeLists.txt` 调用一次 `enable_pypto_kernel(<op_file>)` 或等价接口；将 OpDef 源加入实际 host-def 目标、kernel 加入真实编译集合，不能只有文件或空目标。
- OpDef 为目标 SoC 注册 AICore 配置；动态 rank/shape、类型和布局均与公开契约一致。
- wrapper 生成落点与算子是否支持动态形状无必然关系。若当前官方 kernel target 固定从 `dynamic/` 读取，只在副本的 PyPTO codegen 阶段生成根目录和 `dynamic/` 两份同 SHA-256 wrapper；不在单算子 CMake/configure 时复制尚未生成的文件，也不改变普通 AscendC 路径。
- 空 Tensor 等框架快捷路径可能跳过 host/kernel。若负例证明约束未被检查，将检查前移到实际经过的 API 或图推导入口；不改 kernel 算法。

## 构建与入包

### JIT 对比与配置

用 `importlib` 加载含 dataclass 的文件时，先将 module 注册到 `sys.modules` 再执行。

构建/OPC 实际使用的 Python 必须能 `import numpy`（以及当前 PyPTO-Pro 需要的 `torch`）。只给外层 CMake 传 `Python3_EXECUTABLE` 不够：prepare 的二次 configure 和 `asc_opc` 会回落到 `PATH` 中的 `python3`；同时设置 `Python3_EXECUTABLE` 和 `PATH` 并以该解释器启动构建入口。
clean configure 显式给出目标算子、SoC、构建类型、版本和当前打包开关。核对外层和内层构建实际收到同一组值，不只查看外层命令。确认共享头来自本次 codegen、最终 kernel target 可达；仅 ACLNN 时，不意外纳入独立 GEIR/infer 源。之后使用完整 package 入口的增量/复用选项沿用该配置。

### TilingKey 登记与 UB 预算

- 先用真实 codegen 检查最后一个且唯一的 TilingData 参数和 TilingKey schema。几何固定的 kernel 也可能需要单值 key。生成头成功后继续验证本算子的 CMake/host 注册是否进入编包构建图。
- 多字段 key 先计算候选数及检查构建链的枚举方式。如果先遍历笛卡尔积，is_valid 仍要遍历全空间。从 wrapper 路由推导可达 key，优先将派生字段移出独立枚举；用原测试重验并核对 host key 与入包对象。
- 若原 Python 测试仅把设备 worker 数写死，允许在隔离副本中按实测流预算调整该参数并重跑。保留原失败和差异，TTK 用例、输入及断言保持原样。

- 用构建环境的 `TilingKeySchema(实际的键类).pack(字段值字典)` 或当前版本等价接口核对每个可达组合。在按候选下标编码的版本中，`values=[1]` 的唯一候选实际值为 1，下标为 0。此时 JIT 传 1，host 调用 `GET_TPL_TILING_KEY(1)`，单字段的 CMake 登记值为 0。多字段时按声明顺序传入实际值，由框架编码。禁止直接把候选值当成编码。
- 在 op_host CMake 用 `add_ops_tiling_keys(... TILING_KEYS <编码列表>)` 或当前等价接口登记。逐项核对 host 选出的 key、OPC 编译列表和包内实际对象。`*_tilingkey.h` 只声明候选组合。若 OPC 报没有支持的 key，先核对上述编码和当前版本，再排查算子逻辑。
- 公开参数域可能包含超出 UB 容量的组合（例如大 `Rows` 配大 `Slots/Cap`）。host tiling 和 Python wrapper 都要按物理布局计算并拒绝超限组合；只把能入包的有效组合登记到 `TILING_KEYS`，并在契约/README 中写明。

### host 真实执行

编译日志必须包含本算子的 `*_tiling.cpp`。加载实际承载它的 host 共享库，从正式注册表取得目标 OpType 的 tiling 函数和非空布局，再执行：

- 复用模板的 context faker、case executor、注册 main 和 CMake 编译/链接设置（含 C++ ABI）；先注册目标原型再构造 context。
- 若测试框架不可用，可采用最小断言程序，但保留 case executor 的构造步骤、执行期间有效的非空 compile/platform info；解引用前检查 `Build()` 结果。
- 合法用例逐字节核对 TilingData，并检查 TilingKey、blockDim、workspace；属于 host 职责的非法输入须被拒绝。
- 注册布局容量覆盖生成布局。包内各份元数据的 `opParaSize` 相互一致且不小于有效字节，不要求与有效字节相等。

### 包完整性

使用已核实的完整打包入口和目标算子筛选；支持时采用有界并行度。核对可安装 `.run` 而非只有 `.run.json` 等描述文件。使用 `--install-path` 前先创建本轮空目录并确认可写。包内 ops-info 的 OpType/`opFile` 正确，kernel 元数据中的 `opParaSize` 符合上述布局。

将公开范围内 host 可选的 TilingKey、数据类型和布局组合，与实际入包的二进制逐项对应；生成头中的候选不等于已入包。真机用例须覆盖各可达编译分支并关联实际选中的 key，用例设计仍遵循精度 Skill；缺项不得声明全范围通过。

命令返回 0 仍须检查完整日志：针对目标算子的错误、未注册、无 operator info、回退或编译失败均不通过。无目标名的通用提示需结合所属生成分支、最终公开头、导出符号和 ops-info 判断，不凭关键词单独放行或判错。

目标算子的交付文件必须来自本轮安装包；允许使用已确认的 CANN/系统基线库，不通过包外 `LD_LIBRARY_PATH` 指向 build 或旧算子产物补漏。运行前后，安装前缀文件清单与 SHA-256 必须不变。

## 真机与离线证据

### 调用与数据

用户要求 TTK 时，TTK 是 ACLNN/GEIR 的主验收通路，已包含 `GetWorkspaceSize` 两段式调用、同步取回全部输出、GEIR 图生命周期和 CPU golden 比对，不需要再写一套等价的 C++ 调用；只保留非法输入隔离和必要的进程内目标二进制证据。TTK 的准入、用例和判定见 [TTK 交付与验收](ttk.md)。

未使用 TTK 或需要 C++ 证据时：ACLNN 用例按模板执行 `GetWorkspaceSize` 后的第二段调用、同步、取回全部输出并释放资源。设备号来自基线环境或运行参数，不写死、不调用 `aclrtResetDevice`。第二段已消费的一次性 executor 不再次销毁。

C++ 用例负责真实调用和原始输入输出落盘；正确结果、容差和判定由精度 Skill 指定的进程外检查器完成。非宿主原生类型使用该 Skill 的原始字节方案或 CANN 公共转换 API，不手写编解码。

### 接口拒绝证据

- 按用例和每个张量的**实际存储**计算文件字节数。读入前检查维度、乘法溢出和独立安全上限，再校验文件长度与实读字节数。错误维度负例可能比合法样例大，不能用合法维度上限截断，也不能取消安全限制。超出安全上限时改用可安全构造的等价负例，原用例注明未测。
- 每例分进程记录输入准备、实际调用的算子和接口、调用前标识、返回码和原始诊断。ACLNN 标明 `GetWorkspaceSize` 或执行阶段。GEIR 标明 `AddGraph` 或 `RunGraph`，从诊断定位目标节点和校验项。预期的 shape、dtype 或属性校验实际拒绝，才计为该负例通过。
- 读取失败、分配失败、未调用、进程崩溃、设备异常、无关错误或缺少拒绝原因都不通过。分别用相邻合法输入、单项非法输入和截断文件验证两路判定。截断文件必须在调用前失败，统计时归入测试程序错误。

### GEIR 图调用与隔离

执行 `GEInitialize -> AddGraph -> RunGraph -> GEFinalize`，在 Session options 设置 `ge.jit_compile=0`，不预填目标输出描述；用返回的形状、类型验证原型和 inferShape/inferDtype。非法输入在 `AddGraph` 成功时继续到 `RunGraph`，须在目标 kernel 启动前明确拒绝。

独立 API 测试和 TTK 使用相同的 CANN 环境、Python 依赖与本轮安装包。先在该进程环境验证 `python3 -c "import tbe"`，再跑一个相邻合法用例，排除初始化或算子注册失败。

- 默认保留 CANN 初始化的 `ASCEND_OPP_PATH`，把 `ASCEND_CUSTOM_OPP_PATH` 仅指向本轮安装的 vendor 根目录。核对 GE 实际加载路径，禁止直接链接、预加载或 `dlopen` 自定义 proto。
- 若当前 GE 需要独立 OPP 根，只在本轮目录组合已确认的只读基线资源和已安装的 vendor，避免硬链接和同一 vendor 重复注册。单凭目录或 `vendors/config.ini` 存在不足以证明基线和自定义原型均能加载。
- 从 OPP/源码根外的新工作目录运行，设置 `PYTHONDONTWRITEBYTECODE=1`。正常用例可批量运行，但每例保留独立输入、输出、结果及调用标识/时间。
- 本次运行前后，隔离 OPP 根及其来源安装前缀的文件清单和 SHA-256 均不变。

### 证明执行的是本轮离线二进制

启动时记录实际进程/任务标识与时间范围，以官方 profiler/runtime trace 或 CANN 日志关联本次成功调用的目标设备执行事件。进程中的线程标识须关联到实际调用进程，不能仅取历史日志“最新命中”。

将目标 `.o` 的实际路径、SHA-256、ops-info/二进制 JSON 与同次 launch/执行事件对应。文件读取只能证明二进制被读取，不能替代目标执行证据；算子名、文件存在、编译成功、退出码 0 或数值正确也不能替代。

GEIR 注册过程读取生成的 Python wrapper 不等于在线编译；须同时证明复用本轮 binary、未读取目标 PyPTO DSL kernel、未调用在线编译工具链、未在本轮 OPP 根外生成新的目标 `.o`/JSON。证据不足时保留已证实结果，不能判定离线交付通过。

### 工作区初始化与逻辑形状检查

对所有可能在完整写入前被读取的工作区区域显式初始化，并同步生产者和消费者。用非零字节填充工作区进行测试。若分块格式在 ACLNN 和 GEIR 中报告不同的存储形状，切分时应使用稳定的逻辑形状，或从已验证的 ND 输入推导相关维度。对比环境时，记录实际导入的 PyPTO 和 PyPTO-Pro 路径及构建版本。

### 测试入口与编包环境预检

- 记录实际加载的 PyPTO-Pro 路径与版本。原始入口在编译前拒绝选项时，确认该选项在所用版本的接口契约，并用已知兼容的版本交叉复测。
- 离线编译报 `Div of bitwidth greater than 32 not supported` 时，检查原 JIT 常量改为动态 tiling 字段后，除法和取余的操作数是否被提升到 64 位。仅当宿主侧能保证操作数和中间结果在范围内时，才在运算前转换到 32 位。若当前版本的 `@pl.vector_function` 不支持 `pl.astype`，在调用侧转换并同步形参类型。保留地址、跨度等大数的必要位宽。
- 先核对测试实际调用的入口。若用例在收集时加载 Torch 绑定，为该测试准备带绑定的安装包，并在隔离环境解包，核对包内绑定清单包含目标算子，验证导入、收集和实际调用。记录真实通路，按 JIT、ACLNN 或 Torch 分别报告结果。
- 联合验收依赖其他算子时，确认本轮产物覆盖整条调用链。若用例同时核对 AICPU 注册和 AI Core 二进制，按用例要求将两者编入同一供应商目录，并核对包内的实际路径。
- 对 AICPU 算子检查当前导入的 PyPTO-Pro 是否包含对应编译入口和交叉编译工具。若缺少支持，使用匹配的 CANN 和从指定提交构建的 PyPTO-Pro，在隔离环境重验导入、编译及调用。
- 单算子编包使用干净构建目录或项目提供的清理选项，避免复用上一算子的绑定清单。编包失败时记录最后完成的阶段，超时保留阶段日志与原始退出码。
- 并行执行 JIT 和离线编包时，分别使用独立工作目录及构建缓存。清理编包目录前确认它不包含正在使用的 JIT 生成文件。遇到找不到本轮生成头文件，先在独立目录重跑以排除互相清理。
- 需要 ACLGraph 静态编译时，在隔离环境验证实际调用的编译器及其声明的 Python 依赖。核对编译器退出码和生成的静态包。若后端回退，单独记录图回放结果，保留静态编译错误。
