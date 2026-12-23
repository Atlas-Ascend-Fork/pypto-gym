# TTK 套件脚手架

## 初始化

先从安装头读取 ACLNN 接口名，从图原型确认 GEIR 注册键。设置 `SKILL_DIR` 为本 Skill 根目录，
`SUITE` 为新建或空的 `<op_dir>/ttk`，`API_NAME` 和 `OP_NAME` 为两个入口的实际名称。

```bash
python3 "$SKILL_DIR/scripts/init_ttk.py" "$SUITE" --api-name "$API_NAME" --op-name "$OP_NAME"
```

脚本生成所选通路的 CSV 表头、带静态注册字典的 `golden.py`、对应的 CPU 检查器和空 `assets/`。
仅交付一路时只传对应参数，运行时将另一通路的 `RUN_ACLNN` 或 `RUN_GEIR` 设为 `0`。
两个开关默认均为 `1`，只接受 `0` 或 `1`，不能同时关闭。
已有套件请保留原始用例与适配代码。填写完成后按 [TTK 生成顺序](../../references/ttk.md#生成顺序)
先做单例自检，再用 `scripts/assemble_ttk.sh` 核对并装配运行入口和结果检查器。
装配时导出 `TTK_REPO` 和 `CUSTOM_OPP`，按需导出 `TTK_DEPS`。使用与真机一致的 TTK 版本。

## 文件

| 文件 | 职责 | 需要改什么 |
| --- | --- | --- |
| `cases_aclnn.csv` | ACLNN 合法输入用例 | 按安装后头文件写张量/属性；ref 输出只写一次 |
| `cases_geir.csv` | GEIR 合法输入用例 | OpDef 输入/输出/属性；原地输出写 `output_inplace_indexes` |
| `golden.py` | 输入生成与 CPU 参考 | 逐行核对 TestSpec、输入类型和随包资产 |
| `run_ttk.sh` | 一键跑 ACLNN + GEIR + 结果判定 | 原样复制，运行时传入环境变量 |
| `check_ttk_results.py` | 结果 CSV 判定器 | 不改 |
| `check_golden_equivalence.py` | CPU-only 同源/同输入门禁 | 改 OPERATOR ADAPTER 块 |
| `asset_sha256.json` | 原测试资产的哈希清单 | 生成时为每份引用的资产记录原文件 SHA-256 |

从原测试的实际导入位置将 CPU 参考和依赖的测试资产**原样复制**到 `ttk/assets/`。
工作流若把 `reference.py` 与 `test_*.py` 放在同一目录，可直接使用，不要求先整理成 `tests/assets/`。
避免在 CPU 检查中导入会初始化设备的 wrapper 或测试入口。
交付时计算每个原文件的 SHA-256 并核对副本，然后在 `ttk/asset_sha256.json`
记录映射。键为相对于 `ttk/assets/` 的文件路径，例如 `"gen_golden.py"`，值为该文件的原始 SHA-256。
清单覆盖 `assets/` 下的全部文件，资产目录只保留随包文件。
收包后可直接运行套件，门禁用随包清单核对资产，随后对输入逐槽检查类型、形状和值，
参考输出按原测试容差比较。

使用手动二进制时，在 CSV 写 `assets/<文件>`。单独运行 CPU 门禁时从套件
`ttk/` 目录启动，并将 `ops-test-kit` 根加入 `PYTHONPATH`，以复用 TTK 的文件加载器。

CSV 至少覆盖 Python 测试的全部 case（同名或提供显式映射），输入复用测试的
`make_inputs` / seed / manual data；补充的 TilingKey、边界用例可以额外增加，
但不能替代 Python 测试用例。

## CSV 示例

下面两行分别演示纯输出和原地输出对应的不同签名。生成套件时按实际签名、原测和目标芯片填写，
不能直接用示例行验收。保持首行为表头，按需增加可选列。

### cases_aclnn.csv

```csv
testcase_name,api_name,tensor_view_shapes,tensor_dtypes,tensor_formats,scalar_dtypes,scalar_data_ranges,attributes,input_data_ranges,precision_tolerances,absolute_precision,output_tensor_indexes,output_inplace_indexes,soc_series,remark
my_op_pure_fp16,aclnnMyOp,"((128,64),(128,64),(128,64))","('float16','float16','float16')","('ND','ND','ND')",,,,"((-1,1),)",,,"(2,)","","Ascend910B","separate pure output at tensor index 2; TilingKey=<key>"
my_op_ref_fp32,aclnnMyOp,"((32,128),(32,128))","('float32','float32')","('ND','ND')",,,,"((-1,1),)",,,"(0,)","(0,)","Ascend910B","in-place *Ref output: one header param, output==inplace index 0; TilingKey=<key>"
```

### cases_geir.csv

```csv
testcase_name,op_name,input_shapes,input_dtypes,output_shapes,output_dtypes,attributes,input_data_ranges,precision_tolerances,absolute_precision,soc_series,dyn_input_shapes,output_inplace_indexes,remark
my_op_pure_fp16,my_op,"((128,64),(128,64))","('float16','float16')","((128,64),)","('float16',)",,"((-1,1),)",,,Ascend910B,,"","separate pure output"
my_op_ref_fp32,my_op,"((32,128),)","('float32',)","((32,128),)","('float32',)",,"((-1,1),)",,,Ascend910B,,"(0,)","in-place output (same name as input)"
```

## 运行

将 TTK 根目录和依赖加入 `PYTHONPATH`，在套件目录执行 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 check_golden_equivalence.py --case 用例名`。单例依次检查原始类型、TTK 提升后的类型、设备视图和特殊判据。通过后仍须用下方命令跑全量。

预生成分核计划的套件还包含 `device_cores.py` 和 `device_cores.json`。在目标机器上用 `python3 device_cores.py 0` 查询设备 0 的实际核数。换机后若核数有变，按交付说明重新生成计划及 CSV。

运行前按 skill 的 TTK 参考检查环境及补充依赖。

```bash
# 1) 构建并安装算子包（假设 .run 已生成）
source <cann>/set_env.sh
mkdir -p <prefix>/opp
<run_pkg> --install --quiet --install-path=<prefix>/opp

# 2) 全量 TTK（CPU 门禁 + ACLNN + GEIR -b + 结果判定）
CUSTOM_OPP=<prefix>/opp/vendors/<vendor> \
TTK_REPO=<ops-test-kit> \
TTK_DEPS=<按需指定补充依赖目录> \
bash <op_dir>/ttk/run_ttk.sh

# 3) 非法输入时应按主流程逐例隔离（C++ 或直接调用安装包 API 的脚本），
#    不能由 TTK 的合法用例替代；跨链路 Python JIT/ACLNN 对照不属于本套件强制项。
```

`run_ttk.sh` 每次新建 `ttk/results/<timestamp>_<pid>/`，输出
`env.log`、`ttk_info.log`、`aclnn_result.csv`、`geir_result.csv`、`check.log`
等。设置 `GEIR_ARGS="-d"` 时分别执行静态和动态模式，另存 `geir_dynamic_result.csv`。
逐项查看 `check.log`，验收要求见
[references/ttk.md](../../references/ttk.md)。

## 适配清单

- 在 `golden.py` 中替换示例资产文件名、函数签名、输入构造、参考值和精度判据。默认保留生成的注册字典，也支持 TTK 官方类名约定。
- 在 `check_golden_equivalence.py` 适配区填写 `make_test_case`、`aclnn_args`、`geir_args` 和 `compare_outputs`。
  两路输入张量槽不一致时，还需在 `aclnn_expected_inputs` 中核对转成属性的输入，并按 ACLNN 的顺序返回预期张量。
  两路公开输出不同或顺序不同时，在 `expected_for` 中按安装头和图原型分别映射参考值，逐路核对全部公开输出。
  `aclnn_args` 额外返回 C 形参中按顺序展平的输入张量引用（包含原地输出和可选空槽），
  供检查器按 TTK 方式处理原地修改以及返回值回写。非手动通路使用独立缓冲区，
  `customize_inputs` 必须生成原测试输入。需要预置数据时使用 CSV 手动文件。
  ACLNN 手动文件若初始化纯输出，另返回按形参顺序展平的全部张量引用，供门禁装载其视图。
  检查器按每行的 `api_name` 或 `op_name` 加载插件。自定义 `compare` 时，字节计数判据填写
  `expected_byte_differences`，其他输出在 `set_rejected_output` 中按原判据逐项构造反例。
  原测试有自定义精度规则时，`compare_outputs` 调用随包原精度函数，返回差异说明列表。

`ttk kernel` 不适用于 PyPTO-Pro Python kernel；`ttk e2e` 仅在有独立 torch
扩展绑定时使用。
