# PyPTO-Gym 构建与测试指南

## 构建与安装

构建参数、产物目录、安装与卸载见[构建设计](build-design.md)。普通构建生成完整源码包和 wheel。添加 `--pkg-type run` 后，同一份 wheel 会用于生成 CANN 安装包。轻量 PyPI 发布使用 `--wheel-url`。

### 算子目录契约

新增算子需满足以下结构；加入 `.run` 的 `ALL` 发布范围时，还需将相对于 `ops/pro` 的算子目录加入 `ops/pro/build_ops.yaml`。
显式使用 `--ops <op_name>` 可直接选择符合构建约定的算子。

```bash
ops/<paradigm>/<network>/<op_name>/
├── CMakeLists.txt           # 算子级 dispatcher（模板化，无需修改）
├── op_host/
│   ├── CMakeLists.txt       # 调用 require_pypto_pro / add_modules_sources 等
│   ├── <op>_def.cpp         # 算子定义（输入/输出/属性）
│   ├── <op>_tiling.cpp      # tiling 计算
│   ├── <op>_tiling.h        # TilingData 结构（须与 kernel dataclass 字节对齐）
│   └── <op>_infershape.cpp  # shape 推导
├── op_kernel/
│   └── <op>.py              # PyPTO kernel（唯一 @pl.jit）
└── tests/
    ├── CMakeLists.txt       # 测试侧构建入口（仅 ENABLE_TESTS）
    ├── aclnn_bridge/        # pybind11 桥（可选；aclnn 模式）
    ├── assets/              # golden/常量/期望构造（文件名带算子前缀）
    └── test_*.py            # 用例
```

**关键约束**：

- 每个入口文件仅允许一个 `@pl.jit` kernel
- `@pl.jit` 必须带 `tiling_key=` schema（binary 交付硬要求）
- `TilingData` 字段名/顺序/类型必须与 kernel dataclass 严格一致（构建期自动校验）
- tiling 参数必须是 kernel 的最后一个参数

## 2. 测试

### 2.1. 两种执行模式

算子测试支持同一组用例、同一组 golden 在两种模式下执行，通过 `pytest --mode` 切换：

| 模式            | 调用链                                                                                                                         | 依赖                       | 适用                              |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------- | --------------------------------- |
| `jit`（默认） | `op_caller.get_op_caller("<op>")` → import `op_kernel/<op>.py` 宿主入口 → 首次调用 JIT 编译 kernel                       | 源码树 + CANN + pypto_pro  | 开发调试、改 kernel 后快速验证    |
| `aclnn`       | `op_caller.get_op_caller("<op>")` → import `aclnn_bridge_<op>.so` → `dlopen` `libcust_opapi.so` → 调 C++ aclnn 接口 | 预编译桥 + 已安装的 run 包 | 验证 run 包安装后的二进制复用链路 |

两种模式共用：

- 用例：`ops/<...>/<op>/tests/test_*.py`
- golden/常量/期望构造：`ops/<...>/<op>/tests/assets/`
- 调用 helper：`ops/<...>/<op>/tests/<op>_call.py`
- 调用适配：`tests/common/op_caller.py`（`pytest.ini` 的 `pythonpath` 引入）
- 路径注入：根 `conftest.py` 集中处理（`tests/`、`tests/assets/`、`../op_kernel/`），用例文件不写 `sys.path`

当前 flex_attention 的 `test_flex_attention.py` 支持双模式；`test_flex_attention_matrix.py`、`test_flex_attention_perf.py`、`test_flex_attention_prefill.py` 目前仅 JIT 模式。

### 2.2. 运行 JIT 模式

以下命令均在仓库根目录执行（`pytest.ini` 所在目录）；无需构建测试桥，直接运行：

```bash
# 单文件
pytest ops/pro/experimental/flex_attention/tests/test_flex_attention.py --mode jit -q

# 整个算子测试目录（含 matrix/perf/prefill，均为 JIT）
pytest ops/pro/experimental/flex_attention/tests --mode jit -q
```

### 2.3. ACLNN 测试

通过 `build_ci.py --stest-mode aclnn --stest` 构建测试桥、安装产物并执行测试。已有编译阶段的 `.run` 时，传入 `--stest-pkg /path/to/package.run` 可复用它。

### 2.4. 测试目录约定

```text
ops/<...>/<op>/tests/
├── CMakeLists.txt          # 测试侧构建入口(仅 ENABLE_TESTS)
├── aclnn_bridge/
│   ├── CMakeLists.txt      # gym_add_aclnn_bridge(<op>)
│   └── aclnn_bridge_<op>.cpp
├── assets/
│   ├── <op>_golden.py      # 参考实现/期望构造
│   ├── <op>_mask_specs.py  # 数据规范(按需)
│   └── <op>_kernel_consts.py
├── <op>_call.py            # 用例共享调用 helper
└── test_*.py
```

导入约定：`assets/` 目录整体在 `sys.path` 中，使用**带算子前缀的顶层模块名**（如 `from flex_attention_golden import ...`），避免多算子同 session 时模块名冲突。

### 2.5. 一键 stest

```bash
python3 build_ci.py --ops mega_mhc --stest
python3 build_ci.py --pkg-type run --ops mega_mhc --stest
python3 build_ci.py --pkg-type run --ops mega_mhc --stest --stest-pkg /path/to/package.run
```

`--stest-mode` 支持 `auto`、`jit`、`torch` 和 `aclnn`。测试产物目录见[构建设计](build-design.md)。

### 2.6. 测试 FAQ

**Q: `--mode aclnn` 报 `pybind11 bridge dir not found`？**
A: 先按 §2.3 构建 `aclnn_bridge_<op>.so`，或用 `--aclnn-lib-dir` 指向实际目录。

**Q: aclnn 模式报 `libcust_opapi.so not found`？**
A: 确认已安装 run 包并 `source .../vendors/pypto_gym/bin/set_env.bash`，检查 `ASCEND_CUSTOM_OPP_PATH`。

**Q: `pytest` 退出码 139 / teardown core dump？**
A: torch_npu 退出阶段噪音，用例结果已输出；以日志中的 passed/failed 为准。

**Q: 只跑某个用例？**
A: `pytest <test_file> -k <case_name> --mode jit|aclnn`；先用 `--collect-only` 确认用例名。
