# PyPTO-Gym 构建设计

## 快速开始

在仓库根目录执行以下命令。先加载目标 CANN 环境，准备 CANN 9.2.1 或兼容版本的 `op_build`、`asc_opc`、`bisheng`，以及系统 CMake 3.18.4 以上、Python 3.9 以上、可导入的 `pypto_pro` 和 PyYAML。使用 `build_ci.py` 还需安装 Python 的 `build` 包，构建入口启动时会校验其版本（>=1.0.3）。默认在当前 Python 环境构建，需预先安装 setuptools 等构建依赖。安装校验使用 `readelf`，检测到绝对 RPATH/RUNPATH 时需要 `patchelf`。普通交付构建可以在无 Torch 的环境中完成，ACLNN 测试桥构建和上板测试有各自的运行依赖。

```bash
# 清理当前工作目录的 build/ 和 build_out/，构建三种产物
python3 build_ci.py -c --soc 950

# 只交付源码包和 wheel，使用 setuptools 的默认平台标签
python3 build_ci.py --pkg-type none

# 指定算子，使用默认的 manylinux2014 标签和 .run 封包
python3 build_ci.py --ops mega_mhc

# 生成 DEB / RPM / 全部包（rpm 需要系统已安装 rpmbuild）
python3 build_ci.py --pkg-type deb
python3 build_ci.py --pkg-type rpm
python3 build_ci.py --pkg-type all
```

`950` 和 `ascend950` 都表示当前支持的目标 SoC，CMake 参数和 wheel 输出目录使用 `ascend950`。省略 `--ops` 或指定 `--ops ALL` 时读取发布清单，其中的路径相对于 `ops/pro`。也可以用 `--ops` 传入逗号分隔的算子目录名，直接选择符合构建约定的算子。 [算子发布清单](../ops/pro/build_ops.yaml)

`--build-type` 默认是 `Release`，可传 `Debug`、`RelWithDebInfo` 或 `MinSizeRel`。`--asan` 和 `--ubsan` 配置 Host 构建，`-j` 控制并发，`--timeout` 约束整次构建与测试，`--isolation` 启用 Python 包构建隔离。第三方缓存目录依次取 `--cann-3rd-lib-path`（别名 `--third-party-path`）、`CANN_3RD_LIB_PATH`、仓库的 `third_party/`，可复用 cann-cmake 和 Makeself 等依赖。 [构建入口](../build_ci.py)

## 产物与版本

以下是 x86_64 上默认构建的产物。测试安装树仅在运行对应安装形态的 `--stest` 时生成。

```text
build_out/
├── sdist/pypto_gym-0.1.2.tar.gz
├── bdist/ascend950/pypto_gym-0.1.2-py3-none-manylinux2014_x86_64.whl
├── cpack/
│   ├── cann-950-pypto_gym_9.3.0_linux-x86_64.run
│   ├── cann-950-pypto_gym_9.3.0_linux-x86_64.json
│   ├── cann-950-pypto_gym_9.3.0_linux-x86_64.deb   # --pkg-type deb/all
│   └── cann-950-pypto_gym_9.3.0_linux-x86_64.rpm   # --pkg-type rpm/all
├── sdist_pypi/                                       # --wheel-url <url>（发布模式）
│   ├── pypto_gym-0.1.2.tar.gz
│   └── wheel_manifest.json
└── tests/
    ├── ascend950/whl/
    └── ascend950/run/cann/python/site-packages/
```

源码包与 wheel 共享 `pyproject.toml` 中的 Python 项目版本，目前为 `0.1.2`。`.run`/`.deb`/`.rpm` 使用 `version.cmake` 中的 CANN 组件版本，目前为 `9.3.0`，内嵌 wheel 的版本仍取自 Python 项目；三种包共用同一个 wheel 和 `version.info`。 [Python 项目版本](../pyproject.toml) · [CANN 组件版本](../version.cmake)

Wheel 文件名使用标准的 Python、ABI 和 Host 平台标签。`py3-none` 表示交付物中没有绑定到某个 CPython ABI 的预编译扩展。构建通过 `BinaryDistribution.has_ext_modules()` 强制平台相关 wheel，再由 `Py3NonePlatformWheel` 覆盖为 `py3-none-<plat>`；Torch 绑定层不在 wheel 内编译，而是在首次调用时 JIT 编译。Host 架构体现在平台标签中，SoC 体现在 `bdist/<soc>/` 和 wheel 内 vendor 的 `build_info.json` 中。对于同一版本和 Host 平台的不同 SoC，CI 收集产物时保留 SoC 子目录：直接复制 `build_out/{sdist,bdist,cpack}`，因此同名 wheel 可共存于不同 `bdist/<soc>/`。 [CI 收包脚本](../.gitcode/scripts/compile.sh)

默认的封包流程（`.run`/`.deb`/`.rpm`）要求 wheel 使用 `manylinux2014_<arch>`。构建入口会拒绝与该标签冲突的 `--plat-name`，封包与安装脚本依靠该标签定位 wheel。`--pkg-type` 是唯一的封包格式开关，可选 `run`（默认）、`rpm`、`deb`、`all` 或 `none`；`none` 由 `build_ci` 直接短路，不传给 CMake，也不再保留 `--no-package-run`。使用 `--pkg-type none` 时跳过所有封包，省略 `--plat-name` 会得到 setuptools 的默认标签，例如 `linux_x86_64`，也可显式指定 `manylinux2014`、`manylinux_2_24` 或 `manylinux_2_28`。`rpm` 需要系统提供 `rpmbuild`。标签设置只控制产物标记，发布前仍需在符合该标签基线的环境中构建并验证二进制依赖。

## 构建流程

1. `build_ci.py` 一次调用先执行一次 `python -m build --sdist`，再为每个目标 SoC 从当前源码树执行 `python -m build --wheel`。产物直接写入 `build_out/`，不使用临时暂存目录；`build_packages()` 在入口处统一删除 `build_out/`，子步骤只负责创建自己的目录，因此 `_find_artifact` 始终只看到本轮产物，增量构建也不会保留历史包。`build/`、`build_out/` 以调用 build_ci 时的当前目录为基准；每个 SoC 的中间目录都收敛在 `build/<soc>/` 下，只分 `build/`（pip build：CMake、setuptools 暂存、PyPTO codegen）和 `cpack/` 两个阶段，因此可以从任意目录执行，也支持一次调用构建多个 SoC。源码树只保留 egg-info 等 setuptools 元数据。CI 以 Job 级隔离保证同一 checkout 上不会并发执行构建，build_ci 不再对源码树加锁。源码包包含独立构建需要的源码、配置和脚本，具体收集范围由 `MANIFEST.in` 控制。 [构建入口](../build_ci.py) · [源包清单](../MANIFEST.in)
2. setuptools 的 `build_ext` 调用 CMake，在 `build/<soc>/build/temp.<plat>-<cache>/` 执行配置和编译（即 setuptools 的 `build_temp`）。configure 通过 `-DPython3_EXECUTABLE` 固定为 build_ci 的解释器，prepare.sh 的二次构建继续透传，不受 PEP 517 隔离环境影响。算子选择与工具链检查完成后，CMake 准备 Host 定义、tiling 和 shape 推导，调用 `op_build` 生成接口与元数据，并通过 PyPTO 和 CANN 编译工具离线构建目标 SoC 的设备侧 kernel。选中算子包含 AICPU 源码时，也构建相应产物。 [setuptools 构建入口](../setup.py) · [CMake 入口](../CMakeLists.txt) · [算子编译逻辑](../cmake/func.cmake)
3. CMake 将 `pypto_gym` 组件直接安装到 setuptools 的 `build_lib`（build_ci 下为 `build/<soc>/build/lib.<plat>-<cache>/`）。安装布局固定为 wheel 布局：`GYM_VENDOR_DEST=pypto_gym/_opp/vendors/<vendor>`、`GYM_PY_ENTRY_DEST=pypto_gym`，不再有 run-layout 开关。其中 `pypto_gym/_opp/vendors/pypto_gym/` 包含 ACLNN 接口、Host 库、设备 kernel 和元数据，`pypto_gym/_bindings/` 聚合选中算子的绑定清单、C++ 源码和 Python 前端。Python `.py` 由 setuptools `build_py` 负责；`CustomBuild` 在 `build_py` 之前清空 `build_lib`，`CMakeBuild` 在 configure/build 前只清理生成物（`_opp`、`_bindings/frontends`、`operators.json`、`csrc/*.cpp`），CMake 侧只安装 `gym_aclnn.h` 和非 Python 生成物，避免失败轮次、上一轮或其它 SoC 的残留经合并安装进入 wheel；`Py3NonePlatformWheel` 在打包前清空 `bdist_dir`，`CustomEggInfo` 删除旧 egg-info 后重建。wheel staging 完成后，setuptools 扫描 install prefix 下的 ELF 并清理绝对 RPATH/RUNPATH 条目，保留 `$ORIGIN` 等相对条目。最终 wheel 的 `RECORD` 由 setuptools 生成。 [Python 安装规则](../python/CMakeLists.txt) · [ELF RPATH 处理](../setup.py)
4. 默认继续在 `build/<soc>/cpack/` 配置 CPack。`build_ci` 在进入该阶段前直接读取 wheel ZIP 内的 `build_info.json`（不展开 wheel），校验 `soc_version` 与当前 SoC 一致；CMake 走 `CMakeLists.txt` 的独立提前返回分支，不进入算子编译图，只收集安装脚本、`version.info` 与 wheel；wheel 构建本身不配置 CPack。CMake 的打包分支只作为 `build_ci` 的内部实现，默认信任 `build_ci` 传入的 `WHL_FILE_PATH`、`ASCEND_COMPUTE_UNIT` 和 `PACKAGE_TYPE`，不再重复做路径、文件名或 SoC 校验；手工调用 CMake 打 run/deb/rpm 不是受支持入口。打包总开关沿用 `ENABLE_FEATURE_PACKING_WHL_INTO_RUN`，实际格式由 `PACKAGE_TYPE` 决定。`--pkg-type` 映射到 CPack 的 External（`.run`）、DEB、RPM 或 `all` 组合生成器；同一套 CMake install 规则生成各格式载荷，DEB/RPM 再由 `scripts/package/pypto_gym/rpm_deb/` 的钩子完成 wheel 安装、元数据写入和卸载清理。同一个 wheel 可直接安装，也可经任一包格式安装。这一阶段只封包，Host 库和设备 kernel 复用前面的编译结果。 [CPack 规则](../cmake/package.cmake) · [wheel SoC 校验](../build_ci.py)

### 输出目录与清理职责

build_ci 只按阶段区分 `build/<soc>/build/`（pip build）和 `build/<soc>/cpack/`。setup.py 用 `GYM_BUILD_BASE_DIR` 设置 setuptools 的 `build_base`，setuptools 再派生 `temp.<plat>-<cache>/`（CMake binary dir）、`lib.<plat>-<cache>/`（CMake install prefix）和 `bdist.<plat>/`（wheel 暂存）。CMake 的缓存、`prepare_build`、`autogen`、`impl`、`binary`、`pypto_work` 都在 `temp.*` 内；ACLNN 测试桥属于测试产物，输出到 `temp.*/tests/`，由 build_ci 发现。直接使用 PEP 517（不经过 build_ci）时，setuptools 仍使用源码树的默认 `build/`。

| 路径 | 产生者 | 清理时机 |
| --- | --- | --- |
| `build_out/sdist/` | `python -m build --sdist` | `build_packages()` 启动时统一删除 `build_out/`；`build_sdist()` 只创建目录 |
| `build_out/bdist/<soc>/` | `python -m build --wheel` | `build_packages()` 启动时统一删除 `build_out/`；`build_bdist()` 只创建目录 |
| `build_out/cpack/` | CPack/Makeself、DEB、RPM | `build_packages()` 启动时统一删除 `build_out/`（增量构建也不保留历史包）；按 `cann-<chip>-*.{run,deb,rpm}` 定位；仅 `.run` 的原始 `pypto_gym-<ver>-linux.json` 改名为与包同名，DEB/RPM 不处理 manifest |
| `build_out/tests/<soc>/run/cann/` | `.run --run --pylocal` 测试安装 | `build_packages()` 启动时随 `build_out/` 一起删除 |
| `build_out/sdist_pypi/` | `build_ci.py --wheel-url <url>…`（发布模式） | 普通构建启动时随 `build_out/` 一起删除；发布模式只生成轻量 sdist 和 `wheel_manifest.json` |
| `build/<soc>/build/lib.<plat>-<cache>/pypto_gym/` | setuptools `build_py` + CMake install | `CustomBuild` 在 `build_py` 前清空 `build_lib`；`CMakeBuild` 只清理生成物；成功构建后保留供检查 |
| `build/<soc>/build/bdist.<plat>/` | `bdist_wheel` | `Py3NonePlatformWheel.run()` 起始清理；成功后 setuptools 自身删除 `wheel/` 子目录 |
| `build/<soc>/build/temp.<plat>-<cache>/` | CMake（`build_temp`） | 承载 CMake 缓存、`prepare_build`、`autogen`、`impl`、`binary`、`pypto_work`；随 `-c` 清理 |
| `build/<soc>/build/` | setuptools + CMake | `lib.*`/`bdist.*`/`temp.*` 并列；随 `-c` 清理 |
| `build/<soc>/build/temp.<plat>-<cache>/pypto_work/` | PyPTO codegen（经 `ASCEND_WORK_PATH`） | 承载 codegen 的工作目录，按 SoC/阶段隔离；随 `-c` 清理 |
| `build/<soc>/build/temp.<plat>-<cache>/tests/` | ACLNN 测试桥（CMake 输出） | 测试专用，不安装进 wheel/run；build_ci 按 `temp.*` 发现该目录；随 `-c` 清理 |
| `pypto_gym.egg-info/` | `egg_info` | `CustomEggInfo.run()` 起始删除并重建 |
| `build/<soc>/build/`、`build/<soc>/cpack/` | setuptools/CMake、CPack | `-c` 或 CI 预删 |

`_find_artifact()` 要求输出目录中匹配模板的文件恰好一个。直接输出到 `build_out/` 后，若版本、平台标签或 CANN 版本变化而旧产物未清理，构建会显式报错而不是猜测；CI 在调用 build_ci 前删除 `build/`、`build_out/` 即可满足该契约。

构建时间戳沿用 PyPTO 的 `tagInfo` 约定。外部 CI 传入诸如 `ci_nightly_20261212_103015123_build` 的值，构建使用下划线分段中的 `[-3:-1]` 提取日期和时间。缺少可提取的段时，`BuildCtrl.__init__` 用 UTC+8 的当前时间生成 `pypto_YYYYMMDD_HHMMSSmmm_build`。同一次调用将这个 `tagInfo` 传给源码包、wheel 和 CPack，Python 包的 `.dist-info/custom_metadata.json` 与 CANN 的 `version.info` 因此记录相同的时间戳。封包前会重新生成版本信息，避免增量构建沿用旧值。 [时间戳传递](../build_ci.py) · [Python 构建元数据](../setup.py)

### 直接从源码构建

PEP 517 入口也可独立使用。开发者可直接构建源码包、从仓库安装，或使用 editable 安装。

Python 包配置位于 `pyproject.toml` 的 `[tool.setuptools]`：`package-dir = {"" = "python"}`，`packages` 为 `pypto_gym` 与 `pypto_gym._loader`，`include-package-data = false`，`zip-safe = false`；源码构建时，`setup.py` 负责 CMake 构建、命令注册和动态 license 字段。

```bash
python3 -m build --sdist
python3 -m pip install --no-build-isolation .
python3 -m pip install --no-build-isolation -e .
```

Editable 安装将编译产物落在源码树的 `python/pypto_gym/`。pip 卸载会移除可编辑安装入口，生成文件仍属于源码树。`setup.py` 注册了 `editable_wheel` 和 `develop` 命令，显式标记 editable 模式；该模式下 CMake binary dir 回退到源码树 `build/editable/`，install prefix 为 `python/`。Python 源码由 editable wheel 直接指向源码树，CMake 只安装 `gym_aclnn.h`、`_opp`/绑定生成物以及 `ops` 下的算子源码镜像；预清理会删除 `_opp`、`_bindings/frontends`、`ops`、`operators.json`、`csrc/*.cpp`，不删除 Python 源码。

直接使用 PEP 517 时，wheel 构建同样会在 `setup.py` 中清空 `build_lib`、清理生成物、`bdist_dir` 和旧 egg-info，因此不依赖 build_ci 也能保证 wheel 内容只来自本轮源码与安装结果。

## 安装与卸载

直接安装 wheel 时，pip 将 Python 入口、CANN vendor 和绑定源码安装进当前环境。

```bash
python3 -m pip install build_out/bdist/ascend950/pypto_gym-*.whl
python3 -m pip uninstall pypto-gym
```

`.run` 使用 CANN 公共安装框架（filelist 驱动的文件拷贝/删除引擎），安装布局与 pypto 一致：`--install-path` 指向 Ascend 顶层目录，`version.info` 的 `version_dir` 决定版本层（当前为 `cann`），实际安装根为 `<install-path>/cann`；如果传入的路径本身已经是版本目录（存在 `share/info` 或 `var/ascend_package_db.info`），会剥离版本层。未传 `--install-path` 时，root 用户默认 `/usr/local/Ascend`，普通用户默认 `$HOME/Ascend`。安装器支持 `--run`/`--full`/`--devel`、`--upgrade`、`--uninstall`、`--check`、`--install-for-all`、`--docker-root` 和 `--pylocal`。默认将 wheel 安装到 Python 默认 site-packages；`--pylocal` 时安装到 `<install-root>/python/site-packages`，便于自定义路径或测试隔离。root 安装会自动启用 install-for-all。安装过程写入 `ascend_install.info`、`version.info`、`scene.info` 和 `filelist.csv`，卸载按 filelist/RECORD 精确清理；`--check` 会执行版本依赖检查，缺少 driver 信息时告警跳过。wheel 位于 `<install-root>/<arch>-linux/lib64/`，vendor 随 Python 包安装，系统 OPP 目录里的其他组件保持独立。 [安装与卸载脚本](../scripts/package/pypto_gym/scripts/)

```bash
bash build_out/cpack/cann-950-pypto_gym_*.run --run
bash build_out/cpack/cann-950-pypto_gym_*.run --run --pylocal --install-path=/path/to/Ascend
bash build_out/cpack/cann-950-pypto_gym_*.run --check --quiet
bash build_out/cpack/cann-950-pypto_gym_*.run --upgrade --install-path=/path/to/Ascend

# 两种等效的自定义路径卸载入口，选用其中一种
bash build_out/cpack/cann-950-pypto_gym_*.run --uninstall --install-path=/path/to/Ascend
bash /path/to/Ascend/cann/share/info/pypto_gym/script/uninstall.sh
```

安装器同时支持 `--docker-root` 容器安装和 `--quiet` 非交互模式；`cleanup.sh` 在执行递归删除前会校验系统目录、家目录、路径深度和 `share/info/pypto_gym` 安装标记。公共安装引擎的 `--copy_all` 会先对当前目录递归 `chmod` 再整体拷贝，因此 `run_pypto_gym_install.sh` 显式切到 payload 根目录后再调用引擎；这样即使从任意目录直接执行 `install.sh`，也不会改动调用方目录的权限。 [安装与卸载脚本](../scripts/package/pypto_gym/scripts/)

DEB/RPM 包由 CPack 安装到 `/usr/local/Ascend/cann-<CANN 版本>`，布局与 pypto 一致。安装钩子从 `<arch>-linux/lib64/` 取 wheel，`pip install` 到 Python 默认 site-packages，写入 `ascend_install.info`（`PyPTO_GYM_Install_Path_Param` 指向 `/usr/local/Ascend`）和 `cann_uninstall.sh`，并登记 `EngineeringCommon|pypto_gym`、`PyptoGymSo|pypto_gym`、`pypto_gym|pypto_gym` 模块记录；卸载钩子执行 pip uninstall 并清理元数据。`postinst`/`prerm` 由 cann-cmake 的公共打包器自动拼接 `scripts/package/pypto_gym/rpm_deb/` 下的自定义钩子。

```bash
sudo dpkg -i build_out/cpack/cann-950-pypto_gym_*.deb
sudo dpkg -r cann-950-pypto_gym
sudo rpm -ivh build_out/cpack/cann-950-pypto_gym_*.rpm
sudo rpm -e cann-950-pypto_gym
```

RPM 生成依赖系统安装 `rpmbuild`；DEB 依赖 `dpkg-deb`。两种格式都不包含 AICPU 产物，也不在安装阶段预热 Torch 绑定。

### 与 pypto 打包规范的对应关系

CANN 的 run/deb 包参数、XML 路径和安装目录有固定规范。gym 以 pypto 为基线做包名归一化迁移，保持以下结构一致：

- `scripts/package/pypto_gym/scripts/` 与 pypto 同名脚本一一对应；归一化后仅差 AICPU tar 处理、安装后预热，以及 `run_pypto_gym_install.sh` 中防止误 chmod 调用方的 payload 根目录切换。
- `pypto_gym.xml` 对齐 `pypto.xml` 的 `dst_path="pypto_gym"`、`check_features=true`、`version.xml` 引用、`block_info`、`share/info` 目录和脚本清单；只删除 AICPU 的 `opp/.../aicpu` 目录及可选 tar 文件。
- `scripts/package/module/ascend/` 提供 `EngineeringCommon`、`EngineeringFiles`、`PyptoGymBin`、`PyptoGymInc`、`PyptoGymSo` 五个 module XML。`EngineeringCommon` 负责创建 `cann/bin`、`cann/lib64` 等 common 软链；`PyptoGymSo` 声明 `<arch>-linux/lib64/pypto_gym-*.whl`；`PyptoGymInc`/`PyptoGymBin` 保留 devel 安装类型占位。
- `rpm_deb/custom_postinst.sh`、`custom_prerm.sh` 与 pypto 一致，负责 wheel 安装、`ascend_install.info`、`cann_uninstall.sh` 和模块 DB 记录；`Install_Path_Param` 记录 Ascend 顶层目录，由 uninstall 逻辑再拼回版本目录。
- `MANIFEST.in` 递归收集 `scripts/package/` 下的 `*.sh`、`*.bash`、`*.xml`、`*.info`，因此 module XML 与 rpm/deb 钩子会进入 sdist。

不迁移的 pypto 内容仅限：AICPU tar 备份/恢复与 `sign.xml`、安装后 Torch 绑定预热，以及 `scripts/` 顶层的开发/CI 检查脚本（`check_log_spec.py`、`check_slice_spacing.py`、`oat_check.sh` 及其测试）。gym 不再提供 `set_env.bash`；自定义路径安装通过 `--pylocal` 和 `PYTHONPATH=<install-root>/python/site-packages` 使用。

## 运行时接口

### Vendor 发现与 ACLNN

`import pypto_gym` 会探测 vendor，此时 Torch 仍是惰性加载的。探测按以下优先级进行，各候选目录通过 `op_api/lib/libcust_opapi.so` 验证。命中后将 vendor 放到当前进程的 `ASCEND_CUSTOM_OPP_PATH` 最前面。

1. Python 包内的 `_opp/vendors/pypto_gym/`。
2. `ASCEND_CUSTOM_OPP_PATH` 中的目录，包含目录本身及其 `pypto_gym` 子目录。
3. `ASCEND_OPP_PATH/vendors/pypto_gym/`，未设置 `ASCEND_OPP_PATH` 时用 `ASCEND_HOME_PATH/opp` 推导 OPP 路径。

`pypto_gym.vendor_path()` 返回解析后的 vendor 绝对路径，未找到时返回 `None`。直接安装 wheel 的 C++ 消费方可用该入口定位 vendor，再为自己的进程设置 `ASCEND_CUSTOM_OPP_PATH` 并加载 ACLNN 库。 [Vendor 发现与 Python 接口](../python/pypto_gym/__init__.py)

### 安装后的算子源码入口

wheel 同时提供 JIT 使用的算子源码镜像：

```text
pypto_gym/ops/pro/<model>/<op>/
├── __init__.py
├── op_kernel/           # 如源码中存在
│   └── <op>.py
└── op_kernel_aicpu/     # 如源码中存在
    └── ...
```

CMake 为选中的 `ops/pro` 算子保留源码目录层级，原样安装叶子和所需上层目录的 `__init__.py`。导入具体算子依赖运行环境中的 `torch`、`torch_npu` 和 `pypto_pro`。

`build_ci` 为每个 Pro 算子的 JIT pytest 进程设置 `GYM_TEST_OP_MODULE=pypto_gym.ops.pro.<model>.<op>`。`op_caller` 从匹配的安装态模块解析入口。

### Torch 自定义算子

算子有 Torch 绑定时，构建收集其 C++ 绑定源码和前端，并将算子名写入 `_bindings/operators.json`。算子没有绑定时，仍会交付 ACLNN 库。绑定收集按选中算子自动进行，不设全局开关：只要算子存在 `torch_extension/` 就打包对应材料，没有则只交付 ACLNN。旧版本通过 `__all__` 或 `dir()` 枚举算子，现可使用 `get_ops()`。属性调用与 Torch dispatcher 的入口延续原有用法。

| 入口 | 行为 |
| --- | --- |
| `pypto_gym.get_ops()` | 返回有 Torch 绑定的算子名，按名称排序 |
| `pypto_gym.get_ops(name)` | 返回可调用入口，清单中缺少该算子时返回 `None`。解析已有算子时，编译或加载失败会向调用方报告 |
| `pypto_gym.<op>(...)` | 属性访问时惰性加载绑定，随后执行算子 |
| `pypto_gym.load()` 或 `load(name)` | 注册全部或指定绑定，随后可调用 `torch.ops.pypto_gym.<op>(...)` |
| `pypto_gym.prewarm()` 或 `prewarm([name, ...])` | 提前编译绑定并填充缓存，适用于镜像构建或应用启动 |

> 遗留需求：wheel 还需补充 **CLI 预热入口**，支持安装后直接调用，一次性编译所有 `torch.ops.pypto_gym` 自定义算子并填充 JIT 缓存。CLI 形式（例如 `python -m pypto_gym ...`）待定，当前暂不实现，仅保留 Python API `pypto_gym.prewarm()`。

首次加载需要匹配的 `torch`、`torch_npu` 和 CANN，以及 g++（GCC 9.4.0 或以上）与 ninja。通过 Torch C++ extension 加载器以 `is_python_module=False` 构建并注册 C++ 算子。运行时 JIT 编译的是 Torch 与 ACLNN 之间的绑定层，设备 kernel 已在交付构建时离线编译。

缓存位于 `${XDG_CACHE_HOME:-$HOME/.cache}/cann/pypto_gym/` 下，按 Gym 版本、构建时间戳、Torch 版本、torch_npu 版本、CANN 路径标识及 Host 架构隔离。`XDG_CACHE_HOME` 为绝对路径时生效。CANN 路径按 `CANN_PATH`、`ASCEND_HOME_PATH`、`ASCEND_OPP_PATH` 的父目录解析。同一算子的缓存编译有文件锁，部署前预热需要使用生产环境对应的依赖和缓存。 [绑定加载与缓存逻辑](../python/pypto_gym/_loader/)

## 上板测试

`--stest` 优先安装并测试本轮生成的 `.run`；只生成 DEB/RPM 或配合 `--pkg-type none` 时，直接安装本轮 wheel。`build_ci` 在构建前先做单 SoC、算子测试目录和 `torch` 绑定预检，避免完整构建后才发现参数错误；`build_packages()` 收集每个 SoC 的 `(soc, wheel, run)`，再由 `tests_package()` 统一安装和测试。`.run` 测试安装使用 `--run --pylocal --install-path=build_out/tests/<soc>/run`，从 `<install-path>/cann/python/site-packages` 加载。每轮构建先清空 `build_out/`，以免上轮产物混入本轮打包结果。默认模式为 `auto`，按已安装的绑定清单逐个算子选择测试接口。有 Torch 绑定的算子走 Torch，其余算子走 ACLNN。两种交付形态使用同一规则。

| `--stest-mode` | 测试调用路径 |
| --- | --- |
| `auto` | 根据算子是否有 Torch 绑定选择 Torch 或 ACLNN |
| `torch` | 只走 Torch 自定义算子，选中算子缺少绑定时提前报错 |
| `aclnn` | 通过测试桥调用已安装产物的 `libcust_opapi.so` |
| `jit` | 通过 `GYM_TEST_OP_MODULE` 从安装后的 `pypto_gym.ops...` 加载 Pro 算子入口 |

```bash
# 从源码测试 kernel，直接运行 pytest，无需先打包
pytest ops/pro/deepseek_v4_1/mega_mhc/tests/test_mega_mhc.py --mode jit -q

# 安装本轮 wheel，分别验证有绑定与无绑定的算子
python3 build_ci.py --pkg-type none --ops mega_mhc,atten_epilogue --stest

# 强制通过 .run 安装的 ACLNN 产物运行测试
python3 build_ci.py --ops mega_mhc --stest --stest-mode aclnn -d 0
```

`--stest` 或 `-s` 可带可选的 pytest `-k` 过滤表达式，逗号分隔的多个项按 OR 合并。重复传入 `-d` 时，pytest-xdist 将用例分到多张卡，省略时使用 `TILE_FWK_DEVICE_ID` 或设备 0。产物测试跳过标记为 `jit_only` 的用例。 CI 可传入 `--stest-pkg /path/to/package.run` 复用已构建的安装包，需要 ACLNN 时只编译测试桥。直接运行 pytest 时用 `--mode` 选择 `jit`、`torch` 或 `aclnn`，并自行准备对应的环境和安装产物。 [构建与测试调度](../build_ci.py) · [pytest 配置](../conftest.py) · [测试调用适配](../tests/common/op_caller.py)

ACLNN 测试使用的 pybind11 桥由算子测试目录中的 `gym_add_aclnn_bridge(<op>)` 注册，输出到 CMake binary dir 下的 `tests/ops/pro/aclnn_bridge_common/`。当自动模式需测试无 Torch 绑定的算子，或强制选择 ACLNN 模式时，构建启用 `ENABLE_TESTS` 来编译所需测试桥；该开关完全由 build_ci 的 `GYM_CMAKE_OPTIONS` 传入（普通构建 OFF，aclnn 或 auto 下存在无绑定算子时 ON），setup.py 不再重复默认值。测试桥依赖 Torch 运行库，属于测试产物，不会安装进 wheel 或 `.run`。已有安装产物和测试桥时，也可以在仓库根目录单独运行 ACLNN 测试。使用自定义路径安装的 `.run` 时，通过 `PYTHONPATH=<install-root>/python/site-packages` 指向 `--pylocal` 安装结果。

```bash
pytest ops/pro/deepseek_v4_1/mega_mhc/tests/test_mega_mhc.py \
    --mode aclnn \
    --aclnn-lib-dir build/ascend950/build/temp.linux-x86_64-cpython-312/tests -q
```

三种调用方式共享算子目录下的 pytest 用例及 `tests/assets/` 中的参考数据，调用分派由 `tests/common/op_caller.py` 负责，公共路径由仓库根目录的 `conftest.py` 注入。

## 算子接入

Pro 算子一般放在 `ops/pro/<模型或分类>/<算子>/`。算子级 `CMakeLists.txt` 分派以下构建和测试输入。

| 目录 | 内容 |
| --- | --- |
| `op_host/` | 算子定义、tiling、shape 推导与 Host 源码收集规则 |
| `op_kernel/` | PyPTO kernel。AOT 入口文件只定义一个 `@pl.jit` kernel，声明 `tiling_key`，最后一个参数为 tiling 数据。Host 的 `TilingData` 与 kernel dataclass 字段、顺序和类型需匹配 |
| `torch_extension/` | Torch 绑定的 CMake 登记、C++ 绑定与可选 Python 前端 |
| `tests/` | 用例、参考实现与数据、测试调用适配及可选的 ACLNN 测试桥 |

交付时先用 `--ops <算子目录名>` 验证显式构建，再按需把相对于 `ops/pro` 的路径加入发布清单。`--ops ALL` 交付该清单中的算子。整网图中的静态 kernel 编译是另一条调用链，可参见算子自己的接入记录。 [算子发布清单](../ops/pro/build_ops.yaml) ·

## 发布与多 SoC 分发

当前 CI 交付可重建的源码包、wheel 和 CANN 安装器。Wheel 直接携带 vendor 和绑定源码，`.run` 复用这个 wheel 接入 CANN 安装流程。旧方案曾评估在 wheel 内嵌 `.run`、首次导入时解包和注册 vendor，也对比过 DSL 工具链分别交付 AOT 资源与下游 ACLNN 工程输入的分工。Gym 现行布局让 pip 安装和 CANN 安装共用同一套库、元数据与卸载记录。

未来新增独立 SoC 产物时，`950`、`960` 等值属于设备目标。Wheel 的 build tag 用于排序同一种兼容产物的多个构建，平台 tag 表示 Python 安装器可判定的 Host 兼容性。当前设计把 SoC 放在产物目录和元数据中。分发端可按版本、SoC、Python/ABI 和 Host 平台标签精确选取 wheel，清单记录文件名及 SHA-256。若后续采用多 SoC kernel 合包，需先验证 Host 库、AICPU 及其他共用文件可以在目标之间共享，同时校验各目标的 kernel 与配置都完整。

运行 `build_ci.py --wheel-url <url> [--wheel-url <url> …]` 时，CI 将 URL 列表编码成 JSON 数组，通过子进程环境变量 `GYM_PYPI_WHEEL_URLS` 传给 `python -m build --sdist`。设置该变量后，`setup.py` 注册自定义 `PyPISdist` 命令。空列表或无效配置会使构建失败。

`PyPISdist.run()` 为每个 URL 单独创建临时目录，允许不同 SoC 的 wheel 同名。发布范围由各 wheel 的 `build_info.json` 中的 `soc_version` 决定，`--soc` 只用于普通构建。命令核对项目、版本、标签和核心元数据，将 SoC、下载地址、文件名、大小和 SHA-256 写入 `wheel_manifest.json`。`source_commit` 记录打包轻量 sdist 时仓库的 Git HEAD。

轻量归档只收录清单、`setup.py`、以 `pyproject.toml` 命名的 `pyproject_pypi_sdist.toml`、从首个 wheel 的 `METADATA` 复制的 `PKG-INFO` 和声明的许可证文件。CI 对 `build_out/sdist_pypi/pypto_gym-<version>.tar.gz` 执行 `twine check`，再从归档中取出清单，保存到同一目录。

轻量包以 `build-backend = "setup"` 加载 `setup.py` 的 `build_wheel()`，由 `DownloadWheelInSdist` 选取并下载 wheel。仓库和轻量包的构建环境均声明 `setuptools>=70.1.0` 与 `packaging>=24.0`。仓库仍以 `setuptools.build_meta` 构建完整源码包，产物位于 `build_out/sdist/`。

pip 从 PyPI 安装轻量 sdist 时，后端按 `npu-smi info -m` 探测的芯片（或 `PYPTO_GYM_SOC` 显式指定的目标）和当前解释器的 tags 选取清单中的 wheel，从清单记录的 HTTPS 地址下载并核对字节数、SHA-256、wheel 元数据和 `build_info.json` 的 SoC，再原样交给 pip 安装，用户侧不触发编译。显式目标与本机探测结果冲突、无卡且未指定目标、清单中没有匹配的 wheel 或下载校验失败都会终止安装。各 wheel 先上传到 OBS 的正式地址，`build_ci.py --wheel-url <url>…` 下载这些 wheel 并生成轻量 sdist，下载成功即说明地址可以公开访问，最后才上传轻量 sdist 到 PyPI；pip 的 wheel 缓存不区分 SoC，多 SoC 重新选择目标时需 `--no-cache-dir` 或直接使用清单中的 wheel URL。 [setup.py](../setup.py) · [build_ci.py](../build_ci.py)

## 遗留项

以下为 `build_ci.py` 本轮收敛后暂未处理的事项，测试相关先遗留。

| 项目 | 说明 | 建议 |
| --- | --- | --- |
| 构建路径测试 | `tests/unit/test_run_build_scope.py` 覆盖参数解析、时间戳、算子选择、cpack/测试辅助和 stest 预检，但不覆盖 `_main()`/`build_packages()` 的完整编排；此前的"方法名被实例属性遮蔽"问题因此未被入口级单测拦截 | 补一个 mock 掉构造依赖和 `build_packages` 的 smoke test，锁定执行顺序 |
| CPack 原始 json 匹配 | `build_packages()` 启动时清空整个 `build_out/`，且仅 `.run` 会生成 `pypto_gym-*.json`；`build_cpack()` 用 `_find_artifact()` 取得唯一 manifest 后改名为包同名 json | 已由输出目录重置和 run-only 处理收敛；若未来支持并发写同一输出目录需重新评估 |
| `_build_dir` stage 校验 | `_build_dir(soc, stage)` 不检查 stage 是否合法，拼错会静默创建新目录 | 断言 `stage in (STAGE_BUILD, STAGE_CPACK)` |
| editable 生成物卸载 | RECORD 尚未回写 CMake 安装的 `_opp`/绑定文件，`pip uninstall` 不会清理源码树里的 editable 生成物 | 需要时迁移 pypto 的 install manifest / RECORD 机制 |
| wheel CLI 预热接口 | 安装器已迁移 CANN 安装框架；wheel 仍只有 Python API `pypto_gym.prewarm()`，缺少安装后可直接调用的 CLI | 设计：增加 CLI，一次编译所有 `torch.ops.pypto_gym` 自定义算子并填充 JIT 缓存；形式待定，暂不实现 |
| 多 SoC 实测 | 目录和阶段路径已按 `soc` 参数化，但一次调用构建多个 SoC 尚未实测（当前仅支持 `ascend950`） | 接入第二个 SoC 时补验证 |
| RPM 实机安装 | `--pkg-type rpm` 已接入 CPack 和同一套 rpm/deb 钩子，但当前构建环境没有 `rpmbuild`，只验证到 CPack 报缺少工具 | 在带 `rpmbuild` 的环境补 RPM 生成、安装和卸载验证 |
| pypto 开发脚本 | pypto `scripts/` 顶层的 `check_log_spec.py`、`check_slice_spacing.py`、`oat_check.sh` 及测试未迁移；它们不属于构建打包链路 | 如需要，按独立开发工具评估后再引入 |
| codegen 工作目录命名 | `pypto_work/` 已按 SoC/阶段隔离，但目录名仍带 stub torch 产生的 `MagicMock name='torch.npu.current_device()'` 字样 | 仅命名问题，不影响构建；后续可单独处理 |
