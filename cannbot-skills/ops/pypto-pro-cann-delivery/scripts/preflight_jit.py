# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""预检 gym 单入口 AI Core 算子的 JIT 接入。只在可信、独立的交付工程中运行。"""

import argparse
import ast
import importlib.util
import logging
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def load_module(path):
    spec = importlib.util.spec_from_file_location("_gym_check_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def wrapper_interface(path):
    # 只解析本次生成的适配器，不执行它的编译入口。
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    calls_compiler = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_name(node.func, "pypto_compile_op"):
            calls_compiler = True
        if isinstance(node, ast.Assign) and any(_is_name(t, "origin_func_name") for t in node.targets):
            names.append(ast.literal_eval(node.value))
    if not calls_compiler:
        raise ValueError(f"{path} 未调用 pypto_compile_op，请检查 enable_pypto_kernel 是否生效")
    if len(names) != 1 or not isinstance(names[0], str) or not names[0]:
        raise ValueError(f"无法从 {path} 唯一确定 origin_func_name，请核对本版适配器")
    return names[0]


def check_entry(source, interface):
    from pypto_pro.runtime.jit import _TileJitKernel

    module = load_module(source)
    kernels = {k: v for k, v in vars(module).items() if isinstance(v, _TileJitKernel)}
    candidates = (interface, interface + "_kernel")
    resolved = next((key for key in candidates if key in kernels), None)
    if len(kernels) != 1 or not resolved:
        raise ValueError(f"{source.name} 须有唯一 JIT 入口，候选 {candidates}，实际 {list(kernels)}")
    actual = kernels[resolved].__name__
    if resolved != actual:
        raise ValueError(f"适配器选中 {resolved}，JIT 对象 __name__ 为 {actual}，请修改实际 def")
    logging.info("入口 %s → %s → %s", source.name, interface, resolved)


def check_layout(scripts, host, out, op):
    check = load_module(scripts / "tiling_layout_check.py")
    # gym 会把字段定义所在文件直接包含到独立的布局检查程序中。
    op_type, _, _, header, _ = check.parse_handwritten(host)
    if header.suffix != ".h":
        raise ValueError(f"布局检查会直接包含 {header}，请将字段定义和注册宏移到独立 .h")
    # 只提示直接注册的常见遗漏。宏封装、分开注册等情形仍须由真机验证。
    direct = re.compile(rf"IMPL_OP_OPTILING\s*\(\s*{re.escape(op_type)}\s*\)\s*"
                        r"\.\s*Tiling\s*\(\s*\w+\s*\)\s*;")
    for path in host.rglob("*.cpp"):
        code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", path.read_text(encoding="utf-8"), flags=re.S)
        if direct.search(code):
            logging.warning("提示：%s 中 %s 仅直接注册了 Tiling。"
                            "交付 GEIR 时核对 CompileInfo 与 TilingParse，避免缺少 _pattern。",
                            path.name, op_type)
    if (out / "gen").is_dir():
        subprocess.run([sys.executable, scripts / "tiling_layout_check.py",
                        "--gen-dir", out / "gen", "--host-dir", host, "--op-file", op,
                        "--emit-dir", out], cwd=out, check=True)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym", type=Path, required=True, help="本次 gym 副本根目录")
    parser.add_argument("--op-dir", type=Path, required=True, help="含 op_kernel 和 op_host 的目录")
    parser.add_argument("--soc", required=True, help="与实际构建一致的 SoC")
    parser.add_argument("--out", type=Path, required=True, help="每次在此新建独立预检目录")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interface", help="配置前按拟用的 opInterface.value 预检")
    mode.add_argument("--build-dir", type=Path, help="配置后使用实际适配器并执行独立布局目标")
    args = parser.parse_args()
    args.gym = args.gym.resolve()
    args.op_dir = args.op_dir.resolve()
    if not args.op_dir.is_relative_to(args.gym):
        parser.error("算子不在本次 gym 副本内")
    if args.build_dir:
        args.build_dir = args.build_dir.resolve()
    return args


def _configured_cmake(args):
    cache = (args.build_dir / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    if f"CMAKE_HOME_DIRECTORY:INTERNAL={args.gym}" not in cache:
        raise ValueError("构建目录与 gym 副本不匹配，请重新配置")
    if f"ASCEND_COMPUTE_UNIT:STRING={args.soc}" not in cache:
        raise ValueError("构建目录的 SoC 与本次预检不符")
    # 复用本次配置实际使用的 CMake，避免运行时 PATH 选择其他版本。
    for line in cache:
        if line.startswith("CMAKE_COMMAND:INTERNAL="):
            cmake = Path(line.split("=", 1)[1])
            if cmake.is_absolute() and cmake.is_file():
                return cmake
    raise ValueError("CMakeCache.txt 缺少有效的 CMake 绝对路径，请重新配置")


def _check_codegen(args, source, out):
    op = source.stem
    driver = args.gym / "cmake/scripts/pypto_codegen.py"
    subprocess.run([sys.executable, driver, "--py-file", source, "--op-file", op,
                    "--soc", args.soc, "--out-dir", out / "gen"], cwd=out, check=True)
    for pattern in ("*_tiling.h", "*_tilingkey.h"):
        headers = list((out / "gen").glob(pattern))
        if len(headers) != 1:
            raise ValueError(f"本轮生成头不唯一或缺失，{pattern}")
        if not args.build_dir:
            continue
        saved = args.build_dir / "binary" / args.soc / f"{op}_pypto_gen" / headers[0].name
        if saved.read_bytes() != headers[0].read_bytes():
            raise ValueError(f"{saved} 与本次生成结果不同，请重新配置")


def main():
    args = _parse_args()
    op = args.op_dir.name
    source = args.op_dir / "op_kernel" / f"{op}.py"
    args.out.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(dir=args.out.resolve(), prefix="preflight-"))
    logging.info("预检目录 %s", out)
    build = args.build_dir
    try:
        cmake = _configured_cmake(args) if build else None
    except (OSError, ValueError) as exc:
        logging.error("%s", exc)
        return 1

    # 三项独立检查都尝试执行，避免修好一个问题才看到另一个。
    failures = []
    try:
        interface = wrapper_interface(build / "impl/dynamic" / source.name) if build else args.interface
        check_entry(source, interface)
    except Exception as exc:
        # 加载算子模块时可能由装饰器抛出编译器异常，保留原始类型和诊断。
        failures.append(f"入口检查失败，{type(exc).__name__}: {exc}")
    try:
        _check_codegen(args, source, out)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        failures.append(f"codegen 失败，检查末参及 dataclass 的 int、float 等字段注解。{exc}")
    try:
        check_layout(args.gym / "cmake/scripts", args.op_dir / "op_host", out, op)
    except (OSError, SystemExit, ValueError, subprocess.CalledProcessError) as exc:
        failures.append(f"注册或布局检查失败，字段宏末尾不能加分号。{exc}")
    if failures:
        logging.error("%s", "\n".join(failures))
        return 1
    if build:
        subprocess.run([cmake, "--build", build, "--target", f"run_{op}_tiling_layout_check"],
                       check=True)
        logging.info("实际入口及独立布局目标通过，仍需完整编包和真机验收")
    else:
        logging.info("拟用入口和字段布局通过，配置后请用 --build-dir 核对实际入口并运行独立布局目标")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
