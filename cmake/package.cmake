# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 包脚本骨架安装: install.sh 入口 + help/cleanup + version.info.
# run/deb/rpm 共用同一套 staging；DEB/RPM 的 postinst/prerm 由 cann-cmake 公共打包器生成。
# 组件名与 install COMPONENT 一致(set_cann_cpack_config 按组件收集 staging).
set(_GymScriptPrefix "${CMAKE_CURRENT_SOURCE_DIR}/scripts/package/${VENDOR_NAME}/scripts")
install(DIRECTORY "${_GymScriptPrefix}/"
        DESTINATION share/info/${VENDOR_NAME}/script
        FILE_PERMISSIONS
                OWNER_READ OWNER_WRITE OWNER_EXECUTE  # 文件权限
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE
        DIRECTORY_PERMISSIONS
                OWNER_READ OWNER_WRITE OWNER_EXECUTE  # 目录权限
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE
        COMPONENT ${VENDOR_NAME}
)

# cann-cmake 公共脚本
set(SCRIPTS_FILES
        ${CANN_CMAKE_DIR}/scripts/install/check_version_required.awk
        ${CANN_CMAKE_DIR}/scripts/install/common_func_v2.inc
        ${CANN_CMAKE_DIR}/scripts/install/common_func.inc
        ${CANN_CMAKE_DIR}/scripts/install/common_installer.inc
        ${CANN_CMAKE_DIR}/scripts/install/common_interface.csh
        ${CANN_CMAKE_DIR}/scripts/install/common_interface.fish
        ${CANN_CMAKE_DIR}/scripts/install/common_interface.sh
        ${CANN_CMAKE_DIR}/scripts/install/install_common_parser.sh
        ${CANN_CMAKE_DIR}/scripts/install/multi_version.inc
        ${CANN_CMAKE_DIR}/scripts/install/script_operator.inc
        ${CANN_CMAKE_DIR}/scripts/install/version_cfg.inc
        ${CANN_CMAKE_DIR}/scripts/install/version_compatiable.inc
)
install(FILES ${SCRIPTS_FILES}
        DESTINATION share/info/${VENDOR_NAME}/script
        COMPONENT ${VENDOR_NAME}
)

# version 配置
#       由 add_cann_version_info_targets 命令产出
install(FILES ${CMAKE_BINARY_DIR}/version.${VENDOR_NAME}.info
        DESTINATION share/info/${VENDOR_NAME}
        RENAME version.info
        COMPONENT ${VENDOR_NAME}
)
# whl
#       — 打包阶段 install 到 <arch>-linux/lib64 (与 CANN 规范及 pypto 一致, dst_path == install_path)
#       - 安装阶段 --copy_all 直接拷到 cann/<arch>-linux/lib64
#       - pip install --target 展开到 python/site-packages 目录
set(ARCH_LINUX_PATH "${CMAKE_SYSTEM_PROCESSOR}-linux")
install(FILES "${WHL_FILE_PATH}"
        DESTINATION ${ARCH_LINUX_PATH}/lib64
        COMPONENT ${VENDOR_NAME})
