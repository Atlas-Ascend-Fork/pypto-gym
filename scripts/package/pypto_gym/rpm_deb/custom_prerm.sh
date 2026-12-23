#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# RPM/DEB pre-uninstall hook. The common CANN packager appends this file to prerm.

unset PYTHONPATH
export PIP_BREAK_SYSTEM_PACKAGES=1

run_pip()
{
    if python3 -m pip --version >/dev/null 2>&1; then
        python3 -m pip "$@"
    elif command -v pip3 >/dev/null 2>&1; then
        pip3 "$@"
    else
        return 127
    fi
}

if run_pip uninstall -y pypto_gym; then
    echo "PyPTO_GYM Python package uninstalled successfully."
else
    echo "PyPTO_GYM Python package is not installed or could not be uninstalled; continuing."
fi

# Only remove directories when empty; never remove files belonging to another package.
rmdir "${INSTALL_PATH}/python/site-packages" 2>/dev/null || true
rmdir "${INSTALL_PATH}/python" 2>/dev/null || true

# Remove metadata created by custom_postinst before the common CANN cleanup.
rm -f "${INSTALL_PATH}/cann_uninstall.sh"
rm -f "${INSTALL_PATH}/share/info/pypto_gym/ascend_install.info"
rmdir "${INSTALL_PATH}/aarch64-linux/include/version" 2>/dev/null || true
if [ -f "${DB_FILE}" ]; then
    sed -i '/^PyptoGymSo|/d; /^pypto_gym|/d' "${DB_FILE}"
fi

unset PIP_BREAK_SYSTEM_PACKAGES
