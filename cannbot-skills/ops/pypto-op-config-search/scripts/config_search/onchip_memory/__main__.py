# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Command line: ``python -m config_search.onchip_memory --device-id ID impl.py [test.py [golden.py]]``."""

from __future__ import annotations

import argparse
import json
import sys

from config_search.console_out import echo
from config_search.hw_profile import HardwareQueryError, query_devices
from config_search.onchip_memory.check import check_ex


def _read_text(path):
    """Text of ``path`` (undecodable bytes ignored)."""
    with open(path, errors='ignore') as handle:
        return handle.read()


def main(argv):
    """Check the files named in ``argv``, print the JSON report and return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("impl")
    parser.add_argument("test", nargs="?")
    parser.add_argument("golden", nargs="?")
    parser.add_argument("--device-id", type=int, required=True)
    args = parser.parse_args(argv[1:])
    try:
        hw = query_devices((args.device_id,))
    except HardwareQueryError as exc:
        echo(str(exc), err=True)
        return 2
    v, i = check_ex(
        _read_text(args.impl),
        _read_text(args.test) if args.test else None,
        hw.limits,
        _read_text(args.golden) if args.golden else None,
    )
    echo(json.dumps({'violations': v, 'info': i}, indent=1))
    return 1 if v else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
