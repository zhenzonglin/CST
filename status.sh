#!/usr/bin/env bash
# 所有入口使用项目内的独立 Python。屏蔽外部 Python 配置和用户包。
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -x .runtime/env/bin/python ]]; then
    echo '缺少项目 Python，请先在项目根目录运行 bash setup.sh --install' >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
if [[ -d .runtime/lib ]]; then
    export LD_LIBRARY_PATH="$PWD/.runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec .runtime/env/bin/python -EsBu scripts/control.py status "$@"
