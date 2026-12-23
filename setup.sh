#!/usr/bin/env bash
# --install 仅在项目内部署推理依赖；--check 只验环境、GPU、FSL、权重和图谱。
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
source config/python.env
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export PYTHONNOUSERSITE=1 MPLCONFIGDIR="$PWD/.runtime/mpl" MPLBACKEND=Agg
if [[ -d .runtime/lib ]]; then
    export LD_LIBRARY_PATH="$PWD/.runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
python="$PWD/.runtime/env/bin/python"
case "${1:-}" in
    --install)
        for cmd in uv git gcc g++; do
            command -v "$cmd" >/dev/null || { echo "缺少 $cmd" >&2; exit 1; }
        done
        # 安装位置在仓库内部，复制文件而不把依赖符号链接到 uv 缓存。
        mkdir -p .runtime
        [[ ! -L .runtime && ! -L .runtime/env && ! -L .runtime/py ]] || exit 1
        export UV_PYTHON_INSTALL_DIR="$PWD/.runtime/py" UV_LINK_MODE=copy
        uv --no-config python install --no-bin "$python_version"
        base=$(uv --no-config python find --managed-python --offline --no-project "$python_version")
        [[ -x "$base" && $(realpath "$base") == "$UV_PYTHON_INSTALL_DIR/"* ]] || { echo '需要 Linux x86_64 glibc 的 CPython 3.11' >&2; exit 1; }
        if [[ ! -x "$python" ]]; then
            "$base" -IB -m venv --without-pip --copies .runtime/env
        fi
        "$python" -IB -c 'import sys,pathlib; r=pathlib.Path(".runtime").resolve(); assert all(r in pathlib.Path(p).resolve().parents for p in (sys.executable, sys.base_prefix, sys.prefix))'
        pip_cmd=(uv --no-config pip install --python "$python" --no-deps)
        "${pip_cmd[@]}" --index-url "$pypi_index" --only-binary :all: -r config/requirements.txt
        "${pip_cmd[@]}" --index-url "$torch_index" "torch==$torch_build"
        # scilpy 仅使用分割/追踪函数，基于项目 NumPy 编译，不拉入整个命令行工具套件。
        "${pip_cmd[@]}" --index-url "$pypi_index" "${build_packages[@]}"
        "${pip_cmd[@]}" --index-url "$pypi_index" --no-build-isolation --no-binary scilpy "scilpy==$scilpy_version"
        uv --no-config pip uninstall --python "$python" cython setuptools-scm vcs-versioning wheel
        "${pip_cmd[@]}" --index-url "$pypi_index" --only-binary :all: -r config/requirements.txt

        # 固定 Git 提交，只安装推理代码，保留上游许可证。
        read -r repo commit < <("$python" -IB -c 'import yaml; cfg=yaml.safe_load(open("config/pipeline.yaml"))["track"]; print(cfg["upstream"],cfg["commit"])')
        site=$("$python" -IB -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        if [[ ! -e "$site/tractoracle_irt" ]]; then
            src=$(mktemp -d "$PWD/.runtime/upstream.XXXXXXXX")
            git -C "$src" init -q
            git -C "$src" fetch -q --depth 1 "$repo" "$commit"
            [[ $(git -C "$src" rev-parse FETCH_HEAD) == "$commit" ]] || exit 1
            git -C "$src" checkout -q --detach FETCH_HEAD
            cp "$src"/LICENSE* .runtime/
            cp -R "$src/tractoracle_irt" "$site/"
            printf '%s\n' "$commit" > .runtime/tractoracle.commit
            [[ "$src" == "$PWD"/.runtime/upstream.???????? ]] && rm -rf -- "$src"
        fi
        ;;
    --check) ;;
    *) echo '用法：bash setup.sh --install 或 bash setup.sh --check' >&2; exit 2 ;;
esac
[[ -x "$python" ]] || { echo '请先运行 bash setup.sh --install' >&2; exit 1; }
"$python" -IB - "$1" "$python_version" "$torch_build" "$scilpy_version" <<'PY'
import os, sys, site
from pathlib import Path
from importlib import metadata, import_module

mode, version, expected_torch, expected_scilpy = sys.argv[1:]
root = Path.cwd().resolve()
runtime = root / ".runtime"
if site.ENABLE_USER_SITE or sys.version.split()[0] != version:
    raise SystemExit("Python 版本或用户包隔离异常")
for name in (sys.prefix, sys.base_prefix, sys.executable, *sys.path):
    if name and runtime not in Path(name).resolve().parents:
        raise SystemExit(f"发现项目外 Python 路径 {name}")
for line in Path("config/requirements.txt").read_text().splitlines() + [
    "torch==" + expected_torch, "scilpy==" + expected_scilpy
]:
    if not line or line.startswith("#"):
        continue
    name, value = line.split("==")
    if metadata.version(name) != value:
        raise SystemExit(f"依赖版本不符 {name}")
sys.path.insert(0, str(root / "scripts"))
import common
stamp = runtime / "tractoracle.commit"
if not stamp.is_file() or stamp.read_text().strip() != common.cfg["track"]["commit"]:
    raise SystemExit("上游代码记录与配置提交不一致，请在干净的 .runtime 中重建")
import ants, torch, prepare, track, report, control
import_module("filter")
track.import_policy()
from tractoracle_irt.oracles.oracle import OracleSingleton
from tractoracle_irt.filterers.oracle.oracle_filterer import OracleFilterer

for module in tuple(sys.modules.values()):
    f = getattr(module, "__file__", None)
    if f and not f.startswith("<") and root not in Path(f).resolve().parents:
        raise SystemExit(f"检测到项目外 Python 模块 {f}")
print(f"独立环境检查通过。Python {version}，PyTorch {torch.__version__}，CUDA {torch.version.cuda}")
if mode == "--check":
    devices = control.gpu_devices(control.runtime["gpu_count"], os.environ.get("CUDA_VISIBLE_DEVICES"))
    control.preflight(control.runtime["steps"], devices, sys.executable)
    print("FAST、FSL 标准模板及图谱检查通过")
PY
if [[ "$1" == --check ]]; then
    "$python" -IB scripts/resources.py
    bash start.sh --follow --plan
fi
