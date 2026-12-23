"""统一读取项目配置，文件路径均从项目根目录解析。"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import yaml

root = Path(__file__).resolve().parents[1]
# 统一阻止用系统 Python、旧虚拟环境或外部站点包启动正式流程。
runtime_root = root / ".runtime"
if any(runtime_root not in Path(p).resolve().parents
       for p in (sys.base_prefix, sys.prefix, sys.executable, *sys.path)
       if p and Path(p).resolve() != root / "scripts"):
    raise RuntimeError("请使用本项目的启动脚本或 .runtime/env/bin/python -EsB 运行")
config_dir = root / "config"

cfg = {}
for file in sorted(config_dir.glob("*.yaml")):
    values = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or cfg.keys() & values.keys():
        raise ValueError(f"配置为空或包含重复的顶层键: {file}")
    cfg.update(values)
paths = {key: (root / value).resolve() for key, value in cfg["paths"].items()}
for key, path in paths.items():
    if root not in path.parents or (root / "archive") in path.parents or path == root / "archive":
        raise ValueError(f"路径须在当前项目内且独立于归档: {key}")
if len(set(paths.values())) != len(paths) or any(
    a in b.parents for a in paths.values() for b in paths.values()
):
    raise ValueError("各功能目录不能重叠")
# 清单随 HCP 数据单独提供。所有人的七个输入都在项目 data/inputs 下。
cohort = cfg["cohort"]
catalog = root / cohort["manifest"]
manifest = {}
if catalog.resolve() != catalog or root not in catalog.resolve().parents:
    raise ValueError("清单必须位于本项目内，不能是外部链接")
if catalog.is_file():
    if hashlib.sha256(catalog.read_bytes()).hexdigest() != cohort["manifest_sha256"]:
        raise ValueError("清单校验失败，请使用原始 ya_files.tsv")
    with catalog.open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream, delimiter="\t"):
            sid, filename = item["subject"], item["filename"]
            names = manifest.setdefault(sid, {})
            if not (sid.isdigit() and len(sid) == 6) or filename in names or int(item["bytes"]) <= 0:
                raise ValueError(f"清单包含重复或无效记录 {sid}/{filename}")
            names[filename] = int(item["bytes"])
    required = {"t1.nii.gz", "b0.nii.gz", "brain_mask.nii.gz", "csd.nii.gz",
                "csd.json", "b0.json", "brain_mask.json"}
    if not manifest or any(set(names) != required for names in manifest.values()):
        raise ValueError("清单须为每人列出七个必需文件")
cfg["subjects"] = list(manifest)


def subject_input(sid):
    if sid not in manifest:
        raise ValueError(f"清单中没有该被试 {sid}")
    folder = paths["inputs"] / sid
    if folder.is_symlink():
        raise ValueError(f"请将被试输入放在项目目录下，不能使用目录软链接 {sid}")
    return folder


def fsl_paths():
    """FSL 是外部工具，统一由 prepare.yaml 定位，优先直接运行安装目录中的 FAST。"""
    settings = cfg["prepare"]["fsl"]
    directory = (root / Path(settings["directory"]).expanduser()).resolve()
    fast = directory / "bin" / "fast"
    if not os.access(fast, os.X_OK):
        fast = directory / "share/fsl/bin/fast"
    if not fast.is_file() or not os.access(fast, os.X_OK):
        raise ValueError(f"请在 config/prepare.yaml 指定有 FAST 的 FSL 安装目录，当前 {directory}")
    for key in ("template", "jhu", "ho", "cerebellum"):
        file = directory / "data" / settings[key]
        if not file.is_file():
            raise ValueError(f"缺少 FSL 模板或图谱 {file}")
    return directory, fast


def ready(sid):
    """aria2 续传期间即使数据文件已达到预定长度，也必须等待控制文件消失。"""
    folder = subject_input(sid)
    try:
        entries = {e.name: e for e in os.scandir(folder)}
        if any(name.endswith((".aria2", ".part")) for name in entries):
            return False
        return all(
            name in entries and entries[name].is_file(follow_symlinks=False)
            and entries[name].stat().st_size == size
            for name, size in manifest[sid].items()
        )
    except (FileNotFoundError, NotADirectoryError):
        return False


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_oracle():
    """只允许已验证的公开权重，沿用 SCIL 的单例和评分逻辑。"""
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", str(paths["work"] / ".matplotlib"))
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    import numpy as np
    import torch
    from tractoracle_irt.oracles.oracle import OracleSingleton as oracle_singleton

    settings = cfg["track"]
    checkpoint = paths["models"] / settings["oracle"]
    if digest(checkpoint) != settings["oracle_sha256"]:
        raise ValueError("Oracle 权重校验失败")
    if not torch.cuda.is_available():
        raise RuntimeError("此流程使用已验证的 CUDA 推理环境，请检查显卡状态")
    # 只放行原权重中使用的 NumPy 标量、数据类型及均方误差损失类。
    safe = [
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
        type(np.dtype("int64")),
        torch.nn.MSELoss,
    ]
    with torch.serialization.safe_globals(safe):
        model = oracle_singleton(str(checkpoint), torch.device("cuda"))
    if model.nb_points != 32:
        raise ValueError("请核对 HCP-RBX 32 点模型")
    return model
