"""核对模型与图谱。--fetch-atlas 只补图谱，模型由用户手动放置。"""

import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

root = Path(__file__).resolve().parents[1]
manifest = root / "config" / "resources.tsv"


def destination(row):
    """只允许项目内的模型和图谱目录，防止沿软链接写到外部。"""
    rel = Path(row["relative_path"])
    target = root / rel
    if rel.parent not in (Path("data/atlas"), Path("data/models")) or target.resolve() != target:
        raise ValueError(f"资源路径无效或包含符号链接 {rel}")
    if not row["source_url"].startswith("https://"):
        raise ValueError(f"资源地址必须使用 HTTPS {rel}")
    if row["zip_member"] and row["zip_member"] != target.name:
        raise ValueError(f"压缩包内的目标文件名与配置不符 {rel}")
    return target


def verify(path, row):
    if not path.is_file() or path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"文件类型或字节数不符 {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"SHA-256 不符 {path}")


def copy_member(payload, output, row):
    """只读取唯一同名的 SAC 权重，不将压缩包中的路径写入文件系统。"""
    with ZipFile(io.BytesIO(payload)) as archive:
        members = [m for m in archive.infolist()
                   if not m.is_dir() and Path(m.filename).name == row["zip_member"]]
        if len(members) != 1 or members[0].file_size != int(row["bytes"]):
            raise ValueError(f"压缩包内权重缺失、重名或长度不符 {row['zip_member']}")
        with archive.open(members[0]) as src:
            while chunk := src.read(1024 * 1024):
                output.write(chunk)


def fetch(target, row):
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(row["source_url"], headers={"User-Agent": "CST-resource-check/1.0"})
    # 当前 SAC ZIP 小于解压后的权重。对全部响应限制长度，异常时不落盘。
    size = int(row["bytes"])
    with urlopen(request, timeout=90) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError(f"资源重定向到非 HTTPS 地址 {target.name}")
        payload = response.read(size + 1)
    if len(payload) > size:
        raise ValueError(f"响应大于预期 {target.name}")
    # 在同目录校验临时文件。硬链接发布不会覆盖用户文件或另一个进程的成果。
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part") as output:
        if row["zip_member"]:
            copy_member(payload, output, row)
        else:
            output.write(payload)
        output.flush()
        temp = Path(output.name)
        verify(temp, row)
        os.link(temp, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch-atlas", action="store_true", help="只下载图谱，缺少权重时先提示手动迁移")
    mode.add_argument("--fetch", action="store_true", help="补齐所有缺失资源，包括权重")
    args = parser.parse_args()
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or len({r["relative_path"] for r in rows}) != len(rows):
        raise ValueError("资源清单为空或包含重复路径")
    missing = []
    for row in rows:
        target = destination(row)
        if target.exists():
            verify(target, row)
        else:
            missing.append((target, row))
    # 先核验权重。仅补图谱时，权重缺失或放错目录都不会触发权重下载。
    unavailable = [path for path, _ in missing
                   if not args.fetch and not (args.fetch_atlas and path.parent == root / "data/atlas")]
    if unavailable:
        raise ValueError("请手动放入 " + ", ".join(str(path.relative_to(root)) for path in unavailable))
    for target, row in missing:
        print(f"正在获取 {target.name}", flush=True)
        fetch(target, row)
    print(f"模型与图谱校验通过 {len(rows)} 项，本次补齐 {len(missing)} 项。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile) as error:
        raise SystemExit(f"资源检查失败，已有文件保留。{error}") from error
