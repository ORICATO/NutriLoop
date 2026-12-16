"""Pinned, checksum-first downloads. Only train parquet files are listed."""

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / "configs/assets.json").read_text())
HOME = Path(os.environ.get("NUTRI_HOME", Path.home() / "nutri-loop")).resolve()
OCR_DIR = "PaddleOCR-3.3.2"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(path, entry):
    return path.is_file() and path.stat().st_size == entry["size"] and sha(path) == entry["sha256"]


def shards():
    for source in INDEX["sources"]:
        name, rev = source["name"], source["revision"]
        for i, (size, digest) in enumerate(source["train"]):
            file = f"data/train-{i:05d}-of-{len(source['train']):05d}.parquet"
            yield dict(
                path=f"data/sources/{name}/{rev}/{file}",
                size=size,
                sha256=digest,
                url=f"https://huggingface.co/datasets/openfoodfacts/{name}/resolve/{rev}/{file}",
            )


def ensure(home, entry):
    path = home / entry["path"]
    if path.exists():
        if not validate(path, entry):
            raise ValueError(f"{path} 校验失败，先隔离异常文件，不能加载或自动覆盖")
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    url = entry["url"]
    # Keep a partial stream for a future retry. Integrity, not a successful HTTP status,
    # is the acceptance condition for both model files and data.
    for _ in range(4):
        if validate(tmp, entry):
            break
        if tmp.exists() and tmp.stat().st_size >= entry["size"]:
            break
        cmd = [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "25",
            "--max-time",
            "900",
            "-C",
            "-",
            url,
            "-o",
            str(tmp),
        ]
        ret = subprocess.run(cmd, check=False)
        if ret.returncode == 0:
            break
    if not validate(tmp, entry) and entry["path"].endswith(".pdparams"):
        # Some networks interrupt large BOS transfers. Retry bounded byte ranges.
        piece = path.with_suffix(".range")
        with tmp.open("wb") as output:
            for start in range(0, entry["size"], 1048576):
                end = min(start + 1048576, entry["size"]) - 1
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--tls-max",
                        "1.2",
                        "--max-time",
                        "60",
                        "--retry",
                        "5",
                        "--retry-all-errors",
                        "--range",
                        f"{start}-{end}",
                        url,
                        "-o",
                        str(piece),
                    ],
                    check=True,
                )
                if piece.stat().st_size != end - start + 1:
                    raise ValueError("权重分段长度错误")
                output.write(piece.read_bytes())
    if not validate(tmp, entry):
        raise ValueError(f"{tmp} 下载未通过校验，保留断点待重试")
    tmp.replace(path)
    return path


def extract_paddle(archive, destination):
    """Only install official Python sources, dictionary, training config and license."""
    prefixes = (
        OCR_DIR + "/ppocr/",
        OCR_DIR + "/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml",
        OCR_DIR + "/LICENSE",
    )
    with tarfile.open(archive, "r:gz") as t:
        files = []
        for member in t:
            if not member.name.startswith(prefixes) or not member.isfile():
                continue
            if ".." in Path(member.name).parts or not (
                destination / member.name
            ).resolve().is_relative_to(destination.resolve()):
                raise ValueError("非法归档路径")
            files.append(member)
        if not files:
            raise ValueError("找不到识别源码")
        t.extractall(path=destination, members=files, filter="data")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("group", choices=["models", "data", "all"])
    group = arg.parse_args().group
    if group in ("models", "all"):
        for entry in INDEX["models"]:
            path = ensure(HOME, entry)
            if path.name.endswith(".tar.gz"):
                extract_paddle(path, HOME / "vendor")
            print("verified", path.name)
    if group in ("data", "all"):
        for entry in shards():
            print("verified", ensure(HOME, entry).relative_to(HOME))
