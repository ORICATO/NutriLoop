"""Portable verifier and installer. Only the standard library is required for verify.cmd."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from scripts.audit_m6 import audit
from scripts.bundle_contract import (
    check_path,
    member,
    require,
    sha,
    validate_index,
    verify_identity,
)

ROOT = Path(__file__).resolve().parents[1]


def desk_ready(root):
    """Check the assets that are actually referenced, ignoring older Vite files nearby."""
    from scripts.m6_ui_check import ready

    if not ready(root):
        return False
    try:
        index = (root / "index.html").read_text(encoding="utf8")
        urls = re.findall(r'(?:src|href)=["\'](/assets/[\w.-]+\.(?:js|css))["\']', index)
        js, css = (
            "".join((root / u[1:]).read_text(encoding="utf8") for u in urls if u.endswith(suffix))
            for suffix in (".js", ".css")
        )
        return (
            ".delivered" in css
            and ".lineage" in css
            and all(
                marker in js
                for marker in (
                    "课程交付版",
                    "查看来源",
                    "/trace",
                    "/api/course/notice",
                    "已核准 · 当前版本",
                    "未接入完整授权评估档案",
                    "replayable",
                    "training_notice",
                    "can_queue",
                    "正在载入最近识别记录",
                )
            )
        )
    except (OSError, UnicodeError):
        return False


def load(root=ROOT):
    lock = root / "DELIVERY.json"
    require(lock.is_file() and not lock.is_symlink(), "请在完整解压的课程包中运行此命令")
    record = json.loads(lock.read_text(encoding="utf-8"))
    validate_index(record)
    return record


def actual(root, relative):
    p = root / relative
    require(
        p.resolve() == p and p.is_file() and not p.is_symlink(), "文件丢失或被链接替换 " + relative
    )
    return p


def checked_files(root, rows):
    """Do not let a stale script or an extra user file hide beside the selected inputs."""
    expected = {member(r): r for r in rows}
    names = set()
    for f in root.rglob("*"):
        require(not f.is_symlink(), "不能使用链接代替归档内容")
        if f.is_file():
            names.add(f.relative_to(root).as_posix())
    missing = set(expected) - names
    extra = names - set(expected) - {"DELIVERY.json"}
    require(not missing and not extra, "解压内容有增减 " + str(sorted(missing | extra)[:4]))
    for k, r in expected.items():
        f = actual(root, k)
        require(
            f.stat().st_size == r["bytes"] and sha(f) == r["sha256"], "未通过内容核验 " + r["path"]
        )
    return len(expected) + 1


def verify(root=ROOT):
    record = load(root)
    body = record["body"]
    n = checked_files(root, body["entries"])
    seal = json.loads((root / "evidence/m6/seal.json").read_text(encoding="utf8"))
    details = json.loads((root / "delivery/materials.json").read_text(encoding="utf8"))
    verify_identity(record, seal, details)
    proof = audit(root / "evidence/m6")
    require(proof["seal"] == body["seal"], "离线证据与交付版本不符")
    require(desk_ready(root / "outputs/desk"), "交付页面与核准版本不匹配")
    return dict(
        package=record["version"],
        commit=body["commit"],
        logical_files=len(body["entries"]),
        physical_files=n,
        profiles=proof["profiles"],
        paired=proof["paired"],
        training_images=details["training_images"],
        demo=details["demo"],
        locked_material=False,
        measurements=proof["measurements"],
    )


def restore(root, dest, rows, *, verify_only=False):
    """Never replace an existing file. Only immutable duplicates in this clean copy share inodes."""
    require(dest.resolve() == dest and not dest.is_symlink() and dest != root, "安装目录异常")
    previous = {}
    for row in rows:
        name = row["path"]
        check_path(name)
        if name.startswith("project/"):
            continue
        require(name.startswith("runtime/"), "不能写入项目目录")
        h = row["sha256"]
        out = dest / name[8:]
        require(
            out.resolve() == out and out.is_relative_to(dest) and not out.is_symlink(),
            "安装目标越界",
        )
        prior = previous.get(h)
        if out.exists():
            require(
                out.is_file()
                and out.stat().st_size == row["bytes"]
                and (prior is not None and out.samefile(prior) or sha(out) == h),
                "已有材料被改变，不覆盖 " + name,
            )
        else:
            require(not verify_only, "已安装运行文件缺失，请从完整包重新准备 " + name)
            out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if prior is not None:
                os.link(prior, out)
            else:
                src = actual(root, member(row))
                with tempfile.NamedTemporaryFile(
                    dir=out.parent, prefix=".incoming-", delete=False
                ) as stream:
                    temp = Path(stream.name)
                    with src.open("rb") as source:
                        shutil.copyfileobj(source, stream, 1024 * 1024)
                try:
                    require(
                        temp.stat().st_size == row["bytes"] and sha(temp) == h,
                        "安装源校验失败 " + name,
                    )
                    temp.chmod(0o400)
                    os.link(temp, out)
                finally:
                    temp.unlink(missing_ok=True)
        previous[h] = out
    return len(previous)


def materialize(root, dest):
    proof = verify(root)
    rows = load(root)["body"]["entries"]
    require(
        not (dest / "evaluation").exists() and not (dest / "data/test").exists(),
        "运行目录意外含有受保护材料",
    )
    copied = restore(root, dest, rows)
    return dict(proof, objects=copied)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--id", action="store_true")
    args = p.parse_args()
    if args.id:
        print(load()["version"])
    else:
        info = verify()
        print("交付校验通过", json.dumps(info, ensure_ascii=False))
        print("已核对完整文件、训练清单和匿名计数。此操作仅做离线复算，未运行模型。")
