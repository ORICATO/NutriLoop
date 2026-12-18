"""Verified local backup of the deployment pair and three CPU measurements, without any images."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path, PureWindowsPath

from nutri.experiment.rounds import read
from nutri.release.optimize import load_variant
from nutri.release.registry import folder_for
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m5 import audit, require
from scripts.m4_archive import verify_copy, verify_sources

BACKUP = ROOT / "outputs/M5-本机模型归档"
PROOFS = ROOT / "evidence/m5"
CONVERSION = "05a51470b7d95026736ea310e3f83dad198ed430"
SUPPLEMENT = "bef2a4f2cd4a8062a578ecbb4c0e843d89a14dbe"


def backup_checked(dest, entries, *, verify_only):
    """Check source digests before copy and fail closed on any changed existing archive."""
    checks = {}
    require(entries and not dest.is_symlink(), "归档缺少文件或包含目录链接")
    for name, (source, expected) in sorted(entries.items()):
        path = Path(name)
        require(
            bool(path.parts)
            and not PureWindowsPath(name).drive
            and not path.is_absolute()
            and "\\" not in name
            and ".." not in path.parts
            and path.as_posix() == name
            and path.name != "checksums.json",
            "禁止跨目录写入",
        )
        require(
            not source.is_symlink() and source.is_file() and sha(source) == expected,
            "原始文件与登记摘要不符",
        )
        checks[name] = expected
    if dest.exists():
        index = dest / "checksums.json"
        require(
            not index.is_symlink() and index.is_file() and read(index) == checks,
            "已有归档不同，原件已保留",
        )
        verify_copy(dest, checks)
    elif verify_only:
        raise ValueError("尚未建立 M5 本机归档")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as t:
            tmp = Path(t) / "snapshot"
            for name, (src, _) in entries.items():
                out = tmp / name
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out)
            verify_copy(tmp, checks)
            atomic_json(tmp / "checksums.json", checks)
            tmp.rename(dest)
    return dict(
        files=len(checks),
        index_sha256=sha(dest / "checksums.json"),
        bytes=sum((dest / k).stat().st_size for k in checks),
        checked=True,
    )


def entries(home, temp):
    decision = audit(PROOFS)
    selected = read(PROOFS / "selection.json")
    p = selected["parent"]
    c = read_card(p, home)
    require(c["id"] == p and c["dataset"] == selected["native"][p]["dataset"], "父数据版本不匹配")
    folder = home / "registry/models" / p
    source = home / "registry/code" / c["source"]["commit"]
    manifest = home / "data/versions" / c["dataset"] / "manifest.json"
    recipe = source / "tree/configs/experiment.yaml"
    verify_sources(manifest, source / "code.zip", recipe, c)
    bundle = {
        "R1-B-17/card.json": (folder / "card.json", sha(folder / "card.json")),
        "R1-B-17/dict.txt": (folder / "dict.txt", c["dictionary"]),
        "R1-B-17/dataset-manifest.json": (manifest, sha(manifest)),
        "R1-B-17/experiment.yaml": (recipe, sha(recipe)),
        "R1-B-17/code.zip": (source / "code.zip", c["source"]["sha256"]),
    }
    for k, w in c["weights"].items():
        bundle["R1-B-17/" + Path(w["path"]).name] = (
            home / w["path"],
            selected["native"][p]["weights"][k],
        )
    for k, v in read(PROOFS / "variants.json").items():
        variant = load_variant(v["id"], home)
        require(
            v["parent"] == variant["parent"] == p
            and v["files"] == variant["files"]
            and v["code"] == variant["code"]
            and v["checks"] == variant["checks"],
            "已验证变体与本机不符",
        )
        path = folder_for(v["id"], home)
        label = "已通过" if decision["admission"][k] else "未通过-仅限对照"
        prefix = f"{k.upper()}-{label}/"
        for item in variant["files"].values():
            bundle[prefix + item["path"]] = (path / item["path"], item["sha256"])
        bundle[prefix + "variant.json"] = (path / "variant.json", sha(path / "variant.json"))
        # Frozen export receipts point to the historical converter, not today's working copy.
        commit = SUPPLEMENT if k == "w16" else CONVERSION
        for name, expected in variant["code"].items():
            require(
                name
                in {
                    "scripts/export_graph.py",
                    "nutri/release/optimize.py",
                    "nutri/release/half.py",
                },
                "未知导出脚本",
            )
            dest = "转换源码/" + commit + "/" + name
            if dest not in bundle:
                data = subprocess.run(
                    ["git", "show", commit + ":" + name], cwd=ROOT, capture_output=True, check=True
                ).stdout
                require(hashlib.sha256(data).hexdigest() == expected, "导出代码与原始测量不符")
                script = temp / dest
                script.parent.mkdir(parents=True, exist_ok=True)
                script.write_bytes(data)
                bundle[dest] = (script, expected)
            require(bundle[dest][1] == expected, "同一转换脚本的记录不一致")
    return bundle


def archive(verify_only=False, home=HOME):
    with tempfile.TemporaryDirectory(dir=home / "audit/m5") as t:
        result = backup_checked(BACKUP, entries(home, Path(t)), verify_only=verify_only)
    return dict(
        **result,
        model=read(PROOFS / "selection.json")["parent"],
        native_pairs=1,
        variants=3,
        admitted=["fp32", "w16"],
        rejected=["int8"],
        contains_images=False,
        contains_annotations=False,
        local_only=True,
        conversion_commit=CONVERSION,
        supplement_commit=SUPPLEMENT,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    result = archive(parser.parse_args().verify_only)
    atomic_json(HOME / "audit/m5/archive.json", result)
    print(json.dumps(result, ensure_ascii=False))
