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


def compare_prediction(replayed, saved):
    """Use the HTTP JSON representation for tuples. Never round a score or coordinate."""
    from nutri.studio.client import digest

    checks = {
        k: digest(replayed[k]) == digest(saved[k])
        for k in ("model", "device", "fields", "regions", "raw")
    }
    require(all(checks.values()), "归档推理与原快照不符")
    return checks


def replay_demo(home=HOME):
    """Restore just the two admitted CPU pairs to a new model directory. No activation."""
    import requests

    from nutri.release.cpu import CpuPair
    from nutri.studio.client import digest
    from nutri.studio.reference import now
    from nutri.train.pair import validate_card
    from scripts.m5_switch import ORIGIN, request

    admission = audit(PROOFS)["admission"]
    index = BACKUP / "checksums.json"
    require(
        not BACKUP.is_symlink()
        and not index.is_symlink()
        and sha(index) == read(PROOFS / "checks/archive.json")["index_sha256"],
        "本机归档清单已变化",
    )
    verify_copy(BACKUP, read(index))
    report = read(PROOFS / "switch.json")
    native = BACKUP / "R1-B-17"
    card = validate_card(read(native / "card.json"))
    key = card["id"]
    require(key == read(PROOFS / "selection.json")["parent"], "归档父模型不一致")
    proof = {}
    with tempfile.TemporaryDirectory(dir=home / "m5") as tmp, requests.Session() as cli:
        cli.trust_env = False
        cli.headers.update(Origin=ORIGIN)
        live = request(cli, "status")["deployment_id"]
        root = Path(tmp)
        (root / "env").mkdir()
        (root / "env/web").symlink_to(home / "env/web", target_is_directory=True)

        def restore(src, dest):
            require(
                dest.resolve().is_relative_to(root.resolve())
                and not dest.exists()
                and src.resolve().is_relative_to(BACKUP.resolve()),
                "模型恢复路径冲突",
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            require(sha(src) == sha(dest) and not dest.is_symlink(), "模型恢复不完整")

        for name in ("dict.txt", "card.json"):
            restore(native / name, root / "registry/models" / key / name)
        restore(native / "code.zip", root / "registry/code" / card["source"]["commit"] / "code.zip")
        for w in card["weights"].values():
            restore(native / Path(w["path"]).name, root / w["path"])
        for mode in ("fp32", "w16"):
            require(admission[mode], "只允许已通过的 CPU 备选参加演示")
            source = BACKUP / (mode.upper() + "-已通过")
            v = read(source / "variant.json")
            require(
                v["mode"] == mode and v["id"] == read(PROOFS / "variants.json")[mode]["id"],
                "变体版本不符",
            )
            for name in ("variant.json", "det.onnx", "rec.onnx", "dict.txt"):
                restore(source / name, folder_for(v["id"], root) / name)
            (rid,) = [k for k, r in report["snapshots"].items() if r["mode"] == mode]
            old = request(cli, "requests/" + rid)
            require(
                old["source"] == "demo"
                and old["demo_id"] == report["demo_id"]
                and digest(old) == report["snapshots"][rid]["digest"],
                "缺少对应演示快照",
            )
            photo = cli.get(
                ORIGIN + "/api/requests/" + rid + "/image", timeout=12, allow_redirects=False
            )
            photo.raise_for_status()
            img = root / "demo.png"
            img.write_bytes(photo.content)
            uid = sha(img)
            require(uid == old["image_sha256"], "演示图发生变化")
            with CpuPair(key, v["id"], home=root) as pair:
                scored = pair.recognize(img, uid)
            proof[mode] = dict(
                request=rid,
                digest=digest(old),
                model=scored["model"],
                device=scored["device"],
                exact_matches=compare_prediction(scored, old),
                fields=len(scored["fields"]),
                regions=len(scored["regions"]),
                field_sha256=digest(scored["fields"]),
                region_sha256=digest(scored["regions"]),
            )
        require(
            not (root / "data").exists()
            and not (root / "evaluation").exists()
            and request(cli, "status")["deployment_id"] == live,
            "恢复时使用了实验目录或服务发生切换",
        )
    return dict(
        when=now(),
        archive_index=sha(index),
        deployment=live,
        scope="single_demo_only",
        demo=report["demo_id"],
        isolated_model_directory=True,
        shared_resources=["local WSL web Python environment", "current application code"],
        real_inference=True,
        images=1,
        validation_or_test_used=False,
        production_pointer_changed=False,
        details=proof,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify-only", action="store_true")
    action.add_argument(
        "--replay-demo", action="store_true", help="从归档恢复两个已通过的 CPU 版本，重放一张演示图"
    )
    args = parser.parse_args()
    if args.replay_demo:
        result = replay_demo()
        atomic_json(HOME / "audit/m5/archive-demo.json", result)
    else:
        result = archive(args.verify_only)
        atomic_json(HOME / "audit/m5/archive.json", result)
    print(json.dumps(result, ensure_ascii=False))
