"""Back up 21 verified dual-model versions as local files. Exclude photos, labels and credentials."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import yaml

from nutri.experiment.rounds import read
from nutri.studio.client import digest
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m4 import audit

BACKUP = ROOT / "outputs/M4-本机模型归档"
PROOFS = ROOT / "evidence/m4"


def verify_copy(root, checks):
    files = {}
    for f in root.rglob("*"):
        if f.is_symlink():
            raise ValueError("归档中存在链接")
        if f.is_file() and f != root / "checksums.json":
            files[f.relative_to(root).as_posix()] = sha(f)
    if not checks or files != checks:
        raise ValueError("模型归档存在缺失、多余或损坏的文件")


def verify_sources(manifest, archive, recipe, card):
    """A checksum calculated after copying must not certify an already inconsistent source."""
    content = read(manifest)
    version = content.pop("version", None)
    if (
        version != card["dataset"]
        or digest(content) != version
        or content.get("scope") != "training"
        or content.get("training_eligible") is not True
    ):
        raise ValueError("训练清单正文与数据集版本不一致")
    if sha(archive) != card["source"]["sha256"]:
        raise ValueError("归档源码与模型绑定不符")
    with ZipFile(archive) as z:
        config = z.read("configs/experiment.yaml")
    expected = {k: v for k, v in card["recipe"].items() if k not in {"seed", "mode"}}
    if recipe.read_bytes() != config or yaml.safe_load(config) != expected:
        raise ValueError("训练配置、源码包和模型卡不一致")


def expected(home=HOME):
    status = audit(PROOFS, bootstrap=True)
    if status["models"] != 21 or status["pairs"] != 9:
        raise ValueError("只能归档完整三轮")
    result = {}
    for row in read(PROOFS / "model-cards.json"):
        card = read_card(row["model"], home)
        n = row["round"]
        prefix = (f"R{n}-{row['strategy']}-" if n else "R0-") + str(row["seed"]) + "/"
        reg = home / "registry/models" / card["id"]
        src = card["source"]["commit"]
        source = home / "registry/code" / src
        data = home / "data/versions" / card["dataset"]
        run = home / "runs/m3" / card["binding"]
        if (
            card["dataset"] != row["dataset"]
            or card["recipe"] != row["recipe"]
            or card["source"] != row["source"]
            or sha(run / "validation/metrics.json") != row["metrics_sha256"]
        ):
            raise ValueError("本机模型与已验收证据不同")
        verify_sources(
            data / "manifest.json",
            source / "code.zip",
            source / "tree/configs/experiment.yaml",
            card,
        )
        result["源码/" + src + ".zip"] = source / "code.zip"
        result["源码/" + src + ".yaml"] = source / "tree/configs/experiment.yaml"
        result[prefix + "dataset-manifest.json"] = data / "manifest.json"
        result[prefix + "validation.json"] = run / "validation/metrics.json"
        result[prefix + "card.json"] = reg / "card.json"
        result[prefix + "dict.txt"] = reg / "dict.txt"
        for kind, w in card["weights"].items():
            curve = run / kind / "curve.json"
            if (
                sha(curve) != row["weights"][kind]["trace_sha256"]
                or sha(home / w["path"]) != row["weights"][kind]["sha256"]
            ):
                raise ValueError("训练曲线或权重已变更")
            result[prefix + kind + "-curve.json"] = curve
            result[prefix + Path(w["path"]).name] = home / w["path"]
    return result


def archive(verify_only=False):
    entries = expected()
    checks = {name: sha(f) for name, f in sorted(entries.items())}
    if BACKUP.exists():
        if read(BACKUP / "checksums.json") != checks:
            raise ValueError("本地已有不同归档，已保留原件")
        verify_copy(BACKUP, checks)
    elif verify_only:
        raise ValueError("本机副本尚未建立")
    else:
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BACKUP.parent) as staging:
            dest = Path(staging) / "bundle"
            for name, f in entries.items():
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, path)
            verify_copy(dest, checks)
            atomic_json(dest / "checksums.json", checks)
            dest.rename(BACKUP)
    return dict(
        models=21,
        files=len(entries),
        bytes=sum(p.stat().st_size for p in entries.values()),
        index_sha256=sha(BACKUP / "checksums.json"),
        checked=True,
        contains_images=False,
        contains_annotations=False,
        local_only=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    result = archive(p.parse_args().verify_only)
    atomic_json(HOME / "audit/m4/archive.json", result)
    print(json.dumps(result, ensure_ascii=False))
