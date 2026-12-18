"""Pack only the verified historical pair and reconstruction metadata for local use.

Photos, crops, annotations, private logs, test inputs and platform credentials stay in WSL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from nutri.experiment.rounds import read
from nutri.studio.client import digest
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m6 import require
from scripts.m4_archive import verify_sources

PUBLIC = ROOT / "evidence/m6"
TARGET = ROOT / "outputs/M6-历史模型-M0-s17.zip"
ALLOWED = {
    "weights/yolo11n.pt",
    "weights/ppocrv5.pdparams",
    "weights/dict.txt",
    "training/card.json",
    "training/dataset-manifest.json",
    "training/experiment.yaml",
    "training/code.zip",
    "training/det-curve.json",
    "training/rec-curve.json",
    "training/recipe.json",
    "evidence/seal.json",
    "evidence/reproduction.json",
    "evidence/validation.json",
    "evidence/evaluation-code.zip",
    "说明.md",
}


def verify(path, expected):
    require(
        path.is_file() and not path.is_symlink() and expected and set(expected) <= ALLOWED,
        "归档路径或允许范围不符",
    )
    with ZipFile(path) as z:
        require(
            z.testzip() is None
            and len(z.namelist()) == len(expected) + 1
            and set(z.namelist()) == set(expected) | {"checksums.json"}
            and json.loads(z.read("checksums.json")) == expected,
            "归档清单或文件数错误",
        )
        for name, h in expected.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == h, "归档成员摘要不一致 " + name)
    return dict(
        sha256=sha(path), bytes=path.stat().st_size, file_count=len(expected), verified=True
    )


def pack(path, assets, *, verify_only=False):
    require(
        assets
        and set(assets) <= ALLOWED
        and all(
            src.is_file() and not src.is_symlink() and sha(src) == h for src, h in assets.values()
        ),
        "原始文件与历史凭据不符",
    )
    checks = {k: h for k, (src, h) in assets.items()}
    if path.exists() or verify_only:
        return verify(path, checks)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "backup.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for name, (src, _) in sorted(assets.items()):
                z.write(src, arcname=name)
            z.writestr(
                "checksums.json", json.dumps(checks, sort_keys=True, ensure_ascii=False, indent=2)
            )
        verify(staged, checks)
        staged.rename(path)
    return verify(path, checks)


def validate(row, receipt):
    require(
        row["name"] == receipt["name"] == "M0-s17"
        and row["model"] == receipt["original"]
        and row["config"] == receipt["config"]
        and row["dataset"] == receipt["dataset"]
        and row["source_sha256"] == receipt["source"]["sha256"]
        and row["training_commit"] == receipt["source"]["commit"]
        and row["weights"] == {k: v["original_file"] for k, v in receipt["components"].items()}
        and receipt["all_parameters_equal"]
        and not receipt["locked_data_present"],
        "复训三元组不一致",
    )


def backup(verify_only=False, home=HOME):
    seal = read(PUBLIC / "seal.json")
    history = seal["body"]
    row = history["models"][0]
    proof = read(PUBLIC / "reproduction.json")
    validate(row, proof)
    require(
        seal == read(home / "audit/m6/seal.json")
        and digest(history) == seal["seal"]
        and sha(PUBLIC / "reproduction.json") == history["reproduction"]["receipt"],
        "封存来源无效",
    )
    card = read_card(row["model"], home)
    reg = home / "registry/models" / row["model"]
    run = home / "runs/m3" / card["binding"]
    manifest = home / "data/versions" / row["dataset"] / "manifest.json"
    source = home / "registry/code" / row["training_commit"]
    recipe = source / "tree/configs/experiment.yaml"
    verify_sources(manifest, source / "code.zip", recipe, card)
    require(digest(card["recipe"]) == row["config"], "配方不完整")
    evaluation = history["evaluation_source"]
    with tempfile.TemporaryDirectory(dir=home / "audit/m6") as t:
        work = Path(t)
        note = work / "说明.md"
        note.write_text(
            "# R0 种子 17 · 本机历史模型\n\n原版编号 `"
            + row["model"]
            + "`。独立复训的两份模型文件与原件逐字节一致，本包各保存一份。\n\n"
            "1. `weights` 含 YOLO、PaddleOCR 和字典。`training/card.json` 把两份权重绑定到数据、配方和代码。\n"
            "2. `training/recipe.json` 包含实际种子与模式。`training/experiment.yaml` 为公共配置。`training/code.zip` 是原始训练源码。\n"
            "3. `training/dataset-manifest.json` 对应本机 WSL 的 `$NUTRI_HOME/data/versions/"
            + row["dataset"]
            + "`。训练图片与标注留在该目录。\n"
            "4. `evidence` 含历史验证、独立复训和正式封存材料。测试图片与参考只读保留在本机，不包含在本包。\n"
            "5. 复训受新的前台监督器约束，见 `evidence/evaluation-code.zip` 内的 `scripts/m6_retrain.py` 和 `scripts/m6_supervisor.py`。"
            "已完成的复训再次运行时会校验已有凭据。实际重放使用开发机 NutriLoop 项目根目录的 `M6-重放历史模型.cmd`。\n\n"
            "需要已安装的本机依赖和官方初始化资产。此包只用于本机核查，不单独分发。保留第三方来源及许可信息。\n",
            encoding="utf-8",
        )
        full = work / "recipe.json"
        atomic_json(full, card["recipe"])
        assets = {
            "weights/dict.txt": (reg / "dict.txt", row["dictionary"]),
            "training/code.zip": (source / "code.zip", row["source_sha256"]),
            "training/card.json": (reg / "card.json", sha(reg / "card.json")),
            "training/dataset-manifest.json": (manifest, sha(manifest)),
            "training/experiment.yaml": (recipe, sha(recipe)),
            "training/recipe.json": (full, sha(full)),
            "evidence/reproduction.json": (
                PUBLIC / "reproduction.json",
                history["reproduction"]["receipt"],
            ),
            "evidence/seal.json": (PUBLIC / "seal.json", sha(PUBLIC / "seal.json")),
            "evidence/validation.json": (
                run / "validation/metrics.json",
                read(ROOT / "evidence/m4/model-cards.json")[0]["metrics_sha256"],
            ),
            "evidence/evaluation-code.zip": (
                home / "registry/code" / evaluation["commit"] / "code.zip",
                evaluation["sha256"],
            ),
            "说明.md": (note, sha(note)),
        }
        for kind, w in card["weights"].items():
            assets["weights/" + Path(w["path"]).name] = (home / w["path"], row["weights"][kind])
            assets["training/" + kind + "-curve.json"] = (
                run / kind / "curve.json",
                w["trace_sha256"],
            )
        require(set(assets) == ALLOWED, "历史模型归档范围不完整")
        info = pack(TARGET, assets, verify_only=verify_only)
    return dict(
        **info,
        scope="local_model_and_metadata_only",
        name=row["name"],
        model=row["model"],
        training_commit=row["training_commit"],
        dataset=row["dataset"],
        recipe=row["config"],
        images_included=False,
        annotations_included=False,
        locked_answers_included=False,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    info = backup(p.parse_args().verify_only)
    atomic_json(HOME / "audit/m6/archive.json", info)
    print(json.dumps(info, ensure_ascii=False))
