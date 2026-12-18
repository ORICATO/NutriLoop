"""Re-evaluate a selected historical pair using its archived program on validation only.

The temporary run can resolve the local runtimes, the official weights and validation images.
Training images, test images, test labels and previous predictions are never copied to it.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from nutri.experiment.rounds import ARMS, SEEDS, previous_round, read, tag
from nutri.studio.client import digest
from nutri.studio.reference import now
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha

ALLOWED = (
    "audit/m2/milestone.json",
    "audit/m2/reference-receipt.json",
    "m2/private/frozen/manifest.json",
    "m2/private/frozen/parts/",
    "data/validation/",
    "registry/code/",
    "registry/models/",
    "weights/",
    "runs/m3/",
)


def copied(home, work, relative):
    path = Path(relative)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not any(
            str(path) == key or key.endswith("/") and str(path).startswith(key) for key in ALLOWED
        )
    ):
        raise ValueError("重放只接受白名单中的相对路径")
    src = home / path
    to = work / path
    if (
        src.is_symlink()
        or src.resolve() != src.absolute()
        or not to.resolve().is_relative_to(work.resolve())
        or to.exists()
        or to.is_symlink()
    ):
        raise ValueError("无法隔离文件")
    to.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, to)
    if sha(to) != sha(src):
        raise ValueError("重放副本损坏")
    return to


def target(n, arm, seed, home=HOME):
    if (
        type(n) is not int
        or type(seed) is not int
        or seed not in SEEDS
        or arm not in (("R0",) if n == 0 else ARMS)
    ):
        raise ValueError("必须指定一种策略和一个正式种子")
    if n == 0:
        model = read(home / "audit/m3/baseline-models.json")["models"][str(seed)]
        (slot,) = [
            r
            for r in read(home / "audit/m3/baseline-validation.json")["models"]
            if r["model"] == model
        ]
    else:
        tag(n)
        slot = previous_round(n, home)["arms"][str(seed)][arm]
    card = read_card(slot["model"], home)
    folder = home / "runs/m3" / card["binding"] / "validation"
    record = read(folder / "metrics.json")
    if (
        record["model"] != card["id"]
        or record["dataset"] != card["dataset"]
        or record["seed"] != seed
        or record["images"] != 30
        or record["scope"] != "validation"
        or card.get("strategy", "R0") != arm
        or card.get("round", 0) != n
        or card["mode"] != ("baseline" if n == 0 else "evolution")
        or record["version"] != card["recipe"]["validation"]["version"]
        or record["outputs_sha256"] != slot["outputs_sha256"]
    ):
        raise ValueError("重放目标与正式版本不一致")
    return card, record, folder


def compare(original, actual):
    if (
        original["scope"] != "validation"
        or original["images"] != 30
        or original["device"] != "gpu:0"
    ):
        raise ValueError("只重放在同一 GPU 配置上保存的 30 张验证记录")
    # Output hashes contain per-image timing. The field payload is compared separately.
    excluded = {"when", "latency", "load_s", "outputs_sha256"}
    if set(original) != set(actual):
        raise ValueError("评估回执字段缺失")
    checks = {k: actual[k] == original[k] for k in sorted(set(original) - excluded)}
    if not all(checks.values()):
        raise ValueError("非计时指标异常：" + ", ".join(k for k, v in checks.items() if not v))
    return checks


def field_digest(predictions):
    keys = (
        "nutrient",
        "basis",
        "operator",
        "value",
        "unit",
        "status",
        "nrv_percent",
        "reference_status",
        "issues",
    )
    return digest(
        {uid: [{k: f[k] for k in keys} for f in row["fields"]] for uid, row in predictions.items()}
    )


def replay(n, arm, seed, home=HOME):
    card, record, original = target(n, arm, seed, home)
    model = card["id"]
    original_sig = sha(original / "metrics.json")
    original_fields = field_digest(read(original / "predictions.json"))
    with tempfile.TemporaryDirectory(dir=home / "m4") as temp:
        work = Path(temp)

        def copy(rel):
            return copied(home, work, rel)

        archive = copy("registry/code/" + card["source"]["commit"] + "/code.zip")
        if sha(archive) != card["source"]["sha256"]:
            raise ValueError("训练程序归档不匹配")
        with zipfile.ZipFile(archive) as z:
            if any(Path(k).is_absolute() or ".." in Path(k).parts for k in z.namelist()):
                raise ValueError("归档包含越界路径")
            z.extractall(work / "src")
        for name, expected in record["code"].items():
            if sha(work / "src" / name) != expected:
                raise ValueError("历史评估程序不匹配")
        # Only official initialization assets and pinned dependencies are shared with the main workspace.
        for link in ("env", "vendor", "weights"):
            (work / link).symlink_to(home / link, target_is_directory=True)
        for name in ("card.json", "dict.txt"):
            copy("registry/models/" + model + "/" + name)
        for obj in card["weights"].values():
            copy(obj["path"])
        for name in ALLOWED[:3]:
            copy(name)
        for p in (home / "m2/private/frozen/parts").glob("*.json"):
            copy(p.relative_to(home))
        val = home / "data/validation" / card["split"]
        for p in val.rglob("*"):
            if p.is_file():
                copy(p.relative_to(home))
        if any(
            (work / name).exists()
            for name in ("evaluation", "data/versions", "data/test", "m2/private/frozen/test")
        ):
            raise ValueError("隔离目录混入不相关数据")
        env = dict(
            os.environ,
            NUTRI_HOME=str(work),
            PYTHONPATH=str(work / "src"),
            YOLO_CONFIG_DIR=str(work / "cache/yolo"),
            YOLO_OFFLINE="true",
            CUDA_VISIBLE_DEVICES="",
            NVIDIA_VISIBLE_DEVICES="void",
            PYTHONNOUSERSITE="1",
        )
        with (home / "audit/gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; from nutri.experiment.evaluate import evaluate; evaluate(sys.argv[1])",
                    model,
                ],
                cwd=work / "src",
                env=env,
                check=True,
                timeout=480,
            )
        produced = work / "runs/m3" / card["binding"] / "validation"
        actual = read(produced / "metrics.json")
        checks = compare(record, actual)
        if (
            sha(produced / "predictions.json") != actual["outputs_sha256"]
            or field_digest(read(produced / "predictions.json")) != original_fields
            or sha(original / "predictions.json") != record["outputs_sha256"]
            or sha(original / "metrics.json") != original_sig
        ):
            raise ValueError("重放后的字段内容不同或原始验证文件有变动")
        receipt = dict(
            when=now(),
            scope="validation",
            training_run=False,
            locked_test_present=False,
            training_set_present=False,
            device="gpu:0",
            model=model,
            round=n,
            strategy=arm,
            seed=seed,
            images=30,
            fields=150,
            field_content=original_fields,
            dataset=card["dataset"],
            config=digest(card["recipe"]),
            code=card["source"]["commit"],
            archive=sha(archive),
            validation=record["version"],
            checks=checks,
            field_f1=actual["e2e"]["f1"],
            text_accuracy=actual["text"]["accuracy"],
            map50=actual["map50"],
            original_latency=record["latency"]["elapsed_ms"],
            replay_latency=actual["latency"]["elapsed_ms"],
        )
    location = home / "audit/m4" / ("R0" if n == 0 else tag(n)) / f"replay-{arm}-{seed}.json"
    atomic_json(location, receipt)
    return receipt


def display(result):
    """The console keeps the complete reproduction triple visible at the defense."""
    if (
        result["scope"] != "validation"
        or not result["checks"]
        or not all(result["checks"].values())
        or result["images"] != 30
        or result["fields"] != 150
    ):
        raise ValueError("重放回执不完整")
    original = result["original_latency"]["p95_ms"]
    reproduced = result["replay_latency"]
    return "\n".join(
        [
            f"R{result['round']} · {result['strategy']} · 种子 {result['seed']} · 验证集重放通过",
            f"验证 {result['images']} 张，{result['fields']} 个字段，{len(result['checks'])} 项非计时核查一致。",
            f"五类 mAP@0.5  {result['map50']:.2%}    人工框文本准确率  {result['text_accuracy']:.2%}    字段 F1  {result['field_f1']:.2%}",
            f"重放 P50 / P95  {reproduced['p50_ms']:.1f} / {reproduced['p95_ms']:.1f} ms    原始 P95  {original:.1f} ms",
            f"模型版本    {result['model']}",
            f"数据集版本  {result['dataset']}",
            f"训练配置    {result['config']}",
            f"代码提交    {result['code']}",
            f"验证集版本  {result['validation']}",
            "使用已有权重独立推理，未训练、未切换服务、未评估锁定测试集。",
        ]
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("round", type=int, choices=(0, 1, 2, 3))
    p.add_argument("arm", choices=("R0", *ARMS))
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    try:
        result = replay(args.round, args.arm, args.seed)
    except BlockingIOError:
        raise SystemExit("显卡正由项目中的其他任务使用。请等待当前任务结束后重试。") from None
    print(display(result))
