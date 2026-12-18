"""One explicit, parent-supervised incremental execution in a private NUTRI_HOME."""

from __future__ import annotations

import argparse
import ctypes
import os
import signal

from nutri.data.intake import store_bytes
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import freeze_json, read
from nutri.experiment.train import segment_end, verify_code
from nutri.studio.client import digest
from nutri.train.pair import gpu_window, read_card, run_component
from scripts.assets import HOME, OCR_DIR, sha
from scripts.verify_m3 import curve_check


def train(contract):
    identity = contract["identity"]
    binding = digest(identity)
    if (HOME / "data/validation").exists():
        raise ValueError("训练环境不可包含验证材料")
    snap = verify_snapshot(HOME / "data/versions" / identity["dataset"])
    if (
        snap["parent"] != identity["parent_dataset"]
        or not snap["training_eligible"]
        or snap["scope"] != "training"
        or snap["stats"]["images"] != contract["budget"]["images"]
    ):
        raise ValueError("子版本清单不匹配")
    code = verify_code(identity["source"], HOME)
    dictionary = HOME / "vendor" / OCR_DIR / "ppocr/utils/dict/ppocrv5_dict.txt"
    if sha(dictionary) != identity["dictionary"]:
        raise ValueError("字典摘要不符")
    run = HOME / "runs/m3" / binding
    freeze_json(run / "spec.json", identity)
    weights = {}
    with gpu_window(binding, HOME, foreground=True) as window:
        for kind in ("det", "rec"):
            item = run_component(
                kind,
                run,
                snap,
                dict(identity["recipe"], binding=binding),
                window,
                code,
                HOME,
                segment_planner=segment_end,
            )
            steps = identity["recipe"][kind]["baseline_steps"]
            curve_check(read(run / kind / "curve.json"), steps)
            if item["profile"]["steps"] != steps:
                raise ValueError("训练未达更新预算")
            weights[kind] = item
            print("completed", kind, steps, "updates", flush=True)
    body = dict(**identity, binding=binding, weights=weights)
    key = digest(body)
    reg = HOME / "registry/models" / key
    store_bytes(reg / "dict.txt", dictionary.read_bytes())
    freeze_json(reg / "card.json", dict(**body, id=key))
    read_card(key, HOME)
    freeze_json(
        HOME / "trained.json", dict(binding=binding, model=key, dataset=identity["dataset"])
    )


def validate(contract):
    from nutri.experiment.evaluate import evaluate

    r = read(HOME / "trained.json")
    if digest(contract["identity"]) != r["binding"]:
        raise ValueError("训练与验证版本不符")
    model = read_card(r["model"], HOME)
    scores = evaluate(model["id"], HOME)
    if scores["scope"] != "validation" or scores["images"] != 30:
        raise ValueError("验证分区错误")
    folder = HOME / "runs/m3" / model["binding"] / "validation"
    freeze_json(
        HOME / "validated.json",
        dict(
            model=model["id"],
            metrics=sha(folder / "metrics.json"),
            predictions=sha(folder / "predictions.json"),
            version=scores["version"],
        ),
    )
    print("validation", model["id"], scores["e2e"]["f1"], flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["train", "validate"])
    args = p.parse_args()
    # Under WSL, lose the worker with the foreground parent, even during blocked framework calls.
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise RuntimeError("前台监督不可用")
    if (
        not os.environ.get("NUTRI_JOB_PARENT")
        or int(os.environ["NUTRI_JOB_PARENT"]) != os.getppid()
    ):
        raise PermissionError("需由在运行的迭代控制器启动")
    contract = read(HOME / "contract.json")
    if (
        contract["identity"]["job"] != HOME.name
        or (HOME / "evaluation").exists()
        or (HOME / "data/test").exists()
        or (HOME / "m2/private/frozen/test").exists()
    ):
        raise ValueError("作业隔离检查失败")
    (train if args.phase == "train" else validate)(contract)


if __name__ == "__main__":
    main()
