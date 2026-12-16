"""Run the *unmodified* official CTC reader on fixed, visible development cells.

Coordinates and comparison strings are visual notes, not human-reviewed annotations.
No training, example mining, field matching or automatic box detection takes place here.
"""

from __future__ import annotations

import json
import math
import os
import sys
import unicodedata
from collections import Counter

import numpy as np

from nutri.train.supervise import atomic_json, run, session
from scripts.assets import HOME, INDEX, ROOT, sha, validate
from scripts.probe import gpu_granted, paddle_recognizer

AUDIT = HOME / "audit"
CELLS = ROOT / "configs/dev_cells.json"


def decode(probs, vocab):
    """Greedy CTC. Repeated nonblank codes are retained only across a blank."""
    chosen = probs.argmax(1)
    keep = (chosen != 0) & np.r_[True, chosen[1:] != chosen[:-1]]
    text = "".join(vocab[i] for i in chosen[keep])
    score = float(probs.max(1)[keep].mean()) if keep.any() else 0.0
    return text, score


def cells(row, example):
    if not (
        row["uid"] == example["uid"]
        and row["preview"] == example["preview"]
        and row["source_id"] == "off-aws"
        and row["audit_viewed"]
        and not row["quarantined"]
    ):
        raise ValueError("仅允许检查已看过并隔离的开发样例")
    for kind, _, (x0, y0, x1, y1) in example["cells"]:
        if kind not in {"name", "amount", "reference_pct", "basis"} or not (
            0 <= x0 < x1 <= row["width"] and 0 <= y0 < y1 <= row["height"]
        ):
            raise ValueError("图块越界或类别有误")
    return example["cells"]


def normalize(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def predict_examples():
    if not gpu_granted():
        raise PermissionError("需要前台短测窗口")
    entry = INDEX["models"][1]
    if not validate(HOME / entry["path"], entry):
        raise ValueError("预训练文件摘要异常")
    import cv2
    import paddle

    paddle.set_device("gpu:0")
    model, vocab = paddle_recognizer(paddle)
    model.eval()
    rows = {r["uid"]: r for r in json.loads((AUDIT / "inventory.json").read_text())}
    records = []
    for ex in json.loads(CELLS.read_text())["examples"]:
        row = rows[ex["uid"]]
        jobs = cells(row, ex)
        filename = row["ocr_key"][5:].replace("/", "_").replace(".json.gz", ".jpg")
        path = HOME / "data/sources/off-aws/images" / filename
        if sha(path) != row["sha256"]:
            raise ValueError(filename)
        image = cv2.imread(str(path))
        if image.shape[:2] != (row["height"], row["width"]):
            raise ValueError("尺寸发生变化")
        inputs = []
        for kind, ref, (x0, y0, x1, y1) in jobs:
            crop = image[y0:y1, x0:x1]
            width = min(320, math.ceil(48 * crop.shape[1] / crop.shape[0]))
            arr = np.zeros((3, 48, 320), dtype=np.float32)
            arr[:, :, :width] = (
                cv2.resize(crop, (width, 48)).transpose(2, 0, 1).astype("float32") / 127.5 - 1.0
            )
            inputs.append(arr)
        with paddle.no_grad():
            outputs = model(paddle.to_tensor(np.stack(inputs))).numpy()
        for result, (kind, ref, _) in zip(outputs, jobs, strict=True):
            text, score = decode(result, vocab)
            records.append(
                dict(
                    preview=row["preview"],
                    kind=kind,
                    visual_note=ref,
                    prediction=text,
                    equal=normalize(text) == normalize(ref),
                    confidence=round(score, 5),
                )
            )
    return dict(
        scope="development_only",
        human_reviewed=False,
        eligible_for_training=False,
        detection="fixed_visual_boxes",
        normalization="NFKC; remove whitespace; case-sensitive",
        device=paddle.device.get_device(),
        training_steps=0,
        model_sha256=entry["sha256"],
        config_sha256=sha(CELLS),
        compared=len(records),
        equal=sum(r["equal"] for r in records),
        same_by_kind=dict(Counter(r["kind"] for r in records if r["equal"])),
        records=records,
    )


def main():
    if "--child" in sys.argv:
        print("CELLS=" + json.dumps(predict_examples(), ensure_ascii=False, allow_nan=False))
        return
    with session(HOME) as window:
        env = {
            **os.environ,
            "NUTRI_WINDOW_ID": window.uid,
            "CUDA_VISIBLE_DEVICES": "0",
            "NVIDIA_VISIBLE_DEVICES": "0",
            "PYTHONPATH": str(ROOT),
        }
        cmd = [HOME / "env/rec/bin/python", "-m", "scripts.read_cells", "--child"]
        _, log = run(cmd, AUDIT / "logs/cells.log", env, window=window)
        result = json.loads(
            next(line[6:] for line in log.splitlines() if line.startswith("CELLS="))
        )
    if result["device"] != "gpu:0" or result["compared"] != 48:
        raise ValueError("开发检查失败")
    atomic_json(AUDIT / "dev-cells.json", result)
    print(
        "GPU, development comparison",
        result["equal"],
        "/",
        result["compared"],
        result["same_by_kind"],
    )
    for r in result["records"]:
        if not r["equal"]:
            print(r["preview"], r["kind"], r["visual_note"], "->", r["prediction"])


if __name__ == "__main__":
    main()
