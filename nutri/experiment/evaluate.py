"""R0 evaluation on validation only. No code path here accepts a test image directory."""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from statistics import mean

import numpy as np

from nutri.fields.metrics import score_fields, score_text
from nutri.fields.parse import parse
from nutri.fields.types import REGION_KINDS, Region
from nutri.service.inference import Engine, images_for
from nutri.studio.codec import decode
from nutri.studio.reference import now, truth
from nutri.studio.timing import iou
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha


def ap50(targets, detections):
    """Interpolated AP on 101 recall points, one match per target at IoU >= 0.50."""
    n = sum(len(items) for items in targets.values())
    if not n:
        return None
    if not detections:
        return 0.0
    used = set()
    hits = []
    for uid, confidence, box in sorted(detections, key=lambda x: -x[1]):
        best, idx = max(
            ((iou(box, b), j) for j, b in enumerate(targets.get(uid, [])) if (uid, j) not in used),
            default=(0, None),
        )
        hit = best >= 0.5
        if hit:
            used.add((uid, idx))
        hits.append(int(hit))
    tp = np.cumsum(hits)
    recall = tp / n
    precision = tp / np.arange(1, len(tp) + 1)
    return float(np.mean([precision[recall >= p / 100].max(initial=0.0) for p in range(101)]))


def classify(gt, pred, has_table):
    if not has_table:
        return "table_missing"
    if pred.status == "missing":
        return "name_missing"
    if pred.basis != gt.basis or "invalid_basis" in pred.issues:
        return "basis"
    if "wrong_unit" in pred.issues or (pred.unit and pred.unit != gt.unit):
        return "unit"
    if pred.status != "ok":
        return "amount_or_row"
    if pred.value != gt.value:
        if (
            pred.value
            and gt.value
            and (pred.value / gt.value in (10, 100) or gt.value / pred.value in (10, 100))
        ):
            return "decimal_scale"
        return "value"
    if pred.operator != gt.operator:
        return "operator"
    return "correct"


def evaluate_rows(predictions, references):
    if set(predictions) != set(references) or not predictions:
        raise ValueError("验证图片与参考必须精确匹配")
    all_true, all_fields, manual, oracle = [], [], [], []
    detections = defaultdict(list)
    targets = {k: defaultdict(list) for k in REGION_KINDS}
    text_ref, text_pred = {}, {}
    errors = Counter()
    exact = 0
    for uid, (s, regs) in references.items():
        resp = predictions[uid]
        actual = truth(s, regs)
        all_true.extend(actual)
        observed = [Region(**r) for r in resp["regions"]]
        if any(r.image_id != uid for r in observed):
            raise ValueError("跨图预测")
        predicted = [replace(x, image_id=uid) for x in parse(observed)]
        all_fields.extend(predicted)
        by_key = {f.nutrient: f for f in predicted}
        ok = True
        for f in actual:
            pred = by_key[f.nutrient]
            label = classify(f, pred, any(r.kind == "table" for r in observed))
            errors[label] += 1
            if (
                label != "correct"
                or pred.reference_status != "ok"
                or pred.nrv_percent != f.nrv_percent
            ):
                ok = False
        exact += ok
        for row in resp["raw"]:
            detections[REGION_KINDS[row["kind"]]].append((uid, row["confidence"], row["box"]))
        readable = [r for r in regs if r.kind != "table" and r.readability == "readable"]
        readings = {
            r.region_id: text for r, (text, _) in zip(readable, resp["reference_ocr"], strict=True)
        }
        for r in regs:
            targets[r.kind][uid].append(r.box)
            if r.region_id in readings:
                text_ref[uid, r.region_id] = r.text
                text_pred[uid, r.region_id] = readings[r.region_id]
        # Geometry and transcription can be isolated without borrowing manual row IDs.
        geometry = [replace(r, row_id=None, basis_id=None) for r in regs]
        oracle.extend(parse(geometry))
        manual.extend(parse([replace(r, text=readings.get(r.region_id, r.text)) for r in geometry]))
    per_class = {k: ap50(targets[k], detections[k]) for k in REGION_KINDS}

    def percentile(values):
        return dict(
            p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95))
        )

    return dict(
        images=len(references),
        ap50=per_class,
        map50=mean(x for x in per_class.values() if x is not None),
        text=score_text(text_pred, text_ref),
        e2e=score_fields(all_fields, all_true),
        manual_ocr=score_fields(manual, all_true),
        manual_text=score_fields(oracle, all_true),
        tables_exact=exact,
        table_accuracy=exact / len(references),
        errors=dict(errors),
        serious_basis_or_unit=errors["basis"] + errors["unit"],
        latency={
            key: percentile([x[key] for x in predictions.values()])
            for key in ("elapsed_ms", "det_ms", "rec_ms")
        },
    )


def validation_reference(home):
    images = images_for("validation", home)
    receipt = json.loads((home / "audit/m2/reference-receipt.json").read_text())
    path = home / "data/validation" / receipt["split"] / "annotations.jsonl"
    refs = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        uid = record["sample"]["image_id"]
        s, _ = images[uid]
        if uid in refs or s.usage != "validation" or record["approval"]["usage"] != "validation":
            raise ValueError("参考跨区或重复")
        refs[uid] = (s, decode(uid, record["result"], s.width, s.height))
    if set(refs) != set(images) or len(refs) != 30:
        raise ValueError("验证分区不完整")
    return images, refs, receipt["roles"]["validation"]["version"]


def evaluate(model_id, home=HOME):
    images, refs, version = validation_reference(home)
    card = read_card(model_id, home)
    outputs = {}
    start = time.perf_counter()
    with Engine(model_id, home=home) as model:
        load_s = time.perf_counter() - start
        for uid in sorted(images)[:5]:
            model.recognize(images[uid][1], uid)
        for uid in sorted(images):
            boxes = [
                r.box for r in refs[uid][1] if r.kind != "table" and r.readability == "readable"
            ]
            # The ordinary call finishes before manual-box OCR and both are scored separately.
            outputs[uid] = model.recognize(images[uid][1], uid, boxes)
    metrics = evaluate_rows(outputs, refs)
    folder = home / "runs/m3" / card["binding"] / "validation"
    atomic_json(folder / "predictions.json", outputs)
    record = dict(
        **metrics,
        version=version,
        scope="validation",
        model=model_id,
        dataset=card["dataset"],
        mode=card["mode"],
        seed=card["seed"],
        device="gpu:0",
        warmup=5,
        load_s=load_s,
        when=now(),
        code={
            p: sha(ROOT / p)
            for p in (
                "nutri/experiment/evaluate.py",
                "nutri/service/inference.py",
                "nutri/fields/parse.py",
                "nutri/service/model_worker.py",
            )
        },
        weights_bytes=sum(x["bytes"] for x in card["weights"].values()),
        outputs_sha256=sha(folder / "predictions.json"),
    )
    atomic_json(folder / "metrics.json", record)
    return record


def run(mode, home=HOME):
    if mode not in ("warm", "baseline"):
        raise ValueError("只开放验证集评估")
    location = home / "audit/m3"
    receipt = json.loads((location / (mode + "-models.json")).read_text())
    if receipt["mode"] != mode or set(receipt["models"]) != (
        {"17"} if mode == "warm" else {"17", "43", "89"}
    ):
        raise ValueError("基线模型不齐全")
    rows = []
    for k, model_id in receipt["models"].items():
        row = evaluate(model_id, home)
        if row["mode"] != mode or row["seed"] != int(k) or row["dataset"] != receipt["dataset"]:
            raise ValueError("模型与实验配置不一致")
        print(
            k,
            "mAP50",
            round(row["map50"], 4),
            "text_acc",
            round(row["text"]["accuracy"], 4),
            "field_F1",
            round(row["e2e"]["f1"], 4),
            "latency",
            row["latency"]["elapsed_ms"],
            "errors",
            row["errors"],
            flush=True,
        )
        rows.append(row)
    atomic_json(location / (mode + "-validation.json"), dict(scope="validation", models=rows))


if __name__ == "__main__":
    os.umask(0o077)
    run(sys.argv[1])
