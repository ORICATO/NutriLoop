"""Evaluate the unchanged detector and recognizer on the 30 development products.

No configurable path to a reference, no test data and no app feedback. All
alternatives see identical boxes and text. The original archived evaluation
remains unmodified. Executing with --gpu additionally performs fresh inference.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import time
from collections import Counter

import numpy as np

from nutri.experiment.evaluate import classify, validation_reference
from nutri.experiment.rounds import read
from nutri.fields.metrics import score_fields
from nutri.fields.refine import MODES, VERSION, render, resolve
from nutri.fields.types import Region
from nutri.service.inference import Engine
from nutri.studio.client import digest
from nutri.studio.reference import now, truth
from nutri.studio.timing import iou
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha


def inputs_ok(rows, refs, *, expected=30):
    if len(refs) != expected or set(rows) != set(refs):
        raise ValueError("验证分母或商品不同")
    for uid, (sample, _) in refs.items():
        if (
            sample.usage != "validation"
            or sample.image_id != uid
            or any(r["image_id"] != uid for r in rows[uid]["regions"])
        ):
            raise ValueError("验证工具仅接受同图的开发验证预测")


def measure(cases):
    targets = []
    values = []
    errors = Counter()
    matched = Counter()
    wrong = Counter()
    nrv = nrv_ok = exact = 0
    for labels, output, regions, annotated in cases:
        expected = {r.nutrient: r for r in labels}
        observed = {r.region_id: r for r in regions}
        targets.extend(labels)
        values.extend(output.fields)
        present = any(r.kind == "table" for r in regions)
        table_ok = True
        for f in output.fields:
            t = expected[f.nutrient]
            kind = classify(t, f, present)
            if kind == "name_missing" and "amount_missing" in f.issues:
                kind = "amount_or_row"
            errors[kind] += 1
            reference_ok = (
                f.reference_status == "ok"
                and f.nrv_percent == t.nrv_percent
                and t.basis == f.basis
            )
            if f.reference_status == "ok":
                nrv += 1
            nrv_ok += int(reference_ok)
            if kind != "correct" or not reference_ok:
                table_ok = False
            # An identical value printed twice can hide a wrong association.
            # Count these only where the chosen region overlaps a known GT box.
            for role, status in (
                ("amount", f.status),
                ("reference", f.reference_status),
            ):
                if status != "ok":
                    continue
                picked = observed.get(f.evidence.get(role))
                if not picked:
                    continue
                candidates = sorted(
                    (
                        (iou(picked.box, r.box), r.region_id)
                        for r in annotated
                        if r.kind == picked.kind
                    ),
                    reverse=True,
                )
                if (
                    not candidates
                    or candidates[0][0] < 0.5
                    or (len(candidates) > 1 and candidates[1][0] == candidates[0][0])
                ):
                    continue
                matched[role] += 1
                if candidates[0][1] != t.evidence[role]:
                    wrong[role] += 1
        exact += int(table_ok)
    s = score_fields(values, targets)
    return dict(
        images=len(cases),
        reference_fields=s["reference_fields"],
        tp=s["tp"],
        fp=s["fp"],
        fn=s["fn"],
        precision=s["precision"],
        recall=s["recall"],
        amount_emitted=s["emitted"],
        coverage=s["coverage"],
        field_f1=s["f1"],
        nrv_correct=nrv_ok,
        nrv_emitted=nrv,
        nrv_wrong=nrv - nrv_ok,
        nrv_accuracy=s["nrv_accuracy"],
        tables_exact=exact,
        errors=dict(errors),
        serious=errors["unit"] + errors["basis"],
        decimal=errors["decimal_scale"],
        amount_mispaired=wrong["amount"],
        nrv_mispaired=wrong["reference"],
        amount_box_matched=matched["amount"],
        nrv_box_matched=matched["reference"],
    )


def guard(old, new):
    failures = []
    for m in (old, new):
        if m["images"] != 30 or m["reference_fields"] != 150:
            failures.append("denominator")
        if not math.isfinite(m["p95_ms"]) or m["p95_ms"] <= 0:
            failures.append("invalid_latency")
    if not (1 >= new["field_f1"] >= 0.70 and new["field_f1"] > old["field_f1"]):
        failures.append("field_f1")
    for name in ("nrv_correct", "amount_emitted", "tables_exact"):
        if new[name] < old[name]:
            failures.append(name)
    for name in (
        "fp",
        "nrv_wrong",
        "decimal",
        "serious",
        "amount_mispaired",
        "nrv_mispaired",
    ):
        if new[name] > old[name]:
            failures.append(name)
    if new["p95_ms"] > min(1000, 1.10 * old["p95_ms"]):
        failures.append("latency")
    return dict(
        passed=not failures,
        reasons=failures,
        scope="development_only",
        auto_publish=False,
    )


def load_validation():
    k = read(ROOT / "evidence/m5/selection.json")["parent"]
    card = read_card(k, HOME)
    root = HOME / "runs/m3" / card["binding"] / "validation"
    metrics = read(root / "metrics.json")
    proof = next(
        x for x in read(ROOT / "evidence/m4/model-cards.json") if x["model"] == k
    )
    if (
        metrics["scope"] != "validation"
        or sha(root / "predictions.json") != metrics["outputs_sha256"]
        or metrics["outputs_sha256"] != proof["predictions_sha256"]
        or sha(root / "metrics.json") != proof["metrics_sha256"]
    ):
        raise ValueError("历史验证依据变化")
    images, refs, version = validation_reference(HOME)
    if version != metrics["version"]:
        raise ValueError("开发验证版本不一致")
    data = read(root / "predictions.json")
    inputs_ok(data, refs)
    return k, images, refs, data, metrics


def assess(results, refs, modes):
    inputs_ok(results, refs)
    reports = {}
    for mode in modes:
        cases = []
        for uid in sorted(refs):
            src = results[uid]
            boxes = [Region(**r) for r in src["regions"]]
            out = resolve(boxes, mode=mode, raw=src["raw"])
            cases.append((truth(*refs[uid]), out, boxes, refs[uid][1]))
        reports[mode] = measure(cases)
    return reports


def gpu_runs(model_id, images, refs, data):
    elapsed = {"baseline": [], "full": []}
    reports = []
    with Engine(model_id, home=HOME) as engine:
        for uid in sorted(images)[:5]:
            render(engine.recognize(images[uid][1], uid))
        for run, order in (
            ("forward", sorted(images)),
            ("reverse", sorted(images, reverse=True)),
        ):
            results = {}
            for uid in order:
                t = time.perf_counter()
                pred = engine.recognize(images[uid][1], uid)
                t1 = time.perf_counter()
                current = render(pred)
                t2 = time.perf_counter()
                elapsed["baseline"].append((t1 - t) * 1000)
                elapsed["full"].append((t2 - t) * 1000)
                if pred["model"] != model_id or digest(pred["regions"]) != digest(
                    data[uid]["regions"]
                ):
                    raise ValueError("实际预测区域与原版不同，请单独核查")
                if [x["nutrient"] for x in current["fields"]] != [
                    x["nutrient"] for x in pred["fields"]
                ]:
                    raise ValueError("输出字段发生变化")
                results[uid] = pred
            pair = assess(results, refs, ("baseline", "full"))
            reports.append(
                dict(
                    order=run,
                    metrics=pair,
                    det_ocr_digest=digest(
                        {uid: x["regions"] for uid, x in results.items()}
                    ),
                )
            )
            print(
                run, "images", len(results), "F1", pair["full"]["field_f1"], flush=True
            )
    stats = {}
    for mode, times in elapsed.items():
        stats[mode] = dict(
            measurements=len(times),
            p50_ms=float(np.percentile(times, 50)),
            p95_ms=float(np.percentile(times, 95)),
            ms=times,
        )
    if reports[0]["metrics"] != reports[1]["metrics"]:
        raise ValueError("正逆序计数不一致")
    rules = guard(
        *(
            dict(reports[0]["metrics"][m], p95_ms=stats[m]["p95_ms"])
            for m in ("baseline", "full")
        )
    )
    return dict(
        order_checks=reports, timing=stats, decision=rules, warmup=5, device="gpu:0"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    model, images, refs, data, metrics = load_validation()
    scores = assess(data, refs, MODES)
    if (
        scores["baseline"]["field_f1"] != metrics["e2e"]["f1"]
        or scores["baseline"]["tables_exact"] != metrics["tables_exact"]
    ):
        raise ValueError("原始分母不匹配")
    for key, r in scores.items():
        print(
            key,
            f"F1 {r['field_f1']:.2%} TP/FP/FN {r['tp']}/{r['fp']}/{r['fn']} NRV {r['nrv_correct']}/150 wrong {r['nrv_wrong']} tables {r['tables_exact']} mispair {r['amount_mispaired']}/{r['nrv_mispaired']}",
            flush=True,
        )
    code = {
        p: sha(ROOT / p)
        for p in (
            "nutri/fields/refine.py",
            "nutri/fields/layout.py",
            "nutri/fields/parse.py",
            "scripts/m8_validation.py",
        )
    }
    proof = dict(
        scope="validation",
        version=metrics["version"],
        when=now(),
        model=model,
        parser=VERSION,
        archive_sha256=metrics["outputs_sha256"],
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code=code,
        locked_data_used=False,
        sets="same_cached_regions",
        ablation=scores,
    )
    if args.gpu:
        trial = gpu_runs(model, images, refs, data)
        for m in ("baseline", "full"):
            if trial["order_checks"][0]["metrics"][m] != scores[m]:
                raise ValueError("实际推理和缓存统计不同")
        proof.update(gpu=trial)
        print(
            "P95",
            [(k, round(v["p95_ms"], 2)) for k, v in trial["timing"].items()],
            trial["decision"],
        )
    path = HOME / "audit/m8" / ("validation-" + digest(proof)[:12] + ".json")
    atomic_json(path, proof)
    print("receipt", path.name, flush=True)


if __name__ == "__main__":
    main()
