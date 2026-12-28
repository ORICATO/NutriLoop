"""Score one complete M9 block. Raw images, OCR, labels and model files stay private."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections import Counter

from nutri.data.intake import store_bytes
from nutri.experiment.diagnostics import reason
from nutri.experiment.evaluate import classify, validation_reference
from nutri.experiment.rounds import read
from nutri.fields.metrics import score_fields
from nutri.fields.refine import resolve
from nutri.fields.types import NUTRIENTS, Region
from nutri.studio.client import digest
from nutri.studio.reference import truth
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m9_check import CODES, OUT, PARSERS, SPLITS, check, summarize, verify_records
from scripts.m9_run import complete, name, predict, reviewed_images
from scripts.m9_study import BASE, check_plan, load_study


def anonymous_row(expected, item, parser):
    regions = [Region(**r) for r in item["regions"]]
    out = resolve(regions, mode=parser, raw=item["raw"])
    labels = {x.nutrient: x for x in expected}
    observed = {x.nutrient: x for x in out.fields}
    require(
        set(labels) == set(observed) == set(NUTRIENTS)
        and len(out.fields) == len(expected) == 5
        and all(x.status == x.reference_status == "ok" for x in expected),
        "核心五项参考或模型结果不全",
    )
    counts = score_fields(out.fields, expected)
    present = any(r.kind == "table" for r in regions)
    errors = []
    hits = issued = 0
    for k in NUTRIENTS:
        t, f = labels[k], observed[k]
        errors.append(CODES[reason(classify(t, f, present), f.issues)])
        if f.reference_status == "ok":
            issued += 1
            hits += int(f.nrv_percent == t.nrv_percent and f.basis == t.basis)
    require(
        len(labels) == counts["reference_fields"] == counts["nrv_count"]
        and errors.count("C") == counts["tp"]
        and hits / 5 == counts["nrv_accuracy"],
        "按字段诊断与正式评分不一致",
    )
    return [counts["tp"], counts["fp"], counts["fn"], hits, issued - hits, "".join(errors)]


def check_scope(held, val, training):
    groups = set()
    for refs, size, role in ((held, 24, "pool"), (val, 30, "validation")):
        require(len(refs) == size, "评估样本数量错误")
        for sample, _ in refs.values():
            require(
                sample.usage == role
                and sample.product_group not in groups
                and sample.product_group not in training,
                "评估与训练商品交叉或用途不符",
            )
            groups.add(sample.product_group)
    require(set(held).isdisjoint(val), "评估图像重复")


def public_draw(value, slots, random_ids=()):
    pick = value["pick"]
    diagnostic = value["diagnostic"]

    def count(ids):
        counts = Counter()
        for uid in ids:
            counts.update(diagnostic[uid]["fields"].values())
        return dict(counts), sum(diagnostic[u]["signal"]["utility"] for u in ids)

    feedback = {}
    if diagnostic:
        # A requires no feedback. Compare each ranking against A's list using
        # that ranking's own pre-selection predictions, not a different model.
        chosen, score = count(pick["ids"])
        control, random_score = count(random_ids)
        feedback = dict(
            evidence=chosen, utility=score, random_evidence=control, random_utility=random_score
        )
    return dict(
        selected=sorted(slots[u] for u in pick["ids"]),
        explore=sorted(slots[u] for u in pick["explore"]),
        **feedback,
        **{k: pick[k] for k in ("layers", "boxes", "texts", "ms", "feasible")},
    )


def evaluate(*, cached_only=False):
    # Do not even load the holdout reference for assessment before the last
    # fixed-budget sibling and the full, verifiable model receipt exist.
    require((BASE / "complete.json").is_file(), "所有训练和选样完成后才能评估")
    plan, records = load_study()
    models, choices = complete(plan, records)
    held = {u: (records[u].sample, records[u].regions) for u in plan["held"]}
    images, val, version = validation_reference(HOME)
    require(version == plan["validation"], "开发验证版本不一致")
    check_scope(held, val, {v.sample.product_group for u, v in records.items() if u not in held})
    inputs = {**reviewed_images(records, held), **{u: path for u, (_, path) in images.items()}}
    targets = {u: truth(*v) for u, v in {**held, **val}.items()}
    # Keep a shared order across all seeds and arms. Publish only position, never the ID.
    order = {
        key: sorted(values, key=lambda uid: digest([plan["signature"], key, uid]))
        for key, values in (("held", held), ("validation", val))
    }
    picks = {}
    for (seed, n), group in choices.items():
        slots = {r["uid"]: i for i, r in enumerate(plan["pool"][n - 1])}
        picks[f"R{n}-{seed}"] = {
            arm: public_draw(v, slots, group["A"]["pick"]["ids"]) for arm, v in group.items()
        }
    scores = {}
    for i, (key, (work, card)) in enumerate(models.items(), 1):
        check_plan(plan)
        seed, n, arm, budget = key
        condition = "R0" if not n else (f"R{n}" if budget == "exposure" else "fixed") + arm
        manifest = read(work / "data/versions" / card["dataset"] / "manifest.json")
        require(set(inputs).isdisjoint(manifest["ids"]), "评估图片进入训练")
        cache = BASE / "assessment"
        if cached_only:
            require((cache / (card["id"] + ".json")).is_file(), "评估回执缺失")
        raw = predict(cache, work, card, inputs)
        sets = {
            k: {p: [anonymous_row(targets[u], raw[u], p) for u in ids] for p in PARSERS}
            for k, ids in order.items()
        }
        stats = manifest["stats"]
        scores.setdefault(condition, {})[str(seed)] = dict(
            arm=arm,
            round=n,
            seed=seed,
            model=card["id"],
            dataset=card["dataset"],
            recipe=digest(card["recipe"]),
            det=card["weights"]["det"]["sha256"],
            rec=card["weights"]["rec"]["sha256"],
            source=card["source"]["commit"],
            predictions=digest(raw),
            images=stats["images"],
            boxes=stats["boxes"],
            texts=stats["readable_texts"],
            sets=sets,
            steps=[card["weights"][t]["profile"]["steps"] for t in ("det", "rec")],
        )
        print(i, "/", len(models), name(key), "checked", len(raw), flush=True)
    body = dict(
        schema=1,
        scope=plan["scope"],
        primary=plan["primary"],
        plan=plan["signature"],
        anchor=plan["anchor"],
        seeds=plan["seeds"],
        products=SPLITS,
        independent_external=False,
        locked_test_used=False,
        deployment_changed=False,
        codes=CODES,
        nboot=plan["draws"],
        rng=plan["bootstrap_seed"],
        protocol=plan["code"],
        scoring={p: sha(ROOT / p) for p in ("scripts/m9_report.py", "scripts/m9_check.py")},
        draws=picks,
        records=scores,
    )
    verify_records(body)
    return body


def save(folder, raw):
    result = summarize(raw)
    hashes = {}
    for file, obj in (("records.json", raw), ("summary.json", result)):
        payload = json.dumps(
            obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        store_bytes(folder / file, payload + b"\n")
        hashes[file] = sha(folder / file)
    store_bytes(
        folder / "files.json", json.dumps(hashes, sort_keys=True, indent=2).encode() + b"\n"
    )
    return check(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    require((BASE / "complete.json").exists(), "完整训练回执尚未生成")
    with (BASE / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = evaluate(cached_only=args.cached_only)
        result = save(OUT if args.export else BASE / "report", data)
    print("checked", result["primary"], result["result"])


if __name__ == "__main__":
    main()
