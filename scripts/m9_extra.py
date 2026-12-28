"""A separate post-training comparison on unused public products with AI-read references."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from collections import Counter

from nutri.data.intake import store_bytes
from nutri.experiment.rounds import read
from nutri.studio.client import digest
from scripts.assets import ROOT, sha
from scripts.bundle_contract import require
from scripts.m9_check import OUT, PARSERS, check, check_extra, extra_summary
from scripts.m9_report import anonymous_row
from scripts.m9_run import complete, predict
from scripts.m9_study import BASE, check_plan, load_study
from scripts.m9_unseen import EXTRA, as_fields, make_manifest


def check_reference(lock, manifest, code, directory, protected):
    require(
        lock["signature"] == digest({k: v for k, v in lock.items() if k != "signature"})
        and lock["study"] == digest(manifest)
        and lock["code"] == code
        and lock["scope"] == "unused_public_ai_reading"
        and lock["human_verified"] is False,
        "补充读数或样本清单变化",
    )
    groups = set(protected)
    images, rows = {}, {}
    for i, r in enumerate(lock["entries"], 1):
        require(i == r["index"], "不能跳过已登记的筛查位置")
        if "skip" in r:
            continue
        item = manifest["order"][i - 1]
        path = directory / f"{i:03d}.png"
        uid = item["uid"]
        require(
            item["product_group"] not in groups
            and uid not in images
            and not path.is_symlink()
            and sha(path) == lock["assets"][str(i)],
            "补充样本交叉、重复或图像变化",
        )
        groups.add(item["product_group"])
        images[uid] = path
        rows[uid] = r
    require(len(images) == len(lock["assets"]), "补充图片数量不完整")
    return images, rows


def evaluate(folder, *, cached_only):
    check(folder)
    main = read(folder / "records.json")
    plan, records = load_study()
    require(main["plan"] == plan["signature"], "主实验版本发生变化")
    models, _ = complete(plan, records)
    lock = read(EXTRA / "locked.json")
    manifest = make_manifest()
    images, rows = check_reference(
        lock,
        manifest,
        sha(ROOT / "scripts/m9_unseen.py"),
        EXTRA / "images",
        {v.sample.product_group for v in records.values()},
    )
    order = sorted(images, key=lambda uid: digest([lock["signature"], uid]))
    values = {u: as_fields(u, rows[u]) for u in order}
    basis = Counter({"G": "g", "M": "ml"}.get(row["basis"], "serving") for row in rows.values())
    trials = {}
    for (s, n, arm, budget), (home, card) in models.items():
        if n not in (0, 3) or budget != "exposure":
            continue
        check_plan(plan)
        key = "R3" + arm if n else "R0"
        require(card["id"] == main["records"][key][str(s)]["model"], "模型未配对")
        if cached_only:
            require((EXTRA / "predictions" / (card["id"] + ".json")).is_file(), "补充预测缺失")
        predictions = predict(EXTRA / "predictions", home, card, images)
        outcomes = {
            p: [anonymous_row(values[u], predictions[u], p) for u in order] for p in PARSERS
        }
        trials.setdefault(key, {})[str(s)] = dict(
            model=card["id"], predictions=digest(predictions), outcomes=outcomes
        )
        print("verified", key, s, len(images), flush=True)
    data = dict(
        schema=1,
        scope=lock["scope"],
        human_verified=False,
        reference=lock["signature"],
        plan=main["plan"],
        candidates=len(manifest["order"]),
        positions=len(lock["entries"]),
        included=len(rows),
        repeat=len(lock["repeat"]),
        exclusions=lock["exclusions"],
        basis={k: basis[k] for k in ("g", "ml", "serving")},
        records=trials,
        protocol=manifest["spec"],
        code=lock["code"],
        scorer=sha(ROOT / "scripts/m9_extra.py"),
    )
    summary = extra_summary(main, data)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    packet = dict(
        main_sha256=sha(folder / "records.json"),
        data=data,
        summary=summary,
        data_sha256=hashlib.sha256(payload).hexdigest(),
    )
    store_bytes(
        folder / "supplement.json",
        json.dumps(packet, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n",
    )
    return check_extra(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    require(
        (BASE / "complete.json").exists() and (EXTRA / "locked.json").exists(),
        "需先封存完整模型和未入组商品读数",
    )
    with (BASE / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        packet = evaluate(OUT if args.export else BASE / "report", cached_only=args.cached_only)
    print("supplement", packet["summary"]["full"]["C-A"])


if __name__ == "__main__":
    main()
