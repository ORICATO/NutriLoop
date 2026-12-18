"""T07 acceptance from frozen memberships, approved API exports, training and validation evidence.

No training, prediction, Label Studio service or locked evaluation may be triggered here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from statistics import mean

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.derivatives import verify_derivatives
from nutri.experiment.evaluate import evaluate_rows, validation_reference
from nutri.experiment.ledger import diagnostics, status, update, values
from nutri.experiment.review import all_reviewed
from nutri.experiment.rounds import (
    ARMS,
    SEEDS,
    cohort,
    directory,
    parent_models,
    previous_round,
    read,
    selection,
    tag,
)
from nutri.experiment.select import quotas
from nutri.experiment.train import check_pair, frozen_start, validated_versions
from nutri.studio.client import digest
from nutri.studio.cold import active_split
from nutri.studio.reference import now
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.cold_stage import load_reviewed
from scripts.verify_m3 import curve_check

KEYS = {str(s) for s in SEEDS}
STEPS = {"det": 540, "rec": 120}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(base, receipts):
    """Count complete pairs only. A result can be valid even if B loses or the CI spans zero."""
    require(
        set(base) == KEYS and len(set(base.values())) == 3 and all(base.values()), "R0 起点不完整"
    )
    require(len(receipts) <= 3, "轮次超出预注册范围")
    models = set(base.values())
    version = receipts[0]["version"] if receipts else None
    effects = []
    for n, r in enumerate(receipts, 1):
        require(
            r["round"] == n
            and r["images"] == 30 + 20 * n
            and r["scope"] == "validation"
            and r["version"] == version
            and version
            and r["feedback"] == "ai_review"
            and set(r["by_seed"]) == set(r["paired_delta"]) == KEYS,
            "轮次、验证版本、反馈来源或配对预算异常",
        )
        effects = []
        for seed in sorted(KEYS):
            pair = r["by_seed"][seed]
            require(set(pair) == set(ARMS), "缺少 A 或 B 组")
            for arm in ARMS:
                slot = pair[arm]
                require(
                    slot["model"]
                    and slot["model"] not in models
                    and slot["strategy"] == arm
                    and slot["seed"] == int(seed)
                    and slot["steps"] == STEPS
                    and slot["validation"] == version
                    and slot["stats"]["images"] == r["images"],
                    "重复模型、错组、步数或训练预算不符",
                )
                m = slot["metrics"]
                require(
                    all(0 <= m[k] <= 1 for k in ("field_f1", "map50", "text_accuracy"))
                    and math.isfinite(m["p95_ms"])
                    and m["p95_ms"] > 0,
                    "分数或时延无效",
                )
                models.add(slot["model"])
            diff = pair["B"]["metrics"]["field_f1"] - pair["A"]["metrics"]["field_f1"]
            require(abs(diff - r["paired_delta"][seed]) < 1e-9, "配对字段 F1 差值有误")
            effects.append(diff)
        comp = r["comparison"]
        low, high = comp["interval"]
        require(
            comp["groups"] == 30
            and comp["draws"] == 5000
            and -1 <= low <= high <= 1
            and abs(mean(effects) - comp["delta"]) < 1e-9,
            "重抽单位、样本量或总效应不符",
        )

    complete = len(receipts) == 3
    outcome = "pending"
    if complete:
        outcome = "uncertain"
        if low > 0 and min(effects) > 0:
            outcome = "feedback_gain"
        elif high < 0 and max(effects) < 0:
            outcome = "random_gain"
    return dict(
        completed=complete,
        rounds=len(receipts),
        pairs=len(receipts) * 3,
        models=len(models),
        interpretation=outcome,
        primary=receipts[-1]["comparison"] if complete else None,
    )


def verify_model(card, manifest, seed, mode, config, source, refs, home):
    """Recompute every score from the stored per-picture predictions, including crop OCR."""
    folder = home / "runs/m3" / card["binding"]
    spec = read(folder / "spec.json")
    require(
        {k: v for k, v in card.items() if k not in ("weights", "binding", "id")} == spec
        and digest(spec) == card["binding"]
        and card["mode"] == mode
        and card["seed"] == seed
        and card["recipe"] == dict(config, mode=mode, seed=seed)
        and card["dataset"] == manifest["version"]
        and all(card[x] == source[x] for x in ("initial", "source", "dictionary", "split")),
        "起点、训练配置、模型卡与快照不一致",
    )
    traces = {}
    for name, steps in STEPS.items():
        w = card["weights"][name]
        component = folder / name
        profile = read(component / "done.json")
        curve = component / "curve.json"
        rows = read(curve)
        ms = curve_check(rows, steps)
        require(
            profile == w["profile"]
            and sha(curve) == w["trace_sha256"]
            and profile["device"] == "gpu:0"
            and profile["steps"] == steps
            and profile["seed"] == seed
            and profile["binding"] == card["binding"]
            and profile["changed_parameters"] > 0
            and profile["peak_allocated_bytes"] > 0
            and abs(profile["mean_step_ms_last50"] - ms) < 1e-5
            and profile["weight_sha256"] == w["sha256"]
            and home / w["path"] == component / profile["weights"]
            and w["bytes"] == (home / w["path"]).stat().st_size == profile["weight_bytes"],
            "更新轨迹或权重与训练回执不符",
        )
        traces[name] = dict(
            sha256=w["sha256"],
            bytes=w["bytes"],
            steps=steps,
            changed_parameters=profile["changed_parameters"],
            trace_sha256=w["trace_sha256"],
            peak_allocated_bytes=profile["peak_allocated_bytes"],
            measured_seconds=sum(r["ms"] / 1000 + r["save_s"] for r in rows),
        )
    val = folder / "validation"
    m = read(val / "metrics.json")
    frozen = read(home / "audit/m3/baseline-validation.json")["models"][0]["code"]
    require(
        m["code"] == frozen
        and all(sha(ROOT / k) == v for k, v in frozen.items())
        and m["scope"] == "validation"
        and m["version"] == config["validation"]["version"]
        and m["images"] == 30
        and m["warmup"] == 5
        and m["seed"] == seed
        and m["dataset"] == card["dataset"]
        and m["model"] == card["id"]
        and m["mode"] == mode
        and m["device"] == "gpu:0"
        and m["outputs_sha256"] == sha(val / "predictions.json")
        and m["weights_bytes"] == sum(w["bytes"] for w in traces.values()),
        "验证程序、输出或基准变化",
    )
    preds = read(val / "predictions.json")
    require(all(p["model"] == card["id"] for p in preds.values()), "逐图预测混用模型")
    recomputed = evaluate_rows(preds, refs)
    require(all(m[k] == v for k, v in recomputed.items()), "逐图重算指标与原始结果不符")
    return dict(
        mode=mode,
        seed=seed,
        round=card.get("round", 0),
        strategy=card.get("strategy", "R0"),
        model=card["id"],
        dataset=card["dataset"],
        parent=manifest["parent"],
        training=manifest["stats"],
        binding=card["binding"],
        selection=card.get("selection"),
        source=card["source"],
        initial=card["initial"],
        dictionary=card["dictionary"],
        config=digest(card["recipe"]),
        recipe=card["recipe"],
        weights=traces,
        metrics=values(m),
        metrics_sha256=sha(val / "metrics.json"),
        predictions_sha256=m["outputs_sha256"],
        validation=m["version"],
        ap50=m["ap50"],
        field_counts=m["e2e"],
        serious=m["serious_basis_or_unit"],
        manual_text_f1=m["manual_text"]["f1"],
        manual_box_ocr_f1=m["manual_ocr"]["f1"],
        full_path_f1=m["e2e"]["f1"],
        errors=m["errors"],
    )


def review_when_complete(n, home):
    """Compare the API proof to our own immutable workflow history. No access to platform tables."""
    import sqlite3
    from dataclasses import asdict

    from nutri.studio.client import annotation_hash
    from nutri.studio.codec import decode

    loc = directory(n, home)
    approved = read(loc / "approved.json")
    tasks = read(loc / "task-map.json")
    split = active_split(home)
    locked = selection(n, home)
    batch = cohort(n, home)
    plan = read(loc / "plan.json")
    expected = {str(k): v for k, v in parent_models(n, home).items()}
    require(
        plan["parent_models"] == expected
        and tasks["model"] == expected["17"]
        and plan["budget"] == 20
        and len(batch) == 40
        and plan["selection_code"] == sha(ROOT / "nutri/experiment/select.py")
        and plan["quotas"] == quotas(plan["groups"], 20, tag(n))
        and locked["source"] == "ai_review"
        and len(read(loc / "predicted.json")["files"]) == 120
        and tasks["split"] == approved["split"] == split
        and tasks["project"] == approved["project"]
        and tasks["allocation"] == approved["allocation"] == locked["signature"]
        and sorted(tasks["tasks"]) == sorted(approved["active_ms"]) == locked["union"]
        and len(set(tasks["tasks"].values())) == len(locked["union"]),
        "名单或复核项目不符",
    )
    facts = read(home / "audit/m4" / tag(n) / "selection.json")
    require(
        facts["signature"] == locked["signature"]
        and facts["unique_selected"] == len(locked["union"])
        and facts["sample_size"] == 40
        and facts["quotas"] == plan["quotas"]
        and facts["planned"] == plan["source_conditions"]
        and facts["source"] == "ai_review"
        and facts["coarse_seconds"] is None,
        "汇总与封存名单不符",
    )
    for key in KEYS:
        draw = locked["draws"][key]
        require(
            facts["seeds"][key]
            == dict(
                overlap=len(draw["shared"]),
                random_fills=draw["B"]["random_fills"],
                errors=draw["strata_feedback"],
                selected=draw["selected_errors"],
                affected=draw["selected_affected"],
            ),
            "错误构成或重合数不符",
        )
        for arm in ARMS:
            d = draw[arm]
            layers = Counter(d["reasons"][u]["layer"] for u in d["selected"])
            require(
                layers == Counter(plan["quotas"]) and len(set(d["selected"])) == 20,
                "组间配额或数量不一致",
            )
    db = loc / "actions/workflow.db"
    changed = 0
    edits = Counter()
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        require(
            con.execute("select count(*) from latest").fetchone()[0] == len(approved["items"]),
            "任务数不符",
        )
        durations = dict(
            con.execute("select uid, sum(active_ms) from costs where actor='01' group by uid")
        )
        require(
            durations == approved["active_ms"] and all(0 < v for v in durations.values()),
            "人工工时不符",
        )
        for row in approved["items"]:
            proof = row["approval"]
            uid = row["sample"]["image_id"]
            state = con.execute("select * from latest where uid=?", (uid,)).fetchone()
            first = con.execute(
                "select * from actions where uid=? and revision=1", (uid,)
            ).fetchone()
            require(
                first is not None
                and first["state"] == "submitted"
                and first["operator"] == "AI"
                and state is not None
                and state["state"] == proof["decision"] == "approved"
                and proof["reviewer"] == state["reviewer"] == "01"
                and proof["operator"] == state["operator"] == "AI"
                and proof["task_id"] == tasks["tasks"][uid]
                and proof["image_id"] == uid
                and proof["project_id"] == tasks["project"]
                and proof["revision"] == state["revision"]
                and proof["sha256"] == state["result_sha"]
                and proof["usage"] == "pool"
                and proof["regions_sha256"] == digest(row["regions"]),
                "AI 初标、01 复核或平台回读凭证不完整",
            )

            # Region order or a new annotation ID alone is not an edit.
            def snapshot(action):
                payload = json.loads(action["payload"])
                require(
                    action["result_sha"]
                    == annotation_hash(dict(id=action["annotation_id"], result=payload)),
                    "历史修订正文与平台摘要不符",
                )
                regions = decode(uid, payload, row["sample"]["width"], row["sample"]["height"])
                return {r.region_id: r for r in regions}

            before, after = snapshot(first), snapshot(state)
            require(
                digest([asdict(after[k]) for k in sorted(after)]) == proof["regions_sha256"],
                "平台导出与复核签名不对应",
            )
            keys = before.keys() & after.keys()
            edits["added"] += len(after.keys() - before.keys())
            edits["deleted"] += len(before.keys() - after.keys())
            edits["text"] += sum(before[k].text != after[k].text for k in keys)
            edits["boxes"] += sum(before[k].box != after[k].box for k in keys)
            changed += int(before != after)
    return dict(
        round=n,
        source=locked["source"],
        coarse_images=len(batch),
        predictions=120,
        approved=len(approved["items"]),
        revised=changed,
        region_edits=dict(edits),
        review_seconds=sum(durations.values()) / 1000,
        project=tasks["project"],
        reviewer="01",
        allocation=locked["signature"],
        api_export=approved["signature"],
        plan=plan["version"],
        parent_models=expected,
        membership_sha256=digest(
            {k: {a: sorted(d[a]["selected"]) for a in ARMS} for k, d in locked["draws"].items()}
        ),
    )


def slot_cost(slot, confirmed):
    """Sum each reviewed item once within a draw, even when two draws share pictures."""
    items = slot["additional"]
    require(
        len(set(items)) == len(items) and set(items) <= set(confirmed), "计时引用了未入选或重复图片"
    )
    for measure, key in (
        ("review_ms", "active_ms"),
        ("added_boxes", "boxes"),
        ("added_texts", "texts"),
    ):
        require(
            slot[measure] == sum(confirmed[uid][key] for uid in items),
            "人工工时或新增标注预算不一致",
        )


def progress(home=HOME):
    """Rebuild the public ledger from complete validation rounds without reading test images."""
    root = home / "audit/m4"
    ref = home / "audit/m3"
    refs_record = read(ref / "milestone.json")
    split = active_split(home)
    require(refs_record["completed"] and refs_record["split"] == split, "M3 验收未通过")
    _, refs, validation = validation_reference(home)
    base = read(ref / "baseline-models.json")["models"]
    base_snapshot = read(ref / "prefill.json")["dataset"]
    m = verify_snapshot(home / "data/versions" / base_snapshot)
    require(
        m["stats"]["images"] == 30 and m["scope"] == "training" and m["training_eligible"],
        "R0 训练集不符",
    )
    pin = directory(1, home).parent / "runtime.json"
    require(pin.is_file(), "缺少 M4 训练程序固定记录")
    config, runtime, _, _ = frozen_start(home)
    require(
        config["validation"]["version"] == validation and runtime["split"] == split, "基准引用不符"
    )
    r0 = read_card(base["17"], home)
    records = []
    verified_pixels = {}
    cold = {
        i.sample.image_id: i for stage in ("start", "prefill") for i in load_reviewed(home, stage)
    }
    assets = [verify_derivatives(home / "data/versions" / base_snapshot, m, cold, verified_pixels)]
    previous = {}
    for seed in SEEDS:
        card = read_card(base[str(seed)], home)
        receipt = verify_model(card, m, seed, "baseline", config, r0, refs, home)
        receipt["refined_errors"] = dict(Counter(diagnostics(card, refs, home)[1].values()))
        records.append(receipt)
        for a in ARMS:
            previous[str(seed), a] = receipt
    receipts = []
    reviews = []
    seen = set()
    for n in (1, 2, 3):
        loc = directory(n, home)
        if not (loc / "validated.json").exists():
            require(
                not any((directory(k, home) / "validated.json").exists() for k in range(n + 1, 4)),
                "不能跳过未验证的轮次",
            )
            break
        batch = cohort(n, home)
        groups = {r["product_group"] for r in batch.values()}
        require(not seen.intersection(groups), "批次间商品重合")
        seen.update(groups)
        reviews.append(review_when_complete(n, home))
        approved = read(loc / "approved.json")
        confirmed = {}
        for item in approved["items"]:
            uid = item["sample"]["image_id"]
            confirmed[uid] = dict(
                active_ms=approved["active_ms"][uid],
                boxes=len(item["regions"]),
                texts=sum(
                    r["kind"] != "table" and r["readability"] == "readable" for r in item["regions"]
                ),
            )
        slots, manifests = validated_versions(n, home)
        official = all_reviewed(n, home)
        for item in manifests.values():
            assets.append(
                verify_derivatives(
                    home / "data/versions" / item["version"], item, official, verified_pixels
                )
            )
        result = previous_round(n, home)
        trained = read(loc / "trained.json")
        require(
            result["trained"]
            == trained["signature"]
            == digest({k: v for k, v in trained.items() if k != "signature"})
            and trained["round"] == n
            and trained["versions"] == slots["signature"],
            "缺少训练与验证交接记录",
        )
        for seed in SEEDS:
            key = str(seed)
            cards = {a: read_card(result["arms"][key][a]["model"], home) for a in ARMS}
            check_pair(cards["A"], cards["B"], n, seed)
            for arm, card in cards.items():
                data = manifests[seed, arm]
                parsed = verify_model(card, data, seed, "evolution", config, runtime, refs, home)
                old = previous[key, arm]
                slot = slots["sets"][key][arm]
                slot_cost(slot, confirmed)
                binding = read(loc / "models" / f"{key}-{arm}.json")
                require(
                    card["selection"] == slots["allocation"]
                    and trained["models"][key][arm] == card["id"]
                    and binding
                    == dict(dataset=card["dataset"], id=card["id"], binding=card["binding"])
                    and card["parent_dataset"] == old["dataset"] == data["parent"]
                    and parsed["training"]["boxes"] - old["training"]["boxes"]
                    == slot["added_boxes"]
                    and parsed["training"]["readable_texts"] - old["training"]["readable_texts"]
                    == slot["added_texts"],
                    "模型、训练版本与上一轮或人工增量不匹配",
                )
                previous[key, arm] = parsed
                records.append(parsed)
        # Regenerate all 5,000 paired replicates and the error transitions from predictions.
        update(n, home)
        receipts.append(read(root / tag(n) / "ledger.json"))
        print(tag(n), "verified", len(records), "cards including R0", flush=True)
    summary = summarize(base, receipts)
    completed = summary["completed"]
    report = dict(
        stage="M4",
        scope="validation",
        validation=validation,
        groups=30,
        split=split,
        training_code=runtime["source"]["commit"],
        recipe=read(pin)["recipe"],
        candidate_batches=len(reviews),
        feedback="ai_review",
        human_coarse_reviews=0,
        live_feedback_in_main_comparison=0,
        approved_unique=sum(r["approved"] for r in reviews),
        training_derivatives=dict(
            versions=len(assets),
            unique_images=len(verified_pixels),
            checked_image_occurrences=sum(x["checked_images"] for x in assets),
            checked_box_occurrences=sum(x["checked_boxes"] for x in assets),
            checked_text_occurrences=sum(x["checked_texts"] for x in assets),
            digest=digest(assets),
        ),
        review_seconds=sum(r["review_seconds"] for r in reviews),
        next="M5" if completed else "R" + str(len(receipts) + 1),
        state="verified" if completed else "in_progress",
        locked_test_evaluated=False,
        checked_at=now(),
        **summary,
    )
    if not completed:
        report["current"] = status(len(receipts) + 1, home)
    atomic_json(root / "model-cards.json", records)
    atomic_json(root / "derivatives.json", assets)
    atomic_json(root / "review-audit.json", reviews)
    atomic_json(root / "milestone.json", report)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    result = progress()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.require_complete and not result["completed"]:
        raise SystemExit("M4 尚有未完成的正式轮次")
