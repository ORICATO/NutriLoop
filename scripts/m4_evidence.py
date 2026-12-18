"""Produce a self-contained validation explorer and auditable, non-image CSV/JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

from nutri.data.freeze import sample_from
from nutri.experiment.evaluate import classify, validation_reference
from nutri.experiment.ledger import diagnostics
from nutri.experiment.rounds import ARMS, SEEDS, directory, read, selection, tag
from nutri.experiment.select import ticket
from nutri.experiment.signals import prediction_files
from nutri.fields.parse import parse
from nutri.fields.types import Region
from nutri.handoff.workflow import regions_for
from nutri.studio.reference import truth
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha
from scripts.audit_m4 import audit, check_replay
from scripts.verify_m4 import progress, require, summarize


def conclusion(r):
    if not r["completed"]:
        return "三轮尚未全部通过验收，暂不判断反馈选样的贡献。"
    m = r["primary"]
    low, high = m["interval"]
    start = (
        f"R3 验证集上，反馈组相对随机组的字段 F1 平均变化 {100 * m['delta']:+.2f} 个百分点，"
        f"商品配对重抽的 95% 区间为 [{100 * low:+.2f}, {100 * high:+.2f}] 个百分点。"
    )
    detail = {
        "uncertain": ("区间包含零" if low <= 0 <= high else "三个种子方向不一致")
        + "，现有验证结果不能证明一种选样方式稳定优于另一种。",
        "feedback_gain": "三个种子都支持反馈组，区间完全高于零。结果支持本批数据上的反馈选样收益。",
        "random_gain": "三个种子都支持随机组，区间完全低于零。本次验证中随机抽取获得更高的字段 F1。",
    }
    return start + detail[r["interpretation"]]


def transitions(a, b):
    """Count improvements and regressions on identical product/nutrient keys."""
    if set(a) != set(b) or not a:
        raise ValueError("两侧的商品和字段必须一一匹配")
    return dict(
        resolved=dict(Counter(a[u] for u in a if a[u] != "correct" and b[u] == "correct")),
        regressed=dict(Counter(b[u] for u in a if a[u] == "correct" and b[u] != "correct")),
        kept=sum(a[u] == b[u] == "correct" for u in a),
        still_wrong=sum(a[u] != "correct" and b[u] != "correct" for u in a),
        total=len(a),
    )


def html_for(data):
    # Inline JSON keeps the evidence readable under file://, even on an offline defense laptop.
    folder = ROOT / "web/round"
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return (
        (folder / "ledger.html")
        .read_text()
        .replace("__STYLE__", (folder / "ledger.css").read_text())
        .replace("__SCRIPT__", (folder / "ledger.js").read_text())
        .replace("__BUNDLE__", blob)
    )


def selected_difficulty(n, home):
    """Post-selection diagnostic only. Compare coarse severity to approved answers on selected images.

    No unselected annotation is retrieved. The result is never an input to the selector.
    NRV-only errors count for review burden but not the primary field F1.
    """
    loc = directory(n, home)
    current = selection(n, home)
    data = read(loc / "approved.json")
    require(data["allocation"] == current["signature"], "复核导出版本有误")
    counts = {str(seed): {} for seed in SEEDS}
    for item in data["items"]:
        sample = sample_from(item["sample"])
        uid = sample.image_id
        original = truth(sample, tuple(regions_for(uid, item["regions"])))
        for seed, record in prediction_files(loc, uid)[0].items():
            seen = [Region(**r) for r in record["snapshot"]["regions"]]
            fields = {f.nutrient: f for f in parse(seen)}
            registered = read(loc / "votes" / (uid + ".json"))["signals"][seed]
            errors = Counter()
            affected = 0
            for f in original:
                pred = fields[f.nutrient]
                err = classify(f, pred, any(r.kind == "table" for r in seen))
                if err == "correct" and (
                    pred.reference_status != "ok" or f.nrv_percent != pred.nrv_percent
                ):
                    err = "nrv_only"
                errors[err] += 1
                affected += int(err != "correct")
            counts[seed][uid] = dict(
                errors=errors,
                affected=affected,
                vote_affected=registered["affected"],
                exact=int(affected == registered["affected"]),
            )
    out = {}
    for key, draw in current["draws"].items():
        out[key] = {}
        for arm in ARMS:
            group = [counts[key][uid] for uid in draw[arm]["selected"]]
            total = sum((s["errors"] for s in group), Counter())
            require(len(group) == 20 and sum(total.values()) == 100, "入选图评估分母有误")
            out[key][arm] = dict(
                confirmed_affected=sum(s["affected"] for s in group),
                estimated_affected=sum(s["vote_affected"] for s in group),
                exact_counts=sum(s["exact"] for s in group),
                errors=dict(total),
            )
    return out


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def series(cards, ledgers):
    """One record per model. R0 appears once per seed, never copied into either arm."""
    result = []
    for c in cards:
        n, s, a = c["round"], str(c["seed"]), c["strategy"]
        slot = ledgers[n - 1]["by_seed"][s][a] if n else None
        if slot:
            require(
                c["model"] == slot["model"] and c["metrics"] == slot["metrics"],
                "双模型卡与台账不符",
            )
        row = dict(
            round=n,
            strategy=a,
            seed=s,
            images=c["training"]["images"],
            boxes=c["training"]["boxes"],
            readable=c["training"]["readable_texts"],
            **c["metrics"],
            delta_f1_pp=100 * slot["increment"]["field_f1"] if slot else None,
            new_boxes=slot["boxes_added"] if slot else None,
            new_texts=slot["readable_added"] if slot else None,
            review_seconds=slot["corrected_seconds"] if slot else None,
            gain_pp_per_image=slot["per_image_f1_pp"] if slot else None,
            gain_pp_per_review_hour=slot["f1_pp_per_review_hour"] if slot else None,
            manual_box_and_text_f1=c["manual_text_f1"],
            manual_box_model_text_f1=c["manual_box_ocr_f1"],
            serious_basis_or_unit=c["serious"],
            tp=c["field_counts"]["tp"],
            fp=c["field_counts"]["fp"],
            fn=c["field_counts"]["fn"],
            det_steps=c["weights"]["det"]["steps"],
            rec_steps=c["weights"]["rec"]["steps"],
            model=c["model"],
            dataset=c["dataset"],
            config=c["config"],
            code=c["source"]["commit"],
            validation=c["validation"],
            **{"ap50_" + k: v for k, v in sorted(c["ap50"].items())},
        )
        result.append(row)
    return result


def products(n, home):
    """Release aggregates only, keeping all per-product predictions in restricted storage."""
    private = read(directory(n, home) / "per-image-validation.json")
    paired = {}
    for k, p in private.items():
        paired[k] = transitions(p["A"]["errors"], p["B"]["errors"])
        require(paired[k]["total"] == 150, "五项核心营养素验证计数异常")
    return paired


def membership(n, home):
    """Expose tie order and coarse signals with pseudonyms only. No text or product codes."""
    locked = selection(n, home)
    loc = directory(n, home)
    data = read(loc / "plan.json")
    result = []
    for g in data["groups"]:
        layer = g["stratum"]
        uid = g["uid"]
        votes = read(loc / "votes" / (uid + ".json"))["signals"]
        for seed in SEEDS:
            draw = locked["draws"][str(seed)]
            vote = votes[str(seed)]
            result.append(
                dict(
                    round=n,
                    seed=seed,
                    sample=ticket("pool-alias", g["product_group"])[:20],
                    stratum=layer,
                    quota=data["quotas"][layer],
                    tie=ticket("stratum-v1", seed, layer, g["product_group"]),
                    source=locked["source"],
                    error=vote["error"],
                    affected=vote["affected"],
                    A=int(uid in draw["A"]["selected"]),
                    B=int(uid in draw["B"]["selected"]),
                )
            )
    return result


def field_counts(cards, home):
    """Keep the same validation row order as paired_bootstrap. No labels or image paths."""
    _, refs, _ = validation_reference(home)
    result = []
    for card in cards:
        n = card["round"]
        if n:
            data = read(directory(n, home) / "per-image-validation.json")
            counts = data[str(card["seed"])][card["strategy"]]["counts"]
        else:
            counts = diagnostics(read_card(card["model"], home), refs, home)[2]
        require(set(counts) == set(refs), "缺少验证图片计数")
        for index, uid in enumerate(sorted(refs), 1):
            tp, fp, fn = counts[uid]
            result.append(dict(model=card["model"], product=f"v{index:02d}", tp=tp, fp=fp, fn=fn))
    return result


def build(out, home=HOME, *, verified=None):
    report = progress(home) if verified is None else verified
    area = home / "audit/m4"
    cards = read(area / "model-cards.json")
    reviews = read(area / "review-audit.json")
    rounds = []
    contrast = []
    for n in range(1, report["rounds"] + 1):
        ledger = read(area / tag(n) / "ledger.json")
        picks = read(area / tag(n) / "selection.json")
        difficulty = selected_difficulty(n, home)
        side = products(n, home)
        ledger.update(selection=picks, difficulty=difficulty, review=reviews[n - 1], direct=side)
        rounds.append(ledger)
        for key, pair in ledger["by_seed"].items():
            d = difficulty[key]

            def row(a):
                item = pair[a]
                return {
                    a + "_" + k: v
                    for k, v in dict(
                        f1=item["metrics"]["field_f1"],
                        selected_estimated=d[a]["estimated_affected"],
                        selected_confirmed=d[a]["confirmed_affected"],
                        seconds=item["corrected_seconds"],
                        boxes=item["boxes_added"],
                        texts=item["readable_added"],
                        increment_pp=item["increment"]["field_f1"] * 100,
                        model=item["model"],
                    ).items()
                }

            contrast.append(
                dict(
                    round=n,
                    seed=key,
                    quota=20,
                    overlap=picks["seeds"][key]["overlap"],
                    random_fills_B=picks["seeds"][key]["random_fills"],
                    feedback=ledger["feedback"],
                    delta_B_minus_A_pp=100 * ledger["paired_delta"][key],
                    **row("A"),
                    **row("B"),
                    only_B_correct=sum(side[key]["resolved"].values()),
                    only_A_correct=sum(side[key]["regressed"].values()),
                    both_correct=side[key]["kept"],
                    both_wrong=side[key]["still_wrong"],
                )
            )
    recalculated = summarize({str(c["seed"]): c["model"] for c in cards if c["round"] == 0}, rounds)
    require(
        all(report[k] == v for k, v in recalculated.items()) and len(cards) == report["models"],
        "独立汇总与已验收台账不一致",
    )
    table = series(cards, rounds)
    public = dict(report=report, note=conclusion(report), models=cards, rounds=rounds)
    if report["completed"] and (area / "replayed.json").is_file():
        from scripts.m4_replay import field_digest

        repeated = read(area / "replayed.json")
        check_replay(repeated, cards)
        archived = {c["model"]: c for c in cards}
        public["replays"] = {}
        for r in repeated["records"]:
            reg = archived[r["model"]]
            previous = home / "runs/m3" / reg["binding"] / "validation/predictions.json"
            require(r["field_content"] == field_digest(read(previous)), "独立重放字段签名不匹配")
            public["replays"][r["model"]] = r["replay_latency"]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "validation.csv", table)
    write_csv(out / "pairs.csv", contrast)
    write_csv(out / "field-counts.csv", field_counts(cards, home))
    write_csv(
        out / "membership.csv", [r for entry in rounds for r in membership(entry["round"], home)]
    )
    atomic_json(out / "milestone.json", report)
    atomic_json(out / "model-cards.json", cards)
    atomic_json(out / "review-audit.json", reviews)
    atomic_json(out / "derivatives.json", read(area / "derivatives.json"))
    for entry in rounds:
        atomic_json(out / (tag(entry["round"]) + ".json"), entry)
    (out / "index.html").write_text(html_for(public), encoding="utf-8")
    names = [
        "index.html",
        "milestone.json",
        "model-cards.json",
        "review-audit.json",
        "derivatives.json",
        "validation.csv",
        "field-counts.csv",
    ]
    if rounds:
        names += ["pairs.csv", "membership.csv"] + [tag(item["round"]) + ".json" for item in rounds]
    if "replays" in public:
        atomic_json(out / "replayed.json", repeated)
        names.append("replayed.json")
    atomic_json(out / "files.json", {name: sha(out / name) for name in names})
    audit(out, bootstrap=True)
    return public


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--publish", action="store_true", help="仅在三轮全部验收后导出正式材料")
    opts = p.parse_args()
    result = progress()
    if opts.publish and not result["completed"]:
        raise SystemExit("完整验收前只能生成本机进度预览")
    target = ROOT / "evidence/m4" if opts.publish else ROOT / "outputs/m4/preview"
    evidence = build(target, verified=result)
    print(evidence["note"])
    print("path", target / "index.html")
