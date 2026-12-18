"""Recalculate the published draw and F1 deltas with Python 3.10+ standard library only.

Usage: python scripts/audit_m4.py [evidence/m4]. No WSL, GPU, photos or credentials needed.
Use --bootstrap in a NumPy environment to check the paired confidence intervals too.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

PRIORITY = {"none": 0, "text": 1, "row": 2, "missing": 2, "basis": 3, "unit": 3}
SEEDS = ("17", "43", "89")


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def check_layer(rows):
    """Reconstruct A without touching feedback. Then rank B by type, affected count, shared tie."""
    quota = int(rows[0]["quota"])
    ensure(0 <= quota <= len(rows) and all(int(x["quota"]) == quota for x in rows), "配额不符")
    for k in ("sample", "tie"):
        ensure(len({x[k] for x in rows}) == len(rows), "抽样键重复")
    for j, x in enumerate(sorted(rows, key=lambda r: r["tie"])):
        ensure(int(x["A"]) == int(j < quota), "随机组排名不符")
    for x in rows:
        count = int(x["affected"])
        ensure(
            x["error"] in PRIORITY and 0 <= count <= 5 and (count == 0) == (x["error"] == "none"),
            "错误标签异常",
        )
    order = sorted(rows, key=lambda r: (-PRIORITY[r["error"]], -int(r["affected"]), r["tie"]))
    for j, x in enumerate(order):
        ensure(int(x["B"]) == int(j < quota), "反馈组排名不符")


def field_score(rows):
    ensure(len(rows) == len({r["product"] for r in rows}) == 30, "需要同一批 30 款商品")
    total = Counter()
    for r in rows:
        tp, fp, fn = (int(r[k]) for k in ("tp", "fp", "fn"))
        ensure(min(tp, fp, fn) >= 0 and tp + fn == 5 and tp + fp <= 5, "单图 TP/FP/FN 异常")
        total.update(tp=tp, fp=fp, fn=fn)
    return 2 * total["tp"] / (2 * total["tp"] + total["fp"] + total["fn"])


def check_interval(counts, expected):
    """Same 5,000 product draws, implemented independently via indexed sample sums."""
    import numpy as np

    a = np.array(
        [
            [
                [
                    [int(x[k]) for k in ("tp", "fp", "fn")]
                    for x in sorted(counts[s, arm], key=lambda x: x["product"])
                ]
                for arm in ("A", "B")
            ]
            for s in SEEDS
        ],
        dtype=np.int64,
    )
    ids = np.random.default_rng(17).integers(0, 30, (5000, 30))
    sums = a[:, :, ids, :].sum(axis=3)
    tp, fp, fn = (sums[..., i] for i in range(3))
    f = 2 * tp / (2 * tp + fp + fn)
    values = (f[:, 1] - f[:, 0]).mean(axis=0)
    ci = np.percentile(values, [2.5, 97.5])
    ensure(np.allclose(ci, expected, atol=1e-10, rtol=0), "商品配对重抽区间不符")


def check_replay(report, cards):
    """Independently cross-check secondary timings and non-timing fields against model cards."""
    registered = {r["model"]: r for r in cards}
    rows = report["records"]
    plan = [
        (n, a, int(seed))
        for n in (3, 2, 1, 0)
        for seed in reversed(SEEDS)
        for a in (("B", "A") if n else ("R0",))
    ]
    ensure(
        report["scope"] == "validation"
        and report["models"] == len(rows) == len(registered) == 21
        and report["unique_images"] == 30
        and report["image_evaluations"] == 630
        and report["field_evaluations"] == 3150
        and report["order"] == "reverse_of_primary_evaluation"
        and report["secondary_measurements_only"]
        and report["original_measurements_preserved"]
        and {x["model"] for x in rows} == set(registered),
        "重放轮次或验证范围不一致",
    )
    for row, slot in zip(rows, plan, strict=True):
        card = registered[row["model"]]
        ensure(
            (row["round"], row["strategy"], row["seed"]) == slot
            and row["scope"] == "validation"
            and row["validation"] == report["validation"]
            and row["images"] == 30
            and row["fields"] == 150
            and row["checks"]
            and all(row["checks"].values())
            and row["device"] == "gpu:0"
            and not any(
                row[k] for k in ("training_run", "locked_test_present", "training_set_present")
            )
            and all(
                row[k] == card[k]
                for k in ("round", "strategy", "seed", "config", "dataset", "validation")
            )
            and row["archive"] == card["source"]["sha256"]
            and row["code"] == card["source"]["commit"]
            and all(row[k] == card["metrics"][k] for k in ("field_f1", "map50", "text_accuracy"))
            and all(row["original_latency"][k] == card["metrics"][k] for k in ("p50_ms", "p95_ms"))
            and 0
            < row["replay_latency"]["p50_ms"]
            <= row["replay_latency"]["p95_ms"]
            < float("inf"),
            "重放顺序、身份、指标或时延发生变化",
        )


def audit(root, bootstrap=False):
    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    def rows(name):
        with (root / name).open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    files = load("files.json")
    m = load("milestone.json")
    n = m["rounds"]
    required = {
        "index.html",
        "validation.csv",
        "milestone.json",
        "review-audit.json",
        "derivatives.json",
        "model-cards.json",
        "field-counts.csv",
    }
    if n:
        required.update(["pairs.csv", "membership.csv", *[f"R{i}.json" for i in range(1, n + 1)]])
    if "replayed.json" in files:
        ensure(n == 3, "重放结果不能提前汇总")
        required.add("replayed.json")
    ensure(set(files) == required, "证据清单不完整")
    for name, checksum in files.items():
        ensure(
            not (root / name).is_symlink()
            and hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum,
            "文件校验失败 " + name,
        )
    ensure(
        0 <= n <= 3
        and m["scope"] == "validation"
        and m["groups"] == 30
        and m["completed"] == (n == 3)
        and not m["locked_test_evaluated"],
        "仅核查开发验证结果",
    )
    models = rows("validation.csv")
    if "replayed.json" in files:
        check_replay(load("replayed.json"), load("model-cards.json"))
    derivatives = load("derivatives.json")
    digest = hashlib.sha256(
        json.dumps(derivatives, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    summary = m["training_derivatives"]
    ensure(
        len(derivatives) == summary["versions"] == 1 + 6 * n
        and digest == summary["digest"]
        and summary["unique_images"] == 30 + m["approved_unique"],
        "训练文件核查摘要不符",
    )
    budgets = {
        r["dataset"]: (r["checked_images"], r["checked_boxes"], r["checked_texts"])
        for r in derivatives
    }
    ensure(
        set(budgets) == {r["dataset"] for r in models}
        and all(
            budgets[r["dataset"]] == (int(r["images"]), int(r["boxes"]), int(r["readable"]))
            for r in models
        ),
        "训练格式预算与模型清单不符",
    )
    ensure(
        len({r["model"] for r in models}) == len(models) == m["models"] == 3 + 6 * n, "模型数量不符"
    )
    counts = defaultdict(list)
    for r in rows("field-counts.csv"):
        counts[r["model"]].append(r)
    scores = {}
    by_model = {}
    for row in models:
        key = int(row["round"]), row["seed"], row["strategy"]
        ensure(
            row["validation"] == m["validation"]
            and row["seed"] in SEEDS
            and key not in scores
            and int(row["det_steps"]) == 540
            and int(row["rec_steps"]) == 120
            and int(row["images"]) == 30 + 20 * key[0],
            "训练或验证预算不符",
        )
        by_model[key] = counts[row["model"]]
        ensure(
            {r["product"] for r in by_model[key]} == {f"v{i:02d}" for i in range(1, 31)},
            "验证图集合发生变化",
        )
        f = field_score(by_model[key])
        ensure(abs(f - float(row["field_f1"])) < 1e-10, "实测字段 F1 不符")
        scores[key] = f
    ensure(
        len(counts) == len(models) and all((0, s, "R0") in scores for s in SEEDS), "起点或计数不全"
    )
    if not n:
        return dict(pairs=0, models=3, validation_images=30, delta_pp=[])
    samples = rows("membership.csv")
    contrasts = rows("pairs.csv")
    ensure(len(samples) == 120 * n and len(contrasts) == 3 * n == m["pairs"], "缺少候选或配对记录")
    deltas = []
    previous = set()
    for k in range(1, n + 1):
        ledger = load(f"R{k}.json")
        common = set()
        union = set()
        effects = []
        grouped = {}
        for seed in SEEDS:
            draw = [r for r in samples if int(r["round"]) == k and r["seed"] == seed]
            identities = {r["sample"] for r in draw}
            ensure(
                len(draw) == len(identities) == 40
                and identities.isdisjoint(previous)
                and (not common or common == identities),
                "同轮不配对或跨轮有重复",
            )
            common = identities
            layers = defaultdict(list)
            for item in draw:
                ensure(item["source"] == "ai_review", "粗审来源不一致")
                layers[item["stratum"]].append(item)
                if int(item["A"]) or int(item["B"]):
                    union.add(item["sample"])
            for group in layers.values():
                check_layer(group)
            ensure(
                {x: int(y[0]["quota"]) for x, y in layers.items()} == ledger["selection"]["quotas"],
                "分层预算不符",
            )
            (pair,) = [row for row in contrasts if int(row["round"]) == k and row["seed"] == seed]
            for arm in "AB":
                selected = [x for x in draw if int(x[arm])]
                ensure(
                    len(selected) == 20
                    and sum(int(x["affected"]) for x in selected)
                    == int(pair[arm + "_selected_estimated"]),
                    "入选图或影响项数不符",
                )
                grouped[seed, arm] = by_model[k, seed, arm]
                prev = scores[k - 1, seed, arm if k > 1 else "R0"]
                ensure(
                    abs((scores[k, seed, arm] - prev) * 100 - float(pair[arm + "_increment_pp"]))
                    < 1e-8,
                    "环比不符",
                )
            delta = scores[k, seed, "B"] - scores[k, seed, "A"]
            ensure(
                abs(100 * delta - float(pair["delta_B_minus_A_pp"])) < 1e-8
                and abs(delta - ledger["paired_delta"][seed]) < 1e-10,
                "同种子配对差不符",
            )
            ensure(
                sum(int(x["A"]) * int(x["B"]) for x in draw) == int(pair["overlap"])
                and sum(int(x["B"]) for x in draw if x["error"] == "none")
                == int(pair["random_fills_B"]),
                "抽样重合或补位不符",
            )
            effects.append(delta)
        previous.update(common)
        ensure(
            len(union) == ledger["approved_images"]
            and ledger["comparison"]["groups"] == 30
            and ledger["comparison"]["draws"] == 5000
            and abs(mean(effects) - ledger["comparison"]["delta"]) < 1e-10,
            "复核并集或平均差不符",
        )
        if bootstrap:
            check_interval(grouped, ledger["comparison"]["interval"])
        deltas.append(round(100 * mean(effects), 6))
    if n == 3:
        ensure(m["primary"] == ledger["comparison"], "主对照必须是第三轮")
    return dict(
        pairs=3 * n, models=len(models), validation_images=30, delta_pp=deltas, bootstrap=bootstrap
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1] / "evidence/m4"
    )
    p.add_argument("--bootstrap", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.bootstrap), ensure_ascii=False))
