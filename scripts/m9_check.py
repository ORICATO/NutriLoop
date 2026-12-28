"""Standard-library verification of the anonymous, paired M9 results."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/m9"
SEEDS = (17, 43, 89, 131, 197)
SPLITS = {"held": 24, "validation": 30}
PARSERS = ("full", "baseline")
LEVELS = ("R1", "R2", "R3", "fixed")
NAMES = ["R0"] + [n + a for n in LEVELS for a in "ABC"]
PRIMARY = "held/exposure/R3/full/C-A"
NBOOT, RNG = 10000, 20261228
CODES = dict(
    correct="C",
    table_missing="T",
    basis="H",
    name_missing="M",
    amount_or_row="R",
    value="V",
    unit="U",
    decimal_scale="S",
    operator="O",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows):
    """One six-column row per product. Recompute F1 from pooled counts within a seed."""
    require(rows, "缺少商品")
    tp = fp = fn = hits = wrong = exact = 0
    errors = Counter()
    for t, p, n, y, z, fields in rows:
        require(
            all(type(k) is int and 0 <= k <= 5 for k in (t, p, n, y, z))
            and t + n == 5
            and t + p <= 5
            and y + z <= 5
            and isinstance(fields, str)
            and len(fields) == 5
            and set(fields) <= set(CODES.values())
            and fields.count("C") == t,
            "逐商品字段、错误编码或分母异常",
        )
        tp += t
        fp += p
        fn += n
        hits += y
        wrong += z
        exact += int(t == y == 5)
        errors.update(fields.replace("C", ""))
    total = 5 * len(rows)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / (2 * tp + fp + fn),
        coverage=(tp + fp) / total,
        nrv=hits / total,
        nrv_wrong=wrong,
        tables=exact,
        errors=dict(errors),
    )


def transitions(before, after):
    fixed, lost = Counter(), Counter()
    kept = still_wrong = 0
    for old, new in zip(before, after, strict=True):
        for a, b in zip(old, new, strict=True):
            for x, y in zip(a[-1], b[-1], strict=True):
                if x == y == "C":
                    kept += 1
                elif x == "C":
                    lost[y] += 1
                elif y == "C":
                    fixed[x] += 1
                else:
                    still_wrong += 1
    return dict(fixed=dict(fixed), lost=dict(lost), kept=kept, still_wrong=still_wrong)


def interval(values):
    ordered = sorted(values)
    result = []
    for q in (0.025, 0.975):
        x = (len(values) - 1) * q
        a = ordered[int(x)]
        result.append(a + (x - int(x)) * (ordered[math.ceil(x)] - a))
    return result


def resample(trials, draws):
    """Use the same product order across strategies AND seeds. First entry is the point estimate."""
    result = []
    for rows in trials:
        series = [aggregate(rows)["f1"]]
        pairs = [(r[0], r[1]) for r in rows]
        for draw in draws:
            tp = fp = 0
            for i in draw:
                t, p = pairs[i]
                tp += t
                fp += p
            series.append(2 * tp / (5 * len(draw) + tp + fp))
        result.append(series)
    return result


def contrast(before, after, seed_draws=None):
    diff = [
        [100 * (y - x) for x, y in zip(a, b, strict=True)]
        for a, b in zip(before, after, strict=True)
    ]
    per_seed = [r[0] for r in diff]
    values = [math.fsum(v) / len(diff) for v in zip(*diff, strict=True)]
    ci = interval(values[1:])
    verdict = "uncertain"
    if ci[0] > 0 and min(per_seed) > 0:
        verdict = "positive"
    if ci[1] < 0 and max(per_seed) < 0:
        verdict = "negative"
    out = dict(per_seed_pp=per_seed, mean_pp=values[0], ci95=ci, verdict=verdict)
    if seed_draws is not None:
        require(len(seed_draws) + 1 == len(values), "种子与商品重抽次数不一致")
        out["seed_product_ci95"] = interval(
            [
                math.fsum(diff[s][i] for s in indices) / len(indices)
                for i, indices in enumerate(seed_draws, 1)
            ]
        )
    return out


def check_draw(group, size):
    require(set(group) == set("ABC"), "不完整的配对")
    a = group["A"]
    for arm, draw in group.items():
        ids = draw["selected"]
        explore = draw["explore"]
        require(
            len(set(ids)) == len(ids) == 20
            and all(type(i) is int and 0 <= i < size for i in ids)
            and all(type(draw[x]) is int and draw[x] > 0 for x in ("ms", "boxes", "texts"))
            and draw["boxes"] - draw["texts"] == 20
            and all(type(x) is int and x >= 0 for x in draw["layers"].values())
            and sum(draw["layers"].values()) == 20
            and all(draw[k] == a[k] for k in ("layers", "boxes", "texts"))
            and 50 * abs(a["ms"] - draw["ms"]) <= a["ms"]
            and len(set(explore)) == len(explore) == (4 if arm == "C" else 0)
            and set(explore) <= set(ids) & set(a["selected"])
            and (
                draw["feasible"] is None
                if arm == "A"
                else type(draw["feasible"]) is int and draw["feasible"] > 0
            ),
            "选样数量、分层、标注量、探索名额或复核时间不一致",
        )
        if arm in ("B", "C"):
            for prefix in ("", "random_"):
                evidence = draw[prefix + "evidence"]
                utility = draw[prefix + "utility"]
                require(
                    set(evidence)
                    <= {"correct", "nrv_only", "ocr", "det", "both", "parser", "unresolved"}
                    and all(type(x) is int and 0 <= x <= 100 for x in evidence.values())
                    and sum(evidence.values()) == 100
                    and type(utility) is int
                    and 0 <= utility <= 80,
                    "训练建议或字段分类不完整",
                )
            if arm == "C":
                require(draw["utility"] >= draw["random_utility"], "训练分数低于可行随机名单")


def verify_records(body):
    require(
        body.get("schema") == 1
        and body.get("primary") == PRIMARY
        and body.get("scope") == "reviewed_pool_replay"
        and body.get("seeds") == list(SEEDS)
        and body.get("nboot") == NBOOT
        and body.get("rng") == RNG
        and body.get("products") == SPLITS
        and body.get("codes") == CODES
        and body.get("independent_external") is False
        and body.get("deployment_changed") is False
        and body.get("locked_test_used") is False
        and set(body.get("records", {})) == set(NAMES)
        and set(body.get("draws", {})) == {f"R{n}-{s}" for n in (1, 2, 3) for s in SEEDS},
        "实验范围、分母、主对照或完整性校验失败",
    )
    for n, size in enumerate((30, 30, 28), 1):
        for s in SEEDS:
            check_draw(body["draws"][f"R{n}-{s}"], size)
    records = body["records"]
    models = set()
    for name, by_seed in records.items():
        require(set(by_seed) == set(map(str, SEEDS)), "模型存在缺失种子")
        for s, item in by_seed.items():
            n = 3 if name.startswith("fixed") else int(name[1])
            draws = [body["draws"][f"R{i}-{s}"][name[-1]] for i in range(1, n + 1)]
            boxes = 572 + sum(d["boxes"] for d in draws)
            texts = 542 + sum(d["texts"] for d in draws)
            high = not name.startswith("fixed")
            expected = [540 + 360 * n, (120 * texts + 271) // 542] if high else [540, 120]
            require(
                item["seed"] == int(s)
                and item["round"] == n
                and item["arm"] == (name[-1] if n else "R0")
                and item["images"] == 30 + n * 20
                and item["boxes"] == boxes
                and item["texts"] == texts
                and item["steps"] == expected
                and item["recipe"] == records[name[:-1] + "A" if n else "R0"][s]["recipe"]
                and all(
                    re.fullmatch("[0-9a-f]{64}", item[k])
                    for k in ("model", "dataset", "recipe", "det", "rec", "predictions")
                )
                and (high or item["dataset"] == records["R3" + name[-1]][s]["dataset"])
                and (n or item["dataset"] == body["anchor"])
                and item["model"] not in models,
                f"{name}/{s} 的训练预算、数据或模型信息异常",
            )
            models.add(item["model"])
            require(set(item["sets"]) == set(SPLITS), "缺少留出或开发验证结果")
            for split, size in SPLITS.items():
                section = item["sets"][split]
                require(set(section) == set(PARSERS), "解析对照缺失")
                for rows in section.values():
                    require(len(rows) == size, "评估商品数不正确")
                    aggregate(rows)
    require(len(models) == 65, "模型重复或缺失")


def _indices(seed, size, count=NBOOT):
    rng = random.Random(seed)
    return [rng.choices(range(size), k=size) for _ in range(count)]


def _summary(records, split, parser, draws, seed_draws):
    rows = {k: [t[str(s)]["sets"][split][parser] for s in SEEDS] for k, t in records.items()}
    trials = {k: resample(v, draws) for k, v in rows.items()}
    metrics, paired = {}, {}
    for k, data in rows.items():
        per_seed = [aggregate(r) for r in data]
        errors = sum((Counter(r["errors"]) for r in per_seed), Counter())
        metrics[k] = {
            field: mean(r[field] for r in per_seed)
            for field in ("f1", "coverage", "nrv", "nrv_wrong", "tables", "tp", "fp", "fn")
        }
        metrics[k].update(errors=dict(errors), by_seed=[r["f1"] for r in per_seed])
        if k == "R0":
            continue
        prev = ("R0" if k[1] == "1" else f"R{int(k[1]) - 1}" + k[-1]) if k.startswith("R") else None
        comparison = dict(vs_start=contrast(trials["R0"], trials[k]))
        if prev:
            comparison["vs_previous"] = contrast(trials[prev], trials[k])
            comparison["changes"] = transitions(rows[prev], data)
        else:
            comparison["exposure_minus_fixed"] = contrast(trials[k], trials["R3" + k[-1]])
        if k[-1] != "A":
            a = k[:-1] + "A"
            comparison["vs_random"] = contrast(trials[a], trials[k], seed_draws)
            comparison["difference"] = transitions(rows[a], data)
        if k[-1] == "C":
            comparison["vs_priority"] = contrast(trials[k[:-1] + "B"], trials[k])
        paired[k] = comparison
    return dict(metrics=metrics, paired=paired)


def summarize(body):
    verify_records(body)
    sets = {}
    seed_draws = _indices(RNG + 1, len(SEEDS))
    for split, size in SPLITS.items():
        draws = _indices(RNG, size)
        sets[split] = {
            parser: _summary(body["records"], split, parser, draws, seed_draws)
            for parser in PARSERS
        }
    budgets = {}
    for arm in "ABC":
        all_draws = [g[arm] for g in body["draws"].values()]
        diversity = [
            len(set().union(*(body["draws"][f"R{n}-{s}"][arm]["selected"] for s in SEEDS)))
            for n in (1, 2, 3)
        ]
        budgets[arm] = dict(
            boxes=sum(d["boxes"] for d in all_draws),
            texts=sum(d["texts"] for d in all_draws),
            ms=sum(d["ms"] for d in all_draws),
            products=diversity,
            evidence=dict(sum((Counter(d.get("evidence", {})) for d in all_draws), Counter())),
            random_evidence=dict(
                sum((Counter(d.get("random_evidence", {})) for d in all_draws), Counter())
            ),
            utility=sum(d.get("utility", 0) for d in all_draws),
            random_utility=sum(d.get("random_utility", 0) for d in all_draws),
            shared_with_a=sum(
                len(set(g["A"]["selected"]) & set(g[arm]["selected"]))
                for g in body["draws"].values()
            ),
            max_cost_gap_pct=max(
                100 * abs(g[arm]["ms"] / g["A"]["ms"] - 1) for g in body["draws"].values()
            ),
        )
    return dict(
        primary=PRIMARY,
        result=sets["held"]["full"]["paired"]["R3C"]["vs_random"],
        sets=sets,
        budgets=budgets,
        plan=body["plan"],
        products=SPLITS,
        seeds=list(SEEDS),
        nboot=NBOOT,
        models=65,
        reused=3,
    )


def verify_extra(main, body):
    n = body["included"]
    seen = body["positions"]
    excluded = body["exclusions"]
    require(
        body["schema"] == 1
        and body["scope"] == "unused_public_ai_reading"
        and body["human_verified"] is False
        and re.fullmatch("[0-9a-f]{64}", body["reference"])
        and body["plan"] == main["plan"]
        and all(
            type(v) is int and v >= 0
            for v in (
                n,
                seen,
                body["candidates"],
                body["repeat"],
                *excluded.values(),
                *body["basis"].values(),
            )
        )
        and 0 < n <= 80
        and n <= seen <= body["candidates"] == 267
        and (n == 80 or seen == body["candidates"])
        and 0 <= body["repeat"] <= n
        and n + sum(excluded.values()) == seen
        and set(excluded)
        <= {"crop", "multiple", "missing", "foreign", "blur", "private", "basis", "layout"}
        and set(body["basis"]) == {"g", "ml", "serving"}
        and sum(body["basis"].values()) == n
        and set(body["records"]) == {"R0", "R3A", "R3B", "R3C"},
        "未入组商品核验的范围、来源或分母异常",
    )
    for group, records in body["records"].items():
        require(set(records) == set(map(str, SEEDS)), "补充评估缺少种子")
        for seed, item in records.items():
            require(
                item["model"] == main["records"][group][seed]["model"]
                and re.fullmatch("[0-9a-f]{64}", item["predictions"])
                and set(item["outcomes"]) == set(PARSERS),
                "补充评估必须使用相同的完整模型对",
            )
            for values in item["outcomes"].values():
                require(len(values) == n, "补充样本数不一致")
                aggregate(values)


def extra_summary(main, body, *, draw_count=NBOOT):
    verify_extra(main, body)
    draws = _indices(RNG, body["included"], draw_count)
    seeds = _indices(RNG + 1, len(SEEDS), draw_count)
    sets = {}
    for mode in PARSERS:
        groups = {
            k: [v[str(s)]["outcomes"][mode] for s in SEEDS] for k, v in body["records"].items()
        }
        series = {k: resample(trials, draws) for k, trials in groups.items()}
        metrics = {}
        for k, values in groups.items():
            rows = [aggregate(t) for t in values]
            metrics[k] = {
                f: mean(r[f] for r in rows)
                for f in ("f1", "coverage", "nrv", "nrv_wrong", "tables", "tp", "fp", "fn")
            }
            metrics[k]["errors"] = dict(sum((Counter(r["errors"]) for r in rows), Counter()))
        paired = {}
        for pair, first, last in (
            ("C-A", "R3A", "R3C"),
            ("B-A", "R3A", "R3B"),
            ("C-B", "R3B", "R3C"),
            ("A-R0", "R0", "R3A"),
            ("B-R0", "R0", "R3B"),
            ("C-R0", "R0", "R3C"),
        ):
            paired[pair] = contrast(series[first], series[last], seeds)
        sets[mode] = dict(
            metrics=metrics, changes=transitions(groups["R3A"], groups["R3C"]), **paired
        )
    return sets


def verify_commitment(receipt, main, supplement=None, *, root=ROOT):
    """Check result identity against the pre-assessment commit in this checkout."""
    for key in ("plan", "primary", "products", "seeds", "protocol", "scoring"):
        require(main[key] == receipt[key], "实验方案或计分程序版本不同")
    files = {**receipt["protocol"], **receipt["scoring"], **receipt.get("extra_code", {})}
    for name, expected in files.items():
        path = root / name
        require(
            path.resolve().is_relative_to(root.resolve())
            and path.is_file()
            and sha(path) == expected,
            "预登记程序或方案变化 " + name,
        )
    if supplement is not None:
        for k in ("reference", "included", "positions", "repeat", "human_verified", "exclusions"):
            require(supplement[k] == receipt["supplementary"][k], "补充核验参考或分母变化")


def check_extra(folder=OUT):
    packet = json.loads((folder / "supplement.json").read_bytes())
    main = json.loads((folder / "records.json").read_bytes())
    require(sha(folder / "records.json") == packet["main_sha256"], "主实验文件与补充评估不匹配")
    data = packet["data"]
    if (folder / "protocol.json").exists():
        verify_commitment(json.loads((folder / "protocol.json").read_bytes()), main, data)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    require(hashlib.sha256(payload).hexdigest() == packet["data_sha256"], "补充核验内容变化")
    derived = extra_summary(main, data)
    require(packet["summary"] == derived, "补充核验的原始计数与结论不一致")
    return packet


def check(folder=OUT):
    def load(filename):
        return json.loads((folder / filename).read_text(encoding="utf-8"))

    files = load("files.json")
    require(set(files) == {"records.json", "summary.json"}, "核查目录缺少必要清单")
    for file, key in files.items():
        require(sha(folder / file) == key, "文件摘要不一致 " + file)
    raw = load("records.json")
    if (folder / "protocol.json").exists():
        verify_commitment(load("protocol.json"), raw)
    result = summarize(raw)
    require(result == load("summary.json"), "分数、区间或结论与逐商品记录不符")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-extra", action="store_true")
    args = parser.parse_args()
    require((OUT / "protocol.json").is_file(), "缺少评估前固定的 protocol.json")
    require((OUT / "files.json").is_file(), "尚无完整成绩。不能用部分训练记录推断结果。")
    result = check()
    print("65 套记录核验完成。内部留出 24 款，开发验证 30 款。")
    print("主对照 C 减 A（百分点）", json.dumps(result["result"], ensure_ascii=False))
    if args.require_extra or (OUT / "supplement.json").exists():
        extra = check_extra()
        print("另有", extra["data"]["included"], "款未入组公开商品。AI 目视参考未经人工复核。")
        print("补充核验 C 减 A（百分点）", json.dumps(extra["summary"]["full"]["C-A"]))
    print("仅复算匿名计数，没有加载模型或读取原锁定测试资料。")
