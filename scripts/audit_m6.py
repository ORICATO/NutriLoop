"""Offline M6 verification with the Python standard library. No models or images required."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

SEEDS = (17, 43, 89)
NUTRIENTS = ("energy", "protein", "fat", "carbohydrate", "sodium")
PRODUCTS = [f"T{i:02d}" for i in range(1, 41)]
DATA_FILES = {
    "seal.json",
    "reproduction.json",
    "ledger.json",
    "ledger.csv",
    "groups.csv",
    "errors.csv",
    "field-counts.csv",
    "paired.csv",
    "timings.csv",
    "bootstrap.csv.gz",
    "replay.json",
    "milestone.json",
    "index.html",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def equal(x, y):
    return math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-10)


def f1(tp, fp, fn):
    require(min(tp, fp, fn) >= 0 and (tp + fn) > 0, "无有效参考分母")
    return 2 * tp / (2 * tp + fp + fn)


def quantile(vals, q):
    require(vals and all(math.isfinite(x) for x in vals) and 0 <= q <= 1, "分位数输入错误")
    a = sorted(vals)
    x = (len(a) - 1) * q
    return a[int(x)] + (a[math.ceil(x)] - a[int(x)]) * (x - int(x))


def decode_draws(raw):
    rows = [
        tuple(map(int, r.split(","))) for r in gzip.decompress(raw).decode("ascii").splitlines()
    ]
    require(
        len(rows) == 5000 and all(len(r) == 40 and min(r) >= 0 and max(r) < 40 for r in rows),
        "配对抽样索引必须为 5000 组，每组 40 款",
    )
    return rows


def interval(counts, draws):
    """Independent paired calculation. An index row is shared across all six model profiles."""
    scores = []
    for seed in SEEDS:
        for arm in ("A", "B"):
            data = counts[seed][arm]
            require(set(data) == set(PRODUCTS), "商品未对齐")
            scores.append([data[k] for k in PRODUCTS])

    def effect(indices):
        means = []
        for i, data in enumerate(scores):
            tp = fp = fn = 0
            for j in indices:
                a, b, c = data[j]
                tp += a
                fp += b
                fn += c
            means.append((1 if i % 2 else -1) * f1(tp, fp, fn))
        return math.fsum(means) / 3

    samples = [effect(indices) for indices in draws]
    return effect(range(40)), [quantile(samples, q) for q in (0.025, 0.975)]


def check_release(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf8"))

    files = read("files.json")
    require(set(files) == DATA_FILES, "缺少正式账本文件")
    for name, h in files.items():
        path = root / name
        require(
            not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == h,
            "文件摘要不符 " + name,
        )
    release = read("seal.json")
    body = release["body"]
    key = release["seal"]
    require(
        key == digest(body)
        and body["scope"] == "locked"
        and body["policy"]["seeds"] == list(SEEDS)
        and body["policy"]["contrast"] == "R3 B-A"
        and not body["policy"]["post_test_selection"]
        and body["holdout"]["count"] == 40
        and body["holdout"]["fields"] == 200
        and body["holdout"]["role"] == "test"
        and body["holdout"]["training_eligible"] is False
        and body["decision"]["scope"] == "validation",
        "封存摘要或测试协议变动",
    )
    rep = read("reproduction.json")
    require(
        rep["name"] == "M0-s17"
        and rep["original"] == body["models"][0]["model"]
        and rep["replica"] == body["reproduction"]["excluded_replica"]
        and rep["replica"] not in {r["model"] for r in body["models"]}
        and rep["validation"]["scope"] == "validation"
        and rep["validation"]["scores_equal"]
        and rep["validation"]["field_content_equal"]
        and rep["all_parameters_equal"]
        and files["reproduction.json"] == body["reproduction"]["receipt"]
        and all(
            rep["components"][k]["parameters"]["original"]
            == rep["components"][k]["parameters"]["repeat"]
            and rep["components"][k]["steps"] == n
            for k, n in (("det", 540), ("rec", 120))
        ),
        "独立复训不一致或副本混入评估",
    )
    stage = read("milestone.json")
    data = read("ledger.json")
    rerun = read("replay.json")
    s = data["summary"]
    require(
        s["scope"] == stage["scope"] == "locked"
        and s["seal"] == stage["seal"] == key
        and data["decision"] == body["decision"]
        and s["version"] == body["holdout"]["version"]
        and s["products"] == 40
        and s["fields"] == 200
        and stage["completed"]
        and stage["measurements"] == s["measurements"] == 1160
        and data["policy"] == body["policy"],
        "汇总没有绑定实际封存",
    )
    require(
        rerun == data["replay"]
        and rerun["seal"] == key
        and rerun["name"] == "M0-s17"
        and rerun["model"] == rep["original"]
        and rerun["version"] == s["version"]
        and rerun["scope"] == "locked"
        and rerun["device"] == "gpu"
        and rerun["fields"] == 200
        and rerun["images"] == 40
        and rerun["historical"] == stage["formal_signature"] == data["formal_signature"]
        and rerun["passed"]
        and rerun["files_preserved"]
        and rerun["old_outputs"] != rerun["new_outputs"]
        and set(rerun["checks"])
        == {"field_equal", "scores_equal", "errors_equal", "counts_equal", "output_equal"}
        and all(v is True for v in rerun["checks"].values())
        and all(equal(v, 0) for k, v in rerun["delta"].items() if k not in ("p50_ms", "p95_ms")),
        "重放记录与正式运行不同",
    )
    # Check the *values* against the original scorer as well as the receipt's booleans.
    detail = data["diagnostics"][rerun["name"]]
    trials = detail["trials"]
    require(
        len(trials) == 1
        and trials[0]["direction"] == "forward"
        and trials[0]["order_digest"] == rerun["image_ids_sha256"]
        and [t["output_file"] for t in trials] == rerun["old_outputs"]
        and len(rerun["new_outputs"]) == 1
        and all(
            isinstance(x, str) and len(x) == 64 and all(c in "abcdef0123456789" for c in x)
            for x in rerun["old_outputs"] + rerun["new_outputs"]
        ),
        "重放输出、图片顺序或试次不符",
    )
    m = detail["metrics"]
    baseline = dict(
        map50=m["map50"],
        text_accuracy=m["text"]["accuracy"],
        cer=m["text"]["cer"],
        field_f1=m["e2e"]["f1"],
        nrv_accuracy=m["e2e"]["nrv_accuracy"],
        table_accuracy=m["table_accuracy"],
        tp=m["e2e"]["tp"],
        fp=m["e2e"]["fp"],
        fn=m["e2e"]["fn"],
        **m["latency"]["elapsed_ms"],
    )
    require(
        set(baseline) == set(rerun["original"]) == set(rerun["replayed"]) == set(rerun["delta"]),
        "缺少重放字段",
    )
    for k, expected in baseline.items():
        a, b, d = (rerun[label][k] for label in ("original", "replayed", "delta"))
        require(
            all(type(x) in (int, float) and math.isfinite(x) for x in (a, b, d))
            and a == expected
            and equal(b - a, d)
            and (b > 0 if k in ("p50_ms", "p95_ms") else a == b),
            "重放原值、实测值或差额矛盾 " + k,
        )
    require(rerun["replayed"]["p50_ms"] <= rerun["replayed"]["p95_ms"], "重放时间分位数顺序错误")
    html = (root / "index.html").read_text(encoding="utf8")
    start = '<script type="application/json" id="ledgerData">'
    require(
        html.count(start) == 1 and json.loads(html.split(start)[1].split("</script>")[0]) == data,
        "离线页面内嵌数据不一致",
    )
    return body, data


def by_key(rows, key):
    index = {r[key]: r for r in rows}
    require(len(index) == len(rows), "重复行 " + key)
    return index


def check_rows(source, r, detail, csv_row, pieces, err_rows, clock):
    name = source["name"]
    require(
        all(v == r.get(k) for k, v in source.items())
        and csv_row["model"] == source["model"]
        and csv_row["dataset"] == r["dataset"]
        and csv_row["config"] == r["config"]
        and csv_row["training_commit"] == r["training_commit"]
        and len(pieces) == 40
        and [v["product"] for v in pieces] == PRODUCTS,
        "模型三元组或样本顺序不一致 " + name,
    )
    counts = {}
    labels = {}
    nrv = 0
    for v in pieces:
        t = v["product"]
        tp, fp, fn = [int(v[k]) for k in ("tp", "fp", "fn")]
        nrv += int(v["nrv_hits"])
        require(
            0 <= int(v["nrv_hits"]) <= 5
            and min(tp, fp, fn) >= 0
            and tp + fn == 5
            and tp + fp <= 5
            and tp == sum(v[n] == "correct" for n in NUTRIENTS),
            "逐图命中不一致",
        )
        counts[t] = [tp, fp, fn]
        for n in NUTRIENTS:
            labels[t + "/" + n] = v[n]
    totals = list(map(sum, zip(*counts.values())))
    m = detail["metrics"]
    e = m["e2e"]
    require(
        totals == [r[k] for k in ("tp", "fp", "fn")] == [e[k] for k in ("tp", "fp", "fn")]
        and equal(f1(*totals), r["field_f1"])
        and e["reference_fields"] == 200
        and e["nrv_count"] == 200
        and equal(nrv / 200, r["nrv_accuracy"])
        and equal((totals[0] + totals[1]) / 200, r["coverage"]),
        "字段或 NRV 分母不正确",
    )
    text = m["text"]
    require(
        equal(text["correct"] / text["cells"], r["text_accuracy"])
        and equal(text["errors"] / text["reference_characters"], r["cer"])
        and equal(m["tables_exact"] / 40, r["table_accuracy"])
        and m["images"] == 40
        and len(m["ap50"]) == 5
        and equal(mean(m["ap50"].values()), r["map50"]),
        "检测、识别分母或整表率不正确",
    )
    for metric, col in (("manual_text", "manual_text_f1"), ("manual_ocr", "manual_ocr_f1")):
        v = m[metric]
        require(equal(f1(v["tp"], v["fp"], v["fn"]), r[col]), "诊断路径 F1 不一致")
    require(
        Counter(labels.values()) == Counter(r["errors"])
        and {e["category"]: int(e["count"]) for e in err_rows if int(e["count"])} == r["errors"]
        and len({v["category"] for v in err_rows}) == len(err_rows),
        "错误类型分布不符",
    )
    required = 40 if r["device"] == "gpu" else 80
    require(
        len(clock) == r["measurements"] == required
        and [v["product"] for v in clock] == PRODUCTS + ([] if required == 40 else PRODUCTS[::-1])
        and all(
            v["direction"] == ("forward" if i < 40 else "reverse") for i, v in enumerate(clock)
        ),
        "预定顺序或测量量不符",
    )
    for metric, timings in m["latency"].items():
        values = [float(x[metric]) for x in clock]
        require(
            min(values) >= 0
            and equal(quantile(values, 0.5), timings["p50_ms"])
            and equal(quantile(values, 0.95), timings["p95_ms"]),
            "时延重算不一致",
        )
    for k in (
        "field_f1",
        "p50_ms",
        "p95_ms",
        "map50",
        "text_accuracy",
        "cer",
        "tp",
        "fp",
        "fn",
        "nrv_accuracy",
        "table_accuracy",
        "coverage",
        "manual_text_f1",
        "manual_ocr_f1",
        "weights_bytes",
    ):
        require(equal(csv_row[k], r[k]), "指标 CSV 与模型记录不符 " + k)
    require(
        all(equal(m["latency"]["elapsed_ms"][k], r[k]) for k in ("p50_ms", "p95_ms")),
        "时延口径混淆",
    )
    return counts, labels


def audit(root):
    def table(k):
        with (root / (k + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    body, data = check_release(root)
    s = data["summary"]
    profiles = s["profiles"]
    roster = by_key(body["models"], "name")
    flat = by_key(table("ledger"), "name")
    require(
        len(roster) == 25 and set(roster) == set(profiles) == set(flat) == set(data["diagnostics"]),
        "正式模型或对照缺失",
    )
    tables = []
    for k in ("field-counts", "errors", "timings"):
        grouped = defaultdict(list)
        for r in table(k):
            grouped[r["name"]].append(r)
        require(set(grouped) == set(roster), "逐图或计时表存在额外版本")
        tables.append(grouped)
    counts = {}
    labels = {}
    for name, source in roster.items():
        counts[name], labels[name] = check_rows(
            source,
            profiles[name],
            data["diagnostics"][name],
            flat[name],
            *(t[name] for t in tables),
        )
    require(digest(counts["M0-s17"]) == data["replay"]["counts_sha256"], "重放逐商品计数不同")

    def verify_transitions(a, b, result):
        first = labels[a]
        last = labels[b]
        fixed = Counter(first[k] for k in first if first[k] != "correct" and last[k] == "correct")
        lost = Counter(last[k] for k in first if first[k] == "correct" and last[k] != "correct")
        require(
            dict(fixed) == result["resolved"] and dict(lost) == result["regressed"],
            "错项修复或退化总数不符",
        )

    for name, r in profiles.items():
        if r["device"] != "gpu" or not r["round"]:
            continue
        p = profiles[r["previous"]]
        inc = r["increment"]
        d = 100 * (r["field_f1"] - p["field_f1"])
        require(
            inc["parent"] == p["dataset"]
            and inc["previous_model"] == p["model"]
            and r["seed"] == p["seed"]
            and r["round"] == p["round"] + 1
            and (not p["round"] or p["strategy"] == r["strategy"])
            and r["training"]["images"] - p["training"]["images"] == inc["images"] == 20
            and sum(inc["error_images"].values()) == 20
            and sum(inc["confirmed_fields"].values()) == 100
            and equal(r["delta_f1_pp"], d)
            and equal(r["gain_pp_per_image"], d / 20)
            and equal(r["gain_pp_per_review_hour"], d * 3600 / inc["review_seconds"]),
            "轮次或样本成本不符",
        )
        verify_transitions(r["previous"], name, r)
    rows = by_key(table("groups"), "group")
    require(len(rows) == len(s["groups"]) == 7, "缺少策略小结")
    for name, g in s["groups"].items():
        models = [profiles[k] for k in g["names"]]
        require(
            len(models) == 3
            and sorted(r["seed"] for r in models) == list(SEEDS)
            and all(
                r["round"] == g["round"] and r["strategy"] == g["arm"] and r["device"] == "gpu"
                for r in models
            ),
            "分组重复或种子不符",
        )
        for k in (
            "field_f1",
            "map50",
            "text_accuracy",
            "coverage",
            "p95_ms",
            "p50_ms",
            "cer",
            "nrv_accuracy",
            "table_accuracy",
            "manual_text_f1",
            "manual_ocr_f1",
            "weights_bytes",
        ):
            require(
                equal(mean(r[k] for r in models), g[k]) and equal(rows[name][k], g[k]), "分组值有误"
            )
    draws = decode_draws((root / "bootstrap.csv.gz").read_bytes())
    paired = table("paired")
    require(len(paired) == len(s["paired"]) == 9, "配对不全")
    for n in (1, 2, 3):
        sample = {}
        by_seed = []
        for seed in SEEDS:
            (pair,) = [x for x in s["paired"] if x["round"] == n and x["seed"] == seed]
            (row,) = [x for x in paired if int(x["round"]) == n and int(x["seed"]) == seed]
            a, b = pair["a"], pair["b"]
            require(
                a == row["a"] == f"M-R{n}-s{seed}"
                and b == row["b"] == f"M-F{n}-s{seed}"
                and equal(
                    pair["delta_pp"], 100 * (profiles[b]["field_f1"] - profiles[a]["field_f1"])
                )
                and equal(row["delta_pp"], pair["delta_pp"]),
                "配对方向或差值错误",
            )
            verify_transitions(a, b, pair)
            by_seed.append(profiles[b]["field_f1"] - profiles[a]["field_f1"])
            sample[seed] = {"A": counts[a], "B": counts[b]}
        d, ci = interval(sample, draws)
        m = s["comparisons"]["R" + str(n)]
        verdict = "uncertain"
        if ci[0] > 0 and min(by_seed) > 0:
            verdict = "feedback"
        if ci[1] < 0 and max(by_seed) < 0:
            verdict = "random"
        require(
            equal(m["delta"], d)
            and m["interpretation"] == verdict
            and len(m["by_seed"]) == len(by_seed)
            and all(equal(x, y) for x, y in zip(m["by_seed"], by_seed))
            and all(equal(u, v) for u, v in zip(ci, m["interval"], strict=True))
            and m["scope"] == "locked"
            and m["draws"] == 5000
            and m["groups"] == 40,
            "配对重抽区间无法重建",
        )
    require(s["primary"] == s["comparisons"]["R3"], "更换了主要对照")
    return dict(
        seal=s["seal"],
        scope="locked",
        products=40,
        fields_per_profile=200,
        paired=9,
        profiles=25,
        measurements=1160,
        reproduction=True,
        history_replay=True,
        delta_pp=100 * s["primary"]["delta"],
        interval_pp=[100 * x for x in s["primary"]["interval"]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "evidence/m6"
    )
    print(json.dumps(audit(p.parse_args().root), ensure_ascii=False, indent=2))
