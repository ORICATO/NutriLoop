"""Audit all paired M8 controls. No score is computed from an incomplete block."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from statistics import mean

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.evaluate import evaluate_rows, validation_reference
from nutri.experiment.rounds import ARMS, SEEDS, freeze_json, previous_round, read
from nutri.studio.client import digest
from nutri.train.pair import read_card
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_budget import inspect_result, load_plan, root_for
from scripts.m8_groups import field_counts, paired_cases, paired_delta
from scripts.m8_validation import measure

MODES = ("original", "time", "exposure")


def costs(plan):
    budget = plan["budget_ms"]
    costs = []
    summary = {}
    z = plan["rounds"]
    require([r["round"] for r in z] == [1, 2, 3], "复核轮次不符")
    for r in z:
        for s in SEEDS:
            both = {}
            for a in ARMS:
                x = r["arms"][a + str(s)]
                require(
                    0 < x["spent_ms"] <= x["cap_ms"] == budget
                    and x["underfilled"] == (100 * x["spent_ms"] < 98 * budget)
                    and len(set(x["selected"]))
                    == len(x["selected"])
                    == sum(x["layers"].values())
                    and len(set(x["full"])) == len(x["full"]) == 20
                    and set(x["selected"]) <= set(x["full"]),
                    "限时清单、分层或复核预算有误",
                )
                both[a] = dict(
                    images=len(x["selected"]),
                    seconds=x["spent_ms"] / 1000,
                    boxes=x["boxes"],
                    layers=x["layers"],
                    underfilled=x["underfilled"],
                    stratum_distance=x["stratum_distance"],
                    unlimited_seconds=x["original_ms"] / 1000,
                )
            costs.append(
                dict(
                    round=r["round"],
                    seed=s,
                    **both,
                    signed_gap_s=round(both["B"]["seconds"] - both["A"]["seconds"], 3),
                )
            )
    for mode, field, prefix in [
        ("original", "full", "original_"),
        ("time", "selected", ""),
    ]:
        summary[mode] = {}
        for arm in ARMS:
            draws = [r["arms"][arm + str(s)] for r in z for s in SEEDS]
            layers = Counter()
            for d in draws:
                layers.update(d[prefix + "layers"])
            summary[mode][arm] = dict(
                references=sum(len(x[field]) for x in draws),
                distinct_products=len({u for x in draws for u in x[field]}),
                review_s=sum(
                    x["original_ms" if mode == "original" else "spent_ms"]
                    for x in draws
                )
                / 1000,
                boxes=sum(x[prefix + "boxes"] for x in draws),
                layers=dict(layers),
            )
    return dict(
        **summary,
        pairs=costs,
        cap_s=budget / 1000,
        underfilled=sum(v[a]["underfilled"] for v in costs for a in ARMS),
        max_abs_gap_s=max(abs(v["signed_gap_s"]) for v in costs),
    )


def contrasts(scores, counts, *, include_exposure=True):
    modes = MODES if include_exposure else MODES[:2]
    keys = {m + "-" + a + str(s) for m, a, s in product(modes, ARMS, SEEDS)}
    require(
        set(scores) == set(counts) == keys
        and len({r["validation"] for r in scores.values()}) == 1,
        "缺少完整的配对或验证版本不统一",
    )
    for key, record in scores.items():
        require(
            key == record["mode"] + "-" + record["arm"] + str(record["seed"]),
            "种子或组别身份不符",
        )
        for parser, item in (("baseline", "field_f1"), ("full", "full_f1")):
            data = counts[key][parser]
            tp = sum(x["tp"] for x in data)
            fn = sum(x["fn"] for x in data)
            fp = sum(x["fp"] for x in data)
            require(
                len(data) == 30
                and tp + fn == 150
                and abs(2 * tp / (2 * tp + fp + fn) - record[item]) < 1e-10,
                "逐图贡献与总分不一致",
            )

    def paired(left, right):
        a = [left + str(s) for s in SEEDS]
        b = [right + str(s) for s in SEEDS]
        return {
            **{
                mode: paired_delta(
                    [counts[k][mode] for k in a], [counts[k][mode] for k in b]
                )
                for mode in ("baseline", "full")
            },
            **{
                k + "_pp": [
                    100 * (scores[y][k] - scores[x][k])
                    for x, y in zip(a, b, strict=True)
                ]
                for k in ("map50", "text_accuracy")
            },
        }

    result = {m + "_B_minus_A": paired(m + "-A", m + "-B") for m in modes}
    result.update(
        {
            m + "_minus_original_" + a: paired("original-" + a, m + "-" + a)
            for m in modes[1:]
            for a in ARMS
        }
    )
    return result


def model_record(plan, refs, mode, arm, seed, previous):
    key = arm + str(seed)
    if mode == "original":
        entry = previous["arms"][str(seed)][arm]
        card = read_card(entry["model"])
        folder = HOME / "runs/m3" / card["binding"] / "validation"
        received = read(folder / "metrics.json")
        training = HOME
        require(
            sha(folder / "metrics.json") == entry["metrics_sha256"]
            and card["dataset"] == plan["jobs"]["exposure-" + key]["full_dataset"],
            "原始验证数据版本不一致",
        )
    else:
        job = plan["jobs"][mode + "-" + key]
        card, received, folder = inspect_result(plan, job)
        training = root_for(plan, job)
    snap = verify_snapshot(training / "data/versions" / card["dataset"])
    expected = plan["jobs"][("time" if mode == "time" else "exposure") + "-" + key]
    require(
        snap["ids"] == expected["ids"]
        and snap["training_eligible"]
        and snap["scope"] == "training"
        and card["seed"] == seed
        and card["strategy"] == arm
        and card["initial"] == plan["initial"]
        and card["source"] == plan["source"]
        and received["version"] == plan["validation"]
        and received["scope"] == "validation"
        and received["model"] == card["id"]
        and received["dataset"] == card["dataset"]
        and received["images"] == 30
        and sha(folder / "predictions.json") == received["outputs_sha256"],
        "验证模型或样本范围改变",
    )
    pred = read(folder / "predictions.json")
    replay = evaluate_rows(pred, refs)
    require(
        all(
            replay[k] == received[k]
            for k in ("e2e", "map50", "text", "tables_exact", "errors")
        ),
        "无法从原始验证预测重算指标",
    )
    cases = paired_cases(pred, refs)
    by_parser = {m: measure(list(x.values())) for m, x in cases.items()}
    counts = {m: field_counts(x) for m, x in cases.items()}
    extras = {}
    for name, column in [("det", "images"), ("rec", "readable_texts")]:
        r = card["weights"][name]
        step = card["recipe"][name]["baseline_steps"]
        require(
            r["profile"]["steps"] == step
            and r["profile"]["changed_parameters"] > 0
            and sha(folder.parent / name / "curve.json") == r["trace_sha256"],
            "训练步数或曲线摘要不符",
        )
        extras[name] = dict(
            steps=step,
            weight_sha256=r["sha256"],
            trace_sha256=r["trace_sha256"],
            samples_per_unit=step
            * card["recipe"][name]["batch"]
            / snap["stats"][column],
            changed_parameters=r["profile"]["changed_parameters"],
        )
    return dict(
        mode=mode,
        arm=arm,
        seed=seed,
        dataset=card["dataset"],
        source_commit=card["source"]["commit"],
        config_hash=digest(card["recipe"]),
        binding=card["binding"],
        model=card["id"],
        validation=received["version"],
        images=snap["stats"]["images"],
        texts=snap["stats"]["readable_texts"],
        boxes=snap["stats"]["boxes"],
        map50=replay["map50"],
        text_accuracy=replay["text"]["accuracy"],
        field_f1=by_parser["baseline"]["field_f1"],
        full_f1=by_parser["full"]["field_f1"],
        numbers={
            m: {
                k: r[k]
                for k in (
                    "tp",
                    "fp",
                    "fn",
                    "coverage",
                    "nrv_accuracy",
                    "tables_exact",
                    "decimal",
                    "serious",
                    "errors",
                    "amount_mispaired",
                    "nrv_mispaired",
                )
            }
            for m, r in by_parser.items()
        },
        components=extras,
        bytes=received["weights_bytes"],
        p95_ms=received["latency"]["elapsed_ms"]["p95_ms"],
        predictions_sha256=received["outputs_sha256"],
        metrics_sha256=sha(folder / "metrics.json"),
    ), counts


def calculate(include_exposure=True):
    plan = load_plan()
    modes = MODES if include_exposure else MODES[:2]
    # Fail closed before producing any combined conclusions.
    for j in plan["jobs"].values():
        if j["mode"] in modes:
            require(
                (root_for(plan, j) / "validated.json").is_file(), "补充训练尚未全部验证"
            )
    _, refs, version = validation_reference(HOME)
    require(version == plan["validation"], "开发验证版本不符")
    previous = previous_round(3)
    scores, counts = {}, {}
    sums = {}
    for m, a, s in product(modes, ARMS, SEEDS):
        key = m + "-" + a + str(s)
        scores[key], counts[key] = model_record(plan, refs, m, a, s, previous)
        print(
            key,
            scores[key]["images"],
            round(scores[key]["field_f1"], 5),
            round(scores[key]["full_f1"], 5),
            flush=True,
        )
    for m, a in product(modes, ARMS):
        values = [scores[m + "-" + a + str(s)] for s in SEEDS]
        sums[m + "-" + a] = {
            field: mean(x[field] for x in values)
            for field in (
                "images",
                "map50",
                "text_accuracy",
                "field_f1",
                "full_f1",
                "p95_ms",
                "bytes",
            )
        }
    differences = contrasts(scores, counts, include_exposure=include_exposure)
    result = dict(
        scope=plan["scope"],
        plan=plan["signature"],
        protocol_sha256=plan["spec_sha256"],
        training_program=plan["source"],
        base=plan["anchor"],
        seeds=list(SEEDS),
        primary="time_B_minus_A.baseline",
        cost=costs(plan),
        records=scores,
        averages=sums,
        differences=differences,
        no_test_inference=True,
        no_release_decision=True,
        scorer={
            f: sha(ROOT / f)
            for f in (
                "scripts/m8_groups.py",
                "scripts/m8_budget.py",
                "scripts/m8_controls_report.py",
            )
        },
    )
    freeze_json(
        HOME / "audit/m8" / ("controls.json" if include_exposure else "time-only.json"),
        result,
    )
    for name, x in differences.items():
        print(name, {k: round(x[k]["mean_pp"], 3) for k in ("baseline", "full")})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--time-only", action="store_true")
    calculate(not p.parse_args().time_only)
