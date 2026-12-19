"""D10: fixed-size, existing-pool exploration and coverage control.

Only M4 selection metadata enters allocations(). Gold text, time and validation
scores are read strictly downstream. There is no upload or deployment endpoint.
"""

from __future__ import annotations

import argparse
import fcntl
import os
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.evaluate import evaluate_rows, validation_reference
from nutri.experiment.review import all_reviewed
from nutri.experiment.rounds import (
    SEEDS,
    directory,
    freeze_json,
    previous_round,
    read,
    selection,
)
from nutri.experiment.select import ticket
from nutri.service.evolve import execute, isolated_project, validation_only
from nutri.studio.client import digest
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_budget import (
    inspect_result,
    isolated_snapshot,
    load_plan,
    root_for,
    signed,
)
from scripts.m8_controls_report import model_record
from scripts.m8_groups import field_counts, paired_cases, paired_delta
from scripts.m8_validation import measure

PROTOCOL = ROOT / "docs/M8-随机探索与覆盖对照方案.md"
DESIGN = HOME / "m8/private/exploration-v1.json"
KEYS = tuple(map(str, SEEDS))


def quota(target, available, n, seed):
    require(
        sum(target.values()) == 20
        and set(target) == set(available)
        and all(type(q) is int and 0 <= q <= 20 for q in target.values())
        and all(type(v) is int and 0 <= v <= target[k] for k, v in available.items())
        and sum(available.values()) >= 4,
        "没有四个分层补位名额",
    )
    layers = sorted(target)
    opts = (
        ranges
        for ranges in product(*(range(min(available[k], 4) + 1) for k in layers))
        if sum(ranges) == 4
    )

    def cost(seq):
        return sum(
            (5 * count - target[k]) ** 2 for k, count in zip(layers, seq, strict=True)
        ), ticket("m8-mix-quota", n, seed, seq)

    return dict(zip(layers, min(opts, key=cost), strict=True))


def choose_coverage(available, lengths, retained, n, k):
    """Optimize one stratum. Maximise distinct goods, then minimize changes to C."""
    base = set().union(*retained)
    alternatives = []
    for items, count in zip(available, lengths, strict=True):
        initial = set(items[:count])
        alternatives.append(
            [
                (tuple(row), frozenset(row), len(initial.difference(row)))
                for row in combinations(items, count)
            ]
        )
    optimum = None
    for combo in product(*alternatives):
        coverage = len(base.union(*(a[1] for a in combo)))
        modifications = sum(a[2] for a in combo)
        primary = (-coverage, modifications)
        if optimum and primary > optimum[0]:
            continue
        options = tuple(a[0] for a in combo)
        candidate = (primary, ticket("m8-pool-diversity", n, k, options), options)
        if not optimum or candidate < optimum:
            optimum = candidate
    return optimum[2]


def allocations(draws, n):
    require(set(draws) == set(KEYS) and n in (1, 2, 3), "必须保留三个原始种子")
    target = draws[KEYS[0]]["B"]["quotas"]
    layer = {}
    fixed, choices, num = {}, {}, {}
    for seed in KEYS:
        d = draws[seed]
        for arm in ("A", "B"):
            r = d[arm]
            require(
                len(r["selected"]) == len(set(r["selected"])) == 20
                and r["quotas"] == target
                and set(r["selected"]) == set(r["reasons"]),
                "原始分层名单有变动",
            )
            for u in r["selected"]:
                k = r["reasons"][u]["layer"]
                require(layer.setdefault(u, k) == k, "商品跨层")
            require(
                Counter(layer[u] for u in r["selected"]) == Counter(target),
                "原始层配额变化",
            )
        total = set(d["B"]["selected"])
        choices[seed] = {
            k: [u for u in d["A"]["selected"] if u not in total and layer[u] == k]
            for k in target
        }
        num[seed] = quota(
            target, {k: len(v) for k, v in choices[seed].items()}, n, seed
        )
        fixed[seed] = {
            k: [u for u in d["B"]["selected"] if layer[u] == k][
                : target[k] - num[seed][k]
            ]
            for k in target
        }
    combined = {s: dict(C=[], D=[], quota=num[s]) for s in KEYS}
    for k in sorted(target):
        best = choose_coverage(
            [choices[s][k] for s in KEYS],
            [num[s][k] for s in KEYS],
            [fixed[s][k] for s in KEYS],
            n,
            k,
        )
        for s, group in zip(KEYS, best, strict=True):
            combined[s]["C"] += fixed[s][k] + choices[s][k][: num[s][k]]
            combined[s]["D"] += fixed[s][k] + list(group)
    for s in KEYS:
        for a in ("C", "D"):
            r = combined[s][a]
            require(
                len(r) == len(set(r)) == 20
                and len(set(r).intersection(draws[s]["B"]["selected"])) == 16
                and Counter(layer[u] for u in r) == Counter(target),
                "补位改变了层配额或替换数",
            )
            r.sort()
        for a in ("A", "B"):
            combined[s][a] = sorted(draws[s][a]["selected"])
    coverage = {a: len({u for r in combined.values() for u in r[a]}) for a in "ABCD"}
    require(coverage["D"] >= coverage["C"], "覆盖率优化异常")
    return dict(round=n, draws=combined, coverage=coverage)


def policy():
    anchor = load_plan()
    require(set(anchor["seeds"]) == set(SEEDS), "原始控制变量不一致")
    rounds = []
    # Compute ALL lists before reading any per-image costs or human labels.
    for n in (1, 2, 3):
        ledger = selection(n)
        require(
            ledger["signature"] == anchor["rounds"][n - 1]["allocation"],
            "原始抽样版本不同",
        )
        rounds.append(allocations(ledger["draws"], n))
    for r in rounds:
        reviews = read(directory(r["round"]) / "approved.json")
        require(
            signed(reviews)
            and reviews["signature"] == anchor["rounds"][r["round"] - 1]["review"],
            "复核工时记录变化",
        )
        r["review_ms"] = {
            k: {a: sum(reviews["active_ms"][u] for u in x[a]) for a in "ABCD"}
            for k, x in r["draws"].items()
        }
    cold = verify_snapshot(HOME / "data/versions" / anchor["anchor"])["ids"]
    approved = all_reviewed(3)
    jobs = {}
    for a, s in product("CD", KEYS):
        ids = sorted([*cold, *(u for r in rounds for u in r["draws"][s][a])])
        require(
            len(set(ids)) == len(ids) == 90 and set(ids) <= set(approved),
            "非原批准商品或商品重复",
        )
        count = sum(
            x.kind != "table" and x.readability == "readable"
            for u in ids
            for x in approved[u].regions
        )
        src = anchor["jobs"]["time-A" + s]
        require(src["recipe"] == anchor["jobs"]["time-B" + s]["recipe"], "配方不同")
        shared = bool(a == "D" and jobs["C" + s]["ids"] == ids)
        jobs[a + s] = dict(
            ids=ids,
            stats=dict(images=90, readable_texts=count),
            recipe=src["recipe"],
            seed=int(s),
            mode="exploration",
            arm=a,
            parent=anchor["anchor"],
            reuse="C" + s if shared else None,
        )
    info = dict(
        {
            k: anchor[k]
            for k in (
                "source",
                "split",
                "validation",
                "dictionary",
                "initial",
                "seeds",
                "anchor",
            )
        },
        scope="retrospective_validation_only",
        input=anchor["signature"],
        rounds=rounds,
        jobs=jobs,
        code=sha(ROOT / "scripts/m8_exploration.py"),
        protocol=sha(PROTOCOL),
    )
    data = dict(info, signature=digest(info))
    freeze_json(DESIGN, data)
    return data


def checked():
    obj = read(DESIGN)
    fixed = load_plan()
    require(
        signed(obj)
        and obj["input"] == fixed["signature"]
        and obj["protocol"] == sha(PROTOCOL)
        and obj["code"] == sha(ROOT / "scripts/m8_exploration.py"),
        "补位方案或程序摘要已变化",
    )
    return obj


def train(arm, seed):
    plan = checked()
    require(arm in ("C", "D") and seed in SEEDS, "未知任务")
    key = arm + str(seed)
    job = plan["jobs"][key]
    if job["reuse"]:
        old = plan["jobs"][job["reuse"]]
        require(
            old["ids"] == job["ids"] and old["recipe"] == job["recipe"],
            "复用条件不成立",
        )
        card, _, _ = inspect_result(plan, old)
        print(key, "identical training data and configuration", card["id"][:12])
        return
    work = root_for(plan, job)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (work / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        isolated_project(work, HOME, plan["source"])
        if not (work / "contract.json").is_file():
            with TemporaryDirectory(dir=work) as tmp:
                snap = isolated_snapshot(Path(tmp), job)
                target = work / "data/versions" / snap["version"]
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    (Path(tmp) / "data/versions" / snap["version"]).rename(target)
                require(verify_snapshot(target) == snap, "训练快照不完整")
            identity = dict(
                dataset=snap["version"],
                seed=seed,
                split=plan["split"],
                mode="m8_control",
                source=plan["source"],
                recipe=job["recipe"],
                initial=plan["initial"],
                dictionary=plan["dictionary"],
                parent_dataset=job["parent"],
                selection=plan["signature"],
                isolated=True,
                job=work.name,
                round=3,
                strategy=arm,
                study=job["mode"],
            )
            freeze_json(
                work / "contract.json", dict(identity=identity, budget=job["stats"])
            )
        identity = read(work / "contract.json")["identity"]
        manifest = verify_snapshot(work / "data/versions" / identity["dataset"])
        require(
            manifest["ids"] == job["ids"]
            and identity["recipe"] == job["recipe"]
            and identity["selection"] == plan["signature"]
            and identity["source"] == plan["source"]
            and identity["strategy"] == arm
            and identity["seed"] == seed,
            "子程序的训练对照变量改变",
        )
        print(key, manifest["version"][:12], job["stats"], flush=True)
        if not (work / "trained.json").exists():
            execute(work, "train")
        require(
            read(work / "trained.json")["binding"] == digest(identity), "训练回执不符"
        )
        if not (work / "validated.json").exists():
            validation_only(work, HOME, plan["split"])
            execute(work, "validate")
        model, receipt, _ = inspect_result(plan, job)
        print("verified", key, model["id"][:12], receipt["e2e"]["f1"], flush=True)


def report():
    design = checked()
    control = load_plan()
    _, refs, ver = validation_reference(HOME)
    prior = previous_round(3)
    require(ver == design["validation"], "验证集与原实验不同")
    records = {}
    counts = {}
    for a, s in product("ABCD", KEYS):
        k = a + s
        if a in "AB":
            r, values = model_record(control, refs, "original", a, int(s), prior)
            rec = {
                name: r[name]
                for name in (
                    "dataset",
                    "source_commit",
                    "model",
                    "field_f1",
                    "full_f1",
                    "map50",
                    "text_accuracy",
                    "config_hash",
                    "metrics_sha256",
                    "predictions_sha256",
                )
            }
        else:
            intended = design["jobs"][k]
            actual = design["jobs"][intended["reuse"] or k]
            require(
                actual["ids"] == intended["ids"]
                and intended["recipe"] == actual["recipe"],
                "商品清单不一致",
            )
            card, m, path = inspect_result(design, actual)
            require(
                verify_snapshot(
                    root_for(design, actual) / "data/versions" / card["dataset"]
                )["ids"]
                == actual["ids"],
                "训练图集合不同",
            )
            raw = read(path / "predictions.json")
            audited = evaluate_rows(raw, refs)
            require(
                all(
                    audited[field] == m[field]
                    for field in ("e2e", "map50", "text", "tables_exact")
                ),
                "验证贡献不能重算",
            )
            cases = paired_cases(raw, refs)
            values = {name: field_counts(items) for name, items in cases.items()}
            rec = dict(
                model=card["id"],
                dataset=card["dataset"],
                source_commit=card["source"]["commit"],
                config_hash=digest(card["recipe"]),
                metrics_sha256=sha(path / "metrics.json"),
                predictions_sha256=m["outputs_sha256"],
                reused_from=intended["reuse"],
                field_f1=m["e2e"]["f1"],
                full_f1=measure(list(cases["full"].values()))["field_f1"],
                map50=m["map50"],
                text_accuracy=m["text"]["accuracy"],
            )
        records[k] = dict(
            rec, review_s=sum(r["review_ms"][s][a] for r in design["rounds"]) / 1000
        )
        counts[k] = values
    for s in KEYS:
        require(
            len({records[a + s]["config_hash"] for a in "ABCD"}) == 1
            and len({records[a + s]["source_commit"] for a in "ABCD"}) == 1,
            "配方或程序未保持一致",
        )
    result = {}
    for x, y in ("CB", "DC", "DB", "CA", "DA"):
        result[x + "_minus_" + y] = {
            m: paired_delta(
                [counts[y + s][m] for s in KEYS], [counts[x + s][m] for s in KEYS]
            )
            for m in ("baseline", "full")
        }
    out = dict(
        scope=design["scope"],
        plan=design["signature"],
        protocol=design["protocol"],
        validation=ver,
        source="archived_ai_feedback",
        sizes=[r["coverage"] for r in design["rounds"]],
        records=records,
        actual_new_pairs=sum(not j["reuse"] for j in design["jobs"].values()),
        deltas=result,
        strata_preserved=True,
        per_draw=20,
        exploration=4,
        no_test_inference=True,
        no_release_decision=True,
    )
    freeze_json(HOME / "audit/m8/exploration.json", out)
    print(
        out["sizes"], {k: round(v["baseline"]["mean_pp"], 3) for k, v in result.items()}
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["plan", "run", "report"])
    p.add_argument("arm", choices=("C", "D"), nargs="?")
    p.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    args = p.parse_args()
    if args.command == "plan":
        x = policy()
        print(
            x["signature"],
            [r["coverage"] for r in x["rounds"]],
            {k: j["reuse"] for k, j in x["jobs"].items()},
        )
    elif args.command == "run":
        train(args.arm, args.seed)
    else:
        report()
