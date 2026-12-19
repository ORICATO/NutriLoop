"""Retrospective study of review time and training exposure on the approved M4 pool.

The draws, R0 starting weights and training code are verified before any work.
A worker receives one training snapshot and no evaluation material. Only the
30-product validation partition is copied after both checkpoints are complete.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product

from nutri.data.freeze import verify_training_selection
from nutri.data.intake import media_path
from nutri.data.snapshot import _write, verify_snapshot
from nutri.experiment.review import all_reviewed
from nutri.experiment.rounds import (
    ARMS,
    SEEDS,
    directory,
    freeze_json,
    previous_round,
    read,
    selection,
)
from nutri.experiment.select import ticket
from nutri.experiment.train import frozen_start
from nutri.service.evolve import execute, isolated_project, validation_only
from nutri.studio.client import digest
from nutri.train.pair import read_card
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require

LIMIT = 150000
SCENARIOS = ("time", "exposure")
BASE = HOME / "m8/private/controls-v1"
SPEC = ROOT / "docs/M8-复核工时与曝光对照方案.md"


def matched(draw, costs, n, seed, *, limit=LIMIT):
    """Pick a prefix in each stratum without ever consulting error labels or results."""
    ids = draw["selected"]
    layers = draw["quotas"]
    require(
        0 < len(ids) <= 20
        and len(set(ids)) == len(ids)
        and set(ids) == set(draw["reasons"])
        and type(limit) is int
        and limit > 0
        and 1 <= len(layers) <= 8
        and all(type(x) is int and x >= 0 for x in layers.values())
        and sum(layers.values()) == len(ids)
        and all(type(costs.get(u)) is int and costs[u] > 0 for u in ids),
        "原工时、名单或分层配额无效",
    )
    assignment = {u: draw["reasons"][u]["layer"] for u in ids}
    require(Counter(assignment.values()) == Counter(layers), "分层与冻结名单不一致")
    groups = sorted(layers)
    order = {
        k: sorted(
            [u for u in ids if assignment[u] == k],
            key=lambda uid: ticket("m8-cost-1", n, seed, k, uid),
        )
        for k in groups
    }
    best = None
    for sizes in product(*(range(layers[k] + 1) for k in groups)):
        chosen = [
            u for k, count in zip(groups, sizes, strict=True) for u in order[k][:count]
        ]
        spent = sum(costs[u] for u in chosen)
        if not 0 < spent <= limit:
            continue
        total = len(chosen)
        # Total variation of the stratum proportions. Fractions make ties deterministic.
        deviation = Fraction(
            sum(
                abs(count * len(ids) - layers[k] * total)
                for k, count in zip(groups, sizes, strict=True)
            ),
            2 * total * len(ids),
        )
        short = spent * 100 < 98 * limit
        metric = (
            short,
            (-spent if short else deviation),
            (deviation if short else -spent),
            ticket("m8-tie-1", n, seed, chosen),
        )
        if best is None or metric < best[0]:
            best = (
                metric,
                dict(
                    selected=sorted(chosen),
                    spent_ms=spent,
                    cap_ms=limit,
                    underfilled=short,
                    layers=dict(zip(groups, sizes, strict=True)),
                    stratum_distance=float(deviation),
                ),
            )
    require(best is not None, "没有可完成的整张图")
    return best[1]


def membership(cold, blocks, keep):
    require(
        len(cold) == len(set(cold)) == 30
        and len(blocks) == len(keep) == 3
        and len(set(cold).union(*blocks)) == 90,
        "原名单跨轮重复或不完整",
    )
    for parent, limited in zip(blocks, keep, strict=True):
        require(
            len(set(parent)) == len(parent) == 20
            and 0 < len(set(limited)) == len(limited)
            and set(limited) <= set(parent),
            "入选商品越界、为空或重复",
        )
    return sorted(set(cold).union(*keep))


def recipe_for(base, anchor, stats, seed, mode):
    require(
        mode in SCENARIOS
        and seed in SEEDS
        and anchor["images"] == 30
        and 30 < stats["images"] <= 90
        and stats["readable_texts"] >= anchor["readable_texts"] > 0
        and (base["det"]["baseline_steps"], base["rec"]["baseline_steps"])
        == (540, 120),
        "预算配方或样本量错误",
    )
    recipe = dict(deepcopy(base), seed=seed, mode="evolution")
    if mode == "exposure":
        require(stats["images"] == 90, "曝光量对照必须复用固定 90 款")
        for task, field in [("det", "images"), ("rec", "readable_texts")]:
            item = recipe[task]
            d = anchor[field]
            item["baseline_steps"] = (
                2 * item["baseline_steps"] * stats[field] + d
            ) // (2 * d)
    return recipe


def signed(obj):
    return obj["signature"] == digest(
        {k: v for k, v in obj.items() if k != "signature"}
    )


def plan():
    code = [
        "scripts/m8_budget.py",
        "scripts/m5_worker.py",
        "nutri/service/evolve.py",
        "nutri/train/pair.py",
        "nutri/experiment/evaluate.py",
        "nutri/service/inference.py",
        "nutri/fields/refine.py",
        "nutri/fields/layout.py",
        "scripts/m8_validation.py",
    ]
    require(
        (directory(1).parent / "runtime.json").is_file(), "找不到已封存的 M4 训练程序"
    )
    config, base, _, _ = frozen_start()
    anchor = verify_snapshot(
        HOME / "data/versions" / read(HOME / "audit/m3/prefill.json")["dataset"]
    )
    reviewed = all_reviewed(3)
    original = previous_round(3)
    require(
        set(anchor["ids"])
        == {u for u, r in reviewed.items() if r.sample.usage == "cold"}
        and len(reviewed) == 142
        and all(
            r.sample.usage in ("cold", "pool") and r.sample.source_id == "off-aws"
            for r in reviewed.values()
        ),
        "须沿用已独立复核的 30+112 个原商品",
    )
    rounds = []
    for n in (1, 2, 3):
        frozen = selection(n)
        proof = read(directory(n) / "approved.json")
        require(
            signed(proof)
            and frozen["source"] == "ai_review"
            and proof["allocation"] == frozen["signature"]
            and set(proof["active_ms"]) == set(frozen["union"]),
            "复核记录与原冻结名单不符",
        )
        info = {}
        for seed in SEEDS:
            for arm in ARMS:
                d = frozen["draws"][str(seed)][arm]
                costs = proof["active_ms"]
                subset = matched(d, costs, n, seed)
                info[arm + str(seed)] = dict(
                    **subset,
                    full=sorted(d["selected"]),
                    original_ms=sum(costs[u] for u in d["selected"]),
                    original_layers=d["quotas"],
                    original_boxes=sum(len(reviewed[u].regions) for u in d["selected"]),
                    boxes=sum(len(reviewed[u].regions) for u in subset["selected"]),
                )
        rounds.append(
            dict(
                round=n,
                arms=info,
                allocation=frozen["signature"],
                review=proof["signature"],
            )
        )
    jobs = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = arm + str(seed)
            source = original["arms"][str(seed)][arm]
            before = verify_snapshot(HOME / "data/versions" / source["dataset"])
            blocks = [r["arms"][key]["full"] for r in rounds]
            restricted = [r["arms"][key]["selected"] for r in rounds]
            require(
                before["ids"] == membership(anchor["ids"], blocks, blocks)
                and before["training_eligible"],
                "原 90 款数据版本不符",
            )
            for mode in SCENARIOS:
                ids = membership(
                    anchor["ids"], blocks, restricted if mode == "time" else blocks
                )
                texts = sum(
                    r.kind != "table" and r.readability == "readable"
                    for u in ids
                    for r in reviewed[u].regions
                )
                stats = dict(images=len(ids), readable_texts=texts)
                recipe = recipe_for(config, anchor["stats"], stats, seed, mode)
                jobs[mode + "-" + key] = dict(
                    ids=ids,
                    stats=stats,
                    recipe=recipe,
                    seed=seed,
                    arm=arm,
                    mode=mode,
                    parent=anchor["version"] if mode == "time" else before["parent"],
                    full_dataset=before["version"],
                    control_model=source["model"],
                )
    body = dict(
        schema=1,
        budget_ms=LIMIT,
        seeds=list(SEEDS),
        scope="retrospective_validation_only",
        source=base["source"],
        split=base["split"],
        dictionary=base["dictionary"],
        initial=base["initial"],
        anchor=anchor["version"],
        validation=config["validation"]["version"],
        spec_sha256=sha(SPEC),
        code={f: sha(ROOT / f) for f in code},
        rounds=rounds,
        jobs=jobs,
    )
    result = dict(body, signature=digest(body))
    freeze_json(BASE / "plan.json", result)
    return result


def load_plan():
    data = read(BASE / "plan.json")
    require(
        signed(data)
        and data["scope"] == "retrospective_validation_only"
        and data["budget_ms"] == LIMIT
        and sha(SPEC) == data["spec_sha256"]
        and all(sha(ROOT / f) == h for f, h in data["code"].items())
        and set(data["jobs"])
        == {m + "-" + a + str(s) for m, a, s in product(SCENARIOS, ARMS, SEEDS)},
        "补充对照计划或程序变化",
    )
    return data


def validate_job(data, mode, arm, seed):
    require(mode in SCENARIOS and arm in ARMS and seed in SEEDS, "实验槽位不符")
    key = arm + str(seed)
    job = data["jobs"][mode + "-" + key]
    require((job["mode"], job["arm"], job["seed"]) == (mode, arm, seed), "实验条件不同")
    anchor = verify_snapshot(HOME / "data/versions" / data["anchor"])
    blocks = [r["arms"][key]["full"] for r in data["rounds"]]
    keep = [r["arms"][key]["selected"] for r in data["rounds"]]
    for n, r in enumerate(data["rounds"], 1):
        current = selection(n)
        approval = read(directory(n) / "approved.json")
        d = current["draws"][str(seed)][arm]
        clipped = matched(d, approval["active_ms"], n, seed)
        require(
            signed(approval)
            and (r["allocation"], r["review"])
            == (current["signature"], approval["signature"])
            and sorted(d["selected"]) == blocks[n - 1]
            and clipped["selected"] == keep[n - 1]
            and all(r["arms"][key][k] == v for k, v in clipped.items()),
            "不能用新的工时或结果替换名单",
        )
    require(
        membership(anchor["ids"], blocks, keep if mode == "time" else blocks)
        == job["ids"],
        "训练清单改变",
    )
    old = read_card(job["control_model"])
    require(
        old["strategy"] == arm
        and old["round"] == 3
        and old["seed"] == seed
        and old["dataset"] == job["full_dataset"]
        and old["source"] == data["source"]
        and old["initial"] == data["initial"]
        and old["dictionary"] == data["dictionary"]
        and old["split"] == data["split"]
        and old["recipe"]
        == recipe_for(old["recipe"], anchor["stats"], job["stats"], seed, "time")
        and recipe_for(old["recipe"], anchor["stats"], job["stats"], seed, mode)
        == job["recipe"],
        "隔离实验改变了预训练起点或配方",
    )
    return job


def root_for(data, job):
    return (
        BASE
        / "jobs"
        / digest([data["signature"], job["mode"], job["arm"], job["seed"]])
    )


def isolated_snapshot(work, job):
    """Rebuild from verified approvals. Reuse exact M4 version for the exposure contrast."""
    records = all_reviewed(3)
    chosen = [records[u] for u in job["ids"]]
    require(
        all(
            r.sample.usage in {"cold", "pool"} and r.sample.source_id == "off-aws"
            for r in chosen
        ),
        "补充实验不允许其他数据来源",
    )
    verify_training_selection(HOME, chosen, job["parent"])
    for record in chosen:
        # The crop writer only reads this immutable media copy. Only selected products are present.
        path = media_path(work, record.sample)
        path.parent.mkdir(exist_ok=True, parents=True)
        source = media_path(HOME, record.sample)
        if not path.exists():
            shutil.copyfile(source, path)
        require(
            not path.is_symlink() and sha(path) == record.sample.sanitized_sha256,
            "训练副本变化",
        )
    version = _write(job["parent"], chosen, home=work, training=True).version
    snap = verify_snapshot(work / "data/versions" / version)
    require(
        snap["training_eligible"]
        and snap["scope"] == "training"
        and snap["ids"] == job["ids"]
        and all(snap["stats"][k] == v for k, v in job["stats"].items())
        and (job["mode"] != "exposure" or version == job["full_dataset"]),
        "训练快照越界，或曝光组没有复用原版本",
    )
    return snap


def inspect_result(data, job):
    work = root_for(data, job)
    contract = read(work / "contract.json")
    c = contract["identity"]
    train = read(work / "trained.json")
    card = read_card(train["model"], work)
    require(
        all(card[k] == v for k, v in c.items())
        and train["binding"] == card["binding"] == digest(c)
        and card["dataset"] == train["dataset"]
        and card["selection"] == data["signature"]
        and card["recipe"] == job["recipe"]
        and card["mode"] == "m8_control"
        and card["isolated"] is True
        and card["source"] == data["source"]
        and card["job"] == work.name
        and card["strategy"] == job["arm"]
        and card["study"] == job["mode"]
        and card["initial"] == data["initial"]
        and card["dictionary"] == data["dictionary"],
        "训练三元组不符",
    )
    for kind in ("det", "rec"):
        meta = card["weights"][kind]["profile"]
        require(
            meta["steps"] == job["recipe"][kind]["baseline_steps"]
            and meta["changed_parameters"] > 0
            and meta["device"] == "gpu:0",
            "权重未更新或训练步数不正确",
        )
    checked = read(work / "validated.json")
    folder = work / "runs/m3" / card["binding"] / "validation"
    receipt = read(folder / "metrics.json")
    require(
        sha(folder / "metrics.json") == checked["metrics"]
        and sha(folder / "predictions.json")
        == checked["predictions"]
        == receipt["outputs_sha256"]
        and checked["model"] == card["id"] == receipt["model"]
        and checked["version"] == data["validation"] == receipt["version"]
        and receipt["dataset"] == card["dataset"]
        and receipt["scope"] == "validation"
        and receipt["images"] == 30
        and receipt["device"] == "gpu:0",
        "缺少验证依据",
    )
    return card, receipt, folder


def run(mode, arm, seed, *, prepare_only=False):
    data = load_plan()
    job = validate_job(data, mode, arm, seed)
    work = root_for(data, job)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (work / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(mode, arm, seed, work.name[:10], job["stats"], flush=True)
        isolated_project(work, HOME, data["source"])
        snapshot = isolated_snapshot(work, job)
        identity = dict(
            dataset=snapshot["version"],
            seed=seed,
            split=data["split"],
            mode="m8_control",
            source=data["source"],
            recipe=job["recipe"],
            initial=data["initial"],
            dictionary=data["dictionary"],
            parent_dataset=job["parent"],
            selection=data["signature"],
            isolated=True,
            job=work.name,
            round=3,
            strategy=arm,
            study=mode,
        )
        freeze_json(
            work / "contract.json", dict(identity=identity, budget=job["stats"])
        )
        print(
            "snapshot",
            snapshot["version"][:12],
            "steps",
            *[job["recipe"][k]["baseline_steps"] for k in ("det", "rec")],
            flush=True,
        )
        if prepare_only:
            return
        if not (work / "trained.json").exists():
            require(not (work / "data/validation").exists(), "训练阶段不能访问验证材料")
            execute(work, "train")
        training = read(work / "trained.json")
        require(training["binding"] == digest(identity), "训练与验证三元组不一致")
        if not (work / "validated.json").exists():
            validation_only(work, HOME, data["split"])
            execute(work, "validate")
        card, receipt, _ = inspect_result(data, job)
        print("verified", card["id"][:12], receipt["e2e"]["f1"], flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "prepare", "run", "status"])
    parser.add_argument("mode", choices=SCENARIOS, nargs="?")
    parser.add_argument("arm", choices=ARMS, nargs="?")
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    args = parser.parse_args()
    if args.action == "plan":
        obj = plan()
        print("plan", obj["signature"])
        for r in obj["rounds"]:
            print(
                "R",
                r["round"],
                [
                    (k, len(t["selected"]), t["spent_ms"], t["underfilled"])
                    for k, t in r["arms"].items()
                ],
            )
    elif args.action == "status":
        obj = load_plan()
        for key, job in obj["jobs"].items():
            root = root_for(obj, job)
            state = next(
                (
                    name
                    for name in ("validated", "trained", "contract")
                    if (root / (name + ".json")).exists()
                ),
                "waiting",
            )
            print(key, state, job["stats"]["images"])
    else:
        run(args.mode, args.arm, args.seed, prepare_only=args.action == "prepare")


if __name__ == "__main__":
    main()
