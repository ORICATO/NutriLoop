"""Immutable M9 study manifest. No test-set input, deployment or threshold selection."""

from __future__ import annotations

from dataclasses import asdict

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.matched import ARMS, SEEDS, Candidate, recipe_for, split_batch
from nutri.experiment.review import all_reviewed
from nutri.experiment.rounds import candidates, cohort, directory, freeze_json, parent_models, read
from nutri.experiment.train import frozen_start
from nutri.studio.client import digest
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require

BASE = HOME / "m9/private/replay-v1"
PROTOCOL = "docs/M9-等预算反馈实验方案.md"
FROZEN = (
    PROTOCOL,
    "scripts/m9_study.py",
    "scripts/m9_run.py",
    "scripts/m5_worker.py",
    "nutri/experiment/matched.py",
    "nutri/experiment/actionable.py",
    "nutri/experiment/select.py",
    "nutri/experiment/diagnostics.py",
    "nutri/experiment/evaluate.py",
    "nutri/service/evolve.py",
    "nutri/service/inference.py",
    "nutri/service/model_worker.py",
    "nutri/fields/refine.py",
    "nutri/fields/layout.py",
    "nutri/fields/metrics.py",
    "nutri/fields/parse.py",
    "nutri/studio/reference.py",
    "nutri/data/snapshot.py",
    "nutri/train/pair.py",
)


def partition(batches):
    all_rows = [r for rows in batches for r in rows]
    require(
        list(map(len, batches)) == [38, 38, 36]
        and len({r.product for r in all_rows}) == len({r.uid for r in all_rows}) == 112,
        "原复核批次不全或商品跨轮重复",
    )
    held, pool = [], []
    for n, batch in enumerate(batches, 1):
        reserve, allowed = split_batch(batch, n)
        held += [r.uid for r in reserve]
        pool.append([asdict(r) for r in allowed])
    return sorted(held), pool


def training_ids(plan, picks):
    ids = set(plan["cold"])
    require(len(ids) == 30 and len(picks) <= 3, "冷启动或轮次不正确")
    for n, batch in enumerate(picks):
        allowed = {r["uid"] for r in plan["pool"][n]}
        require(
            len(set(batch)) == len(batch) == 20 and set(batch) <= allowed and ids.isdisjoint(batch),
            "补样不属于本轮或重复",
        )
        ids.update(batch)
    require(ids.isdisjoint(plan["held"]), "留出样本不能入训")
    return sorted(ids)


def job_spec(plan, picks, seed, arm, budget):
    n = len(picks)
    require(
        (arm in ARMS if n else arm == "R0") and (budget == "exposure" or n == 3),
        "未登记的实验组",
    )
    ids = training_ids(plan, picks)
    add = [r for batch in plan["pool"] for r in batch if r["uid"] in ids]
    stats = dict(
        images=len(ids),
        boxes=572 + sum(r["boxes"] for r in add),
        readable_texts=542 + sum(r["texts"] for r in add),
    )
    return dict(
        ids=ids,
        stats=stats,
        recipe=recipe_for(plan["config"], seed, len(ids), stats["readable_texts"], budget),
        seed=seed,
        budget=budget,
        arm=arm,
        round=n,
    )


def code_hashes():
    return {p: sha(ROOT / p) for p in FROZEN}


def inventory():
    """Only membership, cost and label volume enter the partition and random arm."""
    records = all_reviewed(3)
    samples = [r.sample for r in records.values()]
    require(
        len(records) == 142
        and all(
            s.usage in ("cold", "pool") and s.source_id == "off-aws" and not s.is_crop
            for s in samples
        )
        and all(
            len({getattr(s, key) for s in samples}) == 142
            for key in ("product_group", "sha256", "sanitized_sha256")
        ),
        "训练来源、商品或图片身份不符",
    )
    cold = sorted(s.image_id for s in samples if s.usage == "cold")
    require(len(cold) == 30, "冷启动必须是原 30 款")
    batches, receipts, duplicate_groups = [], [], []
    for n in (1, 2, 3):
        batch = read(directory(n) / "approved.json")
        receipts.append(batch["signature"])
        meta = candidates(n)
        upstream = cohort(n)
        members = {u for u in meta if u in records}
        require(set(batch["active_ms"]) == members, "复核时间与入选商品不同")
        rows = []
        for uid in sorted(members):
            r = records[uid]
            require(r.sample.batch == f"R{n}", "候选批次发生变化")
            duplicate_groups.append(upstream[uid]["duplicate_group"])
            rows.append(
                Candidate(
                    uid,
                    r.sample.product_group,
                    meta[uid]["stratum"],
                    len(r.regions),
                    sum(b.kind != "table" and b.readability == "readable" for b in r.regions),
                    batch["active_ms"][uid],
                )
            )
        batches.append(rows)
    require(len(set(duplicate_groups)) == 112, "候选池含近重复商品")
    held, pool = partition(batches)
    return dict(cold=cold, held=held, pool=pool, approvals=receipts), records


def make_plan():
    require((directory(1).parent / "runtime.json").is_file(), "缺少 M4 封存训练程序")
    config, base, _, _ = frozen_start()
    data, _ = inventory()
    anchor = verify_snapshot(HOME / "data/versions" / base["dataset"])
    require(
        anchor["training_eligible"]
        and anchor["ids"] == data["cold"]
        and anchor["stats"]["boxes"] == 572
        and anchor["stats"]["readable_texts"] == 542,
        "冷启动训练版本不符",
    )
    body = dict(
        schema=1,
        scope="reviewed_pool_replay",
        **data,
        config=config,
        seeds=list(SEEDS),
        arms=list(ARMS),
        code=code_hashes(),
        source=base["source"],
        initial=base["initial"],
        dictionary=base["dictionary"],
        anchor=base["dataset"],
        split=base["split"],
        parents={str(s): key for s, key in parent_models(1).items()},
        validation=config["validation"]["version"],
        primary="held/exposure/R3/full/C-A",
        bootstrap_seed=20261228,
        draws=10000,
    )
    result = dict(**body, signature=digest(body))
    freeze_json(BASE / "plan.json", result)
    return result


def check_plan(plan):
    require(
        digest({k: v for k, v in plan.items() if k != "signature"}) == plan["signature"]
        and plan["scope"] == "reviewed_pool_replay"
        and plan["code"] == code_hashes()
        and plan["seeds"] == list(SEEDS)
        and plan["arms"] == list(ARMS),
        "M9 方案、源码或种子变化，拒绝混入旧试次",
    )


def load_study():
    plan = read(BASE / "plan.json")
    check_plan(plan)
    data, records = inventory()
    require(all(plan[k] == v for k, v in data.items()), "核准清单、留出集或工时变化")
    return plan, records
