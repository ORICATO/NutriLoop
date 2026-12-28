"""Run the frozen, serial M9 comparison. Scoring is a separate complete-block operation."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from nutri.data.freeze import verify_training_selection
from nutri.data.intake import media_path
from nutri.data.snapshot import _write, verify_snapshot
from nutri.experiment.actionable import diagnose
from nutri.experiment.matched import ARMS, SEEDS, Candidate, draw
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.types import Region
from nutri.service.evolve import execute, isolated_project
from nutri.service.inference import Engine
from nutri.studio.client import digest
from nutri.studio.reference import truth
from nutri.train.pair import read_card
from scripts.assets import HOME, sha
from scripts.bundle_contract import require
from scripts.m9_study import BASE, check_plan, job_spec, load_study, make_plan
from scripts.verify_m3 import curve_check


def model_keys():
    for seed in SEEDS:
        yield seed, 0, "R0", "exposure"
    for n, budget in [(1, "exposure"), (2, "exposure"), (3, "exposure"), (3, "fixed")]:
        for seed in SEEDS:
            for arm in ARMS:
                yield seed, n, arm, budget


def name(key):
    seed, n, arm, budget = key
    return f"s{seed}-R{n}-{arm}-{budget}"


@contextmanager
def model_home(home):
    # Engine's child interprets weight paths relative to NUTRI_HOME. This CLI
    # runs serially in its own process, never in the workbench process.
    before = os.environ.get("NUTRI_HOME")
    os.environ["NUTRI_HOME"] = str(home)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("NUTRI_HOME", None)
        else:
            os.environ["NUTRI_HOME"] = before


def validate_predictions(predictions, model, ids):
    require(
        set(predictions) == set(ids)
        and all(
            row["model"] == model
            and row["device"] == "gpu"
            and all(b["image_id"] == uid for b in row["regions"])
            for uid, row in predictions.items()
        ),
        "预测与当前模型、商品或批次不一致",
    )


def predict(cache, home, card, images):
    """Image-only inference. Do not pass reference cells or labels to the model."""
    path = cache / (card["id"] + ".json")
    proof = {u: sha(p) for u, p in images.items()}
    if not path.exists():
        with model_home(home), Engine(card["id"], home=home) as engine:
            rows = {u: engine.recognize(images[u], u) for u in sorted(images)}
        body = dict(images=proof, rows=rows)
        freeze_json(path, dict(**body, signature=digest(body)))
    saved = read(path)
    require(
        saved["images"] == proof
        and saved["signature"] == digest(dict(images=proof, rows=saved["rows"])),
        "预测缓存图片或内容已变化",
    )
    validate_predictions(saved["rows"], card["id"], images)
    return saved["rows"]


def reviewed_images(records, ids):
    out = {}
    for uid in ids:
        sample = records[uid].sample
        path = media_path(HOME / "m2/private/frozen/pool", sample)
        require(
            sample.usage == "pool"
            and sample.image_id == uid
            and not path.is_symlink()
            and sha(path) == sample.sanitized_sha256,
            "回放必须来自本轮已核准的候选图",
        )
        out[uid] = path
    return out


def allocation(plan, records, seed, n, arm, parent):
    batch = [Candidate(**r) for r in plan["pool"][n - 1]]
    ids = {r.uid for r in batch}
    require(ids.isdisjoint(plan["held"]), "留出商品进入选样")
    home, card = parent
    require(card["seed"] == seed, "父模型种子不同")
    diag = {}
    if arm != "A":
        raw = predict(BASE / "proposals" / f"R{n}", home, card, reviewed_images(records, ids))
        for uid, row in raw.items():
            item = records[uid]
            diag[uid] = diagnose(
                truth(item.sample, item.regions),
                item.regions,
                [Region(**r) for r in row["regions"]],
                raw=row["raw"],
            )
    chosen = draw(batch, n, seed, arm, {u: d.signal for u, d in diag.items()})
    body = dict(
        plan=plan["signature"],
        seed=seed,
        round=n,
        arm=arm,
        parent=card["id"],
        pick=chosen,
        diagnostic={u: asdict(d) for u, d in diag.items()},
    )
    return dict(**body, signature=digest(body))


def picks_for(plan, records, seed, n, models, *, create):
    """Commit all three draws before fitting any model for this seed and round."""
    output = {}
    for arm in ARMS:
        prior = models[seed, n - 1, arm if n > 1 else "R0", "exposure"]
        path = BASE / "picks" / f"s{seed}-R{n}-{arm}.json"
        if not create:
            require(path.is_file(), "缺少已冻结的选样记录")
            if arm != "A":
                require(
                    (BASE / "proposals" / f"R{n}" / (prior[1]["id"] + ".json")).is_file(),
                    "缺少原选样预测",
                )
        value = allocation(plan, records, seed, n, arm, prior)
        if create:
            freeze_json(path, value)
        require(value == read(path), "不能按结果更换入选商品")
        output[arm] = value
    control = output["A"]["pick"]
    for arm in ("B", "C"):
        item = output[arm]["pick"]
        require(
            all(item[k] == control[k] for k in ("boxes", "texts", "layers"))
            and abs(item["ms"] - control["ms"]) * 50 <= control["ms"],
            "标注量或复核时间不匹配",
        )
    return output


def snapshot(work, records, ids, parent):
    """Only copy selected items into the child. Never expose evaluation paths to training."""
    selected = [records[u] for u in ids]
    verify_training_selection(HOME, selected, None)
    with TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        for item in selected:
            src = media_path(HOME, item.sample)
            dest = media_path(root, item.sample)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dest)
        built = _write(parent, selected, home=root, training=True)
        target = work / "data/versions" / built.version
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            built.root.rename(target)
    return built.version


def verified_card(home, model, plan, spec):
    card = read_card(model, home)
    manifest = verify_snapshot(home / "data/versions" / card["dataset"])
    require(
        card["seed"] == spec["seed"]
        and card["split"] == plan["split"]
        and card["initial"] == plan["initial"]
        and card["dictionary"] == plan["dictionary"]
        and manifest["training_eligible"]
        and manifest["scope"] == "training"
        and manifest["ids"] == spec["ids"]
        and set(manifest["ids"]).isdisjoint(plan["held"])
        and all(manifest["stats"][k] == v for k, v in spec["stats"].items()),
        "训练来源、预算或实际快照不一致",
    )
    for kind in ("det", "rec"):
        step = spec["recipe"][kind]["baseline_steps"]
        obj = card["weights"][kind]
        curve = (home / obj["path"]).parent / "curve.json"
        require(
            card["recipe"][kind] == spec["recipe"][kind]
            and obj["profile"]["steps"] == step
            and obj["profile"]["device"] == "gpu:0"
            and obj["profile"]["changed_parameters"] > 0
            and sha(curve) == obj["trace_sha256"],
            "模型训练步数、训练轨迹或权重更新异常",
        )
        curve_check(read(curve), step)
    return card


def fit(plan, records, key, choices, models, *, create):
    seed, n, arm, budget = key
    picks = [choices[seed, i][arm] for i in range(1, n + 1)]
    spec = job_spec(plan, [p["pick"]["ids"] for p in picks], seed, arm, budget)
    if not n and str(seed) in plan["parents"]:
        model = plan["parents"][str(seed)]
        card = verified_card(HOME, model, plan, spec)
        require(card["dataset"] == plan["anchor"], "R0 数据版本已变")
        return HOME, card
    if n:
        prev = models[seed, n - 1, arm if n > 1 else "R0", "exposure"][1]
        parent = prev["dataset"]
    else:
        parent = read(HOME / "data/versions" / plan["anchor"] / "manifest.json")["parent"]
    work = BASE / "jobs" / name(key)
    if create:
        isolated_project(work, HOME, plan["source"])
    contract = work / "contract.json"
    if create and not contract.exists():
        require(shutil.disk_usage(work).free >= 10 * 1024**3, "训练盘空间不足")
        version = snapshot(work, records, spec["ids"], parent)
    else:
        version = read(contract)["identity"]["dataset"]
    existing = verify_snapshot(work / "data/versions" / version)
    require(
        existing["ids"] == spec["ids"]
        and existing["parent"] == parent
        and all(existing["stats"][k] == v for k, v in spec["stats"].items())
        and (n or version == plan["anchor"]),
        "子集内容或父版本不一致",
    )
    identity = dict(
        dataset=version,
        seed=seed,
        split=plan["split"],
        mode="m9_replay",
        source=plan["source"],
        recipe=spec["recipe"],
        initial=plan["initial"],
        dictionary=plan["dictionary"],
        parent_dataset=parent,
        selection=plan["signature"],
        picks=[p["signature"] for p in picks],
        isolated=True,
        job=work.name,
        round=n,
        strategy=arm,
        study=budget,
    )
    record = dict(identity=identity, budget=spec["stats"])
    if create:
        freeze_json(contract, record)
    require(read(contract) == record, "不能在旧目录继续不同任务")
    if create and not (work / "trained.json").exists():
        print("training", work.name, spec["stats"], flush=True)
        execute(work, "train")
    train = read(work / "trained.json")
    card = verified_card(work, train["model"], plan, spec)
    require(
        all(card[k] == v for k, v in identity.items())
        and train["binding"] == card["binding"] == digest(identity)
        and train["dataset"] == version,
        "训练回执与实际训练条件不符",
    )
    return work, card


def complete(plan, records, *, create=False):
    choices, models = {}, {}
    order = list(model_keys())
    for index, key in enumerate(order, 1):
        check_plan(plan)
        seed, n, _, _ = key
        if n and (seed, n) not in choices:
            choices[seed, n] = picks_for(plan, records, seed, n, models, create=create)
        models[key] = fit(plan, records, key, choices, models, create=create)
        if create:
            print(index, "/", len(order), name(key), models[key][1]["id"][:12], flush=True)
    receipt = dict(
        plan=plan["signature"],
        models={name(k): card["id"] for k, (_, card) in models.items()},
    )
    path = BASE / "complete.json"
    if create:
        freeze_json(path, receipt)
    require(read(path) == receipt, "实验未完成或历史版本变化")
    return models, choices


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "train", "verify", "status"))
    args = parser.parse_args()
    if args.action == "status":
        finished = [p.parent.name for p in (BASE / "jobs").glob("*/trained.json")]
        pending = [
            p.parent.name
            for p in (BASE / "jobs").glob("*/contract.json")
            if p.parent.name not in finished
        ]
        print(
            f"{len(finished)}/62 jobs with receipts",
            pending,
            "block sealed:",
            (BASE / "complete.json").is_file(),
        )
        return
    BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (BASE / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "plan":
            plan = make_plan()
            print(plan["signature"], len(plan["held"]), list(map(len, plan["pool"])))
            return
        models, choices = complete(*load_study(), create=args.action == "train")
        print("verified", len(models), "models,", len(choices), "matched blocks")


if __name__ == "__main__":
    main()
