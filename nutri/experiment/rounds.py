"""Round inputs and version gates. Only the current pool batch is available for prediction."""

from __future__ import annotations

import json
from collections import Counter

from nutri.data.freeze import part, sample_from
from nutri.data.intake import media_path, store_bytes
from nutri.experiment.select import explain, quotas
from nutri.service.inference import Engine
from nutri.studio.client import digest
from nutri.studio.cold import active_split
from nutri.train.pair import read_card
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha

SEEDS = (17, 43, 89)
ARMS = ("A", "B")
SIGNAL_POLICY = {"source": "ai_review", "scope": "M4 R1-R3"}


def read(file):
    return json.loads(file.read_text())


def freeze_json(path, data):
    store_bytes(
        path,
        json.dumps(
            data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode(),
    )


def tag(n):
    if type(n) is not int or n not in (1, 2, 3):
        raise ValueError("轮号只允许 1、2、3")
    return f"R{n}"


def directory(n, home=HOME):
    return home / "m4/private" / active_split(home) / tag(n)


def cohort(n, home=HOME):
    key = tag(n)
    current = read(home / "audit/m3/milestone.json")
    if not (
        current["state"] == "verified"
        and current["completed"]
        and not current["pending"]
        and current["split"] == active_split(home)
        and current["paired_trials"] == 24
    ):
        raise ValueError("尚未通过 M3 真实验收")
    rows = [r for r in part(home / "m2/private/frozen", "pool") if r["batch"] == key]
    if len(rows) != 40 or any(
        len({r[k] for r in rows}) != 40 for k in ("image_id", "duplicate_group", "product_group")
    ):
        raise ValueError("本轮不是独立的 40 款商品")
    if any(r["usage"] != "pool" or r["scope"] != "package" or r["is_crop"] for r in rows):
        raise ValueError("非候选样本")
    return {r["image_id"]: r for r in sorted(rows, key=lambda x: x["image_id"])}


def candidates(n, home=HOME):
    # The only rare stratum is a single tilted view in R1 and R2. Combine
    # tilt with curved/warped packages consistently for all three rounds.
    return {
        uid: dict(
            uid=uid,
            product_group=r["product_group"],
            stratum="geometry" if r["condition"] in ("curve", "tilt") else r["condition"],
        )
        for uid, r in cohort(n, home).items()
    }


def parent_models(n, home=HOME):
    tag(n)
    base = home / "audit/m3"
    frozen = read(base / "frozen-recipe.json")
    if digest(frozen["config"]) != frozen["recipe_sha256"]:
        raise ValueError("训练配方发生变化")
    if n == 1:
        source = read(base / "baseline-models.json")["models"]
        expected = read(base / "prefill.json")["dataset"]
        previous = {s: (source[str(s)], expected) for s in SEEDS}
    else:
        earlier = previous_round(n - 1, home)
        previous = {
            s: (earlier["arms"][str(s)]["B"]["model"], earlier["arms"][str(s)]["B"]["dataset"])
            for s in SEEDS
        }
    result = {}
    split = active_split(home)
    for seed, (model_id, dataset) in previous.items():
        card = read_card(model_id, home)
        if (
            card["seed"] != seed
            or card["split"] != split
            or card["dataset"] != dataset
            or any(card["recipe"][k] != v for k, v in frozen["config"].items())
        ):
            raise ValueError("父模型的种子、快照或冻结训练参数不匹配")
        if n > 1 and (card.get("round") != n - 1 or card.get("strategy") != "B"):
            raise ValueError("反馈必须来自上一轮同种子 B")
        result[seed] = model_id
    return result


def previous_round(n, home=HOME):
    path = directory(n, home) / "validated.json"
    if not path.exists():
        raise ValueError("前一轮尚未完成验证")
    r = read(path)
    if (
        r.get("signature") != digest({k: v for k, v in r.items() if k != "signature"})
        or r["state"] != "validated"
        or r["round"] != n
        or r["split"] != active_split(home)
    ):
        raise ValueError("前一轮验证回执异常")
    for seed in SEEDS:
        for arm in ARMS:
            item = r["arms"][str(seed)][arm]
            model = read_card(item["model"], home)
            check = home / "runs/m3" / model["binding"] / "validation"
            if (
                model["seed"] != seed
                or model["dataset"] != item["dataset"]
                or model["strategy"] != arm
                or model["round"] != n
                or sha(check / "metrics.json") != item["metrics_sha256"]
                or sha(check / "predictions.json") != item["outputs_sha256"]
            ):
                raise ValueError("历史模型或验证证据不完整")
    return r


def plan_batch(n, home=HOME):
    loc = directory(n, home)
    groups = candidates(n, home)
    rows = cohort(n, home)
    parents = parent_models(n, home)
    q = quotas(list(groups.values()), 20, tag(n))
    base = dict(
        round=n,
        split=active_split(home),
        groups=list(groups.values()),
        quotas=q,
        source_conditions=dict(Counter(r["condition"] for r in rows.values())),
        parent_models={str(s): m for s, m in parents.items()},
        seed_order=list(SEEDS),
        selection_code=sha(ROOT / "nutri/experiment/select.py"),
        rule="geometry=curve+tilt; Hamilton, sha256 tie; A=random only; B=priority,affected,shared random; fill within stratum",
        budget=20,
        recipe=read(home / "audit/m3/frozen-recipe.json")["recipe_sha256"],
    )
    plan = dict(base, version=digest(base))
    # Fix the agreed source before any vote. Keep the original experiment
    # manifest format so previously sealed draws are still reproducible.
    freeze_json(loc.parent / "signal-source.json", SIGNAL_POLICY)
    freeze_json(loc / "plan.json", plan)
    # Freeze A before any model or reviewer sees the inputs. Keep it off the review UI.
    for seed in SEEDS:
        draw = explain(base["groups"], {}, q, "A", seed)
        freeze_json(loc / "control" / f"{seed}.json", dict(plan=plan["version"], **draw))
    return plan


def path_for(row, home=HOME):
    if row["usage"] != "pool":
        raise ValueError("只允许本批候选图片")
    p = media_path(home / "m2/private/frozen/pool", sample_from(row))
    if sha(p) != row["sanitized_sha256"]:
        raise ValueError("候选图像摘要发生变化")
    return p


def prediction_digest(item):
    # Runtime and generated IDs cannot turn equal content into a separate outcome.
    return digest({k: item[k] for k in ("model", "regions", "fields", "editor")})


def predict(n, home=HOME):
    plan = plan_batch(n, home)
    loc = directory(n, home)
    batch = cohort(n, home)
    fingerprints = {}
    print(tag(n), "conditions", plan["source_conditions"], "per arm", plan["quotas"], flush=True)
    for seed in SEEDS:
        model = plan["parent_models"][str(seed)]
        root = loc / "predict" / str(seed)
        missing = [u for u in batch if not (root / (u + ".json")).exists()]
        if missing:
            with Engine(model, home=home) as engine:
                for i, uid in enumerate(missing, 1):
                    row = batch[uid]
                    snap = engine.recognize(path_for(row, home), uid)
                    data = dict(
                        uid=uid,
                        model=model,
                        plan=plan["version"],
                        image_sha256=row["sanitized_sha256"],
                        prediction_sha256=prediction_digest(snap),
                        snapshot=snap,
                    )
                    freeze_json(root / (uid + ".json"), data)
                    if i % 10 == 0:
                        print(tag(n), seed, i, "/", len(missing), flush=True)
        for uid, row in batch.items():
            path = root / (uid + ".json")
            data = read(path)
            if (
                data["uid"] != uid
                or data["plan"] != plan["version"]
                or data["model"] != model
                or data["snapshot"]["model"] != model
                or data["image_sha256"] != row["sanitized_sha256"]
                or data["prediction_sha256"] != prediction_digest(data["snapshot"])
            ):
                raise ValueError("预测来源或版本不一致")
            fingerprints[str(seed) + "/" + uid] = sha(path)
    manifest = dict(plan=plan["version"], files=fingerprints)
    freeze_json(loc / "predicted.json", manifest)
    print("Verified", len(fingerprints), "predictions for", len(batch), "products", flush=True)
    return manifest


def cumulative(parent, additional, n):
    tag(n)
    if (
        len(parent) != 30 + 20 * (n - 1)
        or len(additional) != 20
        or len(set(parent) | set(additional)) != 30 + 20 * n
    ):
        raise ValueError("父版本、累计图片数或本轮新增不符")
    return sorted(parent + additional)


def paired_draws(plan, votes):
    rows = plan["groups"]
    seeds = {str(s) for s in SEEDS}
    if set(votes) != {g["uid"] for g in rows} or any(set(v) != seeds for v in votes.values()):
        raise ValueError("需先集齐同批全部预测的粗审")
    draws = {}
    union = set()
    for seed in SEEDS:
        subset = {u: obs[str(seed)] for u, obs in votes.items()}
        a = explain(rows, {}, plan["quotas"], "A", seed)
        b = explain(rows, subset, plan["quotas"], "B", seed)
        left, right = set(a["selected"]), set(b["selected"])
        if len(left) != 20 or len(right) != 20 or not (left | right) <= set(votes):
            raise ValueError("预算或范围异常")
        union.update(left | right)
        draws[str(seed)] = dict(
            A=a,
            B=b,
            shared=sorted(left & right),
            strata_feedback=dict(Counter(s["error"] for s in subset.values())),
            selected_errors={
                arm: dict(Counter(subset[u]["error"] for u in obj["selected"]))
                for arm, obj in (("A", a), ("B", b))
            },
            selected_affected={
                arm: sum(subset[u]["affected"] for u in obj["selected"])
                for arm, obj in (("A", a), ("B", b))
            },
        )
    return dict(draws=draws, union=sorted(union))


def validated_lock(path, version):
    if not path.is_file():
        raise ValueError("未封存同批六份名单，不能读取标注")
    data = read(path)
    if data.get("plan") != version or data.get("signature") != digest(
        {k: v for k, v in data.items() if k != "signature"}
    ):
        raise ValueError("本轮名单摘要与固定计划不一致")
    return data


def lock_selection(n, home=HOME):
    from nutri.experiment.signals import checked_votes

    loc = directory(n, home)
    plan = plan_batch(n, home)
    frozen = predict(n, home)
    entries, source = checked_votes(n, home)
    votes = {u: d["signals"] for u, d in entries.items()}
    draws = paired_draws(plan, votes)
    for s, d in draws["draws"].items():
        if read(loc / "control" / (s + ".json")) != dict(plan=plan["version"], **d["A"]):
            raise ValueError("随机组与独立预先抽取结果不一致")
    body = dict(
        round=n,
        plan=plan["version"],
        predictions=digest(frozen),
        votes=digest(entries),
        source=source,
        **draws,
    )
    freeze_json(loc / "locked.json", dict(body, signature=digest(body)))
    locked = validated_lock(loc / "locked.json", plan["version"])
    report = dict(
        round=n,
        planned=plan["source_conditions"],
        quotas=plan["quotas"],
        source=source,
        plan=plan["version"],
        signature=locked["signature"],
        sample_size=len(votes),
        unique_selected=len(draws["union"]),
        coarse_seconds=sum(x["active_ms"] for x in entries.values()) / 1000
        if source == "human_review"
        else None,
        seeds={
            k: dict(
                overlap=len(d["shared"]),
                random_fills=d["B"]["random_fills"],
                errors=d["strata_feedback"],
                selected=d["selected_errors"],
                affected=d["selected_affected"],
            )
            for k, d in draws["draws"].items()
        },
    )
    atomic_json(home / "audit/m4" / tag(n) / "selection.json", report)
    return report


def selection(n, home=HOME):
    loc = directory(n, home)
    plan = read(loc / "plan.json")
    locked = validated_lock(loc / "locked.json", plan["version"])
    if plan["version"] != digest({k: v for k, v in plan.items() if k != "version"}) or plan[
        "split"
    ] != active_split(home):
        raise ValueError("选样计划已改变")
    if digest(read(loc / "predicted.json")) != locked["predictions"] or set(locked["union"]) - set(
        candidates(n, home)
    ):
        raise ValueError("选中名单或预测清单不符")
    from nutri.experiment.signals import checked_votes

    votes, source = checked_votes(n, home)
    if digest(votes) != locked["votes"] or source != locked["source"]:
        raise ValueError("锁定后的反馈或来源已变化")
    expected = paired_draws(plan, {u: v["signals"] for u, v in votes.items()})
    if any(locked[k] != v for k, v in expected.items()):
        raise ValueError("按原始粗审重算的名单不一致")
    for s in SEEDS:
        control = read(loc / "control" / (str(s) + ".json"))
        if control != dict(plan=plan["version"], **expected["draws"][str(s)]["A"]):
            raise ValueError("预先随机名单已被修改")
    return locked


def run_round(round_id, phase, home=HOME):
    n = round_id
    tag(n)
    if phase == "select":
        return lock_selection(n, home)
    if phase == "review":
        from nutri.experiment.review import versions

        return versions(n, home)
    if phase in ("train", "validate"):
        from nutri.experiment.train import train_round, validate_round

        return (train_round if phase == "train" else validate_round)(n, home)
    raise ValueError("未知阶段，不允许读取测试集")
