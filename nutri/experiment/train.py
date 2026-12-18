"""All 18 runs use the R0 learning algorithm, pretrained weights and update schedule.

The previous round supplies sampling feedback only. Never initialize from its learned weights.
"""

from __future__ import annotations

import ast
import math
import zipfile

from nutri.data.freeze import verify_training_selection
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.evaluate import evaluate
from nutri.experiment.review import all_reviewed, compose, previous_version
from nutri.experiment.rounds import (
    ARMS,
    SEEDS,
    directory,
    freeze_json,
    previous_round,
    read,
    selection,
    tag,
)
from nutri.studio.client import digest
from nutri.studio.cold import active_split
from nutri.train.common import stable
from nutri.train.pair import archive_source, gpu_window, read_card, run_component
from scripts.assets import HOME, INDEX, OCR_DIR, ROOT, sha, validate
from scripts.verify_m3 import curve_check


def segment_end(start, total, seconds, interval):
    """Round down to complete checkpoints and retain the 15-minute reserve."""
    if interval <= 0 or total <= 0 or not 0 <= start <= total:
        raise ValueError("起止步数异常")
    # The final optimizer checkpoint can be durable before the export and
    # done.json. A restored worker must be allowed to export with zero new steps.
    if start == total:
        if seconds < 955:
            raise TimeoutError("剩余窗口不足以导出末步权重")
        return total
    if seconds == math.inf:
        return total
    safe = int((seconds - 900 - 55) // 1.5)
    if safe >= total - start:
        return total
    end = start + (safe // interval) * interval
    if end <= start:
        raise TimeoutError("剩余窗口不足以执行到下一个检查点，已停止")
    return end


def check_pair(a, b, n, seed):
    for card, arm in [(a, "A"), (b, "B")]:
        if (
            card.get("mode") != "evolution"
            or card.get("round") != n
            or card.get("seed") != seed
            or card.get("strategy") != arm
        ):
            raise ValueError("配对种子或策略错误")
    for field in ("recipe", "source", "initial", "dictionary", "split"):
        if a[field] != b[field]:
            raise ValueError("非数据因素不一致：" + field)
    for k, steps in (("det", 540), ("rec", 120)):
        if any(w["weights"][k]["profile"]["steps"] != steps for w in (a, b)):
            raise ValueError("配对训练步数不一致")


def validated_versions(n, home=HOME):
    loc = directory(n, home)
    locked = selection(n, home)
    slots = read(loc / "versions.json")
    if (
        slots.get("signature") != digest({k: v for k, v in slots.items() if k != "signature"})
        or slots["allocation"] != locked["signature"]
        or slots["approved"] != read(loc / "approved.json")["signature"]
    ):
        raise ValueError("训练版本不对应已审核名单")
    records = all_reviewed(n, home)
    manifests = {}
    for s in SEEDS:
        for a in ARMS:
            item = slots["sets"][str(s)][a]
            parent = previous_version(n, s, a, home)
            old = verify_snapshot(home / "data/versions" / parent)
            new_ids = locked["draws"][str(s)][a]["selected"]
            expected = compose(old["ids"], new_ids, records, n)
            path = home / "data/versions" / item["dataset"]
            if not path.resolve().is_relative_to((home / "data/versions").resolve()) or any(
                f.is_symlink() for f in path.rglob("*")
            ):
                raise ValueError("非法快照路径")
            m = verify_snapshot(path)
            if (
                m["scope"] != "training"
                or m["training_eligible"] is not True
                or m["parent"] != parent
                or item["parent"] != parent
                or item["additional"] != sorted(new_ids)
                or m["stats"] != item["stats"]
                or m["ids"] != [r.sample.image_id for r in expected]
                or len(m["ids"]) != 30 + 20 * n
            ):
                raise ValueError("训练清单、预算或父子链路错误")
            verify_training_selection(home, expected, parent)
            for row in expected:
                if (
                    m["files"]["images/" + row.sample.image_id + ".png"]
                    != row.sample.sanitized_sha256
                ):
                    raise ValueError("样本与快照摘要不一致")
            for line in (path / "rec_train.txt").read_text().splitlines():
                rel, text = line.split("\t")
                if (
                    rel not in m["files"]
                    or not rel.startswith("ocr/crops/")
                    or not text
                    or rel.split("/")[-1].split("--")[0] not in m["ids"]
                ):
                    raise ValueError("识别索引引用了未入选的样本")
            manifests[s, a] = m
    return slots, manifests


def check_program(baseline, runtime):
    """Compare the training algorithm to R0, ignoring only supervision and resume telemetry."""

    def core(folder, name):
        tree = ast.parse((folder / "nutri/train" / (name + ".py")).read_text())
        if name == "common":
            # Sampling, scheduling, optimizer/checkpoint state and restore checks are frozen.
            tree.body = [
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
                and node.name not in ("require_worker", "record_resume", "summarize")
            ]
        elif name in ("det", "rec"):
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "nutri.train.common":
                    node.names = [a for a in node.names if a.name != "record_resume"]
                if isinstance(node, ast.If):
                    node.body = [
                        x
                        for x in node.body
                        if not (
                            isinstance(x, ast.Expr)
                            and isinstance(x.value, ast.Call)
                            and isinstance(x.value.func, ast.Name)
                            and x.value.func.id == "record_resume"
                        )
                    ]
        return ast.dump(tree)

    for name in ("det", "rec", "common", "preprocess", "worker"):
        if core(baseline, name) != core(runtime, name):
            raise ValueError("训练算法与 R0 不同：" + name)


def verify_code(meta, home):
    rev = meta["commit"]
    if len(rev) != 40 or any(ch not in "0123456789abcdef" for ch in rev):
        raise ValueError("无效的训练程序版本")
    root = home / "registry/code" / rev
    archive = root / "code.zip"
    if sha(archive) != meta["sha256"]:
        raise ValueError("训练源码归档摘要不符")
    with zipfile.ZipFile(archive) as z:
        for key in z.namelist():
            if not key.endswith("/") and z.read(key) != (root / "tree" / key).read_bytes():
                raise ValueError("执行副本与训练程序快照不对应")
    return root / "tree"


def frozen_start(home=HOME):
    baseline = read(home / "audit/m3/baseline-models.json")
    cards = [read_card(baseline["models"][str(seed)], home) for seed in SEEDS]
    config = read(home / "audit/m3/frozen-recipe.json")
    sample = cards[0]
    if digest(config["config"]) != config["recipe_sha256"]:
        raise ValueError("配方被修改")
    for card in cards:
        if any(card[k] != sample[k] for k in ("source", "initial", "dictionary", "split")):
            raise ValueError("三个起点不一致")
        if any(card["recipe"][k] != v for k, v in config["config"].items()):
            raise ValueError("训练配方与 R0 不同")
    if sample["initial"] != [x["sha256"] for x in INDEX["models"][:2]] or not all(
        validate(home / x["path"], x) for x in INDEX["models"][:2]
    ):
        raise ValueError("官方权重发生变化")
    source = verify_code(sample["source"], home)
    dictionary = home / "vendor" / OCR_DIR / "ppocr/utils/dict/ppocrv5_dict.txt"
    if sha(dictionary) != sample["dictionary"]:
        raise ValueError("OCR 字典不符")
    for name, checksum in sample["source"]["locks"].items():
        if sha(ROOT / "locks" / name) != checksum:
            raise ValueError("环境锁变动")
    # Pin the task-bound supervisor once, before the first pair. No further
    # edits to the UI or evidence generator can change these training workers.
    pin = directory(1, home).parent / "runtime.json"
    meta = read(pin)["source"] if pin.exists() else archive_source(home)
    tree = verify_code(meta, home)
    if (
        meta["locks"] != sample["source"]["locks"]
        or (source / "configs/experiment.yaml").read_bytes()
        != (tree / "configs/experiment.yaml").read_bytes()
    ):
        raise ValueError("环境锁或配方与起点不同")
    check_program(source, tree)
    freeze_json(
        pin,
        dict(
            source=meta,
            baseline=sample["source"]["commit"],
            recipe=config["recipe_sha256"],
            policy="foreground",
            split=sample["split"],
        ),
    )
    return config["config"], dict(sample, source=meta), tree, dictionary


def run_one(n, arm, seed, m, slots, fixed, home):
    config, base, code, dictionary = fixed
    recipe = dict(config, mode="evolution", seed=seed)
    identity = dict(
        dataset=m["version"],
        recipe=recipe,
        source=base["source"],
        dictionary=base["dictionary"],
        initial=base["initial"],
        mode="evolution",
        seed=seed,
        split=base["split"],
        round=n,
        strategy=arm,
        selection=slots["allocation"],
        parent_dataset=m["parent"],
    )
    binding = stable(identity)
    # R0's archived worker has a fixed, allowlisted runs/m3 root. A content
    # hash keeps each M4 slot separate. M4 manifests live in m4/private.
    root = home / "runs/m3" / binding
    freeze_json(root / "spec.json", identity)
    record = directory(n, home) / "models" / (str(seed) + "-" + arm + ".json")
    if record.is_file():
        previous = read_card(read(record)["id"], home)
        if previous["binding"] != binding:
            raise ValueError("模型槽位版本变化")
        return previous
    weights = {}
    print(tag(n), arm, seed, "images", len(m["ids"]), "dataset", m["version"][:12], flush=True)
    with gpu_window(binding, home, foreground=True) as window:
        for kind in ("det", "rec"):
            weights[kind] = run_component(
                kind,
                root,
                m,
                dict(recipe, binding=binding),
                window,
                code,
                home,
                segment_planner=segment_end,
            )
            rows = read(root / kind / "curve.json")
            curve_check(rows, config[kind]["baseline_steps"])
            print("finished", kind, weights[kind]["profile"]["steps"], flush=True)
    body = dict(**identity, binding=binding, weights=weights)
    model_id = stable(body)
    dest = home / "registry/models" / model_id
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / "dict.txt").exists():
        (dest / "dict.txt").write_bytes(dictionary.read_bytes())
    freeze_json(dest / "card.json", dict(body, id=model_id))
    card = read_card(model_id, home)
    freeze_json(record, dict(id=model_id, dataset=m["version"], binding=binding))
    return card


def train_round(n, home=HOME):
    slots, manifests = validated_versions(n, home)
    fixed = frozen_start(home)
    result = {}
    for i, seed in enumerate(SEEDS):
        # Alternate order across seeds and rounds to avoid always running B later.
        order = ARMS if (i + n) % 2 == 1 else tuple(reversed(ARMS))
        cards = {a: run_one(n, a, seed, manifests[seed, a], slots, fixed, home) for a in order}
        check_pair(cards["A"], cards["B"], n, seed)
        result[str(seed)] = {a: cards[a]["id"] for a in ARMS}
    record = dict(round=n, versions=slots["signature"], models=result)
    freeze_json(directory(n, home) / "trained.json", dict(record, signature=digest(record)))
    return dict(round=n, models=result)


def evaluate_val(card, home=HOME):
    """Use M3's unchanged validation path, never the locked evaluation partition."""
    metric = home / "runs/m3" / card["binding"] / "validation/metrics.json"
    if metric.exists():
        record = read(metric)
    else:
        record = evaluate(card["id"], home)
    expected = read(home / "audit/m3/frozen-recipe.json")["validation_version"]
    if (
        record["model"] != card["id"]
        or record["dataset"] != card["dataset"]
        or record["seed"] != card["seed"]
        or record["scope"] != "validation"
        or record["version"] != expected
        or record["images"] != 30
        or sha(metric.parent / "predictions.json") != record["outputs_sha256"]
        or record["code"] != read(home / "audit/m3/baseline-validation.json")["models"][0]["code"]
    ):
        raise ValueError("验证目标、程序版本或逐图记录错误")
    return dict(
        model=card["id"],
        dataset=card["dataset"],
        metrics_sha256=sha(metric),
        outputs_sha256=record["outputs_sha256"],
    )


def validate_round(n, home=HOME):
    loc = directory(n, home)
    slots, manifests = validated_versions(n, home)
    trained = read(loc / "trained.json")
    if trained["versions"] != slots["signature"] or trained["signature"] != digest(
        {k: v for k, v in trained.items() if k != "signature"}
    ):
        raise ValueError("完整训练回执不存在或已改变")
    outputs = {}
    for seed in SEEDS:
        cards = {a: read_card(trained["models"][str(seed)][a], home) for a in ARMS}
        check_pair(cards["A"], cards["B"], n, seed)
        outputs[str(seed)] = {}
        for a in ARMS:
            card = cards[a]
            if (
                card["dataset"] != manifests[seed, a]["version"]
                or card["selection"] != slots["allocation"]
            ):
                raise ValueError("错误模型")
            outputs[str(seed)][a] = evaluate_val(card, home)
            print("validated", tag(n), seed, a, card["id"][:14], flush=True)
    body = dict(
        round=n,
        state="validated",
        split=active_split(home),
        trained=trained["signature"],
        arms=outputs,
    )
    freeze_json(loc / "validated.json", dict(body, signature=digest(body)))
    previous_round(n, home)
    from nutri.experiment.ledger import update

    return update(n, home)
