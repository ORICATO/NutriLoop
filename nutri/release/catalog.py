"""Build the complete predeclared cohort from verified M2–M5 receipts, before accessing test data."""

from __future__ import annotations

import re

from nutri.data.freeze import check_frozen, part
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import SEEDS, freeze_json, read
from nutri.release.optimize import load_variant
from nutri.release.registry import folder_for, native_catalog
from nutri.release.replay import guard, safe_artifact
from nutri.studio.client import digest
from nutri.train.pair import archive_source, read_card
from scripts.assets import HOME, INDEX, OCR_DIR, ROOT, sha
from scripts.audit_m5 import audit as check_m5

EVIDENCE = ROOT / "evidence"
PINNED = {
    "m2/reference-receipt.json": "c9403333d198f0c03bf63f761c15d806b0bc8ca19204275f04f2e4b81edf85fa",
    "m4/files.json": "3459f1cb18937b18c715f62101fbcebc807d9b519fec6642e5c3b87e5b0280cb",
    "m5/files.json": "94d83eec972a291a5c5cb034bbd80e8ae91f2741a9cacc9ea436eb6c01c122e9",
}
CPU = ("native", "fp32", "int8", "w16")
POLICY = dict(
    schema=1,
    primary="e2e.field_f1",
    contrast="R3 B-A",
    seeds=[17, 43, 89],
    unit="product",
    bootstrap=dict(draws=5000, seed=17, percentiles=[2.5, 97.5], shared_across_seeds=True),
    images=40,
    fields=200,
    warmup=5,
    order="ascending_frozen_id",
    gpu_passes=["forward"],
    cpu_passes=["forward", "reverse"],
    cpu_batch=1,
    cpu_threads=4,
    latency="elapsed_ms",
    nrv_scored_separately=True,
    diagnostic="amount_missing -> amount_or_row; scores unchanged",
    launch_basis="M5 validation only",
    post_test_selection=False,
)
# These files directly define predictions, scores and the statistical comparison.
# Presentation files and human-readable summaries are not loaded as model inputs.
EXECUTION = (
    "configs/assets.json",
    "configs/experiment.yaml",
    "nutri/data/freeze.py",
    "nutri/data/intake.py",
    "nutri/data/snapshot.py",
    "nutri/data/split.py",
    "nutri/fields/parse.py",
    "nutri/fields/metrics.py",
    "nutri/fields/types.py",
    "nutri/studio/client.py",
    "nutri/studio/codec.py",
    "nutri/studio/reference.py",
    "nutri/studio/seal.py",
    "nutri/studio/timing.py",
    "nutri/train/det.py",
    "nutri/train/rec.py",
    "nutri/train/preprocess.py",
    "nutri/train/common.py",
    "nutri/train/pair.py",
    "nutri/train/supervise.py",
    "nutri/train/window.py",
    "nutri/service/inference.py",
    "nutri/service/model_worker.py",
    "nutri/release/cpu.py",
    "nutri/release/cpu_worker.py",
    "nutri/release/optimize.py",
    "nutri/release/registry.py",
    "nutri/release/catalog.py",
    "nutri/release/replay.py",
    "nutri/experiment/evaluate.py",
    "nutri/experiment/ledger.py",
    "nutri/experiment/locked.py",
    "nutri/experiment/rounds.py",
    "scripts/assets.py",
    "scripts/read_cells.py",
    "scripts/probe.py",
    "scripts/m6_evaluate.py",
)


def test_identity(receipt):
    r = receipt["roles"]["test"]
    val = receipt["roles"]["validation"]
    guard(
        receipt["training_eligible"] is False
        and receipt["independent_review"] is True
        and r["count"] == 40
        and r["fields"] == 200
        and r["project_id"] != val["project_id"]
        and r["version"] != val["version"]
        and re.fullmatch("[0-9a-f]{64}", r["version"]),
        "必须绑定独立复核的 40 款测试商品",
    )
    return dict(**r, role="test", split=receipt["split"], training_eligible=False)


def model_name(n, arm, seed):
    return ("M0" if n == 0 else "M-" + {"A": "R", "B": "F"}[arm] + str(n)) + "-s" + str(seed)


def planned_decision():
    release = read(EVIDENCE / "m5/milestone.json")
    guard(
        release["completed"]
        and release["scope"] == "validation"
        and not release["locked_test_evaluated"],
        "只能封存先前的验证选择",
    )
    return {
        k: release[k]
        for k in (
            "scope",
            "active_model",
            "active_id",
            "device",
            "active_dataset",
            "deployment_sha256",
            "validation",
            "recipe",
            "native_passed",
            "cpu_passed",
            "supplementary",
        )
    }


def planned():
    """Fixed order, including the rejected INT8 and additional W16 experiment."""
    prior = read(EVIDENCE / "m4/model-cards.json")
    sel = read(EVIDENCE / "m5/selection.json")
    cpu = read(EVIDENCE / "m5/benchmark.json")
    rounds = {n: read(EVIDENCE / f"m4/R{n}.json") for n in (1, 2, 3)}
    result = []
    expected = [(0, "R0", s) for s in SEEDS] + [
        (n, a, s) for n in (1, 2, 3) for s in SEEDS for a in ("A", "B")
    ]
    guard(
        [(r["round"], r["strategy"], r["seed"]) for r in prior] == expected,
        "三轮双组或共享起点不完整",
    )
    for c in prior:
        n, a, s = c["round"], c["strategy"], c["seed"]
        key = c["model"]
        profile = sel["native"][key]
        subject = f"R{n}-" + ("" if not n else a) + str(s)
        item = dict(
            name=model_name(n, a, s),
            label=subject,
            device="gpu",
            mode="native",
            round=n,
            strategy=a,
            seed=s,
            model=key,
            origin=key,
            dataset=c["dataset"],
            training=c["training"],
            config=c["config"],
            training_commit=c["source"]["commit"],
            source_sha256=c["source"]["sha256"],
            dictionary=c["dictionary"],
            weights=profile["weights"],
            weights_bytes=profile["bytes"],
            eligible_at_m5=key == sel["initial"] or sel["results"][key]["passed"],
            validation_f1=profile["field_f1"],
            initial=c["initial"],
        )
        if n:
            r = rounds[n]
            added = r["by_seed"][str(s)][a]
            verified = r["difficulty"][str(s)][a]
            guard(
                added["model"] == key
                and added["dataset"] == item["dataset"]
                and sum(added["sample_errors"].values()) == 20
                and sum(verified["errors"].values()) == 100
                and r["feedback"] == "ai_review",
                "选样或工时无对应关系",
            )
            item["increment"] = dict(
                images=20,
                boxes=added["boxes_added"],
                readable=added["readable_added"],
                review_seconds=added["corrected_seconds"],
                screen_seconds=added["screen_seconds_whole_batch"],
                error_images=added["sample_errors"],
                confirmed_fields=verified["errors"],
                overlap=r["selection"]["seeds"][str(s)]["overlap"],
                parent=c["parent"],
                previous_model=added["previous_model"],
                source=r["feedback"],
            )
        result.append(item)
    (parent,) = [r for r in result if r["model"] == sel["parent"]]
    guard(parent["label"] == "R1-B17", "已选父版本发生变化")
    for mode in CPU:
        p = cpu["models"][mode]
        result.append(
            dict(
                {k: v for k, v in parent.items() if k != "increment"},
                name="M-CPU-" + mode,
                label="CPU " + mode.upper(),
                device="cpu",
                mode=mode,
                model=p["id"],
                weights=p["weights"],
                weights_bytes=p["bytes"],
                validation_f1=p["field_f1"],
                eligible_at_m5=mode != "native" and cpu["comparisons"][mode]["passed"],
            )
        )
    return result


def validate_roster(cards, decision):
    guard(
        cards == planned() and decision == planned_decision() and POLICY["seeds"] == list(SEEDS),
        "不得按测试结果增删、重排模型或修改部署决定",
    )
    guard(
        len(cards) == len({r["name"] for r in cards}) == 25
        and len({r["model"] for r in cards}) == 24
        and decision["active_model"] == next(r["model"] for r in cards if r["label"] == "R1-B17")
        and decision["device"] == "gpu",
        "封存名单或部署不符",
    )


def check_history_inputs(home):
    for rel, h in PINNED.items():
        guard(sha(EVIDENCE / rel) == h, "M2/M4/M5 已验收凭据被修改")
    for k, h in read(EVIDENCE / "m4/files.json").items():
        guard(sha(EVIDENCE / "m4" / k) == h, "M4 实验记录与验收时不一致")
    check_m5(EVIDENCE / "m5")
    for rel in (
        "m2/reference-receipt.json",
        "m4/model-cards.json",
        "m5/selection.json",
        "m5/switch.json",
        "m5/milestone.json",
    ):
        guard(read(home / "audit" / rel) == read(EVIDENCE / rel), "本机运行与已发布证据不一致")
    guard(native_catalog(home) == read(EVIDENCE / "m5/selection.json"), "原生模型选择与以前不符")


def inventory(home=HOME):
    check_history_inputs(home)
    cards = planned()
    decision = planned_decision()
    validate_roster(cards, decision)
    return cards, decision


def check_reproduction(home, cards):
    p = read(home / "audit/m6/reproduction.json")
    first = cards[0]
    guard(
        p["name"] == first["name"] == "M0-s17"
        and p["original"] == first["model"]
        and p["replica"] not in {r["model"] for r in cards}
        and p["dataset"] == first["dataset"]
        and p["config"] == first["config"]
        and p["source"]["commit"] == first["training_commit"]
        and p["initial"] == first["initial"]
        and p["training_images"] == 30
        and p["seed"] == 17
        and p["locked_data_present"] is False
        and p["included_as_test_model"] is False
        and p["validation_after_training"] is True
        and p["validation"]["scope"] == "validation"
        and p["validation"]["images"] == 30
        and p["validation"]["version"] == planned_decision()["validation"]
        and p["validation"]["field_content_equal"]
        and p["validation"]["scores_equal"]
        and p["all_parameters_equal"]
        and all(
            p["components"][k]["parameters"]["equal"] and p["components"][k]["steps"] == n
            for k, n in (("det", 540), ("rec", 120))
        )
        and all(sha(ROOT / k) == h for k, h in p["controller"].items()),
        "历史复训、参数或验证记录待核对",
    )
    return dict(
        model=p["original"],
        excluded_replica=p["replica"],
        binding=p["binding"],
        receipt=sha(home / "audit/m6/reproduction.json"),
    )


def manifest(cards, decision, home):
    """Only the previously signed version and split metadata are needed to seal.
    The evaluation process subsequently reconstructs that version from actual reference files.
    """
    reproduction = check_reproduction(home, cards)
    holdout = test_identity(read(EVIDENCE / "m2/reference-receipt.json"))
    guard(
        sha(home / "m5/private/release/deployments.json") == decision["deployment_sha256"],
        "部署记录已变化，请核实 M5 发布决定",
    )
    frozen = home / "m2/private/frozen"
    check = check_frozen(frozen, verify_files=False)
    guard(check["version"] == holdout["split"] and check["counts"]["test"] == 40, "测试身份变动")
    excluded = {
        r["image_id"]
        for role in ("validation", "test", "timing", "demo")
        for r in part(frozen, role)
    }
    train_allowed = {r["image_id"] for role in ("cold", "pool") for r in part(frozen, role)}
    inputs = dict(home={}, project={})

    def bind(root, path, expected=None):
        rel = path.relative_to(root).as_posix()
        dest = inputs["home" if root == home else "project"]
        if rel not in dest:
            dest[rel] = sha(safe_artifact(root, rel))
        guard(expected is None or dest[rel] == expected, "引用摘要发生变化 " + rel)

    for key in EXECUTION:
        bind(ROOT, ROOT / key)
    for path in sorted((ROOT / "locks").glob("*.txt")):
        bind(ROOT, path)
    for rel, h in PINNED.items():
        bind(ROOT, EVIDENCE / rel, h)
    for rel in (
        "m4/model-cards.json",
        "m4/R1.json",
        "m4/R2.json",
        "m4/R3.json",
        "m5/selection.json",
        "m5/benchmark.json",
        "m5/milestone.json",
        "m5/switch.json",
        "m5/variants.json",
    ):
        bind(ROOT, EVIDENCE / rel)
    for entry in INDEX["models"][:2]:
        bind(home, home / entry["path"], entry["sha256"])
    for k, h in INDEX["paddle_files"].items():
        bind(home, home / "vendor" / OCR_DIR / k, h)
    bind(home, frozen / "manifest.json")
    for k, h in check["hashes"].items():
        bind(home, frozen / "parts" / (k + ".json"), h)
    for k in (
        "m2/reference-receipt",
        "m3/frozen-recipe",
        "m4/model-cards",
        "m5/selection",
        "m5/switch",
        "m5/milestone",
        "m6/reproduction",
    ):
        bind(home, home / "audit" / (k + ".json"))
    checked = set()
    for x in cards:
        if x["device"] == "gpu":
            c = read_card(x["model"], home)
            guard(
                x["model"] == c["id"]
                and c["dataset"] == x["dataset"]
                and c["split"] == check["version"]
                and c["mode"] in ("baseline", "evolution")
                and digest(c["recipe"]) == x["config"]
                and c["initial"] == x["initial"]
                and c["source"]["commit"] == x["training_commit"]
                and c["dictionary"] == x["dictionary"]
                and c["seed"] == x["seed"]
                and {k: r["sha256"] for k, r in c["weights"].items()} == x["weights"],
                "训练三元组不一致",
            )
            reg = home / "registry/models" / c["id"]
            bind(home, reg / "card.json")
            bind(home, reg / "dict.txt", x["dictionary"])
            for w in c["weights"].values():
                bind(home, home / w["path"], w["sha256"])
            bind(
                home, home / "registry/code" / x["training_commit"] / "code.zip", x["source_sha256"]
            )
            if x["dataset"] not in checked:
                folder = home / "data/versions" / x["dataset"]
                data = verify_snapshot(folder)
                guard(
                    data["training_eligible"]
                    and data["scope"] == "training"
                    and data["stats"] == x["training"]
                    and len(data["ids"]) == 30 + 20 * x["round"]
                    and set(data["ids"]) <= train_allowed
                    and not set(data["ids"]) & excluded,
                    "训练版本的样本、来源或预算不符",
                )
                bind(home, folder / "manifest.json")
                checked.add(x["dataset"])
        elif x["mode"] != "native":
            v = load_variant(x["model"], home)
            guard(
                v["parent"] == decision["active_model"]
                and v["mode"] == x["mode"]
                and v["dictionary"] == x["dictionary"]
                and v["dataset"] == x["dataset"]
                and {k: v["files"][k]["sha256"] for k in ("det", "rec")} == x["weights"]
                and not set(v["calibration"]) & excluded
                and set(v["calibration"]) <= train_allowed,
                "压缩方案、字典或校准来源不一致",
            )
            folder = folder_for(v["id"], home)
            bind(home, folder / "variant.json")
            for f in v["files"].values():
                bind(home, folder / f["path"], f["sha256"])
    guard(len(checked) == 19, "训练版本数量不符")
    source = archive_source(home)
    bind(home, home / "registry/code" / source["commit"] / "code.zip", source["sha256"])
    return dict(
        schema=1,
        scope="locked",
        models=cards,
        policy=POLICY,
        decision=decision,
        reproduction=reproduction,
        holdout=holdout,
        evaluation_source=source,
        hashes=inputs,
    )


def anchor(home, body, key):
    """A second copy in version control keeps the public identifier independent of runtime storage."""
    guard(digest(body) == key, "封存摘要不一致")
    freeze_json(EVIDENCE / "m6/seal.json", dict(body=body, seal=key))
    confirm_anchor(home, body, key)
    return key


def confirm_anchor(home, body, key):
    public = read(safe_artifact(ROOT, "evidence/m6/seal.json"))
    guard(
        public == dict(body=body, seal=key)
        and digest(body) == key
        and body["policy"] == POLICY
        and body["holdout"] == test_identity(read(EVIDENCE / "m2/reference-receipt.json")),
        "部署、评估方案或测试清单与发布时不符",
    )
    validate_roster(body["models"], body["decision"])
