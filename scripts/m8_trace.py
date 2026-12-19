"""Read-only audit of a real, authorised supplemental-image iteration.

It never posts feedback, edits annotations, supplies consent, queues training
or deploys a candidate. A rejection with complete evidence is a valid outcome.
"""

from __future__ import annotations

import argparse
from collections import Counter

from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.types import NUTRIENTS
from nutri.release.gate import admit
from nutri.release.registry import native_row
from nutri.studio.client import digest
from nutri.train.pair import read_card
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_control import query
from scripts.m8_desk import BENCH, PORT, STATION, additional_guard
from scripts.m8_groups import group_guard
from scripts.m8_intake import load_intake
from scripts.m8_validation import assess, guard


def validated(sample, item, trail, comparison, shot):
    require(
        sample["role"] == "feedback_candidate"
        and sample["id"] == item["supplement_id"] == shot["supplement_id"]
        and item["state"] == trail["decision"] == "reviewed"
        and shot["source"] == item["source"] == trail["source"] == "live_unverified"
        and shot["image_sha256"]
        == item["uid"]
        == trail["input"]
        == sample["sanitized_sha256"]
        and shot["original_digest"] == sample["sha256"]
        and shot["masked_regions"] == 0
        and shot["request_id"]
        == item["first_request"]
        == trail["original"]
        == comparison["first_request"]
        and trail["reviewer"] == comparison["reviewer"] == "01"
        and trail["task"] == item["task_id"]
        and trail["project"]
        and trail["result_sha"]
        and trail["model"] == shot["model"]
        and trail["deployment"] == shot["deployment_id"]
        and digest(shot) == trail["prediction"]
        and trail["revision"] == item["revision"]
        and trail["reports"] == len(comparison["events"]) == item["reports"] > 0,
        "来源、独立核准、上报次数或原预测版本不符",
    )
    approved = comparison["approved"]
    require(
        approved
        and [x["nutrient"] for x in approved] == list(NUTRIENTS)
        and all(x["status"] == x["reference_status"] == "ok" for x in approved),
        "缺少平台核准的同图五项原文",
    )
    types = Counter(t for e in comparison["events"] for t in e["error_types"])
    require(
        types and comparison["events"][0]["request_id"] == trail["original"],
        "缺少实际反馈事件",
    )
    keys = (
        "model",
        "deployment",
        "original",
        "prediction",
        "reports",
        "project",
        "task",
        "revision",
        "result_sha",
        "review_id",
        "job",
    )
    return dict(
        {k: trail.get(k) for k in keys},
        sample=sample["id"],
        source="team_photo",
        types=dict(types),
        reviewer="01",
        reviewed_hash=digest(approved),
        parser=shot.get("parser_version", "v1"),
    )


def proof(sample_id):
    data = load_intake()
    sample = next((s for s in data["records"] if s["id"] == sample_id), None)
    require(sample and sample["role"] == "feedback_candidate", "未授权的反馈样本")
    items = [
        r
        for r in query(PORT, "/api/queue")["items"]
        if r["uid"] == sample["sanitized_sha256"]
    ]
    require(
        len(items) == 1 and items[0]["state"] == "reviewed", "尚无已核准的唯一回流任务"
    )
    row = items[0]
    base = "/api/queue/" + row["uid"]
    trail = query(PORT, base + "/trace")
    compare = query(PORT, base + "/comparison")
    snap = query(PORT, "/api/requests/" + row["first_request"])
    return validated(sample, row, trail, compare, snap)


def check_job(job, proofs):
    require(
        proofs
        and job["auto_publish"] is False
        and len(proofs) == job["count"] == len(job["reviews"])
        and set(job["reviews"]) == {t["review_id"] for t in proofs}
        and all(
            t["review_id"]
            and job["parent"] == t["model"]
            and job["deployment"] == t["deployment"]
            and t["job"] == job["id"]
            for t in proofs
        ),
        "回流任务与核准、父模型或手动发布保护不匹配",
    )


def audit(samples):
    from nutri.experiment.evaluate import validation_reference
    from scripts.m8_groups import factors, groups

    rows = [proof(u) for u in sorted(samples)]
    require(bool(rows) and rows[0]["job"], "尚未登记或创建迭代")
    entry = query(PORT, "/api/iterations/" + rows[0]["job"])
    check_job(entry, rows)
    require(
        entry["state"] in ("candidate", "rejected"),
        "仅保存正式训练验证完成且尚未发布的决定",
    )
    approval = read(ROOT / "evidence/m5/selection.json")
    require(
        entry["parent"] == approval["parent"]
        and query(PORT, "/api/status")["deployment_id"] == entry["deployment"],
        "只接受原父部署上创建的首次真实反馈",
    )
    home = STATION / "iterations/runs" / entry["id"]
    contract = read(home / "contract.json")
    ident = contract["identity"]
    trained = read_card(entry["trained"], home)
    before = read_card(entry["parent"], HOME)
    child = verify_snapshot(home / "data/versions" / trained["dataset"])
    parent = verify_snapshot(HOME / "data/versions" / before["dataset"])
    selected = {r["id"]: r for r in load_intake()["records"] if r["id"] in samples}
    added = {r["sanitized_sha256"] for r in selected.values()}
    require(
        not ident["isolated"]
        and trained["binding"] == digest(ident)
        and trained["strategy"] == "live"
        and trained["parent_model"] == entry["parent"]
        and trained["dataset"] == entry["dataset"] == child["version"]
        and trained["review_digest"] == entry["receipt"]
        and child["parent"] == before["dataset"]
        and child["training_eligible"]
        and len(parent["ids"]) == 50
        and len(child["ids"]) == 50 + len(added)
        and set(child["ids"]) == set(parent["ids"]) | added
        and child["stats"]["sources"] == {"off-aws": 50, "live-reviewed": len(added)},
        "训练子集、人工来源或代码绑定有误",
    )
    components = {}
    for k in ("det", "rec"):
        w = trained["weights"][k]
        profile = w["profile"]
        require(
            profile["device"] == "gpu:0"
            and profile["steps"] == trained["recipe"][k]["baseline_steps"]
            and profile["changed_parameters"] > 0,
            "新权重没有按配方完成训练",
        )
        components[k] = dict(
            steps=profile["steps"],
            changed_parameters=profile["changed_parameters"],
            sha256=w["sha256"],
            bytes=w["bytes"],
            curve=w["trace_sha256"],
        )
    folder = home / "runs/m3" / trained["binding"] / "validation"
    result = entry["result"]
    receipt = read(folder / "metrics.json")
    validated_info = read(home / "validated.json")
    require(
        receipt["scope"] == "validation"
        and receipt["images"] == 30
        and receipt["version"] == approval["validation"]
        and receipt["model"] == trained["id"]
        and sha(folder / "metrics.json") == validated_info["metrics"]
        and sha(folder / "predictions.json")
        == receipt["outputs_sha256"]
        == validated_info["predictions"],
        "验证依据不完整",
    )
    raw = read(folder / "predictions.json")
    _, refs, _ = validation_reference(HOME)
    struct = result["structured"]
    recomputed = assess(raw, refs, ("full",))["full"]
    current = struct["score"]
    old = struct["previous"]
    accepted = read(BENCH)["ablation"]["full"]
    require(
        all(current[k] == v for k, v in recomputed.items())
        and all(old[k] == v for k, v in accepted.items())
        and native_row(trained, receipt) == result["metrics"],
        "复算验证指标不符",
    )
    sub = struct["conditions"]
    require(
        sub["score"] == groups(raw, refs, factors())["full"]
        and sub["previous"]
        == read(ROOT / "evidence/m8/groups.json")["diagnostic"]["full"],
        "分组复核不符",
    )
    m0 = approval["native"][entry["parent"]]
    first = admit(result["metrics"], m0, approval["limits"])
    second = guard(old, current)
    third = group_guard(sub["previous"], sub["score"])
    final = additional_guard(additional_guard(first, second), third)
    require(
        final == result["gate"]
        and (entry["state"] == "candidate") == final["passed"]
        and all(proof(r["sample"]) == r for r in rows),
        "准入决定或复核版本发生变化",
    )
    public = dict(
        scope="validation",
        feedback=rows,
        source="local_human_feedback",
        selection="reported_error",
        job=entry["id"],
        parent_model=before["id"],
        trained_model=trained["id"],
        deployment=entry["deployment"],
        parent_dataset=parent["version"],
        child_dataset=child["version"],
        parent_images=50,
        child_stats=child["stats"],
        source_commit=trained["source"]["commit"],
        recipe_sha256=digest(trained["recipe"]),
        weights=components,
        validation=receipt["version"],
        predictions_sha256=receipt["outputs_sha256"],
        metrics_sha256=sha(folder / "metrics.json"),
        field_f1_before=m0["field_f1"],
        field_f1_after=result["metrics"]["field_f1"],
        map50=receipt["map50"],
        text_accuracy=receipt["text"]["accuracy"],
        before=old,
        after=current,
        group_checks=third,
        gate=final,
        published=False,
        state=entry["state"],
        code=sha(ROOT / "scripts/m8_trace.py"),
    )
    freeze_json(HOME / "audit/m8/trace.json", public)
    return public


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples", nargs="+", choices=("P02", "P07", "P08"))
    p.add_argument("--completed", action="store_true")
    opt = p.parse_args()
    if opt.completed:
        out = audit(opt.samples)
        print(
            out["state"],
            out["parent_images"],
            out["child_stats"]["images"],
            out["gate"],
        )
    else:
        for u in opt.samples:
            x = proof(u)
            print(
                u,
                x["task"],
                x["revision"],
                x["types"],
                "registered",
                bool(x["review_id"]),
            )
