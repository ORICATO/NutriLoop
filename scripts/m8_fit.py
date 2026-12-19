"""Inspect a rejected child on its own training image without permitting deployment.

This local check cannot affect selection, trial results or the independent pilot.
It merely tracks whether the regions removed by the reviewer turn up again.
"""

from __future__ import annotations

import argparse
import json
import os

from nutri.data.freeze import sample_from
from nutri.data.snapshot import verify_snapshot
from nutri.experiment.rounds import freeze_json, read
from nutri.fields.refine import VERSION, render, resolve
from nutri.fields.types import Region
from nutri.handoff.workflow import regions_for
from nutri.service.inference import Engine
from nutri.studio.client import digest
from nutri.studio.reference import truth
from nutri.studio.supplement import prefill
from nutri.studio.timing import match
from nutri.train.pair import read_card
from scripts.assets import HOME, ROOT, sha
from scripts.bundle_contract import require
from scripts.m8_control import query
from scripts.m8_desk import PORT, STATION
from scripts.m8_intake import load_intake
from scripts.m8_trace import proof
from scripts.m8_validation import measure


def removed_regions(suggestions, approved):
    kept = {i for i, _ in match(suggestions, approved)}
    return [x for i, x in enumerate(suggestions) if i not in kept]


def box_checks(shot, approved, removed):
    hints = shot["editor"]
    n = len(match(approved, hints))
    return dict(
        raw_repeat=len(match(removed, shot["regions"])),
        suggested_repeat=len(match(removed, hints)),
        matched=n,
        extra=len(hints) - n,
        missed=len(approved) - n,
        predictions=len(hints),
        reference=len(approved),
    )


def active_data():
    result = read(ROOT / "evidence/m8/trace.json")
    receipt = proof("P07")
    require(
        result["feedback"] == [receipt]
        and result["state"] == "rejected"
        and result["published"] is False,
        "必须使用对应核准稿和已拒绝的离线子模型",
    )
    item = next(r for r in load_intake()["records"] if r["id"] == "P07")
    uid = item["sanitized_sha256"]
    state = query(PORT, "/api/queue/" + uid + "/trace")
    live = query(PORT, "/api/status")
    require(
        state["job_state"] == "rejected"
        and state["job"] == result["job"]
        and state["trained_model"] == result["trained_model"]
        and state["dataset"] == result["child_dataset"]
        and state["review_id"] == receipt["review_id"]
        and live["deployment_id"] == state["deployment"]
        and item["role"] == "feedback_candidate"
        and state["decision"] == "reviewed",
        "当前任务状态不一致",
    )
    before = query(PORT, "/api/requests/" + state["original"])
    require(
        digest(before) == state["prediction"] and before["parser_version"] == VERSION,
        "原快照变动",
    )
    work = STATION / "iterations/runs" / state["job"]
    card = read_card(state["trained_model"], work)
    dataset = work / "data/versions" / card["dataset"]
    manifest = verify_snapshot(dataset)
    require(
        uid in manifest["ids"]
        and manifest["training_eligible"]
        and manifest["scope"] == "training"
        and manifest["version"] == result["child_dataset"]
        and card["mode"] == "iteration"
        and card["strategy"] == "live"
        and card["parent_model"] == result["parent_model"],
        "仅允许对该次训练成员复查",
    )
    records = [
        json.loads(row)
        for row in (dataset / "annotations.jsonl").read_text().splitlines()
    ]
    record = next(x for x in records if x["sample"]["image_id"] == uid)
    s = sample_from(record["sample"])
    regions = regions_for(uid, record["regions"])
    labels = truth(s, regions)
    path = dataset / "images" / (uid + ".png")
    require(
        s.usage == "feedback"
        and s.source_id == "live-reviewed"
        and record["approval"]["result_sha"] == receipt["result_sha"]
        and sha(path) == uid
        and digest([f.as_record() for f in labels]) == receipt["reviewed_hash"],
        "模型训练图与核准版本不同",
    )
    return state, before, path, work, record, labels, regions


def recognize_child(key, work, path, uid):
    """Isolated CLI only. The two frameworks resolve their files after exec.

    Engine(home=...) locates the parent card, but the archived workers obtain
    their own root from the inherited environment. Never copy the rejected
    weights into the workbench registry to satisfy that lookup.
    """
    context = {"NUTRI_HOME": str(work), "YOLO_CONFIG_DIR": str(work / "cache/yolo")}
    previous = {k: os.environ.get(k) for k in context}
    try:
        os.environ.update(context)
        with Engine(key, home=work) as model:
            return model.recognize(path, uid)
    finally:
        for k, old in previous.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def main(prepare):
    state, before, path, work, record, labels, regions = active_data()
    uid = state["input"]
    approved = record["regions"]
    missing = removed_regions(before["editor"], approved)
    print(
        "unmatched original suggestions", len(missing), "approved boxes", len(approved)
    )
    if prepare:
        return
    base = work / "diagnostics"
    prediction = base / (uid + "-snapshot.json")
    if not prediction.is_file():
        observed = recognize_child(state["trained_model"], work, path, uid)
        current = render(observed)
        current["editor"] = prefill(current)
        freeze_json(
            prediction,
            dict(policy=digest(state), snapshot=current, signature=digest(current)),
        )
    cached = read(prediction)
    after = cached["snapshot"]
    require(
        cached["policy"] == digest(state)
        and after["model"] == state["trained_model"]
        and after["device"] == "gpu"
        and after["parser_version"] == VERSION
        and digest(after) == cached["signature"]
        and active_data()[0] == state,
        "诊断身份不符，不能显示",
    )

    def score(shot):
        boxes = [Region(**r) for r in shot["regions"]]
        fields = measure([(labels, resolve(boxes, raw=shot["raw"]), boxes, regions)])
        return dict(
            box_checks(shot, approved, missing),
            correct_amounts=fields["tp"],
            correct_nrv=fields["nrv_correct"],
        )

    old, new = map(score, (before, after))
    body = dict(
        published=False,
        scope="training_image_only",
        state=state,
        fields=after["fields"],
        before=old,
        after=new,
    )
    freeze_json(base / (uid + ".json"), dict(body, signature=digest(body)))
    brief = dict(
        scope=body["scope"],
        sample="P07",
        new_test_observations=0,
        used_for_admission=False,
        published=False,
        job=state["job"],
        model=after["model"],
        parent=before["model"],
        removed=len(missing),
        before=old,
        after=new,
        observation=cached["signature"],
        code=sha(ROOT / "scripts/m8_fit.py"),
    )
    freeze_json(HOME / "audit/m8/fit.json", brief)
    print("training diagnostic only", old, new)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    main(p.parse_args().prepare)
