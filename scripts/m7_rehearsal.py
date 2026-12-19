"""Rehearse with a real R1-B17 request and a separate reviewer on one approved demo.

The helper does not send any review decision. It can only propose removing a detected
duplicate. New work runs in an independent Label Studio project on loopback.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict

import requests

from nutri.experiment.rounds import freeze_json, read
from nutri.fields.types import Region
from nutri.service.api import make_app, media_app
from nutri.service.inference import Engine, editor_regions
from nutri.service.queue import FeedbackQueue
from nutri.studio.backend import serve
from nutri.studio.client import annotation_hash, digest
from nutri.studio.reference import now
from nutri.studio.server import local_studio
from nutri.studio.service import _find_project, credentials
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, ROOT, sha

PORT = 8841
DEMO = "A1866"
URL = f"http://127.0.0.1:{PORT}"
PROJECT = "NutriLoop · M7 · on-device feedback"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def draft(snap):
    require(
        snap["source"] == "demo" and snap["demo_id"] == DEMO and not snap["training_eligible"],
        "只允许已登记的演示图",
    )
    field = next((f for f in snap["fields"] if f["nutrient"] == "sodium"), None)
    require(
        field and field["status"] == "review" and "duplicate_name" in field["issues"],
        "当前版本未观察到钠名称重复，停止上报",
    )
    regs = [Region(**r) for r in snap["regions"]]
    duplicates = [r for r in regs if r.kind == "name" and r.text == "钠"]
    require(len(duplicates) == 2, "没有可核对的重复框")
    # Only a draft. The original request keeps the extra box and the unresolved sodium field.
    drop = min(duplicates, key=lambda r: (r.detection_confidence or 0, -r.width))
    return [asdict(r) for r in editor_regions([r for r in regs if r != drop])]


def check_feedback(ticket, again):
    require(
        ticket["task_id"]
        and ticket["task_id"] == again["task_id"]
        and ticket["reports"] == again["reports"] == 1
        and again["duplicate"] is True,
        "反馈未按相同事件号合并",
    )


class Pilot:
    def __init__(self):
        row = read(ROOT / "evidence/m5/milestone.json")
        self.model_id = row["active_model"]
        self.deployment_id = row["active_id"]
        self.device = "gpu"
        self.metrics = dict(seed=17, runs=[])

    def __call__(self, path, uid):
        with Engine(self.model_id, home=HOME) as net:
            r = net.recognize(path, uid)
            return dict(
                r,
                deployment_id=self.deployment_id,
                dataset=net.card["dataset"],
                weights={k: w["sha256"] for k, w in net.card["weights"].items()},
                profile_label="R1-B · 17 · 原生",
                release_mode="native",
                source_commit=net.card["source"]["commit"],
            )


def submit_demo(cli, q):
    intent = HOME / "audit/m7/rehearsal-intent.json"
    if intent.exists():
        orig = read(intent)
        shot = q.prediction(orig["request_id"])
        require(digest(shot) == orig["prediction"], "原始快照变动")
    else:
        response = cli.post(URL + "/api/recognize", data={"demo_id": DEMO}, timeout=180)
        response.raise_for_status()
        shot = response.json()
        draft(shot)
        orig = dict(
            request_id=shot["request_id"],
            prediction=digest(shot),
            event_id=digest(["M7", shot["request_id"], DEMO]),
            actor="AI",
            sample=shot["image_sha256"],
        )
        freeze_json(intent, orig)
    uid = orig["sample"]
    suggested = draft(shot)
    event = dict(
        correct=False,
        request_id=orig["request_id"],
        event_id=orig["event_id"],
        error_type="box",
        correction="同一行出现两个钠名称框，含量和 NRV% 未匹配，请对照原图核准。",
    )

    def report():
        resp = cli.post(URL + "/api/feedback", json=event, timeout=100)
        resp.raise_for_status()
        return resp.json()

    first = report()
    retry = report()
    check_feedback(first, retry)
    if first["state"] == "submitted":
        q.suggest(uid, suggested)
    else:
        require(first["state"] == "reviewed", "请先同步平台的待处理事项")
    return uid


def inspect(q, uid):
    ticket = q.details(uid)
    t = ticket["ticket"]
    shot = ticket["original"]
    event = read(HOME / "audit/m7/rehearsal-intent.json")
    task = q.client.task(t["task_id"])
    require(
        len(ticket["events"]) == 1
        and ticket["events"][0]["event_id"] == event["event_id"]
        and task["data"]["snapshot_digest"] == digest(shot) == event["prediction"]
        and task["data"]["source"] == "demo"
        and task["data"]["image_id"] == uid
        and q.image_path(uid).is_file()
        and not shot["training_eligible"],
        "上报来源或原预测不可追溯",
    )
    result = dict(
        when=now(),
        identity="M7",
        source="demo",
        image=DEMO,
        sample=uid,
        project=t["project_id"],
        task=t["task_id"],
        request=shot["request_id"],
        event_digest=digest(event["event_id"]),
        actor="AI",
        device=shot["device"],
        model=shot["model"],
        deployment=shot["deployment_id"],
        prediction=digest(shot),
        initial_regions=len(shot["regions"]),
        reason="duplicate_name",
        field="sodium",
        deduplicated=t["reports"] == 1,
        reported=1,
        stats=q.stats(),
        status=t["state"],
        revision=t["revision"],
        training_eligible=False,
    )
    if t["state"] == "reviewed":
        (label,) = [x for x in task["annotations"] if not x.get("was_cancelled")]
        decision = ticket["history"][-1]
        require(
            decision["actor"] == "01"
            and decision["revision"] + 1 == t["revision"]
            and decision["outcome"] == "reviewed"
            and decision["annotation_id"] == label["id"]
            and decision["result_sha"] == annotation_hash(label)
            and label["completed_by"],
            "真实复核与平台回执不一致",
        )
        result.update(
            reviewer="01",
            annotation=label["id"],
            result_sha=decision["result_sha"],
            verified_public_api=True,
            reviewed_at=decision["stamp"],
        )
    return result


def main():
    os.umask(0o077)
    area = HOME / "audit/m7"
    area.mkdir(parents=True, exist_ok=True)
    guard = read(area / "bootstrap.json")
    p = HOME / "m7/demo" / (DEMO + ".png")
    require(
        guard["stage"] == "m7-pilot"
        and guard["demo"] == sha(p)
        and not (HOME / "evaluation").exists(),
        "只对独立演示工作区开放",
    )
    root = HOME / "m7/private"
    identity = credentials(root / "studio")
    with local_studio(
        root / "studio/local", PORT + 1, credentials=(identity["token"], identity["password"])
    ) as client:
        _find_project(client, PROJECT)
        q = FeedbackQueue(
            root / "feedback", client, bytes.fromhex(identity["media"]), media_port=PORT + 2
        )
        app = make_app(q, Pilot(), {DEMO: (None, p)}, blocked=set(), port=PORT)
        with (
            serve(media_app(q, PORT + 2, studio_port=PORT + 1), PORT + 2),
            serve(app, PORT),
            requests.Session() as cli,
        ):
            cli.trust_env = False
            cli.headers.update(Origin=URL)
            u = submit_demo(cli, q)
            state = None
            while not (area / "end-review").exists():
                current = q.ticket(u)["state"]
                if current != state:
                    proof = inspect(q, u)
                    atomic_json(area / "review.json", proof)
                    print(current, URL + "/review/" + u, proof["task"], flush=True)
                    state = current
                time.sleep(2)


if __name__ == "__main__":
    main()
