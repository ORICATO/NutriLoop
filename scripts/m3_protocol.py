"""Independently verify cold submissions and run the real warm pair via the ML protocol.
No form is submitted, corrected or approved by this command.
"""

import json
import os
import secrets
import sys
import tempfile
import time
from contextlib import nullcontext
from statistics import mean

import requests

from nutri.fields.types import Region
from nutri.handoff.workflow import regions_for
from nutri.service.inference import Engine, images_for
from nutri.service.queue import FeedbackQueue
from nutri.studio.backend import make_backend, serve
from nutri.studio.client import Studio, annotation_hash, digest
from nutri.studio.codec import encode
from nutri.studio.cold import stage_dir
from nutri.studio.reference import now
from nutri.studio.server import local_studio
from nutri.studio.service import credentials
from nutri.train.supervise import atomic_json
from scripts.assets import HOME, sha
from scripts.doctor import available


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prediction_callback(engine, uid):
    def predict(image):
        result = engine.recognize(image, uid)
        regs = [Region(**r) for r in result["editor"]]
        return regs, mean(r.detection_confidence for r in regs) if regs else 0.0

    return predict


def api_prediction(uid, raw, width, height):
    # Reproduce the actual pixel -> percentage mapping in entries_for/provision_batch.
    # Decoding rounds pixel edges to six decimals before the platform upload.
    from nutri.studio.codec import decode

    return encode(decode(uid, raw, width, height), width, height)


def verify_submitted(home):
    """Check the original predictions AND the final 01 signs separately."""
    base = stage_dir(home, "start").parent / "studio"
    auth = credentials(base)
    counts = {}
    with local_studio(
        base / "local-instance", 18812, credentials=(auth["token"], auth["password"])
    ) as client:
        for stage in ("start", "prefill", "timing"):
            root = stage_dir(home, stage)
            mapping = json.loads((root / "task-map.json").read_text())
            client.project_id = mapping["project_id"]
            reviews = json.loads((root / "reviewed.json").read_text())
            client.reviews = {r["approval"]["task_id"]: r["approval"] for r in reviews}
            saved = client.export_reviewed(client.project_id)
            require(len(saved) == len(mapping["tasks"]) == len(reviews), "复核导出不完整")
            counts[stage] = len(saved)
            if stage != "prefill":
                continue
            prediction = json.loads((root / "predictions.json").read_text())
            dims = {
                r["sample"]["image_id"]: (r["sample"]["width"], r["sample"]["height"])
                for r in reviews
            }
            nonempty = 0
            for obj in saved:
                uid = obj["data"]["image_id"]
                raw = prediction["predictions"][uid]["result"]
                task = client.task(obj["task_id"])
                preds = task.get("predictions", [])
                if raw:
                    require(
                        len(preds) == 1
                        and preds[0]["result"] == api_prediction(uid, raw, *dims[uid])
                        and preds[0]["model_version"] == prediction["model"],
                        "起步预测发生变化",
                    )
                    nonempty += 1
                else:
                    require(not any(p.get("result") for p in preds), "空预测被替换")
            counts["prefill_with_regions"] = nonempty
    return counts


def live_warm(home=HOME):
    """Check the real inference route on a disposable project with no answer or training export."""
    summary = json.loads((home / "audit/m3/initial-predictions.json").read_text())
    version = summary["model"]
    images = images_for("prefill", home)
    uid = next(iter(images))
    s, path = images[uid]
    address = "http://127.0.0.1:18813"
    exports = verify_submitted(home)
    with tempfile.TemporaryDirectory(dir=home / "m3") as temp, Engine(version, home=home) as net:
        entries = {uid: (path, prediction_callback(net, uid), 0.0)}
        app = make_backend(
            entries,
            version=version,
            secret=secrets.token_bytes(32),
            base=address,
            studio_port=18812,
        )
        http = requests.Session()
        http.trust_env = False
        from pathlib import Path

        with serve(app, 18813), local_studio(Path(temp), 18812, connect_local_ml=True) as client:
            pid = client.create_project("NutriLoop warm pair protocol verification")
            data = dict(
                image_id=uid, image=app.state.media_url(uid), scope="training_batch_protocol_only"
            )
            (tid,) = client.import_tasks([{"data": data}])
            require(
                http.get(address + "/health", timeout=12).json()["model_version"] == version,
                "健康检查版本不符",
            )
            http.post(address + "/setup", json={"project": pid}, timeout=12).raise_for_status()
            notice = None
            linked = "linked"
            try:
                item = client.call(
                    "POST", "/api/ml/", json=dict(url=address, project=pid, title="M3 warm pair")
                )
                client.call("POST", f"/api/ml/{item['id']}/predict", json={})
            except (RuntimeError, ValueError, requests.RequestException) as exc:
                notice = type(exc).__name__
            clients = client.call("GET", "/api/ml/", params={"project": pid})
            states = [
                i["state"]
                for i in clients
                if i["project"] == pid and i["url"].rstrip("/") == address
            ]
            task = client.task(tid)
            for _ in range(16):
                if task.get("predictions"):
                    break
                time.sleep(0.25)
                task = client.task(tid)
            if not task.get("predictions"):
                linked = "public_prediction_api"
                result = http.post(
                    address + "/predict", json={"tasks": [{"data": data}]}, timeout=60
                )
                result.raise_for_status()
                prediction = result.json()["results"][0]
                client.call("POST", "/api/predictions/", json={"task": tid, **prediction})
                task = client.task(tid)
            require(
                not task["annotations"] and app.state.requests["predict"] > 0,
                "预测协议未调用或生成了伪标注",
            )
            prediction = task["predictions"][0]
            expected = json.loads((stage_dir(home, "prefill") / "predictions.json").read_text())[
                "predictions"
            ][uid]
            require(
                prediction["model_version"] == version and bool(prediction["result"]),
                "模型或预测无效",
            )
            from nutri.studio.codec import decode

            a = decode(uid, prediction["result"], s.width, s.height)
            b = decode(uid, expected["result"], s.width, s.height)
            observed = {r.region_id: r for r in a}
            require(set(observed) == {r.region_id for r in b}, "重放区域不一致")
            drift = max(abs(x - y) for r in b for x, y in zip(observed[r.region_id].box, r.box))
            require(
                drift <= 1
                and all(
                    observed[r.region_id].text == r.text and observed[r.region_id].kind == r.kind
                    for r in b
                ),
                "新旧预测无法对齐",
            )
            receipt = dict(
                when=now(),
                protocol=linked,
                version=version,
                synthetic_labels=0,
                real_inference=True,
                private_project=True,
                platform_states=states,
                registration_notice=notice,
                requests=app.state.requests,
                matched_regions=len(a),
                coordinate_error_px=drift,
                approved_export_counts=exports,
                original_predictions_preserved=True,
            )
            atomic_json(home / "audit/m3/protocol.json", receipt)
            print(receipt)
        http.close()


def review_binding(ticket, approval):
    """The latest decision must cover the most recent event on this ticket."""
    return bool(
        approval
        and ticket["state"] == "reviewed"
        and approval["actor"] == "01"
        and approval["revision"] + 1 == ticket["revision"]
        and approval["annotation_id"]
        and approval["result_sha"]
    )


def feedback_check(home=HOME):
    """Reconcile the one documented demonstration through the public API."""
    folder = home / "m3/private/workbench"
    auth = credentials(folder / "studio")
    loc = home / "audit/m3"
    e = json.loads((loc / "feedback-trace.json").read_text())
    deployment = json.loads((loc / "workbench.json").read_text())
    manager = (
        local_studio(
            folder / "studio/local-instance", 8812, credentials=(auth["token"], auth["password"])
        )
        if available(8812)
        else nullcontext()
    )
    with manager:
        client = Studio("http://127.0.0.1:8812", auth["token"], deployment["project"])
        try:
            queue = FeedbackQueue(folder / "feedback", client, bytes.fromhex(auth["media"]))
            uid = e["image_sha256"]
            data = queue.details(uid)
            job = data["ticket"]
            original = data["original"]
            platform = client.task(e["task_id"])
            require(
                job["task_id"] == platform["id"]
                and platform["data"]["snapshot_digest"] == digest(original)
                and any(r["event_id"] == e["event_id"] for r in data["events"])
                and sha(queue.image_path(uid)) == uid
                and e["request_id"] == original["request_id"]
                and original["source"] == e["source"] == "demo"
                and original["training_eligible"] is False
                and original["deployment_id"] == e["deployment_id"]
                and original["model"] == e["model"],
                "回流任务、来源或快照不一致",
            )
            before = encode(
                regions_for(uid, original["editor"]), original["width"], original["height"]
            )
            require(
                len(platform["predictions"]) == 1
                and platform["predictions"][0]["result"] == before,
                "原始预测无法回读",
            )
            record = dict(
                e,
                checked_at=now(),
                project_id=client.project_id,
                platform_task_verified=True,
                source_prediction_preserved=True,
                final_status=job["state"],
                ticket_revision=job["revision"],
                event_count=job["reports"],
                status_count=queue.stats(),
                human_approved=False,
            )
            if job["state"] == "reviewed":
                with queue.db() as db:
                    approval = db.execute("SELECT * FROM decisions WHERE uid=?", (uid,)).fetchone()
                require(review_binding(job, approval), "本机回流记录已变化，需重新确认")
                require(
                    any(
                        h["revision"] == approval["revision"]
                        and h["reports"] == job["reports"]
                        and h["result_sha"] == approval["result_sha"]
                        for h in data["history"]
                    ),
                    "反馈历史与当前复核不符",
                )
                actual = next(
                    (a for a in platform["annotations"] if a["id"] == approval["annotation_id"]),
                    None,
                )
                require(
                    approval["actor"] == "01"
                    and actual
                    and actual["task"] == job["task_id"]
                    and not actual["was_cancelled"]
                    and annotation_hash(actual) == approval["result_sha"]
                    and actual["result"] == json.loads(approval["intent"]),
                    "人工修订与平台不一致",
                )
                record.update(
                    human_approved=True,
                    reviewer=approval["actor"],
                    annotation_sha256=approval["result_sha"],
                    revised=actual["result"] != before,
                )
            require(queue.ticket(uid) == job, "核验期间收到新反馈，请重试")
            atomic_json(loc / "feedback-verified.json", record)
            print(
                "Feedback",
                record["final_status"],
                "public API verified",
                record["platform_task_verified"],
                "approved",
                record["human_approved"],
            )
            return record
        finally:
            client.http.close()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["warm"]:
        live_warm()
    elif sys.argv[1:] == ["feedback"]:
        feedback_check()
    else:
        raise SystemExit("请指定 warm 或 feedback")
