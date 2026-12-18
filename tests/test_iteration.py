"""A suggestion is not a label. Model updates require a current platform-backed decision."""

from __future__ import annotations

from dataclasses import asdict
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image


def make(tmp_path, five, source="live_unverified"):
    from test_feedback import event, prediction, queue_case

    from nutri.service.iteration import Iterations, Protection
    from nutri.studio.codec import link_rows

    q, ls = queue_case(tmp_path / "feedback")
    b = BytesIO()
    Image.new("RGB", (350, 250), "teal").save(b, format="PNG")
    item = q.record_prediction(b.getvalue(), prediction(), source=source)
    uid = item["image_sha256"]
    q.record_feedback(event(item))
    body = dict(
        uid=uid,
        revision=1,
        operator="01",
        confirmed=True,
        regions=[dict(asdict(r), image_id=uid) for r in link_rows(five)],
    )
    model = SimpleNamespace(state=lambda: dict(model="m", mode="native", id="D1"))
    protected = Protection(set(), set(), set())
    it = Iterations(q, model, tmp_path / "updates", protected)
    return q, it, ls, body, item


def test_only_a_human_verified_new_product_can_feed_training(tmp_path, five):
    from nutri.data.sources import product_hash

    q, it, ls, body, item = make(tmp_path, five)
    uid = body["uid"]
    assert it.options()["auto_queue"] is False and it.options()["threshold"] == 10
    assert not it.options()["auto_publish"]
    assert not it.available()
    with pytest.raises(ValueError):
        it.register(uid, 1, "12345678", True)
    with pytest.raises(ValueError):
        it.start_iteration([uid])
    q.review(uid, body)
    with pytest.raises(ValueError):
        it.register(uid, 2, "12345678", False)
    it.protected.products.add(product_hash("00000012345678"))
    with pytest.raises(ValueError):
        it.register(uid, 2, "12345678", True)
    it.protected.products.clear()
    it.protected.digests.add(uid)
    with pytest.raises(ValueError):
        it.register(uid, 2, "12345678", True)
    it.protected.digests.clear()
    saved = it.register(uid, 2, "12345678", True)
    rid = saved["review_id"]
    assert it.register(uid, 2, "12345678", True)["review_id"] == rid
    assert it.available()[0]["review_id"] == rid
    with pytest.raises(ValueError):
        it.start_iteration([rid], auto_publish=True)
    with pytest.raises(ValueError):
        it.start_iteration([rid, rid])
    job = it.start_iteration([rid])
    assert it.start_iteration([rid]) == job
    assert not it.available()
    row = it.get(job)
    assert row["state"] == "queued" and row["auto_publish"] is False and not row["gpu_started"]
    assert it.get(job)["parent"] == "m"
    assert it.get(job)["count"] == 1
    assert it.confirm(job)[0]["result_sha"] == saved["result_sha"]
    ls.rows[0]["annotations"][0]["was_cancelled"] = True
    with pytest.raises(ValueError):
        it.confirm(job)


def test_demo_feedback_is_excluded_even_after_real_review(tmp_path, five):
    q, it, ls, body, _ = make(tmp_path, five, "demo")
    q.review(body["uid"], body)
    with pytest.raises(ValueError):
        it.register(body["uid"], 2, "12345678", True)
    assert not it.available() and it.on_sync() is None


def test_reopened_or_unregistered_samples_cannot_be_used(tmp_path, five):
    from test_feedback import event

    q, it, _, body, item = make(tmp_path, five)
    q.review(body["uid"], body)
    rec = it.register(body["uid"], 2, "12345678", True)
    q.record_feedback(event(item, 2))
    assert not it.available()
    with pytest.raises(ValueError):
        it.start_iteration([rec["review_id"]])


def test_night_threshold_can_only_queue_one_job_and_consumed_rows_cannot_restart(tmp_path, five):
    from nutri.service.iteration import Iterations

    q, it, ls, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    rid = it.register(body["uid"], 2, "12345678", True)["review_id"]
    assert it.on_sync() is None
    it.configure(auto_queue=True, threshold=1, auto_publish=False)
    job = it.on_sync()
    assert it.on_sync() is None and len(it.list()) == 1
    assert not it.get(job)["gpu_started"] and it.get(job)["state"] == "queued"
    it.transition(job, "building")
    assert it.start_iteration([rid]) == job and it.on_sync() is None
    it.transition(job, "training", gpu_started=True)
    it.transition(job, "validating")
    it.finish(job, dict(model="child", dataset="v", gate={"passed": False, "reasons": ["failed"]}))
    assert it.get(job)["state"] == "rejected"
    replacement = Iterations(q, it.model, it.root, it.protected)
    assert replacement.ingested() == 1 and not replacement.available()
    assert replacement.on_sync() is None
    with pytest.raises(ValueError):
        replacement.start_iteration([rid])
    assert len(replacement.list()) == 1


def test_iteration_api_cannot_inject_labels_or_launch_automatically(tmp_path, five):
    from fastapi.testclient import TestClient

    from nutri.service.api import make_app

    q, it, ls, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    base = "http://127.0.0.1:8811"
    with TestClient(make_app(q, it.model, {}, blocked=set(), iterations=it), base_url=base) as c:
        assert c.post("/api/iterations", json={}).status_code == 403
        c.headers["Origin"] = base
        assert c.post("/api/iterations", json={"review_ids": [], "truth": "xxx"}).status_code == 422
        out = c.post(
            "/api/iteration-reviews",
            json={"uid": body["uid"], "revision": 2, "product": "12345678", "confirmed": True},
        )
        assert out.status_code == 200
        rid = out.json()["review_id"]
        job = c.post("/api/iterations", json=dict(review_ids=[rid])).json()
        assert job["state"] == "queued" and not job["gpu_started"]
        assert c.get("/api/iterations/" + job["id"]).json() == job
        assert c.get("/api/iterations").json()["jobs"] == [job]
        assert c.get("/api/iterations").json()["rehearsal"] is None
        assert c.get("/api/iterations/" + job["id"]).json()["progress"] == []
        assert (
            c.post(
                "/api/iterations/settings",
                json={"auto_queue": True, "auto_publish": False, "threshold": 10},
            ).status_code
            == 200
        )
        assert c.get("/api/iterations").json()["settings"]["auto_queue"] is True


def test_review_route_is_bound_to_the_addressed_upload(tmp_path, five):
    from fastapi.testclient import TestClient

    from nutri.service.api import make_app

    q, it, ls, body, _ = make(tmp_path, five)
    base = "http://127.0.0.1:8811"
    with TestClient(
        make_app(q, it.model, {}, blocked=set(), iterations=it), base_url=base
    ) as client:
        client.headers["Origin"] = base
        assert (
            client.post("/api/review/unrelated/review", json=dict(body, accept=True)).status_code
            == 422
        )
        assert q.ticket(body["uid"])["state"] == "submitted" and not ls.rows[0]["annotations"]


def test_startup_failure_does_not_imply_a_gpu_step(tmp_path, five):
    from nutri.studio.client import digest
    from nutri.train.supervise import atomic_json

    q, it, *_ = make(tmp_path, five)
    parent = it.root / "runs" / "x"
    identity = {"recipe": {"det": {"baseline_steps": 540}, "rec": {"baseline_steps": 120}}}
    job = {"id": "x", "gpu_started": True, "state": "training"}
    atomic_json(parent / "contract.json", {"identity": identity})
    assert it.describe_job(job)["gpu_started"] is False
    atomic_json(
        parent / "audit/m4-training-window.json", {"binding": digest(identity), "state": "active"}
    )
    assert it.describe_job(job)["gpu_started"] is True
