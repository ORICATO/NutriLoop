"""Boundary cases for outages, revoked decisions, publication and feedback idempotency."""

from __future__ import annotations

import pytest


def test_offline_studio_cannot_hide_jobs_or_authorize_a_new_run(tmp_path, five):
    from fastapi.testclient import TestClient
    from test_iteration import make

    from nutri.service.api import make_app

    q, it, ls, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    rid = it.register(body["uid"], 2, "A", True)["review_id"]
    key = it.start_iteration([rid])
    it.transition(key, "cancelled")

    def unavailable(*args, **kwargs):
        raise ConnectionError("fixture offline")

    ls.task = unavailable
    ls.call = unavailable
    url = "http://127.0.0.1:8811"
    with TestClient(
        make_app(q, it.model, {}, blocked=set(), iterations=it),
        base_url=url,
        raise_server_exceptions=False,
    ) as c:
        c.headers["Origin"] = url
        page = c.get("/api/iterations")
        assert page.status_code == 200
        x = page.json()
        assert x["jobs"][0]["id"] == key and x["jobs"][0]["state"] == "cancelled"
        assert x["settings"] == it.options() and not x["platform_ready"] and not x["available"]
        assert c.post("/api/iterations", json=dict(review_ids=[rid])).status_code == 503
        assert len(it.list()) == 1


def test_manual_promotion_and_restart_reconcile_once_even_after_rollback(tmp_path, five):
    from fastapi.testclient import TestClient
    from test_iteration import make

    from nutri.service.api import make_app
    from nutri.service.iteration import Iterations

    q, it, _, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    rid = it.register(body["uid"], 2, "A", True)["review_id"]
    key = it.start_iteration([rid])
    it.transition(key, "building")
    it.transition(key, "training")
    it.transition(key, "validating", trained="child")
    it.finish(key, dict(model="child", gate={"passed": True, "reasons": []}))
    original = dict(id="D1", model="parent", action="initial")
    published = dict(id="D2", model="child", action="promote", gate={"passed": True})
    records = [original]

    def promote(model, expected):
        assert (model, expected) == ("child", "D1")
        records.append(published)
        return published

    it.model.promote = promote
    it.model.catalog = lambda: dict(history=records)
    url = "http://127.0.0.1:8811"
    with TestClient(make_app(q, it.model, {}, blocked=set(), iterations=it), base_url=url) as c:
        c.headers["Origin"] = url
        assert (
            c.post("/api/deploy", json=dict(model_id="child", expected_id="D1")).status_code == 200
        )
        current = c.get("/api/iterations/" + key).json()
        assert current["state"] == "published" and current["installed"] == "D2"
    records.extend([dict(id="D3", model="parent", action="rollback"), dict(published, id="D4")])
    # Simulate a process ending after pointer persistence but before the task's journal update.
    with it.db() as db:
        pending = db.execute("SELECT entry FROM journal WHERE state='candidate'").fetchone()[0]
        db.execute("UPDATE jobs SET payload=? WHERE id=?", (pending, key))
        db.execute("DELETE FROM journal WHERE state='published'")
    for _ in range(2):
        it = Iterations(q, it.model, it.root, it.protected)
        assert it.get(key)["state"] == "published" and it.get(key)["installed"] == "D2"
    with it.db() as db:
        assert db.execute("SELECT COUNT(*) FROM journal WHERE state='published'").fetchone()[0] == 1


@pytest.mark.parametrize("case", ["unresolved", "revoked", "excluded", "corrected", "new_incident"])
def test_next_version_never_reuses_an_obsolete_inherited_review(tmp_path, five, case):
    import json
    from dataclasses import asdict, replace
    from io import BytesIO

    from PIL import Image
    from test_feedback import event, prediction
    from test_iteration import make
    from test_snapshot import fixture

    from nutri.data.snapshot import _write, verify_snapshot
    from nutri.service.evolve import child_snapshot
    from nutri.studio.client import digest

    q, it, ls, body, first = make(tmp_path, five)
    sample = fixture(tmp_path, five)
    s = replace(sample.sample, usage="cold")
    a = dict(
        image_id=s.image_id,
        usage=s.usage,
        operator="02",
        reviewer="01",
        decision="approved",
        regions_sha256=digest(
            [asdict(r) for r in sorted(sample.regions, key=lambda r: r.region_id)]
        ),
    )
    cold = _write(None, [replace(sample, sample=s, approval=a)], home=tmp_path, training=True)
    uid = body["uid"]
    q.review(uid, body)
    rid = it.register(uid, 2, "A", True)["review_id"]
    k = it.start_iteration([rid])
    it.transition(k, "building")
    first_data, budget = child_snapshot(
        it, it.get(k), {"dataset": cold.version}, tmp_path / "v1", tmp_path
    )
    it.transition(k, "training", budget=budget, dataset=first_data["version"])
    it.transition(k, "validating", trained="m1")
    it.finish(k, dict(model="m1", gate={"passed": True, "reasons": []}))

    # Next product has a different shape fingerprint and an independent approval.
    buf = BytesIO()
    pic = Image.new("RGB", (350, 250), "orange")
    pic.paste("white", (30, 30, 150, 120))
    pic.save(buf, "PNG")
    second = q.record_prediction(buf.getvalue(), prediction(), source="live_unverified")
    q.record_feedback(event(second, 2))
    other = second["image_sha256"]
    q.review(
        other, dict(body, uid=other, regions=[dict(r, image_id=other) for r in body["regions"]])
    )
    new = it.register(other, 2, "B", True)["review_id"]
    k2 = it.start_iteration([new])
    it.transition(k2, "building")
    parent = {"dataset": first_data["version"]}

    def make_next():
        return child_snapshot(it, it.get(k2), parent, tmp_path / "v2", tmp_path / "v1")

    if case == "revoked":
        ls.rows[0]["annotations"][0]["was_cancelled"] = True
    else:
        q.record_feedback(event(first, 3))
    if case in ("unresolved", "revoked"):
        with pytest.raises(ValueError):
            make_next()
        return
    if case == "excluded":
        q.exclude(uid, dict(uid=uid, operator="01", revision=3, accept=False, message="不可读"))
    else:
        ls.revise = lambda annotation, result: ls.rows[0]["annotations"][0].update(result=result)
        changed = [dict(r, text="9.0 克") if r["region_id"] == "a2" else r for r in body["regions"]]
        q.review(uid, dict(body, revision=3, regions=changed))
    updated, budget = make_next()
    root = tmp_path / "v2/data/versions" / updated["version"]
    if case == "excluded":
        assert (
            uid not in updated["ids"]
            and len(updated["ids"]) == 2
            and budget["removed_ids"] == [uid]
        )
    else:
        labels = [json.loads(l) for l in (root / "annotations.jsonl").read_text().splitlines()]
        (corrected,) = [x for x in labels if x["sample"]["image_id"] == uid]
        assert corrected["approval"]["revision"] == 4 and budget["revised_ids"] == [uid]
        assert any(r["text"] == "9.0 克" for r in corrected["regions"])
    assert verify_snapshot(tmp_path / "v1/data/versions" / parent["dataset"]) == first_data
    assert budget["added_ids"] == [other]
    it.transition(k2, "training", budget=budget, dataset=updated["version"])
    assert it.confirm(k2)[0]["uid"] == other
    if case == "new_incident":
        q.record_feedback(event(first, 4))
        it.transition(k2, "validating", trained="m2")
        with pytest.raises(ValueError):
            it.finish(k2, dict(model="m2", gate={"passed": True, "reasons": []}))
        assert it.ingested() == 1


@pytest.mark.parametrize(
    "cut", ["feedback", "/review", "iteration-reviews", "iterations/settings", "annotations/sync"]
)
def test_smoke_recovers_the_same_event_review_and_job_after_disconnect(tmp_path, monkeypatch, cut):
    from fastapi.testclient import TestClient
    from test_feedback import Studio, prediction

    from nutri.service.api import make_app
    from nutri.service.iteration import Iterations, Protection
    from scripts import smoke_iteration as smoke

    class Predictor:
        def state(self):
            return dict(model="m", mode="native", id="d")

        def __call__(self, *args):
            return prediction("m")

    model = Predictor()
    q = smoke.FixtureQueue(tmp_path / "queue", Studio(), b"x" * 32, media_port=8833)
    it = Iterations(q, model, tmp_path / "steps", Protection(set(), set(), set()), isolated=True)
    app = make_app(q, model, {}, blocked=set(), port=smoke.PORT, iterations=it)

    class DirectClient(TestClient):
        def request(self, *args, **kwargs):
            # The in-process ASGI client has no socket and does not implement HTTP timeouts.
            kwargs.pop("timeout", None)
            return super().request(*args, **kwargs)

    with DirectClient(app, base_url=smoke.BASE) as client:
        client.headers["Origin"] = smoke.BASE
        real = smoke.call

        def drop(cli, path, *args, **kwargs):
            result = real(cli, path, *args, **kwargs)
            if path.endswith(cut):
                raise ConnectionError("after commit")
            return result

        monkeypatch.setattr(smoke, "call", drop)
        with pytest.raises(ConnectionError):
            smoke.route_fixture(client, tmp_path, tmp_path, q)
        monkeypatch.setattr(smoke, "call", real)
        result = smoke.route_fixture(client, tmp_path, tmp_path, q)
        assert len(it.list()) == 1 and result["job"] == it.list()[0]["id"]
        assert q.stats()["events"] == 1 and q.stats()["reviewed"] == 1 and len(q.recent()) == 1
        assert len(q.client.rows[0]["annotations"]) == 1 and not it.list()[0]["gpu_started"]


def test_production_availability_uses_only_a_short_authenticated_project_probe(
    tmp_path, five, monkeypatch
):
    from types import SimpleNamespace

    import requests
    from test_iteration import make

    from nutri.studio.client import Studio

    q, it, ls, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    rid = it.register(body["uid"], 2, "A", True)["review_id"]
    q.client = Studio("http://127.0.0.1:8812", "fixture", project_id=ls.project_id)
    calls = []

    def access(method, url, **opts):
        assert method == "GET" and url.endswith("/api/projects/8/") and sum(opts["timeout"]) <= 2
        assert not q.mu._is_owned()
        calls.append(url)
        if len(calls) == 2:
            raise requests.Timeout("offline")
        return SimpleNamespace(content=b"{}", status_code=200, json=lambda: {"id": ls.project_id})

    monkeypatch.setattr(q.client.http, "request", access)
    records, ready = it.availability()
    assert ready and records[0]["review_id"] == rid and len(calls) == 1
    assert it.availability() == ([], False) and len(calls) == 2


def test_current_guard_matches_frozen_inventory_without_loading_any_test_media():
    from nutri.experiment.rounds import read
    from nutri.service.iteration import Protection
    from scripts.assets import ROOT

    protection = Protection.frozen()
    reserved = set(read(ROOT / "evidence/m1/official-exclusions.json")["blocked_sha256"])
    assert len(reserved) == 320 and reserved <= protection.products
    assert len(protection.products) >= len(reserved) + 240
    assert len(protection.phashes) >= 240
