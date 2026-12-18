"""No synthetic report is ever sent to a production service in these tests."""

import hashlib
from io import BytesIO

import pytest
from PIL import Image


def photo():
    buf = BytesIO()
    Image.new("RGB", (300, 220), "orange").save(buf, format="PNG")
    return buf.getvalue()


class Studio:
    project_id = 8

    def __init__(self):
        self.rows = []
        self.offline = False
        self.lose = False

    def call(self, method, route, **kwargs):
        if self.offline:
            raise ConnectionError("offline")
        assert method == "GET" and route == "/api/tasks/"
        return self.rows

    def task(self, tid):
        return next(x for x in self.rows if x["id"] == tid)

    def import_tasks(self, items):
        assert len(items) == 1
        self.rows.append(dict(**items[0], id=len(self.rows) + 30, project=8, annotations=[]))
        if self.lose:
            raise TimeoutError("reply lost")
        return [self.rows[-1]["id"]]

    def submit(self, tid, results):
        item = dict(id=50, task=tid, completed_by=2, was_cancelled=False, result=results)
        self.task(tid)["annotations"].append(item)
        return item


def queue_case(tmp_path):
    from nutri.service.queue import FeedbackQueue

    studio = Studio()
    db = FeedbackQueue(tmp_path, studio, b"x" * 32)
    return db, studio


def prediction(model="state1"):
    return dict(
        deployment_id="build-" + model,
        model=model,
        regions=[],
        fields=[],
        editor=[],
        raw=[],
        elapsed_ms=34,
        det_ms=20,
        rec_ms=8,
    )


def save(db, model="state1", source="demo"):
    return db.record_prediction(photo(), prediction(model), source=source)


def event(req, number=1, kind="decimal"):
    return dict(
        event_id="e" + str(number),
        request_id=req["request_id"],
        correct=False,
        error_type=kind,
        correction="check digit",
        region_id=None,
    )


def test_idempotent_event_and_duplicate_across_deployments(tmp_path):
    db, studio = queue_case(tmp_path)
    a = save(db)
    first = db.record_feedback(event(a))
    retried = db.record_feedback(event(a))
    b = save(db, "state2")
    second = db.record_feedback(event(b, 2, "row"))
    assert first["task_id"] == retried["task_id"] == second["task_id"] == 30
    assert db.prediction(a["request_id"])["deployment_id"] == "build-state1"
    assert db.prediction(b["request_id"])["deployment_id"] == "build-state2"
    assert db.stats()["events"] == 2 and db.stats()["unique_tasks"] == 1
    assert db.queue()[0]["reports"] == 2 and not db.queue()[0]["training_eligible"]
    assert len(studio.rows) == 1
    with pytest.raises(ValueError):
        db.record_feedback(event(b, 1))


def test_lost_response_and_outage_reconcile_no_duplicate(tmp_path):
    from nutri.service.queue import FeedbackQueue

    db, studio = queue_case(tmp_path)
    req = save(db)
    studio.offline = True
    r = db.record_feedback(event(req))
    assert r["state"] == "pending" and db.stats()["pending"] == 1
    studio.offline = False
    studio.lose = True
    db.sync_reviewed()
    assert len(studio.rows) == 1
    db = FeedbackQueue(tmp_path, studio, b"x" * 32)
    db.sync_reviewed()
    assert db.stats()["pending"] == 0 and db.stats()["submitted"] == 1 and len(studio.rows) == 1
    assert db.record_feedback(event(req))["task_id"] == 30


def test_good_feedback_and_illegal_inputs_do_not_create_tasks(tmp_path):
    db, studio = queue_case(tmp_path)
    req = save(db)
    db.record_feedback(dict(event_id="good", request_id=req["request_id"], correct=True))
    assert db.stats()["correct"] == 1 and db.stats()["unique_tasks"] == 0
    for change in [
        {"correct": "false"},
        {"error_type": "fake"},
        {"request_id": "unknown"},
        {"correction": "x" * 510},
        {"region_id": "bad"},
    ]:
        with pytest.raises(ValueError):
            db.record_feedback({**event(req), **change})
    assert not studio.rows


def test_suggestion_does_not_count_as_final_annotation(tmp_path, five):
    from dataclasses import asdict

    from PIL import Image

    from nutri.studio.codec import link_rows

    db, studio = queue_case(tmp_path)
    buf = BytesIO()
    Image.new("RGB", (350, 250), "green").save(buf, format="PNG")
    req = db.record_prediction(buf.getvalue(), prediction(), source="demo")
    db.record_feedback(event(req))
    job = db.queue()[0]
    assert db.stats()["reviewed"] == 0
    data = dict(
        confirmed=True,
        operator="01",
        revision=1,
        uid=job["uid"],
        regions=[asdict(x) for x in link_rows(five)],
    )
    for r in data["regions"]:
        r["image_id"] = job["uid"]
    with pytest.raises(ValueError):
        db.review(job["uid"], dict(data, confirmed=False))
    db.review(job["uid"], data)
    db.sync_reviewed()
    assert db.stats()["reviewed"] == 1 and not db.queue()[0]["training_eligible"]
    assert len(studio.rows[0]["annotations"]) == 1


def test_unit_interpretation_and_private_image_upload(tmp_path):
    from fastapi.testclient import TestClient

    from nutri.service.api import make_app

    db, studio = queue_case(tmp_path)
    url = "http://127.0.0.1:8811"

    class Model:
        model_id = "live"
        deployment_id = "build-live"

        def __call__(self, path, uid):
            with Image.open(path) as pic:
                assert pic.getpixel((1, 1)) == (0, 0, 0)
            return prediction("live")

    with TestClient(make_app(db, Model(), {}, blocked=set()), base_url=url) as c:
        assert c.post("/api/recognize", files={"file": ("file.png", photo())}).status_code == 403
        c.headers["Origin"] = url
        req = c.post(
            "/api/recognize", files={"file": ("file.png", photo())}, data={"masks": "[[0,0,10,10]]"}
        )
        assert req.status_code == 200
        item = req.json()
        assert item["image_sha256"] != hashlib.sha256(photo()).hexdigest()
        assert c.get(item["image"]).status_code == 200
        assert c.post("/api/feedback", json=event(item)).json()["task_id"] == 30
        assert c.get("/api/queue").json()["stats"]["unique_tasks"] == 1
        assert c.post("/api/annotations/sync").status_code == 200
        assert c.get("/api/requests/" + item["request_id"]).json()["deployment_id"] == "build-live"
        assert c.get("/api/requests/" + item["request_id"] + "/export.csv").status_code == 200
        assert c.post("/api/recognize", files={"file": ("bad.png", b"invalid")}).status_code == 422


def test_mass_preserves_unknown_or_comparison_operator():
    from nutri.service.api import compare

    a = dict(
        nutrient="protein",
        status="ok",
        operator="<",
        unit="g",
        value="2.1",
        basis=dict(quantity="25", unit="g"),
    )
    b = dict(a, operator="=", value="8.0", basis=dict(quantity="100", unit="g"))
    values = compare({"fields": [a]}, {"fields": [b]})
    assert values[0]["left"]["value"] == "8.4" and values[0]["delta"] is None
    c = dict(a, basis={"unit": "mL", "quantity": "100"})
    assert compare({"fields": [c]}, {"fields": [b]})[0]["reason"]
    assert compare({"fields": [dict(a, operator="=")]}, {"fields": [b]})[0]["delta"] == "0.4"


def test_workbench_uses_eligible_validation_and_no_locked_scores():
    from scripts.workbench import choose

    def row(k, x=0.8, p=300, e=10):
        return dict(
            mode="baseline",
            model=str(k),
            seed=k,
            scope="validation",
            version="only",
            images=30,
            e2e={"f1": x},
            serious_basis_or_unit=e,
            latency={"elapsed_ms": {"p95_ms": p}},
        )

    limits = dict(minimum_field_f1=0.7, max_p95_gpu_ms=1000)
    assert (
        choose([row(17), row(43, 0.81, 1300), row(89, 0.8, 280, 9)], limits, "only")["seed"] == 89
    )
    for bad in (dict(scope="test"), dict(version="other"), dict(images=40), dict(mode="warm")):
        with pytest.raises(ValueError):
            choose([{**row(17), **bad}, row(43), row(89)], limits, "only")
    with pytest.raises(ValueError):
        choose([row(k, 0.65) for k in (17, 43, 89)], limits, "only")


def test_local_images_can_be_shown_by_owned_studio_only(tmp_path):
    from fastapi.testclient import TestClient

    from nutri.service.api import media_app

    db, _ = queue_case(tmp_path)
    link = db.image_url(save(db)["image_sha256"])
    with TestClient(media_app(db), base_url="http://127.0.0.1:8813") as client:
        assert client.get(link, headers={"origin": "http://127.0.0.1:8812"}).status_code == 200
        assert client.get(link, headers={"origin": "http://other.invalid"}).status_code == 403
        assert client.get(link + "x").status_code == 404


def test_separate_repair_does_not_modify_evidence_or_approve_itself(tmp_path, five):
    from dataclasses import asdict

    from nutri.studio.codec import link_rows

    db, studio = queue_case(tmp_path)
    buf = BytesIO()
    Image.new("RGB", (350, 250), "green").save(buf, format="PNG")
    req = db.record_prediction(buf.getvalue(), prediction(), source="demo")
    db.record_feedback(event(req))
    uid = req["image_sha256"]
    rows = [dict(asdict(x), image_id=uid) for x in link_rows(five)]
    db.suggest(uid, rows)
    data = db.details(uid)
    assert data["original"]["editor"] == [] and len(data["suggestion"]) == 17
    assert data["ticket"]["state"] == "submitted" and not studio.rows[0]["annotations"]
    with pytest.raises(ValueError):
        db.review(uid, dict(uid=uid, operator="AI", confirmed=True, revision=1, regions=rows))
    assert db.stats()["reviewed"] == 0
    db.review(uid, dict(uid=uid, operator="01", confirmed=True, revision=1, regions=rows))
    assert db.prediction(req["request_id"])["editor"] == [] and db.stats()["reviewed"] == 1
