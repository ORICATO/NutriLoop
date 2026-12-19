"""Disposable local queue only. These tests do not operate on the active workstation."""

import hashlib
import io
import json
import secrets
from dataclasses import asdict, replace

import pytest
from PIL import Image
from test_feedback import queue_case


def setup(tmp_path, five):
    from nutri.fields.parse import parse
    from nutri.fields.refine import render
    from nutri.service.campus import CampusInbox, issue
    from nutri.service.inference import editor_regions
    from nutri.service.presentation import present
    from nutri.studio.supplement import prefill

    key = secrets.token_bytes(32)
    q, studio = queue_case(tmp_path)
    buf = io.BytesIO()
    Image.new("RGB", (350, 250), (24, 150, 72)).save(
        buf, format="PNG", compress_level=2
    )
    raw = buf.getvalue()
    uid = hashlib.sha256(raw).hexdigest()
    rows = [replace(x, image_id=uid) for x in five]
    shot = dict(
        regions=[asdict(r) for r in rows],
        fields=[r.as_record() for r in parse(rows)],
        raw=[],
        editor=[asdict(r) for r in editor_regions(rows)],
        model="model",
        device="gpu",
        elapsed_ms=10,
        det_ms=5,
        rec_ms=5,
    )
    shot = present(render(shot))
    shot["baseline_editor"] = shot["editor"]
    shot["editor"] = prefill(shot)
    receipt = issue(key, uid, uid, None, shot)
    details = dict(
        consent=True,
        receipt=receipt,
        error_types=["reference", "row"],
        nutrients=["energy", "fat"],
        region_ids=["n1", "p1"],
        correction="请核对百分比",
    )
    inbox = CampusInbox(
        q,
        key,
        {
            "model": dict(
                mode="native",
                device="gpu",
                dataset="version",
                source_commit="code",
                weights={},
                dictionary="dict",
            )
        },
        {},
    )
    return inbox, q, studio, details, raw, shot, key


def pack(form, pic=b""):
    j = json.dumps(form, ensure_ascii=False).encode()
    return len(j).to_bytes(4, "big") + j + pic


def test_consent_and_original_evidence_are_required_before_any_storage(tmp_path, five):
    inbox, q, studio, f, pic, _, _ = setup(tmp_path, five)
    for change in [
        dict(consent=False),
        dict(consent="true"),
        dict(actor="01"),
        dict(receipt=f["receipt"] + "x"),
        dict(error_types=["invalid"]),
        dict(region_ids=["foreign"]),
        dict(nutrients=["not_one"]),
        dict(correction="A" * 251),
        dict(error_types=[]),
        dict(region_ids=["p1", "p1"]),
        dict(correction=1),
        dict(error_types="reference"),
        dict(error_types=[{}]),
    ]:
        with pytest.raises(ValueError):
            inbox.accept(pack(dict(f, **change), pic))
    for corrupt in (b"", b"hello", pack(f), pack(f, pic + b"modified")):
        with pytest.raises(ValueError):
            inbox.accept(corrupt)
    assert not q.recent() and not studio.rows and q.stats()["events"] == 0
    assert not (q.root / "images").exists() and not (q.root / "predictions").exists()


def test_real_snapshot_redelivered_unchanged_with_no_repeat_on_retry(tmp_path, five):
    inbox, q, studio, f, pic, shot, _ = setup(tmp_path, five)
    result = inbox.accept(pack(f, pic))
    assert result["state"] == "submitted" and result["reference"]
    assert set(result) == {"state", "reference", "duplicate"}
    retry = inbox.accept(pack(f, pic))
    assert retry["duplicate"] and result["reference"] == retry["reference"]
    assert len(q.recent()) == len(studio.rows) == q.stats()["events"] == 1
    entry = q.queue()[0]
    assert entry["error_types"] == ["reference", "row"] and entry["nutrients"] == [
        "energy",
        "fat",
    ]
    stored = q.prediction(entry["first_request"])
    assert (
        stored["source"] == "live_unverified" and stored["training_eligible"] is False
    )
    assert stored["campus"]["scope"] == "review" and stored["campus"]["consent_at"]
    assert stored["campus"]["recognized_at"] and stored["model"] == "model"
    assert stored["regions"] == json.loads(json.dumps(shot["regions"]))
    assert stored["fields"] == json.loads(json.dumps(shot["fields"]))
    assert q.image_path(entry["uid"]).read_bytes() == pic
    assert (
        studio.rows[0]["predictions"][0]["result"] and not studio.rows[0]["annotations"]
    )
    with pytest.raises(ValueError):
        inbox.accept(pack(dict(f, correction="after"), pic))
    assert len(q.recent()) == q.stats()["events"] == 1


def test_offline_delivery_can_be_recovered_and_duplicates_group_by_content(
    tmp_path, five
):
    inbox, q, studio, f, pic, shot, key = setup(tmp_path, five)
    studio.offline = True
    first = inbox.accept(pack(f, pic))
    assert first["state"] == "pending" and q.stats()["pending"] == 1
    studio.offline = False
    q.sync_reviewed()
    assert q.stats()["submitted"] == 1
    from nutri.service.campus import issue

    uid = hashlib.sha256(pic).hexdigest()
    second = dict(f, receipt=issue(key, uid, uid, None, shot))
    inbox.accept(pack(second, pic))
    assert (
        len(q.recent()) == 2
        and q.stats()["unique_tasks"] == 1
        and len(studio.rows) == 1
    )
    assert q.queue()[0]["reports"] == 2


def test_demo_cannot_be_reclassified_and_the_guest_never_gets_admin_secrets(
    tmp_path, five
):
    from nutri.service.campus import CampusInbox, issue

    inbox, q, studio, f, pic, shot, key = setup(tmp_path, five)
    uid = hashlib.sha256(pic).hexdigest()
    p = tmp_path / "public-demo.png"
    p.write_bytes(pic)
    demo = CampusInbox(q, key, inbox.profiles, {"A4962": (None, p)})
    req = dict(f, receipt=issue(key, uid, uid, "A4962", shot))
    with pytest.raises(ValueError):
        demo.accept(pack(req, pic))
    demo.accept(pack(req))
    assert q.prediction(q.queue()[0]["first_request"])["source"] == "demo"
    assert q.stats()["ingested"] == 0
    assert not q.queue()[0]["training_eligible"]


def test_fixed_loopback_bridge_rejects_unsigned_or_nonlocal_requests(tmp_path, five):
    from fastapi.testclient import TestClient

    from nutri.service.api import make_app

    inbox, q, studio, f, pic, _, _ = setup(tmp_path, five)

    class Demo:
        model_id = "model"
        deployment_id = "revision"

    app = make_app(
        q, Demo(), {}, blocked=set(), assets=tmp_path, port=8861, campus=inbox
    )
    origin = "http://127.0.0.1:8861"
    route = "/api/campus-report"
    headers = {"Origin": origin, "Content-Type": "application/octet-stream"}
    with TestClient(app, base_url=origin) as c:
        assert (
            c.post(
                route,
                content=pack(f, pic),
                headers={**headers, "Origin": "http://evil.invalid"},
            ).status_code
            == 403
        )
        assert (
            c.post(
                route, content=pack(dict(f, receipt="x"), pic), headers=headers
            ).status_code
            == 422
        )
        assert q.stats()["events"] == 0
        assert (
            c.post(route, content=pack(f, pic), headers=headers).json()["state"]
            == "submitted"
        )


def test_local_operator_can_find_the_exact_campus_receipt(tmp_path, five):
    from fastapi.testclient import TestClient

    from nutri.service.api import make_app

    inbox, q, studio, f, pic, _shot, _key = setup(tmp_path, five)
    origin = "http://127.0.0.1:8861"
    app = make_app(
        q, object(), {}, blocked=set(), assets=tmp_path, port=8861, campus=inbox
    )
    with TestClient(app, base_url=origin, headers={"Origin": origin}) as c:
        delivered = inbox.accept(pack(f, pic))
        entry = c.get("/api/queue").json()["items"][0]
        assert entry["campus_ref"] == delivered["reference"]
        assert entry["campus_review_only"] is True
        assert entry["training_eligible"] is False
        task = c.post(
            "/api/review/" + entry["uid"] + "/next",
            json={"operator": "01", "mode": "review"},
        ).json()["task"]
        assert delivered["reference"] in task["message"] and "复核" in task["message"]
        assert "百分比" in task["message"] and len(task["regions"]) == 17
