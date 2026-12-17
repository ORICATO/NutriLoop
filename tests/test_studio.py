"""Label Studio must round-trip rectangles and text without turning predictions into gold."""

import copy
import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest


def linked(five):
    return [
        replace(
            r,
            row_id=("r" + r.region_id[1:])
            if r.kind in ("name", "amount", "reference_pct")
            else None,
            basis_id="b" if r.kind not in ("basis", "table") else None,
        )
        for r in five
    ]


def test_label_order_and_coordinate_roundtrip(five):
    from nutri.fields.types import REGION_KINDS
    from nutri.studio.codec import CONFIG, decode, encode

    xml = ET.fromstring(CONFIG)
    assert [r.attrib["value"] for r in xml.iter("Label")] == list(REGION_KINDS)
    assert all(r.attrib["perRegion"] == "true" for r in xml.iter("TextArea"))
    rows = linked(five)
    encoded = encode(rows, 350, 250)
    assert len({r["id"] for r in encoded}) == 17
    restored = decode("demo-01", list(reversed(encoded)), 350, 250)
    assert len(restored) == 17
    for r in restored:
        old = next(x for x in rows if x.region_id == r.region_id)
        assert r.box == pytest.approx(old.box, abs=1e-5)
        assert (r.kind, r.text, r.row_id, r.basis_id, r.readability) == (
            old.kind,
            old.text,
            old.row_id,
            old.basis_id,
            old.readability,
        )
    a = next(x for x in restored if x.region_id == "a2")
    assert a.text == "8.4 克" and a.row_id == "r2"


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "orphan",
        "bad_class",
        "bad_size",
        "rotation",
        "infinite",
        "negative",
        "outside",
        "double_text",
        "bad_target",
    ],
)
def test_rejects_malformed_api_labels(five, problem):
    from nutri.studio.codec import decode, encode

    annotations = encode(linked(five), 350, 250)
    rect = next(r for r in annotations if r["type"] == "rectanglelabels" and r["id"] == "a2")
    text = next(
        r
        for r in annotations
        if r["type"] == "textarea" and r["from_name"] == "text" and r["id"] == "a2"
    )
    if problem == "duplicate":
        annotations.append(copy.deepcopy(rect))
    if problem == "orphan":
        text["id"] = "not-found"
    if problem == "bad_class":
        rect["value"]["rectanglelabels"] = ["spurious"]
    if problem == "bad_size":
        rect["original_width"] = 351
    if problem == "rotation":
        rect["value"]["rotation"] = 10
    if problem == "infinite":
        rect["value"]["x"] = float("nan")
    if problem == "negative":
        rect["value"]["y"] = -0.5
    if problem == "outside":
        rect["value"]["x"] = 99
    if problem == "double_text":
        text["value"]["text"] = ["1", "2"]
    if problem == "bad_target":
        rect["to_name"] = "outside"
    with pytest.raises(ValueError):
        decode("demo-01", annotations, 350, 250)


def test_api_accepts_only_matching_reviewed_annotation():
    from nutri.studio.client import annotation_hash, approved

    annotation = {
        "id": 21,
        "task": 3,
        "result": [{"id": "one"}],
        "was_cancelled": False,
        "completed_by": 1,
    }
    task = {
        "id": 3,
        "project": 9,
        "annotations": [annotation],
        "predictions": [{"id": 99, "result": [{"id": "bad"}]}],
    }
    proof = {
        "annotation_id": 21,
        "task_id": 3,
        "project_id": 9,
        "sha256": annotation_hash(annotation),
        "operator": "A",
        "reviewer": "B",
        "decision": "approved",
    }
    assert approved(task, proof) == annotation
    for kw in (
        dict(reviewer="A"),
        dict(project_id=2),
        dict(task_id=7),
        dict(annotation_id=99),
        dict(sha256="b" * 64),
        dict(decision="pending"),
    ):
        with pytest.raises(ValueError):
            approved(task, {**proof, **kw})
    for key, value in (("was_cancelled", True), ("result", []), ("completed_by", None)):
        with pytest.raises(ValueError):
            approved(dict(task, annotations=[dict(annotation, **{key: value})]), proof)


def test_ml_protocol_refuses_unregistered_images(five, tmp_path):
    from fastapi.testclient import TestClient
    from PIL import Image

    from nutri.studio.backend import make_backend

    path = tmp_path / "x.png"
    Image.new("RGB", (350, 250)).save(path)
    app = make_backend(
        {"demo-01": (path, linked(five), 0.92)}, version="m2-fixture", secret=b"x" * 32
    )
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "UP"
        assert c.post("/setup", json={}).json()["model_version"] == "m2-fixture"
        url = app.state.media_url("demo-01")
        assert c.get(url).content == path.read_bytes()
        assert c.get(url + "bad").status_code in (403, 404)
        task = {"data": {"image": url, "image_id": "demo-01"}}
        out = c.post("/predict", json={"tasks": [task]}).json()["results"][0]
        assert out["score"] == 0.92 and out["model_version"] == "m2-fixture"
        assert len({r["id"] for r in out["result"]}) == 17
        for wrong in ("http://example.org/a.jpg", "file:///tmp/no.jpg", url + "bad"):
            assert c.post(
                "/predict", json={"tasks": [{"data": dict(task["data"], image=wrong)}]}
            ).status_code in (400, 403, 404, 422)


def test_client_refuses_external_service():
    from nutri.studio.client import Studio

    with pytest.raises(ValueError):
        Studio("https://example.org", "local-test", project_id=4)
