"""Reference snapshots must have distinct projects, exact membership and two human decisions per task."""

from dataclasses import asdict, replace

import pytest
from PIL import Image


def pair(tmp_path, five):
    from nutri.data.intake import ingest, media_path
    from nutri.studio.client import annotation_hash
    from nutri.studio.codec import encode, link_rows
    from nutri.studio.seal import Reference

    result = {}
    for i, role in enumerate(("validation", "test"), 1):
        uid = f"fake{i}"
        raw = tmp_path / f"{i}.jpg"
        Image.new("RGB", (350, 250), (35, 52, i * 80)).save(raw)
        s = ingest(
            raw,
            dict(
                source_id="demo",
                image_id=uid,
                product_group=f"g{i}",
                source_split="train",
                language="zh",
                scope="package",
                handoff="local",
                revision="r",
                usage=role,
            ),
            [],
            home=tmp_path / role,
        )
        regions = link_rows([replace(r, image_id=uid) for r in five])
        ann = dict(
            id=i, task=i, result=encode(regions, 350, 250), was_cancelled=False, completed_by=1
        )
        proof = dict(
            image_id=uid,
            task_id=i,
            project_id=i,
            annotation_id=i,
            operator="01",
            reviewer="02",
            decision="approved",
            sha256=annotation_hash(ann),
            split="abc",
            usage=role,
        )
        result[role] = [Reference(s, media_path(tmp_path / role, s), proof, ann)]
    return result


def test_seal_uses_reviewed_membership_and_verifies_bytes(tmp_path, five):
    from nutri.studio.seal import verify_reference, write_reference

    rows = pair(tmp_path, five)
    record = rows["test"][0]
    dest = tmp_path / "evaluation/locked"
    seal = write_reference(
        dest, "abc", "test", rows["test"], {record.sample.image_id: record.sample}
    )
    assert seal["count"] == 1 and seal["role"] == "test" and not seal["training_eligible"]
    assert seal["fields"] == 5 and verify_reference(dest) == seal
    assert (
        write_reference(dest, "abc", "test", rows["test"], {record.sample.image_id: record.sample})
        == seal
    )
    assert not (tmp_path / "data/versions").exists()
    with pytest.raises(ValueError):
        write_reference(
            dest, "other", "test", rows["test"], {record.sample.image_id: record.sample}
        )
    path = dest / "fields.jsonl"
    path.chmod(0o600)
    path.write_bytes(b"tamper")
    with pytest.raises(ValueError):
        verify_reference(dest)


@pytest.mark.parametrize(
    "issue",
    [
        "wrong_role",
        "self",
        "forged",
        "prediction",
        "different_split",
        "cancelled",
        "missing",
        "extra",
        "mixed_task",
        "wrong_sample",
    ],
)
def test_seal_rejects_bad_proof(tmp_path, five, issue):
    from nutri.studio.seal import write_reference

    data = pair(tmp_path, five)
    ref = data["test"][0]
    allowed = {ref.sample.image_id: ref.sample}
    items = [ref]
    if issue == "wrong_role":
        items = data["validation"]
    if issue == "self":
        ref.proof["reviewer"] = "01"
    if issue == "forged":
        ref.annotation["result"][0]["id"] = "new"
    if issue == "prediction":
        ref.proof["decision"] = "predicted"
    if issue == "different_split":
        ref.proof["split"] = "new"
    if issue == "cancelled":
        ref.annotation["was_cancelled"] = True
    if issue == "missing":
        items = []
    if issue == "extra":
        items = [ref, ref]
    if issue == "mixed_task":
        ref.annotation["task"] += 1
    if issue == "wrong_sample":
        items = [replace(ref, sample=replace(ref.sample, sha256="0" * 64))]
    with pytest.raises(ValueError):
        write_reference(tmp_path / "sealed", "abc", "test", items, allowed)
    assert not (tmp_path / "sealed").exists()


def test_no_ready_review_without_actual_frozen_split(tmp_path):
    from nutri.studio.service import prepare_context

    with pytest.raises(ValueError):
        prepare_context(tmp_path)


def test_one_workstation_role_switch_shields_answers(tmp_path, five):
    from fastapi.testclient import TestClient

    from nutri.fields.types import Sample
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import Book
    from nutri.studio.ui import review_app

    sample = Sample(
        "demo-01",
        "1",
        "fixture",
        "v1",
        "train",
        "zh",
        "package",
        "local",
        "a" * 64,
        "b" * 64,
        350,
        250,
        "validation",
    )

    class Client:
        project_id = 1

        def __init__(self):
            self.current = []

        def task(self, task_id):
            return {
                "id": task_id,
                "project": 1,
                "data": {"image_id": "demo-01"},
                "annotations": self.current,
            }

        def submit(self, task_id, results):
            self.current = [
                {
                    "task": task_id,
                    "completed_by": 1,
                    "was_cancelled": False,
                    "id": 2,
                    "result": results,
                }
            ]
            return self.current[0]

    client = Client()
    book = Book(tmp_path / "work", "abc", {"validation": client}, {"demo-01": (sample, 11)})
    pic = tmp_path / "x.png"
    Image.new("RGB", (350, 250), "white").save(pic)
    app = review_app(book, {"demo-01": (pic, link_rows(five), 1.0)}, b"s" * 32)
    url = "http://127.0.0.1:8813"
    with TestClient(app, base_url=url, headers={"origin": url}) as c:

        def post(path, **body):
            return c.post("/work/" + path, json=body)

        assert c.get("/work/pending").status_code in (404, 405)
        assert post("next", operator="01", mode="review").json()["task"] is None
        first = post("next", operator="01", mode="label").json()["task"]
        assert (
            "test" not in first
            and "usage" not in first
            and c.get(first["image"]).status_code == 200
        )
        args = dict(
            uid=first["uid"], revision=0, operator="01", regions=first["regions"], confirmed=True
        )
        assert post("label", **args).status_code == 200
        assert post("label", **args).status_code == 409
        assert post("next", operator="01", mode="review").json()["task"] is None
        review = post("next", operator="02", mode="review").json()["task"]
        assert review["revision"] == 1
        assert (
            post(
                "review", uid=first["uid"], operator="02", revision=1, accept=True, message=""
            ).status_code
            == 200
        )
        assert post("next", operator="02", mode="review").json()["task"] is None
        assert post("next", operator="02", mode="label").json()["counts"]["approved"] == 1


def test_training_snapshot_only_after_approval_of_exact_selected_identity(tmp_path, five):
    from test_partition_m2 import record, synthetic_queue

    from nutri.data.freeze import freeze, part, sample_from
    from nutri.data.snapshot import Reviewed, build_snapshot, verify_snapshot
    from nutri.studio.client import digest
    from nutri.studio.codec import link_rows
    from nutri.train.supervise import atomic_json

    q = synthetic_queue(tmp_path, 240)
    record(q, 240)
    split = freeze(q, "public240", 17)["version"]
    root = q.path.parent / "frozen"
    sample = sample_from(part(root, "cold")[0])
    uid = sample.image_id
    regions = tuple(link_rows([replace(r, image_id=uid) for r in five]))
    proof = dict(
        image_id=uid,
        usage="cold",
        operator="01",
        reviewer="02",
        decision="approved",
        split=split,
        regions_sha256=digest([asdict(r) for r in regions]),
    )
    approval = q.path.parent / "approvals" / split / f"{uid}.json"
    rec = Reviewed(sample, regions, proof)
    with pytest.raises(ValueError):
        build_snapshot(None, [rec], [uid], home=tmp_path)
    atomic_json(approval, proof)
    snap = build_snapshot(None, [rec], [uid], home=tmp_path)
    assert verify_snapshot(snap.root)["training_eligible"]
    assert snap.stats["boxes"] == 17
    bad = sample_from(part(root, "test")[0])
    with pytest.raises(ValueError):
        build_snapshot(
            None, [replace(rec, sample=replace(bad, usage="cold"))], [bad.image_id], home=tmp_path
        )
