from dataclasses import asdict, replace

import pytest


def book_case(tmp_path, five):
    from test_m2_review_cases import Interrupted, example

    from nutri.studio.codec import link_rows
    from nutri.studio.cold import ColdBook

    sample = replace(example(), usage="cold", batch="start")

    class Platform(Interrupted):
        def task(self, tid):
            task = super().task(tid)
            task["data"].update(dataset="split", source_digest=sample.sanitized_sha256)
            return task

    client = Platform()
    book = ColdBook(
        tmp_path / "actions", "split", {"cold": client}, {"demo-01": (sample, 11)}, stage="start"
    )
    return book, client, link_rows(five)


def test_draft_is_not_a_human_decision_and_reviewer_can_correct(tmp_path, five):
    b, c, rows = book_case(tmp_path, five)
    uid = "demo-01"
    b.draft(uid, rows)
    assert b.state(uid)["operator"] == "AI"
    assert b.pending("01", "review") == [uid] and not b.pending("03", "review")
    with pytest.raises(ValueError):
        b.proofs("cold")
    with pytest.raises(ValueError):
        b.draft(uid, rows)
    original = b.state(uid)["payload"]
    edited = [replace(x, text="9.4 克") if x.region_id == "a2" else x for x in rows]
    body = dict(
        uid=uid,
        operator="01",
        revision=1,
        accept=True,
        confirmed=True,
        regions=[asdict(r) for r in edited],
        message="更正",
    )
    for bad in [
        {"operator": "AI"},
        {"operator": "02"},
        {"revision": 0},
        {"confirmed": False},
        {"regions": []},
        {"accept": "yes"},
        {"operator": "01", "revision": True},
    ]:
        with pytest.raises(ValueError):
            b.confirm({**body, **bad})
    assert c.posts == 1
    b.confirm(body)
    assert b.state(uid)["reviewer"] == "01" and b.proofs("cold")[11]["operator"] == "AI"
    assert c.posts == 2 and "9.4 克" in b.state(uid)["payload"]
    with b.db() as db:
        assert db.execute("SELECT payload FROM actions WHERE revision=1").fetchone()[0] == original
    with pytest.raises(ValueError):
        b.confirm(body)


def test_reviewer_reject_preserves_original_and_requires_reason(tmp_path, five):
    b, c, rows = book_case(tmp_path, five)
    b.draft("demo-01", rows)
    body = dict(uid="demo-01", operator="01", revision=1, accept=False, message="")
    with pytest.raises(ValueError):
        b.confirm(body)
    b.confirm(dict(body, message="核对"))
    assert b.counts()["returned"] == 1
    assert c.posts == 1
    b.draft("demo-01", rows)
    assert b.state("demo-01")["revision"] == 3 and b.pending("01", "review") == ["demo-01"]


def test_holdout_draft_never_permitted(tmp_path):
    from test_m2_review_cases import Interrupted, example

    from nutri.studio.cold import ColdBook

    with pytest.raises(ValueError):
        ColdBook(
            tmp_path / "bad",
            "split",
            {"validation": Interrupted()},
            {"demo-01": (example(), 11)},
            stage="start",
        )


def test_authorized_local_review_only(tmp_path, five):
    from fastapi.testclient import TestClient
    from PIL import Image

    from nutri.studio.cold_ui import cold_app

    b, c, rows = book_case(tmp_path, five)
    b.draft("demo-01", rows)
    path = tmp_path / "fixture.png"
    Image.new("RGB", (350, 250)).save(path)
    base = "http://127.0.0.1:8813"
    with TestClient(
        cold_app(b, {"demo-01": (path, rows, 1.0)}, b"x" * 32, "sample"), base_url=base
    ) as page:
        assert page.get("/work/counts").json()["submitted"] == 1
        req = dict(operator="01", mode="review", index=0)
        assert page.post("/work/next", json=req).status_code == 403
        page.headers["Origin"] = base
        assert page.post("/work/next", json=dict(req, operator="02")).status_code == 403
        result = page.post("/work/next", json=req).json()
        task = result["task"]
        assert task["uid"] == "demo-01" and len(task["regions"]) == 17
        assert page.get(task["image"]).status_code == 200
        assert page.post("/work/label", json=req).status_code == 404
        entry = dict(
            operator="01",
            uid=task["uid"],
            revision=task["revision"],
            accept=True,
            message="",
            confirmed=True,
            regions=task["regions"],
        )
        assert page.post("/work/review", json=entry).status_code == 200
        assert page.post("/work/review", json=entry).status_code == 409
        assert page.post("/work/next", json=req).json()["task"] is None


def test_snapshot_refuses_incomplete_work(tmp_path, five):
    from nutri.studio.cold import export_approved

    b, _, rows = book_case(tmp_path, five)
    b.draft("demo-01", rows)
    with pytest.raises(ValueError):
        export_approved(b, tmp_path)
    assert not (tmp_path / "data/versions").exists()
