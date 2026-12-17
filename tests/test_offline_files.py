import zipfile

import pytest


def test_separate_envelopes_no_credentials_or_blind_role(tmp_path, five):
    from PIL import Image

    from nutri.handoff.archive import inspect_packet, offline_page, write_packet
    from nutri.handoff.crypto import secret_key
    from scripts.assets import sha

    key = secret_key()
    img = tmp_path / "test.png"
    Image.new("RGB", (350, 250), "red").save(img)
    sample = dict(
        uid="demo-01",
        width=350,
        height=250,
        revision=0,
        message="",
        regions=[],
        path=img,
        asset_sha256=sha(img),
        usage="test",
        credential="NEVER_INCLUDE_TOKEN",
        answer="hidden",
    )
    payload = tmp_path / "work.nlpack"
    header = write_packet(payload, "batch-id", "02", "label", "demo-split", [sample], key)
    assert header["jobs"] == {"demo-01": 0}
    assert b"demo-01" not in payload.read_bytes() and key.encode() not in payload.read_bytes()
    meta = inspect_packet(payload, key)
    assert len(meta["tasks"]) == 1
    assert not any(b in str(meta) for b in ("NEVER_INCLUDE_TOKEN", "usage", "credential", "answer"))
    assert not any(
        s in offline_page()
        for s in ["http://127.0.0.1", "/work/counts", "fetch(", "Authorization: Token"]
    )
    with pytest.raises(ValueError):
        inspect_packet(payload, secret_key())
    raw = bytearray(payload.read_bytes())
    raw[-1] ^= 1
    payload.write_bytes(raw)
    with pytest.raises(ValueError):
        inspect_packet(payload, key)


def test_disjoint_zip_members_and_late_stage_review(tmp_path, five):
    from nutri.handoff.archive import inspect_zip, issue
    from nutri.handoff.roster import roster_for
    from nutri.studio.reference import Book
    from tests.ui_review import sample_set

    class C:
        project_id = 1

        def __init__(self):
            self.current = []

        def task(self, task_id):
            return {
                "id": task_id,
                "project": 1,
                "data": {"image_id": "exercise1" if task_id == 1 else "exercise2"},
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

    samples, entries = sample_set(tmp_path)
    io_dir = tmp_path / "offline"
    roster = roster_for("split", {"exercise1": "02", "exercise2": "03"})
    book = Book(
        tmp_path / "actions",
        "split",
        {"validation": C(), "test": C()},
        {uid: (sample, n) for n, (uid, sample) in enumerate(samples.items(), 1)},
        roster=roster,
    )
    output = tmp_path / "exports"
    left = issue(book, entries, io_dir, output, "02", "label")
    right = issue(book, entries, io_dir, output, "03", "label")

    def decoded(item, who):
        key = (io_dir / f"{who}.key").read_text().strip()
        meta = inspect_zip(item["archive"], key)
        assert meta["actor"] == who
        with zipfile.ZipFile(item["archive"]) as z:
            assert len(z.namelist()) == 3
            assert not any(key.encode() in z.read(n) for n in z.namelist())
        return meta

    a, b = decoded(left, "02"), decoded(right, "03")
    assert a["tasks"][0]["uid"] == "exercise1" and b["tasks"][0]["uid"] == "exercise2"
    assert left["id"] != right["id"]
    assert issue(book, entries, io_dir, output, "02", "label")["id"] == left["id"]
    assert issue(book, entries, io_dir, output, "03", "review") is None
    with pytest.raises(ValueError):
        issue(book, entries, io_dir, output, "01", "label")
    book.label("exercise1", "02", 0, entries["exercise1"][1], True)
    check = issue(book, entries, io_dir, output, "03", "review")
    r = decoded(check, "03")
    assert r["tasks"][0]["revision"] == 1 and r["tasks"][0]["uid"] == "exercise1"
    assert r["mode"] == "review"
    assert issue(book, entries, io_dir, output, "02", "label") is None


def test_solo_desk_rejects_other_members_when_roster_enabled(tmp_path, five):
    from fastapi.testclient import TestClient
    from test_m2_review_cases import Interrupted, example

    from nutri.handoff.roster import roster_for
    from nutri.studio.reference import Book
    from nutri.studio.ui import review_app

    b = Book(
        tmp_path,
        "v",
        {"validation": Interrupted()},
        {"demo-01": (example(), 11)},
        roster=roster_for("v", {"demo-01": "02"}),
    )
    app = review_app(b, {}, b"a" * 32)
    url = "http://127.0.0.1:8813"
    with TestClient(app, base_url=url, headers={"origin": url}) as c:
        for path in ("label", "review", "next"):
            assert (
                c.post("/work/" + path, json={"operator": "02", "mode": "label"}).status_code == 403
            )
        assert c.get("/work/policy").json()["local_actor"] == "01"
