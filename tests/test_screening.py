import pytest


def tiny(tmp_path):
    from PIL import Image

    from nutri.screen.queue import Queue
    from scripts.assets import sha

    items = []
    for i in range(1, 5):
        path = tmp_path / f"{i}.jpg"
        Image.new("RGB", (640, 480), ("green" if i % 2 else "blue")).save(path)
        items.append(
            dict(
                uid=f"A{i:04d}",
                path=path,
                sha256=sha(path),
                product_group=f"gtin{i}",
                duplicate_group=f"A{i:04d}",
                width=640,
                height=480,
                priority=i <= 2,
            )
        )
    return Queue(tmp_path / "screen.db", items, target=3)


def vote(**kw):
    return dict(
        {
            "operator": "01",
            "revision": 0,
            "decision": "keep",
            "condition": "clear",
            "reason": "",
            "turns": 0,
            "masks": [],
            "note": "",
        },
        **kw,
    )


def test_persistent_screening_has_no_default_decisions(tmp_path):
    q = tiny(tmp_path)
    assert q.summary()["remaining"] == 4 and q.summary()["kept"] == 0
    q.record("A0001", vote())
    assert tiny(tmp_path).summary()["kept"] == 1
    assert q.page("pending", 0, 10)["items"][0]["uid"] == "A0002"
    assert q.page("kept", 0, 10)["items"][0]["decision"] == "keep"
    with pytest.raises(ValueError):
        q.record("A0001", vote(operator="02"))
    q.record("A0001", vote(revision=1, operator="02", decision="reject", reason="crop"))
    assert q.summary()["kept"] == 0 and q.summary()["rejected"] == 1 and q.summary()["events"] == 2
    assert len(q.approved()) == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"decision": "approve_all"},
        {"operator": ""},
        {"operator": "machine"},
        {"turns": 6},
        {"decision": "reject", "reason": ""},
        {"condition": "unreadable"},
        {"masks": [[0, 0, 800, 400]]},
    ],
)
def test_bad_decisions_never_saved(tmp_path, changes):
    q = tiny(tmp_path)
    with pytest.raises(ValueError):
        q.record("A0001", vote(**changes))
    assert q.summary()["events"] == 0


def test_screen_api_protects_only_approved_assets(tmp_path):
    from fastapi.testclient import TestClient

    from nutri.screen.app import make_app

    q = tiny(tmp_path)
    with TestClient(make_app(q), base_url="http://127.0.0.1:8811") as c:
        assert c.get("/").status_code == 200
        assert c.get("/api/queue").json()["total"] == 4
        assert c.get("/api/img/A0001").headers["content-type"] == "image/jpeg"
        assert c.get("/api/img/A6666").status_code == 404
        assert c.get("/api/img/A0001", headers={"Host": "elsewhere"}).status_code == 400
        assert (
            c.post(
                "/api/screen/A0001", json=vote(), headers={"origin": "http://example.org"}
            ).status_code
            == 403
        )
        assert (
            c.post(
                "/api/screen/A0001", json=vote(), headers={"origin": "http://127.0.0.1:8811"}
            ).status_code
            == 200
        )
        assert (
            c.post(
                "/api/screen/A0001", json=vote(), headers={"origin": "http://127.0.0.1:8811"}
            ).status_code
            == 409
        )
