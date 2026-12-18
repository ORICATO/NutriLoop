"""Exercise the public replay contract without any real model, credential or locked sample."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace


def example(tmp_path):
    from nutri.studio.client import digest
    from nutri.train.supervise import atomic_json
    from scripts.assets import sha

    d = tmp_path / "public"
    body = dict(
        scope="locked", models=[dict(name="M0-s17", model="abc")], decision={"scope": "validation"}
    )
    key = digest(body)
    atomic_json(d / "seal.json", dict(body=body, seal=key))
    info = dict(
        summary=dict(scope="locked", seal=key, profiles={"M0-s17": {"model": "abc"}}),
        decision=body["decision"],
        formal_signature="original",
    )
    atomic_json(d / "ledger.json", info)
    (d / "ledger.csv").write_text("name,model\nM0-s17,abc\n")
    atomic_json(
        d / "files.json", {k: sha(d / k) for k in ("ledger.json", "seal.json", "ledger.csv")}
    )
    return key, d, info


def test_ledger_get_and_real_replay_route_whitelist_no_client_overrides(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from test_feedback import queue_case

    import nutri.service.history as h
    from nutri.service.api import make_app

    key, d, info = example(tmp_path)
    count = []
    outside = tmp_path / "predictions.json"
    outside.write_text("secret")

    def fake(name, k, *, home):
        count.append((name, k))
        return dict(passed=True, model="abc", name=name, seal=k, historical="original", request="r")

    monkeypatch.setattr(h, "replay", fake)
    db, _ = queue_case(tmp_path / "feedback")
    model = SimpleNamespace(idle=lambda seconds: None)
    history = h.History(model, home=tmp_path, public=d)
    base = "http://127.0.0.1:8811"
    with TestClient(make_app(db, model, {}, blocked=set(), history=history), base_url=base) as c:
        assert c.get("/api/ledger").json() == info
        assert c.get("/api/ledger/files/ledger.csv").status_code == 200
        assert c.get("/api/ledger/files/predictions.json").status_code == 404
        good = dict(model_id="M0-s17", seal_hash=key)
        assert c.post("/api/replay", json=good).status_code == 403
        c.headers["Origin"] = base
        for bad in (
            dict(model_id="no"),
            dict(seal_hash="wrong"),
            dict(threshold=0),
            dict(test_root="elsewhere"),
            dict(model_id=[]),
        ):
            r = c.post("/api/replay", json=dict(good, **bad))
            assert r.status_code in (409, 422, 403) and not count
        assert not c.get("/api/replay/status").json()["running"]
        assert c.post("/api/replay", json=good).json()["request"] == "r" and count == [
            ("M0-s17", key)
        ]
        assert c.get("/api/replay/status").json()["last"]["historical"] == "original"
        (d / "ledger.json").write_text('{"altered":1}')
        assert c.get("/api/ledger").status_code == 409
        assert c.post("/api/replay", json=good).status_code == 409 and len(count) == 1


def test_replay_busy_error_and_immutable_original(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from test_feedback import queue_case

    import nutri.service.history as h
    from nutri.service.api import make_app

    key, d, info = example(tmp_path)
    db, _ = queue_case(tmp_path / "feedback")
    busy, proceed = Event(), Event()

    def blocked(*a, **kw):
        busy.set()
        assert proceed.wait(8)
        raise PermissionError("internal path not public")

    monkeypatch.setattr(h, "replay", blocked)
    model = SimpleNamespace(idle=lambda t: None)
    base = "http://127.0.0.1:8811"
    service = h.History(model, home=tmp_path, public=d)
    app = make_app(db, model, {}, blocked=set(), history=service)
    args = dict(model_id="M0-s17", seal_hash=key)
    with TestClient(app, base_url=base) as c, ThreadPoolExecutor(2) as pool:
        c.headers["Origin"] = base
        running = pool.submit(c.post, "/api/replay", json=args)
        assert busy.wait(3)
        try:
            assert c.get("/api/replay/status").json()["running"]
            assert c.post("/api/replay", json=args).status_code == 409
            assert c.get("/api/ledger").json() == info
        finally:
            proceed.set()
        response = running.result()
        assert response.status_code == 409 and "internal path" not in response.text
        assert not c.get("/api/replay/status").json()["running"]
        assert not c.get("/api/replay/status").json()["last"]


def test_runtime_failure_is_not_misreported_as_a_busy_gpu(tmp_path, monkeypatch):
    import pytest
    from fastapi import HTTPException

    import nutri.service.history as h

    key, d, _ = example(tmp_path)
    service = h.History(SimpleNamespace(idle=lambda _: None), home=tmp_path, public=d)

    def crash(*args, **kw):
        raise RuntimeError("worker unexpectedly exited: /private/internal-path")

    monkeypatch.setattr(h, "replay", crash)
    with pytest.raises(HTTPException) as caught:
        service.run(dict(model_id="M0-s17", seal_hash=key))
    assert caught.value.status_code == 503
    assert "设备正忙" not in caught.value.detail and "private" not in caught.value.detail
    assert not service.state()["running"] and "推理" in service.state()["error"]


def test_replay_example_documents_only_verifiable_public_fields():
    from scripts.assets import ROOT

    guide = next((ROOT / "docs/superpowers/plans").glob("*本地开发计划.md")).read_text()
    example = guide.split("### T10　")[1].split("### T11　")[0]
    assert '["image_ids"]' not in example and '["counts"]' not in example
    assert '["image_ids_sha256"]' in example and '["counts_equal"]' in example
