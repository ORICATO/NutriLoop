"""Regression cases from the independent review. Only synthetic inputs are used."""

import hashlib
import json

import pytest


@pytest.mark.parametrize("rel", ["m7/protection.json", "vendor/PaddleOCR-3.3.2/ppocr/test.py"])
def test_reused_installs_verify_non_seal_inputs_before_start(tmp_path, monkeypatch, rel):
    from scripts import m7_launch as launch

    key = "a" * 64
    base = tmp_path / "profile"
    root = tmp_path / "package"
    root.mkdir()
    home = base / "installs" / key
    boot = home / "audit/m7/install.json"
    boot.parent.mkdir(parents=True)
    boot.write_text(json.dumps(dict(package=key)))
    p = home / rel
    p.parent.mkdir(parents=True)
    p.write_bytes(b"changed")
    r = dict(path="runtime/" + rel, sha256=hashlib.sha256(b"checked").hexdigest(), bytes=7)
    record = dict(version=key, body={"entries": [r]})
    bank = base / "prereq"
    bank.mkdir()
    monkeypatch.setattr(launch, "ensure_dependencies", lambda *args: bank)
    with pytest.raises(ValueError):
        launch.layout(root, base, record, "cpu")
    assert p.read_bytes() == b"changed"


def test_same_base_cannot_be_rebound_to_different_operator_or_port(tmp_path):
    from scripts.m7_launch import bind_operator

    bind_operator(tmp_path, 8841)
    bind_operator(tmp_path, 8841)
    with pytest.raises(ValueError):
        bind_operator(tmp_path, 8851)
    (tmp_path / "operator-8841.txt").write_text("elsewhere/m7/private")
    with pytest.raises(ValueError):
        bind_operator(tmp_path, 8841)
    other = tmp_path / "cpu"
    other.mkdir()
    bind_operator(other, 8851)


def test_incompatible_replay_cannot_borrow_another_builds_receipt(tmp_path):
    from scripts.m7_replay import replay_identity

    key = "b" * 64
    home = tmp_path / "installs" / key
    path = home / "audit/m7/install.json"
    path.parent.mkdir(parents=True)
    delivery = dict(version=key, body=dict(commit="c" * 40))
    path.write_text(json.dumps(dict(package=key, commit="c" * 40)))
    assert replay_identity(home, delivery) == key
    with pytest.raises((ValueError, PermissionError)):
        replay_identity(home, dict(delivery, version="a" * 64))
    path.write_text(json.dumps(dict(package=key, commit="d" * 40)))
    with pytest.raises((ValueError, PermissionError)):
        replay_identity(home, delivery)


def test_verify_probes_real_interpreters_before_running_the_actual_check():
    from scripts.assets import ROOT

    launch = (ROOT / "verify.cmd").read_text()
    assert "where python.exe" not in launch.lower()
    assert "py -3.12" in launch.lower() and "sys.version_info" in launch
    assert "wsl.exe" in launch and "python.exe" in launch
    assert launch.lower().count("goto result") >= 2


def test_cpu_can_register_but_cannot_bind_a_stale_iteration(tmp_path, five):
    from fastapi.testclient import TestClient
    from test_iteration import make

    from nutri.service.api import make_app

    q, it, _, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    it.configure(auto_queue=True, threshold=1, auto_publish=False)
    it.model.delivery = dict(mode="cpu")
    it.training_notice = "CPU 模式仅登记"
    url = "http://127.0.0.1:8851"
    with TestClient(
        make_app(q, it.model, {}, port=8851, blocked=set(), iterations=it),
        base_url=url,
        headers={"Origin": url},
    ) as client:
        response = client.post(
            "/api/iteration-reviews",
            json=dict(uid=body["uid"], revision=2, product="PRODUCT20", confirmed=True),
        )
        assert response.status_code == 200
        rid = response.json()["review_id"]
        request = dict(review_ids=[rid])
        assert client.post("/api/iterations", json=request).status_code == 409
        assert client.post("/api/iterations/settings", json=it.options()).status_code == 409
        assert client.post("/api/annotations/sync", json={}).status_code == 200
        state = client.get("/api/iterations").json()
        assert (
            not state["can_queue"]
            and state["jobs"] == []
            and state["available"][0]["review_id"] == rid
        )
        assert not it.registrations()[0]["job"]
    # The same registrations are retained when an operator launches the GPU edition.
    it.model.delivery = dict(mode="gpu")
    it.training_notice = ""
    with TestClient(
        make_app(q, it.model, {}, port=8851, blocked=set(), iterations=it),
        base_url=url,
        headers={"Origin": url},
    ) as client:
        assert client.get("/api/iterations").json()["can_queue"]
        assert client.post("/api/iterations", json=request).json()["deployment"] == "D1"


@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_replay_originals_are_matched_by_digest_not_just_count(device):
    from scripts.audit_m7 import INITIAL, audit, load

    data = load(INITIAL)
    values = data["replays"][device]["old_outputs"]
    values[-1] = "0" * 64
    with pytest.raises(ValueError):
        audit(data)


def test_single_argument_build_uses_the_pinned_project_source(tmp_path, monkeypatch):
    """Only replace the multi-GB catalog/ZIP assertions, not source binding or writing."""
    import zipfile
    from dataclasses import replace

    from test_bundle import example

    import scripts.package as packaging
    from scripts.bundle_contract import PIN

    source = "c" * 40
    items = example(tmp_path)
    items[0] = replace(items[0], origin="git/" + source)
    monkeypatch.setattr(packaging, "OUT", tmp_path / "published")
    monkeypatch.setattr(packaging, "check_catalog", lambda entries: PIN)

    def index(path):
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read("NutriLoop/DELIVERY.json"))

    monkeypatch.setattr(packaging, "check_zip", index)
    info = packaging.build_bundle(items)
    assert info["commit"] == source
    with pytest.raises(ValueError):
        packaging.build_bundle(items, commit="d" * 40)
    conflict = replace(items[0], path="project/alternate.md", origin="git/" + ("d" * 40))
    with pytest.raises(ValueError):
        packaging.build_bundle([*items, conflict])
