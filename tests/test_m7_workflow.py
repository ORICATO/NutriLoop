"""Use synthetic receipts; do not populate a real queue from a test."""

import pytest


def test_ticket_trace_separates_original_decision_and_training_eligibility(tmp_path, five):
    from fastapi.testclient import TestClient
    from test_iteration import make

    from nutri.service.api import make_app

    q, it, _, body, shot = make(tmp_path, five, source="demo")
    q.review(body["uid"], body)
    base = "http://127.0.0.1:8841"
    with TestClient(
        make_app(q, it.model, {}, blocked=set(), port=8841, iterations=it), base_url=base
    ) as c:
        trace = c.get("/api/queue/" + body["uid"] + "/trace")
        assert trace.status_code == 200
        x = trace.json()
        assert x["source"] == "demo" and x["input"] == body["uid"] and x["task"] == 30
        assert x["decision"] == "reviewed" and x["reviewer"] == "01" and x["revision"] == 2
        assert x["model"] == shot["model"] and x["deployment"] == shot["deployment_id"]
        assert x["disposition"] == "demo_excluded" and not x["eligible"]
        assert not any(k in x for k in ("token", "password", "results", "annotation", "image"))
        assert c.get("/api/queue/unregistered/trace").status_code == 422


def test_live_registered_item_has_source_chain_and_next_job(tmp_path, five):
    from test_iteration import make

    from nutri.service.lineage import trace

    q, it, _, body, snap = make(tmp_path, five)
    u = body["uid"]
    assert trace(q, it, u)["disposition"] == "needs_review"
    q.review(u, body)
    assert trace(q, it, u)["disposition"] == "needs_registration"
    p = it.register(u, 2, "PRODUCT20", True)
    assert trace(q, it, u)["disposition"] == "available"
    key = it.start_iteration([p["review_id"]])
    info = trace(q, it, u)
    assert info["disposition"] == "reserved" and info["job"] == key
    assert info["review_id"] == p["review_id"] and info["result_sha"] == p["result_sha"]


def test_release_ui_distinguishes_missing_material_from_measured_replay():
    from scripts.assets import ROOT

    js = (ROOT / "web/m6/ledger.js").read_text()
    assert "replayable" in js and "未接入" in js
    page = (ROOT / "web/Main.vue").read_text()
    assert "查看来源" in page and "/trace" in page and "已核准" in page
    assert "当前版本 '+chain.revision" in page and "chain.revision-1" not in page
    assert "training_notice" in (ROOT / "web/Iteration.vue").read_text()


def test_cli_entrypoints_pass_no_untrusted_shell_text():
    from scripts.assets import ROOT

    for f in ("verify", "replay", "start", "stop"):
        body = (ROOT / (f + ".cmd")).read_text()
        assert "cd /d" in body.lower() and "exit /b" in body.lower() and "%*" not in body
    for f in ("start", "replay", "stop"):
        assert "m7_launch" in (ROOT / (f + ".cmd")).read_text()
    assert "scripts.m7_check" in (ROOT / "verify.cmd").read_text()


def test_local_restore_must_match_ledger_original_and_not_take_reserved_photos(tmp_path):
    import hashlib

    from PIL import Image

    from scripts.m7_restore import checked_media

    path = tmp_path / "A2811.png"
    Image.new("RGB", (100, 60), "teal").save(path)
    s = hashlib.sha256(path.read_bytes()).hexdigest()
    assert checked_media(tmp_path, "A2811", s).read_bytes() == path.read_bytes()
    for uid, expected in (("A2811", "a" * 64), ("A2163", s), ("../test", s), ("A1111", s)):
        with pytest.raises(ValueError):
            checked_media(tmp_path, uid, expected)


def test_restore_completes_before_showing_photo_actions():
    """A delayed GET of a prior request must not replace the operator's next selection."""
    from scripts.assets import ROOT

    text = (ROOT / "web/Main.vue").read_text()
    setup = text.split("async function setup(){", 1)[1].split("async function refreshStatus", 1)[0]
    assert "const restoring=ref(true)" in text
    assert "finally{restoring.value=false}" in setup
    assert (
        text.index('v-if="restoring"')
        < text.index("<template v-else>")
        < text.index('class="strip"')
    )
    assert "正在载入最近识别记录" in text
