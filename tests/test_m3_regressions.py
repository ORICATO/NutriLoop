"""Critical transitions reported at M3 final review."""

import json
from dataclasses import asdict
from io import BytesIO

import pytest
from PIL import Image


def ready(tmp_path, five):
    from test_feedback import event, prediction, queue_case

    from nutri.studio.codec import link_rows

    q, ls = queue_case(tmp_path)
    buf = BytesIO()
    Image.new("RGB", (350, 250), "cyan").save(buf, format="PNG")
    req = q.record_prediction(buf.getvalue(), prediction(), source="demo")
    uid = req["image_sha256"]
    q.record_feedback(event(req))
    body = dict(
        uid=uid,
        operator="01",
        confirmed=True,
        revision=1,
        regions=[dict(asdict(r), image_id=uid) for r in link_rows(five)],
    )
    return q, ls, req, body, buf.getvalue()


def test_new_error_reopens_the_same_task_and_preserves_history(tmp_path, five):
    from test_feedback import event, prediction

    q, ls, req, body, data = ready(tmp_path, five)
    uid = req["image_sha256"]
    q.review(uid, body)
    assert q.record_feedback(event(req))["state"] == "reviewed"
    new = q.record_prediction(data, prediction("model2"), source="demo")
    answer = q.record_feedback(event(new, 2, "unit"))
    assert answer["state"] == "submitted" and answer["task_id"] == 30 and q.stats()["reviewed"] == 0
    assert q.details(uid)["latest"]["model"] == "model2"
    assert len(q.details(uid)["history"]) == 1

    def revise(annotation_id, results):
        assert annotation_id == 50
        ls.rows[0]["annotations"][0]["result"] = results

    ls.revise = revise
    body["revision"] = q.ticket(uid)["revision"]
    next(r for r in body["regions"] if r["region_id"] == "a2")["text"] = "9.4 克"
    q.review(uid, body)
    assert len(ls.rows) == 1 and len(ls.rows[0]["annotations"]) == 1
    assert q.stats()["reviewed"] == 1 and len(q.details(uid)["history"]) == 2
    assert q.details(uid)["history"][0]["result_sha"] != q.details(uid)["history"][1]["result_sha"]


def test_stale_form_cannot_approve_new_feedback(tmp_path, five):
    from test_feedback import event

    q, ls, req, body, _ = ready(tmp_path, five)
    q.record_feedback(event(req, 2, "text"))
    with pytest.raises(ValueError):
        q.review(req["image_sha256"], body)
    assert not ls.rows[0]["annotations"]


def test_excluded_photo_has_no_synthetic_truth(tmp_path, five):
    from test_feedback import event

    q, ls, req, body, _ = ready(tmp_path, five)
    uid = req["image_sha256"]
    with pytest.raises(ValueError):
        q.exclude(uid, dict(operator="01", revision=1, uid=uid, accept=False, message=""))
    q.exclude(uid, dict(operator="01", revision=1, uid=uid, accept=False, message="原图真实缺行"))
    assert q.stats()["excluded"] == 1 and q.stats()["reviewed"] == 0
    assert not ls.rows[0]["annotations"] and not q.queue()[0]["training_eligible"]
    assert q.record_feedback(event(req, 2))["state"] == "submitted"
    assert q.details(uid)["history"][0]["outcome"] == "excluded"


def test_obsolete_feedback_receipt_is_rejected():
    from scripts.m3_protocol import review_binding

    row = {"state": "reviewed", "revision": 4, "task_id": 30}
    d = {"actor": "01", "revision": 1, "annotation_id": 50, "result_sha": "h"}
    assert not review_binding(row, d)
    d["revision"] = 3
    assert review_binding(row, d)
    assert not review_binding(dict(row, state="submitted"), d)


def test_multiple_real_restarts_retain_the_first_50(tmp_path):
    from nutri.train.common import record_resume
    from scripts.verify_m3 import restored_at_50

    assert restored_at_50(dict(resume_step=50, restore_s=0.9))
    record_resume(tmp_path, "tag", 50, 0.9)
    events = record_resume(tmp_path, "tag", 100, 1.1)
    assert restored_at_50(
        dict(resume_step=100, restore_s=1.1, resume_events=events, binding="tag", steps=360)
    )
    assert not restored_at_50(dict(resume_step=100, restore_s=1))
    with pytest.raises(ValueError):
        record_resume(tmp_path, "mismatch", 150, 1)


def test_wrong_row_with_perfect_boxes_and_transcription_counts_as_wrong(five):
    from nutri.studio.codec import link_rows
    from nutri.studio.timing import association_count, match

    ref = [asdict(r) for r in link_rows(five)]
    result = [dict(r) for r in ref]
    assert association_count(ref, result, dict(match(ref, result))) == (5, 5)
    a, b = [next(x for x in result if x["region_id"] == k) for k in ("a1", "a2")]
    a["row_id"], b["row_id"] = b["row_id"], a["row_id"]
    assert len(match(ref, result)) == 17
    assert association_count(ref, result, dict(match(ref, result))) == (3, 5)


def test_frontend_pause_on_focus_loss():
    from nutri.handoff.study import study_page

    assert 'window.addEventListener("blur",pauseTrial)' in study_page()
    assert 'window.addEventListener("blur",pauseTrial)' not in study_page(legacy=True)


def test_actual_handoffs_keep_the_old_editor_and_keys():
    from nutri.handoff.study import inspect_study
    from nutri.studio.cold import stage_dir
    from scripts.assets import HOME, ROOT, sha

    receipt = HOME / "audit/m3/timing-issued.json"
    if not receipt.is_file():
        return
    for packet in json.loads(receipt.read_text())["packets"]:
        f = ROOT / "outputs/M3-人工计时/待分发" / packet["file"]
        if not f.is_file():
            continue
        key = (stage_dir(HOME, "timing") / "study" / (packet["actor"] + ".key")).read_text().strip()
        assert sha(f) == packet["sha256"]
        meta = inspect_study(f, key)
        assert meta["actor"] == packet["actor"] and len(meta["tasks"]) == 12


def test_missed_amount_distinct_from_missing_name():
    from nutri.experiment.diagnostics import reason

    assert reason("name_missing", ["amount_missing"]) == "amount_or_row"
    assert reason("name_missing", ["missing_name"]) == "name_missing"
