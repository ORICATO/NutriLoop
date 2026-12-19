"""Scoped mobile intake and historical recognition with a temporary feedback store."""

from dataclasses import asdict, replace

import pytest
from PIL import Image


def config(tmp_path, five):
    from fastapi.testclient import TestClient
    from test_feedback import prediction
    from test_iteration import make

    from nutri.fields.parse import parse
    from nutri.service.api import make_app
    from scripts.assets import sha

    db, it, client, _, _ = make(tmp_path, five)

    class New:
        model_id = "net"
        deployment_id = "now"
        optimization = dict(version="v2")

        def __call__(self, path, uid):
            rows = [replace(r, image_id=uid) for r in five]
            rows += [replace(rows[-3], region_id="xx", detection_confidence=0.31)]
            return dict(
                prediction("net"),
                regions=[asdict(x) for x in rows],
                fields=[f.as_record() for f in parse(rows)],
            )

    gallery = {}
    for i, name in enumerate(["P02", "P04"]):
        p = tmp_path / (name + ".png")
        Image.new("RGB", (350, 250), (15 + i, 76, 192)).save(p, compress_level=2)
        gallery[name] = dict(
            source="live_unverified" if not i else "demo",
            id=name,
            path=p,
            sha256=str(i + 5) * 64,
            sanitized_sha256=sha(p),
            role="feedback_candidate" if not i else "boundary",
            conditions=["glare"],
        )
    base = "http://127.0.0.1:8861"
    return db, TestClient(
        make_app(
            db, New(), {}, port=8861, blocked=set(), iterations=it, supplements=gallery
        ),
        base_url=base,
        headers={"Origin": base},
    )


def test_candidate_exposes_core_and_raw_without_mutating_archived_predictions(
    tmp_path, five
):
    db, c = config(tmp_path, five)
    with c:
        res = c.post("/api/recognize", data=dict(supplement_id="P02"))
        assert res.status_code == 200, res.text
        x = res.json()
        assert x["source"] == "live_unverified" and not x["training_eligible"]
        assert x["supplement_id"] == "P02" and x["original_digest"] == "5" * 64
        assert x["baseline_fields"][-1]["issues"] == ["duplicate_name"]
        assert (
            x["fields"][-1]["value"] == "320"
            and not x["fields"][-1]["row_needs_review"]
        )
        assert x["ignored_boxes"]["xx"] == "duplicate"
        assert x["parser_version"].startswith("geometry-")
        assert c.get("/api/requests/" + x["request_id"]).json() == x
        assert any(t["relation"] == "duplicate" for t in x["fields"][-1]["candidates"])
        assert (
            c.post("/api/recognize", data=dict(supplement_id="P04")).json()["source"]
            == "demo"
        )


def test_no_arbitrary_photo_or_holdout_in_candidate_endpoint(tmp_path, five):
    db, c = config(tmp_path, five)
    with c:
        status = c.get("/api/status").json()
        assert [r["id"] for r in status["supplements"]] == ["P02", "P04"]
        assert status["optimization"]["version"] == "v2"
        assert c.get("/api/supplement/P01").status_code == 404
        assert (
            c.post("/api/recognize", data=dict(supplement_id="P01")).status_code == 422
        )
        assert (
            c.post(
                "/api/recognize", data=dict(supplement_id="P02", demo_id="P02")
            ).status_code
            == 422
        )
        assert (
            c.post(
                "/api/recognize", data=dict(supplement_id="P02", masks="[[0,0,1,1]]")
            ).status_code
            == 422
        )
        (tmp_path / "P02.png").write_bytes(b"broken")
        assert c.get("/api/supplement/P02").status_code == 422
        assert (
            c.post("/api/recognize", data=dict(supplement_id="P02")).status_code == 422
        )


def test_retrieval_by_partial_request_or_model_does_not_change_default_limit(tmp_path):
    from test_feedback import queue_case, save

    db, _ = queue_case(tmp_path)
    old = save(db, "special-201")
    for _ in range(16):
        save(db)
    assert len(db.recent()) == 12
    assert db.recent(query=old["request_id"][:11])[0]["request_id"] == old["request_id"]
    assert db.recent(query="special-201")[0]["request_id"] == old["request_id"]
    assert not db.recent(query="other-product")
    with pytest.raises(ValueError):
        db.recent(limit=101)


def test_snapshot_comparison_validates_latest_platform_approval(tmp_path, five):
    from test_iteration import make

    from nutri.service.lineage import comparison

    q, it, ls, body, original = make(tmp_path, five)
    uid = body["uid"]
    assert comparison(q, it, uid)["approved"] is None
    q.review(uid, body)
    card = comparison(q, it, uid)
    assert card["approved"][1]["value"] == "8.4" and card["reviewer"] == "01"
    assert not card["registered"] and not card["trained"] and not card["published"]
    assert card["first_request"] == original["request_id"] and len(card["events"]) == 1
    it.register(uid, 2, "PRODUCT20", True)
    assert comparison(q, it, uid)["registered"]
    ls.rows[0]["annotations"][0]["was_cancelled"] = True
    with pytest.raises(ValueError):
        comparison(q, it, uid)


def test_review_diff_compares_geometry_and_original_text_not_editor_slot_ids(five):
    from dataclasses import asdict, replace

    from nutri.service.lineage import edits
    from nutri.studio.codec import link_rows

    before = [asdict(r) for r in link_rows(five)]
    false_name = dict(
        before[2],
        region_id="unneeded",
        row_id="extra7",
        text="示例",
        box=(10, 0, 89, 12),
    )
    after = [replace(r, region_id="z" + r.region_id) for r in link_rows(five)]
    after[2] = replace(after[2], box=(11, 50, 131, 70))
    after[3] = replace(after[3], text="1,690 千焦")
    data = edits([*before, false_name], after)
    assert data["matched"] == 17 and data["before"] == 18 and data["after"] == 17
    assert data["removed_names"] == ["示例"] and data["new_names"] == []
    assert data["removed"] == 1 and data["added"] == 0
    assert data["text_changes"] == 1 and data["box_changes"] == 1
    assert edits([], after)["added"] == 17


def test_error_events_keep_record_time_and_version_after_approval(tmp_path, five):
    from test_iteration import make

    from nutri.service.lineage import comparison

    q, it, _, body, original = make(tmp_path, five)
    uid = body["uid"]
    first = comparison(q, it, uid)
    assert first["events"][0]["at"] and first["events"][0]["model"] == original["model"]
    assert first["edits"] is None
    q.review(uid, body)
    final = comparison(q, it, uid)
    assert final["approved_at"] and final["edits"]["after"] == len(five)
    assert final["events"] == first["events"]
