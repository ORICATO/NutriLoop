import json
from dataclasses import asdict, replace

import pytest


def request_case(tmp_path, five):
    from test_m2_review_cases import Interrupted, example

    from nutri.handoff.review import plan_reviews
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import Book

    class Assigned(Interrupted):
        def task(self, task_id):
            task = super().task(task_id)
            task["data"].update(dataset="split", source_digest=example().sanitized_sha256)
            for key in getattr(self, "missing", []):
                task["data"].pop(key, None)
            return task

    c = Assigned()
    mapping = {"demo-01": (example(), 11)}
    base = Book(tmp_path / "actions", "split", {"validation": c}, mapping)
    regions = link_rows(five)
    base.label("demo-01", "01", 0, regions, True)
    with base.db() as db:
        state = base.state("demo-01", db)
    plan = plan_reviews("split", {"demo-01": dict(state, boxes=17, bytes=4000)})
    b = Book(tmp_path / "actions", "split", {"validation": c}, mapping, roster=plan)
    reviewer = plan["reviewers"]["demo-01"]
    packet = dict(
        id="batch",
        mode="review",
        actor=reviewer,
        split="split",
        jobs={"demo-01": 1},
        roster=plan["version"],
        edit_review=True,
    )
    revised = [
        replace(r, text="9.4 克", box=(172, 91, 238, 109)) if r.region_id == "a2" else r
        for r in regions
    ]
    reply = dict(
        id="batch",
        mode="review",
        actor=reviewer,
        split="split",
        items=[
            dict(
                uid="demo-01",
                operator=reviewer,
                revision=1,
                confirmed=True,
                accept=True,
                message="框和小数点",
                regions=[asdict(r) for r in revised],
            )
        ],
    )
    return c, b, packet, reply, regions


def test_reviewer_corrects_and_preserves_original_and_summary(tmp_path, five):
    from nutri.handoff.workflow import apply_return

    c, b, batch, reply, regions = request_case(tmp_path, five)
    assert apply_return(b, batch, reply, dry_run=True)["applied"] == 1
    assert c.posts == 1 and b.counts()["submitted"] == 1
    assert "8.4 克" in b.state("demo-01")["payload"]
    assert apply_return(b, batch, reply)["applied"] == 1
    assert c.posts == 2
    latest = b.state("demo-01")
    assert (
        latest["state"] == "approved"
        and latest["operator"] == "01"
        and latest["reviewer"] == batch["actor"]
    )
    assert "9.4 克" in latest["payload"]
    with b.db() as db:
        old = db.execute(
            "select payload from actions where uid=? and revision=1", ("demo-01",)
        ).fetchone()[0]
        audit = db.execute("select * from review_changes").fetchall()
    assert "8.4 克" in old and "9.4 克" not in old
    assert len(audit) == 1 and audit[0]["before_sha"] != audit[0]["after_sha"]
    detail = json.loads(audit[0]["diff"])
    assert list(detail) == ["a2"] and detail["a2"]["before"]["text"] == "8.4 克"
    assert detail["a2"]["after"]["box"] == [172, 91, 238, 109]
    assert apply_return(b, batch, reply)["already_applied"] == 1
    reply["items"][0]["regions"][3]["text"] = "7.4 克"
    with pytest.raises(ValueError):
        apply_return(b, batch, reply)
    assert c.posts == 2


def test_reordered_unchanged_review_must_not_overwrite(tmp_path, five):
    from nutri.handoff.workflow import apply_return

    c, b, batch, reply, regions = request_case(tmp_path, five)
    reply["items"][0]["regions"] = [asdict(r) for r in reversed(regions)]
    apply_return(b, batch, reply)
    assert c.posts == 1 and b.counts()["approved"] == 1
    with b.db() as db:
        row = db.execute("select * from review_changes").fetchone()
    assert row and json.loads(row["diff"]) == {}
    assert apply_return(b, batch, reply)["already_applied"] == 1


def test_edit_recovers_committed_remote_after_interrupted_patch(tmp_path, five):
    from nutri.handoff.workflow import apply_return

    c, b, batch, reply, regions = request_case(tmp_path, five)
    c.fail = True
    with pytest.raises(TimeoutError):
        apply_return(b, batch, reply)
    assert c.posts == 2 and b.counts()["submitted"] == 1
    c.fail = False
    apply_return(b, batch, reply)
    assert c.posts == 2 and b.counts()["approved"] == 1
    assert apply_return(b, batch, reply)["already_applied"] == 1
    with b.db() as db:
        assert db.execute("select count(*) from review_outbox").fetchone()[0] == 0


@pytest.mark.parametrize(
    "kind",
    [
        "source",
        "bad_role",
        "missing_proof",
        "unknown",
        "owner",
        "stale",
        "missing_amount",
        "cross_image",
        "source_digest",
        "dataset",
    ],
)
def test_edits_reject_unauthorized_or_invalid_approval(tmp_path, five, kind):
    from nutri.handoff.workflow import apply_return

    c, b, batch, reply, regions = request_case(tmp_path, five)
    r = reply["items"][0]
    if kind == "source":
        c.target[0]["result"][0]["id"] = "unexpected"
    if kind == "bad_role":
        batch["mode"] = "label"
        reply["mode"] = "label"
    if kind == "missing_proof":
        r["confirmed"] = False
    if kind == "unknown":
        r["extra"] = "unknown"
    if kind == "owner":
        r["operator"] = "01"
    if kind == "stale":
        r["revision"] = 0
    if kind == "missing_amount":
        r["regions"] = [x for x in r["regions"] if x["region_id"] != "a1"]
    if kind == "cross_image":
        r["regions"][0]["image_id"] = "other"
    if kind in {"source_digest", "dataset"}:
        c.missing = [kind]
    with pytest.raises(ValueError):
        apply_return(b, batch, reply, dry_run=True)
    assert c.posts == 1 and b.counts()["approved"] == 0


def test_reject_does_not_change_annotation(tmp_path, five):
    from nutri.handoff.workflow import apply_return

    c, b, batch, reply, regions = request_case(tmp_path, five)
    r = reply["items"][0]
    r.pop("regions")
    r.pop("confirmed")
    r.update(accept=False, message="无法辨认")
    apply_return(b, batch, reply)
    assert c.posts == 1 and b.counts()["returned"] == 1
    assert apply_return(b, batch, reply)["already_applied"] == 1
