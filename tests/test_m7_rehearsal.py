"""Real feedback must preserve the prediction, be visibly wrong, and require a separate human."""

from dataclasses import asdict, replace

import pytest


def test_sodium_rehearsal_refuses_good_or_unknown_predictions(five):
    from nutri.studio.client import digest
    from scripts.m7_rehearsal import draft

    rows = [asdict(r) for r in five]
    snap = {
        "demo_id": "A1866",
        "source": "demo",
        "training_eligible": False,
        "regions": rows,
        "fields": [{"nutrient": "sodium", "status": "ok", "issues": []}],
    }
    with pytest.raises(ValueError):
        draft(snap)
    snap["fields"][0].update(status="review", issues=["duplicate_name"])
    original = next(r for r in five if r.kind == "name" and r.text == "钠")
    rows.append(asdict(replace(original, region_id="duplicate", box=(6, 170, 130, 190))))
    before = digest(snap)
    suggested = draft(snap)
    assert len(suggested) == len(five) and digest(snap) == before
    assert len([r for r in suggested if r["text"] == "钠"]) == 1
    for change in (
        dict(source="live_unverified"),
        dict(demo_id="training"),
        dict(training_eligible=True),
        dict(regions=rows[:-1]),
    ):
        with pytest.raises(ValueError):
            draft(dict(snap, **change))


def test_rehearsal_fails_when_an_event_did_not_deduplicate():
    from scripts.m7_rehearsal import check_feedback

    x = dict(task_id=1, state="submitted", reports=1, duplicate=False)
    check_feedback(x, dict(x, duplicate=True))
    for bad in (dict(duplicate=False), dict(task_id=2), dict(reports=2)):
        with pytest.raises(ValueError):
            check_feedback(x, {**x, "duplicate": True, **bad})
