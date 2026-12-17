"""AI-origin drafts must be scoped, independently reviewable and never self-approved."""

from dataclasses import replace

import pytest


def test_pilot_needs_two_explicit_ids_and_never_uses_test_data(tmp_path, five):
    from test_m2_review_cases import Interrupted, example

    from nutri.studio.codec import link_rows
    from nutri.studio.pilot import pilot_submit
    from nutri.studio.reference import Book
    from nutri.train.supervise import atomic_json

    c = Interrupted()
    jobs = {
        "demo-01": (example(), 11),
        "other": (replace(example(), image_id="other"), 12),
        "private": (replace(example(), image_id="private", usage="test"), 13),
    }
    b = Book(tmp_path / "actions", "abc", {"validation": c, "test": c}, jobs)
    rows = link_rows(five)
    spec = tmp_path / "assisted-pilot-v1.json"
    with pytest.raises(ValueError):
        pilot_submit(b, "demo-01", rows)
    for ids in (
        ["demo-01"],
        ["demo-01", "other", "private"],
        ["demo-01", "demo-01"],
        ["private", "demo-01"],
    ):
        atomic_json(
            spec, dict(split="abc", scope="two_trial_labels_only", review="member01", ids=ids)
        )
        with pytest.raises(ValueError):
            pilot_submit(b, "demo-01", rows)
    assert c.posts == 0
    atomic_json(
        spec,
        dict(
            split="abc", scope="two_trial_labels_only", review="member01", ids=["demo-01", "other"]
        ),
    )
    with pytest.raises(ValueError):
        pilot_submit(b, "private", rows)
    with pytest.raises(ValueError):
        b.label("demo-01", "AI", 0, rows, True)
    result = pilot_submit(b, "demo-01", rows)
    assert result == 1 and b.state("demo-01")["operator"] == "AI"
    assert b.pending("01", "review") == ["demo-01"]
    assert b.counts() == dict(total=3, new=2, submitted=1, approved=0, returned=0)
    with pytest.raises(ValueError):
        pilot_submit(b, "demo-01", rows)
    with pytest.raises(ValueError):
        b.review("demo-01", "AI", 1, True, "")
    assert c.posts == 1
    assert b.review("demo-01", "01", 1, True, "") == 2
    assert b.state("demo-01")["reviewer"] == "01"
