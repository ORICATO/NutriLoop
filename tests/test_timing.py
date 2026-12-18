"""Crossed human trials are independent of the cold training approvals."""

import pytest


def test_pair_order_is_complementary_and_deterministic():
    from nutri.studio.timing import design

    ids = [f"T{i}" for i in range(12)]
    plans = design(ids, 17)
    assert plans == design(ids, 17)
    assert set(plans) == {"02", "03"}
    for actor, rows in plans.items():
        assert [x["uid"] for x in rows] != ids
        assert len({x["uid"] for x in rows}) == 12
        assert sum(x["condition"] == "manual" for x in rows) == 6
    for uid in ids:
        assert {r["condition"] for rows in plans.values() for r in rows if r["uid"] == uid} == {
            "manual",
            "assisted",
        }
    with pytest.raises(ValueError):
        design(ids[:-1] + ids[:1], 17)


def test_trials_reject_missing_or_repeat():
    from nutri.studio.timing import summarize_trials

    with pytest.raises(ValueError):
        summarize_trials([], {})
    with pytest.raises(ValueError):
        summarize_trials([dict(uid="x", annotator="02")] * 2, {"x": []})


def test_one_to_one_same_category_maximum_matching():
    from nutri.studio.timing import match

    def r(x, kind="name"):
        return dict(box=[x, 0, x + 12, 10], kind=kind)

    # Greedy leading overlap consumes the only candidate for the second box.
    assert len(match([r(0), r(4)], [r(1), r(-3)])) == 2
    assert len(match([r(0), r(0)], [r(0)])) == 1
    assert not match([r(0, "amount")], [r(0)])


def test_crossed_study_counts_missed_regions_per_condition():
    from nutri.studio.timing import design, summarize_trials

    ids = [f"T{i}" for i in range(12)]
    refs = {
        u: [
            dict(kind="name", box=[0, 0, 10, 10], text="能量"),
            dict(kind="amount", box=[12, 0, 20, 10], text="4千焦"),
        ]
        for u in ids
    }
    trials = []
    for actor, rows in design(ids, 17).items():
        for row in rows:
            manual = row["condition"] == "manual"
            active = 14000 if manual else 7200
            trials.append(
                dict(
                    uid=row["uid"],
                    annotator=actor,
                    condition=row["condition"],
                    active_ms=active,
                    wait_ms=100,
                    pause_ms=200,
                    total_ms=active + 300,
                    regions=refs[row["uid"]][: 1 if manual else 2],
                    confirmed=True,
                )
            )
    z = summarize_trials(trials, refs)
    assert z["manual"]["miss_rate"] == 0.5 and z["assisted"]["miss_rate"] == 0
    assert z["manual"]["mean_active_s"] == 14 and z["assisted"]["mean_active_s"] == 7.2
    assert z["paired_images"] == 12 and z["manual"]["missed"] == 12
    for bad in (
        {"confirmed": False},
        {"active_ms": 0},
        {"total_ms": 10},
        {"annotator": "01"},
        {"pause_ms": -20},
    ):
        with pytest.raises(ValueError):
            summarize_trials([dict(trials[0], **bad)] + trials[1:], refs)
    with pytest.raises(ValueError):
        summarize_trials(trials[:-1] + [trials[0]], refs)
