"""No annotation, outcome or test signal may enter the time-budget selection."""

from copy import deepcopy

import pytest


def tiny():
    return (
        dict(
            selected=["x", "y", "z", "u"],
            reasons={
                u: dict(layer="first" if u in ("x", "y") else "second", affected=3)
                for u in "xyzu"
            },
            quotas={"first": 2, "second": 2},
        ),
        {u: 1000 for u in "xyzu"},
    )


def test_matching_ignores_labels_order_outcomes_and_never_exceeds_limit():
    from scripts.m8_budget import matched

    d, ms = tiny()
    a = matched(d, ms, 1, 17, limit=2000)
    assert len(a["selected"]) == 2 and a["layers"] == {"first": 1, "second": 1}
    assert a["spent_ms"] == 2000 and not a["underfilled"]
    d["selected"].reverse()
    for x in d["reasons"].values():
        x["affected"] = 0
        x["reason"] = "unrelated"
    assert a == matched(d, ms, 1, 17, limit=2000)
    b = matched(d, ms, 1, 17, limit=2999)
    assert b["spent_ms"] == 2000 and b["underfilled"]
    assert set(a["selected"]) <= set(d["selected"])


def test_bad_or_incomplete_costs_stop_the_draw():
    from scripts.m8_budget import matched

    d, ms = tiny()
    for bad in (None, -2, True, 0, 1.3):
        with pytest.raises(ValueError):
            matched(d, dict(ms, x=bad), 1, 17, limit=2000)
    with pytest.raises(ValueError):
        matched(d, {}, 1, 17, limit=2000)
    with pytest.raises(ValueError):
        matched(d, ms, 1, 17, limit=300)
    with pytest.raises(ValueError):
        matched(dict(d, selected=["x", "x", "y", "z"]), ms, 1, 17, limit=2000)
    with pytest.raises(ValueError):
        matched(dict(d, quotas={"first": 3, "second": 1}), ms, 1, 17, limit=2000)


def test_only_exposure_condition_can_change_number_of_steps():
    from scripts.m8_budget import recipe_for

    base = {
        "det": {"batch": 4, "baseline_steps": 540},
        "rec": {"batch": 32, "baseline_steps": 120},
    }
    before = deepcopy(base)
    stats = {"images": 90, "readable_texts": 1600}
    anchor = {"images": 30, "readable_texts": 542}
    limited = recipe_for(base, anchor, stats, 17, "time")
    assert (limited["det"]["baseline_steps"], limited["rec"]["baseline_steps"]) == (
        540,
        120,
    )
    wide = recipe_for(base, anchor, stats, 17, "exposure")
    assert (wide["det"]["baseline_steps"], wide["rec"]["baseline_steps"]) == (1620, 354)
    assert base == before
    for mode in ("tune", None):
        with pytest.raises(ValueError):
            recipe_for(base, anchor, stats, 17, mode)
    with pytest.raises(ValueError):
        recipe_for(base, anchor, dict(stats, images=91), 17, "exposure")


def test_time_and_exposure_never_admit_out_of_scope_ids():
    from scripts.m8_budget import membership

    first = {str(i) for i in range(30)}
    blocks = [[str(i) for i in range(j, j + 20)] for j in (30, 50, 70)]
    keep = [b[:10] for b in blocks]
    expected = membership(first, blocks, keep)
    assert len(expected) == 60 and first <= set(expected)
    for bad in (
        [*keep[:2], ["P01"]],
        [keep[0], keep[0], keep[2]],
        [*keep[:2], ["70", "70"]],
        [*keep[:2], []],
    ):
        with pytest.raises(ValueError):
            membership(first, blocks, bad)
