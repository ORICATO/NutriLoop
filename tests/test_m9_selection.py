from dataclasses import replace

import pytest

from nutri.experiment import select


def selector():
    from nutri.experiment import matched

    return matched


def rows(n=30):
    return [
        selector().Candidate(
            uid=str(i),
            product=f"p{i}",
            layer="a" if i % 3 else "b",
            boxes=19 if i % 5 else 17,
            texts=18 if i % 5 else 16,
            ms=1000 + i,
        )
        for i in range(n)
    ]


def test_holdout_depends_only_on_group_and_layer_and_excludes_duplicate_products():
    m = selector()
    batch = rows(38)
    held, pool = m.split_batch(batch, 1)
    assert len(held) == 8 and len(pool) == 30
    assert {r.product for r in held}.isdisjoint(r.product for r in pool)
    assert sum(r.layer == "a" for r in held) == 5
    changed = [replace(r, ms=r.ms * 3, texts=6) for r in reversed(batch)]
    assert {r.uid for r in m.split_batch(changed, 1)[0]} == {r.uid for r in held}
    with pytest.raises(ValueError):
        m.split_batch(batch[:-1] + [replace(batch[-1], product="p0")], 1)


def test_equal_exposure_depends_on_actual_readable_texts_and_keeps_base_intact():
    m = selector()
    base = {"det": {"baseline_steps": 540}, "rec": {"baseline_steps": 120}}
    plan = m.recipe_for(base, 131, 90, 1600, "exposure")
    assert plan["det"]["baseline_steps"] == 1620
    assert plan["rec"]["baseline_steps"] == 354
    assert base["rec"]["baseline_steps"] == 120
    fixed = m.recipe_for(base, 131, 90, 1600, "fixed")
    assert (fixed["det"]["baseline_steps"], fixed["rec"]["baseline_steps"]) == (540, 120)
    for val in (0, -1, 543.2, True):
        with pytest.raises(ValueError):
            m.recipe_for(base, 131, 90, val, "exposure")


def test_matched_selection_obeys_every_budget_and_is_invariant_to_input_order():
    m = selector()
    batch = rows(26)
    a = m.draw(batch, 1, 17, "A")
    signals = {
        r.uid: m.Signal("basis", 5, 4) if r.uid not in a["ids"] else m.Signal("none", 0, 0)
        for r in batch
    }
    assert m.draw(batch[::-1], 1, 17, "A", signals) == a
    for arm in "BC":
        b = m.draw(batch, 1, 17, arm, signals)
        assert b == m.draw(batch[::-1], 1, 17, arm, signals)
        assert b["ids"] != a["ids"]
        assert len(set(b["ids"])) == 20
        for key in ("layers", "boxes", "texts"):
            assert b[key] == a[key]
        assert 50 * abs(a["ms"] - b["ms"]) <= a["ms"]
        if arm == "C":
            assert len(b["explore"]) == 4
            assert set(b["explore"]) <= set(a["ids"]) & set(b["ids"])
    with pytest.raises(ValueError):
        m.draw(batch, 1, 17, "C", {**signals, "other": m.Signal("none", 0, 0)})


def test_must_keep_random_control_if_only_budget_feasible_draw():
    m = selector()
    batch = rows(21)
    a = m.draw(batch, 3, 43, "A")
    other = [r for r in batch if r.uid not in a["ids"]][0]
    signals = {
        r.uid: m.Signal("unit", 5, 4) if r == other else m.Signal("none", 0, 0) for r in batch
    }
    for change in ({"ms": 50000}, {"boxes": 99}, {"texts": 1}):
        altered = [replace(r, **change) if r == other else r for r in batch]
        for arm in "BC":
            assert m.draw(altered, 3, 43, arm, signals)["ids"] == a["ids"]


def test_old_stratified_random_selection_is_still_the_control():
    m = selector()
    batch = rows(26)
    groups = [dict(uid=r.uid, product_group=r.product, stratum=r.layer) for r in batch]
    q = select.quotas(groups, 20, "R1")
    assert m.draw(batch, 1, 43, "A")["ids"] == sorted(select.select(groups, {}, q, "A", 43))
