"""Selection must operate with no access to any candidate's full target annotation."""

import pytest


def groups():
    return [
        dict(uid=f"C{i:02d}", product_group=f"prod{i}", stratum="curve" if i < 6 else "small")
        for i in range(10)
    ]


def test_strata_count_and_same_seed_without_answers():
    from nutri.experiment.select import quotas, select

    rows = groups()
    q = quotas(rows, 5, "R1")
    assert q == {"curve": 3, "small": 2}
    a = select(rows, {}, q, "A", 17)
    b = select(list(reversed(rows)), {}, q, "A", 17)
    assert len(set(a)) == 5 and a == b
    assert a == select(rows, {"C01": dict(error="unit", affected=5)}, q, "A", 17)
    assert a != select(rows, {}, q, "A", 43)
    assert select(rows, {}, q, "B", 17) == a


def test_feedback_prioritizes_severity_then_affected_and_random_fills():
    from nutri.experiment.select import explain, select

    rows = groups()
    q = {"curve": 3, "small": 2}
    signal = {
        "C01": dict(error="basis", affected=1),
        "C02": dict(error="row", affected=3),
        "C03": dict(error="text", affected=5),
        "C04": dict(error="unit", affected=1),
        "C09": dict(error="missing", affected=2),
    }
    b = select(rows, signal, q, "B", 43)
    assert set(b) & {"C01", "C02", "C03", "C04"} == {"C01", "C02", "C04"}
    assert len(b) == 5 and "C09" in b
    out = explain(rows, signal, q, "B", 43)
    assert out["random_fills"] == 1 and out["selected"] == b
    assert out == explain(list(reversed(rows)), dict(reversed(list(signal.items()))), q, "B", 43)
    assert set(select(rows, signal, q, "A", 43)).intersection(b)
    tied = {r["uid"]: dict(error="text", affected=2) for r in rows}
    tied["C04"]["affected"] = 4
    assert "C04" in select(rows, tied, q, "B", 89)


def test_selection_rejects_duplicate_views_and_incomplete_or_leaked_signals():
    from nutri.experiment.select import select

    rows = groups()
    q = {"curve": 3, "small": 2}
    for bad in (dict(rows[0], uid="copy"), dict(rows[3], product_group="copy")):
        with pytest.raises(ValueError):
            select(rows + [bad], {}, q, "A", 17)
    for s in (
        {"external": {"error": "text", "affected": 3}},
        {"C00": {"error": "text", "affected": 6}},
        {"C00": {"error": "row", "affected": 0}},
        {"C00": {"error": "none", "affected": 5}},
        {"C00": {"error": "bad", "affected": 1}},
        {"C00": {"error": "row", "affected": True}},
        {"C00": {"error": "basis", "affected": 5, "labels": ["a"]}},
    ):
        with pytest.raises(ValueError):
            select(rows, s, q, "B", 17)
    for r in ([dict(rows[0], truth={})] + rows[1:], [dict(rows[0], box=[])] + rows[1:]):
        with pytest.raises(ValueError):
            select(r, {}, q, "B", 17)
    with pytest.raises(ValueError):
        select(rows, {}, dict(curve=7, small=2), "B", 17)


def test_frozen_batches_do_not_overlap_and_exclude_the_30_and_holdouts():
    from nutri.data.freeze import part
    from nutri.experiment.rounds import candidates, parent_models
    from nutri.experiment.select import quotas
    from scripts.assets import HOME

    batches = [candidates(i, HOME) for i in (1, 2, 3)]
    all_ids = set()
    for i, g in enumerate(batches, 1):
        assert len(g) == 40 and not all_ids.intersection(g)
        assert sum(quotas(list(g.values()), 20, f"R{i}").values()) == 20
        all_ids.update(g)
        assert all(set(x) == {"uid", "product_group", "stratum"} for x in g.values())
    assert len(all_ids) == 120
    for role in ("cold", "test", "validation", "demo", "timing"):
        assert not all_ids & {r["image_id"] for r in part(HOME / "m2/private/frozen", role)}
    assert set(parent_models(1, HOME)) == {17, 43, 89}
    for bad in (0, 4, True, "test"):
        with pytest.raises(ValueError):
            candidates(bad, HOME)
