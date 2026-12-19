from copy import deepcopy

import pytest


def fixtures():
    draws = {}
    for i, s in enumerate(("17", "43", "89")):
        b = [f"b{j}" for j in range(20)]
        a = b[:12] + [f"m{j}" for j in range(4)] + [f"unique{i}-{j}" for j in range(4)]
        draws[s] = {}
        for arm, items in [("A", a), ("B", b)]:
            draws[s][arm] = dict(
                selected=items,
                reasons={u: dict(layer="all") for u in items},
                quotas={"all": 20},
            )
    return draws


def test_exploration_preserves_16_feedback_items_quota_and_increases_coverage_without_labels():
    from scripts.m8_exploration import allocations

    d = fixtures()
    out = allocations(d, 1)
    assert out["coverage"]["C"] == 20 and out["coverage"]["D"] == 28
    for k, v in out["draws"].items():
        assert len(v["C"]) == len(v["D"]) == 20
        assert len(set(v["C"]) & set(d[k]["B"]["selected"])) == 16
        assert len(set(v["D"]) & set(d[k]["B"]["selected"])) == 16
        assert set(v["D"]) <= set(d[k]["A"]["selected"] + d[k]["B"]["selected"])
    other = deepcopy(d)
    for row in other.values():
        for arm in row.values():
            for reason in arm["reasons"].values():
                reason.update(affected=4, label="unused")
    assert allocations(other, 1) == out


def test_infeasible_or_cross_layer_candidates_are_rejected():
    from scripts.m8_exploration import allocations

    d = fixtures()
    d["17"]["A"] = deepcopy(d["17"]["B"])
    with pytest.raises(ValueError):
        allocations(d, 1)
    d = fixtures()
    d["17"]["A"]["reasons"]["b0"]["layer"] = "different"
    with pytest.raises(ValueError):
        allocations(d, 1)
    d = fixtures()
    del d["43"]
    with pytest.raises(ValueError):
        allocations(d, 1)


def test_replacement_targets_respect_capacity_and_original_strata():
    from scripts.m8_exploration import quota

    x = quota({"a": 10, "b": 5, "c": 5}, {"a": 5, "b": 2, "c": 2}, 2, 43)
    assert x == dict(a=2, b=1, c=1)
    y = quota({"a": 10, "b": 5, "c": 5}, {"a": 0, "b": 3, "c": 3}, 2, 43)
    assert y == dict(a=0, b=2, c=2)
    with pytest.raises(ValueError):
        quota({"a": 10, "b": 10}, {"a": 1, "b": 1}, 2, 43)
