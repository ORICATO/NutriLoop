from copy import deepcopy
from dataclasses import asdict, replace

import pytest


def tiny_report():
    return {
        k: dict(
            images=n, reference_fields=n * 5, field_f1=f1, decimal=0, serious=0, fp=0
        )
        for k, n, f1 in [("glare", 4, 0.8), ("curve", 16, 0.95), ("dim", 10, 0.93)]
    }


def test_missing_groups_and_a_worse_minimum_cannot_pass_via_higher_average():
    from scripts.m8_groups import group_guard

    old = tiny_report()
    assert group_guard(old, deepcopy(old))["passed"]
    new = deepcopy(old)
    new["curve"]["field_f1"] = 1.0
    new["glare"]["field_f1"] = 0.78
    assert group_guard(old, new)["reasons"] == ["worst_group_f1"]
    for key in ("serious", "decimal", "fp"):
        new = deepcopy(old)
        new["dim"][key] = 1
        assert key + "@dim" in group_guard(old, new)["reasons"]
    for row in [
        dict(field_f1=None),
        dict(field_f1=2.0),
        dict(field_f1=float("nan")),
        dict(reference_fields=10),
        dict(images=1),
    ]:
        with pytest.raises(ValueError):
            group_guard(old, dict(old, glare=dict(old["glare"], **row)))
    with pytest.raises(ValueError):
        group_guard(old, {k: v for k, v in old.items() if k != "curve"})


def test_groups_require_the_same_30_validation_products_and_omit_label_content(five):
    from nutri.fields.types import Sample
    from nutri.studio.codec import link_rows
    from scripts.m8_groups import groups

    raw, refs, fac = {}, {}, {}
    for i in range(30):
        u = "id%02d" % i
        s = Sample(
            u,
            "g" + u,
            "fixture",
            "r",
            "development",
            "zh",
            "package",
            "local",
            "a" * 64,
            "b" * 64,
            350,
            250,
            "validation",
        )
        refs[u] = (s, [replace(x, image_id=u) for x in link_rows(five)])
        raw[u] = dict(raw=[], regions=[dict(asdict(x), image_id=u) for x in five])
        fac[u] = "curve" if i < 10 else "dim"
    result = groups(raw, refs, fac)
    assert result["full"]["dim"]["tp"] == 100
    assert result["extra_rows"]["reference_rows"] == 0
    assert result["changes"]["amount"]["retained"] == 150
    assert result["paired_delta_pp"]["field_f1"]["ci95"] == [0, 0]
    assert "千焦" not in str(result) and "id05" not in str(result)
    with pytest.raises(ValueError):
        groups(raw, refs, {})
    s, x = refs["id04"]
    refs["id04"] = replace(s, usage="timing"), x
    with pytest.raises(ValueError):
        groups(raw, refs, fac)


def test_synchronous_bootstrap_keeps_whole_product_and_seed_pairs():
    from scripts.m8_groups import paired_delta

    a = [[dict(tp=5, fp=0, fn=0), dict(tp=0, fp=0, fn=5)]] * 3
    b = [[dict(tp=5, fp=0, fn=0), dict(tp=5, fp=0, fn=0)]] * 3
    assert paired_delta(a, a)["ci95"] == [0.0, 0.0]
    diff = paired_delta(a, b)
    assert diff["mean_pp"] == pytest.approx(100 / 3)
    assert diff["ci95"] == [0.0, 100.0] and diff["products"] == 2
    assert diff == paired_delta(a, b)
    with pytest.raises(ValueError):
        paired_delta(a, b[:-1])
    with pytest.raises(ValueError):
        paired_delta(a, [b[0][1:]] * 3)
    with pytest.raises(ValueError):
        paired_delta(a, [b[0][0:1] + [dict(tp=3, fp=0, fn=1)]] * 3)
