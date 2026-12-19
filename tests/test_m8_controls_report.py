from copy import deepcopy

import pytest


def synthetic():
    rounds = []
    for n in (1, 2, 3):
        slots = {}
        for arm in ("A", "B"):
            for seed in (17, 43, 89):
                nsel = 15 if arm == "A" else 13
                full = [f"{n}-{i}" for i in range(20)]
                slots[arm + str(seed)] = dict(
                    spent_ms=148000 if arm == "A" else 149000,
                    cap_ms=150000,
                    underfilled=False,
                    original_ms=190000,
                    boxes=nsel * 17,
                    original_boxes=340,
                    selected=full[:nsel],
                    full=full,
                    layers=dict(clear=nsel),
                    original_layers=dict(clear=20),
                    stratum_distance=0.0,
                )
        rounds.append(dict(round=n, arms=slots, allocation="a", review="r"))
    return dict(rounds=rounds, budget_ms=150000)


def test_cost_table_keeps_distinct_products_separate_from_references():
    from scripts.m8_controls_report import costs

    d = synthetic()
    a = costs(d)
    assert a["time"]["A"]["references"] == 135
    assert a["time"]["A"]["distinct_products"] == 45
    assert a["time"]["B"]["references"] == 117
    assert a["original"]["B"]["review_s"] == 1710
    assert a["max_abs_gap_s"] == 1
    assert a["time"]["A"]["review_s"] == 9 * 148
    assert len(a["pairs"]) == 9 and not a["underfilled"]
    assert "1-0" not in str(a)
    for k, v in dict(spent_ms=151000, selected=["bad"], underfilled=True).items():
        corrupted = deepcopy(d)
        corrupted["rounds"][0]["arms"]["B17"][k] = v
        with pytest.raises(ValueError):
            costs(corrupted)


def test_cohort_differences_are_paired_and_incomplete_groups_are_refused():
    from scripts.m8_controls_report import contrasts

    scores = {}
    per_image = {}
    for mode in ("original", "time", "exposure"):
        for a in ("A", "B"):
            for s in (17, 43, 89):
                key = mode + "-" + a + str(s)
                tp = 4 + int(a == "B")
                scores[key] = dict(
                    seed=s,
                    arm=a,
                    mode=mode,
                    validation="v",
                    field_f1=2 * tp / (tp + 5),
                    full_f1=2 * tp / (tp + 5),
                    map50=0.95,
                    text_accuracy=0.77,
                )
                per_image[key] = {
                    k: [dict(tp=tp, fp=0, fn=5 - tp) for i in range(30)]
                    for k in ("baseline", "full")
                }
    result = contrasts(scores, per_image)
    assert result["time_B_minus_A"]["baseline"]["mean_pp"] == pytest.approx(100 / 9)
    assert result["exposure_minus_original_A"]["full"]["mean_pp"] == 0
    assert result["time_B_minus_A"]["map50_pp"] == [0, 0, 0]
    for k, v in (("validation", "other"), ("arm", "B"), ("field_f1", 0.1)):
        wrong = deepcopy(scores)
        wrong["time-A89"][k] = v
        with pytest.raises(ValueError):
            contrasts(wrong, per_image)
    scores.pop("time-A17")
    with pytest.raises(ValueError):
        contrasts(scores, per_image)
