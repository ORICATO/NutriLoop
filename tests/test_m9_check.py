"""Exercise the portable arithmetic against hand-counted products."""

from copy import deepcopy

import pytest


def test_aggregate_weights_products_by_counts_not_image_f1():
    from scripts.m9_check import aggregate

    rows = [[5, 0, 0, 5, 0, "CCCCC"], [0, 0, 5, 0, 1, "TTTTT"]]
    out = aggregate(rows)
    assert out["f1"] == pytest.approx(2 / 3)
    assert (out["tp"], out["fp"], out["fn"], out["tables"]) == (5, 0, 5, 1)
    assert out["coverage"] == 0.5 and out["nrv"] == 0.5
    assert out["errors"] == {"T": 5}


@pytest.mark.parametrize(
    "bad",
    [
        [True, 0, 4, 3, 1, "CTTTT"],
        [3, 0, 1, 1, 0, "CCCTT"],
        [3, 0, 2, 1, 0, "CCCXX"],
        [3, 3, 2, 1, 0, "CCCTT"],
        [3, 1, 2, 5, 1, "CCCTT"],
        [3, 1, 2, 2, 1, "CCCCC"],
    ],
)
def test_inconsistent_score_or_unrecognized_field_is_not_publishable(bad):
    from scripts.m9_check import aggregate

    with pytest.raises(ValueError):
        aggregate([bad])


def test_paired_estimates_use_same_product_index_for_both_arms_and_all_seeds():
    from scripts.m9_check import contrast, resample

    a = [[4, 0, 1, 0, 0, "CCCCT"], [2, 1, 3, 1, 0, "CCTTT"]]
    b = [[3, 0, 2, 0, 0, "CCCTT"], [4, 1, 1, 4, 0, "CCCCT"]]
    draws = [[0, 0], [1, 1], [1, 0], [0, 1]]
    x = resample([a, b], draws)
    y = resample([b, a], draws)
    out = contrast(x, y, [[0, 1]] * len(draws))
    assert out["mean_pp"] == pytest.approx(0)
    assert out["ci95"] == pytest.approx([0, 0])
    assert out["seed_product_ci95"] == pytest.approx([0, 0])
    assert out["verdict"] == "uncertain"
    assert out["per_seed_pp"] == pytest.approx(
        [100 * (14 / 18 - 12 / 17), 100 * (12 / 17 - 14 / 18)]
    )


def test_a_positive_mean_cannot_hide_a_negative_seed():
    from scripts.m9_check import contrast, resample

    best = [[5, 0, 0, 0, 0, "CCCCC"]]
    fair = [[4, 0, 1, 0, 0, "CCCCT"]]
    worst = [[0, 0, 5, 0, 0, "TTTTT"]]
    draws = [[0]] * 20
    a = resample([worst, best], draws)
    c = resample([best, fair], draws)
    out = contrast(a, c, [[0, 0], [1, 1]] * 10)
    assert out["mean_pp"] > 0 and out["ci95"][0] > 0
    assert out["seed_product_ci95"][0] < 0
    assert out["verdict"] == "uncertain"
    assert (
        contrast(resample([worst, fair], draws), resample([best, best], draws))["verdict"]
        == "positive"
    )


def test_regressions_do_not_hide_repairs_or_type_changes():
    from scripts.m9_check import transitions

    old = [[[2, 0, 3, 1, 0, "CRRCT"]]]
    new = [[[2, 1, 3, 4, 0, "RCHCT"]]]
    out = transitions(old, new)
    assert out == {"fixed": {"R": 1}, "lost": {"R": 1}, "kept": 1, "still_wrong": 2}
    with pytest.raises(ValueError):
        transitions(old, new * 2)


def example_draw():
    row = dict(
        selected=list(range(20)),
        boxes=352,
        texts=332,
        ms=200000,
        layers={"a": 20},
        explore=[],
        feasible=None,
    )
    a = {k: deepcopy(row) for k in "ABC"}
    a["B"]["feasible"] = 50
    a["C"].update(explore=[0, 1, 2, 3], feasible=10)
    for arm in "BC":
        a[arm].update(
            evidence={"correct": 100}, random_evidence={"correct": 100}, utility=0, random_utility=0
        )
    return a


def test_matched_draw_checker_catches_invalid_timing_and_label_volume():
    from scripts.m9_check import check_draw

    item = example_draw()
    item["B"]["ms"] = 204000
    check_draw(item, 30)
    for field, value in (
        ("boxes", 353),
        ("texts", 331),
        ("ms", 204001),
        ("ms", 0),
        ("layers", {"b": 20}),
        ("selected", [0] * 20),
        ("selected", [*range(19), 30]),
        ("explore", [0, 1, 2, 25]),
    ):
        bad = deepcopy(item)
        bad["C"][field] = value
        with pytest.raises(ValueError):
            check_draw(bad, 30)


def test_partial_study_cannot_generate_a_result():
    from scripts.m9_check import verify_records

    with pytest.raises(ValueError):
        verify_records({"schema": 1, "records": {}, "draws": {}})


def test_diagnostic_budget_cannot_leak_text_or_invent_training_utility():
    from scripts.m9_check import check_draw

    for change in (
        dict(evidence={"ocr": 99}),
        dict(random_evidence={"x": 100}),
        dict(utility=81),
        dict(utility=0, random_utility=1),
    ):
        bad = example_draw()
        bad["C"].update(change)
        with pytest.raises(ValueError):
            check_draw(bad, 30)


def valid_block():
    from scripts.m9_check import CODES, NAMES, SEEDS, SPLITS

    data = dict(
        schema=1,
        scope="reviewed_pool_replay",
        plan="e" * 64,
        primary="held/exposure/R3/full/C-A",
        independent_external=False,
        locked_test_used=False,
        deployment_changed=False,
        seeds=list(SEEDS),
        codes=CODES,
        products=SPLITS,
        nboot=10000,
        rng=20261228,
        anchor="a" * 64,
        records={},
        draws={f"R{n}-{s}": example_draw() for n in [1, 2, 3] for s in SEEDS},
    )
    for i, name in enumerate(NAMES):
        n = 3 if name.startswith("fixed") else int(name[1])
        data["records"][name] = {}
        for seed in SEEDS:
            steps = (
                [540, 120]
                if name.startswith("fixed")
                else [[540, 120], [900, 194], [1260, 267], [1620, 341]][n]
            )
            key = f"{i * 1000 + seed:064x}"
            data["records"][name][str(seed)] = dict(
                model=key,
                recipe="1" * 64,
                det="2" * 64,
                rec="3" * 64,
                predictions="4" * 64,
                seed=seed,
                round=n,
                arm=name[-1] if n else "R0",
                images=30 + 20 * n,
                boxes=572 + 352 * n,
                texts=542 + 332 * n,
                steps=steps,
                dataset="a" * 64 if not n else f"{n:064x}",
                sets={
                    k: {mode: [[5, 0, 0, 5, 0, "CCCCC"]] * v for mode in ["baseline", "full"]}
                    for k, v in SPLITS.items()
                },
            )
    return data


def test_complete_block_catches_unmatched_exposure_dataset_and_missing_seed():
    from scripts.m9_check import verify_records

    good = valid_block()
    verify_records(good)
    for key, field, value in [
        ("fixedC", "dataset", "a" * 64),
        ("R3B", "recipe", "d" * 64),
        ("R2C", "steps", [1259, 267]),
        ("R1A", "texts", 999),
    ]:
        bad = deepcopy(good)
        bad["records"][key]["43"][field] = value
        with pytest.raises(ValueError):
            verify_records(bad)
    del good["records"]["R3B"]["197"]
    with pytest.raises(ValueError):
        verify_records(good)
