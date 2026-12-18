"""Secondary timing and replay checks cannot replace primary outcomes."""

import pytest


def test_replay_order_contains_21_models_and_is_balanced_with_original():
    from scripts.m4_repeat import order

    slots = order()
    assert len(slots) == len(set(slots)) == 21
    for seed in (17, 43, 89):
        assert (0, "R0", seed) in slots
        for n in (1, 2, 3):
            first, second = "B", "A"
            assert slots.index((n, first, seed)) + 1 == slots.index((n, second, seed))


def test_replay_requires_exact_historical_cards_and_both_outputs(tmp_path):
    from scripts.m4_repeat import confirm
    from scripts.m4_replay import target

    for n, arm in ((0, "A"), (False, "R0"), (3, "R0")):
        with pytest.raises(ValueError):
            target(n, arm, 17, tmp_path)
    card = dict(
        model="one",
        round=2,
        strategy="B",
        seed=17,
        config="cfg",
        dataset="train",
        validation="v",
        source=dict(commit="src", sha256="zip"),
        metrics=dict(field_f1=0.76, text_accuracy=0.92, map50=0.87, p95_ms=550.0),
    )
    r = dict(
        model="one",
        round=2,
        strategy="B",
        seed=17,
        config="cfg",
        dataset="train",
        validation="v",
        code="src",
        archive="zip",
        field_f1=0.76,
        text_accuracy=0.92,
        map50=0.87,
        original_latency=dict(p95_ms=550.0),
        replay_latency=dict(p95_ms=608.0),
        fields=150,
        images=30,
        scope="validation",
        training_run=False,
        locked_test_present=False,
        training_set_present=False,
        checks={"precision": True},
        device="gpu:0",
    )
    confirm(card, r)
    for bad in (
        {"model": "two"},
        {"field_f1": 0.77},
        {"archive": "unknown"},
        {"checks": {"x": False}},
        {"scope": "test"},
        {"fields": 149},
        {"locked_test_present": True},
        {"seed": 43},
        {"replay_latency": {"p95_ms": float("nan")}},
    ):
        with pytest.raises(ValueError):
            confirm(card, dict(r, **bad))


def test_portable_replay_check_preserves_primary_measurement_and_scope():
    from scripts.audit_m4 import check_replay
    from scripts.m4_repeat import order

    cards = []
    rows = []
    for n, a, seed in order():
        basic = dict(
            model=f"r{n}{a}{seed}",
            round=n,
            strategy=a,
            seed=seed,
            validation="val",
            config="recipe",
            dataset="train",
        )
        cards.append(
            dict(
                **basic,
                source={"commit": "local", "sha256": "zip"},
                metrics={
                    "p50_ms": 210.0,
                    "p95_ms": 515.0,
                    "field_f1": 0.8,
                    "map50": 0.9,
                    "text_accuracy": 0.98,
                },
            )
        )
        rows.append(
            dict(
                **basic,
                scope="validation",
                images=30,
                fields=150,
                device="gpu:0",
                training_run=False,
                locked_test_present=False,
                training_set_present=False,
                checks={"e2e": True},
                code="local",
                archive="zip",
                field_f1=0.8,
                map50=0.9,
                text_accuracy=0.98,
                original_latency={"p50_ms": 210.0, "p95_ms": 515.0},
                replay_latency={"p50_ms": 200.0, "p95_ms": 555.0},
            )
        )
    report = dict(
        scope="validation",
        models=21,
        unique_images=30,
        image_evaluations=630,
        field_evaluations=3150,
        secondary_measurements_only=True,
        original_measurements_preserved=True,
        order="reverse_of_primary_evaluation",
        records=rows,
        validation="val",
    )
    check_replay(report, cards)
    for new in (
        rows[::-1],
        rows[1:],
        rows[:1] + rows[:1] + rows[2:],
        [dict(rows[0], scope="test")] + rows[1:],
        [dict(rows[0], original_latency={"p50_ms": 210.0, "p95_ms": 555.0})] + rows[1:],
    ):
        with pytest.raises(ValueError):
            check_replay(dict(report, records=new), cards)
