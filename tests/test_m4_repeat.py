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
