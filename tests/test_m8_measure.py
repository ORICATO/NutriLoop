"""Independent, counted outcomes. No test-set or demo inputs to the M8 scoring path."""

from dataclasses import replace
from types import SimpleNamespace

import pytest


def test_reject_non_validation_roles_in_validation_engine(five):
    from scripts.m8_validation import inputs_ok

    by = {"dev": dict(regions=[dict(image_id="dev")])}
    ref = {"dev": (SimpleNamespace(usage="validation", image_id="dev"), five)}
    inputs_ok(by, ref, expected=1)
    for role in ("test", "demo", "pool", "timing", "feedback", "external_check"):
        with pytest.raises(ValueError):
            inputs_ok(
                by,
                {"dev": (SimpleNamespace(usage=role, image_id="dev"), five)},
                expected=1,
            )
    with pytest.raises(ValueError):
        inputs_ok({"dev": dict(regions=[dict(image_id="other")])}, ref, expected=1)
    with pytest.raises(ValueError):
        inputs_ok(by, ref, expected=30)


def test_measure_reference_mistakes_separately_and_count_exact_tables(five):
    from nutri.fields.parse import parse
    from nutri.fields.refine import resolve
    from scripts.m8_validation import measure

    truth = parse(five)
    pred = resolve(five)
    pred.fields[0] = replace(pred.fields[0], nrv_percent=0)
    pred.fields[1] = replace(pred.fields[1], status="review", value=None)
    pred.fields[2] = replace(pred.fields[2], value=120)
    score = measure([(truth, pred, five, five)])
    assert (score["tp"], score["fp"], score["fn"]) == (3, 1, 2)
    assert score["nrv_wrong"] == 1 and score["nrv_correct"] == 4
    assert score["tables_exact"] == 0 and score["decimal"] == 1
    assert score["nrv_emitted"] == 5 and score["images"] == 1
    assert score["amount_emitted"] == 4
    assert score["amount_mispaired"] == 0


def test_correct_value_from_a_wrong_box_still_counts_as_mispaired(five):
    from nutri.fields.parse import parse
    from nutri.fields.refine import resolve
    from scripts.m8_validation import measure

    truth = parse(five)
    pred = resolve(five)
    pred.fields[1].evidence.update(amount="a3")
    pred.fields[2].evidence.update(reference="p1")
    score = measure([(truth, pred, five, five)])
    assert (
        score["tp"] == 5
        and score["amount_mispaired"] == 1
        and score["nrv_mispaired"] == 1
    )


def test_candidate_guard_checks_coverage_release_errors_and_latency():
    from scripts.m8_validation import guard

    old = dict(
        images=30,
        reference_fields=150,
        field_f1=0.80,
        nrv_correct=95,
        amount_emitted=110,
        fp=1,
        nrv_wrong=5,
        serious=8,
        decimal=1,
        tables_exact=12,
        p95_ms=600,
        amount_mispaired=2,
        nrv_mispaired=6,
    )
    candidate = dict(old, field_f1=0.85)
    assert guard(old, candidate)["passed"]
    for k, v in dict(
        field_f1=0.8,
        nrv_correct=94,
        amount_emitted=109,
        fp=2,
        nrv_wrong=6,
        serious=9,
        decimal=2,
        tables_exact=11,
        p95_ms=661,
        amount_mispaired=3,
        nrv_mispaired=7,
        images=29,
        reference_fields=140,
        p95_invalid=True,
    ).items():
        x = dict(candidate, **{k: v})
        if k == "p95_invalid":
            x["p95_ms"] = float("nan")
        assert not guard(old, x)["passed"], k
