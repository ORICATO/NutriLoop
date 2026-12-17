from dataclasses import replace
from decimal import Decimal

import pytest


def test_reviewer_does_not_have_to_move_boxes_off_a_slanted_line(five):
    from nutri.fields.types import Sample
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    s = Sample(
        "demo-01",
        "1",
        "fixture",
        "v1",
        "train",
        "zh",
        "package",
        "local",
        "a" * 64,
        "b" * 64,
        350,
        330,
        "validation",
    )
    # Same row IDs have non-overlapping y intervals due to natural perspective.
    rows = []
    for r in link_rows(five):
        a, b, c, d = r.box
        if r.kind == "table":
            r = replace(r, box=(0, 0, 350, 330))
        elif r.kind != "basis":
            dy = round(0.26 * r.x)
            r = replace(r, box=(a, b + dy, c, d + dy))
        rows.append(r)
    result = truth(s, rows)
    assert len(result) == 5 and result[1].value == Decimal("8.4")
    # This same layout with manually crossed rows must still fail.
    bad = [
        replace(r, row_id={"r2": "r3", "r3": "r2"}.get(r.row_id, r.row_id))
        if r.kind == "amount"
        else r
        for r in rows
    ]
    with pytest.raises(ValueError):
        truth(s, bad)


def test_separated_digit_and_wrong_unit_still_fail_when_tilted():
    from nutri.fields.parse import parse_amount

    assert parse_amount("10８ 毫克(mg)")[1] == 108
    assert parse_amount("４ ８毫克(mg)") is None
    assert parse_amount("49.8克(mg)") is None


def test_missing_or_unconfirmed_core_components_are_rejected(five):
    from nutri.fields.types import Sample
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    s = Sample(
        "demo-01",
        "1",
        "fixture",
        "v1",
        "train",
        "zh",
        "package",
        "local",
        "a" * 64,
        "b" * 64,
        350,
        250,
        "validation",
    )
    for key in ("tab", "b", "a2", "n3", "p5"):
        with pytest.raises(ValueError):
            truth(
                s,
                [
                    replace(r, readability="unreadable") if r.region_id == key else r
                    for r in link_rows(five)
                ],
            )


@pytest.mark.parametrize(
    "text,expected", [("每100g(克)", "g"), ("每100ml（毫升）", "mL"), ("每份(30g)", "g")]
)
def test_unit_repetitions_in_basis_are_consistent(text, expected):
    from nutri.fields.parse import parse_basis

    assert parse_basis(text).unit == expected
    assert parse_basis("每100克(毫升)") is None
