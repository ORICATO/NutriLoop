import pytest


@pytest.mark.parametrize(
    "raw,expected",
    [("415千焦/kJ", "kJ"), ("6.3克/g", "g"), ("113毫克／mg", "mg"), ("6.3g/克", "g")],
)
def test_bilingual_units_preserve_amount(raw, expected):
    from nutri.fields.parse import parse_amount

    assert parse_amount(raw)[2] == expected


@pytest.mark.parametrize(
    "raw", ["413千焦/kcal", "113毫克/g", "4克/100g", "3克/g/g", "4g/", "4/g", "4g/mg"]
)
def test_ambiguous_units_are_not_accepted(raw):
    from nutri.fields.parse import parse_amount

    assert parse_amount(raw) is None
