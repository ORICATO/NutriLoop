import random
from dataclasses import replace
from decimal import Decimal

import pytest


def edit(blocks, identifier, **changes):
    return [replace(r, **changes) if r.region_id == identifier else r for r in blocks]


def read(blocks):
    from nutri.fields.parse import parse

    return parse(blocks)


def test_standard_five_row_table_can_be_shuffled(five):
    random.Random(17).shuffle(five)
    fields = read(five)
    assert [f.nutrient for f in fields] == ["energy", "protein", "fat", "carbohydrate", "sodium"]
    assert all(f.status == "ok" and not f.needs_review for f in fields)
    assert fields[0].value == Decimal("1680") and fields[0].unit == "kJ"
    assert fields[1].basis.quantity == 100 and fields[1].basis.unit == "g"
    assert fields[1].raw_text["amount"] == "8.4 克"
    assert fields[1].evidence["amount"] == "a2" and fields[1].evidence["basis"] == "b"
    assert len({f.evidence["amount"] for f in fields}) == 5
    assert fields[-1].nrv_percent == 16 and fields[-1].value == 320 and fields[-1].unit == "mg"


def test_swapped_equal_units_and_perfect_ocr(five):
    from nutri.fields.metrics import score_fields, score_text

    right = read(five)
    p, q = [next(r for r in five if r.region_id == key) for key in ("a2", "a3")]
    wrong = edit(edit(five, "a2", box=q.box), "a3", box=p.box)
    matches = score_fields(read(wrong), right)
    assert (matches["tp"], matches["fp"], matches["fn"]) == (3, 2, 2)
    assert matches["f1"] == pytest.approx(0.60)
    cells = lambda table: {r.region_id: r.text for r in table if r.kind != "table"}
    assert score_text(cells(wrong), cells(five))["accuracy"] == 1
    assert score_text(cells(wrong), cells(five))["cer"] == 0


def test_missing_and_unreadable_are_different(five):
    from nutri.fields.metrics import score_fields

    absent = read([r for r in five if r.region_id not in ("n2", "a2", "p2")])
    assert absent[1].status == "missing" and absent[1].value is None
    damaged = read(edit(five, "a2", readability="unreadable"))
    assert damaged[1].status == "unreadable" and damaged[1].value is None
    assert damaged[1].needs_review and damaged[1].evidence["amount"] == "a2"
    result = score_fields(damaged, read(five))
    assert result["fn"] == 1 and result["coverage"] == pytest.approx(0.8)
    assert result["fp"] == 0
    assert read([r for r in five if r.region_id != "a2"])[1].status == "missing"


def test_percent_is_diagnostic_and_never_used_as_amount(five):
    from nutri.fields.metrics import score_fields

    changed = read(edit(five, "p5", text="15%"))
    score = score_fields(changed, read(five))
    assert score["f1"] == 1 and score["nrv_accuracy"] == pytest.approx(0.8)
    swapped = read(edit(five, "a5", text="16%"))[4]
    assert swapped.needs_review and swapped.value is None
    problem = read(edit(five, "p5", text="16 mg"))[4]
    assert problem.nrv_percent is None and problem.reference_status == "review"
    assert problem.value == 320 and problem.unit == "mg"


@pytest.mark.parametrize(
    "text",
    ["320 g", "32Omg", "16%", "320", "3.20.0mg", "-320mg", "NaN mg", "320kg", "0,5mg", "1 2mg"],
)
def test_evidence_of_bad_unit_or_number_demands_review(five, text):
    row = read(edit(five, "a5", text=text))[4]
    assert row.needs_review and row.raw_text["amount"] == text


@pytest.mark.parametrize("text", ["1071干焦(kJ)", "1071千焦(mg)", "1.23,45kJ"])
def test_real_unit_misread_is_not_silently_corrected(five, text):
    row = read(edit(five, "a1", text=text))[0]
    assert row.needs_review


def test_comparator_zero_double_units_and_nrv_over_100(five):
    x = edit(five, "a3", text="＜0.5 克（g）")
    x = edit(edit(x, "p5", text="108％"), "a5", text="0毫克(mg)")
    x = edit(edit(x, "b", text="每100克（g）"), "a1", text="1071千焦(kJ)")
    fields = read(x)
    assert fields[2].operator == "<" and fields[2].value == Decimal("0.5")
    assert fields[4].nrv_percent == 108 and fields[4].value == 0
    assert all(not f.needs_review for f in fields)


def test_missing_ambiguous_or_wrong_basis(five):
    b = next(r for r in five if r.kind == "basis")
    for table in (
        [r for r in five if r.kind != "basis"],
        five + [replace(b, region_id="b2")],
        edit(five, "b", text="每10Og"),
        edit(five, "b", readability="unreadable"),
        edit(five, "a2", basis_id="b2"),
    ):
        assert read(table)[1].needs_review
    f = read(edit(five, "b", text="每份（25克）"))[1]
    assert f.basis.kind == "serving" and f.basis.quantity == 25
    assert read(edit(five, "b", text="每份"))[1].basis.quantity is None
    assert read(edit(five, "b", text="每100毫升"))[1].basis.unit == "mL"


def test_one_box_cannot_match_two_rows_and_ambiguous_predictions_require_review(five):
    amount = next(r for r in five if r.region_id == "a2")
    duplicate = read(five + [replace(amount, region_id="a2b")])
    assert duplicate[1].needs_review and duplicate[1].value is None
    # One tall box overlaps both rows, even though its centre is nearest to row 2.
    merged = edit([r for r in five if r.region_id != "a3"], "a2", box=(170, 90, 240, 155))
    result = read(merged)
    assert result[1].needs_review and result[2].needs_review
    ids = [t.evidence["amount"] for t in result if "amount" in t.evidence]
    assert len(ids) == len(set(ids))


def test_wrong_columns_external_words_and_extra_nutrients(five):
    assert read(edit(five, "a2", box=(5, 90, 15, 110)))[1].needs_review
    assert read(edit(five, "a2", box=(278, 90, 322, 110)))[1].needs_review
    assert read(edit(five, "a2", box=(500, 90, 590, 110)))[1].needs_review
    for key, text in (("n3", "饱和脂肪"), ("n5", "盐")):
        assert sum(f.status == "ok" for f in read(edit(five, key, text=text))) == 4
    duplicate_name = read(edit(five, "n2", text="脂肪"))
    assert duplicate_name[2].needs_review and duplicate_name[1].needs_review
    assert all(f.needs_review for f in read(five + [replace(five[0], region_id="other_table")]))


def test_malformed_and_cross_image_inputs_rejected(five):
    with pytest.raises(ValueError):
        read(five + [five[0]])
    with pytest.raises(ValueError):
        read(edit(five, "n1", image_id="other"))
    with pytest.raises(ValueError):
        replace(five[1], box=(60, 10, 20, 90))
    with pytest.raises(ValueError):
        replace(five[1], box=(0, 10, float("nan"), 90))
    with pytest.raises(ValueError):
        replace(five[1], kind="bad")
    assert all(f.needs_review for f in read([]))


def test_score_uses_one_to_one_and_same_image_basis_comparator(five):
    from nutri.fields.metrics import score_fields

    rows = read(five)
    assert score_fields(rows + [rows[0]], rows)["fp"] == 1
    assert score_fields([replace(f, image_id="other") for f in rows], rows)["tp"] == 0
    assert score_fields(read(edit(five, "b", text="每100mL")), rows)["tp"] == 0
    assert score_fields(read(edit(five, "a3", text="<12克")), rows)["tp"] == 4
    assert score_fields([], rows)["fn"] == 5
    assert score_fields([], [])["f1"] is None
    with pytest.raises(ValueError):
        score_fields(rows, rows + [rows[0]])


def test_text_metric_uses_reference_characters_and_counts_missing_and_extra_cells():
    from nutri.fields.metrics import score_text

    assert score_text(["钠", "32mg"], ["钠", "320mg"])["cer"] == pytest.approx(1 / 6)
    assert score_text(["钠", "32mg"], ["钠", "320mg"])["accuracy"] == pytest.approx(0.5)
    assert score_text({"a": "钠", "b": "0"}, {"a": "钠", "c": "0"})["errors"] == 2
    assert score_text([], [])["accuracy"] is None
    assert score_text(["mg"], ["MG"])["accuracy"] == 0
    assert score_text(["16％"], ["16%"])["accuracy"] == 1


@pytest.mark.parametrize(
    "value,weight,expected",
    [
        ("2.1", "25", "8.4"),
        ("0", "25", "0"),
        ("0.3", "30", "1"),
        ("2.1", None, None),
        ("2.1", "250mL", None),
        ("2.1", "0", None),
        ("2.1", "-25", None),
        ("2.1", "NaN", None),
        ("<0.5", "20", None),
        ("8%", "25", None),
        (None, "40", None),
        ("2.1", "25 克", "8.4"),
    ],
)
def test_mass_only_decimal_conversion(value, weight, expected):
    from nutri.fields.compare import per_100g

    assert per_100g(value, weight) == (Decimal(expected) if expected is not None else None)


def test_field_conversion_preserves_inequality_and_rejects_volume(five):
    from nutri.fields.compare import normalized_mass

    x = read(edit(edit(five, "a3", text="<0.5g"), "b", text="每份(25克)"))[2]
    assert normalized_mass(x) == ("<", Decimal("2"), "g")
    assert normalized_mass(read(edit(five, "b", text="每100mL"))[1]) is None
