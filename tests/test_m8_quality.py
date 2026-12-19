"""Parser v2 contracts independent of any real sample IDs or assessment data."""

from dataclasses import asdict, replace
from decimal import Decimal

import pytest


def tweak(regs, rid, **changes):
    assert any(r.region_id == rid for r in regs)
    return [replace(r, **changes) if r.region_id == rid else r for r in regs]


def decision(regs):
    from nutri.fields.refine import resolve

    return resolve(regs, mode="quality")


def get(out, nutrient):
    return next(f for f in out.fields if f.nutrient == nutrient)


def test_contained_same_label_one_anchor_preserves_zero_and_does_not_modify_input(five):
    base = tweak(tweak(five, "a5", text="0mg"), "p5", text="0%")
    n = next(r for r in five if r.region_id == "n5")
    larger = replace(
        n,
        region_id="copy",
        box=(3, 207, 158, 232),
        detection_confidence=0.4,
        ocr_confidence=0.98,
    )
    regs = tweak(
        base,
        "n5",
        box=(81, 210, 105, 230),
        detection_confidence=0.93,
        ocr_confidence=0.96,
    ) + [larger]
    before = [asdict(r) for r in regs]
    result = decision(regs)
    f = get(result, "sodium")
    assert f.status == "ok" and f.value == 0 and f.unit == "mg" and f.nrv_percent == 0
    assert f.evidence["name"] == "n5" and result.notes["copy"] == "duplicate"
    assert [asdict(r) for r in regs] == before
    assert decision(list(reversed(regs))).fields == result.fields


@pytest.mark.parametrize(
    "box", [(14, 234, 130, 250), (14, 216, 130, 236), (141, 210, 165, 230)]
)
def test_two_distinct_anchors_are_not_resolved_by_confidence(five, box):
    n = next(r for r in five if r.region_id == "n5")
    f = get(
        decision(
            five + [replace(n, region_id="near", box=box, detection_confidence=0.54)]
        ),
        "sodium",
    )
    assert f.status != "ok" and f.value is None
    assert "duplicate_name" in f.issues


def test_invalid_cross_row_ocr_is_not_an_extra_quantity(five):
    near = tweak(five, "a2", text="3.2g")
    bad = replace(near[3], region_id="noise", box=(169, 47, 240, 114), text="7+")
    result = decision(near + [bad])
    assert get(result, "energy").value == 1680 and get(
        result, "protein"
    ).value == Decimal("3.2")
    assert result.notes["noise"] == "invalid_format"


def test_invalid_unit_is_explained_even_without_accepted_candidate(five):
    f = get(decision(tweak(five, "a5", text="1.1g")), "sodium")
    assert f.status == "review" and f.value is None and "wrong_unit" in f.issues
    assert f.nrv_percent == 16


@pytest.mark.parametrize(
    "label,issue",
    [
        ("2 5g", "unknown_amount"),
        ("3..2g", "unknown_amount"),
        ("32g", "low_confidence"),
        ("13g", "low_confidence"),
    ],
)
def test_malformed_values_and_uncertain_decimal_readings_are_never_admitted(
    five, label, issue
):
    f = get(decision(tweak(five, "a2", text=label, ocr_confidence=0.18)), "protein")
    assert f.status == "review" and f.value is None and issue in f.issues
    assert f.reference_status == "ok"


def test_weak_percent_is_independent_and_gt_100_is_allowed(five):
    f = get(decision(tweak(five, "p3", text="150%", ocr_confidence=0.30)), "fat")
    assert f.value == 12 and f.status == "ok" and f.reference_status == "review"
    assert f.nrv_percent is None and "reference_confidence" in f.issues
    assert (
        get(
            decision(tweak(five, "p3", text="150%", ocr_confidence=0.99)), "fat"
        ).nrv_percent
        == 150
    )


def test_competing_numeric_results_do_not_get_silently_merged(five):
    a = next(r for r in five if r.region_id == "a2")
    f = get(
        decision(
            five + [replace(a, region_id="dup", text="84 g", ocr_confidence=0.97)]
        ),
        "protein",
    )
    assert f.status == "review" and f.value is None


def test_bad_header_or_missing_table_cannot_fabricate_a_basis(five):
    assert all(f.status != "ok" for f in decision(five[1:]).fields)
    assert all(
        f.status != "ok" for f in decision(tweak(five, "b", text="每大概一杯")).fields
    )
    assert all(
        f.status != "ok" for f in decision(tweak(five, "b", ocr_confidence=0.22)).fields
    )


def test_conflicting_explicit_row_cannot_be_assigned(five):
    rows = tweak(tweak(five, "n2", row_id="r2"), "a2", row_id="r5")
    f = get(decision(rows), "protein")
    assert f.status == "review" and not f.value


def test_names_with_unreliable_overlapping_noise_do_not_take_good_values(five):
    n = next(r for r in five if r.region_id == "n2")
    copy = replace(
        n,
        region_id="other",
        text="白日月",
        box=(14, 94, 130, 117),
        detection_confidence=0.23,
        ocr_confidence=0.5,
    )
    result = decision(five + [copy])
    assert result.notes["other"] == "cross_row"
    assert get(result, "protein").status == "ok"


def test_no_cross_sample_or_duplicate_evidence_ids(five):
    with pytest.raises(ValueError):
        decision(five + [five[1]])
    with pytest.raises(ValueError):
        decision(tweak(five, "p3", image_id="another"))
