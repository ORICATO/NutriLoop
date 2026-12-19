"""Geometry, order and unsupported layout cases; independent of demo filenames."""

from dataclasses import replace
from decimal import Decimal

import pytest
from test_m8_quality import get, tweak


def shifted(regs, slope):
    result = []
    for r in regs:
        dx = r.x - 80
        d = slope * dx if r.kind != "table" else 0
        a, b, c, y = r.box
        result.append(
            replace(
                r,
                box=(a, 0, c, 350)
                if r.kind == "table"
                else (a, b + d + 40, c, y + d + 40),
            )
        )
    return result


def resolve(rows, mode="full", raw=()):
    from nutri.fields.refine import resolve as impl

    return impl(rows, mode=mode, raw=raw)


@pytest.mark.parametrize("slope", [-0.155, -0.08, 0.08, 0.158])
def test_multirow_deskew_does_not_move_or_rewrite_evidence(five, slope):
    regs = shifted(five, slope)
    out = resolve(regs)
    assert [f.value for f in out.fields] == [1680, Decimal("8.4"), 12, 64, 320]
    assert [f.nrv_percent for f in out.fields] == [20, 14, 20, 21, 16]
    assert abs(out.meta["slope"] - slope) < 0.008
    assert [f.evidence["amount"] for f in out.fields] == ["a1", "a2", "a3", "a4", "a5"]
    assert resolve(list(reversed(regs))).fields == out.fields
    assert all(f.status == "ok" for f in resolve(regs, "deskew").fields)


def test_order_disambiguates_overlaps_but_not_two_same_place_values(five):
    regs = []
    for r in five:
        if r.kind not in {"table", "basis"}:
            y = (
                55
                + 0.55 * (r.y - 60)
                + (9 if r.kind in {"amount", "reference_pct"} else 0)
            )
            r = replace(r, box=(r.box[0], y - 14, r.box[2], y + 14))
        regs.append(r)
    assert any(f.status != "ok" for f in resolve(regs, "quality").fields)
    assert all(f.status == "ok" for f in resolve(regs, "ordered").fields)
    assert all(f.status == "ok" for f in resolve(regs).fields)
    a = next(r for r in regs if r.region_id == "a3")
    assert (
        get(resolve(regs + [replace(a, text="19g", region_id="other")]), "fat").status
        == "review"
    )


def test_dropped_middle_cell_or_reference_leaves_a_hole(five):
    regs = shifted([r for r in five if r.region_id not in ("a3", "p2")], -0.11)
    out = resolve(regs)
    assert get(out, "fat").value is None and get(out, "fat").nrv_percent == 20
    assert (
        get(out, "protein").value == Decimal("8.4")
        and get(out, "protein").nrv_percent is None
    )
    assert get(out, "carbohydrate").value == 64 and get(out, "sodium").value == 320


def test_a_single_shared_cell_on_midline_is_not_guessed(five):
    rows = [r for r in five if r.region_id != "a3"]
    rows = tweak(rows, "a2", box=(170, 106, 240, 134))
    out = resolve(rows)
    assert get(out, "fat").value is None and get(out, "protein").value is None


def test_reserve_extra_rows_without_inventing_a_percentage(five):
    n, a = [r for r in five if r.region_id in ("n3", "a3")]
    rows = shifted(
        five
        + [
            replace(n, text="—饱和脂肪", region_id="sat", box=(17, 151, 140, 169)),
            replace(a, text="0.5克", region_id="sat-a", box=(170, 151, 240, 169)),
        ],
        0.06,
    )
    out = resolve(rows)
    assert get(out, "fat").value == 12 and get(out, "carbohydrate").nrv_percent == 21
    assert len(out.extra) == 1
    extra = out.extra[0]
    assert (
        extra["raw_text"]["name"] == "—饱和脂肪"
        and extra["raw_text"]["amount"] == "0.5克"
    )
    assert extra["reference_status"] == "missing" and extra["nrv_percent"] is None


def test_multiple_real_columns_or_extra_raw_table_require_manual_choice(five):
    duplicate = replace(
        five[1], region_id="per_serve", text="每份30克", box=(266, 12, 338, 34)
    )
    for regs, raw in [
        (five + [duplicate], []),
        (five, [dict(kind=0, confidence=0.88, box=[400, 0, 700, 250])]),
        (five, [dict(kind=1, confidence=0.94, box=[266, 12, 338, 34])]),
        (
            five
            + [
                replace(
                    r,
                    region_id="other" + r.region_id,
                    box=(261, r.box[1], 310, r.box[3]),
                )
                for r in five
                if r.kind == "amount"
            ],
            [],
        ),
    ]:
        result = resolve(regs, raw=raw)
        assert all(f.status == "review" and f.value is None for f in result.fields)
        assert result.meta["layout"] in ("ambiguous_layout", "ambiguous_table")


@pytest.mark.parametrize("name", ["蛋白质 Protein", "蛋白质（g）", "蛋白質/protein"])
def test_aliases_preserve_exact_print_and_comparator(five, name):
    regs = tweak(
        tweak(tweak(five, "n2", text=name), "a2", text="0.2克以下"),
        "b",
        text="每包（30克）",
    )
    f = get(resolve(regs), "protein")
    assert f.status == "ok" and f.basis.quantity == 30 and f.operator == "≤"
    assert f.raw_text["name"] == name and f.raw_text["amount"] == "0.2克以下"
    assert f.raw_text["basis"] == "每包（30克）"
    assert get(resolve(tweak(regs, "n2", text="蛋白质 Fat")), "protein").value is None


def test_unavailable_nrv_is_never_guessed_and_not_counted_as_a_complete_table(five):
    regs = [r for r in five if r.kind != "reference_pct"]
    out = resolve(regs)
    assert out.meta["no_reference_detected"] is True
    assert all(
        f.value is not None
        and f.reference_status == "missing"
        and f.nrv_percent is None
        for f in out.fields
    )


def test_single_pair_without_other_evidence_does_not_justify_a_rotation(five):
    r = shifted(five[:5], 0.155)
    out = resolve(r)
    assert out.meta["slope"] == 0 and get(out, "energy").value is None


def test_no_valid_field_reuses_a_cell_and_bad_zero_is_not_accepted(five):
    for slope in [-0.11, 0, 0.125]:
        rows = shifted(tweak(five, "a3", text="0.g"), slope)
        result = resolve(rows)
        assert get(result, "fat").value is None
        for role in ("amount", "reference"):
            used = [f.evidence[role] for f in result.fields if role in f.evidence]
            assert len(set(used)) == len(used)


def test_nearly_half_pitch_column_with_a_hole_must_not_slide_into_the_next_row(five):
    # If a column has fewer values than names, an almost equidistant reading
    # from the first row must not silently become the next nutrient's NRV.
    rows = [r for r in five if r.region_id != "p4"]
    for i in range(1, 4):
        y = 20 + 40 * i + 22
        rows = tweak(rows, "p" + str(i), box=(278, y - 14, 322, y + 14))
    result = resolve(rows)
    assert (
        get(result, "protein").reference_status != "ok"
        or get(result, "protein").nrv_percent == 14
    )
    assert (
        get(result, "fat").reference_status != "ok"
        or get(result, "fat").nrv_percent == 20
    )
    assert get(result, "carbohydrate").nrv_percent is None
    assert get(result, "sodium").nrv_percent == 16


def test_no_header_does_not_invent_a_row_conflict(five):
    result = resolve([r for r in five if r.kind != "basis"])
    assert all(
        "invalid_basis" in f.issues and "row_conflict" not in f.issues
        for f in result.fields
    )


def test_extras_and_parser_provenance_are_exposed_without_rewriting_the_raw_boxes(five):
    from copy import deepcopy
    from dataclasses import asdict

    from nutri.fields.parse import parse
    from nutri.fields.refine import render

    r = shifted(five, 0.14)
    raw = dict(
        regions=[asdict(x) for x in r],
        fields=[x.as_record() for x in parse(r)],
        elapsed_ms=20.0,
    )
    original = deepcopy(raw)
    result = render(raw)
    assert raw == original
    assert result["baseline_fields"] == original["fields"]
    assert result["regions"] == original["regions"]
    assert result["parser_version"] != "v1" and result["layout"]["support"] >= 3
    assert result["parse_ms"] >= 0 and result["elapsed_ms"] >= 20
    assert result["fields"][0]["value"] == "1680"
    assert result["fields"][0]["raw_text"]["amount"] == "1,680 千焦"


def test_unknown_capabilities_reject_multiple_columns_and_avoids_fake_stable_values(
    five,
):
    n = next(r for r in five if r.region_id == "n2")
    out = resolve(
        five
        + [
            replace(
                n,
                region_id="glitch",
                box=(13, 90, 128, 110),
                text="蛋白质",
                row_id="r2",
            ),
            replace(
                n,
                region_id="glitch2",
                box=(13, 90, 128, 110),
                text="蛋白质",
                row_id="r3",
            ),
        ]
    )
    assert get(out, "protein").status == "review"
