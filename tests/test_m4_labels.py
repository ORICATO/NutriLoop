from dataclasses import replace

import pytest


def test_review_draft_requires_amount_per_extra_row_even_without_nrv(five):
    from nutri.experiment.assist import check_editor_rows
    from nutri.studio.codec import link_rows

    regions = link_rows(five)
    name = replace(
        next(x for x in regions if x.kind == "name"), text="糖", region_id="n6", row_id="extra6"
    )
    amount = replace(
        next(x for x in regions if x.kind == "amount"), text="0克", region_id="a6", row_id="extra6"
    )
    check_editor_rows([*regions, name, amount])
    for orphan in (name, amount):
        with pytest.raises(ValueError):
            check_editor_rows([*regions, orphan])
    with pytest.raises(ValueError):
        check_editor_rows([*regions, name, replace(amount, row_id="extra7")])


def test_pool_transcription_preserves_the_printed_short_form_without_changing_inference(five):
    from test_m2_review_cases import example

    from nutri.fields.parse import NAMES
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    s = replace(example(), usage="pool", batch="R3")

    def labels(text):
        return [
            replace(r, text=text) if r.kind == "name" and r.text == "碳水化合物" else r
            for r in link_rows(five)
        ]

    item = next(x for x in truth(s, labels("碳水化物")) if x.nutrient == "carbohydrate")
    assert item.raw_text["name"] == "碳水化物" and "碳水化物" not in NAMES
    for role, val in [("pool", "碳水合"), ("validation", "碳水化物")]:
        with pytest.raises(ValueError):
            truth(replace(s, usage=role), labels(val))


def test_same_table_split_into_two_panels_with_shared_basis(five):
    from test_m2_review_cases import example

    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    s = replace(example(), usage="pool", batch="R1", width=760)
    labels = []
    for r in link_rows(five):
        if r.kind == "table":
            r = replace(r, box=(0, 0, 760, 250))
        if r.row_id in ("r4", "r5"):
            a, b, c, d = r.box
            dy = -113 if r.kind != "reference_pct" else -126
            r = replace(r, box=(a + 390, b + dy, c + 390, d + dy))
        labels.append(r)
    assert len(truth(s, labels)) == 5
    crossed = [
        replace(r, box=next(x.box for x in labels if x.region_id == "p5"))
        if r.region_id == "p4"
        else r
        for r in labels
    ]
    with pytest.raises(ValueError):
        truth(s, crossed)
    misplaced = [replace(r, box=(48, 37, 98, 58)) if r.region_id == "a4" else r for r in labels]
    with pytest.raises(ValueError):
        truth(s, misplaced)


def test_printed_serving_text_is_retained_for_training_reference(five):
    from test_m2_review_cases import example

    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    s = replace(example(), usage="pool", batch="R1")
    text = "每份食用量:1袋(56克)"

    def labels(v):
        return [replace(x, text=v) if x.kind == "basis" else x for x in link_rows(five)]

    f = truth(s, labels(text))[0]
    assert (
        f.raw_text["basis"] == text and float(f.basis.quantity) == 56 and f.basis.kind == "serving"
    )
    for wrong in ["每份食用量:1袋(5 6克)", "每份食用量:1袋(0克)", "每份食用量:1袋(56千焦)"]:
        with pytest.raises(ValueError):
            truth(s, labels(wrong))


def test_explicit_serving_sentence_only_when_mass_is_unambiguous_on_pool(five):
    from test_m2_review_cases import example

    from nutri.fields.parse import parse_basis
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import truth

    s = replace(example(), usage="pool", batch="R2")

    def labels(v):
        return [replace(x, text=v) if x.kind == "basis" else x for x in link_rows(five)]

    for text, g in [("每份食用量：30克", 30), ("*每份为一支，每支为65克", 65)]:
        f = truth(s, labels(text))[0]
        assert f.raw_text["basis"] == text and f.basis.quantity == g and f.basis.kind == "serving"
        assert parse_basis(text) is None
        with pytest.raises(ValueError):
            truth(replace(s, usage="validation"), labels(text))
    for text in (
        "每份为两支，每支为65克",
        "每份为一支，每包为65克",
        "每份食用量:3 0克",
        "每份食用量:0克",
        "每份食用量:30千焦",
        "每份为一支，每支为6 5克",
    ):
        with pytest.raises(ValueError):
            truth(s, labels(text))
