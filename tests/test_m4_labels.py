from dataclasses import replace

import pytest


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
