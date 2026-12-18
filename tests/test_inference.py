import pytest


def det(k, x1, y1, x2, y2, c=0.9):
    return dict(kind=k, box=[x1, y1, x2, y2], confidence=c)


def test_suppress_duplicate_two_views_and_filter_background():
    from nutri.service.inference import select_regions

    table = det(0, 50, 50, 500, 400)
    regs = [
        table,
        det(1, 230, 58, 290, 72),
        det(2, 65, 130, 110, 150),
        det(2, 68, 130, 111, 151, 0.3),
        det(2, 630, 103, 720, 124),
    ]
    picked = select_regions(regs, {"nms_iou": 0.44, "table_score": 0.09, "score": 0.16})
    assert len(picked) == 3
    assert sum(x["kind"] == 0 for x in picked) == 1
    assert picked[-1]["confidence"] == 0.9
    assert not select_regions(regs[1:], {"nms_iou": 0.44, "table_score": 0.09, "score": 0.16})


def test_rows_unseen_text_and_missed_cell_never_become_answers(five):
    from dataclasses import replace

    from nutri.fields.parse import parse
    from nutri.service.inference import editor_regions

    rows = editor_regions(
        list(
            reversed(
                [
                    replace(r, text="错误原文") if r.region_id == "n3" else r
                    for r in five
                    if r.region_id != "a1"
                ]
            )
        )
    )
    assert len(rows) == 16 and "错误原文" in [r.text for r in rows]
    assert not any(x.kind == "amount" and x.row_id == "r1" for x in rows)
    fields = parse(rows)
    assert fields[0].status != "ok" and fields[2].status != "ok"
    assert len(set(r.region_id for r in rows)) == 16


def test_external_images_rejected_without_approved_role():
    from nutri.service.inference import images_for

    for mode in ("test", "validation-test", "locked", "pool", "cold", "../test"):
        with pytest.raises(ValueError):
            images_for(mode)


def test_end_to_end_unreadable_and_empty_cannot_be_valid(five):
    from nutri.fields.types import REGION_KINDS
    from nutri.service.inference import assemble

    selected = [det(REGION_KINDS.index(x.kind), *x.box) for x in five]
    text = [(x.text, 0.96) for x in five if x.kind != "table"]
    result = assemble("fixture", selected, text)
    assert len(result["fields"]) == 5 and all(r["status"] == "ok" for r in result["fields"])
    empty = assemble("fixture", [], [])
    assert len(empty["fields"]) == 5 and not any(r["status"] == "ok" for r in empty["fields"])
    assert all(r["image_id"] == "fixture" for r in empty["fields"])
