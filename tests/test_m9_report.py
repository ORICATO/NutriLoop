from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from nutri.fields.parse import parse


def test_anonymous_row_tracks_nrv_and_primary_fields_separately(five):
    from scripts.m9_report import anonymous_row

    observed = [replace(r, text="15%") if r.region_id == "p2" else r for r in five]
    original = parse(five)
    item = dict(regions=[asdict(r) for r in observed], raw=[])
    assert anonymous_row(original, item, "full") == [5, 0, 0, 4, 1, "CCCCC"]
    assert anonymous_row(original, dict(regions=[], raw=[]), "full") == [0, 0, 5, 0, 0, "TTTTT"]
    assert item["regions"][0]["image_id"] == "demo-01"


def test_wrong_amount_is_both_fp_and_fn_in_both_parsers(five):
    from scripts.m9_report import anonymous_row

    observed = [replace(r, text="9.4 克") if r.region_id == "a2" else r for r in five]
    item = dict(regions=[asdict(r) for r in observed], raw=[])
    for mode in ("full", "baseline"):
        assert anonymous_row(parse(five), item, mode) == [4, 1, 1, 5, 0, "CVCCC"]


def test_held_and_validation_are_separate_and_product_groups_cannot_leak():
    from scripts.m9_report import check_scope

    val = {
        f"v{i}": (SimpleNamespace(product_group=f"vp{i}", usage="validation"), [])
        for i in range(30)
    }
    held = {f"h{i}": (SimpleNamespace(product_group=f"hp{i}", usage="pool"), []) for i in range(24)}
    check_scope(held, val, {"original"})
    with pytest.raises(ValueError):
        check_scope(held, val, {"hp0"})
    val["v0"][0].product_group = "hp2"
    with pytest.raises(ValueError):
        check_scope(held, val, set())


def test_export_draw_discloses_only_local_slot_numbers_and_group_counts():
    from scripts.m9_report import public_draw

    ids = ["private-uid-1", "private-uid-2"]
    result = public_draw(
        {
            "pick": {
                "ids": ids,
                "explore": ids[:1],
                "layers": {"dim": 2},
                "ms": 2727,
                "boxes": 34,
                "texts": 32,
                "feasible": 2,
            },
            "diagnostic": {
                uid: {"fields": {"energy": "ocr", "sodium": "nrv_only"}, "signal": {"utility": 2}}
                for uid in ids
            },
        },
        {ids[0]: 5, ids[1]: 1},
    )
    assert result["selected"] == [1, 5] and result["explore"] == [5]
    assert result["evidence"] == {"ocr": 2, "nrv_only": 2}
    assert all(s not in str(result) for s in ("private-uid", "energy", "sodium"))


def test_random_reference_is_measured_on_the_same_frozen_parent_predictions():
    from scripts.m9_report import public_draw

    pick = dict(ids=["x"], explore=[], layers={"a": 1}, boxes=17, texts=16, ms=444, feasible=3)
    diag = {
        "x": dict(fields={"energy": "det", "sodium": "nrv_only"}, signal={"utility": 2}),
        "y": dict(fields={"energy": "correct", "sodium": "parser"}, signal={"utility": 0}),
    }
    public = public_draw(dict(pick=pick, diagnostic=diag), {"x": 1, "y": 0}, ["y"])
    assert public["evidence"] == {"det": 1, "nrv_only": 1}
    assert public["random_evidence"] == {"correct": 1, "parser": 1}
    assert public["utility"] == 2 and public["random_utility"] == 0
