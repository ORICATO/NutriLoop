from dataclasses import replace

import pytest

from nutri.fields.parse import parse
from nutri.experiment.matched import Signal


def diagnosis(five, predicted, truth=None):
    from nutri.experiment.actionable import diagnose

    return diagnose(truth or parse(five), five, predicted)


def test_nrv_is_a_secondary_issue_and_never_a_primary_training_bonus(five):
    observed = [replace(r, text="99%") if r.region_id == "p2" else r for r in five]
    item = diagnosis(five, observed)
    assert item.signal == Signal("text", 1, 0)
    assert item.fields["protein"] == "nrv_only"
    assert diagnosis(five, five).signal == Signal("none", 0, 0)


def test_real_transcription_and_missing_box_have_evidence(five):
    missing = [r for r in five if r.region_id != "a1"]
    damaged = [replace(r, text="81 克") if r.region_id == "a2" else r for r in missing]
    item = diagnosis(five, damaged)
    assert item.fields["energy"] == "det"
    assert item.fields["protein"] == "ocr"
    assert item.signal == Signal("row", 2, 4)


def test_error_not_fixed_by_ideal_boxes_and_text_does_not_get_training_credit(five):
    unreadable = [replace(r, text="特殊印刷名称") if r.region_id == "n1" else r for r in five]
    item = diagnosis(unreadable, [r for r in unreadable if r.region_id != "a1"], parse(five))
    assert item.fields["energy"] == "parser"
    assert item.signal.utility == 0


def test_shared_table_loss_cannot_outscore_every_diverse_problem(five):
    item = diagnosis(five, [])
    assert item.signal == Signal("missing", 5, 3)
    assert set(item.fields.values()) == {"det"}


def test_mixed_products_and_duplicate_evidence_are_rejected(five):
    with pytest.raises(ValueError):
        diagnosis(five, [replace(r, image_id="other") for r in five])
    with pytest.raises(ValueError):
        diagnosis(five, five + [five[-1]])
    with pytest.raises(ValueError):
        diagnosis(five, five, parse(five)[:-1])


def test_cannot_match_one_detection_to_two_cells(five):
    from nutri.experiment.actionable import match_cells

    qty = five[3]
    same = replace(qty, region_id="dup")
    assert len(match_cells([qty, same], [replace(qty, region_id="observed")])) == 1
