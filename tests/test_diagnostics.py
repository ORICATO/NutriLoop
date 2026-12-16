from dataclasses import replace
from decimal import Decimal

import pytest


def test_replay_preserves_true_false_counts():
    from scripts.field_check import run_examples

    report = run_examples()
    assert report["source"] == "synthetic" and not report["training_eligible"]
    assert report["baseline"]["f1"] == 1.0
    assert report["swapped"]["fields"]["f1"] == pytest.approx(0.6)
    assert report["swapped"]["text"]["accuracy"] == 1.0
    assert report["per_100g"] == "8.4" and report["volume_as_mass"] is None
    assert report["invalid_unit"]["status"] == "review"


def test_invalid_or_unreadable_name_is_not_a_valid_nrv(five):
    from nutri.fields.metrics import score_fields
    from nutri.fields.parse import parse

    pred = parse([replace(r, readability="unreadable") if r.region_id == "n3" else r for r in five])
    assert pred[2].nrv_percent is None and pred[2].reference_status != "ok"
    assert score_fields(pred, parse(five))["nrv_accuracy"] == pytest.approx(0.8)


def test_absent_is_not_unreadable_and_zero_remains_zero(five):
    from nutri.fields.metrics import score_fields
    from nutri.fields.parse import parse

    pred = parse(five)
    reference = pred.copy()
    reference[0] = replace(pred[0], status="absent", value=None)
    reference[1] = replace(pred[1], status="unreadable", value=None)
    result = score_fields(pred, reference)
    assert (result["tp"], result["fp"], result["fn"], result["ignored_unreadable"]) == (3, 1, 0, 1)
    assert score_fields([replace(pred[0], value=Decimal(0))], pred)["fp"] == 1


def test_sample_has_fixed_provenance_fields():
    from nutri.fields.types import Sample

    sample = Sample(
        "i", "g", "source", "v0", "train", "zh", "crop", "local", "a" * 64, "b" * 64, 60, 30
    )
    assert sample.is_crop and sample.usage == "unassigned"
    for kw in [dict(handoff=""), dict(sha256="wrong"), dict(width=0), dict(product_group="")]:
        with pytest.raises(ValueError):
            replace(sample, **kw)
