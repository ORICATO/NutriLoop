import pytest


def test_ap_confidence_order_iou_and_one_to_one():
    from nutri.experiment.evaluate import ap50

    targets = {"a": [[0, 0, 10, 10]], "b": [[5, 5, 12, 12]]}
    scores = [("a", 0.80, [0, 0, 10, 10]), ("b", 0.79, [5, 5, 12, 12])]
    assert ap50(targets, scores) == pytest.approx(1.0)
    assert ap50(targets, [("a", 0.99, [20, 20, 30, 30])] + scores) == pytest.approx(2 / 3)
    assert ap50(targets, [scores[0], scores[0]]) == pytest.approx(51 / 101)
    assert ap50(targets, []) == 0.0
    assert ap50({"a": [[0, 0, 10, 10]]}, [("a", 0.5, [0, 0, 10, 5])]) == 1.0


def test_model_diagnostics_keep_ground_truth_and_predictions_separate(five):
    from dataclasses import asdict

    from test_m2_review_cases import example

    from nutri.experiment.evaluate import evaluate_rows
    from nutri.fields.types import REGION_KINDS
    from nutri.studio.codec import link_rows

    uid = "demo-01"
    truth = link_rows(five)
    words = [(r.text, 1.0) for r in truth if r.kind != "table"]
    det = [dict(kind=REGION_KINDS.index(r.kind), box=r.box, confidence=0.9) for r in truth]
    pred = dict(
        raw=det,
        regions=[asdict(r) for r in truth],
        reference_ocr=words,
        elapsed_ms=11.0,
        det_ms=5.0,
        rec_ms=3.0,
    )
    ref = {uid: (example(), truth)}
    s = evaluate_rows({uid: pred}, ref)
    assert s["map50"] == 1 and s["text"]["accuracy"] == 1 and s["e2e"]["f1"] == 1
    assert s["tables_exact"] == 1 and s["images"] == 1
    none = evaluate_rows({uid: dict(pred, regions=[], raw=[])}, ref)
    assert none["text"]["accuracy"] == 1 and none["e2e"]["f1"] == 0 and none["map50"] == 0
    assert none["manual_ocr"]["f1"] == 1 and none["errors"]["table_missing"] == 5
    with pytest.raises(ValueError):
        evaluate_rows({}, ref)


def test_only_validation_in_current_runner():
    from nutri.experiment.evaluate import run

    with pytest.raises(ValueError):
        run("test")
