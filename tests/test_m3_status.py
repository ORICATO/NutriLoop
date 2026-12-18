"""Stage completion must never claim credit for a dry run or missing human trials."""

import copy

import pytest


def test_later_study_keeps_m3_open_and_real_feedback_distinct():
    from scripts.verify_m3 import gate

    assert gate(None, False) == ["paired_timing", "feedback_review"]
    assert gate(None, True) == ["paired_timing"]
    accepted = dict(
        source="human_crossover",
        reviewer="01",
        paired_images=12,
        manual=dict(images=12, operators={"02": 6, "03": 6}),
        assisted=dict(images=12, operators={"02": 6, "03": 6}),
    )
    assert gate(accepted, True) == []
    for field, wrong in [("source", "synthetic"), ("reviewer", "02"), ("paired_images", 10)]:
        with pytest.raises(ValueError):
            gate(dict(accepted, **{field: wrong}), True)
    forged = copy.deepcopy(accepted)
    forged["manual"]["operators"] = {"02": 12}
    with pytest.raises(ValueError):
        gate(forged, True)


def test_model_curve_requires_every_update():
    from scripts.verify_m3 import curve_check

    h = [dict(step=i + 1, loss=1 / (i + 1), ms=10.0, lr=0.0005, save_s=0.0) for i in range(120)]
    assert curve_check(h, 120) == 10.0
    with pytest.raises(ValueError):
        curve_check(h[1:] + h[-1:], 120)
    with pytest.raises(ValueError):
        curve_check(h[:-1], 120)
    h[25]["ms"] = float("nan")
    with pytest.raises(ValueError):
        curve_check(h, 120)


def test_protocol_score_comes_only_from_inferred_editor_rows(five):
    from dataclasses import asdict, replace

    from scripts.m3_protocol import prediction_callback

    class FakeEngine:
        def recognize(self, image, uid):
            return {"editor": [asdict(replace(r, detection_confidence=0.88)) for r in five]}

    regs, confidence = prediction_callback(FakeEngine(), "demo-01")("local.png")
    assert len(regs) == 17
    assert confidence == pytest.approx(0.88)


def test_prediction_identity_covers_api_serialization_and_text(five):
    from dataclasses import replace

    from nutri.studio.codec import decode, encode
    from scripts.m3_protocol import api_prediction

    cells = [replace(r, box=tuple(float(c) + 0.123456789 for c in r.box)) for r in five]
    raw = encode(cells, 400, 300)
    actual = encode(decode("demo-01", raw, 400, 300), 400, 300)
    assert raw != actual
    assert api_prediction("demo-01", raw, 400, 300) == actual
    cells[1] = replace(cells[1], text="每份")
    assert api_prediction("demo-01", encode(cells, 400, 300), 400, 300) != actual
