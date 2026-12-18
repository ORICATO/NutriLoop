"""The pipeline must seal all 21 formal runs and all four fixed CPU measurements together."""

from copy import deepcopy

import pytest


def test_frozen_cohort_names_device_paths_and_rejections():
    from nutri.release.catalog import planned, planned_decision, validate_roster

    cards = planned()
    decision = planned_decision()
    validate_roster(cards, decision)
    assert len(cards) == 25 and len({r["name"] for r in cards}) == 25
    assert sum(r["device"] == "gpu" for r in cards) == 21
    assert cards[0]["name"] == "M0-s17" and cards[0]["training"]["images"] == 30
    selected = next(r for r in cards if r["name"] == "M-F1-s17")
    assert selected["model"] == decision["active_model"] and decision["device"] == "gpu"
    assert [r["mode"] for r in cards if r["device"] == "cpu"] == ["native", "fp32", "int8", "w16"]
    assert not next(r for r in cards if r["mode"] == "int8")["eligible_at_m5"]
    from nutri.experiment.rounds import read
    from scripts.assets import ROOT

    assert {r["model"] for r in cards if r["device"] == "gpu"} == {
        c["model"] for c in read(ROOT / "evidence/m4/model-cards.json")
    }
    assert read(ROOT / "evidence/m5/smoke.json")["child_model"] not in {c["model"] for c in cards}
    for roster in (cards[:-1], cards[1:] + [cards[-1]], cards[::-1]):
        with pytest.raises(PermissionError):
            validate_roster(roster, decision)
    for patch in (
        dict(mode="iteration"),
        dict(model="synthetic"),
        dict(seed=4),
        dict(device="cpu"),
        dict(training={"images": 33}),
        dict(dataset="new"),
    ):
        altered = deepcopy(cards)
        altered[0].update(patch)
        with pytest.raises(PermissionError):
            validate_roster(altered, decision)
    for patch in (dict(scope="test"), dict(active_model=cards[0]["model"]), dict(device="cpu")):
        with pytest.raises(PermissionError):
            validate_roster(cards, dict(decision, **patch))


def test_holdout_receipt_rejects_wrong_role_or_count():
    from nutri.release.catalog import test_identity

    ref = dict(count=40, version="a" * 64, project_id=2, fields=200)
    receipt = dict(
        split="s" * 64,
        training_eligible=False,
        independent_review=True,
        roles={"test": ref, "validation": {"project_id": 1, "version": "b" * 64}},
    )
    assert test_identity(receipt)["fields"] == 200
    for bad in [dict(count=39), dict(version="b" * 64), dict(project_id=1), dict(fields=195)]:
        with pytest.raises(PermissionError):
            test_identity(dict(receipt, roles=dict(receipt["roles"], test=dict(ref, **bad))))
    for bad in [dict(training_eligible=True), dict(independent_review=False)]:
        with pytest.raises(PermissionError):
            test_identity(dict(receipt, **bad))
