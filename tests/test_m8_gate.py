from copy import deepcopy

import pytest


def test_candidate_admission_uses_verified_validation_receipt_and_source():
    from nutri.experiment.rounds import read
    from scripts.assets import ROOT
    from scripts.m8_desk import checked_version

    rec = read(ROOT / "evidence/m8/validation.json")
    a = checked_version(rec)
    assert a["models"] == [rec["model"]] and a["validation"]["tables_exact"] == 20
    for k, v in (
        ("scope", "test"),
        ("version", "fake"),
        ("model", "elsewhere"),
        ("locked_data_used", True),
    ):
        with pytest.raises(ValueError):
            checked_version(dict(rec, **{k: v}))
    broken = deepcopy(rec)
    broken["ablation"]["full"]["fp"] += 10
    with pytest.raises(ValueError):
        checked_version(broken)
    changed = deepcopy(rec)
    changed["code"]["nutri/fields/refine.py"] = "0" * 64
    with pytest.raises(ValueError):
        checked_version(changed)


def test_supplement_registered_only_with_the_predeclared_product(tmp_path, five):
    from test_iteration import make

    from nutri.data.sources import product_hash

    q, it, _, body, shot = make(tmp_path, five)
    uid = body["uid"]
    q.review(uid, body)
    it.known_groups = {uid: ("P07", product_hash("ACTUALSKU"))}
    with pytest.raises(ValueError):
        it.register(uid, 2, "WRONG", True)
    data = it.register(uid, 2, "P07", True)
    assert data["product"] == product_hash("ACTUALSKU")


def test_additional_guard_does_not_override_original_admission():
    from scripts.m8_desk import additional_guard

    base = {"passed": False, "reasons": ["old"], "metric": 3}
    assert additional_guard(base, {"passed": True, "reasons": []}) == base
    good = {"passed": True, "reasons": [], "metric": 5}
    assert additional_guard(good, {"passed": True, "reasons": []}) == good
    out = additional_guard(good, {"passed": False, "reasons": ["decimal", "nrv_wrong"]})
    assert not out["passed"] and len(out["reasons"]) == 2 and good["passed"]
