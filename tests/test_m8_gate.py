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


def test_group_receipt_cannot_be_bypassed_or_relabelled():
    from test_m8_groups import tiny_report

    from scripts.m8_desk import check_candidate_groups
    from scripts.m8_groups import group_guard

    old = tiny_report()
    decision = group_guard(old, old)
    proof = dict(previous=old, score=deepcopy(old), checks=decision)
    assert check_candidate_groups(proof)
    stale = deepcopy(proof)
    stale["score"]["dim"]["fp"] = 1
    assert not check_candidate_groups(stale)
    stale["checks"] = group_guard(old, stale["score"])
    assert not check_candidate_groups(stale)
    assert not check_candidate_groups(None)


def test_group_checks_never_reenable_a_denied_candidate():
    from scripts.m8_desk import additional_guard

    reason = "prior rejection"
    denied = dict(passed=False, reasons=[reason])
    newer = additional_guard(denied, dict(passed=True, reasons=[]))
    assert newer == denied
    final = additional_guard(newer, dict(passed=False, reasons=["worst_group_f1"]))
    assert (
        not final["passed"]
        and len(final["reasons"]) == 2
        and reason in final["reasons"]
    )
