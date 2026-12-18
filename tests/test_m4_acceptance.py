"""Recompute all nine pairs and verify completion from receipts; no estimated gains."""

import copy

import pytest


def test_summary_requires_9_actual_pairs_and_21_distinct_models():
    from scripts.verify_m4 import summarize

    base = {str(k): f"r0s{k}" for k in (17, 43, 89)}
    receipts = []
    for n in (1, 2, 3):
        sets = {
            str(k): {
                a: dict(
                    steps={"det": 540, "rec": 120},
                    strategy=a,
                    seed=k,
                    model=f"r{n}{a}s{k}",
                    stats={"images": 30 + 20 * n},
                    validation="v",
                    metrics={
                        "field_f1": 0.72 + (a == "B") * 0.005,
                        "map50": 0.89,
                        "text_accuracy": 0.9,
                        "p95_ms": 350.0,
                    },
                )
                for a in "AB"
            }
            for k in (17, 43, 89)
        }
        receipts.append(
            dict(
                scope="validation",
                feedback="ai_review",
                round=n,
                images=30 + 20 * n,
                version="v",
                by_seed=sets,
                paired_delta={str(k): 0.005 for k in (17, 43, 89)},
                comparison={"draws": 5000, "groups": 30, "delta": 0.005, "interval": [-0.03, 0.06]},
            )
        )
    assert not summarize(base, receipts[:2])["completed"]
    final = summarize(base, receipts)
    assert final["completed"] and final["models"] == 21 and final["pairs"] == 9
    assert final["interpretation"] == "uncertain"
    for k, wrong in (
        ("scope", "test"),
        ("feedback", "human_review"),
        ("version", "different"),
        ("images", 12),
    ):
        altered = copy.deepcopy(receipts)
        altered[-1][k] = wrong
        with pytest.raises(ValueError):
            summarize(base, altered)
    for k, wrong in (
        ("seed", 99),
        ("strategy", "B"),
        ("model", "r0s17"),
        ("steps", {"det": 500, "rec": 120}),
    ):
        altered = copy.deepcopy(receipts)
        altered[-1]["by_seed"]["17"]["A"][k] = wrong
        with pytest.raises(ValueError):
            summarize(base, altered)
    for k, wrong in (("draws", 0), ("groups", 40), ("interval", [0.1, 0.01]), ("delta", -0.005)):
        altered = copy.deepcopy(receipts)
        altered[-1]["comparison"][k] = wrong
        with pytest.raises(ValueError):
            summarize(base, altered)
    altered = copy.deepcopy(receipts)
    altered[-1]["comparison"]["interval"] = [0.001, 0.01]
    assert summarize(base, altered)["interpretation"] == "feedback_gain"
    altered[-1]["by_seed"]["43"]["B"]["metrics"]["field_f1"] = 0.719
    altered[-1]["paired_delta"]["43"] = -0.001
    altered[-1]["comparison"]["delta"] = 0.003
    assert summarize(base, altered)["interpretation"] == "uncertain"
    altered[-1]["paired_delta"]["43"] = 0.001
    with pytest.raises(ValueError):
        summarize(base, altered)
    broken = copy.deepcopy(receipts)
    broken[0]["by_seed"]["17"]["A"]["metrics"]["field_f1"] = float("nan")
    with pytest.raises(ValueError):
        summarize(base, broken)
    with pytest.raises(ValueError):
        summarize(base, receipts[1:])


def test_candidate_sources_must_not_mix_arms_or_owners():
    from scripts.verify_m4 import summarize

    with pytest.raises(ValueError):
        summarize({"17": "only"}, [])
    r = summarize({"17": "first", "43": "second", "89": "third"}, [])
    assert r["rounds"] == 0 and r["models"] == 3 and r["pairs"] == 0 and not r["completed"]
    assert r["interpretation"] == "pending"
