from dataclasses import asdict

import pytest

from nutri.experiment.matched import Candidate


def inventory():
    return [
        [Candidate(f"R{n}-{i}", f"p{n}-{i}", "clear", 17, 16, 1000) for i in range(size)]
        for n, size in enumerate([38, 38, 36], 1)
    ]


def test_all_three_batches_have_a_frozen_disjoint_holdout_and_no_duplicate_groups():
    from scripts.m9_study import partition

    products = inventory()
    held, groups = partition(products)
    assert len(held) == 24
    assert list(map(len, groups)) == [30, 30, 28]
    assert set(held).isdisjoint(r["uid"] for rows in groups for r in rows)
    products[2][0] = Candidate("new-id", "p1-0", "clear", 17, 16, 1000)
    with pytest.raises(ValueError):
        partition(products)


def test_training_job_rejects_holdout_or_future_batch_and_changes_in_old_picks():
    from scripts.m9_study import training_ids

    pool = [[asdict(r) for r in rows] for rows in inventory()]
    plan = dict(cold=[str(i) for i in range(30)], held=["secret"], pool=pool)
    picks = [[r["uid"] for r in group[:20]] for group in pool]
    assert len(training_ids(plan, picks)) == 90
    for invalid in ("secret", "R2-21", "R1-5", "0"):
        with pytest.raises(ValueError):
            training_ids(plan, [[invalid, *picks[0][1:]]])
    with pytest.raises(ValueError):
        training_ids(plan, [picks[0], picks[0]])


def test_explicit_endpoint_twin_keeps_identical_examples():
    from scripts.m9_study import job_spec

    cfg = {"det": {"baseline_steps": 540}, "rec": {"baseline_steps": 120}}
    plan = dict(
        cold=[str(i) for i in range(30)],
        held=[],
        config=cfg,
        pool=[[asdict(r) for r in rows] for rows in inventory()],
    )
    picks = [[r["uid"] for r in group[:20]] for group in plan["pool"]]
    high = job_spec(plan, picks, 89, "C", "exposure")
    low = job_spec(plan, picks, 89, "C", "fixed")
    assert high["ids"] == low["ids"] and len(high["ids"]) == 90
    assert high["stats"] == low["stats"] == dict(images=90, boxes=1592, readable_texts=1502)
    assert high["recipe"]["det"]["baseline_steps"] == 1620
    assert low["recipe"]["det"]["baseline_steps"] == 540
    with pytest.raises(ValueError):
        job_spec(plan, picks[:2], 89, "C", "fixed")


def test_inference_uses_job_weights_and_restores_environment_after_error(monkeypatch, tmp_path):
    import os
    from scripts.m9_run import model_home

    monkeypatch.setenv("NUTRI_HOME", "original")
    with pytest.raises(RuntimeError):
        with model_home(tmp_path):
            assert os.environ["NUTRI_HOME"] == str(tmp_path)
            raise RuntimeError("simulated inference failure")
    assert os.environ["NUTRI_HOME"] == "original"


def test_selection_cache_is_bound_to_prediction_source_and_current_batch():
    from scripts.m9_run import validate_predictions

    row = dict(model="old", regions=[], raw=[], device="gpu")
    validate_predictions({"a": row}, "old", {"a"})
    for model, ids in (("other", {"a"}), ("old", {"b"}), ("old", {"a", "b"})):
        with pytest.raises(ValueError):
            validate_predictions({"a": row}, model, ids)
    with pytest.raises(ValueError):
        validate_predictions({"a": {**row, "regions": [{"image_id": "b"}]}}, "old", {"a"})


def test_job_order_requires_a_complete_matched_block_before_scoring():
    from scripts.m9_run import model_keys

    keys = list(model_keys())
    assert len(keys) == len(set(keys)) == 65
    assert (197, 0, "R0", "exposure") in keys
    assert (17, 3, "C", "fixed") in keys
    assert (43, 2, "A", "fixed") not in keys
    assert keys.index((89, 2, "C", "exposure")) < keys.index((89, 3, "C", "exposure"))
