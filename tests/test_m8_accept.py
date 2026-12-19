from copy import deepcopy

import pytest


def test_review_and_gate_to_deployment_must_be_same_chain():
    from scripts.m8_accept import verify_chain

    trace = dict(
        parent_model="parent",
        trained_model="candidate",
        deployment="d1",
        job="j",
        state="rejected",
        child_dataset="v",
        feedback=[dict(review_id="x", task=7, revision=2)],
    )
    status = dict(
        model="parent", deployment_id="d1", device="gpu", stats=dict(ingested=1)
    )
    it = dict(
        jobs=[
            dict(
                id="j",
                parent="parent",
                trained="candidate",
                state="rejected",
                dataset="v",
                auto_publish=False,
                reviews=["x"],
                count=1,
                result=dict(gate=dict(passed=False)),
            )
        ],
        settings=dict(auto_publish=False),
    )
    current = dict(
        job="j",
        trained_model="candidate",
        decision="reviewed",
        reviewer="01",
        task=7,
        revision=2,
        review_id="x",
        job_state="rejected",
        disposition="consumed",
    )
    compare = dict(
        approved=[{}] * 5,
        registered=True,
        trained=True,
        published=False,
        edits=dict(before=23, after=22, removed=1),
        diagnostic=dict(scope="training_image_only"),
    )
    assert verify_chain(trace, status, it, current, compare)["released"] is False
    for key, val in (
        ("review_id", "old"),
        ("revision", 1),
        ("job_state", "published"),
        ("reviewer", None),
    ):
        with pytest.raises(ValueError):
            verify_chain(trace, status, it, dict(current, **{key: val}), compare)
    with pytest.raises(ValueError):
        verify_chain(trace, dict(status, model="candidate"), it, current, compare)
    stale = deepcopy(it)
    stale["jobs"][0]["auto_publish"] = True
    with pytest.raises(ValueError):
        verify_chain(trace, status, stale, current, compare)


def test_acceptance_has_to_include_every_previous_test_and_no_duplicates():
    from scripts.m8_accept import verify_tests

    base = {"passed": ["t1", "t2"]}
    ids = dict(selected=["t1", "t2", "t3"], passed=["t1", "t2", "t3"], exit=0)
    summary = dict(previous_cases=2, tests_passed=3, new_cases=1, failed=0, skipped=0)
    assert verify_tests(summary, ids, base) == 3
    for change in (
        dict(exit=5),
        dict(passed=["t1", "t2"]),
        dict(selected=["t1", "t2", "t2"], passed=["t1", "t2", "t2"]),
        dict(selected=["t1", "t4", "t3"], passed=["t1", "t4", "t3"]),
    ):
        with pytest.raises(ValueError):
            verify_tests(summary, dict(ids, **change), base)
