from copy import deepcopy

import pytest

from nutri.studio.client import digest


def item():
    sample = dict(
        id="P07",
        role="feedback_candidate",
        group="product",
        sha256="c" * 64,
        sanitized_sha256="a" * 64,
    )
    shot = dict(
        request_id="r",
        source="live_unverified",
        model="pre",
        deployment_id="d",
        image_sha256="a" * 64,
        original_digest="c" * 64,
        masked_regions=0,
        supplement_id="P07",
        parser_version="geometry-v2.0",
    )
    entry = dict(
        uid="a" * 64,
        first_request="r",
        supplement_id="P07",
        reports=1,
        state="reviewed",
        revision=3,
        source="live_unverified",
        task_id=7,
    )
    audit = dict(
        input="a" * 64,
        decision="reviewed",
        reviewer="01",
        source="live_unverified",
        model="pre",
        task=7,
        project=2,
        revision=3,
        original="r",
        prediction=digest(shot),
        deployment="d",
        reports=1,
        result_sha="x" * 64,
    )
    review = dict(
        first_request="r",
        reviewer="01",
        approved=[
            dict(status="ok", reference_status="ok", nutrient=k)
            for k in ("energy", "protein", "fat", "carbohydrate", "sodium")
        ],
        events=[dict(request_id="r", error_types=["box", "other"])],
    )
    return [sample, entry, audit, review, shot]


def test_trace_requires_real_approved_same_immutable_image_and_valid_release():
    from scripts.m8_trace import validated

    s = item()
    valid = validated(*s)
    assert valid["reports"] == 1 and valid["types"] == {"box": 1, "other": 1}
    for i, change in (
        (0, dict(role="demo")),
        (0, dict(sha256="z" * 64)),
        (1, dict(state="submitted")),
        (2, dict(source="synthetic_fixture")),
        (2, dict(reviewer=None)),
        (2, dict(revision=5)),
        (3, dict(events=[])),
        (3, dict(approved=None)),
        (4, dict(supplement_id="P04")),
        (4, dict(masked_regions=1)),
    ):
        sample = deepcopy(s)
        sample[i].update(change)
        with pytest.raises(ValueError):
            validated(*sample)


def test_job_may_be_rejected_but_must_have_the_same_registration_and_no_automatic_promotion():
    from scripts.m8_trace import check_job

    j = dict(
        id="job",
        parent="m",
        deployment="d",
        auto_publish=False,
        state="rejected",
        count=1,
        reviews=["r"],
    )
    rec = [dict(review_id="r", model="m", deployment="d", job="job")]
    check_job(j, rec)
    for change in (
        dict(parent="other"),
        dict(deployment="xxx"),
        dict(auto_publish=True),
        dict(count=2),
        dict(reviews=["unrelated"]),
    ):
        with pytest.raises(ValueError):
            check_job(dict(j, **change), rec)
