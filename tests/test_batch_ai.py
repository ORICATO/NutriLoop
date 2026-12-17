"""A larger owner-authorized batch remains an initial draft; never auto-approve."""

from dataclasses import replace

import pytest


def test_new_assignment_checks_split_identity_and_prior_work(tmp_path, five):
    from test_m2_review_cases import Interrupted, example

    from nutri.studio.batch import submit_draft
    from nutri.studio.client import digest
    from nutri.studio.codec import link_rows
    from nutri.studio.reference import Book
    from nutri.train.supervise import atomic_json

    client = Interrupted()
    v = example()
    t = replace(v, image_id="hold", usage="test")
    jobs = {"demo-01": (v, 11), "hold": (t, 12)}
    book = Book(tmp_path / "actions", "abc", {"validation": client, "test": client}, jobs)
    plan = dict(
        scope="remaining_unlabeled_reference_images",
        actor="AI",
        human_review_required=True,
        split="abc",
        ids=["demo-01"],
        existing={"hold": {}},
        task_map_digest=digest(
            {
                "version": "abc",
                "projects": {"validation": client.project_id, "test": client.project_id},
                "tasks": {"demo-01": 11, "hold": 12},
            }
        ),
    )
    dest = tmp_path / "assisted-batch/plan.json"
    initial = link_rows(five)
    with pytest.raises(ValueError):
        submit_draft(book, "demo-01", initial)
    for k, bad in [
        ("actor", "01"),
        ("ids", ["demo-01", "hold"]),
        ("human_review_required", False),
        ("split", "changed"),
        ("task_map_digest", "0" * 64),
        ("existing", {}),
    ]:
        atomic_json(dest, {**plan, k: bad})
        with pytest.raises(ValueError):
            submit_draft(book, "demo-01", initial)
    atomic_json(dest, plan)
    with pytest.raises(ValueError):
        submit_draft(book, "hold", initial)
    assert submit_draft(book, "demo-01", initial) == 1
    assert book.counts()["submitted"] == 1 and book.counts()["approved"] == 0
    assert book.pending("01", "review") == ["demo-01"]
    with pytest.raises(ValueError):
        submit_draft(book, "demo-01", initial)
    with pytest.raises(ValueError):
        book.review("demo-01", "AI", 1, True, "")
    assert client.posts == 1
