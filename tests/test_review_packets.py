"""Independent offline review handoff, human and AI authors in the same split."""

from __future__ import annotations

import copy
from collections import Counter

import pytest


def samples(n=70):
    return {
        f"u{i}": dict(
            operator="AI" if i >= 3 else "01",
            reviewer="01" if i >= n - 2 else "",
            state="approved" if i >= n - 2 else "submitted",
            revision=2 if i >= n - 2 else 1,
            result_sha=f"{i:064x}",
            bytes=(1 + i % 9) * 1000000,
            boxes=17 + i % 8,
        )
        for i in range(n)
    }


def test_only_submitted_appear_and_work_is_balanced():
    from nutri.handoff.review import plan_reviews, validate_reviews

    data = samples()
    plan = plan_reviews("v", data)
    assert plan == plan_reviews("v", dict(reversed(list(data.items()))))
    assert validate_reviews(plan, "v", data) == plan
    assert Counter(plan["reviewers"][u] for u in plan["open"]) == {"02": 34, "03": 34}
    assert len(plan["open"]) == 68 and not set(plan["open"]) & {"u68", "u69"}
    assert plan["reviewers"]["u68"] == plan["reviewers"]["u69"] == "01"
    assert all(plan["authors"][u] != plan["reviewers"][u] for u in data)
    assert all(
        plan["open"][u] == [data[u]["revision"], data[u]["result_sha"]] for u in plan["open"]
    )
    sizes = [
        sum(data[u]["bytes"] for u in plan["open"] if plan["reviewers"][u] == who)
        for who in ("02", "03")
    ]
    assert abs(sizes[0] - sizes[1]) <= max(r["bytes"] for r in data.values())


def test_independence_even_with_forced_assignments():
    from nutri.handoff.review import plan_reviews, validate_reviews
    from nutri.studio.client import digest

    data = samples()
    data["u0"]["operator"] = "02"
    data["u1"]["operator"] = "03"
    plan = plan_reviews("v", data)
    assert plan["reviewers"]["u0"] == "03"
    assert plan["reviewers"]["u1"] == "02"
    plan["reviewers"]["u0"] = "02"
    plan["version"] = digest({k: v for k, v in plan.items() if k != "version"})
    with pytest.raises(ValueError):
        validate_reviews(plan, "v", data)


@pytest.mark.parametrize("bad", ["returned", "new", "unexpected"])
def test_open_or_unsubmitted_rows_cannot_appear_as_review(bad):
    from nutri.handoff.review import plan_reviews

    data = samples()
    data["u0"]["state"] = bad
    with pytest.raises(ValueError):
        plan_reviews("v", data)


def test_checks_bind_all_members_and_dataset():
    from nutri.handoff.review import plan_reviews, validate_reviews

    plan = plan_reviews("v", samples())
    for delta in [
        {"split": "v2"},
        {"open": {}},
        {"reviewers": {}},
        {"authors": {}},
        {"version": "wrong"},
    ]:
        with pytest.raises(ValueError):
            validate_reviews({**plan, **delta}, "v", samples())
    with pytest.raises(ValueError):
        validate_reviews(plan, "v", ["u0"])


def test_real_review_contract_forbids_relabel_and_wrong_role(tmp_path, five):
    from dataclasses import replace

    from test_m2_review_cases import Interrupted, example

    from nutri.handoff.review import eligible, plan_reviews
    from nutri.handoff.workflow import apply_return
    from nutri.studio.codec import link_rows
    from nutri.studio.pilot import pilot_submit
    from nutri.studio.reference import Book
    from nutri.train.supervise import atomic_json

    c = Interrupted()
    mapping = {"demo-01": (example(), 11), "other": (replace(example(), image_id="other"), 12)}
    book = Book(tmp_path / "actions", "split", {"validation": c}, mapping)
    atomic_json(
        tmp_path / "assisted-pilot-v1.json",
        dict(split="split", ids=list(mapping), scope="two_trial_labels_only", review="member01"),
    )
    pilot_submit(book, "demo-01", link_rows(five))
    active = book.state("demo-01")
    data = {
        "demo-01": dict(active, boxes=17, bytes=10000),
        "other": dict(
            state="approved", revision=2, operator="AI", reviewer="01", result_sha="b" * 64
        ),
    }
    plan = plan_reviews("split", data)
    book = Book(tmp_path / "actions", "split", {"validation": c}, mapping, roster=plan)
    reviewer = plan["reviewers"]["demo-01"]
    assert eligible(book, "demo-01", reviewer) and not eligible(book, "demo-01", "01")
    assert not book.pending("01", "label") and not book.pending("02", "label")
    batch = {
        "id": "b",
        "actor": reviewer,
        "mode": "review",
        "split": "split",
        "jobs": {"demo-01": 1},
        "roster": plan["version"],
    }
    obj = {
        "id": "b",
        "actor": reviewer,
        "mode": "review",
        "split": "split",
        "items": [
            dict(uid="demo-01", revision=1, operator=reviewer, accept=False, message="复核备注")
        ],
    }
    for extra in (
        {"operator": "01"},
        {"uid": "other"},
        {"regions": []},
        {"revision": 0},
        {"message": ""},
    ):
        body = copy.deepcopy(obj)
        body["items"][0].update(extra)
        with pytest.raises(ValueError):
            apply_return(book, batch, body, dry_run=True)
    assert book.counts()["submitted"] == 1
    assert apply_return(book, batch, obj, dry_run=True)["applied"] == 1
    assert book.counts()["submitted"] == 1
    assert apply_return(book, batch, obj)["applied"] == 1
    assert book.state("demo-01")["state"] == "returned"
    assert apply_return(book, batch, obj)["already_applied"] == 1
    with pytest.raises(ValueError):
        apply_return(book, batch, dict(obj, items=[dict(obj["items"][0], accept=True)]))
