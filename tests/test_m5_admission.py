"""Only completed, non-synthetic, gate-passing revisions may be registered as launchable."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest


def test_same_device_switch_cannot_trade_more_space_for_higher_latency():
    from test_release import LIMITS, row

    from nutri.release.runtime import Registry

    reg = Registry.__new__(Registry)
    a = row("base", device="cpu", p95_ms=1300)
    w = row("half", device="cpu", parent="base", mode="w16", p95_ms=825, bytes=20000)
    fp = row("full", device="cpu", parent="base", mode="fp32", p95_ms=900, bytes=42000)
    reg.items = {c["id"]: c for c in (a, w, fp)}
    reg.parent = "base"
    reg.limits = LIMITS
    reg.public_benchmark = {"models": {"native": a}}
    assert reg.decision("full", "base")["passed"]
    assert not reg.decision("full", "half")["passed"]
    assert reg.decision("half", "full")["passed"]


def test_registered_candidate_requires_matching_approved_provenance():
    from test_release import LIMITS, row

    from nutri.release.gate import admit
    from nutri.release.runtime import check_candidate

    parent = dict(row(), dataset="parent")
    result = dict(row("next", field_f1=0.83), dataset="child")
    c = dict(
        id="next",
        isolated=False,
        mode="iteration",
        job="job1",
        parent_model="old",
        parent_dataset="parent",
        dataset="child",
        review_digest="reviews",
        strategy="live",
    )
    entry = dict(
        id="job1",
        state="candidate",
        isolated=False,
        receipt="reviews",
        dataset="child",
        trained="next",
        result=dict(
            metrics=result,
            model="next",
            dataset="child",
            parent_model="old",
            gate=admit(result, parent, LIMITS),
        ),
    )
    check_candidate(entry, c, result, parent, LIMITS)
    for bad in (
        dict(state="validating"),
        dict(state="rejected"),
        dict(approved=False, isolated=True),
        dict(receipt="x"),
    ):
        with pytest.raises(ValueError):
            check_candidate(dict(entry, **bad), c, result, parent, LIMITS)
    for bad in (
        dict(isolated=True),
        dict(mode="evolution"),
        dict(parent_model="other"),
        dict(dataset="wrong"),
    ):
        with pytest.raises(ValueError):
            check_candidate(entry, dict(c, **bad), result, parent, LIMITS)
    for bad in (dict(serious=9), dict(field_f1=0.75), dict(scope="test")):
        with pytest.raises(ValueError):
            check_candidate(entry, c, dict(result, **bad), parent, LIMITS)


def test_an_explicit_run_cannot_start_twice_or_silently_autopublish(tmp_path, five):
    from test_iteration import make

    q, it, _, body, _ = make(tmp_path, five)
    q.review(body["uid"], body)
    rec = it.register(body["uid"], 2, "12345678", True)
    key = it.start_iteration([rec["review_id"]])
    entered = Event()
    proceed = Event()

    def pause(it, job):
        entered.set()
        assert proceed.wait(8)
        return it.transition(job["id"], "paused", reason="fixture")

    it.handler = pause
    with ThreadPoolExecutor(2) as pool:
        waiting = pool.submit(it.run, key)
        assert entered.wait(4)
        try:
            with pytest.raises(ValueError):
                it.run(key)
            assert not it.get(key)["gpu_started"]
            assert not it.options()["auto_publish"]
        finally:
            proceed.set()
        assert waiting.result()["state"] == "paused"
    assert it.transition(key, "cancelled")["state"] == "cancelled"
    assert len(it.available()) == 1
