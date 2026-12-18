"""No held-out data or model-selected predictions become evidence of independent review."""

from dataclasses import asdict, replace

import pytest


def test_round_book_restricts_scope_and_saves_actual_timing(tmp_path, five):
    from test_m2_review_cases import Interrupted, example

    from nutri.experiment.review import RoundBook
    from nutri.studio.codec import link_rows

    sample = replace(example(), usage="pool", batch="R1")

    class Client(Interrupted):
        def task(self, tid):
            task = super().task(tid)
            task["data"].update(dataset="x", source_digest=sample.sanitized_sha256)
            return task

    c = Client()
    uid = sample.image_id
    jobs = {uid: (sample, 11)}
    for other in [
        replace(sample, usage="test"),
        replace(sample, batch="R2"),
        replace(sample, usage="cold"),
    ]:
        with pytest.raises(ValueError):
            RoundBook(tmp_path / "bad", "x", {"pool": c}, {uid: (other, 11)}, 1, {uid})
    with pytest.raises(ValueError):
        RoundBook(tmp_path / "bad", "x", {"pool": c}, jobs, 1, {"other"})
    book = RoundBook(tmp_path / "actions", "x", {"pool": c}, jobs, 1, {uid})
    rows = link_rows(five)
    book.draft(uid, rows)
    assert book.counts()["approved"] == 0
    vote = dict(
        operator="01",
        revision=1,
        uid=uid,
        accept=True,
        confirmed=True,
        regions=[asdict(x) for x in rows],
        message="",
        active_ms=1050,
    )
    for bad in (dict(operator="AI"), dict(active_ms=-1), dict(confirmed=False)):
        with pytest.raises(ValueError):
            book.confirm({**vote, **bad})
    assert book.confirm(vote) == 2
    assert book.durations() == {uid: 1050}
    assert book.counts()["approved"] == 1


def test_aggregate_requires_unique_ground_truth_and_previous_arm():
    from nutri.experiment.review import compose

    old = [f"u{i}" for i in range(50)]
    added = [f"q{i}" for i in range(20)]
    eligible = {u: {"id": u} for u in old + added}
    assert len(compose(old, added, eligible, 2)) == 70
    with pytest.raises(ValueError):
        compose(old, added, eligible, 1)
    del eligible[added[3]]
    with pytest.raises(ValueError):
        compose(old, added, eligible, 2)


def test_train_and_validate_forbidden_without_full_prior_stage(tmp_path):
    from nutri.experiment.rounds import run_round

    for phase in ("review", "train", "validate"):
        with pytest.raises((ValueError, FileNotFoundError)):
            run_round(1, phase, tmp_path)


def test_models_must_share_recipe_and_steps():
    from nutri.experiment.train import check_pair

    def card(arm):
        return dict(
            seed=17,
            round=1,
            mode="evolution",
            strategy=arm,
            dataset="ds" + arm,
            recipe={"seeds": [17, 43, 89], "mode": "evolution", "seed": 17},
            source={"commit": "abc"},
            dictionary="a",
            initial=["one", "two"],
            split="v",
            weights={"det": {"profile": {"steps": 540}}, "rec": {"profile": {"steps": 120}}},
        )

    a, b = card("A"), card("B")
    check_pair(a, b, 1, 17)
    for change in (
        dict(seed=43),
        dict(strategy="A"),
        dict(recipe={}),
        dict(source={"commit": "other"}),
        dict(initial=["alternate"]),
        dict(split="other"),
        dict(dictionary="b"),
    ):
        with pytest.raises(ValueError):
            check_pair(a, {**b, **change}, 1, 17)
    b["weights"]["det"]["profile"]["steps"] = 541
    with pytest.raises(ValueError):
        check_pair(a, b, 1, 17)


def test_gpu_scheduling_reuses_same_window_never_runs_past_reserve():
    from nutri.experiment.train import segment_end

    assert segment_end(0, 540, 3400, 50) == 540
    assert segment_end(150, 540, 1160, 50) >= 200
    assert segment_end(150, 540, 1160, 50) < 540
    with pytest.raises(TimeoutError):
        segment_end(0, 540, 900, 50)


def test_paired_bootstrap_resamples_photos_together_across_seeds():
    from nutri.experiment.ledger import paired_bootstrap

    rows = {
        s: {"A": {"x": [4, 0, 1], "y": [4, 0, 1]}, "B": {"x": [5, 0, 0], "y": [3, 0, 2]}}
        for s in (17, 43, 89)
    }
    trial = paired_bootstrap(rows)
    assert trial == paired_bootstrap(rows) and trial["draws"] == 5000
    assert trial["delta"] == pytest.approx(0.0) and trial["interval"][0] < 0 < trial["interval"][1]
    rows[17]["B"].pop("x")
    with pytest.raises(ValueError):
        paired_bootstrap(rows)
