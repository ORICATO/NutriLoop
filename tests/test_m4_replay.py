"""An isolated validation replay cannot select a test path or overwrite formal metrics."""

import pytest


def test_binding_round_seed_and_strategy_cannot_be_relabelled(tmp_path):
    from scripts.m4_replay import target

    for n, arm, seed in (
        (0, "B", 17),
        (1, "R0", 17),
        (2, "A", 20),
        (4, "A", 43),
        (1, "test", 89),
        (True, "B", 17),
    ):
        with pytest.raises(ValueError):
            target(n, arm, seed, tmp_path)


def test_replay_allows_latency_variation_only():
    from scripts.m4_replay import compare

    base = dict(
        scope="validation",
        device="gpu:0",
        images=30,
        model="abc",
        version="v",
        dataset="t",
        table_accuracy=0.7,
        map50=0.8,
        text={"accuracy": 0.9},
        e2e={"f1": 0.8},
        code={"a": "b"},
        when="Monday",
        load_s=2,
        latency={"elapsed_ms": {"p95_ms": 500}},
        outputs_sha256="original",
    )
    new = dict(
        base,
        when="Tuesday",
        load_s=1,
        latency={"elapsed_ms": {"p95_ms": 610}},
        outputs_sha256="replay",
    )
    assert all(compare(base, new).values())
    for changed in (
        {"map50": 0.81},
        {"scope": "test"},
        {"dataset": "other"},
        {"e2e": {"f1": 0.81}},
        {"version": "wrong"},
        {"code": {"a": "c"}},
        {"images": 40},
        {"device": "cpu"},
    ):
        with pytest.raises(ValueError):
            compare(base, dict(new, **changed))
    with pytest.raises(ValueError):
        compare(dict(base, scope="test"), dict(new, scope="test"))


def test_archive_paths_cannot_escape_sandbox(tmp_path):
    from scripts.m4_replay import copied

    local = tmp_path / "original"
    (local / "weights").mkdir(parents=True)
    dest = tmp_path / "replay"
    (local / "weights" / "ok").write_text("example")
    assert copied(local, dest, "weights/ok").read_text() == "example"
    assert (local / "weights" / "ok").read_text() == "example"
    for bad in (
        "../ok",
        str(local / "weights" / "ok"),
        "../original/ok",
        "evaluation/locked.png",
        "data/versions/one",
    ):
        with pytest.raises(ValueError):
            copied(local, dest, bad)
