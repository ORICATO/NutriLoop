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


def test_demo_cli_is_pinned_before_looking_at_the_final_results():
    from scripts.assets import ROOT
    from scripts.m4_replay import display

    entry = (ROOT / "M4-重放验证.cmd").read_text()
    assert "bash scripts/lab.sh m4-replay 3 B 17" in entry
    assert " train" not in entry and "deploy" not in entry
    evidence = dict(
        model="aa" * 32,
        round=3,
        strategy="B",
        seed=17,
        images=30,
        fields=150,
        code="cc" * 20,
        dataset="dd" * 32,
        config="bb" * 32,
        validation="ee" * 32,
        checks={"map50": True},
        map50=0.9782,
        text_accuracy=0.9696,
        field_f1=0.7531,
        original_latency={"p95_ms": 423.23},
        replay_latency={"p50_ms": 269, "p95_ms": 505.7},
        scope="validation",
    )
    label = display(evidence)
    for content in (
        "R3",
        "B",
        "17",
        "30",
        "150",
        "97.82%",
        "96.96%",
        "75.31%",
        "505.7",
        "423.2",
        "验证集",
    ):
        assert content in label
    for key in ("model", "code", "config", "dataset"):
        assert evidence[key] in label
    for incorrect in (dict(checks={"map50": False}), dict(scope="test")):
        with pytest.raises(ValueError):
            display(dict(evidence, **incorrect))
