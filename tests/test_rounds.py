"""All six selections must be immutable before the union is exposed to full annotation."""

import copy
import json

import pytest


def example_plan():
    from nutri.experiment.select import quotas

    rows = [
        dict(uid=f"U{i:02d}", product_group=f"p{i}", stratum="curve" if i < 21 else "clear")
        for i in range(40)
    ]
    return dict(
        groups=rows,
        quotas=quotas(rows, 20, "R1"),
        budget=20,
        round=1,
        version="plan",
        parent_models={str(s): "M" + str(s) for s in (17, 43, 89)},
    )


def example_votes(plan):
    return {
        r["uid"]: {
            str(s): {"error": "none" if i < 28 else "unit", "affected": 0 if i < 28 else 1}
            for s in (17, 43, 89)
        }
        for i, r in enumerate(plan["groups"])
    }


def test_six_draws_unique_union_and_independent_control():
    from nutri.experiment.rounds import paired_draws

    p = example_plan()
    votes = example_votes(p)
    locked = paired_draws(p, votes)
    assert sorted(locked["draws"]) == ["17", "43", "89"]
    combined = set()
    for k, d in locked["draws"].items():
        for a in ("A", "B"):
            x = d[a]
            assert len(set(x["selected"])) == 20
            assert x["quotas"] == p["quotas"]
            combined.update(x["selected"])
        assert not any(r["affected"] is not None for r in d["A"]["reasons"].values())
        assert d["shared"] == sorted(set(d["A"]["selected"]) & set(d["B"]["selected"]))
        assert d["B"]["random_fills"] >= 8
    assert locked["union"] == sorted(combined) and len(combined) <= 40
    altered = copy.deepcopy(votes)
    for v in altered.values():
        v["17"] = dict(error="none", affected=0)
    other = paired_draws(p, altered)
    assert other["draws"]["17"]["A"] == locked["draws"]["17"]["A"]
    assert other["draws"]["43"] == locked["draws"]["43"]
    del votes["U00"]["17"]
    with pytest.raises(ValueError):
        paired_draws(p, votes)


def test_no_quiet_reselection_or_shortcuts(tmp_path):
    from nutri.experiment.rounds import freeze_json, run_round, validated_lock
    from nutri.studio.client import digest

    f = tmp_path / "locked.json"
    with pytest.raises(ValueError):
        validated_lock(f, "v")
    payload = {"plan": "v", "votes": "digest", "union": ["U1"]}
    freeze_json(f, dict(payload, signature=digest(payload)))
    assert validated_lock(f, "v")["union"] == ["U1"]
    with pytest.raises(ValueError):
        freeze_json(f, {"plan": "v2"})
    forged = json.loads(f.read_text())
    forged["union"].append("U2")
    f.write_text(json.dumps(forged))
    with pytest.raises(ValueError):
        validated_lock(f, "v")
    with pytest.raises(ValueError):
        run_round(1, "test", tmp_path)


def test_review_source_and_time_separation():
    from nutri.experiment.signals import validate_vote

    p = example_plan()
    sample = example_votes(p)["U00"]
    vote = dict(
        uid="U00",
        actor="01",
        source="human_review",
        confirmed=True,
        active_ms=1200,
        signals=sample,
        prediction_digest="123",
    )
    assert validate_vote(vote, "123", "human_review") == sample
    for delta in (
        {"actor": "AI"},
        {"confirmed": False},
        {"source": "live"},
        {"active_ms": 0},
        {"prediction_digest": "456"},
        {"active_ms": True},
        {"answers": {}},
        {"signals": {"17": sample["17"]}},
    ):
        with pytest.raises(ValueError):
            validate_vote({**vote, **delta}, "123", "human_review")
    ai = dict(vote, source="ai_review", actor="AI", active_ms=None)
    assert validate_vote(ai, "123", "ai_review") == sample
    with pytest.raises(ValueError):
        validate_vote(ai, "123", "human_review")


def test_equal_budget_and_disjoint_parent():
    from nutri.experiment.rounds import cumulative

    original = [f"C{i}" for i in range(30)]
    additions = [f"R{i}" for i in range(20)]
    assert len(cumulative(original, additions, 1)) == 50
    with pytest.raises(ValueError):
        cumulative(original, additions[:-1] + original[:1], 1)
    with pytest.raises(ValueError):
        cumulative(original, additions, 2)
    with pytest.raises(ValueError):
        cumulative(original, additions[:-1] + additions[:1], 1)


def test_coarse_app_hides_arm_and_rejects_forged_or_repeated_vote(tmp_path):
    from fastapi.testclient import TestClient

    from nutri.experiment.triage import app_for
    from nutri.train.supervise import atomic_json
    from scripts.assets import sha

    rows = {
        "U00": dict(
            uid="U00", product_group="private barcode", stratum="curve", truth="DO NOT SHOW"
        )
    }
    loc = tmp_path / "R1"
    uid = "U00"
    files = {}
    for seed in ("17", "43", "89"):
        path = loc / "predict" / seed / (uid + ".json")
        snap = dict(
            uid=uid,
            plan="p",
            prediction_sha256=seed,
            snapshot=dict(regions=[], fields=[], editor=[], model=seed),
        )
        atomic_json(path, snap)
        files[seed + "/" + uid] = sha(path)
    atomic_json(loc / "predicted.json", dict(files=files, plan="p"))
    proposal = example_votes(example_plan())
    base = "http://127.0.0.1:8821"
    with TestClient(app_for(1, loc, rows, proposal, 8821), base_url=base) as page:
        assert page.post("/submit", json={}).status_code == 403
        page.headers["origin"] = base
        data = page.get("/next").json()
        assert "DO NOT SHOW" not in str(data) and "private barcode" not in str(data)
        assert not set(data) & {"selected", "strategy", "group", "amounts_true"}
        body = dict(
            uid=uid,
            signals=proposal[uid],
            prediction_digest=data["prediction_digest"],
            confirmed=True,
            active_ms=1250,
        )
        assert page.post("/submit", json=dict(body, confirmed=False)).status_code == 409
        assert page.post("/submit", json=body).status_code == 200
        assert page.post("/submit", json=dict(body, active_ms=321)).status_code == 409
        assert page.get("/counts").json()["done"] == 1
        assert page.get("/next").json()["done"] == 1
        assert not (loc / "votes").exists()
        assert not (loc.parent / "signal-source.json").exists()


def test_wrong_source_rejected_before_writing_the_first_official_vote(tmp_path, monkeypatch):
    from nutri.experiment import signals

    loc = tmp_path / "R1"
    uid = "U00"
    monkeypatch.setattr(signals, "prediction_files", lambda *a: ({}, "ref"))
    vote = dict(
        uid=uid,
        actor="01",
        source="human_review",
        active_ms=1000,
        confirmed=True,
        signals=example_votes(example_plan())[uid],
        prediction_digest="ref",
    )
    with pytest.raises(ValueError):
        signals.commit_vote(loc, vote, "human_review", {uid: {}})
    assert not (loc / "votes").exists() and not (loc.parent / "signal-source.json").exists()


def test_manual_coarse_mode_is_not_an_official_phase(monkeypatch):
    import sys

    from nutri.experiment import triage
    from scripts import round as cli

    monkeypatch.setattr(
        triage, "serve_coarse", lambda *a: pytest.fail("must not start a service"), raising=False
    )
    monkeypatch.setattr(sys, "argv", ["round", "1", "coarse"])
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code != 0
