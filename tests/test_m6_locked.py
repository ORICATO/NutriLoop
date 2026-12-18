"""Only generated miniatures are used for the extraction, counting and failure paths."""

from __future__ import annotations

from dataclasses import replace

import pytest


def generated(tmp_path, five):
    from test_snapshot import fixture

    from nutri.fields.types import REGION_KINDS
    from nutri.service.inference import assemble

    item = fixture(tmp_path, five)
    ref = replace(item.sample, usage="test")
    regs = item.regions
    proposals = [
        dict(kind=REGION_KINDS.index(r.kind), box=list(r.box), confidence=0.99) for r in regs
    ]
    ocr = [[r.text, 1.0] for r in regs if r.kind != "table"]
    value = dict(
        assemble(ref.image_id, proposals, ocr),
        raw=proposals,
        device="gpu",
        model="m",
        reference_ocr=ocr,
        elapsed_ms=14.0,
        det_ms=6.0,
        rec_ms=7.0,
    )
    return {ref.image_id: value}, {ref.image_id: (ref, list(regs))}


def test_three_paths_counts_and_field_contributions(tmp_path, five):
    from nutri.experiment.locked import score

    p, refs = generated(tmp_path, five)
    m = score(p, refs)
    assert m["metrics"]["e2e"]["tp"] == 5 and m["metrics"]["e2e"]["f1"] == 1
    assert m["metrics"]["map50"] == 1 and m["metrics"]["table_accuracy"] == 1
    assert m["metrics"]["text"]["cells"] == 16 and m["metrics"]["manual_ocr"]["tp"] == 5
    assert m["metrics"]["manual_text"]["f1"] == 1
    assert sum(m["targets"].values()) == 17 and len(m["errors"]) == 5
    assert m["counts"] == {"T01": [5, 0, 0]}
    (v,) = p.values()
    v["regions"] = []
    v["raw"] = []
    m = score(p, refs)
    assert set(m["errors"].values()) == {"table_missing"}
    assert m["counts"] == {"T01": [0, 0, 5]} and m["metrics"]["manual_ocr"]["tp"] == 5
    assert m["metrics"]["text"]["accuracy"] == 1 and m["metrics"]["table_accuracy"] == 0
    with pytest.raises(ValueError):
        score({}, refs)
    with pytest.raises(ValueError):
        score(p, {k: (replace(s, usage="validation"), r) for k, (s, r) in refs.items()})


def test_do_not_open_a_reference_before_a_verified_registry(tmp_path, monkeypatch):
    import nutri.experiment.locked as lock

    def not_reachable(*args):
        raise AssertionError("attempted reference access before authorization")

    monkeypatch.setattr(lock, "verify_reference", not_reachable)
    with pytest.raises(PermissionError):
        lock.locked_reference(tmp_path, "M0-s17", "a" * 64)


def test_locked_results_keep_original_timing_and_counts_distinct(tmp_path, five):
    from nutri.experiment.locked import compare, score

    p, refs = generated(tmp_path, five)
    s = score(p, refs)
    old = dict(
        name="M0-s17",
        model="m",
        device="gpu",
        seal="key",
        version="v",
        image_ids=["demo-01"],
        **s,
        output_digest="same",
        field_digest="fields",
    )
    other = dict(old, metrics=dict(old["metrics"], latency={"elapsed_ms": {"p50_ms": 123.0}}))
    result = compare(old, other)
    assert result["counts_equal"] and result["scores_equal"] and result["output_equal"]
    altered = dict(other, output_digest="other")
    assert not compare(old, altered)["output_equal"]
    for change in [
        {"seal": "wrong"},
        {"model": "other"},
        {"name": "alternate"},
        {"version": "validation"},
        {"image_ids": ["test2"]},
        {"device": "cpu"},
    ]:
        with pytest.raises((PermissionError, ValueError)):
            compare(old, dict(old, **change))


def test_incomplete_or_reordered_trace_cannot_be_counted(tmp_path, five):
    from nutri.experiment.locked import verify_trial
    from nutri.studio.client import digest

    p, refs = generated(tmp_path, five)
    prof = dict(name="M0-s17", model="m", device="gpu", mode="native")
    stamp = dict(
        seal="test",
        name="M0-s17",
        version="v",
        mode="native",
        model="m",
        device="gpu",
        direction="forward",
        order=list(refs),
        warmup=5,
        raw_digest=digest(p),
        load_ms=5,
    )
    verify_trial(prof, stamp, p, "test", "v", list(refs), "forward")
    for bad in [
        dict(device="cpu"),
        dict(warmup=0),
        dict(order=[]),
        dict(model="fake"),
        dict(seal="x"),
        dict(direction="reverse"),
        dict(raw_digest="bad"),
        dict(load_ms=-1),
    ]:
        with pytest.raises((PermissionError, ValueError)):
            verify_trial(prof, dict(stamp, **bad), p, "test", "v", list(refs), "forward")
    (v,) = p.values()
    v["det_ms"] = -1
    with pytest.raises((PermissionError, ValueError)):
        verify_trial(prof, dict(stamp, raw_digest=digest(p)), p, "test", "v", list(refs), "forward")


def test_reference_check_verifies_role_hash_and_rejects_other_members(tmp_path, five, monkeypatch):
    from dataclasses import asdict

    from test_seal import pair

    import nutri.experiment.locked as lock
    from nutri.studio.seal import write_reference

    rows = pair(tmp_path, five)["test"]
    r = rows[0]
    uid = r.sample.image_id
    folder = tmp_path / "evaluation/locked/abc"
    ref = write_reference(folder, "abc", "test", rows, {uid: r.sample})
    expected = {
        k: ref[k]
        for k in ("split", "project_id", "version", "fields", "count", "training_eligible", "role")
    }
    monkeypatch.setattr(lock, "authorize", lambda *a: dict(holdout=expected))
    monkeypatch.setattr(lock, "confirm_anchor", lambda *a: None)
    monkeypatch.setattr(lock, "part", lambda *a: [asdict(r.sample)])
    assert list(lock.locked_reference(tmp_path, "example", "test")[1]) == [uid]
    monkeypatch.setattr(lock, "part", lambda *a: [dict(asdict(r.sample), usage="validation")])
    with pytest.raises(PermissionError):
        lock.locked_reference(tmp_path, "example", "test")
    expected["version"] = "0" * 64
    with pytest.raises(PermissionError):
        lock.locked_reference(tmp_path, "example", "test")


def test_cli_does_not_accept_a_new_model_or_data_path_for_official_evaluation():
    from scripts.m6_evaluate import parser

    assert parser().parse_args(["replay", "M0-s17"]).model == "M0-s17"
    for args in (
        ["evaluate-locked", "M0-s17"],
        ["seal", "--threshold", "0.9"],
        ["replay", "A", "--path", "elsewhere"],
    ):
        with pytest.raises(SystemExit):
            parser().parse_args(args)


def test_full_protocol_resumes_one_trial_then_replays_without_touching_baseline(
    tmp_path, five, monkeypatch
):
    """Run the whole orchestration with tiny fake model outputs; no real reference is opened."""
    from contextlib import contextmanager
    from dataclasses import replace

    from nutri.experiment import locked
    from nutri.release.catalog import planned
    from nutri.studio.client import digest
    from scripts.assets import sha

    pred, original = generated(tmp_path, five)
    p = next(iter(pred.values()))
    sample, regs = next(iter(original.values()))
    refs = {}
    images = {}
    for i in range(40):
        u = f"fake{i:02d}"
        refs[u] = (replace(sample, image_id=u), [replace(r, image_id=u) for r in regs])
        images[u] = tmp_path / "unused"
    cards = planned()
    key = "7" * 64
    testbody = dict(models=cards, holdout=dict(version="fake-test"))
    monkeypatch.setattr(locked, "locked_reference", lambda *args: (testbody, images, refs))
    monkeypatch.setattr(locked.os, "sched_getaffinity", lambda _: set(range(4)))
    calls = []

    @contextmanager
    def fake(row, home):
        calls.append(row["name"])

        class Fake:
            def recognize(self, path, u, boxes=()):
                return dict(
                    p,
                    model=row["model"],
                    device=row["device"],
                    io_ms=1.0,
                    transfer_ms=1.0,
                    request_ms=16.0,
                    parse_ms=0.5,
                    regions=[dict(r, image_id=u) for r in p["regions"]],
                    fields=[dict(r, image_id=u) for r in p["fields"]],
                )

        yield Fake()

    monkeypatch.setattr(locked, "engine", fake)
    base = locked.phase_paths(tmp_path, key)
    # As if the first trial were durable when the process stopped.
    locked.run_trial(
        base / "M0-s17/forward", cards[0], key, "fake-test", images, refs, "forward", tmp_path
    )
    result = locked.evaluate_locked(key, home=tmp_path)
    assert result["measurements"] == 1160 and len(calls) == 29 and result["primary"]["delta"] == 0
    assert calls[-4:] == ["M-CPU-w16", "M-CPU-int8", "M-CPU-fp32", "M-CPU-native"]
    stamp = sha(base / "complete.json")
    assert (
        locked.evaluate_locked(key, home=tmp_path, check_only=True) == result and len(calls) == 29
    )
    again = locked.replay_one("M0-s17", key, tmp_path)
    assert again["passed"] and again["fields"] == 200 and again["images"] == 40 and len(calls) == 30
    assert sha(base / "complete.json") == stamp and again["image_ids_sha256"] == digest(
        sorted(refs)
    )
    # Simulate post-evaluation corruption on this private miniature only.
    target = base / "M0-s17/forward/predictions.json"
    target.chmod(0o600)
    target.write_text("{}")
    with pytest.raises(PermissionError):
        locked.replay_one("M0-s17", key, tmp_path)
    assert len(calls) == 30
