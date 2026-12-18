"""Disposable fake pictures only. Verify the real selection -> union -> six snapshots pipeline."""

import json
from dataclasses import asdict, replace

import pytest


def test_advice_is_generated_only_after_lock(tmp_path):
    from nutri.experiment.assist import prepare

    with pytest.raises((FileNotFoundError, ValueError)):
        prepare(1, tmp_path, tmp_path / "advice")
    assert not (tmp_path / "advice").exists()


def test_merchant_fix_keeps_extra_rows_and_never_makes_up_values(five):
    from nutri.experiment.assist import reconcile
    from nutri.studio.codec import link_rows

    initial = [
        replace(
            x,
            region_id="table"
            if x.kind == "table"
            else "basis"
            if x.kind == "basis"
            else x.region_id,
            basis_id="basis" if x.row_id else None,
        )
        for x in link_rows(five)
    ]
    wrong = [replace(x, text="84 克") if x.region_id == "a2" else x for x in initial]
    result = reconcile([wrong, initial, initial], [])
    assert next(r for r in result if r.region_id == "a2").text == "8.4 克"
    assert not any(
        r.region_id == "a2" for r in reconcile([[r for r in wrong if r.region_id != "a2"]], [])
    )
    assert reconcile([[], []], []) == []


def test_six_training_snapshots_and_tamper_detection(tmp_path, monkeypatch, five):
    from test_partition_m2 import record, synthetic_queue

    from nutri.data.freeze import freeze, part, sample_from
    from nutri.data.snapshot import Reviewed, build_snapshot
    from nutri.experiment import review, rounds, signals, train
    from nutri.studio.client import digest
    from nutri.studio.codec import link_rows
    from nutri.train.supervise import atomic_json

    h = tmp_path
    q = synthetic_queue(h, 240)
    record(q, 240)
    split = freeze(q, "public240", 17)["version"]
    atomic_json(
        h / "audit/m2/milestone.json",
        dict(state="verified", completed=True, sealed=True, assignments=dict(version=split)),
    )
    atomic_json(
        h / "audit/m3/milestone.json",
        dict(split=split, state="verified", completed=True, pending=[], paired_trials=24),
    )
    atomic_json(h / "audit/m3/frozen-recipe.json", dict(recipe_sha256="test"))
    mk = lambda r: sample_from(r)

    def row(s, scope=None):
        regs = tuple(
            sorted(
                [replace(r, image_id=s.image_id) for r in link_rows(five)],
                key=lambda r: r.region_id,
            )
        )
        approval = dict(
            operator="AI",
            reviewer="01",
            decision="approved",
            usage=s.usage,
            split=split,
            allocation=scope,
            regions_sha256=digest([asdict(r) for r in regs]),
        )
        x = Reviewed(s, regs, approval)
        rounds.freeze_json(h / "m2/private/approvals" / split / (s.image_id + ".json"), approval)
        return x

    originals = [row(mk(r)) for r in part(h / "m2/private/frozen", "cold")]
    for name in ("start", "prefill"):
        rounds.freeze_json(
            h / "m3/private" / split / name / "reviewed.json",
            [asdict(x) for x in originals if x.sample.batch == name],
        )
    base = build_snapshot(None, originals, [x.sample.image_id for x in originals], home=h)
    atomic_json(h / "audit/m3/prefill.json", dict(dataset=base.version))
    monkeypatch.setattr(
        rounds, "parent_models", lambda n, home: {k: "fake" + str(k) for k in rounds.SEEDS}
    )
    loc = rounds.directory(1, h)
    p = rounds.plan_batch(1, h)
    source = loc.parent / "signal-source.json"
    assert rounds.read(source) == {"source": "ai_review", "scope": "M4 R1-R3"}
    batch = rounds.cohort(1, h)
    for seed in rounds.SEEDS:
        for uid, item in batch.items():
            model = p["parent_models"][str(seed)]
            snap = dict(model=model, regions=[], fields=[], editor=[])
            rounds.freeze_json(
                loc / "predict" / str(seed) / (uid + ".json"),
                dict(
                    uid=uid,
                    model=model,
                    plan=p["version"],
                    image_sha256=item["sanitized_sha256"],
                    prediction_sha256=rounds.prediction_digest(snap),
                    snapshot=snap,
                ),
            )
    rounds.predict(1, h)
    with pytest.raises(ValueError):
        rounds.lock_selection(1, h)
    assert not (loc / "locked.json").exists()
    for i, uid in enumerate(batch):
        vote = dict(
            uid=uid,
            actor="AI",
            source="ai_review",
            confirmed=True,
            active_ms=None,
            prediction_digest=signals.prediction_files(loc, uid)[1],
            signals={
                str(seed): dict(error="row" if i < 20 else "none", affected=2 if i < 20 else 0)
                for seed in rounds.SEEDS
            },
        )
        signals.commit_vote(loc, vote, "ai_review", batch)
    outcome = rounds.lock_selection(1, h)
    selected = rounds.selection(1, h)
    assert outcome["sample_size"] == 40
    with pytest.raises(ValueError):
        signals.commit_vote(loc, vote, "ai_review", batch)
    with pytest.raises((FileNotFoundError, ValueError)):
        review.versions(1, h)
    items = [asdict(row(mk(batch[u]), selected["signature"])) for u in selected["union"]]
    payload = dict(
        split=split,
        allocation=selected["signature"],
        project=1,
        items=items,
        active_ms={u: 1300 for u in selected["union"]},
    )
    rounds.freeze_json(loc / "approved.json", dict(payload, signature=digest(payload)))
    assert review.versions(1, h)["snapshots"] == 6
    slots, views = train.validated_versions(1, h)
    assert all(len(v["ids"]) == 50 and v["parent"] == base.version for v in views.values())
    assert all(
        set(v["ids"]) - set(x.sample.image_id for x in originals)
        == set(selected["draws"][str(k[0])][k[1]]["selected"])
        for k, v in views.items()
    )
    with pytest.raises(ValueError):
        rounds.previous_round(1, h)
    original = source.read_bytes()
    source.write_text(json.dumps({"source": "ai_review", "scope": "a different experiment"}))
    with pytest.raises(ValueError):
        train.validated_versions(1, h)
    source.write_bytes(original)
    file = loc / "votes" / (uid + ".json")
    bad = json.loads(file.read_text())
    bad["signals"]["17"] = dict(error="basis", affected=5)
    file.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        train.validated_versions(1, h)
