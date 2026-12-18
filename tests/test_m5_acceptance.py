"""Acceptance must reconstruct timing, admission and provenance; no hard-coded success flags."""

from __future__ import annotations

import pytest


def test_portable_quantile_matches_linear_interpolation():
    from scripts.audit_m5 import percentile

    assert percentile([3.0, 4.0, 1.0, 2.0], 0.5) == 2.5
    assert percentile(list(range(1, 61)), 0.95) == pytest.approx(57.05)
    for bad in ([], [1, float("nan")], [-1, 4]):
        with pytest.raises(ValueError):
            percentile(bad, 0.95)


def test_smoke_acceptance_rejects_hidden_publish_mutation_or_duplicate_jobs():
    from scripts.verify_m5 import check_smoke

    payload = dict(
        source="synthetic_fixture",
        actor="fixture-review",
        scope="synthetic_fixture_only",
        human_review_count=0,
        auto_publish=False,
        unpublished=True,
        test_data_present=False,
        formal_models_modified=False,
        parent_images=50,
        child_images=51,
        parent_model="base",
        child_model="child",
        parent_dataset="old",
        child_dataset="new",
        jobs_after_two_syncs=1,
        duplicate_deduplicated=True,
        gpu_on_sync=False,
        ingested_in_fixture=1,
        validation="v",
        validation_images=30,
        before=dict(models=21, versions=19, digest="a", deployment="p"),
        after=dict(models=21, versions=19, digest="a", deployment="p"),
        decision=dict(passed=False, candidate="child", reference="base", reasons=["F1"]),
        state="rejected",
        weights={
            k: dict(steps=count, changed_tensors=2) for k, count in (("det", 540), ("rec", 120))
        },
    )
    check_smoke(payload, "base", "v")
    for change in (
        {"actor": "01"},
        {"human_review_count": 1},
        {"source": "demo"},
        {"after": {"deployment": "new"}},
        {"child_images": 50},
        {"unpublished": False},
        {"gpu_on_sync": True},
        {"jobs_after_two_syncs": 2},
        {"state": "candidate"},
        {"validation": "locked"},
        {"test_data_present": True},
        {"formal_models_modified": True},
    ):
        with pytest.raises(ValueError):
            check_smoke(dict(payload, **change), "base", "v")


def test_schedule_and_f1_gate_require_exact_history():
    from scripts.audit_m5 import check_history

    before = {
        "id": "D0",
        "model": "m0",
        "previous": None,
        "back": None,
        "action": "initial",
        "gate": {"passed": True},
    }
    step = {
        "id": "D1",
        "model": "m1",
        "previous": "D0",
        "back": "D0",
        "action": "promote",
        "gate": {"passed": True},
    }
    rollback = {
        "id": "D2",
        "model": "m0",
        "previous": "D1",
        "back": None,
        "action": "rollback",
        "gate": {"passed": True, "restored": "D0"},
    }
    again = dict(step, id="D3", previous="D2", back="D2")
    check_history([before, step, rollback, again], "m0", "m1")
    for change in (
        dict(previous="D0"),
        dict(model="m1"),
        dict(id="D0"),
        dict(gate={"passed": False}),
    ):
        with pytest.raises(ValueError):
            check_history([before, step, dict(rollback, **change), again], "m0", "m1")


@pytest.mark.parametrize(
    "field", ["gpu", "calibration", "hash", "trial", "reported", "timing", "journal"]
)
def test_offline_audit_detects_reindexed_changes(tmp_path, field):
    """A changed checksum list cannot make fabricated measurements consistent."""
    import hashlib
    import json
    import shutil

    from scripts.assets import ROOT
    from scripts.audit_m5 import audit

    base = ROOT / "evidence/m5"

    def read(name):
        return json.loads((tmp_path / name).read_text())

    shutil.copyfile(base / "files.json", tmp_path / "files.json")
    hashes = read("files.json")
    for k in hashes:
        shutil.copyfile(base / k, tmp_path / k)
    assert audit(tmp_path)["cpu_measurements"] == 240
    if field == "timing":
        name = "timings.csv"
        lines = (tmp_path / name).read_text().splitlines()
        parts = lines[1].split(",")
        parts[-1] = str(float(parts[-1]) + 1)
        lines[1] = ",".join(parts)
        (tmp_path / name).write_text("\n".join(lines) + "\n")
    else:
        name = dict(
            gpu="selection.json",
            calibration="variants.json",
            hash="switch.json",
            trial="benchmark.json",
            reported="smoke.json",
            journal="smoke.json",
        )[field]
        val = read(name)
        if field == "gpu":
            val["results"][val["parent"]]["passed"] = False
        if field == "calibration":
            val["int8"]["calibration_scope"] = "validation"
        if field == "hash":
            val["deployments"][1]["model_digest"] = "fake"
        if field == "trial":
            val["trials"][0]["p95_ms"] = 0.1
        if field == "reported":
            val["profile"]["field_f1"] = 0.96
        if field == "journal":
            val["journal"] = val["journal"][:2]
        (tmp_path / name).write_text(json.dumps(val))
    hashes[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    (tmp_path / "files.json").write_text(json.dumps(hashes))
    with pytest.raises(ValueError):
        audit(tmp_path)


def test_archive_rejects_nonmatching_original_and_paths(tmp_path):
    from scripts.assets import sha
    from scripts.m5_archive import backup_checked

    source = tmp_path / "item"
    source.write_bytes(b"test")
    dest = tmp_path / "new"
    view = {"r1/model": (source, sha(source))}
    with pytest.raises(ValueError):
        backup_checked(dest, view, verify_only=True)
    for item in ({"../outside": (source, sha(source))}, {"item": (source, "wrong")}):
        with pytest.raises(ValueError):
            backup_checked(dest, item, verify_only=False)
        assert not dest.exists()
    backup_checked(dest, view, verify_only=False)
    backup_checked(dest, view, verify_only=True)
    (dest / "r1/model").write_bytes(b"changed")
    with pytest.raises(ValueError):
        backup_checked(dest, view, verify_only=False)
    assert (dest / "r1/model").read_bytes() == b"changed"
