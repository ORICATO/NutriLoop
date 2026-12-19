"""A training-image check may be shown separately, never as a new deployment."""

from dataclasses import asdict


def test_track_only_removed_regions_and_distinguish_raw_vs_editable_candidates(five):
    from nutri.studio.codec import link_rows
    from scripts.m8_fit import box_checks, removed_regions

    approved = [asdict(r) for r in link_rows(five)]
    bad = dict(
        approved[2],
        region_id="extraneous",
        row_id="extra7",
        box=[10, 1, 100, 12],
        text="示例",
    )
    observed = [*approved, bad]
    removed = removed_regions(observed, approved)
    assert removed == [bad]
    before = box_checks(dict(regions=observed, editor=observed), approved, removed)
    after = box_checks(dict(regions=observed, editor=approved), approved, removed)
    assert before["raw_repeat"] == after["raw_repeat"] == 1
    assert before["suggested_repeat"] == 1 and after["suggested_repeat"] == 0
    assert (before["extra"], after["extra"], after["missed"]) == (1, 0, 0)
    assert (
        box_checks(dict(regions=approved, editor=approved), approved, removed)[
            "raw_repeat"
        ]
        == 0
    )


def test_diagnostic_requires_approved_revision_specific_job_and_current_child(tmp_path):
    from types import SimpleNamespace

    from nutri.experiment.rounds import freeze_json
    from nutri.fields.types import NUTRIENTS
    from nutri.service.lineage import diagnostic
    from nutri.studio.client import digest

    s = dict(
        input="a" * 64,
        trained_model="c",
        decision="reviewed",
        job="my-task",
        job_state="rejected",
        result_sha="b",
        revision=2,
        review_id="r",
        prediction="p",
    )
    it = SimpleNamespace(root=tmp_path)
    assert diagnostic(it, s) is None
    payload = dict(
        scope="training_image_only",
        state=s,
        fields=[dict(nutrient=k) for k in NUTRIENTS],
        before=dict(raw_repeat=1),
        after=dict(raw_repeat=0),
        published=False,
    )
    name = tmp_path / "runs" / s["job"] / "diagnostics" / (s["input"] + ".json")
    freeze_json(name, dict(payload, signature=digest(payload)))
    got = diagnostic(it, s)
    assert got["fields"] == payload["fields"] and got["scope"] == "training_image_only"
    assert diagnostic(it, dict(s, revision=3)) is None
    assert diagnostic(it, dict(s, decision="submitted")) is None
    assert diagnostic(it, dict(s, job_state="published")) is None
    assert diagnostic(it, dict(s, review_id="other")) is None
    import json

    changed = json.loads(name.read_text())
    changed["after"]["raw_repeat"] = 2
    name.write_text(json.dumps(changed))
    assert diagnostic(it, s) is None


def test_child_worker_inherits_the_isolated_job_root_and_restores_environment(
    tmp_path, monkeypatch
):
    import os

    import pytest

    from scripts import m8_fit

    monkeypatch.setenv("NUTRI_HOME", str(tmp_path / "base"))
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)
    folder = tmp_path / "rejected"

    class Probe:
        def __init__(self, key, home):
            assert home == folder and key == "child"

        def __enter__(self):
            assert os.environ["NUTRI_HOME"] == str(folder)
            assert os.environ["YOLO_CONFIG_DIR"] == str(folder / "cache/yolo")
            return self

        def __exit__(self, *exc):
            pass

        def recognize(self, path, uid):
            if uid == "failure":
                raise RuntimeError("fixture")
            return uid

    monkeypatch.setattr(m8_fit, "Engine", Probe)
    assert m8_fit.recognize_child("child", folder, "file", "ok") == "ok"
    with pytest.raises(RuntimeError):
        m8_fit.recognize_child("child", folder, "file", "failure")
    assert os.environ["NUTRI_HOME"] == str(tmp_path / "base")
    assert "YOLO_CONFIG_DIR" not in os.environ
