"""Post-seal operational checks. Receipts and predictions in these tests are tiny private fakes."""

from __future__ import annotations

import pytest


def direction(way, value="raw"):
    return dict(
        direction=way,
        output_digest=value,
        field_digest="values",
        order_digest="ids-" + way,
        batch=1,
        threads=4,
        warmup=5,
        cores=[0, 1, 2, 3],
    )


def test_both_cpu_directions_must_replay_even_when_scores_and_forward_output_match():
    from nutri.release.finalized import match_trials

    old = [direction("forward"), direction("reverse")]
    assert match_trials(old, list(old))
    for other in (
        [old[0], direction("reverse", "changed-confidence")],
        old[:1],
        old[::-1],
        [old[0], dict(old[1], field_digest="different")],
        [old[0], dict(old[1], order_digest="other")],
    ):
        assert not match_trials(old, other)


@pytest.mark.parametrize(
    "failure", ["missing_dir", "changed_prediction", "rehashed_manifest", "lost_complete"]
)
def test_completed_archive_never_regenerates_missing_trials(tmp_path, monkeypatch, failure):
    import nutri.release.finalized as f
    from nutri.experiment.locked import phase_paths
    from nutri.studio.client import digest
    from nutri.train.supervise import atomic_json
    from scripts.assets import sha

    key = "a" * 64
    base = phase_paths(tmp_path, key)
    loc = base / "M0-s17/forward"
    atomic_json(loc / "predictions.json", {"fixture": True})
    atomic_json(loc / "receipt.json", {"fixture": True})
    trial = dict(
        direction="forward",
        receipt=sha(loc / "receipt.json"),
        output_file=sha(loc / "predictions.json"),
    )
    rows = [dict(name="M0-s17", trials=[trial])]
    atomic_json(base / "summary.json", {"fixture": True})
    atomic_json(base / "records.json", rows)
    files = {k: sha(base / k) for k in ("summary.json", "records.json")}
    stamp = dict(seal=key, signature=digest(files), files=files)
    atomic_json(base / "complete.json", stamp)
    monkeypatch.setattr(f, "SEAL", key)
    monkeypatch.setattr(f, "FORMAL", stamp["signature"])
    assert f.original_files(tmp_path, key) == rows
    visited = []
    monkeypatch.setattr(f, "evaluate_locked", lambda *a, **kw: visited.append(kw.get("check_only")))
    f.verify_complete(tmp_path, key)
    assert visited == [True]
    if failure == "missing_dir":
        loc.rename(base / "removed")
    if failure == "changed_prediction":
        atomic_json(loc / "predictions.json", {})
    if failure == "lost_complete":
        (base / "complete.json").unlink()
    if failure == "rehashed_manifest":
        atomic_json(base / "summary.json", {"other": True})
        files["summary.json"] = sha(base / "summary.json")
        atomic_json(base / "complete.json", dict(stamp, signature=digest(files)))
    with pytest.raises((PermissionError, ValueError)):
        f.verify_complete(tmp_path, key)
    assert visited == [True]
    if failure == "missing_dir":
        assert not loc.exists()


def test_public_launcher_rebuilds_old_frontend_and_missing_assets(tmp_path):
    from scripts.assets import ROOT
    from scripts.m6_ui_check import ready

    index = tmp_path / "index.html"
    index.write_text(
        '<script type="module" src="/assets/index-xyz.js"></script><link rel="stylesheet" href="/assets/a.css">'
    )
    assert not ready(tmp_path)
    assets = tmp_path / "assets"
    assets.mkdir()
    js = assets / "index-xyz.js"
    (assets / "a.css").write_text(".m6-lead{padding:4px}")
    js.write_text("stale M5")
    assert not ready(tmp_path)
    js.write_text("/api/ledger /api/replay m6-pick m6-launch data-run-point m6-ui-v2")
    assert ready(tmp_path)
    (assets / "a.css").unlink()
    assert not ready(tmp_path)
    cmd = (ROOT / "M6-启动工作台.cmd").read_text()
    assert (
        cmd.index("m6_ui_check.py")
        < cmd.index("npm.cmd run build")
        < cmd.index("M5-启动工作台.cmd")
    )
