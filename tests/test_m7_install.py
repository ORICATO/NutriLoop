"""Portable install is content-addressed; no original cache or vault is a copy source."""

import hashlib

import pytest


def media(tmp_path):
    from scripts.bundle_contract import member

    data = b"immutable media"
    rows = [
        dict(
            path="runtime/data/versions/" + i + "/images/f.png",
            sha256=hashlib.sha256(data).hexdigest(),
            bytes=len(data),
        )
        for i in ("v1", "v2")
    ]
    src = tmp_path / "bundle"
    obj = src / member(rows[0])
    obj.parent.mkdir(parents=True)
    obj.write_bytes(data)
    return rows, src, obj


def test_materialize_copies_once_without_development_links(tmp_path):
    from scripts.m7_check import restore

    rows, src, obj = media(tmp_path)
    dst = tmp_path / "run"
    restore(src, dst, rows)
    out = [dst / r["path"][8:] for r in rows]
    assert all(
        f.read_bytes() == obj.read_bytes() and not f.is_symlink() and not f.samefile(obj)
        for f in out
    )
    assert out[0].samefile(out[1])
    assert not (dst / "evaluation").exists()
    restore(src, dst, rows)
    out[0].chmod(0o600)
    out[0].write_bytes(b"wrong")
    with pytest.raises(ValueError):
        restore(src, dst, rows)
    assert out[0].read_bytes() == b"wrong"


def test_denied_link_contents_and_hidden_vault(tmp_path):
    from scripts.m7_check import restore

    rows, src, obj = media(tmp_path)
    other = tmp_path / "data"
    obj.rename(other)
    obj.symlink_to(other)
    with pytest.raises(ValueError):
        restore(src, tmp_path / "install", rows)
    obj.unlink()
    other.rename(obj)
    with pytest.raises(ValueError):
        restore(src, tmp_path / "install", [dict(rows[0], path="runtime/evaluation/locked/abc")])
    with pytest.raises(ValueError):
        restore(src, tmp_path / "install", [dict(rows[0], path="runtime/../foo")])
    dst = tmp_path / "work"
    dst.mkdir()
    (dst / "data").symlink_to(src)
    with pytest.raises(ValueError):
        restore(src, dst, rows)


def test_undeclared_user_files_and_stale_assets_do_not_pass(tmp_path):
    from scripts.m7_check import checked_files

    rows, src, obj = media(tmp_path)
    (src / "DELIVERY.json").write_bytes(b"example")
    checked_files(src, rows)
    junk = src / "old.sql"
    junk.write_bytes(b"no")
    with pytest.raises(ValueError):
        checked_files(src, rows)
    junk.unlink()
    obj.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        checked_files(src, rows)


def test_missing_reference_disables_replay_before_model_execution(tmp_path, monkeypatch):
    import scripts.m7_replay as mod

    def forbidden(*a, **kw):
        raise AssertionError("no loading model for unmounted reference")

    monkeypatch.setattr(mod, "run_trial", forbidden)
    assert not mod.reference_ready(None)
    with pytest.raises(PermissionError):
        mod.replay_from_bundle("M0-s17", "a" * 64, home=tmp_path, vault=None)
    with pytest.raises(PermissionError):
        mod.replay_from_bundle("new", "a" * 64, home=tmp_path, vault=tmp_path)


def test_cpu_choice_respects_capabilities():
    from scripts.m7_replay import available_modes

    assert available_modes(False, False) == []
    assert set(available_modes(True, False)) == {"M-CPU-w16", "M-CPU-fp32", "M-CPU-int8"}
    assert "M0-s17" in available_modes(True, True)
    assert len(available_modes(True, True)) == 25


def test_explicit_archive_change_never_reuses_a_running_service(tmp_path):
    from scripts.bundle_contract import digest
    from scripts.m7_launch import archive_choice, check_archive

    sidecar = tmp_path / "archive"
    runtime = tmp_path / "run"
    p = archive_choice({"NUTRI_M7_VAULT": str(sidecar)}, runtime)
    assert p == str(sidecar)
    assert not archive_choice({"NUTRI_M7_VAULT": "off"}, runtime)
    record = dict(archive=digest(p))
    check_archive(record, p)
    for other in ("", str(tmp_path / "other")):
        with pytest.raises(ValueError):
            check_archive(record, other)
    for bad in (".", "../oops", runtime, runtime / "evaluation", tmp_path):
        with pytest.raises(ValueError):
            archive_choice({"NUTRI_M7_VAULT": str(bad)}, runtime)


def test_explicit_cpu_replay_without_a_server_does_not_require_a_gpu(monkeypatch):
    import scripts.m7_launch as launch

    called = []
    monkeypatch.setattr(launch, "device", lambda choice: called.append(choice) or choice)
    for model, mode in (("", "auto"), ("M-CPU-w16", "cpu"), ("M0-s17", "gpu")):
        assert launch.replay_device(model) == mode
    assert called == ["auto", "cpu", "gpu"]


def test_windows_unset_variables_do_not_suppress_default_port_local_profile_or_vault(monkeypatch):
    from scripts.m7_launch import normalize_inherited

    env = dict(
        NUTRI_M7_PORT="", NUTRI_M7_BASE="", NUTRI_M7_VAULT="", UV_OFFLINE="", LANG="zh_CN.UTF-8"
    )
    normalize_inherited(env)
    assert env == {"LANG": "zh_CN.UTF-8"}
    chosen = dict(
        NUTRI_M7_PORT="8851", NUTRI_M7_BASE="/local", NUTRI_M7_VAULT="none", UV_OFFLINE="1"
    )
    env = dict(chosen)
    normalize_inherited(env)
    assert env == chosen


def test_older_frontend_must_not_pass_as_delivery_build(tmp_path):
    from scripts.m7_check import desk_ready

    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(
        '<script src="/assets/core.js"></script><link href="/assets/main.css">'
    )
    css = tmp_path / "assets/main.css"
    css.write_text(".m6-lead{}")
    js = tmp_path / "assets/core.js"
    previous = " /api/ledger /api/replay m6-pick m6-launch data-run-point m6-ui-v2"
    js.write_text(previous)
    assert not desk_ready(tmp_path)
    css.write_text(".m6-lead{} .lineage{} .delivered{}")
    js.write_text(
        previous
        + " 课程交付版 查看来源 /trace /api/course/notice 已核准 · 当前版本 未接入完整授权评估档案 replayable training_notice"
    )
    assert not desk_ready(tmp_path)
    js.write_text(js.read_text() + " 正在载入最近识别记录 can_queue")
    assert desk_ready(tmp_path)
    js.unlink()
    assert not desk_ready(tmp_path)
