"""A separate portable service cannot upload the old queue or relax the validation gate."""

from pathlib import Path

import pytest


def test_cpu_settings_disallow_device_switch_and_refuse_untested_models(tmp_path):
    from nutri.experiment.rounds import read
    from scripts.assets import ROOT
    from scripts.m7_desk import DeliveryRegistry

    selected = read(ROOT / "evidence/m5/selection.json")
    registry = DeliveryRegistry.__new__(DeliveryRegistry)
    registry.home = tmp_path
    registry.load_rows(selected, read(ROOT / "evidence/m5/benchmark.json"), False)
    C = {r["mode"]: r["id"] for r in registry.items.values() if r["mode"] != "native"}
    assert registry.initial == C["fp32"]
    assert registry.decision(C["w16"], C["fp32"])["passed"]
    assert not registry.decision(C["int8"], C["fp32"])["passed"]
    assert not any(registry.decision(k, C["fp32"])["passed"] for k in registry.native)
    registry.load_rows(selected, read(ROOT / "evidence/m5/benchmark.json"), True)
    assert registry.initial == selected["initial"]
    assert registry.parent == selected["parent"]
    assert registry.decision(registry.parent, registry.initial)["passed"]


def test_unmounted_portable_history_has_no_false_replay(tmp_path):
    from fastapi import HTTPException

    from scripts.m7_desk import DeliveryHistory

    x = DeliveryHistory(None, home=tmp_path, vault=None, native=False)
    data = x.ledger()
    assert not data["delivery"]["replayable"]
    assert not x.state()["running"]
    with pytest.raises(HTTPException) as err:
        x.run(dict(model_id="M0-s17", seal_hash=data["summary"]["seal"]))
    assert err.value.status_code == 409 and "评估" in err.value.detail


def test_an_installed_demo_cannot_add_unlisted_media(tmp_path):
    from scripts.m7_desk import demo_paths

    p = tmp_path / "m7/demo"
    p.mkdir(parents=True)
    (p / "A2163.png").write_bytes(b"forbidden")
    with pytest.raises(ValueError):
        demo_paths(tmp_path)


def test_operator_root_and_vault_cannot_escape_configured_directory(tmp_path):
    from scripts.m7_launch import state_folder

    assert state_folder(tmp_path, 8851) == tmp_path / "operator/8851"
    for bad in ("../outside", "/etc", "/tmp/a", "operator/../../vault", ""):
        (tmp_path / "operator-8841.txt").write_text(bad)
        with pytest.raises(ValueError):
            state_folder(tmp_path, 8841)
    (tmp_path / "operator-8841.txt").write_text("prior/m7/private")
    assert state_folder(tmp_path, 8841) == tmp_path / "prior/m7/private"


def test_stopping_does_not_kill_other_installations_or_ports():
    from scripts.m7_launch import matches_service

    info = dict(pid=4, start="10", root="a", port=8841, release="v")
    proc = dict(pid=4, start="10", args=["python", "-m", "scripts.m7_desk"], root="a")
    assert matches_service(info, proc, 8841, "v")
    for changes in (
        dict(start="11"),
        dict(root="b"),
        dict(args=["python", "-m", "unrelated"]),
        dict(pid=9),
    ):
        assert not matches_service(info, dict(proc, **changes), 8841, "v")
    assert not matches_service(info, proc, 8851, "v")
    assert not matches_service(info, proc, 8841, "another")


def test_preparation_does_not_pull_from_development_home():
    from scripts.m7_launch import isolated_environment

    env = isolated_environment(
        Path("/tmp/course"),
        Path("/tmp/course/code"),
        {
            "PATH": "/usr/bin",
            "NUTRI_HOME": "/unrelated",
            "PYTHONPATH": "/other",
            "CUDA_VISIBLE_DEVICES": "0",
            "LABEL_STUDIO_USER_TOKEN": "hidden",
            "HOME": "/personal",
        },
    )
    assert env["NUTRI_HOME"] == "/tmp/course" and env["HOME"] != "/personal"
    assert not env.get("CUDA_VISIBLE_DEVICES") and "LABEL_STUDIO_USER_TOKEN" not in env
    assert env["PYTHONPATH"] == "/tmp/course/code"
